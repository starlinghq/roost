using System.Collections.Immutable;
using Starlings.Roost.Abi;
using Starlings.Roost.Native;
using Starlings.Roost.Plans;
using Starlings.Roost.Strix;
using Starlings.Roost.Transport;
using Starlings.Roost.Worker.Eager;
using Starlings.Roost.WorkerHost;

namespace Starlings.Roost.Worker.Rocm;

// A single active sequence with contiguous KV. A second sequence must start from position zero.
internal sealed class Qwen4Executor(string directory, AdapterCatalog catalog) : IStepExecutor
{
    private readonly PlanLimits _limits = new(Qwen4Assets.TokensPerStep, 1, Qwen4Assets.Blocks, 1,
        Qwen4.Vocab, Qwen4Assets.BlockSize, Qwen4Assets.Blocks, 1, 0, 2, Sampling: true) { ResidentLoraSlots = catalog.Models.Count };
    private readonly float[] _logits = new float[Qwen4.Vocab];
    private readonly HostSampler _sampler = new(Qwen4.Vocab, 1);
    private Qwen4? _model;
    private Qwen4Grammar? _grammar;
    private ulong _handle;
    private int _prefix;
    private int _slot = -1;
    private readonly int[] _verified = new int[Qwen4.VerifyRows];
    private int _next, _count;
    private int _expected = -1;
    private bool _canDraft, _sampleWindow;
    private readonly bool _sampleDraft = Environment.GetEnvironmentVariable("ROOST_STRIX_SAMPLE_MTP") == "1";
    private float[]? _windowLogits;
    private int _previous;

    public WorkerIdentity Identity => new(KernelAbi.Version,
        catalog.Manifest,
        ImmutableArray.Create(Convert.FromHexString(Qwen4Assets.ModelHash)));

    public unsafe HandshakeReject OpenDevice(int deviceOrdinal, Span<byte> deviceUuid)
    {
        if (deviceOrdinal != 0 || deviceUuid.Length != 16 || HipNative.SetDevice(deviceOrdinal) != 0)
        {
            return HandshakeReject.Device;
        }

        fixed (byte* p = deviceUuid)
        {
            return HipNative.GetDeviceUuid(p, deviceOrdinal) == 0 ? HandshakeReject.None : HandshakeReject.Device;
        }
    }

    public void RegisterSegment(nint address, long bytes)
    {
        // C2 is read into managed arrays. The device never dereferences host ring memory.
    }

    public HandshakeReject LoadWeights()
    {
        string weights = Path.Combine(directory, Qwen4Assets.Model);
        string table = Path.Combine(directory, Qwen4Assets.Table);
        if (!Qwen4Assets.Matches(weights, Qwen4Assets.ModelHash) || !Qwen4Assets.Matches(table, Qwen4Assets.TableHash))
        {
            return HandshakeReject.WeightsDigest;
        }

        string? draft = Qwen4Assets.DraftEnabled ? Path.Combine(directory, Qwen4Assets.Draft) : null;
        if (draft is not null && !Qwen4Assets.Matches(draft, Qwen4Assets.DraftHash))
        {
            return HandshakeReject.WeightsDigest;
        }

        if (Environment.GetEnvironmentVariable(Qwen4Assets.GrammarDirectory) is { Length: > 0 } registrations)
        {
            _grammar = new Qwen4Grammar(registrations, directory);
        }

        _model = new Qwen4(weights, table, catalog, draft);
        return HandshakeReject.None;
    }

    public StepOutcome Execute(ReadOnlySpan<byte> plan, Span<byte> result)
    {
        try
        {
            return ExecuteCore(plan, result);
        }
        catch (GrammarException)
        {
            // Never send a partial answer or a native diagnostic containing schema text.
            return StepOutcome.Recoverable((int)PlanRejection.Malformed);
        }
    }

    private StepOutcome ExecuteCore(ReadOnlySpan<byte> plan, Span<byte> result)
    {
        var model = _model ?? throw new InvalidOperationException("No resident model.");
        ParsedPlan step;
        try
        {
            step = StepPlanReader.Parse(plan, _limits);
        }
        catch (PlanRejectedException e)
        {
            return StepOutcome.Recoverable((int)e.Reason);
        }

        if (step.Sequences.Length != 1)
        {
            return StepOutcome.Recoverable((int)PlanRejection.Malformed);
        }

        var sequence = step.Sequences[0];
        if (sequence.PositionOffset == 0)
        {
            bool ended = _grammar?.Ended == true;
            try
            {
                _grammar?.Reset(sequence.Handle);
                if (_grammar?.Parent is { } parent)
                {
                    // This worker owns one contiguous slot. A different submission may
                    // have reached it after the host claimed the single-use ticket.
                    if (!ended || _next != _count || _handle != parent.Handle || _slot != sequence.LoraSlot ||
                        model.Position != parent.Prefix || parent.Prefix <= 0)
                    {
                        _grammar.RejectFeedback();
                        return StepOutcome.Recoverable((int)PlanRejection.Malformed);
                    }

                    _prefix = model.Position;
                }
                else
                {
                    _prefix = 0;
                    _canDraft = Qwen4Assets.DraftEnabled;
                    model.Reset(sequence.LoraSlot, _canDraft);
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or System.Text.Json.JsonException)
            {
                return StepOutcome.Recoverable((int)PlanRejection.Malformed);
            }

            _next = _count = 0;
            _expected = -1;
            _sampleWindow = false;
            _slot = sequence.LoraSlot;
            _handle = sequence.Handle;
        }

        // The worker can be ahead by a verification window. Only the next
        // position and the token we just emitted may consume that prefix.
        int pending = _count - _next;
        if (_slot != sequence.LoraSlot || _handle != sequence.Handle
            || sequence.PositionOffset != model.Position - pending - _prefix || sequence.KvLength > Qwen4.Capacity - _prefix)
        {
            return StepOutcome.Recoverable((int)PlanRejection.OutOfRange);
        }

        var input = step.TokenIds.AsSpan(sequence.TokenStart, sequence.TokenCount);
        if (sequence.Sample)
        {
            var sampling = sequence.Sampling;
            var grammar = _grammar?.Registered == true ? _grammar : null;
            bool greedy = ((sampling.Flags & SamplingOptions.Greedy) != 0 || sampling.Temperature == 0f)
                && sampling.Logprobs == 0 && sampling.RepetitionPenalty is 0f or 1f
                && sampling.PresencePenalty == 0 && sampling.FrequencyPenalty == 0;
            if (_expected >= 0)
            {
                if (greedy == _sampleWindow || input.Length != 1 || input[0] != _expected)
                {
                    return StepOutcome.Recoverable((int)PlanRejection.Malformed);
                }

                if (pending == 0)
                {
                    int bound = greedy && model.CompactDraft ? Qwen4.VerifyRows : Qwen4Assets.StandardRows;
                    int width = Math.Min(bound, Qwen4.Capacity - model.Position);
                    if (sequence.MaxNewTokensLeft > 0)
                    {
                        width = (int)Math.Min((uint)width, sequence.MaxNewTokensLeft);
                    }

                    if (_sampleWindow)
                    {
                        _windowLogits ??= new float[Qwen4.VerifyRows * Qwen4.Vocab];
                        _previous = model.ProposeSampled(_expected, _verified.AsSpan(0, width),
                            _windowLogits.AsSpan(0, width * Qwen4.Vocab), out _count);
                    }
                    else
                    {
                        _count = model.GreedyStep(_expected, _verified.AsSpan(0, width), out _, grammar);
                        // A future verification needs two slots to use a
                        // proposal. Never schedule past an accepted stop.
                        if (Qwen4.Capacity - model.Position >= 2
                            && (sequence.MaxNewTokensLeft == 0 || sequence.MaxNewTokensLeft >= _count + 2)
                            && !_verified.AsSpan(0, _count).ContainsAny(step.StopIds.AsSpan(sequence.StopStart, sequence.StopCount)))
                        {
                            model.QueueDraft(_verified[_count - 1]);
                        }
                    }

                    _next = 0;
                }

                if (_sampleWindow)
                {
                    // Advance the sampler only on real requests. The current plan
                    // supplies the seed, offset, penalties, stops and logprobs.
                    var draw = Draw(step, input[^1], _windowLogits.AsSpan(_next * Qwen4.Vocab, Qwen4.Vocab));
                    _expected = draw.Tokens[0];
                    ++_next;
                    if (_next == _count || _verified[_next] != _expected || _grammar?.Ended == true)
                    {
                        model.Accept(_verified.AsSpan(0, _count), _next, _previous);
                        _count = _next = 0;
                        if (Qwen4.Capacity - model.Position >= 2
                            && (sequence.MaxNewTokensLeft == 0 || sequence.MaxNewTokensLeft >= 3)
                            && !step.StopIds.AsSpan(sequence.StopStart, sequence.StopCount).Contains(_expected))
                        {
                            model.QueueDraft(_expected);
                        }
                    }

                    return StepOutcome.Ok(StepResultWriter.Write(result, step, draw.Tokens, draw.Logprobs, default));
                }

                _expected = _verified[_next++];
                return StepOutcome.Ok(StepResultWriter.Write(result, step, [_expected], default));
            }

            if (greedy)
            {
                int token = model.Greedy(input, grammar);
                _expected = _canDraft ? token : -1;
                return StepOutcome.Ok(StepResultWriter.Write(result, step, [token], default));
            }

            if (_canDraft && !_sampleDraft)
            {
                model.DisableDrafting();
                _canDraft = false;
            }
        }
        else if (pending != 0 || _expected >= 0)
        {
            return StepOutcome.Recoverable((int)PlanRejection.Malformed);
        }

        model.Forward(input, sequence.Sample ? _logits : Span<float>.Empty);

        var output = sequence.Sample ? Draw(step, input[^1], _logits) : _sampler.Sample(step, []);
        if (_canDraft && sequence.Sample)
        {
            _sampleWindow = true;
            _expected = output.Tokens[0];
        }

        return StepOutcome.Ok(StepResultWriter.Write(result, step, output.Tokens, output.Logprobs, default));
    }

    private SampledStep Draw(ParsedPlan step, int input, ReadOnlySpan<float> logits)
    {
        if (_grammar?.Registered != true)
        {
            return _sampler.Sample(step, logits);
        }

        var draw = _sampler.SampleMasked(step, logits, _grammar.Allowed(input));
        _grammar.Accept(draw.Tokens[0]);
        return draw;
    }

    public void Dispose()
    {
        _grammar?.Dispose();
        _model?.Dispose();
    }
}
