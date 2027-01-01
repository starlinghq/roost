using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Starlings.Roost.Abi;
using Starlings.Roost.Plans;
using Starlings.Roost.Transport;
using Starlings.Roost.Worker.Eager;
using Starlings.Roost.WorkerHost;

namespace Starlings.Generation.Roost.Tests.Support;

/// <summary>What a <see cref="ScriptedExecutor"/> does; encodable on a command line for the process transport.</summary>
internal sealed record Script
{
    /// <summary>Tokens every sequence emits, in order; after them it emits <see cref="StopId"/> (or repeats the last one when <see cref="NeverStop"/>).</summary>
    public required int[] Tokens { get; init; }

    public bool NeverStop { get; init; }

    /// <summary>1-based step number that faults, 0 for none.</summary>
    public int FaultAtStep { get; init; }

    public FaultClass Fault { get; init; } = FaultClass.None;

    /// <summary>Sleep per step, to give a test time to cancel.</summary>
    public int DelayMs { get; init; }

    /// <summary>1-based step number whose Execute throws a <see cref="KeyNotFoundException"/> (any exception type is sticky to the runtime), 0 for none.</summary>
    public int ThrowAtStep { get; init; }

    /// <summary>1-based step number that sleeps 30 s (past any test deadline: a hang), 0 for none.</summary>
    public int HangAtStep { get; init; }

    /// <summary>
    /// Run the CPU sampler: instead of emitting the script's token, make a logits row in which it leads (by
    /// <see cref="ScriptedExecutor.Lead"/>, over a fixed spread of the other tokens) and sample it with <see cref="HostSampler"/>,
    /// so greedy requests still follow the script and sampled ones draw from a known distribution.
    /// </summary>
    public bool Sample { get; init; }

    /// <summary>
    /// Async scheduling (R-032): report <see cref="PlanLimits.SampledInputs"/> and patch sampled-input rows with the worker's own
    /// <see cref="SampledInputPatcher"/>, as a CPU worker does.
    /// </summary>
    public bool PatchInputs { get; init; }

    public string Encode() => string.Create(CultureInfo.InvariantCulture,
        $"{string.Join('.', Tokens)};{(NeverStop ? 1 : 0)};{FaultAtStep};{(uint)Fault};{DelayMs};{HangAtStep};{ThrowAtStep};{(Sample ? 1 : 0)};{(PatchInputs ? 1 : 0)}");

    public static Script Decode(string text)
    {
        var p = text.Split(';');
        return new Script
        {
            Tokens = p[0].Length == 0 ? [] : [.. p[0].Split('.').Select(s => int.Parse(s, CultureInfo.InvariantCulture))],
            NeverStop = p[1] == "1",
            FaultAtStep = int.Parse(p[2], CultureInfo.InvariantCulture),
            Fault = (FaultClass)uint.Parse(p[3], CultureInfo.InvariantCulture),
            DelayMs = int.Parse(p[4], CultureInfo.InvariantCulture),
            HangAtStep = int.Parse(p[5], CultureInfo.InvariantCulture),
            ThrowAtStep = int.Parse(p[6], CultureInfo.InvariantCulture),
            Sample = p.Length > 7 && p[7] == "1",
            PatchInputs = p.Length > 8 && p[8] == "1",
        };
    }
}

/// <summary>One step as the worker saw it.</summary>
internal sealed record SeenStep(ulong StepId, int Sequences, int Tokens, int[] ChunkTokens, int[] PositionOffsets, uint[] MaxNewTokensLeft, int[] StopIds, int[] LoraSlots);

/// <summary>
/// A step executor that runs no model: it reads each plan with the eager worker's own <see cref="StepPlanReader"/> against the
/// eager worker's <see cref="PlanLimits"/> for the test profile, emits the script's next token for every sampling sequence,
/// and writes the result with the eager worker's <see cref="StepResultWriter"/> (which sets the stop-id and length finish
/// flags). Everything between the chat client and the forward pass is therefore the GPU path's code.
/// </summary>
internal sealed class ScriptedExecutor : IStepExecutor
{
    /// <summary>How far the script's token leads the best other token in the sampling mode's logits.</summary>
    public const float Lead = 4f;

    public static readonly ImmutableArray<byte> ManifestDigest = [.. SHA256.HashData(Encoding.UTF8.GetBytes("roost-chat-test-manifest"))];
    public static readonly ImmutableArray<byte> WeightsDigest = [.. SHA256.HashData(Encoding.UTF8.GetBytes("roost-chat-test-weights"))];

    private readonly Script _script;
    private readonly PlanLimits _limits;
    private readonly int _stopId;
    private readonly Dictionary<ulong, int> _promptLength = [];
    private readonly HostSampler? _sampler;
    private readonly SampledInputPatcher? _patcher;
    private int _steps;
    private int _patched;
    private Dictionary<ulong, int> _emitted = [];

    public ScriptedExecutor(Script script, PlanLimits limits, int stopId)
    {
        _script = script;
        _limits = limits with { Sampling = limits.Sampling || script.Sample, SampledInputs = limits.SampledInputs || script.PatchInputs };
        _stopId = stopId;
        _sampler = script.Sample ? new HostSampler(limits.Vocab, limits.MaxSequences) : null;
        _patcher = _limits.SampledInputs ? new SampledInputPatcher(limits.Vocab) : null;
    }

    /// <summary>Sampled-input rows patched (in-process only).</summary>
    public int Patched => Volatile.Read(ref _patched);

    /// <summary>Patched rows whose id was not the token this executor emitted for the sequence in the step before (must stay empty).</summary>
    public ConcurrentQueue<string> PatchMismatches { get; } = new();

    /// <summary>The sampling records of every sampling row seen, in order (in-process only).</summary>
    public ConcurrentQueue<PlanSampling> Sampling { get; } = new();

    /// <summary>Every step seen, in order (in-process only).</summary>
    public ConcurrentQueue<SeenStep> Steps { get; } = new();

    /// <summary>Plans the eager reader refused (must stay empty).</summary>
    public ConcurrentQueue<string> Rejections { get; } = new();

    public WorkerIdentity Identity => new(KernelAbi.Version, ManifestDigest, WeightsDigest);

    public HandshakeReject OpenDevice(int deviceOrdinal, Span<byte> deviceUuid)
    {
        deviceUuid.Fill(0xC5);
        return deviceOrdinal == 0 ? HandshakeReject.None : HandshakeReject.Device;
    }

    public void RegisterSegment(nint address, long bytes)
    {
    }

    public HandshakeReject LoadWeights() => HandshakeReject.None;

    public StepOutcome Execute(ReadOnlySpan<byte> plan, Span<byte> result)
    {
        _steps++;
        ParsedPlan parsed;
        try
        {
            parsed = StepPlanReader.Parse(plan, _limits);
            _patcher?.Patch(parsed);
        }
        catch (PlanRejectedException e)
        {
            Rejections.Enqueue(e.Reason + ": " + e.Message);
            return StepOutcome.Recoverable((int)e.Reason);
        }

        Steps.Enqueue(new SeenStep(
            parsed.StepId,
            parsed.Sequences.Length,
            parsed.TokenIds.Length,
            [.. parsed.Sequences.Select(static s => s.TokenCount)],
            [.. parsed.Sequences.Select(static s => s.PositionOffset)],
            [.. parsed.Sequences.Select(static s => s.MaxNewTokensLeft)],
            parsed.StopIds, [.. parsed.Sequences.Select(static s => s.LoraSlot)]));

        if (_script.DelayMs > 0)
        {
            Thread.Sleep(_script.DelayMs);
        }

        if (_steps == _script.HangAtStep)
        {
            Thread.Sleep(30_000);
        }

        if (_steps == _script.ThrowAtStep)
        {
            throw new KeyNotFoundException("injected: Execute threw an arbitrary exception type");
        }

        if (_steps == _script.FaultAtStep)
        {
            _patcher?.Forget(); // the step sampled nothing
            return _script.Fault == FaultClass.Sticky ? StepOutcome.Sticky(700) : StepOutcome.Recoverable(11);
        }

        var tokens = new List<int>();
        foreach (var s in parsed.Sequences)
        {
            if (!s.Sample)
            {
                continue;
            }

            // The output index is the position after the prompt, so a sequence that was preempted and recomputes its prompt and
            // its own earlier output continues where it was, as a real model would. The first sampling row ends the prompt.
            if (!_promptLength.TryGetValue(s.Handle, out var promptLength))
            {
                _promptLength[s.Handle] = promptLength = s.KvLength;
            }

            var n = s.KvLength - promptLength;
            tokens.Add(TokenAt(n));
            Sampling.Enqueue(s.Sampling);
            if (s.SampledInput)
            {
                // The patched input is the token this executor emitted for the sequence in the step before.
                Interlocked.Increment(ref _patched);
                var input = parsed.TokenIds[s.TokenStart + s.TokenCount - 1];
                if (!_emitted.TryGetValue(s.Handle, out var expected) || input != expected)
                {
                    PatchMismatches.Enqueue(string.Create(CultureInfo.InvariantCulture, $"step {parsed.StepId} sequence {s.Handle}: input {input}, expected {expected}"));
                }
            }
        }

        if (_sampler is null)
        {
            int bytes = StepResultWriter.Write(result, parsed, [.. tokens], default);
            _patcher?.Record(parsed, [.. tokens]);
            Remember(parsed, [.. tokens]);
            return StepOutcome.Ok(bytes);
        }

        // Sampling mode: a row per sampling sequence in which the scripted token leads, then the CPU sampler.
        int vocab = _limits.Vocab;
        var logits = new float[tokens.Count * vocab];
        for (int r = 0; r < tokens.Count; r++)
        {
            for (int v = 0; v < vocab; v++)
            {
                logits[(r * vocab) + v] = (v % 7) * 0.25f;
            }

            logits[(r * vocab) + tokens[r]] = (6 * 0.25f) + Lead;
        }

        var sampled = _sampler.Sample(parsed, logits);
        _patcher?.Record(parsed, sampled.Tokens);
        Remember(parsed, sampled.Tokens);
        return StepOutcome.Ok(StepResultWriter.Write(result, parsed, sampled.Tokens, sampled.Logprobs, default));
    }

    private void Remember(ParsedPlan parsed, int[] tokens)
    {
        _emitted = [];
        int row = 0;
        foreach (var s in parsed.Sequences.Where(static s => s.Sample))
        {
            _emitted[s.Handle] = tokens[row++];
        }
    }

    private int TokenAt(int n) => n < _script.Tokens.Length ? _script.Tokens[n] : _script.NeverStop ? _script.Tokens[^1] : _stopId;

    public void Dispose()
    {
    }
}
