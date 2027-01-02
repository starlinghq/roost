using System.Globalization;
using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Plans;
using Starlings.Roost.Transport;
using Starlings.Roost.Worker.Eager;
using Starlings.Roost.WorkerHost;
using Starlings.Weights;
using Amd = Starlings.Runtime.Rocm.DenseSession;
using Nvidia = Starlings.Runtime.Cuda.DenseSession;

if (Array.IndexOf(args, WorkerEntry.SegmentFlag) != 3)
{
    Console.Error.WriteLine("Start DenseWorker through DenseHost.");
    return 2;
}

return WorkerEntry.Run(args, options => new DenseExecutor(new Settings(options[0], options[1],
    typeof(DenseExecutor).Assembly.Location, int.Parse(options[2], CultureInfo.InvariantCulture))));

internal sealed partial class DenseExecutor(Settings settings) : IStepExecutor
{
    private readonly PlanLimits _limits = new(Settings.StepTokens, settings.Slots, settings.Blocks, settings.Slots,
        settings.Bundle.Profile.Vocabulary, Settings.Block, settings.Blocks,
        settings.Slots > 1 ? settings.Slots : 0, 0, settings.Slots > 1 ? 2 : 1, Sampling: true);
    private readonly float[] _logits = new float[settings.Bundle.Profile.Vocabulary * settings.Slots];
    private readonly HostSampler _sampler = new(settings.Bundle.Profile.Vocabulary, settings.Slots);
    private Amd? _amd;
    private Nvidia? _nvidia;
    private readonly string? _mediaRoot = Environment.GetEnvironmentVariable(MediaInput.DirectoryKey);
    private readonly Slot[] _slots = [.. Enumerable.Range(0, settings.Slots).Select(_ => new Slot())];

    private sealed class Slot
    {
        internal Queue<MediaInput> Items = new();
        internal GemmaMedia? Current;
        internal int Deferred;
        internal bool DeviceGreedy;
        internal ulong Handle;
    }

    public WorkerIdentity Identity => new(KernelAbi.Version, settings.Identity,
        [.. Convert.FromHexString(settings.Bundle.ModelSha256)]);

    [LibraryImport("libcuda.so.1", EntryPoint = "cuInit")]
    private static partial int Init(uint flags);

    [LibraryImport("libcuda.so.1", EntryPoint = "cuDeviceGetUuid_v2")]
    private static unsafe partial int CudaUuid(byte* uuid, int ordinal);

    [LibraryImport("libamdhip64.so.7", EntryPoint = "hipSetDevice")]
    private static partial int HipSetDevice(int ordinal);

    [LibraryImport("libamdhip64.so.7", EntryPoint = "hipDeviceGetUuid")]
    private static unsafe partial int HipUuid(byte* uuid, int ordinal);

    public unsafe HandshakeReject OpenDevice(int deviceOrdinal, Span<byte> deviceUuid)
    {
        if (deviceOrdinal != 0 || deviceUuid.Length != 16)
        {
            return HandshakeReject.Device;
        }

        fixed (byte* id = deviceUuid)
        {
            bool ok = settings.Cuda ? Init(0) == 0 && CudaUuid(id, 0) == 0 : HipSetDevice(0) == 0 && HipUuid(id, 0) == 0;
            return ok ? HandshakeReject.None : HandshakeReject.Device;
        }
    }

    public void RegisterSegment(nint address, long bytes)
    {
        // Only the CPU reads the shared segment. Starling owns all device transfers.
    }

    public HandshakeReject LoadWeights()
    {
        try
        {
            int length = settings.Blocks * Settings.Block;
            if (settings.Cuda)
            {
                _nvidia = new Nvidia(settings.Root, length, settings.Manifest, false, settings.Slots);
            }
            else
            {
                _amd = new Amd(settings.Root, length, settings.Manifest, false, settings.Slots);
            }

            return HandshakeReject.None;
        }
        catch (InvalidDataException)
        {
            return HandshakeReject.WeightsDigest;
        }
    }

    public StepOutcome Execute(ReadOnlySpan<byte> plan, Span<byte> result)
    {
        ParsedPlan step;
        try
        {
            step = StepPlanReader.Parse(plan, _limits);
        }
        catch (PlanRejectedException e)
        {
            return StepOutcome.Recoverable((int)e.Reason);
        }

        if (step.Sequences.Length == 0)
        {
            return StepOutcome.Recoverable((int)PlanRejection.Malformed);
        }

        Span<int> slots = stackalloc int[step.Sequences.Length];
        Span<int> ids = stackalloc int[slots.Length];
        bool fast = Gemma4Unified.IsGemma(settings.Bundle.Profile.Family);
        bool decode = slots.Length > 1;
        bool pack = slots.Length > 1;
        for (int i = 0; i < slots.Length; i++)
        {
            var s = step.Sequences[i];
            int index = settings.Slots == 1 ? 0 : s.RecurrentSlot;
            if ((uint)index >= _slots.Length || slots[..i].Contains(index))
            {
                return StepOutcome.Recoverable((int)PlanRejection.OutOfRange);
            }

            slots[i] = index;
            Select(index);
            var slot = _slots[index];
            if (s.PositionOffset == 0)
            {
                _amd?.Reset();
                _nvidia?.Reset();
                slot.Handle = s.Handle;
                slot.DeviceGreedy = false;
                slot.Deferred = 0;
                slot.Current = null;
                try
                {
                    slot.Items = MediaInput.Load(_mediaRoot, slot.Handle);
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException)
                {
                    return StepOutcome.Recoverable((int)PlanRejection.Malformed);
                }
            }

            if (slot.Handle != s.Handle || s.PositionOffset != (_amd?.Position ?? _nvidia!.Position) + slot.Deferred
                || s.KvLength > settings.Blocks * Settings.Block)
            {
                return StepOutcome.Recoverable((int)PlanRejection.OutOfRange);
            }

            var sampling = s.Sampling;
            var tokens = step.TokenIds.AsSpan(s.TokenStart, s.TokenCount);
            bool greedy = s.Sample && ((sampling.Flags & SamplingOptions.Greedy) != 0 || sampling.Temperature == 0f)
                && sampling.Logprobs == 0 && sampling.RepetitionPenalty is 0f or 1f
                && sampling.PresencePenalty == 0 && sampling.FrequencyPenalty == 0;
            if (slot.DeviceGreedy && !greedy)
            {
                return StepOutcome.Recoverable((int)PlanRejection.Unsupported);
            }

            fast &= greedy && slot.Items.Count == 0 && slot.Current == null &&
                !tokens.ContainsAny(GemmaMedia.ImageToken, GemmaMedia.VideoToken, GemmaMedia.AudioToken);
            decode &= tokens.Length == 1;
            // Keep the tiled single-request attention path for longer histories.
            pack &= s.KvLength <= 128;
            ids[i] = tokens[0];
        }

        if (fast)
        {
            Span<int> picks = stackalloc int[slots.Length];
            if (decode)
            {
                _amd?.DecodeGreedy(slots, ids, picks);
                _nvidia?.DecodeGreedy(slots, ids, picks);
            }
            else if (pack)
            {
                Span<int> lengths = stackalloc int[slots.Length];
                Span<int> packed = stackalloc int[Settings.StepTokens];
                int count = 0;
                for (int i = 0; i < slots.Length; i++)
                {
                    var s = step.Sequences[i];
                    lengths[i] = s.TokenCount;
                    step.TokenIds.AsSpan(s.TokenStart, s.TokenCount).CopyTo(packed[count..]);
                    count += s.TokenCount;
                }

                _amd?.PrefillGreedy(slots, lengths, packed[..count], picks);
                _nvidia?.PrefillGreedy(slots, lengths, packed[..count], picks);
            }
            else
            {
                for (int i = 0; i < slots.Length; i++)
                {
                    Select(slots[i]);
                    var s = step.Sequences[i];
                    var input = step.TokenIds.AsSpan(s.TokenStart, s.TokenCount);
                    picks[i] = _amd?.ForwardGreedy(input) ?? _nvidia!.ForwardGreedy(input);
                }
            }

            foreach (int index in slots)
            {
                _slots[index].DeviceGreedy = true;
            }

            return StepOutcome.Ok(StepResultWriter.Write(result, step, picks, default));
        }

        int used = 0;
        for (int i = 0; i < slots.Length; i++)
        {
            Select(slots[i]);
            var s = step.Sequences[i];
            var input = step.TokenIds.AsSpan(s.TokenStart, s.TokenCount);
            Span<float> output = s.Sample ? _logits.AsSpan(used, settings.Bundle.Profile.Vocabulary) : [];
            if (!Append(_slots[slots[i]], input, output))
            {
                return StepOutcome.Recoverable((int)PlanRejection.Malformed);
            }

            used += output.Length;
        }

        var logits = _logits.AsSpan(0, used);
        var draw = _sampler.Sample(step, logits);
        return StepOutcome.Ok(StepResultWriter.Write(result, step, draw.Tokens, draw.Logprobs, default));
    }

    private void Select(int slot)
    {
        _amd?.SelectSequence(slot);
        _nvidia?.SelectSequence(slot);
    }

    // A planning boundary may cut through an image. Delay its projection
    // until the last placeholder arrives so every local query sees the
    // whole image. Never sample while a payload is still pending.
    private bool Append(Slot slot, ReadOnlySpan<int> tokens, Span<float> logits)
    {
        while (!tokens.IsEmpty)
        {
            int length = string.IsNullOrEmpty(_mediaRoot) ? -1 :
                tokens.IndexOfAny(GemmaMedia.ImageToken, GemmaMedia.VideoToken, GemmaMedia.AudioToken);
            if (slot.Current == null)
            {
                if (length < 0)
                {
                    _amd?.Forward(tokens, logits);
                    _nvidia?.Forward(tokens, logits);
                    break;
                }

                if (!slot.Items.TryDequeue(out var item) || item.Kind != tokens[length])
                {
                    return false;
                }

                slot.Current = item.Prepare();
                int end = length + slot.Current.Count;
                if (end <= tokens.Length)
                {
                    if (tokens[length..end].ContainsAnyExcept(slot.Current.Token))
                    {
                        return false;
                    }

                    var rest = tokens[end..];
                    int next = rest.IndexOfAny(GemmaMedia.ImageToken, GemmaMedia.VideoToken, GemmaMedia.AudioToken);
                    var suffix = next < 0 ? rest : rest[..next];
                    Span<float> output = next < 0 ? logits : [];
                    _amd?.ForwardMedia(tokens[..length], slot.Current, suffix, output);
                    _nvidia?.ForwardMedia(tokens[..length], slot.Current, suffix, output);
                    tokens = rest[suffix.Length..];
                    slot.Current = null;
                    continue;
                }

                if (length > 0)
                {
                    _amd?.Forward(tokens[..length], []);
                    _nvidia?.Forward(tokens[..length], []);
                    tokens = tokens[length..];
                }
            }

            int n = Math.Min(tokens.Length, slot.Current.Count - slot.Deferred);
            if (tokens[..n].ContainsAnyExcept(slot.Current.Token))
            {
                return false;
            }

            slot.Deferred += n;
            tokens = tokens[n..];
            if (slot.Deferred == slot.Current.Count)
            {
                Span<float> output = tokens.IsEmpty ? logits : [];
                _amd?.ForwardMedia(slot.Current, output);
                _nvidia?.ForwardMedia(slot.Current, output);
                slot.Current = null;
                slot.Deferred = 0;
            }
        }

        return logits.IsEmpty || (slot.Items.Count == 0 && slot.Current == null);
    }

    public void Dispose()
    {
        _amd?.Dispose();
        _nvidia?.Dispose();
    }
}
