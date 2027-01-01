using System.Collections.Immutable;
using Starlings.Roost.Abi;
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
    private ulong _handle;
    private int _slot = -1;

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

        _model = new Qwen4(weights, table, catalog);
        return HandshakeReject.None;
    }

    public StepOutcome Execute(ReadOnlySpan<byte> plan, Span<byte> result)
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
            model.Reset(sequence.LoraSlot);
            _slot = sequence.LoraSlot;
            _handle = sequence.Handle;
        }

        if (_slot != sequence.LoraSlot || _handle != sequence.Handle || sequence.PositionOffset != model.Position || sequence.KvLength > Qwen4.Capacity)
        {
            return StepOutcome.Recoverable((int)PlanRejection.OutOfRange);
        }

        for (int i = 0; i < sequence.TokenCount; ++i)
        {
            bool sample = sequence.Sample && i + 1 == sequence.TokenCount;
            model.Forward(step.TokenIds[sequence.TokenStart + i], sample ? _logits : Span<float>.Empty);
        }

        var output = _sampler.Sample(step, sequence.Sample ? _logits : ReadOnlySpan<float>.Empty);
        return StepOutcome.Ok(StepResultWriter.Write(result, step, output.Tokens, output.Logprobs, default));
    }

    public void Dispose() => _model?.Dispose();
}
