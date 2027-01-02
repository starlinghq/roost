using System.Globalization;
using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Plans;
using Starlings.Roost.Transport;
using Starlings.Roost.Worker.Eager;
using Starlings.Roost.WorkerHost;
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
    private readonly PlanLimits _limits = new(Settings.StepTokens, 1, settings.Blocks, 1,
        settings.Bundle.Profile.Vocabulary, Settings.Block, settings.Blocks, 0, 0, 1, Sampling: true);
    private readonly float[] _logits = new float[settings.Bundle.Profile.Vocabulary];
    private readonly HostSampler _sampler = new(settings.Bundle.Profile.Vocabulary, 1);
    private Amd? _amd;
    private Nvidia? _nvidia;
    private ulong _handle;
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
                _nvidia = new Nvidia(settings.Root, length, settings.Manifest);
            }
            else
            {
                _amd = new Amd(settings.Root, length, settings.Manifest);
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

        if (step.Sequences.Length != 1)
        {
            return StepOutcome.Recoverable((int)PlanRejection.Malformed);
        }

        var s = step.Sequences[0];
        if (s.PositionOffset == 0)
        {
            _amd?.Reset();
            _nvidia?.Reset();
            _handle = s.Handle;
        }

        if (_handle != s.Handle || s.PositionOffset != (_amd?.Position ?? _nvidia!.Position)
            || s.KvLength > settings.Blocks * Settings.Block)
        {
            return StepOutcome.Recoverable((int)PlanRejection.OutOfRange);
        }

        var tokens = step.TokenIds.AsSpan(s.TokenStart, s.TokenCount);
        Span<float> logits = s.Sample ? _logits : [];
        _amd?.Forward(tokens, logits);
        _nvidia?.Forward(tokens, logits);
        var draw = _sampler.Sample(step, logits);
        return StepOutcome.Ok(StepResultWriter.Write(result, step, draw.Tokens, draw.Logprobs, default));
    }

    public void Dispose()
    {
        _amd?.Dispose();
        _nvidia?.Dispose();
    }
}
