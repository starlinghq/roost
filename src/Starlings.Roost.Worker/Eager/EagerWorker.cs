using System.Diagnostics;
using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Cuda;
using Starlings.Roost.Kernels;
using Starlings.Roost.Ops;
using Starlings.Roost.Plans;
using Starlings.Roost.Requests;
using Starlings.Roost.Worker.Weights;

namespace Starlings.Roost.Worker.Eager;

/// <summary>Capacities and locations for an <see cref="EagerWorker"/>.</summary>
public sealed record EagerWorkerOptions
{
    /// <summary>CUDA ordinal after <c>CUDA_VISIBLE_DEVICES</c>.</summary>
    public int Device { get; init; }

    /// <summary>Largest token count of a step.</summary>
    public int MaxTokens { get; init; } = 128;

    /// <summary>Largest sequence count of a step.</summary>
    public int MaxSequences { get; init; } = 1;

    /// <summary>Largest total of attention block ids in a step.</summary>
    public int MaxKvBlocks { get; init; } = 32;

    /// <summary>Attention pool capacity in blocks.</summary>
    public int AttentionBlocks { get; init; } = 32;

    /// <summary>Recurrent pool capacity in slots.</summary>
    public int RecurrentSlots { get; init; } = 1;

    /// <summary>Directory holding <c>libroost_kernels_sm&lt;N&gt;.so</c>.</summary>
    public required string KernelDirectory { get; init; }

    /// <summary>Whether an SM whose status is <c>untested</c> may load (the run is then evidence for that SM, not a claim).</summary>
    public bool AllowUntested { get; init; }

    /// <summary>The most device bytes the worker may allocate; 0 means the device's capacity.</summary>
    public long BudgetBytes { get; init; }

    /// <summary>Download the selected logits rows for host argmax and retain them in <see cref="EagerStepOutput.Logits"/>.</summary>
    public bool KeepLogits { get; init; }

    /// <summary>
    /// Prefer the experimental chunked Gated DeltaNet kernel for BF16 steps of at least 512 tokens on
    /// single-sequence workers. Its reduction order can change greedy IDs. Off by default.
    /// </summary>
    public bool UseChunkedGdnPrefill { get; init; }

    // Keep the arithmetic independent of which other requests happen to share a step.
    internal bool ChunkedGdnEnabled => UseChunkedGdnPrefill && MaxSequences == 1;
}

/// <summary>What one step produced.</summary>
/// <param name="Tokens">The greedy token of each sampling sequence, in plan order.</param>
/// <param name="Logits">The selected rows of float32 logits when <see cref="EagerWorkerOptions.KeepLogits"/> is set, else null.</param>
/// <param name="Timings">Wall-clock phases of the step.</param>
public sealed record EagerStepOutput(int[] Tokens, float[]? Logits, DeviceTimings Timings);

/// <summary>
/// The eager worker (R-025): one device, two streams, a device allocator, the plan copy, the model's generated forward
/// on <see cref="CudaOps"/>, greedy argmax and the C2 result. A step is synchronous: it returns when the tokens are on
/// the host. Async scheduling (R-032) and graphs (R-033) build on this and change no result.
/// </summary>
/// <remarks>
/// A step runs, in order: the plan is checked on the host (<see cref="StepPlanReader"/>); the model's plan inputs are
/// written into a pinned mirror and copied to the device on the copy stream; the compute stream waits for the copy,
/// clears the recurrent state of every sequence that starts at position 0, and runs the forward; the copy stream waits
/// for the compute stream and downloads the winning ids. When keeping logits or using a library without device Argmax,
/// the worker downloads the selected rows and runs the reference argmax on the host. Call it from one thread.
/// </remarks>
public sealed unsafe class EagerWorker : IDisposable
{
    private readonly IEagerModel _model;
    private readonly EagerWorkerOptions _options;
    private readonly KernelLibrary _library;
    private readonly KernelContext _context;
    private readonly DeviceAllocator _allocator;
    private readonly WorkerStreams _streams;
    private readonly CudaOpsSession _session;
    private readonly EagerLayout _layout;
    private readonly EagerLayout? _singleTokenLayout;
    private readonly DeviceBuffer _arena;
    private readonly DeviceBuffer _planRegion;
    private readonly PinnedBuffer _planHost;
    private readonly DeviceBuffer _stateBuffer;
    private readonly DeviceSpan[] _state;
    private readonly DeviceBuffer? _tokenIds;
    private readonly PinnedBuffer _download;
    private DeviceSpan[] _weights = [];
    private LoadedWeights? _loaded;
    private bool _disposed;

    /// <summary>Opens the device, loads the kernel library for its SM and allocates arena, state and plan regions.</summary>
    /// <param name="model">The model.</param>
    /// <param name="options">Capacities and locations.</param>
    /// <param name="manifest">The kernel manifest (C5), already checked against its pin.</param>
    public EagerWorker(IEagerModel model, EagerWorkerOptions options, KernelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(manifest);
        _model = model;
        _options = options;
        DeviceInfo = CudaDeviceInfo.Detect(options.Device, manifest);
        string file = DeviceInfo.FindLibrary(options.KernelDirectory);
        _library = KernelLibrary.Load(file, new KernelLoadOptions(manifest, Sm, options.AllowUntested));
        _allocator = new DeviceAllocator(options.Device, options.BudgetBytes);
        _allocator.Select();
        _streams = new WorkerStreams(options.Device);
        _context = _library.CreateContext(options.Device, ContextOptions.Deterministic, _streams.Compute);
        var registry = new KernelRegistry();
        registry.Add(_library);
        _session = new CudaOpsSession(registry, _context, Sm, _allocator, _streams.Compute)
        {
            UseChunkedGdnPrefill = options.ChunkedGdnEnabled,
            CaptureStreams = _streams,
        };
        _layout = model.Layout(options.MaxTokens, options.MaxSequences, options.MaxKvBlocks);
        if (model is IFixedDecodeModel && Sm == 86 && !options.ChunkedGdnEnabled &&
            options.MaxSequences == 1 && options.MaxTokens > 1)
        {
            // The one-token layout uses the same allocations and full KV capacity. Its plan
            // omits the unused prefill rows, and its activation offsets remain fixed on replay.
            var single = model.Layout(1, 1, options.MaxKvBlocks);
            if (single.PlanBytes <= _layout.PlanBytes && single.ArenaBytes <= _layout.ArenaBytes && single.MaxSelected >= 1)
            {
                _singleTokenLayout = single;
            }
        }

        Limits = new PlanLimits(
            options.MaxTokens,
            options.MaxSequences,
            options.MaxKvBlocks,
            Math.Min(options.MaxSequences, _layout.MaxSelected),
            model.VocabSize,
            model.BlockSize,
            options.AttentionBlocks,
            model.StateSlots.Any(static s => s.Recurrent) ? options.RecurrentSlots : 0,
            model.AttentionGroup,
            model.GroupCount);

        // Fail at start-up, naming the op and the SM, not at the first step (R-023).
        registry.RequireAll(model.KernelRequirements(Sm));

        _arena = _allocator.Allocate(_layout.ArenaBytes, "activation arena");
        _planRegion = _allocator.Allocate(_layout.PlanBytes, "plan region");
        _planHost = _allocator.AllocatePinned(_layout.PlanBytes, "plan mirror");
        if (!options.KeepLogits && _session.ArgmaxVariant is not null)
        {
            long bytes = (long)Limits.MaxSelected * sizeof(int);
            _tokenIds = _allocator.Allocate(bytes, "greedy token ids");
            _download = _allocator.AllocatePinned(bytes, "token id download");
        }
        else
        {
            _download = _allocator.AllocatePinned((long)Limits.MaxSelected * model.VocabSize * sizeof(float), "logits download");
        }

        long total = 0;
        var offsets = new long[model.StateSlots.Count];
        for (int i = 0; i < offsets.Length; i++)
        {
            var slot = model.StateSlots[i];
            offsets[i] = total;
            long count = slot.Recurrent ? options.RecurrentSlots : options.AttentionBlocks;
            total += (((count * slot.ElementsPerBlock * ElementBytes(slot.Dtype)) + 255) / 256) * 256;
        }

        _stateBuffer = _allocator.Allocate(total, "state pools", zero: true);
        _state = new DeviceSpan[offsets.Length];
        for (int i = 0; i < offsets.Length; i++)
        {
            var slot = model.StateSlots[i];
            long count = slot.Recurrent ? options.RecurrentSlots : options.AttentionBlocks;
            _state[i] = _stateBuffer.Span(slot.Dtype, count * slot.ElementsPerBlock, offsets[i]);
        }
    }

    /// <summary>The device and CUDA versions detected before kernel selection.</summary>
    public CudaDeviceInfo DeviceInfo { get; }

    /// <summary>The device's SM.</summary>
    public int Sm => DeviceInfo.Sm;

    /// <summary>The output of the most recent step (diagnostics: the executor path returns only the C2 result).</summary>
    public EagerStepOutput? LastOutput { get; private set; }

    /// <summary>What a plan is checked against.</summary>
    public PlanLimits Limits { get; }

    /// <summary>The device allocator, for the allocation report.</summary>
    public DeviceAllocator Allocator => _allocator;

    /// <summary>The kernel session (variants chosen, launches per op).</summary>
    public CudaOpsSession Session => _session;

    /// <summary>The loaded kernel library's name and registration, for evidence.</summary>
    public KernelLibrary Library => _library;

    /// <summary>The verified weights, after <see cref="LoadWeights"/>.</summary>
    public LoadedWeights? Weights => _loaded;

    /// <summary>The device state pools, in the model's state-slot order (for diagnostics and tests).</summary>
    public IReadOnlyList<DeviceSpan> StatePools => _state;

    /// <summary>Streams the locked checkpoint to the device (see <see cref="ModelWeightLoader"/>).</summary>
    /// <param name="path">The safetensors file.</param>
    /// <param name="locked">Its lock entry.</param>
    /// <exception cref="WeightLoadException">The file does not match the lock or the model.</exception>
    public void LoadWeights(string path, LockedFile locked)
    {
        _session.ResetDecode();
        _loaded?.Dispose();
        _loaded = null;
        _loaded = ModelWeightLoader.Load(path, locked, _model.WeightSlots, _allocator);
        _weights = _loaded.Spans;
        _model.CheckBackend<CudaOps>();
    }

    /// <summary>Runs one step on <see cref="CudaOps"/>.</summary>
    /// <param name="plan">A checked plan.</param>
    /// <returns>The tokens (and logits when kept).</returns>
    public EagerStepOutput Step(ParsedPlan plan) => Step<CudaOps>(plan);

    /// <summary>Runs one step with another backend wrapped around the kernels (a tracing backend over <see cref="CudaOps"/>, for example).</summary>
    /// <typeparam name="TOps">A backend whose ops end in <see cref="CudaOps"/>.</typeparam>
    /// <param name="plan">A checked plan.</param>
    /// <returns>The tokens (and logits when kept).</returns>
    public EagerStepOutput Step<TOps>(ParsedPlan plan)
        where TOps : struct, IRoostOps
    {
        ArgumentNullException.ThrowIfNull(plan);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_loaded is null)
        {
            throw new InvalidOperationException("the weights are not loaded");
        }

        int selected = plan.Selected;
        if (selected > Limits.MaxSelected)
        {
            throw new PlanRejectedException(PlanRejection.TooLarge, $"the download buffer holds {Limits.MaxSelected} rows, requested {selected}");
        }

        _allocator.Select();
        using var bound = _session.Bind();
        var clock = Stopwatch.StartNew();

        bool singleToken = _singleTokenLayout is not null && typeof(TOps) == typeof(CudaOps) &&
            plan.Sequences.Length == 1 && plan.TokenIds.Length == 1 && selected == 1;
        var layout = singleToken ? _singleTokenLayout! : _layout;
        // Plan copy: host mirror, then the copy stream.
        var host = new Span<byte>((void*)_planHost.Address, checked((int)layout.PlanBytes));
        PlanRegionWriter.Fill(host, layout, plan, _model.BlockSize);
        CudaCheck.Runtime(CudaRuntime.cudaMemcpyAsync((void*)_planRegion.Address, (void*)_planHost.Address, (nuint)layout.PlanBytes, CudaRuntime.cudaMemcpyHostToDevice, _streams.Copy), "cudaMemcpyAsync(plan)");
        _streams.ComputeWaitsForCopy();
        ulong uploadNs = Ns(clock);

        // A sequence that starts at position 0 starts from an empty recurrent state.
        for (int b = 0; b < plan.Sequences.Length; b++)
        {
            var s = plan.Sequences[b];
            if (s.PositionOffset == 0 && s.RecurrentSlot >= 0)
            {
                for (int i = 0; i < _state.Length; i++)
                {
                    var slot = _model.StateSlots[i];
                    if (slot.Recurrent)
                    {
                        long bytes = slot.ElementsPerBlock * ElementBytes(slot.Dtype);
                        CudaCheck.Runtime(CudaRuntime.cudaMemsetAsync((void*)(_state[i].Address + (nint)(s.RecurrentSlot * bytes)), 0, (nuint)bytes, _streams.Compute), "cudaMemsetAsync(state)");
                    }
                }
            }
        }

        var input = new EagerForward(
            _arena.Span(DType.U8, layout.ArenaBytes),
            _planRegion.Span(DType.U8, layout.PlanBytes),
            _weights,
            _state,
            singleToken ? 1 : _options.MaxTokens,
            _options.MaxSequences,
            _options.MaxKvBlocks,
            plan.TokenIds.Length,
            selected,
            plan.Sequences.Length,
            plan.KvBlocks);
        _session.SetStepTables(_planRegion.Address, _planHost.Address, layout.PlanBytes);
        clock.Restart();
        if (typeof(TOps) == typeof(CudaOps) && _model is IFixedDecodeModel fixedModel && Sm == 86 &&
            !_session.UseChunkedGdnPrefill && input.MaxSequences == 1 && input.Sequences == 1 &&
            input.Tokens == 1 && input.Selected == 1)
        {
            nint gateScratch = singleToken && fixedModel is ISingleUseGateModel
                ? DecodeProjections.GateScratch(_arena.Address, _arena.Bytes, layout.ArenaBytes)
                : 0;
            _session.Decode(fixedModel, input, gateScratch);
        }
        else
        {
            _model.Forward<TOps>(in input);
        }

        // The existing event orders the download after both the forward and any device-side reduction.
        var logits = _model.Logits(in input);
        nint source = logits.Address;
        long bytesToCopy = (long)selected * _model.VocabSize * sizeof(float);
        if (_tokenIds is not null && selected > 0)
        {
            CudaOps.Argmax(new ArgmaxArgs
            {
                // IEagerModel.Logits may carry the model's declared type. LmHead always writes float32.
                Logits = logits with { Dtype = DType.F32 },
                Ids = _tokenIds.Span(DType.I32, selected),
                Rows = selected,
                Vocab = _model.VocabSize,
            });
            source = _tokenIds.Address;
            bytesToCopy = (long)selected * sizeof(int);
        }

        _streams.CopyWaitsForCompute();
        CudaCheck.Runtime(CudaRuntime.cudaMemcpyAsync((void*)_download.Address, (void*)source, (nuint)bytesToCopy, CudaRuntime.cudaMemcpyDeviceToHost, _streams.Copy), "cudaMemcpyAsync(greedy result)");
        _streams.Synchronize();
        ulong forwardNs = Ns(clock);

        // ForwardNs includes device selection and transfer. SampleNs covers the remaining host work.
        clock.Restart();
        var tokens = new int[selected];
        if (_tokenIds is not null)
        {
            new ReadOnlySpan<int>((void*)_download.Address, selected).CopyTo(tokens);
        }
        else
        {
            fixed (int* pinnedIds = tokens)
            {
                CpuOps.Argmax(new ArgmaxArgs
                {
                    Logits = new DeviceSpan { Address = _download.Address, Length = (ulong)selected * (ulong)_model.VocabSize, Dtype = DType.F32 },
                    Ids = new DeviceSpan { Address = (nint)pinnedIds, Length = (ulong)selected, Dtype = DType.I32 },
                    Rows = selected,
                    Vocab = _model.VocabSize,
                });
            }
        }

        float[]? kept = null;
        if (_options.KeepLogits)
        {
            kept = new float[(long)selected * _model.VocabSize];
            new ReadOnlySpan<float>((void*)_download.Address, kept.Length).CopyTo(kept);
        }

        ulong sampleNs = Ns(clock);
        var timings = new DeviceTimings { UploadNs = uploadNs, ForwardNs = forwardNs, SampleNs = sampleNs, StepNs = uploadNs + forwardNs + sampleNs };
        LastOutput = new EagerStepOutput(tokens, kept, timings);
        return LastOutput;
    }

    /// <summary>Frees everything on the device.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _ = CudaRuntime.cudaSetDevice(_options.Device);
        _streams.Synchronize();
        _session.Dispose();
        _context.Dispose();
        _library.Dispose();
        _loaded?.Dispose();
        _download.Dispose();
        _tokenIds?.Dispose();
        _planHost.Dispose();
        _stateBuffer.Dispose();
        _planRegion.Dispose();
        _arena.Dispose();
        _streams.Dispose();
        _allocator.Dispose();
    }

    private static ulong Ns(Stopwatch clock) => (ulong)(clock.ElapsedTicks * 1_000_000_000L / Stopwatch.Frequency);

    private static long ElementBytes(DType dtype) => dtype switch
    {
        DType.F32 or DType.I32 => 4,
        DType.BF16 or DType.F16 => 2,
        DType.I64 => 8,
        _ => 1,
    };
}
