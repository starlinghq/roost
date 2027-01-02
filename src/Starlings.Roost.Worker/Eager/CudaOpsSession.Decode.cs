using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Cuda;
using Starlings.Roost.Ops;

namespace Starlings.Roost.Worker.Eager;

/// <summary>
/// A binding whose one-token forward is fixed for the worker lifetime. All changing inputs must
/// come from device tables, except for the active page count passed to paged attention. The forward
/// must have no host side effects and must not switch weights, buffers, layouts or adapters.
/// </summary>
public interface IFixedDecodeModel : IEagerModel
{
}

/// <summary>
/// A fixed decode binding where each GatedDeltaRuleGates produces two temporary rows
/// consumed only by the immediately following GatedDeltaRule. During capture the worker
/// may put those rows outside the one-token layout and reuse them after that call.
/// </summary>
public interface ISingleUseGateModel : IFixedDecodeModel
{
}

public sealed unsafe partial class CudaOpsSession
{
    private DecodeGraph? _decode;
    private bool _warming;
    private bool _replaying;
    private bool _unsupported;

    /// <summary>Single-token forwards replayed, excluding warm-up and initial capture.</summary>
    public long DecodeReplays { get; private set; }

    internal WorkerStreams? CaptureStreams { get; init; }

    internal int CapturedParallelProjections { get; private set; }

    internal int CapturedParallelGates { get; private set; }

    internal DecodeGraph? Recording { get; private set; }

    // Only the owning worker calls this, always with the same arena, layout and plan region.
    internal void Decode(IFixedDecodeModel model, in EagerForward input, nint gateScratch)
    {
        if (_decode is not null && !_decode.Matches(input))
        {
            ResetDecode();
        }

        if (_unsupported)
        {
            model.Forward<CudaOps>(input);
            return;
        }

        try
        {
            if (_decode is null)
            {
                // Warm the actual variants and their plans before the first capture.
                _warming = true;
                model.Forward<CudaOps>(input);
                _warming = false;
                if (!_unsupported)
                {
                    nuint free, total;
                    CudaCheck.Runtime(CudaRuntime.cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
                    var warmed = new DecodeGraph(this, input, gateScratch);
                    if (_allocator.TryReserveDecodeGraph(free))
                    {
                        _decode = warmed;
                    }
                    else
                    {
                        _unsupported = true;
                    }
                }
            }
            else if (!_decode.Ready)
            {
                Recording = _decode;
                _decode.Begin();
                model.Forward<CudaOps>(input);
                _decode.End();
                Recording = null;
            }
            else
            {
                _replaying = true;
                _decode.Replay(input.KvBlocks);
                _replaying = false;
                DecodeReplays++;
            }
        }
        catch
        {
            // Some pieces may already have updated state. Never retry this step in eager mode.
            ResetDecode();
            throw;
        }
    }

    internal void ResetDecode()
    {
        _warming = false;
        _replaying = false;
        CapturedParallelProjections = 0;
        CapturedParallelGates = 0;
        _unsupported = false;
        Recording = null;
        if (_decode is not null)
        {
            _decode.Dispose();
            _allocator.ReleaseDecodeGraph();
            _decode = null;
            foreach (var entry in _workspaces.Values)
            {
                entry.Captured = false;
            }
        }
    }

    // The CUDA graphs retain pointers to workspaces, model tensors and the worker's plan tables.
    // Attention plans depend on the host mirror, so they run normally between graph launches.
    internal sealed class DecodeGraph(CudaOpsSession owner, in EagerForward input, nint gateScratch) : IDisposable
    {
        private readonly DeviceSpan[] _weights = input.Weights.ToArray();
        private readonly DeviceSpan[] _state = input.State.ToArray();
        private readonly List<nint> _graphs = [];
        private readonly List<PagedAttentionArgs> _attention = [];
        private readonly Dictionary<OpId, long> _counts = [];
        private readonly DecodeProjections _projections = new(gateScratch);
        private bool _capturing;

        internal bool Ready => _graphs.Count != 0;

        internal bool Matches(in EagerForward current) =>
            MemoryMarshal.AsBytes(current.Weights).SequenceEqual(MemoryMarshal.AsBytes(_weights.AsSpan())) &&
            MemoryMarshal.AsBytes(current.State).SequenceEqual(MemoryMarshal.AsBytes(_state.AsSpan()));

        internal void Count(OpId op) => _counts[op] = _counts.GetValueOrDefault(op) + 1;

        // No plan or result copies are submitted while recording a piece.
        // Capture the fork and join as graph edges. Replay still launches on compute.
        internal nint CaptureStream<T>(string variant, ref T args, long key)
            where T : unmanaged
        {
            if (!_capturing || owner.CaptureStreams is not { } streams)
            {
                return owner.Stream;
            }

            // The producer and consumer receive the same temporary addresses. The
            // consumer runs on compute after the normal join, before scratch is reused.
            if (args is GatedDeltaRuleGatesParams gates && _projections.TryGates(variant, ref gates))
            {
                args = (T)(object)gates;
                owner.CapturedParallelGates++;
                return streams.Copy;
            }

            if (_projections.GatesPending && args is GatedDeltaRuleParams delta)
            {
                _projections.ConsumeGates(ref delta);
                args = (T)(object)delta;
                Join();
                return owner.Stream;
            }

            bool active = _projections.Active;
            if (!_projections.Append(variant, args, key))
            {
                Join();
                return owner.Stream;
            }

            if (!active)
            {
                streams.CopyWaitsForCompute();
            }

            if (!_projections.OnCopy)
            {
                return owner.Stream;
            }

            owner.CapturedParallelProjections++;
            return streams.Copy;
        }

        private void Join()
        {
            if (_projections.GatesPending)
            {
                throw new InvalidOperationException("The captured gate rows must be consumed by the next delta rule");
            }

            if (_projections.Active)
            {
                owner.CaptureStreams!.ComputeWaitsForCopy();
                _projections.Clear();
            }
        }

        internal void BeforeAttention(in PagedAttentionArgs args)
        {
            End();
            _attention.Add(args);
        }

        internal void Begin()
        {
            CudaCheck.Runtime(CudaRuntime.cudaStreamBeginCapture(owner.Stream, CudaRuntime.cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
            _capturing = true;
        }

        internal void End()
        {
            Join();
            nint graph = 0;
            int status = CudaRuntime.cudaStreamEndCapture(owner.Stream, &graph);
            _capturing = false;
            try
            {
                CudaCheck.Runtime(status, "cudaStreamEndCapture");
                nint executable;
                CudaCheck.Runtime(CudaRuntime.cudaGraphInstantiate(&executable, graph, 0), "cudaGraphInstantiate");
                _graphs.Add(executable);
                // Capture records work without executing it. Run the new piece exactly once.
                CudaCheck.Runtime(CudaRuntime.cudaGraphLaunch(executable, owner.Stream), "cudaGraphLaunch");
            }
            finally
            {
                if (graph != 0)
                {
                    _ = CudaRuntime.cudaGraphDestroy(graph);
                }
            }
        }

        internal void Replay(int pages)
        {
            for (int i = 0; i < _graphs.Count; i++)
            {
                CudaCheck.Runtime(CudaRuntime.cudaGraphLaunch(_graphs[i], owner.Stream), "cudaGraphLaunch");
                if (i < _attention.Count)
                {
                    var args = _attention[i];
                    args.KvIndices.Length = (ulong)pages;
                    CudaOps.PagedAttention(args);
                }
            }

            foreach (var (op, count) in _counts)
            {
                owner._launches[op] += count;
            }
        }

        public void Dispose()
        {
            if (_capturing)
            {
                nint graph = 0;
                _ = CudaRuntime.cudaStreamEndCapture(owner.Stream, &graph);
                if (graph != 0)
                {
                    _ = CudaRuntime.cudaGraphDestroy(graph);
                }

                _capturing = false;
            }

            foreach (nint executable in _graphs)
            {
                _ = CudaRuntime.cudaGraphExecDestroy(executable);
            }

            _graphs.Clear();
        }
    }
}
