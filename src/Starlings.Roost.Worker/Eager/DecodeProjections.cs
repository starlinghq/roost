using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Eager;

// During capture, keep the wide projections on the compute stream and put the two
// independent narrow projections on the copy stream. Repeated widths share a GEMM
// workspace and stay ordered on one stream. Any other operation ends the group.
internal sealed class DecodeProjections
{
    private enum Next
    {
        Start,
        Conv,
        Z,
        Gate,
        Narrow,
        Second,
        End,
    }

    private readonly List<DeviceSpan> _reads = [];
    private readonly List<DeviceSpan> _writes = [];
    private Next _next;
    private nint _input;
    private ulong _narrow;
    private long _firstKey;
    private long _secondKey;

    internal bool Active => _next != Next.Start;

    internal bool OnCopy => _next is Next.Second or Next.End;

    internal void Clear()
    {
        _next = Next.Start;
        _reads.Clear();
        _writes.Clear();
    }

    // Gated DeltaNet runs QKV, convolution and Z against A and B. In attention,
    // the two wide projections are query and gate, the two narrow ones key and value.
    internal bool Append<T>(string variant, in T args, long key)
        where T : unmanaged
    {
        if (_next == Next.Conv && variant == "causal-conv1d-cuda" && args is CausalConv1dParams c &&
            c.Tokens == 1 && c.Batch == 1 && c.Channels == 6144 && c.Width == 4 && c.Input.Address == _writes[0].Address)
        {
            _reads.Add(c.Input);
            _reads.Add(c.Weight);
            _reads.Add(c.Bias);
            _reads.Add(c.StateSlots);
            _reads.Add(c.CuSeqlens);
            _writes.Add(c.Output);
            _writes.Add(c.ConvState);
            _next = Next.Z;
            return true;
        }

        if (variant != "gemm-cublaslt" || args is not GemmParams g ||
            g.M != 1 || g.ShapeBucket != 1 || g.K != 1024 || g.TransposeB != 1 || g.TransposeA != 0 ||
            g.A.Dtype != DType.BF16 || g.B.Dtype != DType.BF16 || g.D.Dtype != DType.BF16 ||
            g.Beta != 0 || g.C.Address != 0 || g.Bias.Address != 0 || (Active && _input != g.A.Address))
        {
            return false;
        }

        switch (_next)
        {
            case Next.Start when g.N is 6144 or 2048:
                _input = g.A.Address;
                _firstKey = key;
                _narrow = g.N == 6144 ? 16UL : 512UL;
                _next = g.N == 6144 ? Next.Conv : Next.Gate;
                break;
            case Next.Z or Next.Gate when g.N == 2048:
                _secondKey = key;
                _next = Next.Narrow;
                break;
            case Next.Narrow or Next.Second when g.N == _narrow:
                if (key == _firstKey || key == _secondKey || !Independent(g))
                {
                    return false;
                }

                _next = _next == Next.Narrow ? Next.Second : Next.End;
                return true;
            default:
                return false;
        }

        _reads.Add(g.A);
        _reads.Add(g.B);
        _writes.Add(g.D);
        return true;
    }

    private bool Independent(in GemmParams g)
    {
        foreach (var read in _reads)
        {
            if (Overlaps(read, g.D))
            {
                return false;
            }
        }

        foreach (var write in _writes)
        {
            if (Overlaps(write, g.A) || Overlaps(write, g.B) || Overlaps(write, g.D))
            {
                return false;
            }
        }

        return true;
    }

    private static bool Overlaps(DeviceSpan a, DeviceSpan b)
    {
        if (a.Address == 0 || b.Address == 0)
        {
            return false;
        }

        if ((nuint)a.Address > (nuint)b.Address)
        {
            (a, b) = (b, a);
        }

        // Compare by distance to avoid overflow on a subview of a large allocation.
        ulong distance = (nuint)b.Address - (nuint)a.Address;
        return a.Dtype switch
        {
            DType.BF16 => distance / 2 < a.Length,
            DType.I32 or DType.F32 => distance / 4 < a.Length,
            _ => true,
        };
    }
}
