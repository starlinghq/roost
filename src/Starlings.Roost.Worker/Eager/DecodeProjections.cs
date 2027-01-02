using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Eager;

// During capture, keep the wide projections on the compute stream and put the two
// independent narrow projections on the copy stream. Repeated widths share a GEMM
// workspace and stay ordered on one stream. A recurrent group may also compute
// single-use gates on the copy stream before the delta rule joins the two paths.
internal sealed class DecodeProjections(nint gateScratch = 0)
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
        Gates,
    }

    private readonly List<DeviceSpan> _reads = [];
    private readonly List<DeviceSpan> _writes = [];
    private Next _next;
    private nint _input;
    private ulong _narrow;
    private long _firstKey;
    private long _secondKey;

    private nint _a;
    private nint _b;
    private nint _g;
    private nint _beta;

    internal bool GatesPending => _next == Next.Gates;

    internal bool Active => _next != Next.Start;

    internal bool OnCopy => _next is Next.Second or Next.End or Next.Gates;

    // Use the last aligned 256 bytes of the existing arena only when the one-token
    // layout leaves them entirely unused. Each output gets a separate 128-byte slot.
    internal static nint GateScratch(nint arena, long bytes, long used) =>
        arena != 0 && used >= 0 && bytes >= 256 && used <= bytes - 256
            ? arena + checked((nint)(bytes - 256))
            : 0;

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

                if (_next == Next.Narrow)
                {
                    _a = g.D.Address;
                    _next = Next.Second;
                }
                else
                {
                    _b = g.D.Address;
                    _next = Next.End;
                }

                return true;
            default:
                return false;
        }

        _reads.Add(g.A);
        _reads.Add(g.B);
        _writes.Add(g.D);
        return true;
    }

    // The usual G output aliases the shared projection input. Redirect both gate
    // outputs so the wide projections can still read that input on compute.
    internal bool TryGates(string variant, ref GatedDeltaRuleGatesParams p)
    {
        if (gateScratch == 0 || _next != Next.End || _narrow != 16 || variant != "gated-delta-rule-gates-cuda" ||
            p.Tokens != 1 || p.VHeads != 16 || p.A.Address != _a || p.B.Address != _b ||
            p.A.Dtype != DType.BF16 || p.B.Dtype != DType.BF16 || p.A.Length != 16 || p.B.Length != 16 ||
            !GateRows(p.G, p.Beta))
        {
            return false;
        }

        // A and B are the two preceding narrow outputs, already checked against
        // all wide writes. The gate parameters must also be independent of those writes.
        foreach (var write in _writes)
        {
            if (Overlaps(write, p.ALog) || Overlaps(write, p.DtBias))
            {
                return false;
            }
        }

        _g = p.G.Address;
        _beta = p.Beta.Address;
        p.G.Address = gateScratch;
        p.Beta.Address = gateScratch + 128;
        _next = Next.Gates;
        return true;
    }

    internal void ConsumeGates(ref GatedDeltaRuleParams p)
    {
        if (!GatesPending || p.Tokens != 1 || p.Batch != 1 || p.VHeads != 16 ||
            p.G.Address != _g || p.Beta.Address != _beta || !GateRows(p.G, p.Beta))
        {
            throw new InvalidOperationException("The delta rule did not consume the captured gate rows");
        }

        p.G.Address = gateScratch;
        p.Beta.Address = gateScratch + 128;
        _next = Next.End;
    }

    private static bool GateRows(DeviceSpan g, DeviceSpan beta) =>
        g.Address != 0 && g.Dtype == DType.F32 && g.Length == 16 &&
        beta.Address != 0 && beta.Dtype == DType.BF16 && beta.Length == 16 && !Overlaps(g, beta);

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
