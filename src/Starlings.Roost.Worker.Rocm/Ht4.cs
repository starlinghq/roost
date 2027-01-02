using System.Runtime.InteropServices;
using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm;

internal readonly record struct Ht4Matrix(DeviceSpan Packed, DeviceSpan Left, DeviceSpan Right,
    int K, int N, int Experts, bool GateUp, bool InterleavedBands);

internal sealed unsafe partial class HipSession
{
    private readonly nint _deltaInputs, _deltaRotate;
    private readonly nint _htIn, _htScatter, _mixRotate;
    private readonly nint[] _htJoint;
    private readonly nint _htDot, _pairWeights;
    private readonly nint _htGrouped, _htVerifyGroup;
    private readonly nint _htWmma, _htGateGrid, _htDownGrid, _htGateBoth, _finishExperts;
    private readonly nint _htOut;
    private readonly nint _routeScale, _bundle, _windowPlan;
    private readonly nint _htPrompt, _htDense2, _htDense3, _htDense4, _htDense5, _htDense6, _htDense7;

    [StructLayout(LayoutKind.Sequential)]
    private struct Ht4Params
    {
        internal nint Input, Packed, Left, Right, Experts, Rotated, Partial, Output;
        internal int K, N, Splits, GateUp, Count, Active;
        internal nint Groups;
        internal int Rows, Bands;
    }

    private DeviceSpan PutBytes(byte[] bytes)
    {
        var buffer = Allocate((ulong)bytes.Length, DType.U8);
        Upload<byte>(buffer, bytes);
        return buffer;
    }

    internal Ht4Matrix LoadHt4(HgnFile file, string name)
    {
        string weight = name + ".weight";
        var entry = file[weight];
        if (entry.Storage != 16 || entry.Codec != 0x1308 || entry.Shape.Length is not (2 or 3))
        {
            throw new InvalidDataException($"Expected an RDNA pk16 HT4 matrix for {name}.");
        }

        bool gateUp = name.EndsWith(".experts.gate_up_proj", StringComparison.Ordinal);
        string left = gateUp ? name[..^".gate_up_proj".Length] + ".su" : name + ".suh";
        string right = name + ".svh";
        int k = entry.Shape[^1], n = entry.Shape[^2];
        int experts = entry.Shape.Length == 3 ? entry.Shape[0] : 1;
        if ((gateUp && (n != 1024 || k != 2048 || experts != 256))
            || file[left].Storage != 2 || file[right].Storage != 2
            || file[left].Bytes != 2L * k * (gateUp ? 1 : experts) || file[right].Bytes != 2L * n * experts)
        {
            throw new InvalidDataException($"Invalid HT4 scale vectors for {name}.");
        }

        bool interleave = !gateUp;
        byte[] source = file.Read(weight);
        var packed = interleave ? InterleaveBands(source, n, k, experts) : source;
        var gpu = PutBytes(packed);
        Enqueue(_pairWeights, (uint)packed.Length / 1024, 1, gpu.Address);
        return new Ht4Matrix(gpu, PutBytes(file.Read(left)), PutBytes(file.Read(right)),
            k, n, experts, gateUp, interleave);
    }

    private static byte[] InterleaveBands(byte[] source, int n, int k, int experts)
    {
        if (n % 128 != 0 || k % 16 != 0)
        {
            throw new InvalidDataException("Invalid dense HT4 tiling.");
        }

        // Preserve the expert stride. Reorder whole tiles inside each
        // matrix without changing any circular trellis boundaries.
        const int Bytes = 128 * 16 / 2;
        int bands = n / 128, tiles = k / 16;
        if (bands <= 0 || tiles <= 0 || experts <= 0 || checked((long)bands * tiles * Bytes * experts) != source.Length)
        {
            throw new InvalidDataException("Invalid matrix tile geometry.");
        }

        byte[] packed = GC.AllocateUninitializedArray<byte>(source.Length);
        int stride = bands * tiles * Bytes;
        for (int start = 0; start < source.Length; start += stride)
        {
            for (int band = 0; band < bands; ++band)
            {
                for (int t = 0; t < tiles; ++t)
                {
                    int src = start + (((band * tiles) + t) * Bytes);
                    int dst = start + (((t * bands) + band) * Bytes);
                    source.AsSpan(src, Bytes).CopyTo(packed.AsSpan(dst, Bytes));
                }
            }
        }

        return packed;
    }

    // One dense vector or one group of active experts. A gate/up stack shares the input vector.
    // Other stacks read one input row per selected expert. Scratch is supplied by the caller.
    internal void Project(in Ht4Matrix matrix, DeviceSpan input, DeviceSpan output, DeviceSpan rotated,
        DeviceSpan partial, int splits, DeviceSpan selected = default, int active = 1, int rows = 1, DeviceSpan groups = default, bool tiles = false) =>
        ProjectCore(matrix, input, output, rotated, partial, splits, selected, active, rows, groups, tiles);

    [StructLayout(LayoutKind.Sequential)]
    private struct ExpertGrid
    {
        internal Ht4Params P;
        internal nint Gate, Up, Shared;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExpertActivation
    {
        internal Ht4Params P;
        internal nint DownLeft, GateRight, UpRight, Shared;
    }

    internal void VerifyExperts(int rows, in Ht4Matrix gate, in Ht4Matrix down, in Ht4Matrix sharedGate,
        in Ht4Matrix sharedUp, in Ht4Matrix sharedDown, DeviceSpan sharedScale, DeviceSpan input, DeviceSpan logits,
        DeviceSpan selected, DeviceSpan weights, DeviceSpan scale, DeviceSpan groups, DeviceSpan rotated,
        DeviceSpan shared, DeviceSpan partial, DeviceSpan result)
    {
        CheckOwner();
        if (gate is not { GateUp: true, Experts: 256, N: 1024, K: 2048, InterleavedBands: false }
            || down is not { GateUp: false, Experts: 256, N: 2048, K: 512, InterleavedBands: true }
            || sharedGate is not { GateUp: false, Experts: 1, N: 512, K: 2048, InterleavedBands: true }
            || sharedUp is not { GateUp: false, Experts: 1, N: 512, K: 2048, InterleavedBands: true }
            || sharedDown is not { GateUp: false, Experts: 1, N: 2048, K: 512, InterleavedBands: true }
            || rows is < 2 or > Qwen4.VerifyRows || shared.Address == rotated.Address
            || shared.Address == partial.Address || shared.Address == input.Address
            || rotated.Address == partial.Address || result.Address == partial.Address || rotated.Address == input.Address)
        {
            throw new ArgumentException("Expected Qwen4 verification experts.");
        }

        ulong count = (ulong)rows;
        Need(input, DType.F32, count * 2048);
        Need(logits, DType.F32, count * 256);
        Need(selected, DType.I32, count * 8);
        Need(groups, DType.I32, count * 8);
        Need(weights, DType.F32, count * 8);
        Need(scale, DType.F32, count);
        Need(sharedScale, DType.U8, 16 * 4 + 2048 / 2 + 2048 / 16);
        Need(rotated, DType.F32, count * 8 * 512);
        Need(shared, DType.F32, count * 2048);
        // Both projections need 8,192 partial sums per route. The shared
        // expert occupies the last slot per row after the eight routed slots.
        Need(partial, DType.F32, count * 9 * 8192);
        Need(result, DType.F32, count * 2048);
        Need(gate.Packed, DType.U8, 256 * 1024 * 1024);
        Need(gate.Right, DType.U8, 256 * 1024 * 2);
        Need(down.Packed, DType.U8, 256 * 2048 * 256);
        Need(down.Right, DType.U8, 256 * 2048 * 2);
        Need(sharedDown.Packed, DType.U8, 2048 * 256);
        Need(sharedDown.Right, DType.U8, 2048 * 2);
        Need(gate.Left, DType.U8, 2048 * 2);
        Need(sharedGate.Left, DType.U8, 2048 * 2);
        Need(down.Left, DType.U8, 256 * 512 * 2);
        Need(sharedDown.Left, DType.U8, 512 * 2);
        Need(sharedGate.Packed, DType.U8, 512 * 1024);
        Need(sharedUp.Packed, DType.U8, 512 * 1024);
        Need(sharedGate.Right, DType.U8, 512 * 2);
        Need(sharedUp.Right, DType.U8, 512 * 2);

        // Route and rotate both inputs before reusing partial sums. The
        // loader has checked that the two shared left scales are identical.
        Enqueue(_routeScale, 5, (uint)rows, new Qwen4.Step
        {
            A = logits.Address, B = selected.Address, C = weights.Address, D = input.Address,
            E = sharedScale.Address, F = scale.Address, G = gate.Left.Address, H = rotated.Address,
            I = sharedGate.Left.Address, J = shared.Address,
        });
        Enqueue(rows > 4 ? _windowPlan : _bundle, 1, 1,
            new Qwen4.Step { A = selected.Address, B = groups.Address, T = rows });

        var p = new Ht4Params
        {
            Rows = rows, Packed = gate.Packed.Address, Experts = selected.Address, Groups = groups.Address,
            Rotated = rotated.Address, Partial = partial.Address, Right = gate.Right.Address, Left = down.Left.Address,
            Count = 256, K = 2048, N = 1024, Splits = 8, Active = 8, GateUp = 1,
        };
        uint routes = (uint)(rows * 8);
        uint planes = routes + (uint)(rows + 3) / 4;
        Enqueue(_htGateGrid, 8, 8, new ExpertGrid
        {
            P = p, Gate = sharedGate.Packed.Address, Up = sharedUp.Packed.Address, Shared = shared.Address,
        }, planes, block: 128);
        Enqueue(_htGateBoth, (uint)(rows * 4 + ((rows + 1) / 2)), 1, new ExpertActivation
        {
            P = p, DownLeft = sharedDown.Left.Address, GateRight = sharedGate.Right.Address,
            UpRight = sharedUp.Right.Address, Shared = shared.Address,
        });
        p.Packed = down.Packed.Address;
        p.Right = down.Right.Address;
        p.Bands = 16;
        p.GateUp = 0;
        p.N = 2048;
        p.K = 512;
        p.Splits = 4;
        Enqueue(_htDownGrid, 16, 4, new ExpertGrid
        {
            P = p, Gate = sharedDown.Packed.Address, Shared = shared.Address,
        }, planes, block: 128);
        Enqueue(_finishExperts, 16, (uint)rows, new Qwen4.Step
        {
            A = partial.Address, B = weights.Address, C = partial.Address + (rows * 8 * 8192 * sizeof(float)),
            D = scale.Address, G = selected.Address, H = down.Right.Address,
            E = result.Address, F = sharedDown.Right.Address,
        });
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct DeltaInputs
    {
        internal nint Qkv, Filter, History, Gate, Mixed, Decay, Beta, ProjectionA, ProjectionB, Bias, LogA;
        internal int Position;
    }

    internal void PrepareDelta(DeltaInputs inputs, int rows)
    {
        CheckOwner();
        if (rows is < 2 or > Qwen4.VerifyRows || inputs.Position < 0 || inputs.Position > Qwen4.Capacity - rows)
        {
            throw new ArgumentException("Expected a bounded DeltaNet verification window.");
        }

        Enqueue(_deltaInputs, 72, (uint)rows, inputs);
    }

    internal void DeltaOutput(in Ht4Matrix matrix, DeviceSpan values, DeviceSpan norm, DeviceSpan z,
        DeviceSpan rotated, DeviceSpan partial, DeviceSpan result, int rows)
    {
        CheckOwner();
        if (matrix is not { GateUp: false, Experts: 1, N: 2048, K: 4096 } || rows is < 2 or > Qwen4.VerifyRows)
        {
            throw new ArgumentException("Expected the DeltaNet output projection.");
        }

        Need(values, DType.F32, (ulong)rows * 4096);
        Need(norm, DType.U8, 128 * 2);
        Need(z, DType.F32, (ulong)rows * 4096);
        Need(rotated, DType.F32, (ulong)rows * 4096);
        Need(matrix.Left, DType.U8, 4096 * 2);
        Enqueue(_deltaRotate, 32, (uint)rows, new Qwen4.Step
        {
            A = values.Address, B = norm.Address, C = rotated.Address, D = z.Address, E = matrix.Left.Address, X = 128,
        });
        ProjectCore(matrix, default, result, rotated, partial, 8, default, 1, rows, default, false, consume: true);
    }

    private void ProjectCore(in Ht4Matrix matrix, DeviceSpan input, DeviceSpan output, DeviceSpan rotated,
        DeviceSpan partial, int splits, DeviceSpan selected, int active, int rows, DeviceSpan groups, bool tiles,
        bool consume = false)
    {
        CheckOwner();
        int k = matrix.K, n = matrix.N, count = matrix.Experts;
        if (k <= 0 || k % 128 != 0 || n <= 0 || n % 128 != 0 || active < 1 || active > count
            || rows < 1 || rows > (tiles ? Strix.Qwen4Assets.TileLimit : Qwen4.Chunk) || (long)rows * active > 65535 || splits < 1 || splits > Math.Min(k / 16, 64)
            || (matrix.GateUp && (k != 2048 || n != 1024)))
        {
            throw new ArgumentException("Unsupported HT4 geometry.");
        }

        if (count > 1)
        {
            Need(selected, DType.I32, (ulong)(active * rows));
        }
        else if (selected.Address != 0)
        {
            throw new ArgumentException("Dense matrices have no expert indices.", nameof(selected));
        }

        ulong inputElements = (ulong)k * (uint)(matrix.GateUp ? 1 : active) * (uint)rows;
        ulong resultElements = (ulong)n * (uint)active * (uint)rows;
        Need(matrix.Packed, DType.U8, checked((ulong)k / 2 * (uint)n * (uint)count));
        Need(matrix.Left, DType.U8, checked(2UL * (uint)k * (uint)(matrix.GateUp ? 1 : count)));
        Need(matrix.Right, DType.U8, checked(2UL * (uint)n * (uint)count));
        if (!consume)
        {
            Need(input, DType.F32, inputElements);
        }
        Need(rotated, DType.F32, inputElements);
        Need(partial, DType.F32, resultElements * (uint)splits);
        Need(output, DType.F32, resultElements);

        if (rotated.Address == input.Address || rotated.Address == partial.Address || partial.Address == output.Address)
        {
            throw new ArgumentException("Overlapping HT4 scratch and live buffers.");
        }

        if (groups.Address != 0)
        {
            Need(groups, DType.I32, (ulong)(tiles ? 1 + (18 * (256 + ((rows * active) / 16))) : rows * active));
            if (count != 256 || active != 8)
            {
                throw new ArgumentException("Expected Qwen4 top eight routing.");
            }
        }

        var p = new Ht4Params
        {
            Input = input.Address, Packed = matrix.Packed.Address, Left = matrix.Left.Address, Right = matrix.Right.Address,
            Experts = selected.Address, Rotated = rotated.Address, Partial = partial.Address, Output = output.Address,
            K = k, N = n, Splits = splits, GateUp = matrix.GateUp ? 1 : 0, Count = count, Active = active, Groups = groups.Address, Rows = rows,
            // The draft can project a prefix of a larger interleaved vocabulary.
            // Every input tile still advances by the physical band count.
            Bands = matrix.InterleavedBands ? checked((int)(matrix.Packed.Length / ((ulong)k * 64 * (uint)count))) : 0,
        };
        if (!consume)
        {
            Enqueue(_htIn, (uint)(k + 1023L) / 1024, (uint)(matrix.GateUp ? 1 : active) * (uint)rows, p);
        }

        if (tiles)
        {
            if (count > 1 && groups.Address == 0)
            {
                throw new ArgumentException("Expected a route plan for experts.");
            }

            uint bundles = count > 1 ? 256u + ((uint)(rows * active) / 16) : (uint)(rows + 15) / 16;
            Enqueue(_htWmma, (uint)n / 128, (uint)splits, p, bundles);
        }
        else if (rows is >= 2 and <= 128 && groups.Address != 0
            && (matrix.GateUp ? splits == 8 : (k == 512 && n == 2048 && splits == 4)))
        {
            Enqueue(_htVerifyGroup, (uint)n / 128, (uint)splits, p, (uint)(active * rows));
        }
        else if (count == 1 && rows is 2 or 3 or 5 or 6 or 7)
        {
            Enqueue(rows switch { 2 => _htDense2, 3 => _htDense3, 5 => _htDense5, 6 => _htDense6, _ => _htDense7 }, (uint)n / 128, (uint)splits, p, block: 128);
        }
        else if (count == 1 && rows >= 8 && rows % 4 != 0)
        {
            Enqueue(_htPrompt, (uint)n / 128, (uint)splits, p, (uint)(rows + 3) / 4, block: 128);
        }
        else if (count == 1 && rows % 4 == 0)
        {
            Enqueue(_htDense4, (uint)n / 128, (uint)splits, p, (uint)rows / 4, block: 128);
        }
        else
        {
            Enqueue(groups.Address != 0 ? _htGrouped : _htDot, (uint)n / 128, (uint)splits, p, (uint)(active * rows));
        }

        Enqueue(_htOut, (uint)(n + 1023L) / 1024, (uint)(active * rows), p);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Segment
    {
        internal nint Packed, Right, Output;
        internal int First, N;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Joint
    {
        internal Ht4Params P;
        internal Segment A, B, C, D;
    }

    internal void ProjectTogether(DeviceSpan normalized, DeviceSpan gate, DeviceSpan input, DeviceSpan rotated,
        DeviceSpan partial, int rows,
        Ht4Matrix a, DeviceSpan outA, Ht4Matrix b, DeviceSpan outB,
        Ht4Matrix c = default, DeviceSpan outC = default, Ht4Matrix d = default, DeviceSpan outD = default)
    {
        CheckOwner();
        int n = 0;
        Segment Bind(Ht4Matrix m, DeviceSpan output)
        {
            int first = n;
            if (m.N != 0)
            {
                if (!m.InterleavedBands || m.K != 2048 || m.Experts != 1 || m.N < 0 || m.N % 128 != 0)
                {
                    throw new ArgumentException("Expected a dense HT4 group.");
                }

                Need(m.Packed, DType.U8, (ulong)m.N * 1024);
                Need(m.Right, DType.U8, (ulong)m.N * 2);
                Need(output, DType.F32, (ulong)m.N * (uint)rows);
                n = checked(n + m.N);
            }

            return new Segment { Packed = m.Packed.Address, Right = m.Right.Address, Output = output.Address, First = first, N = m.N };
        }

        if (rows is < 2 or > Qwen4.VerifyRows || a.N == 0 || b.N == 0)
        {
            throw new ArgumentException("Invalid joint verification geometry.");
        }

        var packet = new Joint { A = Bind(a, outA), B = Bind(b, outB), C = Bind(c, outC), D = Bind(d, outD) };
        Need(input, DType.F32, (ulong)rows * 2048);
        Need(a.Left, DType.U8, 4096);
        Need(rotated, DType.F32, (ulong)rows * 2048);
        Need(partial, DType.F32, (ulong)n * (uint)rows * 8);
        packet.P = new Ht4Params
        {
            Input = input.Address, Left = a.Left.Address, Rotated = rotated.Address, Partial = partial.Address,
            K = 2048, N = n, Splits = 8, Count = 1, Active = 1, Rows = rows,
        };
        Need(normalized, DType.F32, (ulong)rows * 8192);
        Need(gate, DType.F32, (ulong)rows * 8192);
        Enqueue(_mixRotate, 2, (uint)rows, new Qwen4.Step
        {
            A = normalized.Address, B = gate.Address, C = input.Address, D = a.Left.Address, E = rotated.Address,
        });
        Enqueue(_htJoint[rows - 2], (uint)n / 128, 8, packet, block: 128);
        Enqueue(_htScatter, (uint)(n + 1023L) / 1024, (uint)rows, packet);
    }
}
