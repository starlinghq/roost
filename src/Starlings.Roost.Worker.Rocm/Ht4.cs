using System.Runtime.InteropServices;
using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm;

internal readonly record struct Ht4Matrix(DeviceSpan Packed, DeviceSpan Left, DeviceSpan Right,
    int K, int N, int Experts, bool GateUp);

internal sealed unsafe partial class HipSession
{
    private readonly nint _htIn;
    private readonly nint _htDot;
    private readonly nint _htGrouped;
    private readonly nint _htWmma;
    private readonly nint _htOut;
    private readonly nint _htDense2, _htDense3, _htDense4, _htDense5, _htDense6;

    [StructLayout(LayoutKind.Sequential)]
    private struct Ht4Params
    {
        internal nint Input, Packed, Left, Right, Experts, Rotated, Partial, Output;
        internal int K, N, Splits, GateUp, Count, Active;
        internal nint Groups;
        internal int Rows;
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

        return new Ht4Matrix(PutBytes(file.Read(weight)), PutBytes(file.Read(left)), PutBytes(file.Read(right)),
            k, n, experts, gateUp);
    }

    // One dense vector or one group of active experts. A gate/up stack shares the input vector.
    // Other stacks read one input row per selected expert. Scratch is supplied by the caller.
    internal void Project(in Ht4Matrix matrix, DeviceSpan input, DeviceSpan output, DeviceSpan rotated,
        DeviceSpan partial, int splits, DeviceSpan selected = default, int active = 1, int rows = 1, DeviceSpan groups = default, bool tiles = false)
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
        Need(input, DType.F32, inputElements);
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
        };
        Enqueue(_htIn, (uint)(k + 1023L) / 1024, (uint)(matrix.GateUp ? 1 : active) * (uint)rows, p);
        if (tiles)
        {
            if (count > 1 && groups.Address == 0)
            {
                throw new ArgumentException("Expected a route plan for experts.");
            }

            uint bundles = count > 1 ? 256u + ((uint)(rows * active) / 16) : (uint)(rows + 15) / 16;
            Enqueue(_htWmma, (uint)n / 128, (uint)splits, p, bundles);
        }
        else if (count == 1 && rows is 2 or 3 or 5 or 6)
        {
            Enqueue(rows switch { 2 => _htDense2, 3 => _htDense3, 5 => _htDense5, _ => _htDense6 }, (uint)n / 128, (uint)splits, p);
        }
        else if (count == 1 && rows % 4 == 0)
        {
            Enqueue(_htDense4, (uint)n / 128, (uint)splits, p, (uint)rows / 4);
        }
        else
        {
            Enqueue(groups.Address != 0 ? _htGrouped : _htDot, (uint)n / 128, (uint)splits, p, (uint)(active * rows));
        }

        Enqueue(_htOut, (uint)(n + 1023L) / 1024, (uint)(active * rows), p);
    }
}
