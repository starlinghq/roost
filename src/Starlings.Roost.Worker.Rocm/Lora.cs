using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Ops;

namespace Starlings.Roost.Worker.Rocm;

internal sealed unsafe partial class HipSession
{
    [StructLayout(LayoutKind.Sequential)]
    private readonly struct LoraParams(nint input, nint weights, nint indices, nint output,
        int width, int rank, int adapters, DType dtype, float scale)
    {
        internal readonly nint Input = input;
        internal readonly nint Weights = weights;
        internal readonly nint Indices = indices;
        internal readonly nint Output = output;
        internal readonly int Width = width;
        internal readonly int Rank = rank;
        internal readonly int Adapters = adapters;
        internal readonly DType DType = dtype;
        internal readonly float Scale = scale;
    }

    private readonly Dictionary<nint, (int Rows, int Adapters)> _indices = [];

    // Publish only validated host selections. A raw upload invalidates the association.
    internal void SelectAdapters(in DeviceSpan indices, ReadOnlySpan<int> selection, int adapters)
    {
        CheckOwner();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(adapters);
        Need(indices, DType.I32, (ulong)selection.Length);
        _indices.Remove(indices.Address);
        foreach (int i in selection)
        {
            if (i < -1 || i >= adapters)
            {
                throw new ArgumentOutOfRangeException(nameof(selection));
            }
        }

        Upload(indices, selection);
        _indices[indices.Address] = (selection.Length, adapters);
    }

    private LoraParams Validate(in DeviceSpan input, in DeviceSpan weights, in DeviceSpan indices, in DeviceSpan output,
        int rows, int width, int rank, DType dtype, bool shrink, float scale)
    {
        CheckOwner();
        if (dtype is not (DType.F32 or DType.F16 or DType.BF16))
        {
            throw new ArgumentOutOfRangeException(nameof(dtype));
        }

        if (rows is < 1 or > 65535 || width <= 0 || rank is < 1 or > 256 || !float.IsFinite(scale))
        {
            throw new ArgumentException("Expected 1..65535 rows, positive width, rank 1..256 and finite scale.");
        }

        Need(indices, DType.I32, (ulong)rows);
        if (!_indices.TryGetValue(indices.Address, out var selection) || selection.Rows != rows)
        {
            throw new ArgumentException("Select adapters for all rows first.", nameof(indices));
        }

        Need(input, dtype, checked((ulong)rows * (uint)(shrink ? width : rank)));
        Need(output, dtype, checked((ulong)rows * (uint)(shrink ? rank : width)));
        Need(weights, dtype, checked((ulong)selection.Adapters * (uint)width * (uint)rank));
        if (input.Address == output.Address || weights.Address == output.Address || output.Address == indices.Address)
        {
            throw new ArgumentException("LoRA output must be disjoint from inputs.", nameof(output));
        }

        return new LoraParams(input.Address, weights.Address, indices.Address, output.Address, width, rank,
            selection.Adapters, dtype, scale);
    }

    internal void LoraShrink(in LoraShrinkArgs a)
    {
        var p = Validate(a.Input, a.LoraA, a.Indices, a.Output, a.Rows, a.K, a.Rank, a.DType, true, a.Scale);
        Enqueue(_shrink, (uint)a.Rank, (uint)a.Rows, p);
    }

    internal void LoraExpand(in LoraExpandArgs a)
    {
        var p = Validate(a.Input, a.LoraB, a.Indices, a.Output, a.Rows, a.N, a.Rank, a.DType, false, 1);
        Enqueue(_expand, ((uint)a.N + 255) / 256, (uint)a.Rows, p);
    }
}
