using Starlings.Roost.Abi;
using Starlings.Roost.Ops;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm;

internal sealed partial class Qwen4
{
    private sealed record Factor(DeviceSpan A, DeviceSpan B, int Rank, float Scale);
    private sealed record Selection(Dictionary<string, List<Factor>> Targets, bool[] Unfused);
    private readonly List<Selection> _selections = [];
    private readonly DeviceSpan[] _indices = new DeviceSpan[Chunk + 1];
    private DeviceSpan _scratch;
    private Selection? _adapted;

    private void LoadAdapters(AdapterCatalog catalog)
    {
        if (catalog.Files.Count == 0)
        {
            return;
        }

        for (int rows = 1; rows <= Chunk; ++rows)
        {
            _indices[rows] = _gpu.Allocate((ulong)rows, DType.I32);
            _gpu.SelectAdapters(_indices[rows], new int[rows], 1);
        }

        _scratch = Alloc(256 * Chunk);
        var loaded = new Dictionary<string, Dictionary<string, Factor>>(StringComparer.Ordinal);
        DeviceSpan Put(float[] values)
        {
            var device = Alloc(values.Length);
            _gpu.Upload<float>(device, values);
            return device;
        }

        foreach (var (id, file) in catalog.Files)
        {
            var pairs = Peft.Load(file, name =>
            {
                if (!_matrices.TryGetValue(name, out var matrix) || matrix.Experts != 1)
                {
                    throw new InvalidDataException($"No supported dense projection {name}.");
                }

                return (matrix.K, matrix.N);
            });
            loaded.Add(id, pairs.ToDictionary(p => p.Name, p => new Factor(Put(p.A), Put(p.B), p.Rank, p.Scale), StringComparer.Ordinal));
        }

        foreach (string[] selection in catalog.Selections)
        {
            var targets = new Dictionary<string, List<Factor>>(StringComparer.Ordinal);
            foreach (string id in selection)
            {
                foreach (var (name, factor) in loaded[id])
                {
                    if (!targets.TryGetValue(name, out var factors))
                    {
                        factors = [];
                        targets.Add(name, factors);
                    }

                    factors.Add(factor);
                }
            }

            // The joined verifier bypasses Project. Use the ordinary projections
            // in each adapted half-layer, including shared experts. The output
            // head already goes through Project for every verified position.
            bool[] unfused = new bool[80];
            for (int i = 0; i < 40; ++i)
            {
                string layer = $"layers.{i}.";
                unfused[2 * i] = targets.Keys.Any(k => k.StartsWith(layer + "self_attn.", StringComparison.Ordinal)
                    || k.StartsWith(layer + "linear_attn.", StringComparison.Ordinal));
                unfused[(2 * i) + 1] = targets.Keys.Any(k => k.StartsWith(layer + "mlp.", StringComparison.Ordinal));
            }

            _selections.Add(new(targets, unfused));
        }
    }

    private void ApplyAdapter(string name, in Ht4Matrix matrix, DeviceSpan input, DeviceSpan output)
    {
        if (_adapted is null || !_adapted.Targets.TryGetValue(name, out var factors))
        {
            return;
        }

        foreach (var f in factors)
        {
            _gpu.LoraShrink(new LoraShrinkArgs
            {
                Input = input, LoraA = f.A, Indices = _indices[_rows], Output = _scratch,
                Rows = _rows, K = matrix.K, Rank = f.Rank, Scale = f.Scale, DType = DType.F32,
            });
            _gpu.LoraExpand(new LoraExpandArgs
            {
                Input = _scratch, LoraB = f.B, Indices = _indices[_rows], Output = output,
                Rows = _rows, N = matrix.N, Rank = f.Rank, DType = DType.F32,
            });
        }
    }
}
