using Starlings.Roost.Abi;
using Starlings.Roost.Ops;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm;

internal sealed partial class Qwen4
{
    private sealed record Factor(DeviceSpan A, DeviceSpan B, int Rank, float Scale);
    private readonly List<Dictionary<string, List<Factor>>> _selections = [];
    private DeviceSpan _index, _scratch;
    private Dictionary<string, List<Factor>>? _adapted;

    private void LoadAdapters(AdapterCatalog catalog)
    {
        if (catalog.Files.Count == 0)
        {
            return;
        }

        _index = _gpu.Allocate(1, DType.I32);
        _gpu.SelectAdapters(_index, [0], 1);
        _scratch = Alloc(256);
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

            _selections.Add(targets);
        }
    }

    private void ApplyAdapter(string name, in Ht4Matrix matrix, DeviceSpan input, DeviceSpan output)
    {
        if (_adapted is null || !_adapted.TryGetValue(name, out var factors))
        {
            return;
        }

        foreach (var f in factors)
        {
            _gpu.LoraShrink(new LoraShrinkArgs
            {
                Input = input, LoraA = f.A, Indices = _index, Output = _scratch,
                Rows = 1, K = matrix.K, Rank = f.Rank, Scale = f.Scale, DType = DType.F32,
            });
            _gpu.LoraExpand(new LoraExpandArgs
            {
                Input = _scratch, LoraB = f.B, Indices = _index, Output = output,
                Rows = 1, N = matrix.N, Rank = f.Rank, DType = DType.F32,
            });
        }
    }
}
