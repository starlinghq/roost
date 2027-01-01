using System.Buffers.Binary;
using System.Text.Json;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm;

// Standard PEFT dense LoRA only. Normalize the small adapter tensors to fp32 once on the CPU.
internal sealed record AdapterPair(string Name, int Rank, float Scale, float[] A, float[] B);

internal static class Peft
{
    private static readonly JsonDocumentOptions Options = new() { AllowDuplicateProperties = false };

    private static string Canonical(string name)
    {
        foreach (string prefix in new[] { "base_model.model.", "model.", "language_model." })
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                name = name[prefix.Length..];
            }
        }

        return name;
    }

    private static (int Rank, float Scale) Config(AdapterFile file)
    {
        using var config = JsonDocument.Parse(AdapterFile.Verified(file.Config, file.ConfigHash), Options);
        var root = config.RootElement;
        int rank = root.GetProperty("r").GetInt32();
        float alpha = root.GetProperty("lora_alpha").GetSingle();
        if (root.GetProperty("peft_type").GetString() != "LORA" || rank is < 1 or > 256 || !float.IsFinite(alpha)
            || (root.TryGetProperty("bias", out var bias) && bias.GetString() != "none"))
        {
            throw new InvalidDataException("Expected dense PEFT LoRA with rank 1..256, finite alpha and no bias.");
        }

        foreach (string name in new[] { "fan_in_fan_out", "use_dora", "use_rslora", "lora_bias", "use_qalora",
            "rank_pattern", "alpha_pattern", "modules_to_save", "layer_replication", "target_parameters",
            "trainable_token_indices", "alora_invocation_tokens", "megatron_config", "arrow_config" })
        {
            if (root.TryGetProperty(name, out var value) && value.ValueKind is not (JsonValueKind.False or JsonValueKind.Null)
                && !(value.ValueKind == JsonValueKind.Object && !value.EnumerateObject().Any())
                && !(value.ValueKind == JsonValueKind.Array && value.GetArrayLength() == 0))
            {
                throw new InvalidDataException($"Unsupported PEFT option {name}.");
            }
        }

        return (rank, alpha / rank);
    }

    private static float[] Read(JsonElement descriptor, ReadOnlySpan<byte> payload, int rows, int cols,
        List<(long Start, long End)> ranges)
    {
        var shape = descriptor.GetProperty("shape");
        var offsets = descriptor.GetProperty("data_offsets");
        string dtype = descriptor.GetProperty("dtype").GetString() ?? "";
        int width = dtype switch
        {
            "F32" => 4,
            "F16" or "BF16" => 2,
            _ => throw new InvalidDataException($"Unsupported adapter dtype {dtype}."),
        };
        if (shape.GetArrayLength() != 2 || shape[0].GetInt32() != rows || shape[1].GetInt32() != cols
            || offsets.GetArrayLength() != 2)
        {
            throw new InvalidDataException("Invalid adapter tensor shape.");
        }

        long start = offsets[0].GetInt64(), end = offsets[1].GetInt64();
        int length = checked(rows * cols);
        if (start < 0 || start > end || end > payload.Length || end - start != (long)length * width
            || ranges.Any(r => r.Start < end && start < r.End))
        {
            throw new InvalidDataException("Invalid or overlapping adapter tensor offsets.");
        }

        ranges.Add((start, end));
        var data = payload[(int)start..(int)end];
        var result = new float[length];
        for (int i = 0; i < length; ++i)
        {
            var bytes = data[(i * width)..];
            float value = width == 4 ? BinaryPrimitives.ReadSingleLittleEndian(bytes)
                : dtype == "F16" ? (float)BinaryPrimitives.ReadHalfLittleEndian(bytes)
                : BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes) << 16);
            result[i] = float.IsFinite(value) ? value : throw new InvalidDataException("Nonfinite adapter coefficient.");
        }

        return result;
    }

    internal static List<AdapterPair> Load(AdapterFile file, Func<string, (int K, int N)> geometry)
    {
        var (rank, scale) = Config(file);
        byte[] data = AdapterFile.Verified(file.Weights, file.WeightsHash);
        long header = BinaryPrimitives.ReadInt64LittleEndian(data);
        if (header is < 2 or > 8388608 || header > data.Length - 8)
        {
            throw new InvalidDataException("Invalid safetensors header extent.");
        }

        using var json = JsonDocument.Parse(data.AsMemory(8, (int)header), Options);
        var payload = data.AsSpan(8 + (int)header);
        var pairs = new Dictionary<string, AdapterPair>(StringComparer.Ordinal);
        var ranges = new List<(long Start, long End)>();
        const string Left = ".lora_A.weight", Right = ".lora_B.weight";
        foreach (var item in json.RootElement.EnumerateObject())
        {
            if (item.Name == "__metadata__")
            {
                continue;
            }

            bool left = item.Name.EndsWith(Left, StringComparison.Ordinal);
            if (!left && !item.Name.EndsWith(Right, StringComparison.Ordinal))
            {
                throw new InvalidDataException($"Unsupported tensor {item.Name}.");
            }

            string name = Canonical(item.Name[..^Left.Length]);
            var (k, n) = geometry(name);
            if (!pairs.TryGetValue(name, out var pair))
            {
                pair = new AdapterPair(name, rank, scale, [], []);
            }

            if ((left ? pair.A : pair.B).Length != 0)
            {
                throw new InvalidDataException($"Duplicate projection {name}.");
            }

            pairs[name] = left
                ? pair with { A = Read(item.Value, payload, rank, k, ranges) }
                : pair with { B = Read(item.Value, payload, n, rank, ranges) };
        }

        if (pairs.Count == 0 || pairs.Values.Any(p => p.A.Length == 0 || p.B.Length == 0)
            || ranges.Sum(r => r.End - r.Start) != payload.Length)
        {
            throw new InvalidDataException("Missing LoRA pair or unclaimed tensor data.");
        }

        return [.. pairs.Values];
    }
}
