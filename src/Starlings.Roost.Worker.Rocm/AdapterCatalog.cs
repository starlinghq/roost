using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;

namespace Starlings.Roost.Strix;

// Only the operator's startup catalog can name local directories. The network sees model IDs.
internal sealed record AdapterFile(string Config, string Weights, byte[] ConfigHash, byte[] WeightsHash)
{
    internal static AdapterFile Open(string root, string name)
    {
        if (name.Length is < 1 or > 96 || name.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not '-' and not '_'))
        {
            throw new InvalidDataException("Invalid adapter directory name.");
        }

        string config = Path.Combine(root, name, "adapter_config.json");
        string weights = Path.Combine(root, name, "adapter_model.safetensors");
        if (new FileInfo(config).Length is < 2 or > 1048576 || new FileInfo(weights).Length is < 10 or > 1073741824)
        {
            throw new InvalidDataException("Invalid adapter file size.");
        }

        return new(config, weights, [.. Qwen4Assets.Digest(config)], [.. Qwen4Assets.Digest(weights)]);
    }

    internal static byte[] Verified(string path, byte[] expected)
    {
        byte[] data = File.ReadAllBytes(path);
        if (!SHA256.HashData(data).AsSpan().SequenceEqual(expected))
        {
            throw new InvalidDataException("Adapter file changed after catalog creation.");
        }

        return data;
    }
}

internal sealed class AdapterCatalog
{
    internal List<string> Models { get; } = [];
    internal List<string[]> Selections { get; } = [];
    internal Dictionary<string, AdapterFile> Files { get; } = new(StringComparer.Ordinal);
    internal ImmutableArray<byte> Manifest { get; }

    internal AdapterCatalog(string assembly, string? root)
    {
        var binary = Qwen4Assets.Digest(assembly);
        if (root is null)
        {
            Manifest = binary;
            return;
        }

        string path = Path.Combine(root, "roost.json");
        if (new FileInfo(path).Length is < 2 or > 65536)
        {
            throw new InvalidDataException("Invalid adapter catalog size.");
        }

        byte[] data = File.ReadAllBytes(path);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(binary.AsSpan());
        hash.AppendData(SHA256.HashData(data));
        using var document = JsonDocument.Parse(data, new JsonDocumentOptions { AllowDuplicateProperties = false });
        foreach (var selection in document.RootElement.EnumerateObject())
        {
            if (string.IsNullOrWhiteSpace(selection.Name) || selection.Name.Length > 128 || selection.Name == Qwen4Assets.Name
                || Models.Count >= 64 || selection.Value.GetArrayLength() is < 1 or > 16)
            {
                throw new InvalidDataException("Invalid adapter selection.");
            }

            var names = selection.Value.EnumerateArray().Select(v => v.GetString() ?? "").ToArray();
            if (names.Distinct(StringComparer.Ordinal).Count() != names.Length)
            {
                throw new InvalidDataException("Repeated adapter in a selection.");
            }

            foreach (string name in names)
            {
                if (!Files.ContainsKey(name))
                {
                    if (Files.Count >= 32)
                    {
                        throw new InvalidDataException("Too many adapters.");
                    }

                    var file = AdapterFile.Open(root, name);
                    Files.Add(name, file);
                    hash.AppendData(file.ConfigHash);
                    hash.AppendData(file.WeightsHash);
                }
            }

            Models.Add(selection.Name);
            Selections.Add(names);
        }

        Manifest = [.. hash.GetHashAndReset()];
    }
}
