using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;
using Starlings.Weights;

internal sealed class Settings
{
    internal const int Block = 16;
    internal const int StepTokens = 512;
    internal readonly string Root, Manifest;
    internal readonly bool Cuda;
    internal readonly DenseBundle Bundle;
    internal readonly int Blocks, Slots;
    internal readonly ImmutableArray<byte> Identity;

    internal Settings(string root, string backend, string workerAssembly, int capacity)
    {
        Root = Path.GetFullPath(root);
        Cuda = backend switch
        {
            "cuda" => true,
            "rocm" => false,
            _ => throw new ArgumentException("Expected cuda or rocm.")
        };
        Manifest = DenseBundle.Digest(Path.Combine(Root, DenseBundle.Manifest));
        Bundle = DenseBundle.Open(Root, Manifest);
        string? configured = Environment.GetEnvironmentVariable("ROOST_DENSE_SEQUENCES");
        Slots = configured == null ? 1 : int.Parse(configured, System.Globalization.CultureInfo.InvariantCulture);
        if (Slots is < 1 or > 4 || (Slots > 1 && Bundle.Profile.Family != Gemma4Unified.Group32))
        {
            throw new ArgumentException("Multiple sequence slots require Gemma Unified group-32 weights and at most four slots.");
        }

        Blocks = (capacity == 0 ? Math.Min(Bundle.Profile.Context, 4096) : capacity) / Block;
        if (Blocks < 1 || Blocks * Block > Math.Min(Bundle.Profile.Context, 65536) || capacity % Block != 0)
        {
            throw new ArgumentException("Context must fit the model and be a multiple of 16, up to 65536.");
        }

        // Bind the worker's compiled code, chosen runtime, geometry and complete model lock to C8.
        string runtime = Cuda ? "Starlings.Runtime.Cuda.dll" : "Starlings.Runtime.Rocm.dll";
        string directory = Path.GetDirectoryName(workerAssembly)!;
        string digest = DenseBundle.Digest(workerAssembly) + DenseBundle.Digest(Path.Combine(directory, runtime))
            + DenseBundle.Digest(Path.Combine(directory, "Starlings.Weights.dll"))
            + DenseBundle.Digest(Path.Combine(directory, "Starlings.Quantization.dll"));
        Identity = [.. SHA256.HashData(Encoding.UTF8.GetBytes(
            FormattableString.Invariant($"{backend}:{Blocks}:{Slots}:{Manifest}:{digest}")))];
    }
}
