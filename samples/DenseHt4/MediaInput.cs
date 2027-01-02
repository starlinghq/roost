using System.Runtime.InteropServices;
using Starlings.Weights;

// Only decoded pixels and PCM cross the host/worker boundary. The host
// chooses the paths and associates each payload with one allocated handle.
internal sealed record MediaInput(int Kind, int Width, int Height, int Milliseconds, byte[] Bytes)
{
    internal const string DirectoryKey = "ROOST_DENSE_MEDIA";
    internal const int Limit = 16 << 20;
    internal const int Items = 32;

    internal GemmaMedia Prepare()
    {
        if (Kind == GemmaMedia.AudioToken && Bytes.Length % 2 == 0 && Bytes.Length <= 960000)
        {
            var pcm = MemoryMarshal.Cast<byte, short>(Bytes);
            var samples = new float[pcm.Length];
            for (int i = 0; i < samples.Length; i++)
            {
                samples[i] = pcm[i] / 32768f;
            }

            return GemmaMedia.Audio(samples);
        }

        return Kind switch
        {
            GemmaMedia.ImageToken => GemmaMedia.Image(Bytes, Width, Height),
            GemmaMedia.VideoToken => GemmaMedia.VideoFrame(Bytes, Width, Height, TimeSpan.FromMilliseconds(Milliseconds)),
            _ => throw new InvalidDataException("Unknown media kind."),
        };
    }

    internal static string Name(string root, ulong handle) =>
        Path.Combine(root, FormattableString.Invariant($"{handle:x16}.media"));

    internal static void Save(string path, List<MediaInput> items)
    {
        using var writer = new BinaryWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None));
        writer.Write(items.Count);
        foreach (var item in items)
        {
            writer.Write(item.Kind);
            writer.Write(item.Width);
            writer.Write(item.Height);
            writer.Write(item.Milliseconds);
            writer.Write(item.Bytes.Length);
            writer.Write(item.Bytes);
        }
    }

    internal static Queue<MediaInput> Load(string? root, ulong handle)
    {
        var queue = new Queue<MediaInput>();
        if (string.IsNullOrEmpty(root) || !File.Exists(Name(root, handle)))
        {
            return queue;
        }

        using var reader = new BinaryReader(File.OpenRead(Name(root, handle)));
        int count = reader.ReadInt32();
        if (count is < 1 or > Items)
        {
            throw new InvalidDataException("Invalid media count.");
        }

        int remaining = Limit;
        for (int i = 0; i < count; i++)
        {
            int kind = reader.ReadInt32(), width = reader.ReadInt32(), height = reader.ReadInt32();
            int ms = reader.ReadInt32(), length = reader.ReadInt32();
            if (length < 1 || length > remaining)
            {
                throw new InvalidDataException("Invalid media length.");
            }

            var bytes = new byte[length];
            reader.BaseStream.ReadExactly(bytes);
            queue.Enqueue(new(kind, width, height, ms, bytes));
            remaining -= length;
        }

        if (reader.BaseStream.Position != reader.BaseStream.Length)
        {
            throw new InvalidDataException("Unexpected media data.");
        }

        return queue;
    }
}
