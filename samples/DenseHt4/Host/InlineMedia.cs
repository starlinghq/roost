using System.Buffers.Binary;
using System.IO.Compression;
using Starlings.Weights;

// A bounded subset of PNG and WAVE. Never resolve a URL or file name.
// Reject unsupported encodings instead of interpreting them as raw pixels.
internal static class InlineMedia
{
    internal static MediaInput Wave(string data)
    {
        byte[] file = Convert.FromBase64String(data);
        using var input = new MemoryStream(file);
        using var reader = new BinaryReader(input);
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual("RIFF"u8) || reader.ReadUInt32() != file.Length - 8 ||
            !reader.ReadBytes(4).AsSpan().SequenceEqual("WAVE"u8))
        {
            throw new InvalidDataException();
        }

        bool format = false;
        byte[]? pcm = null;
        while (input.Position < input.Length)
        {
            ReadOnlySpan<byte> tag = reader.ReadBytes(4);
            int size = reader.ReadInt32();
            long next = input.Position + size + (size & 1);
            if (size < 0 || next > file.Length)
            {
                throw new InvalidDataException();
            }

            if (tag.SequenceEqual("fmt "u8))
            {
                if (format || size < 16 || reader.ReadUInt16() != 1 || reader.ReadUInt16() != 1 ||
                    reader.ReadInt32() != 16000 || reader.ReadInt32() != 32000 ||
                    reader.ReadUInt16() != 2 || reader.ReadUInt16() != 16)
                {
                    throw new InvalidDataException();
                }

                format = true;
            }
            else if (tag.SequenceEqual("data"u8))
            {
                if (!format || pcm != null || size is < 2 or > 960000 || size % 2 != 0)
                {
                    throw new InvalidDataException();
                }

                pcm = reader.ReadBytes(size);
            }

            input.Position = next;
        }

        return new(GemmaMedia.AudioToken, 0, 0, 0, pcm ?? throw new InvalidDataException());
    }

    internal static MediaInput Png(string url, int remaining, int? time = null)
    {
        const string Prefix = "data:image/png;base64,";
        if (!url.StartsWith(Prefix, StringComparison.Ordinal))
        {
            throw new InvalidDataException();
        }

        ReadOnlySpan<byte> file = Convert.FromBase64String(url[Prefix.Length..]);
        if (!file.StartsWith(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }))
        {
            throw new InvalidDataException();
        }

        int w = 0, h = 0, channels = 0;
        bool end = false;
        using var compressed = new MemoryStream();
        file = file[8..];
        while (file.Length >= 12 && !end)
        {
            int size = BinaryPrimitives.ReadInt32BigEndian(file);
            if (size < 0 || size > file.Length - 12 ||
                Crc(file.Slice(4, size + 4)) != BinaryPrimitives.ReadUInt32BigEndian(file[(size + 8)..]))
            {
                throw new InvalidDataException();
            }

            var tag = file.Slice(4, 4);
            var bytes = file.Slice(8, size);
            if (tag.SequenceEqual("IHDR"u8))
            {
                if (size != 13 || w != 0 || bytes[8] != 8 || bytes[9] is not (0 or 2 or 4 or 6)
                    || bytes[10] != 0 || bytes[11] != 0 || bytes[12] != 0)
                {
                    throw new InvalidDataException();
                }

                w = BinaryPrimitives.ReadInt32BigEndian(bytes);
                h = BinaryPrimitives.ReadInt32BigEndian(bytes[4..]);
                channels = 1 + ((bytes[9] & 4) >> 2) + (bytes[9] & 2);
                if (w is < 1 or > 8192 || h is < 1 or > 8192 || w * h * 3 > remaining)
                {
                    throw new InvalidDataException();
                }
            }
            else if (w == 0 || tag.SequenceEqual("tRNS"u8))
            {
                throw new InvalidDataException();
            }
            else if (tag.SequenceEqual("IDAT"u8))
            {
                compressed.Write(bytes);
            }
            else if (tag.SequenceEqual("IEND"u8))
            {
                end = size == 0;
            }
            else if ((tag[0] & 32) == 0 && !tag.SequenceEqual("PLTE"u8))
            {
                throw new InvalidDataException();
            }

            file = file[(size + 12)..];
        }

        if (!end || file.Length != 0 || compressed.Length == 0)
        {
            throw new InvalidDataException();
        }

        compressed.Position = 0;
        using var z = new ZLibStream(compressed, CompressionMode.Decompress);
        byte[] rgb = new byte[w * h * 3], row = new byte[w * channels], prior = new byte[row.Length];
        for (int y = 0; y < h; y++)
        {
            int filter = z.ReadByte();
            z.ReadExactly(row);
            for (int j = 0; j < row.Length; j++)
            {
                int a = j < channels ? 0 : row[j - channels], b = prior[j], c = j < channels ? 0 : prior[j - channels];
                int predictor = filter switch
                {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => (a + b) / 2,
                    4 => Paeth(a, b, c),
                    _ => throw new InvalidDataException(),
                };
                row[j] = unchecked((byte)(row[j] + predictor));
            }

            for (int x = 0; x < w; x++)
            {
                int alpha = channels % 2 == 0 ? row[((x + 1) * channels) - 1] : 255;
                for (int c = 0; c < 3; c++)
                {
                    int color = row[(x * channels) + (channels < 3 ? 0 : c)];
                    rgb[(((y * w) + x) * 3) + c] = (byte)(((color * alpha) + (255 * (255 - alpha)) + 127) / 255);
                }
            }

            (row, prior) = (prior, row);
        }

        if (z.ReadByte() != -1)
        {
            throw new InvalidDataException();
        }

        return new(time.HasValue ? GemmaMedia.VideoToken : GemmaMedia.ImageToken, w, h, time ?? 0, rgb);
    }

    private static int Paeth(int a, int b, int c)
    {
        int x = Math.Abs(b - c), y = Math.Abs(a - c), z = Math.Abs(a + b - (2 * c));
        return x <= y && x <= z ? a : y <= z ? b : c;
    }

    private static uint Crc(ReadOnlySpan<byte> bytes)
    {
        uint crc = uint.MaxValue;
        foreach (byte value in bytes)
        {
            crc ^= value;
            for (int j = 0; j < 8; j++)
            {
                crc = (crc >> 1) ^ ((crc & 1) == 0 ? 0u : 0xedb88320u);
            }
        }

        return ~crc;
    }
}
