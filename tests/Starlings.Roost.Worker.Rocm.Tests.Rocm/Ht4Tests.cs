using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class Ht4Tests
{
    // Full pk16 table digest from the documented converter's interoperability test.
    private static float[] Codebook()
    {
        var table = new float[65536];
        double mul = (double)BitConverter.UInt16BitsToHalf(0x1eee);
        double add = (double)BitConverter.UInt16BitsToHalf(0xc931);
        for (int i = 0; i < table.Length; i++)
        {
            int a = (i * 0x8d27) & 65535;
            int b = (i * 0xb27b) & 65535;
            int sum = 1024 + (a & 255) + (a >> 8) + (b & 255) + (b >> 8);
            table[i] = (float)(Half)((sum * mul) + add);
        }

        string digest = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(table.AsSpan())));
        if (digest != "ade0660331911cce1d09f12e9d687a91092e28755a67308db6535ef8ebdb1b9c")
        {
            throw new InvalidDataException("pk16 table mismatch.");
        }

        return table;
    }

    private static void CheckDraftPacking(HipSession gpu)
    {
        const int Elements = 3 * 2048;
        const int Header = 16 * sizeof(float);
        byte[] source = new byte[Header + (Elements / 2) + (Elements / 16)];
        new Random(932).NextBytes(source);
        var buffer = gpu.Allocate((ulong)source.Length, DType.U8);
        gpu.Upload<byte>(buffer, source);
        gpu.Enqueue(gpu.Lookup("mtp_repack"), Elements / 2048, 1, buffer.Address);
        byte[] packed = new byte[source.Length];
        gpu.Download<byte>(buffer, packed);
        const int Scales = Header + (Elements / 2);
        if (!packed.AsSpan(0, Header).SequenceEqual(source.AsSpan(0, Header))
            || !packed.AsSpan(Scales).SequenceEqual(source.AsSpan(Scales)))
        {
            throw new InvalidDataException("Draft expert codebook or scales changed.");
        }

        for (int i = 0; i < Elements; ++i)
        {
            int index = (i & ~255) + ((i % 32) * 8) + ((i % 256) / 32);
            int expected = (source[Header + (i / 2)] >> (4 * (i % 2))) & 15;
            int actual = (packed[Header + (index / 2)] >> (4 * (index % 2))) & 15;
            if (expected != actual)
            {
                throw new InvalidDataException($"Changed draft expert code at {i}.");
            }
        }

        Console.WriteLine($"PASS: {Elements} draft expert codes, codebook and scales.");
    }

    private static void CheckRouter(HipSession gpu)
    {
        const int Rows = 4;
        float[] gates = new float[Rows * 256];
        for (int i = 0; i < 256; ++i)
        {
            gates[256 + i] = i % 17;
            gates[512 + i] = i % 32 == 31 ? i : -1000;
            gates[768 + i] = (float)Math.Sin(i);
        }

        var source = gpu.Allocate((ulong)gates.Length, DType.F32);
        var ids = gpu.Allocate(Rows * 8, DType.I32);
        var weights = gpu.Allocate(Rows * 8, DType.F32);
        gpu.Upload<float>(source, gates);
        gpu.Enqueue(gpu.Lookup("route"), 1, Rows, new Qwen4.Step { A = source.Address, B = ids.Address, C = weights.Address, T = Rows });
        int[] selected = new int[Rows * 8];
        float[] values = new float[Rows * 8];
        gpu.Download<int>(ids, selected);
        gpu.Download<float>(weights, values);
        for (int row = 0; row < Rows; ++row)
        {
            int[] sorted = [.. Enumerable.Range(0, 256).OrderByDescending(i => gates[(row * 256) + i]).Take(8)];
            double Score(int i) => Math.Exp(gates[(row * 256) + i] - gates[(row * 256) + sorted[0]]);
            double sum = sorted.Sum(Score);
            for (int i = 0; i < 8; ++i)
            {
                int offset = (row * 8) + i;
                if (selected[offset] != sorted[i] || !float.IsFinite(values[offset])
                    || Math.Abs(values[offset] - (Score(sorted[i]) / sum)) > 1e-6)
                {
                    throw new InvalidDataException($"Router mismatch at row {row}, selection {i}.");
                }
            }
        }

        Console.WriteLine("PASS: top-eight routes, ties and normalized weights.");
    }

    private static double[] Transform(double[] input)
    {
        var output = new double[input.Length];
        for (int row = 0; row < input.Length; row++)
        {
            double dot = 0;
            for (int j = 0; j < 128; j++)
            {
                double x = input[(row & ~127) + j];
                dot += (BitOperations.PopCount((uint)(row & j)) & 1) == 0 ? x : -x;
            }

            output[row] = dot / Math.Sqrt(128);
        }

        return output;
    }

    private static double[] Reference(HgnFile file, string name, float[] codebook, int expert,
        ReadOnlySpan<float> input, int band, int n, int k)
    {
        bool gate = name.EndsWith(".experts.gate_up_proj", StringComparison.Ordinal);
        string left = gate ? name[..^".gate_up_proj".Length] + ".su" : name + ".suh";
        var su = MemoryMarshal.Cast<byte, Half>(file.Read(left));
        var sv = MemoryMarshal.Cast<byte, Half>(file.Read(name + ".svh"));
        var x = new double[k];
        for (int j = 0; j < k; ++j)
        {
            x[j] = input[j] * (double)su[(gate ? 0 : expert * k) + j];
        }

        var rotated = Transform(x);
        var acc = new double[128];
        long begin = (long)expert * n * k / 2;
        int stride = gate ? 2 : 1;
        int bytes = k * 64 * stride;
        var payload = new byte[bytes];
        file.ReadSlice(name + ".weight", begin + ((long)(gate ? band % 4 : band) * bytes), payload);
        var words = MemoryMarshal.Cast<byte, uint>(payload);
        // Replay the circular stream one nibble at a time. This uses a scalar state machine
        // and explicit dense Hadamard matrices, independent of GPU shift and reduction order.
        for (int col = 0; col < k / 16; col++)
        {
            for (int row = 0; row < 8; row++)
            {
                int tile = (col * 8 * stride) + row + (gate && band >= 4 ? 8 : 0);
                var stream = words.Slice(tile * 32, 32);
                int state = (int)(stream[^1] & 4095);
                for (int v = 0; v < 256; v++)
                {
                    int nibble = (int)((stream[v / 8] >> (28 - (4 * (v % 8)))) & 15);
                    state = ((state << 4) + nibble) & 65535;
                    int r = (16 * row) + ((v / 8) % 16);
                    int c = (col * 16) + ((v / 128) * 8) + (v % 8);
                    acc[r] += codebook[state] * rotated[c];
                }
            }
        }

        var result = Transform(acc);
        for (int r = 0; r < 128; ++r)
        {
            result[r] *= (double)sv[(expert * n) + (band * 128) + r];
        }

        return result;
    }

    // Compare the vector address used by the GPU with the original
    // strided walk through three distinct rows.
    private static void CheckLinearLayout()
    {
        const int Rows = 3;
        byte[] input = new byte[Rows * 2048 * sizeof(ushort)];
        var words = MemoryMarshal.Cast<byte, ushort>(input.AsSpan());
        for (int i = 0; i < words.Length; ++i)
        {
            words[i] = (ushort)i;
        }

        var bytes = Qwen4.PackLinear(input, Rows);
        var packed = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < packed.Length; ++i)
        {
            int tile = (i / 128) / Rows, row = (i / 128) % Rows;
            int lane = (i / 4) % 32, column = (tile * 128) + lane + ((i % 4) * 32);
            if (packed[i] != words[(row * 2048) + column])
            {
                throw new InvalidDataException($"Changed BF16 weight at {i}.");
            }
        }
    }

    internal static void Run(HipSession gpu, string checkpoint, bool tiles = false)
    {
        CheckLinearLayout();
        using var file = new HgnFile(checkpoint);
        CheckRouter(gpu);
        CheckDraftPacking(gpu);
        var table = Codebook();
        var decoded = gpu.Allocate((ulong)table.Length, DType.F32);
        var actual = new float[table.Length];
        gpu.Enqueue(gpu.Lookup("ht4_codebook"), 256, 1, decoded.Address);
        gpu.Download<float>(decoded, actual);
        if (!MemoryMarshal.AsBytes(table.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
        {
            throw new InvalidDataException("Device pk16 decoder disagrees with the reference codebook.");
        }

        Console.WriteLine($"gfx1151 GPU: {gpu.DeviceName}, {file.Count} tensors, pk16 table digest verified");
        foreach (string name in new[]
        {
            "layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.out_proj",
            "layers.3.self_attn.indexer.index_qk_proj", "layers.0.mlp.shared_expert.gate_proj",
            "layers.0.mlp.experts.gate_up_proj", "layers.0.mlp.experts.down_proj", "lm_head",
        })
        {
            var matrix = gpu.LoadHt4(file, name);
            if (matrix.InterleavedBands != !matrix.GateUp)
            {
                throw new InvalidDataException($"Unexpected tile order for {name}.");
            }

            CheckPackedWords(gpu, file, name, matrix);

            if (tiles)
            {
                if (name != "lm_head")
                {
                    RunMatrix(gpu, file, table, name, matrix, 16, true);
                    RunMatrix(gpu, file, table, name, matrix, 63, true);
                }

                continue;
            }

            RunMatrix(gpu, file, table, name, matrix, 1);
            if (name == "lm_head")
            {
                var prefix = matrix with { N = 1024 };
                RunMatrix(gpu, file, table, name, prefix, 1);
                CheckDraftIndex(gpu, prefix, "head_select");
                CheckDraftIndex(gpu, matrix with { N = 2048 }, "head_select256");
            }

            if (matrix.Experts > 1 || name == "layers.0.linear_attn.in_proj_qkv")
            {
                foreach (int rows in new[] { 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 28, 31 })
                {
                    RunMatrix(gpu, file, table, name, matrix, rows);
                }

                if (Qwen4.Chunk >= 128)
                {
                    RunMatrix(gpu, file, table, name, matrix, 128);
                }
            }
        }
    }

    private static void CheckPackedWords(HipSession gpu, HgnFile file, string name, Ht4Matrix matrix)
    {
        // Undo both the band permutation and word pairing. Check all
        // words, including both halves of each routed gate/up tile.
        var original = file.Read(name + ".weight");
        byte[] device = new byte[original.Length];
        gpu.Download<byte>(matrix.Packed, device);
        var source = MemoryMarshal.Cast<byte, uint>(original);
        var words = MemoryMarshal.Cast<byte, uint>(device);
        int bands = matrix.N / 128, tiles = matrix.K / 16;
        for (int i = 0; i < words.Length / 256; ++i)
        {
            int local = i % (bands * tiles);
            int offset = matrix.InterleavedBands ? (i - local) + ((local % bands) * tiles) + (local / bands) : i;
            for (int j = 0; j < 256; ++j)
            {
                int index = (j & ~31) + ((j % 32) / 2) + ((j % 2) * 16);
                if (words[(i * 256) + j] != source[(offset * 256) + index])
                {
                    throw new InvalidDataException($"Changed tile {i} word {j} in {name}.");
                }
            }
        }
    }

    // Exercise eight interleaved candidate groups against the packed projection.
    private static void CheckDraftIndex(HipSession gpu, Ht4Matrix prefix, string select)
    {
        int tokens = prefix.N;
        const int Width = 2048;
        var rng = new Random(87);
        float[] x = [.. Enumerable.Range(0, Width).Select(_ => rng.NextSingle() - 0.5f)];
        DeviceSpan Buffer(int n) => gpu.Allocate((ulong)n, DType.F32);
        var input = Buffer(Width);
        var projected = Buffer(tokens);
        var vectors = Buffer(tokens * Width / 2);
        var bits = Buffer(tokens * Width / 32);
        var query = Buffer(Width);
        var planes = Buffer(64 * 6);
        var scores = Buffer(tokens);
        var selected = gpu.Allocate(8, DType.I32);
        var reranked = Buffer(8);
        gpu.Upload<float>(input, x);
        gpu.Project(prefix, input, projected, query, scores, 1);
        gpu.Enqueue(gpu.Lookup("head_decode"), (uint)tokens / 128, Width / 8,
            new Qwen4.Step { A = prefix.Packed.Address, C = vectors.Address, X = Qwen4.Vocab / 128 });
        gpu.Enqueue(gpu.Lookup("head_index"), (uint)tokens, 1, new Qwen4.Step { A = vectors.Address, B = bits.Address });
        gpu.Enqueue(gpu.Lookup("head_query"), 2, 1, new Qwen4.Step
        {
            A = input.Address, B = prefix.Left.Address, C = query.Address, D = planes.Address,
        });
        gpu.Enqueue(gpu.Lookup("head_screen"), (uint)tokens / 8, 1, new Qwen4.Step
        {
            A = bits.Address, B = planes.Address, C = prefix.Right.Address, D = scores.Address,
        });
        gpu.Enqueue(gpu.Lookup(select), 1, 1, new Qwen4.Step { A = scores.Address, B = selected.Address, X = 8 });
        gpu.Enqueue(gpu.Lookup("head_rerank"), 1, 1, new Qwen4.Step
        {
            A = vectors.Address, B = query.Address, C = prefix.Right.Address, D = selected.Address, E = reranked.Address, X = tokens,
        });

        float[] full = new float[tokens], screen = new float[tokens], compact = new float[8];
        int[] ids = new int[8];
        gpu.Download<float>(projected, full);
        gpu.Download<float>(scores, screen);
        gpu.Download<float>(reranked, compact);
        gpu.Download<int>(selected, ids);
        double error = 0, norm = 0;
        for (int i = 0; i < ids.Length; ++i)
        {
            int best = i;
            for (int j = i; j < tokens; j += 8)
            {
                if (screen[j] > screen[best])
                {
                    best = j;
                }
            }

            if (ids[i] != best || !float.IsFinite(screen[best]))
            {
                throw new InvalidDataException($"Draft index group {i} selected {ids[i]} instead of {best}.");
            }

            double delta = compact[i] - full[best];
            error += delta * delta;
            norm += full[best] * full[best];
        }

        // Half storage affects only this approximate draft. The serial
        // target checks above still use the original fp32 error limits.
        double relative = Math.Sqrt(error / norm);
        if (!(relative < 0.002))
        {
            throw new InvalidDataException($"Draft reranking relative error {relative:E4}.");
        }

        Console.WriteLine($"PASS: draft groups and reranking, relative error {relative:E4}.");
    }

    private static void RunMatrix(HipSession gpu, HgnFile file, float[] table, string name, Ht4Matrix matrix, int rows, bool tiles = false)
    {
        int k = matrix.K, n = matrix.N;
        int active = matrix.Experts == 1 ? 1 : rows == 1 ? 4 : 8;
        int[] experts = new int[rows * active];
        if (active == 4)
        {
            experts = [255, 0, 79, 1];
        }
        else if (active == 8)
        {
            for (int row = 0; row < rows; ++row)
            {
                // In a four-token bundle, vary the number of matches per expert from 1 to 4.
                int[] selection = [255, 0, 4 + (row % 4), 32 + row, 80 + (row / 2), 128 + (row / 3), 172 + (row % 64), 240];
                for (int j = 0; j < active; ++j)
                {
                    experts[(row * active) + j] = selection[(j + row) % active];
                }
            }
        }
        var rng = new Random(11);
        var x = new float[k * (matrix.GateUp ? 1 : active) * rows];
        for (int i = 0; i < x.Length; ++i)
        {
            x[i] = (rng.NextSingle() * 2) - 1;
        }

        DeviceSpan ids = default;
        if (active > 1)
        {
            ids = gpu.Allocate((ulong)experts.Length, DType.I32);
            gpu.Upload<int>(ids, experts);
        }

        DeviceSpan groups = default;
        if (active == 8)
        {
            groups = gpu.Allocate(tiles ? 8192UL : (ulong)experts.Length, DType.I32);
            gpu.Enqueue(gpu.Lookup(Qwen4.RoutePlanner(rows, tiles)), 1, 1, new Qwen4.Step { A = ids.Address, B = groups.Address, T = rows });
        }

        var input = gpu.Allocate((ulong)x.Length, DType.F32);
        var rotated = gpu.Allocate((ulong)x.Length, DType.F32);
        var output = gpu.Allocate((ulong)(n * experts.Length), DType.F32);
        var scratch = gpu.Allocate((ulong)(n * experts.Length * 8), DType.F32);
        gpu.Upload<float>(input, x);
        var samples = new List<(int Start, double[] Values)>();
        for (int i = 0; i < experts.Length; i++)
        {
            int bands = n / 128;
            int[] targets = rows == 1 ? [0, 1, (bands / 2) - 1, bands / 2, bands - 1] : [i % bands];
            foreach (int band in targets.Distinct())
            {
                var values = Reference(file, name, table, experts[i], x.AsSpan((matrix.GateUp ? i / active : i) * k, k), band, n, k);
                samples.Add(((i * n) + (128 * band), values));
            }
        }

        var y = new float[n * experts.Length];
        foreach (int splits in new[] { 1, 3, 4, 8 })
        {
            Array.Fill(y, float.NaN);
            gpu.Upload<float>(output, y);
            gpu.Project(matrix, input, output, rotated, scratch, splits, ids, active, rows, groups, tiles);
            gpu.Download<float>(output, y);
            if (!Array.TrueForAll(y, float.IsFinite))
            {
                throw new InvalidDataException($"{name} non-finite output");
            }

            double sum = 0, diff = 0, max = 0;
            foreach (var (start, values) in samples)
            {
                for (int j = 0; j < values.Length; j++)
                {
                    double error = values[j] - y[start + j];
                    sum += values[j] * values[j];
                    diff += error * error;
                    max = Math.Max(max, Math.Abs(error));
                }
            }

            int count = samples.Count * 128;
            double relative = Math.Sqrt(diff / sum), peak = max / Math.Sqrt(sum / count);
            Console.WriteLine($"{name} rows={rows} splits={splits} compared={count} relativeL2={relative:E4} maxOverRms={peak:E4}");
            if (!(tiles ? relative < 0.001 && peak < 0.006 : relative < 3e-6 && peak < 2e-5))
            {
                throw new InvalidDataException($"{name} exceeded local HT4 experiment limits");
            }
        }
    }
}
