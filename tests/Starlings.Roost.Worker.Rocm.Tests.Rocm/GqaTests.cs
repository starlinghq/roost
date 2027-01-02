using System.Diagnostics;
using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class GqaTests
{
    internal static void Run(HipSession gpu)
    {
        const int Capacity = 16384, Rows = 512;
        var random = new Random(198);
        DeviceSpan Input(int n)
        {
            float[] data = new float[n];
            for (int i = 0; i < n; ++i)
            {
                data[i] = (2 * random.NextSingle()) - 1;
            }

            var v = gpu.Allocate((ulong)n, DType.F32);
            gpu.Upload<float>(v, data);
            return v;
        }

        var q = Input(8192 * Rows);
        var k = Input(Capacity * 512);
        var v = Input(Capacity * 512);
        var result = gpu.Allocate(4096 * Rows, DType.F32);
        var ids = gpu.Allocate(513 * Rows, DType.I32);
        var dots = gpu.Allocate(16 * 2080 * Qwen4.VerifyRows, DType.F32);
        var dotKernel = gpu.Lookup("attention_dots");
        var valueKernel = gpu.Lookup("attention_values");
        foreach (var (position, rows) in new[] { (0, 1), (14, 3), (30, 7), (64, 4), (256, 1), (512, 4), (1024, 4), (0, 512), (1539, 512), (2039, 64), (2048, 7), (2051, 3), (2054, 1), (12512, 512), (4097, 4), (12000, 1), (2043, 10), (129, 8), (4097, 9), (Capacity - 10, 10) })
        {
            int[] selected = new int[513 * rows];
            for (int r = 0; r < rows; ++r)
            {
                int count = (position + r + 1) / 4;
                if (count > 512)
                {
                    int[] subset = [.. Enumerable.Range(0, count).OrderBy(_ => random.Next()).Take(512).Order(), count];
                    subset.CopyTo(selected, r * 513);
                }
            }

            gpu.Upload<int>(ids, selected);
            var step = new Qwen4.Step
            {
                A = q.Address, B = k.Address, C = v.Address, D = result.Address, E = ids.Address, F = dots.Address, X = position, T = rows,
            };
            var reference = new float[4096 * rows];
            var y = new float[reference.Length];
            foreach (string name in new[] { "attention", "attention2", "attention_values" })
            {
                bool split = name == "attention_values";
                if (split && rows > Qwen4.VerifyRows)
                {
                    continue;
                }

                var function = split ? valueKernel : gpu.Lookup(name);
                uint blocks = (uint)((Math.Min(2051, position + rows) + 7) / 8) * 8;
                void Launch()
                {
                    if (split)
                    {
                        gpu.Enqueue(dotKernel, blocks, (uint)rows, step);
                    }

                    gpu.Enqueue(function, name == "attention2" ? 8u : 16u, (uint)rows, step);
                }

                Array.Fill(y, float.NaN);
                gpu.Upload<float>(result, y);
                Launch();
                gpu.Download<float>(result, y);
                if (name == "attention")
                {
                    y.CopyTo(reference, 0);
                }

                if (!Array.TrueForAll(y, float.IsFinite) || !reference.AsSpan().SequenceEqual(y))
                {
                    throw new InvalidDataException($"Attention mismatch at {position}, {rows}, {name}.");
                }

                int repeat = rows < 64 ? 60 : 4;
                var clock = Stopwatch.StartNew();
                for (int i = 0; i < repeat; i++)
                {
                    Launch();
                }

                gpu.Download<float>(result, y.AsSpan(0, 1));
                Console.WriteLine($"{position}/{rows} {name}: {clock.Elapsed.TotalMicroseconds / repeat:F2}");
            }
        }
    }
}
