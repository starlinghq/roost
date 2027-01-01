using System.Runtime.InteropServices;
using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class IndexTests
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Step
    {
        internal nint A, B, C, D, E, F, G, H, I, J;
        internal int X, Y, Z, T;
    }

    internal static void Run(HipSession gpu)
    {
        nint select = gpu.Lookup("index_select");
        var scores = gpu.Allocate(4096, DType.F32);
        var chosen = gpu.Allocate(513, DType.I32);
        var rng = new Random(2401);
        var ids = new int[513];
        int tests = 0;
        foreach (int count in new[] { 513, 514, 601, 767, 768, 1024, 1025, 2047, 3002, 4095, 4096 })
        {
            foreach (int kind in Enumerable.Range(0, 5))
            {
                float[] values = [.. Enumerable.Range(0, count).Select(i => kind switch
                {
                    0 => 0f,
                    1 => i,
                    2 => count - i,
                    3 => rng.Next(4),
                    _ => rng.NextSingle() * 100f,
                })];
                gpu.Upload<float>(scores, values);
                gpu.Enqueue(select, 1, 1, new Step { A = scores.Address, B = chosen.Address, X = count });
                gpu.Download<int>(chosen, ids);
                var expected = Enumerable.Range(0, count).OrderByDescending(i => values[i]).Take(512).Order().Append(count);
                if (!ids.SequenceEqual(expected))
                {
                    throw new InvalidDataException($"Sparse index mismatch for {count} groups, case {kind}.");
                }

                ++tests;
            }
        }

        Console.WriteLine($"PASS: {tests} top-512 selections including ties and tail sentinel.");
    }
}
