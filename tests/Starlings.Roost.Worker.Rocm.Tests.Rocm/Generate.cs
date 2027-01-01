using System.Diagnostics;
using System.Text.Json;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class Generate
{
    internal static void Run(string weights, string table)
    {
        var clock = Stopwatch.StartNew();
        using var model = new Qwen4(weights, table);
        var logits = new float[Qwen4.Vocab];
        Console.WriteLine(JsonSerializer.Serialize(new { loadedMs = clock.Elapsed.TotalMilliseconds }));
        while (Console.ReadLine() is { } line)
        {
            using var request = JsonDocument.Parse(line);
            int[] ids = request.RootElement.GetProperty("ids").Deserialize<int[]>()!;
            int limit = request.RootElement.GetProperty("limit").GetInt32();
            if (ids.Length == 0 || limit < 1 || (long)ids.Length + limit - 1 > Qwen4.Capacity)
            {
                throw new InvalidDataException("Invalid input or token budget.");
            }

            clock.Restart();
            model.Reset();
            int chunk = request.RootElement.TryGetProperty("chunk", out var size) ? size.GetInt32() : Qwen4.Chunk;
            ArgumentOutOfRangeException.ThrowIfLessThan(chunk, 1);
            ArgumentOutOfRangeException.ThrowIfGreaterThan(chunk, Qwen4.Chunk);
            for (int i = 0; i < ids.Length; i += chunk)
            {
                int count = Math.Min(chunk, ids.Length - i);
                model.Forward(ids.AsSpan(i, count), i + count == ids.Length ? logits : Span<float>.Empty);
            }

            var output = new List<int>();
            double first = 0;
            float peak = 0;
            for (int t = 0; t < limit; t++)
            {
                int best = 0;
                for (int j = 0; j < logits.Length; j++)
                {
                    if (!float.IsFinite(logits[j]))
                    {
                        throw new InvalidDataException($"Nonfinite logit at {model.Position}, row {j}.");
                    }

                    if (logits[j] > logits[best])
                    {
                        best = j;
                    }
                }

                if (t == 0)
                {
                    first = clock.Elapsed.TotalMilliseconds;
                    peak = logits[best];
                }

                output.Add(best);
                if (best is 248046 or 248044 || t == limit - 1)
                {
                    break;
                }

                model.Forward(best, logits);
            }

            double wall = clock.Elapsed.TotalMilliseconds;
            Console.WriteLine(JsonSerializer.Serialize(new { output, first, peak, wall }));
        }
    }
}
