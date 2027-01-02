using System.Diagnostics;
using System.Text.Json;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class Generate
{
    internal static void Run(string weights, string table, string? draft = null)
    {
        var clock = Stopwatch.StartNew();
        using var model = new Qwen4(weights, table, drafter: draft);
        var logits = new float[Qwen4.Vocab];
        Console.WriteLine(JsonSerializer.Serialize(new { loadedMs = clock.Elapsed.TotalMilliseconds }));
        int[] verified = new int[Qwen4.VerifyRows];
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
            int bound = model.CompactDraft ? Qwen4.VerifyRows : Strix.Qwen4Assets.StandardRows;
            int width = request.RootElement.TryGetProperty("width", out var w) ? w.GetInt32() : bound;
            ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
            ArgumentOutOfRangeException.ThrowIfGreaterThan(width, Qwen4.VerifyRows);
            bool speculate = draft is not null && width > 1;
            int steps = 0, proposed = 0;
            model.Reset(speculate: speculate);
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

                if (speculate)
                {
                    bool stop = false;
                    while (!stop && output.Count < limit)
                    {
                        int n = Math.Min(width, limit - output.Count);
                        int count = model.GreedyStep(output[^1], verified.AsSpan(0, n), out int drafted);
                        steps++;
                        proposed += drafted;
                        for (int i = 0; i < count; ++i)
                        {
                            output.Add(verified[i]);
                            if (verified[i] is 248046 or 248044)
                            {
                                stop = true;
                                break;
                            }
                        }
                    }

                    break;
                }

                model.Forward(best, logits);
            }

            double wall = clock.Elapsed.TotalMilliseconds;
            Console.WriteLine(JsonSerializer.Serialize(new { output, first, peak, wall, steps, proposed }));
        }
    }
}
