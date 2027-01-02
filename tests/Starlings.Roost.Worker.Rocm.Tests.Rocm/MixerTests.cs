using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm.Tests;

// Compare the two Q8 tiles with the ordinary wave reductions. Include a
// partial tile and guard the output ranges that follow the last real row.
internal static class MixerTests
{
    internal static void Run(HipSession gpu, string checkpoint)
    {
        foreach (int width in new[] { 512, 2048, 4096 })
        {
            CheckDraft(gpu, width);
        }

        using var file = new HgnFile(checkpoint);
        foreach (bool down in new[] { false, true })
        {
            int k = down ? 8192 : 256;
            int n = down ? 256 : 8192;
            string suffix = down ? "down" : "up";
            var weights = Upload($"input_mix_weight_{suffix}", n);
            var injection = down ? Upload("block_inject_weight", 4) : default;
            const int Rows = 47;
            var random = new Random(29);
            float[] x = new float[Rows * k];
            for (int i = 0; i < x.Length; ++i)
            {
                x[i] = (2 * random.NextSingle()) - 1;
            }

            var src = gpu.Allocate((ulong)x.Length, DType.F32);
            gpu.Upload<float>(src, x);
            var actual = Evaluate(true);
            var reference = Evaluate(false);
            for (int count = down ? 5 : 2; count <= 32; ++count)
            {
                var window = Evaluate(false, count);
                if (!window.Main.AsSpan(0, count * n).SequenceEqual(reference.Main.AsSpan(0, count * n))
                    || (down && !window.Extra.AsSpan(0, count * 4).SequenceEqual(reference.Extra.AsSpan(0, count * 4))))
                {
                    throw new InvalidDataException($"Mixer {suffix} mismatch at width {count}.");
                }
            }

            double diff = 0, sum = 0;
            for (int i = 0; i < Rows * n; ++i)
            {
                double d = actual.Main[i] - reference.Main[i];
                diff += d * d;
                sum += reference.Main[i] * reference.Main[i];
            }

            double error = Math.Sqrt(diff / sum);
            if (!(error < 0.001) || (down && !actual.Extra.AsSpan(0, Rows * 4).SequenceEqual(reference.Extra.AsSpan(0, Rows * 4))))
            {
                throw new InvalidDataException($"Mixer {suffix} mismatch {error}.");
            }

            Console.WriteLine($"Mixer {suffix} rows={Rows} relativeL2={error:E4}");

            DeviceSpan Upload(string part, int height)
            {
                byte[] data = file.Read($"layers.0.attn_hyper_connection.{part}.weight");
                if (data.Length != height * (k + (k / 16)))
                {
                    throw new InvalidDataException("Mixer size mismatch.");
                }

                byte[] original = data.ToArray();
                Qwen4.PackMixer(data, height, k);
                int stride = k + (k / 16);
                for (int i = 0; i < data.Length; ++i)
                {
                    int t = i % stride, lane = (t / 8) % 32, group = (t / 2) % 4;
                    int srcIndex = t >= k ? i : i - (t % 256) + (group * 64) + (lane * 2) + (t % 2);
                    if (data[i] != original[srcIndex])
                    {
                        throw new InvalidDataException($"Q8 layout mismatch at {i}.");
                    }
                }

                var w = gpu.Allocate((ulong)data.Length, DType.U8);
                gpu.Upload<byte>(w, data);
                return w;
            }

            (float[] Main, float[] Extra) Evaluate(bool tiles, int count = Rows)
            {
                float[] main = new float[(Rows + 1) * n], extra = new float[(Rows + 1) * 4];
                Array.Fill(main, float.NaN);
                Array.Fill(extra, float.NaN);
                var result = gpu.Allocate((ulong)main.Length, DType.F32);
                var other = gpu.Allocate((ulong)extra.Length, DType.F32);
                gpu.Upload<float>(result, main);
                gpu.Upload<float>(other, extra);
                bool window = count != Rows;
                var step = new Qwen4.Step
                {
                    A = src.Address, B = weights.Address, C = result.Address, D = injection.Address, E = other.Address, T = count,
                };
                bool prompt = window && count > Qwen4.VerifyRows;
                uint groups = window ? (down || prompt ? (uint)(count + 3) / 4 : 1u) : tiles ? (Rows + 15) / 16u : Rows;
                string prefix = prompt && !down ? "mix_prompt_" : window ? "mix_window_" : tiles ? "wmma_" : "mix_";
                gpu.Enqueue(gpu.Lookup(prefix + suffix),
                    tiles ? (down ? 3u : 64u) : (down ? 33u : 1024u), groups, step);
                gpu.Download<float>(result, main);
                gpu.Download<float>(other, extra);
                if (!main.Skip(count * n).All(float.IsNaN) || !extra.Skip(count * 4).All(float.IsNaN)
                    || (down && !extra.Take(count * 4).All(float.IsFinite)))
                {
                    throw new InvalidDataException("Mixer tail or injection mismatch.");
                }

                return (main, extra);
            }
        }
    }

    // Round the original Q8 codes on the CPU and use the existing full
    // kernel as a bitwise reference for the compact projection.
    private static void CheckDraft(HipSession gpu, int width)
    {
        const int Outputs = 64, Rows = 3;
        var rng = new Random(width);
        int stride = width + (width / 16);
        byte[] source = new byte[Outputs * stride];
        rng.NextBytes(source);
        for (int i = 0; i < Outputs; ++i)
        {
            var tail = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(
                source.AsSpan((i * stride) + width, width / 16));
            for (int j = 0; j < tail.Length; ++j)
            {
                tail[j] = (Half)(rng.NextSingle() - 0.5f);
            }
        }

        byte[] compact = Qwen4.PackDraft(source, Outputs, width);
        for (int i = 0; i < Outputs; ++i)
        {
            var codes = source.AsSpan(i * stride, width);
            for (int j = 0; j < codes.Length; ++j)
            {
                codes[j] = (byte)(17 * Math.Round(codes[j] / 17.0));
            }
        }

        float[] x = [.. Enumerable.Range(0, Rows * width).Select(_ => rng.NextSingle() - 0.5f)];
        var inputs = gpu.Allocate((ulong)x.Length, DType.F32);
        gpu.Upload<float>(inputs, x);
        var expected = Evaluate("mtp_linear", source);
        var actual = Evaluate("mtp_compact", compact);
        if (!Array.TrueForAll(actual, float.IsFinite) || !expected.AsSpan().SequenceEqual(actual))
        {
            throw new InvalidDataException($"Compact draft projection differs at width {width}.");
        }

        Console.WriteLine($"PASS: compact projection width={width}, rows={Rows}.");

        float[] Evaluate(string function, byte[] packed)
        {
            var data = gpu.Allocate((ulong)packed.Length, DType.U8);
            gpu.Upload<byte>(data, packed);
            var results = gpu.Allocate(Rows * Outputs, DType.F32);
            gpu.Enqueue(gpu.Lookup(function), Outputs / 8, Rows, new Qwen4.Step
            {
                A = inputs.Address, B = data.Address, C = results.Address, X = width, Y = Outputs, T = Rows,
            });
            float[] values = new float[Rows * Outputs];
            gpu.Download<float>(results, values);
            return values;
        }
    }
}
