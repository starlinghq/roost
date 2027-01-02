using Starlings.Roost.Abi;
using Starlings.Roost.Ops;
using System.Text.Json;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class Program
{
    private static void Main(string[] args)
    {
        if (args is ["--grammar", var modelDirectory])
        {
            GrammarTests.Run(modelDirectory);
            return;
        }

        if (args is ["--peft"])
        {
            AdapterTests.Run();
            return;
        }

        if (args is ["--check-adapters", var weightsPath, var root])
        {
            try
            {
                using var file = new HgnFile(weightsPath);
                var catalog = new Strix.AdapterCatalog(typeof(Program).Assembly.Location, root);
                long bytes = 0;
                foreach (var adapter in catalog.Files.Values)
                {
                    var pairs = Peft.Load(adapter, name =>
                    {
                        var matrix = file[name + ".weight"];
                        if (matrix.Storage != 16 || matrix.Codec != Quantization.Ht4.Codec || matrix.Shape.Length != 2)
                        {
                            throw new InvalidDataException($"No supported dense projection {name}.");
                        }

                        return (matrix.Shape[1], matrix.Shape[0]);
                    });
                    bytes = checked(bytes + pairs.Sum(p => (p.A.LongLength + p.B.LongLength) * sizeof(float)));
                }

                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    models = catalog.Models, adapters = catalog.Files.Count, factorBytes = bytes,
                }));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException
                or ArgumentException or JsonException or InvalidOperationException or OverflowException or FormatException or KeyNotFoundException)
            {
                Console.Error.WriteLine($"Invalid adapter catalog: {ex.Message}");
                Environment.ExitCode = 2;
            }

            return;
        }

        if (args is ["--verify", var path])
        {
            using var file = new HgnFile(path);
            file.Verify();
            Console.WriteLine($"PASS: {file.Count} HGN1 tensors verified.");
            return;
        }

        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("ROOST_GPU_LEASE")))
        {
            throw new InvalidOperationException("Run the hardware tests through tools/gpu-lease.");
        }

        if (args is ["--mtp-check", var model, var ngram, var drafter, ..] && args.Length <= 5)
        {
            VerificationTests.Run(model, ngram, drafter, args.Length == 5 ? args[4] : null);
            return;
        }

        if (args is ["--mtp", var target, var sidecar, var draft])
        {
            Generate.Run(target, sidecar, draft);
            return;
        }

        if (args is ["--generate", var weights, var table])
        {
            Generate.Run(weights, table);
            return;
        }

        using var gpu = new HipSession();
        if (args is ["--masked-top"])
        {
            GrammarTests.CheckReduction(gpu);
            return;
        }

        if (args is ["--gqa"])
        {
            GqaTests.Run(gpu);
            return;
        }

        if (args is ["--index"])
        {
            IndexTests.Run(gpu);
            return;
        }

        if (args is ["--wmma", var matrices])
        {
            MixerTests.Run(gpu, matrices);
            Ht4Tests.Run(gpu, matrices, tiles: true);
            return;
        }

        if (args is ["--ht4", var checkpoint])
        {
            Ht4Tests.Run(gpu, checkpoint);
            return;
        }

        Console.WriteLine($"gfx1151 GPU: {gpu.DeviceName}");
        int total = 0;
        foreach (var type in new[] { DType.F32, DType.F16, DType.BF16 })
        {
            total += Test(gpu, type, 37, 513, 3);
            total += Test(gpu, type, 2048, 4096, 8);
            total += Test(gpu, type, 4096, 2048, 16);
        }

        Console.WriteLine($"PASS: {total} projected elements and exact unadapted rows.");
    }

    private static ushort Encode(float value, DType type)
    {
        if (type == DType.F16)
        {
            return BitConverter.HalfToUInt16Bits((Half)value);
        }

        uint bits = BitConverter.SingleToUInt32Bits(value);
        return (ushort)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }

    private static float Decode(ushort value, DType type) => type == DType.F16
        ? (float)BitConverter.UInt16BitsToHalf(value) : BitConverter.UInt32BitsToSingle((uint)value << 16);

    private static float Round(float value, DType type) => type == DType.F32 ? value : Decode(Encode(value, type), type);

    private static DeviceSpan Put(HipSession gpu, float[] values, DType type)
    {
        var buffer = gpu.Allocate((ulong)values.Length, type);
        if (type == DType.F32)
        {
            gpu.Upload<float>(buffer, values);
        }
        else
        {
            gpu.Upload<ushort>(buffer, Array.ConvertAll(values, x => Encode(x, type)));
        }

        return buffer;
    }

    private static float[] Read(HipSession gpu, DeviceSpan buffer)
    {
        if (buffer.Dtype == DType.F32)
        {
            var values = new float[buffer.Length];
            gpu.Download<float>(buffer, values);
            return values;
        }

        var raw = new ushort[buffer.Length];
        gpu.Download<ushort>(buffer, raw);
        return Array.ConvertAll(raw, x => Decode(x, buffer.Dtype));
    }

    private static void MustReject(Action operation)
    {
        try
        {
            operation();
        }
        catch (ArgumentException)
        {
            return;
        }

        throw new InvalidOperationException("Accepted an invalid LoRA request.");
    }

    private static int Test(HipSession gpu, DType type, int k, int n, int rank)
    {
        const int Rows = 5, Adapters = 2;
        const float Scale = 0.5f;
        var rng = new Random(710);
        // Binary fractions keep the small integer dot products exact in fp32 across reduction orders.
        float[] Data(int length) => Enumerable.Range(0, length).Select(_ => rng.Next(-4, 5) / 32f).ToArray();
        var input = Data(Rows * k);
        var a = Data(Adapters * rank * k);
        var b = Data(Adapters * n * rank);
        var initial = Data(Rows * n);
        var indices = gpu.Allocate(Rows, DType.I32);
        var hidden = gpu.Allocate((ulong)(Rows * rank), type);
        var shrink = new LoraShrinkArgs
        {
            Input = Put(gpu, input, type), LoraA = Put(gpu, a, type), Indices = indices,
            Output = hidden, Rows = Rows, K = k, Rank = rank, Scale = Scale, DType = type,
        };
        var expand = new LoraExpandArgs
        {
            Input = hidden, LoraB = Put(gpu, b, type), Indices = indices,
            Output = Put(gpu, initial, type), Rows = Rows, N = n, Rank = rank, DType = type,
        };
        MustReject(() => gpu.LoraShrink(shrink));
        MustReject(() => gpu.SelectAdapters(indices, [0, -2, 0, 0, 0], Adapters));
        MustReject(() => gpu.SelectAdapters(indices, [0, 1, 2, 0, -1], Adapters));
        int[][] batches = [[-1, 0, 1, 0, 1], [1, 1, 0, -1, 0], [-1, -1, -1, -1, -1]];
        int changed = 0;
        foreach (int[] batch in batches)
        {
            gpu.SelectAdapters(indices, batch, Adapters);
            MustReject(() => gpu.SelectAdapters(indices, [0, 0, 0, 0, Adapters], Adapters));
            MustReject(() => gpu.LoraShrink(shrink));
            gpu.SelectAdapters(indices, batch, Adapters);
            var bad = shrink;
            bad.LoraA.Length--;
            MustReject(() => gpu.LoraShrink(bad));
            bad = shrink;
            bad.Scale = float.NaN;
            MustReject(() => gpu.LoraShrink(bad));
            var previous = Read(gpu, expand.Output);
            gpu.LoraShrink(shrink);
            gpu.LoraExpand(expand);
            var projected = Read(gpu, hidden);
            var actual = Read(gpu, expand.Output);
            for (int row = 0; row < Rows; row++)
            {
                int id = batch[row];
                for (int r = 0; r < rank; r++)
                {
                    float sum = 0;
                    for (int j = 0; id >= 0 && j < k; j++)
                    {
                        sum += input[(row * k) + j] * a[(((id * rank) + r) * k) + j];
                    }

                    if (projected[(row * rank) + r] != Round(sum * Scale, type))
                    {
                        throw new InvalidOperationException($"A mismatch at row {row}, rank {r}.");
                    }
                }

                for (int j = 0; j < n; j++)
                {
                    int i = (row * n) + j;
                    float sum = 0;
                    for (int r = 0; id >= 0 && r < rank; r++)
                    {
                        sum += projected[(row * rank) + r] * b[(((id * n) + j) * rank) + r];
                    }

                    if (actual[i] != Round(previous[i] + sum, type))
                    {
                        throw new InvalidOperationException($"B mismatch at row {row}, column {j}.");
                    }

                    changed += actual[i] != previous[i] ? 1 : 0;
                }
            }
        }

        gpu.Upload<int>(indices, batches[0]);
        MustReject(() => gpu.LoraExpand(expand));
        if (changed == 0)
        {
            throw new InvalidOperationException("The selected adapters did not change any output.");
        }

        Console.WriteLine($"{type} K={k} N={n} rank={rank}: {changed} output changes across 3 batches");
        return Rows * (rank + n) * batches.Length;
    }
}
