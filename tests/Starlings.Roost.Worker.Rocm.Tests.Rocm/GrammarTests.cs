using System.Text.Json.Nodes;
using Starlings.Roost.Abi;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class GrammarTests
{
    internal static void CheckReduction(HipSession gpu)
    {
        const int V = Qwen4.Vocab;
        var scores = new float[Qwen4.VerifyRows * V];
        var bits = new uint[V / 32];
        var logits = gpu.Allocate((ulong)scores.Length, DType.F32);
        var mask = gpu.Allocate((ulong)bits.Length, DType.I32);
        var peaks = gpu.Allocate(256, DType.F32);
        var ids = gpu.Allocate(256, DType.I32);
        var winner = gpu.Allocate(1, DType.I32);
        var first = gpu.Lookup("masked_top_one");
        var second = gpu.Lookup("top_one");
        var random = new Random(21837);
        var selected = new int[1];
        for (int row = 0; row < Qwen4.VerifyRows; ++row)
        {
            var values = scores.AsSpan(row * V, V);
            for (int i = 0; i < V; ++i)
            {
                values[i] = random.NextSingle() - 2;
            }

            values[31] = values[V - 2] = 3;
            values[32] = float.NaN;
            values[63] = float.NegativeInfinity;
            values[row * 301 + 97] = 2;
        }

        gpu.Upload<float>(logits, scores);
        for (int trial = 0; trial < 5; ++trial)
        {
            Array.Clear(bits);
            if (trial == 1)
            {
                bits[^1] = 1u << 31;
            }

            if (trial == 2)
            {
                Array.Fill(bits, uint.MaxValue);
            }

            if (trial == 3)
            {
                bits[1] = 0x80000001;
            }

            if (trial == 4)
            {
                random.NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(bits.AsSpan()));
            }

            gpu.Upload<uint>(mask, bits);
            for (int row = 0; row < Qwen4.VerifyRows; ++row)
            {
                gpu.Enqueue(first, 256, 1, new Qwen4.Step
                {
                    A = logits.Address, B = mask.Address, C = peaks.Address, D = ids.Address, X = V, Y = row,
                });
                gpu.Enqueue(second, 1, 1, new Qwen4.Step { A = peaks.Address, B = ids.Address, D = winner.Address, X = 256 });
                gpu.Download<int>(winner, selected);
                float best = float.NegativeInfinity;
                int expected = -1;
                for (int j = 0; j < V; ++j)
                {
                    if (Permits(bits, j) && scores[(row * V) + j] > best)
                    {
                        expected = j;
                        best = scores[(row * V) + j];
                    }
                }

                if (selected[0] != expected)
                {
                    throw new InvalidDataException($"Mask {trial}, row {row}: expected {expected}, got {selected[0]}.");
                }
            }
        }

        Console.WriteLine("PASS masked greedy HIP reduction across all verification rows");
    }

    internal static void Run(string model)
    {
        var root = Directory.CreateTempSubdirectory("roost-mask-");
        try
        {
            Test(root.FullName, model);
        }
        finally
        {
            root.Delete(true);
        }

        Console.WriteLine("PASS Qwen4 grammar masks, thinking, EOS, cancellation and reset");
    }

    private static void Test(string root, string model)
    {
        var ordered = JsonNode.Parse("""
            {"type":"object","properties":{"a":{"type":"array","uniqueItems":true},"uniqueItems":{"type":"string"}},
             "required":["uniqueItems","a"]}
            """)!.AsObject();
        Require(Qwen4Grammar.Prepare(ordered));
        var fields = ordered["properties"]!.AsObject();
        Require(fields.First().Key == "uniqueItems" && !fields["a"]!.AsObject().ContainsKey("uniqueItems"));

        using var grammar = new Qwen4Grammar(root, model);
        string file = Qwen4Assets.GrammarFile(root, 1);
        File.WriteAllText(file, "\0{\"type\":\"integer\",\"const\":7}");
        grammar.Reset(1);
        Require(grammar.Registered && grammar.Allowed(248068).IsEmpty);
        grammar.Accept(42);
        Require(grammar.Allowed(42).IsEmpty);
        grammar.Accept(248069);
        Require(File.ReadAllBytes(file)[0] == 0);

        // Seven is one byte-level token (ASCII code minus 33) in the pinned vocabulary.
        int seven = '7' - 33;
        var mask = grammar.Allowed(248069);
        Require(mask.Length == Qwen4.Vocab / 32 && Permits(mask, seven) && !Permits(mask, seven - 1));
        Require(!Permits(mask, 248046) && !Permits(mask, 248044));
        grammar.Accept(seven);
        Require(File.ReadAllBytes(file)[0] == Qwen4Assets.SchemaMask);
        mask = grammar.Allowed(seven);
        Require(Permits(mask, 248046) && !Permits(mask, seven));
        grammar.Accept(248046);
        Require(grammar.Ended && grammar.Parent is null);

        grammar.Reset(1);
        File.Delete(file);
        Require(Permits(grammar.Allowed(248069), seven));
        grammar.Accept(seven);
        Require(!File.Exists(file));
        grammar.Reset(2);
        Require(!grammar.Registered && grammar.Allowed(42).IsEmpty);
        File.WriteAllText(file, "\0");
        grammar.Reset(1);
        mask = grammar.Allowed(248069);
        Require(Permits(mask, '{' - 33) && !Permits(mask, '[' - 33));
        grammar.Accept('{' - 33);
        Require(File.ReadAllBytes(file)[0] == Qwen4Assets.JsonMask);
        grammar.Reset(2);
        Require(!grammar.Registered);
        File.WriteAllBytes(file, [0, Qwen4Assets.FeedbackMarker, 19, 1, 0, 0, 0, 0, 0, 0, 10, 2, 0, 0]);
        grammar.Reset(1);
        Require(grammar.Registered && grammar.Parent == (275UL, 522) && !grammar.Ended);
        grammar.RejectFeedback();
        Require(File.ReadAllBytes(file)[0] == Qwen4Assets.StaleFeedback);
        grammar.Reset(2);
        Require(grammar.Parent is null && !grammar.Ended && !grammar.Registered);
    }

    private static bool Permits(ReadOnlySpan<uint> mask, int token) => (mask[token >> 5] & (1u << (token & 31))) != 0;

    private static void Require(bool condition)
    {
        if (!condition)
        {
            throw new InvalidDataException("Qwen4 grammar check failed.");
        }
    }
}
