namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class VerificationTests
{
    // Force different accepted prefix lengths. Compare every output distribution
    // consumed by the sampler with an independent, single-token replay.
    internal static void Run(string weights, string table, string draft)
    {
        using var model = new Qwen4(weights, table, drafter: draft);
        int[] prompt = [248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271];
        int[] inputs = new int[Qwen4.VerifyRows];
        float[] scores = new float[Qwen4.VerifyRows * Qwen4.Vocab];
        float[] single = new float[Qwen4.Vocab];
        List<(int Token, float[] Values)> replay = [];
        model.Reset(speculate: true);
        model.Forward(prompt, single);
        int first = 760;
        foreach (var (width, take) in new[] { (4, 1), (4, 3), (4, 2), (4, 4), (3, 2), (2, 1), (1, 1), (4, 4), (6, 1), (6, 6), (5, 3), (6, 5), (7, 1), (7, 4), (7, 7), (2, 2), (7, 6), (7, 1), (7, 2), (7, 7) })
        {
            var window = inputs.AsSpan(0, width);
            int previous = model.ProposeSampled(first, window, scores.AsSpan(0, width * Qwen4.Vocab));
            for (int j = 0; j < take; ++j)
            {
                replay.Add((inputs[j], scores.AsSpan(j * Qwen4.Vocab, Qwen4.Vocab).ToArray()));
            }

            first = take < width ? (inputs[take] + 1) % Qwen4.Vocab : 198;
            model.Accept(window, take, previous);
        }

        // The last window accepted all seven rows. A subsequent ordinary
        // step must also consume the pending corrections, exactly once.
        model.DisableDrafting();
        model.Forward(first, single);
        replay.Add((first, single.ToArray()));
        model.Forward(198, single);
        replay.Add((198, single.ToArray()));

        model.Reset();
        model.Forward(prompt, single);
        foreach (var (token, values) in replay)
        {
            model.Forward(token, single);
            if (!single.AsSpan().SequenceEqual(values) || !Array.TrueForAll(single, float.IsFinite))
            {
                throw new InvalidDataException($"Target logits differ at position {model.Position - 1}.");
            }
        }

        Console.WriteLine($"PASS: {replay.Count} verified distributions match serial replay.");

        model.Reset(speculate: true);
        model.Forward(prompt, single);
        first = 760;
        var generated = new List<int>();
        for (int step = 0; step < 8; ++step)
        {
            int accepted = model.GreedyStep(first, inputs, out int proposed);
            if (proposed is < 1 or >= Qwen4.VerifyRows || accepted < 1 || accepted > proposed + 1)
            {
                throw new InvalidDataException("Invalid proposal or acceptance count.");
            }

            generated.AddRange(inputs.AsSpan(0, accepted));
            first = generated[^1];
        }

        model.Reset();
        model.Forward(prompt, single);
        first = 760;
        foreach (int token in generated)
        {
            model.Forward(first, single);
            if (token != Array.IndexOf(single, single.Max()))
            {
                throw new InvalidDataException($"Adaptive verification mismatch at position {model.Position - 1}.");
            }

            first = token;
        }

        Console.WriteLine($"PASS: {generated.Count} adaptive tokens match serial greedy decoding.");
    }
}
