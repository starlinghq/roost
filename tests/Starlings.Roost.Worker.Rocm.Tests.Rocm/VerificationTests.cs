namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class VerificationTests
{
    // Force different accepted prefix lengths. Compare every output distribution
    // consumed by the sampler with an independent, single-token replay.
    internal static void Run(string weights, string table, string draft, string? root)
    {
        var catalog = new Strix.AdapterCatalog(typeof(VerificationTests).Assembly.Location, root);
        using var model = new Qwen4(weights, table, catalog, draft);
        for (int slot = -1; slot < catalog.Models.Count; ++slot)
        {
            Console.WriteLine($"Checking target slot {slot}.");
            Replay(model, slot);
        }

        if (catalog.Models.Count > 0)
        {
            Replay(model, -1);
        }
    }

    private static void Replay(Qwen4 model, int slot)
    {
        int[] prompt = [248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271];
        int[] inputs = new int[Qwen4.VerifyRows];
        float[] scores = new float[Qwen4.VerifyRows * Qwen4.Vocab];
        float[] single = new float[Qwen4.Vocab];
        List<(int Token, float[] Values)> replay = [];
        model.Reset(slot, speculate: true);
        model.Forward(prompt, single);
        int first = 760;
        foreach (var (width, take) in new[] { (4, 1), (4, 3), (4, 2), (4, 4), (3, 2), (2, 1), (1, 1), (4, 4), (6, 1), (6, 6), (5, 3), (6, 5), (7, 1), (7, 4), (7, 7), (2, 2), (7, 6), (7, 1), (7, 2), (7, 7), (8, 8), (9, 1), (10, 1), (10, 9), (8, 3), (9, 9), (10, 10) })
        {
            var window = inputs.AsSpan(0, width);
            int previous = model.ProposeSampled(first, window, scores.AsSpan(0, width * Qwen4.Vocab), out _, adaptive: false);
            for (int j = 0; j < take; ++j)
            {
                replay.Add((inputs[j], scores.AsSpan(j * Qwen4.Vocab, Qwen4.Vocab).ToArray()));
            }

            first = take < width ? (inputs[take] + 1) % Qwen4.Vocab : 198;
            model.Accept(window, take, previous);
        }

        // The last window accepted all ten rows. A subsequent ordinary
        // step must also consume the pending corrections, exactly once.
        model.DisableDrafting();
        model.Forward(first, single);
        replay.Add((first, single.ToArray()));
        model.Forward(198, single);
        replay.Add((198, single.ToArray()));

        model.Reset(slot);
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

        model.Reset(slot, speculate: true);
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

        model.Reset(slot);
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

        model.Reset(slot, speculate: true);
        model.Forward(prompt, single);
        first = 760;
        int offset = 0;
        while (offset < generated.Count)
        {
            model.QueueDraft(first);
            int width = Math.Min(inputs.Length, generated.Count - offset);
            int accepted = model.GreedyStep(first, inputs.AsSpan(0, width), out _);
            for (int i = 0; i < accepted; ++i)
            {
                if (inputs[i] != generated[offset++])
                {
                    throw new InvalidDataException("Queued proposal changed the verified sequence.");
                }
            }

            first = inputs[accepted - 1];
        }

        // Simulate cancellation with a proposal in flight, then a limit
        // shortened to a single position after the next proposal was queued.
        model.QueueDraft(first);
        model.Reset(slot, speculate: true);
        model.Forward(prompt, single);
        model.QueueDraft(760);
        if (model.GreedyStep(760, inputs.AsSpan(0, 1), out int drafted) != 1
            || drafted != 0 || inputs[0] != generated[0])
        {
            throw new InvalidDataException("Unexpected queued proposal at the token limit.");
        }

        model.QueueDraft(inputs[0]);
        model.DisableDrafting();
        if (model.Greedy(inputs.AsSpan(0, 1)) != generated[1])
        {
            throw new InvalidDataException("Disabling a pending proposal changed the next token.");
        }

        Console.WriteLine("PASS: Queued greedy proposals, cancellation and limit handling.");

        // Queue before the sampled call, consume only a prefix and force an
        // unrelated next draw. Unused rows must never reach the host sampler.
        model.Reset(slot, speculate: true);
        model.Forward(prompt, single);
        first = 760;
        replay.Clear();
        foreach (int bound in new[] { 7, 7, 3, 5, 2, 1, 7 })
        {
            model.QueueDraft(first);
            int previous = model.ProposeSampled(first, inputs.AsSpan(0, bound), scores.AsSpan(0, bound * Qwen4.Vocab), out int width);
            if (width < Math.Min(2, bound) || width > bound)
            {
                throw new InvalidDataException("Invalid sampled proposal width.");
            }

            int take = Math.Max(1, width - (bound % 2));
            for (int i = 0; i < take; ++i)
            {
                replay.Add((inputs[i], scores.AsSpan(i * Qwen4.Vocab, Qwen4.Vocab).ToArray()));
            }

            first = take < width ? (inputs[take] + 1) % Qwen4.Vocab : 198;
            model.Accept(inputs.AsSpan(0, width), take, previous);
        }

        model.QueueDraft(first);
        model.Reset(slot);
        model.Forward(prompt, single);
        foreach (var (token, values) in replay)
        {
            model.Forward(token, single);
            if (!single.AsSpan().SequenceEqual(values) || !Array.TrueForAll(single, float.IsFinite))
            {
                throw new InvalidDataException($"Sampled target mismatch at position {model.Position - 1}.");
            }
        }

        Console.WriteLine($"PASS: {replay.Count} adaptive sampled distributions match serial replay.");
    }
}
