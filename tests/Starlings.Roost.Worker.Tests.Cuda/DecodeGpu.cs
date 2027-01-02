using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Starlings.Roost.Abi;
using Starlings.Roost.Cuda;
using Starlings.Roost.Kernels;
using Starlings.Roost.Plans;
using Starlings.Roost.Worker.Eager;
using Starlings.Roost.Worker.Qwen35;
using Starlings.Roost.Worker.Tests.Support;
using Starlings.Roost.Worker.Weights;

// R-025 GPU phase: greedy decode of Qwen3.5-0.8B on the eager worker through the executor path (C2 plan in, C2 result out),
// then a dump of tokens, per-step logits and the op outputs of chosen steps for the CPU phase to compare.
//   usage: gpu --ckpt <dir> --lock <lock.toml> --manifest <manifest.toml> --kernels <dir> --out <dump> [--new-tokens N] [--trace-prompt 0] [--trace-decode 2] [--allow-untested] [--check-chunked-prefill]
// Run it through tools/gpu-lease (CUDA_VISIBLE_DEVICES selects the leased device; ordinal 0 here). Everything returns
// statuses or throws managed exceptions; nothing in it raises a signal.
internal static unsafe class DecodeGpu
{
    private const string Weights = "model.safetensors-00001-of-00001.safetensors";

    public static int Run(string[] args)
    {
        string Opt(string name, string? fallback = null) =>
            args.SkipWhile(a => a != name).Skip(1).FirstOrDefault() ?? fallback ?? throw new ArgumentException($"missing {name}");
        string ckpt = Opt("--ckpt");
        string lockPath = Opt("--lock");
        string manifestPath = Opt("--manifest");
        string kernels = Opt("--kernels");
        string outPath = Opt("--out");
        int newTokens = int.Parse(Opt("--new-tokens", "8"), CultureInfo.InvariantCulture);
        int tracePrompt = int.Parse(Opt("--trace-prompt", "0"), CultureInfo.InvariantCulture);
        int traceDecode = int.Parse(Opt("--trace-decode", "2"), CultureInfo.InvariantCulture);
        bool allowUntested = args.Contains("--allow-untested");

        var manifest = KernelManifest.Load(manifestPath);
        var lockFile = WeightLock.Load(lockPath);
        var locked = lockFile.Get(Weights);
        var model = new ProbedQwen35EagerModel();
        bool checkChunks = args.Contains("--check-chunked-prefill");
        var options = new EagerWorkerOptions
        {
            Device = 0,
            MaxTokens = checkChunks ? 640 : 64,
            MaxSequences = 1,
            MaxKvBlocks = checkChunks ? 80 : 8,
            AttentionBlocks = checkChunks ? 80 : 8,
            RecurrentSlots = 1,
            KernelDirectory = kernels,
            AllowUntested = allowUntested,
            KeepLogits = true,
        };

        using var executor = new EagerStepExecutor(model, options, manifest, Path.Combine(ckpt, Weights), locked);
        var identity = executor.Identity;
        Console.WriteLine($"identity: abi {identity.AbiVersion >> 16}.{identity.AbiVersion & 0xFFFF}, manifest {Convert.ToHexStringLower(identity.ManifestDigest.AsSpan())[..16]}, weights {Convert.ToHexStringLower(identity.WeightsDigest.AsSpan())[..16]}");
        var uuid = new byte[16];
        var reject = executor.OpenDevice(0, uuid);
        Console.WriteLine($"OpenDevice: {reject}; device id {Convert.ToHexStringLower(uuid)}");
        if (reject != Starlings.Roost.Transport.HandshakeReject.None)
        {
            Console.Error.WriteLine(executor.DeviceOpenError);
            return 3;
        }

        var worker = executor.Worker!;
        var device = worker.DeviceInfo;
        Console.WriteLine($"CUDA device {device.Ordinal} ({device.Name ?? "unknown GPU"}), SM {device.Sm}, runtime {device.RuntimeVersion}, driver API {device.DriverApiVersion}");
        if (device.Ordinal != 0 || device.Sm != worker.Library.Sm || device.RuntimeVersion.Major != manifest.CudaMajor ||
            device.DriverApiVersion.Major < manifest.CudaMajor)
        {
            Console.Error.WriteLine("CUDA device, runtime or library mismatch");
            return 3;
        }

        var clock = Stopwatch.StartNew();
        reject = executor.LoadWeights();
        Console.WriteLine($"LoadWeights: {reject}, {clock.Elapsed.TotalSeconds:F1} s; sha256 {worker.Weights?.Verification.Sha256}");
        if (reject != Starlings.Roost.Transport.HandshakeReject.None)
        {
            return 4;
        }

        int sm = worker.Sm;
        Console.WriteLine($"device SM {sm}; library {worker.Library.Name}, abi {worker.Library.AbiVersion >> 16}.{worker.Library.AbiVersion & 0xFFFF}, SM status {worker.Library.SmStatus}");
        Console.WriteLine($"device memory: {worker.Allocator.AllocatedBytes / 1048576.0:F0} MiB allocated, {worker.Allocator.PinnedBytes / 1048576.0:F1} MiB pinned");
        foreach (var (purpose, bytes) in worker.Allocator.Report())
        {
            Console.WriteLine($"  {purpose}: {bytes / 1048576.0:F1} MiB");
        }

        string libraryPath = worker.Library.Path;
        var dump = new Dump
        {
            Device = $"SM {sm}",
            Sm = sm,
            LibrarySha256 = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(libraryPath))),
        };
        Console.WriteLine($"library file {Path.GetFileName(libraryPath)} sha256 {dump.LibrarySha256}");

        Span<byte> resultBuffer = new byte[4096];
        int failures = 0;
        for (int pi = 0; pi < Prompts.All.Length; pi++)
        {
            var (name, ids) = Prompts.All[pi];
            var tokens = new List<int>();
            var logits = new List<float[]>();
            var prompt = new PromptDump { Name = name, Ids = ids, Tokens = [] };
            var generated = new List<int>();
            for (int step = 0; step < newTokens; step++)
            {
                int[] stepTokens = step == 0 ? ids : [generated[^1]];
                int offset = step == 0 ? 0 : ids.Length + step - 1;
                int pages = (offset + stepTokens.Length + 15) / 16;
                var blocks = Enumerable.Range(0, pages).ToArray();
                var bytes = PlanWriter.Write((ulong)(step + 1), 2, new TestSequence(1, stepTokens, offset, blocks, 0) { MaxNewTokensLeft = (uint)(newTokens - step) });
                bool traced = pi == tracePrompt && step <= traceDecode;
                if (traced)
                {
                    ProbeState.Recorder = new Recorder { Read = ReadDevice(worker) };
                }

                var outcome = executor.Execute(bytes, resultBuffer);
                var recorder = ProbeState.Recorder;
                ProbeState.Recorder = null;
                if (outcome.Fault != FaultClass.None)
                {
                    Console.WriteLine($"FAIL prompt {name} step {step}: fault {outcome.Fault} code {outcome.ErrorCode}");
                    failures++;
                    break;
                }

                var result = resultBuffer[..outcome.ResultBytes];
                var h = MemoryMarshal.Read<StepResultHeader>(result);
                int token = MemoryMarshal.Read<int>(result[(int)h.TokenIds.Offset..]);
                var rs = MemoryMarshal.Read<ResultSequence>(result[(int)h.Sequences.Offset..]);
                int viaWorker = worker.LastOutput!.Tokens[0];
                if (token != viaWorker || h.StepId != (ulong)(step + 1) || rs.SequenceHandle != 1 || rs.TokenCount != 1)
                {
                    Console.WriteLine($"FAIL prompt {name} step {step}: result header disagrees with the worker's output ({token} vs {viaWorker})");
                    failures++;
                }

                generated.Add(token);
                logits.Add(worker.LastOutput.Logits!);
                var t = worker.LastOutput.Timings;
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {name} step {step}: {stepTokens.Length} token(s) -> {token}; upload {t.UploadNs / 1e3:F0} us, forward {t.ForwardNs / 1e6:F2} ms (eager, synchronised), argmax {t.SampleNs / 1e3:F0} us; finish {rs.Finish}"));
                if (traced)
                {
                    prompt.Traced[step] = recorder!.Snapshots;
                }
            }

            var final = new PromptDump { Name = name, Ids = ids, Tokens = [.. generated] };
            foreach (var l in logits)
            {
                final.Logits.Add(l);
            }

            foreach (var kv in prompt.Traced)
            {
                final.Traced[kv.Key] = kv.Value;
            }

            dump.Prompts.Add(final);
            Console.WriteLine($"prompt {name}: ids [{string.Join(' ', ids)}] -> greedy tokens [{string.Join(' ', generated)}]");
            tokens.Clear();
        }

        // Determinism: the first prompt again, bit for bit (every variant is flagged deterministic and batch invariant).
        {
            var (name, ids) = Prompts.All[0];
            var again = new List<float[]>();
            var generated = new List<int>();
            for (int step = 0; step < newTokens; step++)
            {
                int[] stepTokens = step == 0 ? ids : [generated[^1]];
                int offset = step == 0 ? 0 : ids.Length + step - 1;
                var blocks = Enumerable.Range(0, (offset + stepTokens.Length + 15) / 16).ToArray();
                var bytes = PlanWriter.Write((ulong)(100 + step), 2, new TestSequence(1, stepTokens, offset, blocks, 0));
                var outcome = executor.Execute(bytes, resultBuffer);
                generated.Add(worker.LastOutput!.Tokens[0]);
                again.Add(worker.LastOutput.Logits!);
                if (outcome.Fault != FaultClass.None)
                {
                    failures++;
                }
            }

            int differing = 0;
            for (int i = 0; i < again.Count; i++)
            {
                if (!again[i].AsSpan().SequenceEqual(dump.Prompts[0].Logits[i]))
                {
                    differing++;
                }
            }

            Console.WriteLine($"determinism: second run of '{name}' has {differing} of {again.Count} steps with logits that differ bitwise; tokens {(generated.SequenceEqual(dump.Prompts[0].Tokens) ? "identical" : "DIFFER")}");
            if (differing != 0)
            {
                failures++;
            }
        }

        // The plan reader refuses what the worker cannot run, on the host, before anything is launched.
        {
            var bad = PlanWriter.Write(200, 2, new TestSequence(1, [model.VocabSize], 0, [0], 0));
            var outcome = executor.Execute(bad, resultBuffer);
            Console.WriteLine($"plan with an out-of-vocabulary token id: {outcome.Fault}, code {outcome.ErrorCode} ({(PlanRejection)outcome.ErrorCode})");
            if (outcome.Fault != FaultClass.Recoverable || (PlanRejection)outcome.ErrorCode != PlanRejection.OutOfRange)
            {
                failures++;
            }

            var sampled = PlanWriter.Write(201, 2, new TestSequence(1, [760], 0, [0], 0) { Sampling = new PlanSampling { Temperature = 0.7f, TopP = 0.9f, TopK = 40 } });
            outcome = executor.Execute(sampled, resultBuffer);
            Console.WriteLine($"plan asking for temperature sampling: {outcome.Fault}, code {outcome.ErrorCode} ({(PlanRejection)outcome.ErrorCode})");
            if (outcome.Fault != FaultClass.Recoverable || (PlanRejection)outcome.ErrorCode != PlanRejection.Unsupported)
            {
                failures++;
            }

            // Contract version 5 and the grammar slot: the eager worker does not do these yet (#155), so it refuses them.
            var sampledInput = PlanWriter.WriteWithInput(203, 202, 2, new TestSequence(1, [SharedLayout.PendingTokenId], 5, [0], 0) { SampledInput = true });
            outcome = executor.Execute(sampledInput, resultBuffer);
            Console.WriteLine($"plan with a sampled-input row: {outcome.Fault}, code {outcome.ErrorCode} ({(PlanRejection)outcome.ErrorCode})");
            if (outcome.Fault != FaultClass.Recoverable || (PlanRejection)outcome.ErrorCode != PlanRejection.Unsupported)
            {
                failures++;
            }

            var grammar = PlanWriter.Write(204, 2, new TestSequence(1, [760], 0, [0], 0) { GrammarSlot = 0 });
            outcome = executor.Execute(grammar, resultBuffer);
            Console.WriteLine($"plan with grammar_slot 0: {outcome.Fault}, code {outcome.ErrorCode} ({(PlanRejection)outcome.ErrorCode})");
            if (outcome.Fault != FaultClass.Recoverable || (PlanRejection)outcome.ErrorCode != PlanRejection.Unsupported)
            {
                failures++;
            }
        }

        Console.WriteLine("variants chosen: " + string.Join(", ", worker.Session.ChosenVariants.OrderBy(static v => v.Op).Select(static v => $"{v.Op}={v.Variant}")));
        Console.WriteLine("kernel launches: " + string.Join(", ", worker.Session.Launches.OrderBy(static v => v.Key).Select(static v => $"{v.Key}={v.Value}")));
        dump.Save(outPath);
        Console.WriteLine($"dump written to {outPath}");
        if (failures == 0)
        {
            string weightPath = Path.Combine(ckpt, Weights);
            failures += CheckGreedyIds(new Qwen35EagerModel(), options, manifest, weightPath, locked, dump);
            // The one-token layout rounds up to 64 tokens. Exercise both an equal-sized arena
            // and one with room to stage gates, even when chunked prefill testing is off.
            failures += CheckDecodeGraph(executor, options with { MaxTokens = 64 }, manifest, weightPath, locked, expectGateScratch: false);
            failures += CheckDecodeGraph(executor, options with { MaxTokens = Math.Max(128, options.MaxTokens) }, manifest, weightPath, locked, expectGateScratch: true);
        }

        if (checkChunks && failures == 0)
        {
            failures += CheckChunkedPrefill(executor, model, options, manifest, Path.Combine(ckpt, Weights), locked);
        }

        Console.WriteLine(failures == 0 ? "PASS" : $"FAIL ({failures})");
        return failures == 0 ? 0 : 1;
    }

    // Keep an eager probe as the oracle. Cross a KV page boundary during replay, grow prefill
    // scratch on another request, change the page mapping, then reload the weights.
    private static int CheckDecodeGraph(EagerStepExecutor reference, EagerWorkerOptions options, KernelManifest manifest,
        string path, LockedFile locked, bool expectGateScratch)
    {
        const long Budget = 4L << 30;
        var model = new Qwen35EagerModel();
        using var candidate = new EagerStepExecutor(model, options with { BudgetBytes = Budget }, manifest, path, locked);
        if (candidate.OpenDevice(0, new byte[16]) != Starlings.Roost.Transport.HandshakeReject.None ||
            candidate.LoadWeights() != Starlings.Roost.Transport.HandshakeReject.None)
        {
            Console.WriteLine("FAIL opening the decode graph worker");
            return 1;
        }

        var worker = candidate.Worker!;
        var oracle = reference.Worker!;
        var result = new byte[StepResultWriter.SizeFor(1, 1)];
        ulong step = 0;
        var pattern = Prompts.All[2].Ids;
        foreach (int length in new[] { 45, 63, 15 })
        {
            if (length == 15)
            {
                worker.LoadWeights(path, locked);
                if (worker.Allocator.Report().Any(static item => item.Purpose == "decode graph reserve"))
                {
                    Console.WriteLine("FAIL graph reservation retained on reload");
                    return 1;
                }
            }

            int position = 0;
            int[] input = [.. Enumerable.Range(0, length).Select(i => pattern[i % pattern.Length])];
            for (int i = 0; i < 7; i++)
            {
                int count = (position + input.Length + model.BlockSize - 1) / model.BlockSize;
                int[] pages = [.. Enumerable.Range(0, count).Select(j => length == 63 ? options.AttentionBlocks - 1 - j : j)];
                var row = new TestSequence((ulong)length, input, position, pages, 0) { MaxNewTokensLeft = 8 };
                var plan = PlanWriter.Write(++step, 2, row);
                // Both prefills use the same GEMM bucket. Leave 256 KiB free, less than the
                // 18 * 20,992 bytes of extra native recurrent scratch the second one needs.
                using var pressure = length == 63 && i == 0 && worker.Session.DecodeReplays > 0
                    ? worker.Allocator.Allocate(Budget - worker.Allocator.AllocatedBytes - (256 << 10), "test pressure")
                    : null;
                if (reference.Execute(plan, result).Fault != FaultClass.None || candidate.Execute(plan, result).Fault != FaultClass.None ||
                    oracle.LastOutput!.Tokens[0] != worker.LastOutput!.Tokens[0] ||
                    !MemoryMarshal.AsBytes(oracle.LastOutput.Logits!.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(worker.LastOutput.Logits!.AsSpan())))
                {
                    Console.WriteLine($"FAIL decode graph logits or ID at step {step}");
                    return 1;
                }

                if (pressure is not null && worker.Allocator.Report().Any(static item => item.Purpose == "decode graph reserve"))
                {
                    Console.WriteLine("FAIL optional graph retained under workspace pressure");
                    return 1;
                }

                position += input.Length;
                input = [oracle.LastOutput.Tokens[0]];
            }
        }

        bool supported = worker.Sm == 86 && worker.Session.ChosenVariants
            .Where(static v => v.Op != OpId.PagedAttention)
            .All(v => worker.Library.Kernels.Any(k => k.VariantId == v.Variant && (k.Flags & VariantTraits.GraphCapturable) != 0));
        // Each of three batches warms, captures, then replays four steps. The longer prefill
        // replaces captured scratch, and the final batch follows a weight reload.
        long expected = supported ? 12 : 0;
        long replays = worker.Session.DecodeReplays;
        var allocations = worker.Allocator.Report();
        bool accounted = allocations.Sum(static x => x.Bytes) == worker.Allocator.AllocatedBytes &&
            allocations.Any(static x => x.Purpose == "decode graph reserve") == supported;
        Console.WriteLine($"decode graph: {step} ID and logit matches, replays={replays}, expected={expected}, accounted={accounted}");
        // Two small parallel projections in each of 18 recurrent and six attention layers.
        int parallel = worker.Session.CapturedParallelProjections;
        int expectedParallel = supported && worker.Session.ChosenVariants
            .Where(static v => v.Op == OpId.Gemm).All(static v => v.Variant == "gemm-cublaslt") ? 48 : 0;
        Console.WriteLine($"parallel decode projections={parallel}, expected={expectedParallel}");
        int gates = worker.Session.CapturedParallelGates;
        int expectedGates = expectedParallel == 48 && expectGateScratch ? 18 : 0;
        Console.WriteLine($"parallel decode gates={gates}, expected={expectedGates}, max tokens={options.MaxTokens}");
        return replays == expected && oracle.Session.DecodeReplays == 0 && accounted &&
            gates == expectedGates && oracle.Session.CapturedParallelGates == 0 &&
            parallel == expectedParallel && oracle.Session.CapturedParallelProjections == 0 &&
            worker.Session.Launches[OpId.Embedding] == (long)step && worker.Session.Launches[OpId.PagedAttention] == 6 * (long)step ? 0 : 1;
    }

    // The traced run keeps all logits and uses CpuOps.Argmax. Replay through the normal serving path, which
    // should download only ids with the new kernel and still work with a verified pre-Argmax library.
    private static int CheckGreedyIds(Qwen35EagerModel model, EagerWorkerOptions options, KernelManifest manifest, string path, LockedFile locked, Dump reference)
    {
        using var executor = new EagerStepExecutor(model, options with { KeepLogits = false }, manifest, path, locked);
        if (executor.OpenDevice(0, new byte[16]) != Starlings.Roost.Transport.HandshakeReject.None ||
            executor.LoadWeights() != Starlings.Roost.Transport.HandshakeReject.None)
        {
            Console.WriteLine("FAIL opening the id-only worker");
            return 1;
        }

        var worker = executor.Worker!;
        bool device = worker.Library.Kernels.Any(static k => k.Op == OpId.Argmax && k.VariantId == "argmax-roost");
        var result = new byte[StepResultWriter.SizeFor(1, 1)];
        ulong step = 0;
        int checkedIds = 0;
        foreach (var prompt in reference.Prompts)
        {
            for (int i = 0; i < prompt.Tokens.Length; i++)
            {
                int[] input = i == 0 ? prompt.Ids : [prompt.Tokens[i - 1]];
                int offset = i == 0 ? 0 : prompt.Ids.Length + i - 1;
                var blocks = Enumerable.Range(0, (offset + input.Length + model.BlockSize - 1) / model.BlockSize).ToArray();
                var row = new TestSequence(1, input, offset, blocks, 0) { MaxNewTokensLeft = (uint)(prompt.Tokens.Length - i) };
                if (i == 1)
                {
                    // This CUDA worker has no resident adapters. Switching unbound slots must leave base state intact.
                    foreach (int slot in new[] { 0, 1, 0 })
                    {
                        var rejected = executor.Execute(PlanWriter.Write(++step, 2, row with { LoraSlot = slot }), result);
                        if (rejected.Fault != FaultClass.Recoverable || (PlanRejection)rejected.ErrorCode != PlanRejection.Unsupported)
                        {
                            Console.WriteLine($"FAIL unbound LoRA slot {slot} was not refused as unsupported");
                            return 1;
                        }
                    }
                }

                var outcome = executor.Execute(PlanWriter.Write(++step, 2, row), result);
                if (outcome.Fault != FaultClass.None)
                {
                    Console.WriteLine($"FAIL id-only {prompt.Name} step {i}: {outcome.Fault} code {outcome.ErrorCode}");
                    return 1;
                }

                var header = MemoryMarshal.Read<StepResultHeader>(result);
                int token = MemoryMarshal.Read<int>(result.AsSpan((int)header.TokenIds.Offset));
                if (header.StepId != step || header.TokenIds.Count != 1 || token != prompt.Tokens[i] || worker.LastOutput!.Logits is not null)
                {
                    Console.WriteLine($"FAIL id-only {prompt.Name} step {i}: token {token}, expected {prompt.Tokens[i]}");
                    return 1;
                }

                checkedIds++;
            }
        }

        // These prompts have between 2 and 31 tokens. Only their one-token decode steps can
        // select the native recurrent kernel. The earlier library always uses AOT.
        const string Native = "gated-delta-rule-recurrent-cuda";
        bool expectNative = worker.Sm == 86 && worker.Library.Kernels.Any(static k => k.VariantId == Native)
            && reference.Prompts.Any(static p => p.Tokens.Length > 1);
        bool native = worker.Session.ChosenVariants.Any(static v => v.Variant == Native);
        if (native != expectNative)
        {
            Console.WriteLine($"FAIL native recurrent decode={native}, expected={expectNative}");
            return 1;
        }

        long launches = worker.Session.Launches.GetValueOrDefault(OpId.Argmax);
        Console.WriteLine($"id-only replay: {checkedIds} tokens matched host argmax, device variant present={device}, Argmax launches={launches}");
        return launches == (device ? checkedIds : 0) ? 0 : 1;
    }

    // Compare the opt-in worker against the original recurrent path through the same C2 plans.
    // Grow the chunk workspace, use a nonzero initial state, decode, then repeat from a fresh slot.
    private static int CheckChunkedPrefill(EagerStepExecutor reference, ProbedQwen35EagerModel model, EagerWorkerOptions options, KernelManifest manifest, string path, LockedFile locked)
    {
        using var candidate = new EagerStepExecutor(model, options with { UseChunkedGdnPrefill = true, KeepLogits = false }, manifest, path, locked);
        if (candidate.OpenDevice(0, new byte[16]) != Starlings.Roost.Transport.HandshakeReject.None ||
            candidate.LoadWeights() != Starlings.Roost.Transport.HandshakeReject.None)
        {
            Console.WriteLine("FAIL opening the chunked prefill worker");
            return 1;
        }

        var session = candidate.Worker!.Session;
        var result = new byte[StepResultWriter.SizeFor(1, 1)];
        var pattern = Prompts.All[2].Ids;
        int[] prompt = [.. Enumerable.Range(0, 1089).Select(i => pattern[i % pattern.Length])];
        ulong step = 1000;
        for (ulong handle = 1; handle <= 2; handle++)
        {
            int position = 0;
            int last = 0;
            foreach (int length in new[] { 512, 577, 1, 1 })
            {
                int[] input = length == 1 ? [last] : prompt[position..(position + length)];
                var pages = Enumerable.Range(0, (position + length + model.BlockSize - 1) / model.BlockSize).ToArray();
                var row = new TestSequence(handle, input, position, pages, 0) { MaxNewTokensLeft = 8 };
                var plan = PlanWriter.Write(++step, 2, row);
                if (reference.Execute(plan, result).Fault != FaultClass.None || candidate.Execute(plan, result).Fault != FaultClass.None)
                {
                    Console.WriteLine($"FAIL chunked prefill step {step}");
                    return 1;
                }

                last = reference.Worker!.LastOutput!.Tokens[0];
                if (candidate.Worker.LastOutput!.Tokens[0] != last)
                {
                    Console.WriteLine($"FAIL chunked prefill step {step} disagrees with recurrent greedy ID {last}");
                    return 1;
                }

                position += length;
            }
        }

        bool chunk = session.ChosenVariants.Any(static v => v.Variant == "gated-delta-rule-chunk-aot");
        bool decode = session.ChosenVariants.Any(static v => v.Variant == "gated-delta-rule-recurrent-aot");
        bool original = reference.Worker!.Session.ChosenVariants.All(static v => v.Variant != "gated-delta-rule-chunk-aot");
        Console.WriteLine($"chunked prefill: 8 IDs matched, chunk={chunk}, recurrent decode={decode}, reference stayed recurrent={original}");
        const string Native = "gated-delta-rule-recurrent-cuda";
        var defaults = reference.Worker!.Session;
        bool expected = defaults.Sm == 86 && reference.Worker.Library.Kernels.Any(static k => k.VariantId == Native);
        bool native = defaults.ChosenVariants.Any(static v => v.Variant == Native);
        bool aot = defaults.ChosenVariants.Any(static v => v.Variant == "gated-delta-rule-recurrent-aot");
        bool optIn = session.ChosenVariants.All(static v => v.Variant != Native);
        Console.WriteLine($"native recurrent prefill={native}, expected={expected}, AOT short prefill={aot}, chunk opt-in preserved={optIn}");
        return chunk && decode && original && native == expected && aot && optIn ? 0 : 1;
    }

    private static Func<Starlings.Roost.DeviceSpan, long, float[]> ReadDevice(EagerWorker worker) => (span, elements) =>
    {
        CudaCheck.Runtime(CudaRuntime.cudaStreamSynchronize(worker.Session.Stream), "cudaStreamSynchronize");
        long bytes = elements * (span.Dtype == Starlings.Roost.Abi.DType.F32 ? 4 : 2);
        var host = new byte[bytes];
        fixed (byte* p = host)
        {
            CudaCheck.Runtime(CudaRuntime.cudaMemcpy(p, (void*)span.Address, (nuint)bytes, CudaRuntime.cudaMemcpyDeviceToHost), "cudaMemcpy");
            return HostReader.Convert(p, span.Dtype, elements);
        }
    };
}
