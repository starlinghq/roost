using Starlings.Roost.Abi;

namespace Roost.KernelOps.Tests.Cuda;

/// <summary>
/// ROOST_FLAG_GRAPH_CAPTURABLE: a decode step (RmsNorm, Gemm, Rope, PagedAttention, CacheWrite) is captured into a CUDA graph after
/// planning, replayed, and must match the eager run bit for bit. Calls that allocate or synchronise fail under capture.
/// </summary>
internal static unsafe class GraphCase
{
    public static void Run(Ctx c)
    {
        const int batch = 4, hidden = 1024, qh = 8, kh = 2, hd = 256, ps = 16;
        Seq[] seqs = [new(1, 40), new(1, 17), new(1, 300), new(1, 64)];
        using AttentionCases.Batch x = AttentionCases.Make(c, seqs, ps, TensorLayout.PagedNhd);
        using var h = new Buf(DType.BF16, batch * hidden).Randn(c.Rng, 2.0);
        using var nw = new Buf(DType.BF16, hidden).Randn(c.Rng, 0.2, 1.0);
        using var normed = new Buf(DType.BF16, batch * hidden);
        using var wq = new Buf(DType.BF16, (long)qh * hd * hidden).Randn(c.Rng, 1.0 / Math.Sqrt(hidden));
        using var q = new Buf(DType.BF16, (long)batch * qh * hd);
        using var k = new Buf(DType.BF16, (long)batch * kh * hd).Randn(c.Rng);
        using var v = new Buf(DType.BF16, (long)batch * kh * hd).Randn(c.Rng);
        using var pos = Buf.Ints(39, 16, 299, 63);
        using var o = new Buf(DType.BF16, (long)batch * qh * hd);
        // The new token's slot: the last position of each sequence, in its (shuffled) page.
        var slots = new long[batch];
        for (int b = 0; b < batch; b++)
        {
            int page = x.KvIndices.As<int>()[x.KvIndptr.As<int>()[b + 1] - 1];
            slots[b] = ((long)page * ps) + x.LastLen.As<int>()[b] - 1;
        }

        using var slot = Buf.Longs(slots);
        h.Up();
        nw.Up();
        wq.Up();
        k.Up();
        v.Up();
        pos.Up();
        slot.Up();
        AttentionCases.Upload(x);

        var norm = new RmsNormParams { StructSize = (uint)sizeof(RmsNormParams), Input = h.DevSpan, Weight = nw.DevSpan, Output = normed.DevSpan, Rows = batch, Dim = hidden, Eps = 1e-6f };
        var gemm = new GemmParams { StructSize = (uint)sizeof(GemmParams), A = normed.DevSpan, B = wq.DevSpan, D = q.DevSpan, M = batch, N = (ulong)(qh * hd), K = hidden, TransposeB = 1, Alpha = 1f, ShapeBucket = 8 };
        var rope = new RopeParams { StructSize = (uint)sizeof(RopeParams), Q = q.DevSpan, K = k.DevSpan, Positions = pos.DevSpan, Tokens = batch, QHeads = qh, KvHeads = kh, HeadDim = hd, RotaryDim = 64, Theta = 1e7f };
        var write = new CacheWriteParams { StructSize = (uint)sizeof(CacheWriteParams), K = k.DevSpan, V = v.DevSpan, KCache = x.K.DevSpan, VCache = x.V.DevSpan, SlotMapping = slot.DevSpan, Tokens = batch, KvHeads = kh, HeadDim = hd, PageSize = ps, KvLayout = TensorLayout.PagedNhd, KScale = 1f, VScale = 1f };
        // Attention reads the Gemm output. The Batch keeps its own Q buffer (disposed with it); q is disposed by its own using.
        PagedAttentionParams attn = AttentionCases.Params(x, o, AttentionMode.Decode, true);
        attn.Q = q.DevSpan;
        using WorkspaceSet wsGemm = c.Lib.MakeWorkspace("gemm-cublaslt", ref gemm);
        using WorkspaceSet wsAttn = c.Lib.MakeWorkspace("paged-attention-flashinfer-fa2", ref attn);
        c.Lib.PlanWith("gemm-cublaslt", ref gemm, wsGemm, c.Stream);
        c.Lib.PlanWith("paged-attention-flashinfer-fa2", ref attn, wsAttn, c.Stream);

        void Step(bool sync)
        {
            c.Lib.CheckStatus(c.Lib.Try("rms-norm-flashinfer", ref norm, c.Stream), "rms-norm");
            c.Lib.RunWith("gemm-cublaslt", ref gemm, wsGemm, c.Stream, sync: false);
            c.Lib.CheckStatus(c.Lib.Try("rope-roost", ref rope, c.Stream), "rope");
            c.Lib.CheckStatus(c.Lib.Try("cache-write-roost", ref write, c.Stream), "cache-write");
            c.Lib.RunWith("paged-attention-flashinfer-fa2", ref attn, wsAttn, c.Stream, sync: false);
            if (sync)
            {
                Cuda.Sync(c.Stream);
            }
        }

        // Eager reference. The Rope and CacheWrite steps modify q, k and the pool, so snapshot the inputs and restore them.
        using var kSave = k.Clone();
        using var poolK = x.K.Clone();
        using var poolV = x.V.Clone();
        Step(sync: true);
        using var eager = Ctx.Fetch(o);
        using var eagerK = Ctx.Fetch(k);
        void Restore()
        {
            // RoPE rotates k in place. Restore the allocation bound to both Rope and CacheWrite.
            Cuda.ToDevice(k.Dev, kSave.Host, kSave.Bytes);
            Cuda.ToDevice(x.K.Dev, poolK.Host, poolK.Bytes);
            Cuda.ToDevice(x.V.Dev, poolV.Host, poolV.Bytes);
            o.FillDevice(0xFF);
        }

        Restore();
        (nint graph, nint exec) = (0, 0);
        try
        {
            (graph, exec) = Cuda.Capture(c.Stream, () => Step(sync: false));
        }
        catch (Exception e)
        {
            c.Check("Graph: decode step (RmsNorm, Gemm, Rope, CacheWrite, PagedAttention) captured", false, e.Message);
            Cuda.ClearError();
            return;
        }

        c.Check("Graph: decode step (RmsNorm, Gemm, Rope, CacheWrite, PagedAttention) captured", true);
        Cuda.Launch(exec, c.Stream);
        Cuda.Sync(c.Stream);
        using var replay = Ctx.Fetch(o);
        using var replayK = Ctx.Fetch(k);
        c.Check("Graph: replay rotated keys equal eager keys bitwise", Compare.BytesEqual(eagerK, replayK));
        c.Check("Graph: replay output equals the eager step bitwise", Compare.BytesEqual(eager, replay));
        Restore();
        Cuda.Launch(exec, c.Stream);
        Cuda.Sync(c.Stream);
        using var replay2 = Ctx.Fetch(o);
        using var replayK2 = Ctx.Fetch(k);
        c.Check("Graph: second replay rotated keys equal eager keys bitwise", Compare.BytesEqual(eagerK, replayK2));
        c.Check("Graph: second replay (state restored) equals the first", Compare.BytesEqual(replay, replay2));
        Cuda.Destroy(graph, exec);
        ReplayProjection(c);
    }

    // Replay with new token IDs and different selected rows at the same device addresses. Comparing
    // the intermediate values also detects a replay that produces valid logits from stale inputs.
    private static void ReplayProjection(Ctx c)
    {
        const int tokens = 4, dim = 512, vocab = 128;
        using var ids = Buf.Ints(11, 42, 17, 7);
        using var rows = Buf.Ints(0, 3);
        using var table = new Buf(DType.BF16, vocab * 2 * dim).Randn(c.Rng);
        using var q = new Buf(DType.BF16, tokens * 2 * dim);
        using var k = new Buf(DType.BF16, tokens * dim).Randn(c.Rng);
        using var qw = new Buf(DType.BF16, 256).Randn(c.Rng, 0.1, 1);
        using var kw = new Buf(DType.BF16, 256).Randn(c.Rng, 0.1, 1);
        using var y = new Buf(DType.BF16, tokens * dim);
        using var weight = new Buf(DType.BF16, vocab * dim).Randn(c.Rng, 0.05);
        using var logits = new Buf(DType.F32, 2 * vocab);
        table.Up();
        qw.Up();
        kw.Up();
        weight.Up();

        var embedding = new EmbeddingParams
        {
            StructSize = (uint)sizeof(EmbeddingParams), Ids = ids.DevSpan, Table = table.DevSpan,
            Output = q.DevSpan, Tokens = tokens, Dim = 2 * dim, Vocab = vocab,
        };
        var norm = new QkNormParams
        {
            StructSize = (uint)sizeof(QkNormParams), Q = q.DevSpan, K = k.DevSpan, QWeight = qw.DevSpan,
            KWeight = kw.DevSpan, Tokens = tokens, QHeads = 4, KvHeads = 2, HeadDim = 256, Eps = 1e-6f,
        };
        var gate = new ActAndMulParams
        {
            StructSize = (uint)sizeof(ActAndMulParams), Input = q.DevSpan, Output = y.DevSpan, Rows = tokens, Dim = dim,
        };
        var head = new LmHeadParams
        {
            StructSize = (uint)sizeof(LmHeadParams), Hidden = y.DevSpan, Rows = rows.DevSpan, Weight = weight.DevSpan,
            Logits = logits.DevSpan, Selected = 2, Dim = dim, Vocab = vocab, VocabPadded = vocab, ShapeBucket = 2,
        };
        using WorkspaceSet ws = c.Lib.MakeWorkspace("lm-head-cublaslt", ref head);
        c.Lib.PlanWith("lm-head-cublaslt", ref head, ws, c.Stream);

        void RestoreInputs()
        {
            ids.Up();
            rows.Up();
            k.Up();
            q.FillDevice(0xFF);
            y.FillDevice(0xFF);
            logits.FillDevice(0xFF);
        }

        void Run()
        {
            c.Lib.CheckStatus(c.Lib.Try("embedding-roost", ref embedding, c.Stream), "embedding");
            c.Lib.CheckStatus(c.Lib.Try("qk-norm-flashinfer", ref norm, c.Stream), "qk-norm");
            c.Lib.CheckStatus(c.Lib.Try("silu-and-mul-flashinfer", ref gate, c.Stream), "silu-and-mul");
            c.Lib.RunWith("lm-head-cublaslt", ref head, ws, c.Stream, sync: false);
        }

        RestoreInputs();
        Run();
        Cuda.Sync(c.Stream);
        var (graph, exec) = Cuda.Capture(c.Stream, Run);
        try
        {
            for (int i = 0; i < 2; i++)
            {
                ids.As<int>()[0] = 11 + i;
                rows.As<int>()[1] = 3 - i;
                RestoreInputs();
                Run();
                Cuda.Sync(c.Stream);
                using var eagerQ = Ctx.Fetch(q);
                using var eagerK = Ctx.Fetch(k);
                using var eagerY = Ctx.Fetch(y);
                using var eagerLogits = Ctx.Fetch(logits);
                RestoreInputs();
                Cuda.Launch(exec, c.Stream);
                Cuda.Sync(c.Stream);
                using var replayQ = Ctx.Fetch(q);
                using var replayK = Ctx.Fetch(k);
                using var replayY = Ctx.Fetch(y);
                using var replayLogits = Ctx.Fetch(logits);
                c.Check($"Graph: embedding and QkNorm replay {i}", Compare.BytesEqual(eagerQ, replayQ) && Compare.BytesEqual(eagerK, replayK));
                c.Check($"Graph: SiluAndMul replay {i}", Compare.BytesEqual(eagerY, replayY));
                c.Check($"Graph: LmHead replay {i}", Compare.BytesEqual(eagerLogits, replayLogits));
            }
        }
        finally
        {
            Cuda.Destroy(graph, exec);
        }
    }
}
