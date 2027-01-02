using Starlings.Roost.Abi;

namespace Starlings.Roost.Worker.Rocm;

internal sealed partial class Qwen4
{
    internal const int VerifyRows = Strix.Qwen4Assets.VerifyRows;
    private const int ConvRing = Strix.Qwen4Assets.ConvRing;
    private const string DraftLayer = "mtp.layers.0.";
    private readonly bool _hasDraft;
    private const int IndexedTokens = 98304;
    internal bool CompactDraft { get; } = Strix.Qwen4Assets.CompactDraft;
    private int Candidates => IndexedTokens / (CompactDraft ? 256 : 128);
    private readonly bool _useDraftIndex = Environment.GetEnvironmentVariable("ROOST_STRIX_DRAFT_VOCAB") is "indexed-98304" or "compact-98304";
    private readonly int _draftVocab = Environment.GetEnvironmentVariable("ROOST_STRIX_DRAFT_VOCAB") switch
    {
        "16384" => 16384,
        "32768" => 32768,
        "65536" => 65536,
        "98304" or "indexed-98304" or "compact-98304" => IndexedTokens,
        _ => Vocab,
    };
    private bool _speculate, _drafting, _verifying;
    private int _traceBank, _acceptedUpdates;
    private float[] _calibration = [], _sampleCalibration = [];
    private float _confidence;
    private int _queued = -1;
    private DeviceSpan _draftVectors, _draftSigns;
    private DeviceSpan _draftResidual, _carry, _tokens, _best, _ids, _winner;
    private readonly Dictionary<string, (int K, int N, bool Experts)> _draftShapes = new(StringComparer.Ordinal);

    internal void DisableDrafting()
    {
        _queued = -1;
        _speculate = false;
    }

    private void LoadDraft(string path)
    {
        using var draft = new HgnFile(path);
        _calibration = Calibration("mtp.spec_cost.cal_g");
        _sampleCalibration = Calibration("mtp.spec_cost.cal_s");

        float[] Calibration(string name)
        {
            var bins = draft[name];
            if (bins.Storage != 1 || bins.Bytes != 50 * sizeof(float))
            {
                throw new InvalidDataException($"Expected 50 acceptance bins for {name}.");
            }

            var values = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(draft.Read(name)).ToArray();
            if (!Array.TrueForAll(values, p => p is >= 0 and <= 1))
            {
                throw new InvalidDataException($"Invalid acceptance probabilities for {name}.");
            }

            return values;
        }

        void Load(string name, uint type, params int[] shape) => Upload(name, type, shape, compact: false);

        void Upload(string name, uint type, int[] shape, bool compact)
        {
            string key = name + ".weight";
            var entry = draft[key];
            if (entry.Storage != type || !entry.Shape.AsSpan().SequenceEqual(shape))
            {
                throw new InvalidDataException($"Invalid MTP tensor {key}.");
            }

            var bytes = draft.Read(key);
            if (type == 0 && shape is [256, 2048])
            {
                bytes = PackLinear(bytes, 256);
            }

            if (type == 7 && shape is [_, _])
            {
                PackMixer(bytes, shape[0], shape[1]);
            }

            if (compact)
            {
                bytes = PackDraft(bytes, shape[0], shape[1]);
            }

            var device = _gpu.Allocate((ulong)bytes.Length, DType.U8);
            _gpu.Upload<byte>(device, bytes);
            if (type == 5 && shape is [256, var n, var k])
            {
                // Both expert stacks have 256 experts and a width
                // divisible by 256. Each block permutes 2,048 codes.
                uint elements = checked(256u * (uint)n * (uint)k);
                _gpu.Enqueue(_gpu.Lookup("mtp_repack"), elements / 2048, 1, device.Address);
            }

            _weights.Add(key, device);
        }

        void Dense(string name, int n, int k)
        {
            Upload(name, 7, [n, k], CompactDraft);
            _draftShapes.Add(name, (k, n, false));
        }

        void Experts(string name, int n, int k)
        {
            Load(name, 5, 256, n, k);
            _draftShapes.Add(name, (k, n, true));
        }

        void Mixer(string prefix, bool inject)
        {
            Load(prefix + "hc_norm", 0, 8192);
            Load(prefix + "input_mix_weight_down", 7, 256, 8192);
            Load(prefix + "input_mix_weight_up", 7, 8192, 256);
            if (inject)
            {
                Load(prefix + "block_inject_weight", 7, 4, 8192);
            }
        }

        Load("mtp.pre_fc_norm_embedding", 0, 2048);
        Load("mtp.pre_fc_norm_hidden", 0, 8192);
        Load("mtp.fc_embedding", 7, 2048, 2048);
        Load("mtp.fc_hidden", 7, 2048, 2048);
        Mixer(DraftLayer + "attn_hyper_connection.", true);
        Mixer(DraftLayer + "mlp_hyper_connection.", true);
        Mixer("mtp.hyper_connection_mixer.", false);
        const string Attn = DraftLayer + "self_attn.";
        Dense(Attn + "q_proj", 8192, 2048);
        Dense(Attn + "k_proj", 512, 2048);
        Dense(Attn + "v_proj", 512, 2048);
        Dense(Attn + "o_proj", 2048, 4096);
        Load(Attn + "q_norm", 0, 256);
        Load(Attn + "k_norm", 0, 256);
        Dense(Attn + "indexer.index_qk_proj", 640, 2048);
        Load(Attn + "indexer.q_layernorm", 0, 128);
        Load(Attn + "indexer.k_layernorm", 0, 128);
        const string Mlp = DraftLayer + "mlp.";
        Load(Mlp + "gate", 0, 256, 2048);
        Load(Mlp + "shared_expert_gate", 5, 1, 2048);
        Dense(Mlp + "shared_expert.gate_proj", 512, 2048);
        Dense(Mlp + "shared_expert.up_proj", 512, 2048);
        Dense(Mlp + "shared_expert.down_proj", 2048, 512);
        Experts(Mlp + "experts.gate_up_proj", 1024, 2048);
        Experts(Mlp + "experts.down_proj", 2048, 512);

        _indexed[40] = Alloc((Capacity / 4) * 128);
        _tail[40] = Alloc(Strix.Qwen4Assets.IndexRing * 128);
        _history[40] = Alloc(Capacity * 512);
        _state[40] = Alloc(Capacity * 512);
        _draftResidual = Alloc(Chunk * 8192);
        _tokens = Alloc(Chunk);
        _carry = Alloc(8192);
        if (_useDraftIndex)
        {
            // Recover the 128-row output transform once. Keep the right
            // scales separate and retain the original packed target weights.
            var head = _matrices["lm_head"];
            if (head is not { InterleavedBands: true, K: 2048, N: Vocab, Experts: 1 })
            {
                throw new InvalidDataException("Expected an interleaved vocabulary projection.");
            }

            // Alloc counts 32-bit words. Store one half and one sign bit per component.
            _draftVectors = Alloc(IndexedTokens * 1024);
            _draftSigns = Alloc(IndexedTokens * 64);
            _gpu.Enqueue(_gpu.Lookup("head_decode"), IndexedTokens / 128, 256,
                new Step { A = head.Packed.Address, C = _draftVectors.Address, X = Vocab / 128 });
            Run("head_index", IndexedTokens, _draftVectors, _draftSigns);
        }
    }

    // After the ordinary pair transpose, two adjacent Q8 codes share
    // a scale and offset. Each nibble reconstructs a multiple of 17.
    // Only the optional drafter uses these weights.
    internal static byte[] PackDraft(ReadOnlySpan<byte> source, int rows, int width)
    {
        if (rows < 1 || width is not (512 or 2048 or 4096) || source.Length != (long)rows * (width + (width / 16)))
        {
            throw new InvalidDataException("Invalid draft matrix geometry.");
        }

        int tail = width / 16;
        int stride = (width / 2) + tail;
        byte[] packed = GC.AllocateUninitializedArray<byte>(checked(rows * stride));
        for (int row = 0; row < rows; ++row)
        {
            var input = source.Slice(row * (width + tail), width + tail);
            var output = packed.AsSpan(row * stride, stride);
            for (int j = 0; j < width; j += 2)
            {
                output[j / 2] = (byte)(((input[j] + 8) / 17) | (((input[j + 1] + 8) / 17) << 4));
            }

            input[width..].CopyTo(output[(width / 2)..]);
        }

        return packed;
    }

    private void DraftProject(string name, DeviceSpan input, DeviceSpan output)
    {
        var (k, n, experts) = _draftShapes[name];
        Run(experts ? "mtp_experts" : CompactDraft ? "mtp_compact" : "mtp_linear", experts ? n : n / 8,
            input, _weights[name + ".weight"], output, _expertIds, x: k, y: n);
    }

    private void TopOne(Span<int> result, int vocabulary = Vocab, bool confidence = false)
    {
        EnqueueTopOne(vocabulary, confidence);
        FinishTopOne(result, confidence);
    }

    private void EnqueueTopOne(int vocabulary, bool confidence)
    {
        // Draft scoring has one row. Use the second row of peak scratch
        // to carry the 256 local softmax sums into the winner reduction.
        var mass = confidence ? _best : default;
        bool compact = _drafting && _useDraftIndex;
        int blocks = compact ? (Candidates + 255) / 256 : 256;
        Run("top_one", blocks, _logits, compact ? _qkv : default, _best, _ids, mass, x: vocabulary);
        Run("top_one", 1, _best, _ids, default, _winner, mass, x: blocks);
    }

    private void FinishTopOne(Span<int> result, bool confidence)
    {
        if (confidence)
        {
            Span<int> packed = stackalloc int[2];
            _gpu.Download<int>(_winner, packed);
            result[0] = packed[0];
            _confidence = BitConverter.Int32BitsToSingle(packed[1]);
        }
        else
        {
            _gpu.Download<int>(_winner, result);
        }

        foreach (int id in result)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)id, (uint)Vocab);
        }
    }

    // Consume each available (trunk hidden at t, token at t+1) pair, then save the
    // last trunk hidden for the next chunk. The prompt's first token has no predecessor.
    private void Prime(ReadOnlySpan<int> tokens, bool shifted, int position)
    {
        if (shifted)
        {
            Draft(tokens, true, position - 1, false);
        }
        else if (tokens.Length > 1)
        {
            Draft(tokens[1..], false, position, false);
        }

        Run("mtp_carry", 32, _residual, _carry, x: tokens.Length - 1, recurrent: true);
    }

    private int Draft(ReadOnlySpan<int> tokens, bool shifted, int position, bool score, bool confidence = false, bool enqueueOnly = false)
    {
        if (tokens.Length > 1)
        {
            Span<float> ids = stackalloc float[tokens.Length];
            for (int i = 0; i < ids.Length; ++i)
            {
                ids[i] = tokens[i];
            }

            _gpu.Upload<float>(_tokens, ids);
        }

        int targetPosition = _position, targetRows = _rows;
        _position = position;
        _rows = tokens.Length;
        _drafting = true;
        (_residual, _draftResidual) = (_draftResidual, _residual);
        try
        {
            Run("mtp_shift", 32, _draftResidual, _carry, _qkv, x: shifted ? 1 : 0);
            Run("grouped_norm", 1, _qkv, _weights["mtp.pre_fc_norm_hidden.weight"], _normalized, x: 8192);
            Run("mtp_embed", 8, _weights["embed_tokens.weight"], _gate, _tokens, x: tokens[0]);
            Run("grouped_norm", 1, _gate, _weights["mtp.pre_fc_norm_embedding.weight"], _mixed, x: 2048);
            Run("mtp_fc", 256, _normalized, _weights["mtp.fc_hidden.weight"], _mixed,
                _weights["mtp.fc_embedding.weight"], _residual);
            Mix(DraftLayer + "attn_hyper_connection.");
            Attention(DraftLayer + "self_attn.", 40, cacheOnly: !score);
            if (!score)
            {
                return -1;
            }

            Run("inject", 32, _residual, _inject, _result);
            Mix(DraftLayer + "mlp_hyper_connection.");
            FeedForward(DraftLayer + "mlp.");
            Run("inject", 32, _residual, _inject, _result);
            Run("mtp_carry", 32, _residual, _carry, x: 0, recurrent: true);
            Mix("mtp.hyper_connection_mixer.", false);
            var head = _matrices["lm_head"] with { N = _draftVocab };
            int vocabulary = _draftVocab;
            if (_useDraftIndex)
            {
                // Screen interleaved groups, then score one candidate per group.
                // _qkv maps compact scores back to IDs for the draft reduction.
                Run("head_query", 2, _mixed, head.Left, _rotated, _gate);
                Run("head_screen", IndexedTokens / 8, _draftSigns, _gate, head.Right, _partial);
                Run(CompactDraft ? "head_select256" : "head_select", Candidates / 8, _partial, _qkv, x: Candidates);
                Run("head_rerank", Candidates / 8, _draftVectors, _rotated, head.Right, _qkv, _logits, x: IndexedTokens);
                vocabulary = Candidates;
            }
            else
            {
                _gpu.Project(head, _mixed, _logits, _rotated, _partial, 1);
            }

            if (enqueueOnly)
            {
                EnqueueTopOne(vocabulary, true);
                return -1;
            }

            Span<int> token = stackalloc int[1];
            TopOne(token, vocabulary, confidence);
            return token[0];
        }
        finally
        {
            (_residual, _draftResidual) = (_draftResidual, _residual);
            _position = targetPosition;
            _rows = targetRows;
            _drafting = false;
        }
    }

    // After greedy acceptance we already know the next input. Launch
    // the first proposal while the host drains verified IDs. This uses
    // only draft state and scratch on the same stream. A reset discards
    // the pending result before the next request can consume it.
    internal void QueueDraft(int first)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)first, (uint)Vocab);
        if (!_speculate || _queued != -1 || _position == 0 || Capacity - _position < 2)
        {
            throw new InvalidOperationException("No room for a pending draft.");
        }

        Draft([first], true, _position - 1, true, enqueueOnly: true);
        _queued = first;
    }

    // The draft proposes only. Every returned ID comes from a target row.
    private int Propose(int first, Span<int> inputs, out int width, float[]? calibration)
    {
        if (!_speculate || _position == 0 || inputs.Length is < 1 or > VerifyRows || inputs.Length > Capacity - _position)
        {
            throw new InvalidOperationException("Speculation requires a primed target model and a bounded verification window.");
        }

        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)first, (uint)Vocab);
        if (_queued >= 0 && (_queued != first || calibration is null))
        {
            throw new InvalidOperationException("Unexpected pending draft.");
        }

        int start = _position;
        int previous = _last;
        inputs[0] = first;
        width = inputs.Length;
        float prefix = 1f;
        for (int i = 1; i < inputs.Length; ++i)
        {
            bool more = calibration is not null && i + 1 < inputs.Length;
            if (i == 1 && _queued >= 0)
            {
                FinishTopOne(inputs.Slice(1, 1), true);
                _queued = -1;
            }
            else
            {
                inputs[i] = Draft(inputs.Slice(i - 1, 1), true, start + i - 2, true, more);
            }

            if (more && calibration is not null)
            {
                // The smaller shortlist changes the normalization. Discount
                // later guesses by the confidence in the preceding prefix.
                // Keep the last proposal in every case. Only the target
                // selects emitted tokens. Sampling keeps its own calibration.
                bool stop;
                if (CompactDraft && ReferenceEquals(calibration, _calibration))
                {
                    stop = _confidence * prefix * MathF.Sqrt(prefix) < 0.6f;
                    prefix *= _confidence;
                }
                else
                {
                    int bin = Math.Clamp((int)(_confidence * calibration.Length), 0, calibration.Length - 1);
                    stop = calibration[bin] < 0.75f;
                }

                if (stop)
                {
                    width = i + 1;
                    break;
                }
            }
        }

        if (inputs.Length == 1)
        {
            if (_queued < 0)
            {
                Draft(inputs, true, start - 1, false);
            }

            _queued = -1;
        }

        return previous;
    }

    private int Constrain(Qwen4Grammar grammar, int input, int winner, int row)
    {
        var mask = grammar.Allowed(input);
        if (!mask.IsEmpty && (mask[winner >> 5] & (1u << (winner & 31))) == 0)
        {
            if (_tokenMask.Address == 0)
            {
                _tokenMask = _gpu.Allocate(Vocab / 32, DType.I32);
            }

            _gpu.Upload(_tokenMask, mask);
            Run("masked_top_one", 256, _logits, _tokenMask, _best, _ids, x: Vocab, y: row, recurrent: true);
            Run("top_one", 1, _best, _ids, default, _winner, x: 256, recurrent: true);
            Span<int> selected = stackalloc int[1];
            _gpu.Download<int>(_winner, selected);
            winner = selected[0];
        }

        grammar.Accept(winner);
        return winner;
    }

    internal int GreedyStep(int first, Span<int> result, out int proposed, Qwen4Grammar? grammar = null)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(result.Length, VerifyRows);
        Span<int> inputs = stackalloc int[result.Length];
        int previous = Propose(first, inputs, out int width, _calibration);
        proposed = width - 1;
        inputs = inputs[..width];
        ForwardCore(inputs, [], result[..width]);
        int count = 0;
        do
        {
            if (grammar is not null)
            {
                result[count] = Constrain(grammar, inputs[count], result[count], count);
            }

            ++count;
        }
        while (count < inputs.Length && inputs[count] == result[count - 1] && result[count - 1] is not (248046 or 248044));

        Accept(inputs, count, previous);
        return count;
    }

    internal int ProposeSampled(int first, Span<int> inputs, Span<float> logits, out int width, bool adaptive = true)
    {
        if (logits.Length != inputs.Length * Vocab)
        {
            throw new ArgumentException("Expected one target distribution per candidate.", nameof(logits));
        }

        int previous = Propose(first, inputs, out width, adaptive ? _sampleCalibration : null);
        ForwardCore(inputs[..width], logits[..(width * Vocab)], [], verifyScores: true);
        return previous;
    }

    // Convolution and index rings survive an unaccepted suffix. Rewind
    // DeltaNet by replaying only the accepted rank-one updates next time.
    internal void Accept(ReadOnlySpan<int> inputs, int count, int previous)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, inputs.Length);
        int start = _position - inputs.Length;
        _position = start + count;
        _acceptedUpdates = count - 1;
        _previous = count == 1 ? previous : inputs[count - 2];
        _last = inputs[count - 1];
        Prime(inputs[..count], false, start);
    }
}
