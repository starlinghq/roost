using System.Runtime.InteropServices;
using Starlings.Roost.Abi;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm;

// Experimental eager execution of the text-only Qwen4-35B-A3B HT4 geometry on one gfx1151 APU.
// A model owns its session and one sequence slot. Starting at position zero resets recurrent state.
internal sealed partial class Qwen4 : IDisposable
{
    internal static readonly int Chunk = Qwen4Assets.TokensPerStep;
    private int _rows = 1;
    private const int PromptRows = 128;
    private bool _tiledPrompt;

    internal static string RoutePlanner(int rows, bool tiles) => tiles ? "wmma_plan" : rows switch
    {
        >= 8 and <= PromptRows => "prompt_plan",
        >= 5 and <= 7 => "window_plan",
        _ => "bundle",
    };

    private bool _canJoin = true;
    private bool _unfused;
    private bool Join => _canJoin && Window && !_drafting && !_unfused;
    private bool Window => _verifying && _rows is >= 2 and <= VerifyRows;
    private bool UseTiles => _tiledPrompt && _rows >= 16;
    internal const int Vocab = 248320;
    internal const int Capacity = Qwen4Assets.Blocks * Qwen4Assets.BlockSize;
    private const int Eos = 248044;
    private const string Table = "layers.1.ple.ngram_embedding.weight";
    private readonly HipSession _gpu;
    private readonly HgnFile _table;
    private readonly Dictionary<string, nint> _functions = new(StringComparer.Ordinal);
    private readonly Dictionary<string, DeviceSpan> _weights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Ht4Matrix> _matrices = new(StringComparer.Ordinal);
    private readonly DeviceSpan[] _indexed = new DeviceSpan[41];
    private readonly DeviceSpan[] _tail = new DeviceSpan[41];
    private readonly DeviceSpan _indexQk, _scores, _chosen;
    private readonly DeviceSpan[] _state = new DeviceSpan[41];
    private readonly DeviceSpan[] _history = new DeviceSpan[41];
    private readonly ulong[] _multipliers, _offsets, _sizes;
    private readonly float[] _fp8 = new float[256];
    private readonly float[] _embedding = new float[2049 * Chunk];
    private DeviceSpan _residual;
    private readonly DeviceSpan _normalized, _low, _gate, _inject, _mixed;
    private readonly DeviceSpan _qkv, _z, _a, _b, _values, _result, _tableRow, _pleHistory;
    private readonly DeviceSpan _logits, _rotated, _partial;
    private DeviceSpan _tokenMask;
    private readonly DeviceSpan _groups, _expertIds, _expertGates, _expertWeights, _gateUp, _active, _expertOut;
    private readonly DeviceSpan _sharedGate, _sharedUp, _shared, _sharedOut, _sharedWeight;
    private int _position;
    private int _last = Eos, _previous = Eos;

    internal int Position => _position;

    [StructLayout(LayoutKind.Sequential)]
    internal struct Step
    {
        internal nint A, B, C, D, E, F, G, H, I, J;
        internal int X, Y, Z, T;
    }

    private DeviceSpan Alloc(int size) => _gpu.Allocate(checked((ulong)size), DType.F32);

    internal Qwen4(string checkpoint, string table, Strix.AdapterCatalog? catalog = null, string? drafter = null)
    {
        using var file = new HgnFile(checkpoint);
        _table = new HgnFile(table);
        try
        {
            _gpu = new HipSession();
            try
            {
                _indexQk = Alloc(640 * Chunk);
                _scores = Alloc((Capacity / 4) * Chunk);
                _chosen = _gpu.Allocate((ulong)(513 * Chunk), DType.I32);
                _rotated = Alloc(16384 * Chunk);
                _partial = Alloc(Math.Max(Vocab, 16384 * Math.Max(8 * 32, Chunk)));
                _residual = Alloc(8192 * Chunk);
                _normalized = Alloc(8192 * Chunk);
                _low = Alloc(256 * Chunk);
                _gate = Alloc(8192 * Chunk);
                _inject = Alloc(4 * Chunk);
                _mixed = Alloc(2048 * Chunk);
                _result = Alloc(2048 * Chunk);
                _qkv = Alloc(8192 * Chunk);
                _z = Alloc(4096 * Chunk);
                _a = Alloc(512 * Chunk);
                _b = Alloc(512 * Chunk);
                _values = Alloc(4096 * Chunk);
                _tableRow = Alloc(2049 * Chunk);
                _pleHistory = Alloc(8192 * 3 * ConvRing);
                _groups = _gpu.Allocate((ulong)(1 + (18 * (256 + (Chunk / 2)))), DType.I32);
                _expertIds = _gpu.Allocate((ulong)(8 * Chunk), DType.I32);
                _expertGates = Alloc(256 * Chunk);
                _expertWeights = Alloc(8 * Chunk);
                _gateUp = Alloc(8192 * Chunk);
                _active = Alloc(4096 * Chunk);
                _expertOut = Alloc(16384 * Chunk);
                _sharedGate = Alloc(512 * Chunk);
                _sharedUp = Alloc(512 * Chunk);
                _shared = Alloc(512 * Chunk);
                _sharedOut = Alloc(2048 * Chunk);
                _sharedWeight = Alloc(1 * Chunk);
                _logits = Alloc(Vocab * (drafter is null ? 1 : VerifyRows));
                const string Ngrams = "layers.1.ple.ple_embedding.";
                _multipliers = Numbers(file, Ngrams + "layer_multipliers", 3);
                _offsets = Numbers(file, Ngrams + "ngram_heads_offsets", 16);
                _sizes = Numbers(file, Ngrams + "ngram_heads_vocab_sizes", 16);
                InitTable();
                _best = Alloc(256 * VerifyRows);
                _ids = _gpu.Allocate(256 * VerifyRows, DType.I32);
                _winner = _gpu.Allocate(VerifyRows, DType.I32);
                _hasDraft = drafter is not null;
                LoadWeights(file);
                if (drafter is not null)
                {
                    LoadDraft(drafter);
                }

                if (catalog is not null)
                {
                    LoadAdapters(catalog);
                }
            }
            catch
            {
                _gpu.Dispose();
                throw;
            }
        }
        catch
        {
            _table.Dispose();
            throw;
        }
    }

    private static ulong[] Numbers(HgnFile file, string name, int count)
    {
        if (file[name].Storage != 4 || file[name].Bytes != 8L * count)
        {
            throw new InvalidDataException(name);
        }

        return MemoryMarshal.Cast<byte, ulong>(file.Read(name)).ToArray();
    }

    private void InitTable()
    {
        if (Qwen4Assets.CompactDraft)
        {
            _table.MapTable();
        }

        var entry = _table[Table];
        if (entry.Storage != 10 || entry.Shape is not [128, 1250028, 128])
        {
            throw new InvalidDataException("Unexpected n-gram table.");
        }

        Span<byte> tail = stackalloc byte[4];
        _table.ReadSlice(Table, entry.Bytes - 4, tail);
        float scale = BitConverter.ToSingle(tail);
        if (!float.IsFinite(scale) || scale <= 0 || _sizes.Contains(0UL))
        {
            throw new InvalidDataException("Invalid n-gram table metadata.");
        }

        for (int i = 0; i < _fp8.Length; i++)
        {
            int e = (i >> 3) & 15, f = i & 7;
            float v = e == 0 ? f / 512f : MathF.ScaleB(1 + (f / 8f), e - 7);
            _fp8[i] = (i & 127) == 127 ? float.NaN : v * (i < 128 ? scale : -scale);
        }
    }

    private void Gather(int token, int index)
    {
        Span<byte> bytes = stackalloc byte[128];
        ulong hash = ((ulong)token * _multipliers[0]) ^ ((ulong)_last * _multipliers[1]);
        for (int i = 0; i < 16; ++i)
        {
            if (i == 8)
            {
                hash ^= (ulong)(_last == Eos ? Eos : _previous) * _multipliers[2];
            }

            ulong row = checked(_offsets[i] + (hash % _sizes[i]));
            _table.ReadSlice(Table, checked((long)row * 128), bytes);
            for (int j = 0; j < bytes.Length; j++)
            {
                _embedding[(index * 2048) + (i * 128) + j] = _fp8[bytes[j]];
            }
        }

        _embedding[(_rows * 2048) + index] = token;
        _previous = _last;
        _last = token;
    }

    private void LoadWeights(HgnFile file)
    {
        void Weight(string name, uint format, params int[] shape)
        {
            var tensor = file[name];
            if (tensor.Storage != format || !tensor.Shape.AsSpan().SequenceEqual(shape))
            {
                throw new InvalidDataException($"Mismatched geometry for {name}.");
            }

            byte[] data = file.Read(name);
            if (format == 0 && shape is [256 or 2048 or 8192, 2048])
            {
                data = PackLinear(data, shape[0]);
            }

            if (format == 7 && shape is [_, 256 or 8192])
            {
                PackMixer(data, shape[0], shape[1]);
            }

            var buffer = _gpu.Allocate((ulong)data.Length, DType.U8);
            _gpu.Upload<byte>(buffer, data);
            _weights.Add(name, buffer);
        }

        void CheckLeft(string first, params string[] others)
        {
            var left = file.Read(first + ".suh");
            foreach (var other in others)
            {
                _canJoin &= file.Read(other + ".suh").AsSpan().SequenceEqual(left);
            }
        }

        void Projection(string name, int n, int k, int count = 1)
        {
            var m = _gpu.LoadHt4(file, name);
            if (m.N != n || m.K != k || m.Experts != count)
            {
                throw new InvalidDataException($"Mismatched projection geometry for {name}.");
            }

            _matrices.Add(name, m);
        }

        void Mixer(string prefix, bool inject)
        {
            Weight(prefix + "hc_norm.weight", 0, 8192);
            Weight(prefix + "input_mix_weight_down.weight", 7, 256, 8192);
            Weight(prefix + "input_mix_weight_up.weight", 7, 8192, 256);
            if (inject)
            {
                Weight(prefix + "block_inject_weight.weight", 7, 4, 8192);
            }
        }

        Weight("embed_tokens.weight", 5, Vocab, 2048);
        const string Ple = "layers.1.ple.";
        Weight(Ple + "key_proj.weight", 0, 8192, 2048);
        Weight(Ple + "value_proj.weight", 0, 2048, 2048);
        Weight(Ple + "conv1d.weight", 0, 8192, 1, 4);
        Weight(Ple + "norm_key.weight", 0, 8192);
        Weight(Ple + "norm_query.weight", 0, 8192);
        Weight(Ple + "norm_conv.weight", 0, 8192);
        for (int i = 0; i < 40; ++i)
        {
            string layer = $"layers.{i}.";
            Mixer(layer + "attn_hyper_connection.", true);
            Mixer(layer + "mlp_hyper_connection.", true);
            if ((i % 4) == 3)
            {
                string p = layer + "self_attn.";
                Projection(p + "q_proj", 8192, 2048);
                Projection(p + "k_proj", 512, 2048);
                Projection(p + "v_proj", 512, 2048);
                Projection(p + "o_proj", 2048, 4096);
                Weight(p + "q_norm.weight", 0, 256);
                Weight(p + "k_norm.weight", 0, 256);
                Projection(p + "indexer.index_qk_proj", 640, 2048);
                CheckLeft(p + "q_proj", p + "k_proj", p + "v_proj", p + "indexer.index_qk_proj");
                Weight(p + "indexer.q_layernorm.weight", 0, 128);
                Weight(p + "indexer.k_layernorm.weight", 0, 128);
                _indexed[i] = Alloc((Capacity / 4) * 128);
                _tail[i] = Alloc(Qwen4Assets.IndexRing * 128);
                _history[i] = Alloc(Capacity * 512);
                _state[i] = Alloc(Capacity * 512);
            }
            else
            {
                string p = layer + "linear_attn.";
                Projection(p + "in_proj_qkv", 8192, 2048);
                Projection(p + "in_proj_z", 4096, 2048);
                CheckLeft(p + "in_proj_qkv", p + "in_proj_z");
                Projection(p + "out_proj", 2048, 4096);
                Weight(p + "in_proj_a.weight", 5, 32, 2048);
                Weight(p + "in_proj_b.weight", 5, 32, 2048);
                Weight(p + "conv1d.weight", 0, 8192, 1, 4);
                Weight(p + "dt_bias", 0, 32);
                Weight(p + "A_log", 0, 32);
                Weight(p + "norm.weight", 0, 128);
                _history[i] = Alloc(ConvRing * 8192);
                _state[i] = Alloc(Qwen4Assets.DeltaFloats(_hasDraft));
            }

            string mlp = layer + "mlp.";
            Weight(mlp + "gate.weight", 0, 256, 2048);
            Weight(mlp + "shared_expert_gate.weight", 5, 1, 2048);
            Projection(mlp + "shared_expert.gate_proj", 512, 2048);
            Projection(mlp + "shared_expert.up_proj", 512, 2048);
            CheckLeft(mlp + "shared_expert.gate_proj", mlp + "shared_expert.up_proj");
            Projection(mlp + "shared_expert.down_proj", 2048, 512);
            Projection(mlp + "experts.gate_up_proj", 1024, 2048, 256);
            Projection(mlp + "experts.down_proj", 2048, 512, 256);
        }

        Mixer("hyper_connection_mixer.", false);
        Projection("lm_head", Vocab, 2048);
    }

    private void Run(string name, int blocks, DeviceSpan a, DeviceSpan b = default, DeviceSpan c = default,
        DeviceSpan d = default, DeviceSpan e = default, DeviceSpan f = default, DeviceSpan g = default,
        int x = 0, int y = 0, bool recurrent = false, int z = 0)
    {
        if (!_functions.TryGetValue(name, out var function))
        {
            function = _gpu.Lookup(name);
            _functions.Add(name, function);
        }

        int groups = recurrent ? 1 : name switch
        {
            "wmma_up" or "wmma_down" => (_rows + 15) / 16,
            "mix_window_down" or "mix_prompt_up" => (_rows + 3) / 4,
            _ => _rows,
        };
        _gpu.Enqueue(function, (uint)blocks, (uint)groups, new Step
        {
            A = a.Address, B = b.Address, C = c.Address, D = d.Address, E = e.Address, F = f.Address,
            G = g.Address, X = x, Y = y, Z = z, T = _rows,
        });
    }

    private void Project(string name, DeviceSpan input, DeviceSpan output)
    {
        if (_drafting && name != "lm_head")
        {
            DraftProject(name, input, output);
            return;
        }

        var matrix = _matrices[name];
        bool experts = matrix.Experts > 1;
        int split = matrix.N == Vocab ? 1 : matrix.K <= 512 ? 4 : 8;
        if (UseTiles)
        {
            split = 1;
        }
        _gpu.Project(matrix, input, output, _rotated, _partial, split, experts ? _expertIds : default, experts ? 8 : 1, _rows,
            experts && _rows > 1 ? _groups : default, UseTiles);
        ApplyAdapter(name, matrix, input, output);
    }

    // Tile the 2,048 input columns so each lane can read the next four
    // BF16 weights together while preserving its original scalar order.
    internal static byte[] PackLinear(byte[] source, int n)
    {
        if (n <= 0 || source.Length != (long)n * 2048 * sizeof(ushort))
        {
            throw new InvalidDataException("Invalid BF16 projection geometry.");
        }

        byte[] result = GC.AllocateUninitializedArray<byte>(source.Length);
        var src = MemoryMarshal.Cast<byte, ushort>(source);
        var dst = MemoryMarshal.Cast<byte, ushort>(result.AsSpan());
        for (int tile = 0; tile < 16; ++tile)
        {
            for (int row = 0; row < n; ++row)
            {
                for (int j = 0; j < 128; ++j)
                {
                    dst[((tile * n + row) * 128) + ((j % 32) * 4) + (j / 32)] = src[(row * 2048) + (tile * 128) + j];
                }
            }
        }

        return result;
    }

    // Transpose just the codes within each 256-column chunk. Each lane
    // consumes four pairs, one from each 64-column group.
    internal static void PackMixer(byte[] data, int rows, int k)
    {
        if (k <= 0 || k % 256 != 0 || rows <= 0 || data.Length != (long)rows * (k + (k / 16L)))
        {
            throw new InvalidDataException("Invalid Q8 mixer geometry.");
        }

        Span<byte> block = stackalloc byte[256];
        for (int row = 0; row < data.Length; row += k + (k / 16))
        {
            for (int start = 0; start < k; start += 256)
            {
                var chunk = data.AsSpan(row + start, 256);
                chunk.CopyTo(block);
                for (int j = 0; j < 256; ++j)
                {
                    chunk[((j % 64) / 2 * 8) + ((j / 64) * 2) + (j % 2)] = block[j];
                }
            }
        }
    }

    private void Mix(string p, bool inject = true, bool update = false, bool joint = false)
    {
        if (update)
        {
            Run("inject_norm", 4, _residual, _inject, _result, _weights[p + "hc_norm.weight"], _normalized);
        }
        else
        {
            Run("grouped_norm", 4, _residual, _weights[p + "hc_norm.weight"], _normalized, x: 2048);
        }

        bool prompt = _rows > VerifyRows && !UseTiles;
        string down = prompt || (Window && _rows >= 5) ? "mix_window_down" : UseTiles ? "wmma_down" : "mix_down";
        Run(down, UseTiles ? (inject ? 3 : 2) : (inject ? 33 : 32),
            _normalized, _weights[p + "input_mix_weight_down.weight"], _low,
            inject ? _weights[p + "block_inject_weight.weight"] : default, _inject);
        bool window = _rows == 4 || Window;
        Run(prompt ? "mix_prompt_up" : window ? "mix_window_up" : UseTiles ? "wmma_up" : "mix_up", UseTiles ? 64 : 1024,
            _low, _weights[p + "input_mix_weight_up.weight"], _gate, recurrent: window);
        if (!joint)
        {
            Run("mix_streams", 8, _normalized, _gate, _mixed);
        }
    }

    private void Ple()
    {
        const string P = "layers.1.ple.";
        Run(Window ? "linear_windowed" : "linear", 1024, _tableRow, _weights[P + "key_proj.weight"], _qkv, y: 8192, recurrent: Window);
        Run(Window ? "linear_windowed" : "linear", 256, _tableRow, _weights[P + "value_proj.weight"], _result, y: 2048, recurrent: Window);
        Run("grouped_norm", 4, _qkv, _weights[P + "norm_key.weight"], _normalized, x: 2048);
        Run("grouped_norm", 4, _residual, _weights[P + "norm_query.weight"], _gate, x: 2048);
        Run("ple_gate", 4, _normalized, _gate, _result, _qkv);
        Run("grouped_norm", 4, _qkv, _weights[P + "norm_conv.weight"], _normalized, x: 2048);
        Run("conv", 32, _normalized, _weights[P + "conv1d.weight"], _pleHistory, _residual, _qkv, x: _position, y: 3, recurrent: true);
    }

    private void Delta(string p, int i)
    {
        if (Join)
        {
            _gpu.ProjectTogether(_normalized, _gate, _mixed, _rotated, _partial, _rows,
                _matrices[p + "in_proj_qkv"], _qkv, _matrices[p + "in_proj_z"], _z);
            _gpu.PrepareDelta(new HipSession.DeltaInputs
            {
                Qkv = _qkv.Address, Filter = _weights[p + "conv1d.weight"].Address, History = _history[i].Address,
                Gate = _gate.Address, Mixed = _mixed.Address, Decay = _a.Address, Beta = _b.Address,
                ProjectionA = _weights[p + "in_proj_a.weight"].Address, ProjectionB = _weights[p + "in_proj_b.weight"].Address,
                Bias = _weights[p + "dt_bias"].Address, LogA = _weights[p + "A_log"].Address, Position = _position,
            }, _rows);
        }
        else
        {
            Project(p + "in_proj_qkv", _mixed, _qkv);
            Project(p + "in_proj_z", _mixed, _z);
            Run("small", 8, _mixed, _weights[p + "in_proj_a.weight"], _a, _weights[p + "in_proj_b.weight"], _b);
            Run("conv", 32, _qkv, _weights[p + "conv1d.weight"], _history[i], _gate, x: _position, y: 1, recurrent: true);
            Run("delta_prepare", 32, _gate, _a, _b, _weights[p + "dt_bias"], _weights[p + "A_log"]);
        }

        // The high half of Y selects the previous bank by record offset.
        // Z selects the other bank and stays zero outside verification.
        int prior = _traceBank * (VerifyRows - 1);
        int next = (1 - _traceBank) * (VerifyRows - 1);
        Run("delta_update", 512, _gate, _a, _b, _state[i], _values, x: _position,
            y: (prior << 16) | _acceptedUpdates, recurrent: true, z: _verifying ? next + 1 : 0);
        if (Join)
        {
            _gpu.DeltaOutput(_matrices[p + "out_proj"], _values, _weights[p + "norm.weight"], _z,
                _rotated, _partial, _result, _rows);
        }
        else
        {
            Run("grouped_norm", 32, _values, _weights[p + "norm.weight"], _normalized, _z, x: 128, y: 1);
            Project(p + "out_proj", _normalized, _result);
        }
    }

    private void Attention(string p, int i, bool cacheOnly = false)
    {
        if (Join)
        {
            _gpu.ProjectTogether(_normalized, _gate, _mixed, _rotated, _partial, _rows,
                _matrices[p + "q_proj"], _qkv, _matrices[p + "k_proj"], _a,
                _matrices[p + "v_proj"], _b, _matrices[p + "indexer.index_qk_proj"], _indexQk);
        }
        else
        {
            if (!cacheOnly)
            {
                Project(p + "q_proj", _mixed, _qkv);
            }

            Project(p + "k_proj", _mixed, _a);
            Project(p + "v_proj", _mixed, _b);
            Project(p + "indexer.index_qk_proj", _mixed, _indexQk);
        }
        Run("attention_prepare", cacheOnly ? 2 : 18, _qkv, _a, _b, _weights[p + "q_norm.weight"], _weights[p + "k_norm.weight"],
            _history[i], _state[i], x: _position, y: cacheOnly ? 16 : 0);
        Run("index_scatter", 1, _indexQk, _tail[i], x: _position, z: Qwen4Assets.IndexRing - 1);
        Run("index_prepare", cacheOnly ? 1 : 5, _indexQk, _weights[p + "indexer.q_layernorm.weight"],
            _weights[p + "indexer.k_layernorm.weight"], _tail[i], _indexed[i], x: _position, y: cacheOnly ? 4 : 0, z: Qwen4Assets.IndexRing - 1);
        if (cacheOnly)
        {
            return;
        }

        int groups = (_position + _rows) / 4;
        if (groups > 512)
        {
            Run("index_score", (groups + 7) / 8, _indexQk, _indexed[i], _scores, x: _position);
            Run("index_select", 1, _scores, _chosen, x: _position);
        }

        // Reuse projection scratch until o_proj. Each of 16 heads needs
        // at most 2,051 keys rounded up to 2,080 floats per row.
        if (_rows <= VerifyRows && _position + _rows >= 128)
        {
            int keys = Math.Min(2051, _position + _rows);
            Run("attention_dots", 8 * ((keys + 7) / 8), _qkv, _history[i], _state[i], _values, _chosen, _partial, x: _position);
            Run("attention_values", 16, _qkv, _history[i], _state[i], _values, _chosen, _partial, x: _position);
        }
        else
        {
            Run(_rows >= 16 ? "attention2" : "attention", _rows >= 16 ? 8 : 16, _qkv, _history[i], _state[i], _values, _chosen, x: _position);
        }
        Project(p + "o_proj", _values, _result);
    }

    private void FeedForward(string p)
    {
        Run(Window ? "linear_windowed" : "linear", 32, _mixed, _weights[p + "gate.weight"], _expertGates, y: 256, recurrent: Window);
        if (Join)
        {
            // Gate/up scratch is free on the fused path. Hold the shared
            // rotation there while the other experts use the main scratch.
            _gpu.VerifyExperts(_rows, _matrices[p + "experts.gate_up_proj"], _matrices[p + "experts.down_proj"],
                _matrices[p + "shared_expert.gate_proj"], _matrices[p + "shared_expert.up_proj"],
                _matrices[p + "shared_expert.down_proj"], _weights[p + "shared_expert_gate.weight"],
                _mixed, _expertGates, _expertIds, _expertWeights, _sharedWeight, _groups,
                _rotated, _gateUp, _partial, _result);
        }
        else
        {
            Run("route", 1, _expertGates, _expertIds, _expertWeights);
            if (!_drafting && _rows > 1)
            {
                Run(RoutePlanner(_rows, UseTiles), 1, _expertIds, _groups, recurrent: true);
            }

            Project(p + "experts.gate_up_proj", _mixed, _gateUp);
            Run("gate_up", 16, _gateUp, _active);
            Project(p + "experts.down_proj", _active, _expertOut);
            Project(p + "shared_expert.gate_proj", _mixed, _sharedGate);
            Project(p + "shared_expert.up_proj", _mixed, _sharedUp);
            Run("gate_up", 2, _sharedGate, _sharedUp, _shared);
            Project(p + "shared_expert.down_proj", _shared, _sharedOut);
            Run("small", 1, _mixed, _weights[p + "shared_expert_gate.weight"], _sharedWeight);
            Run("combine_experts", 8, _expertOut, _expertWeights, _sharedOut, _sharedWeight, _result);
        }
    }

    internal void Reset(int slot = -1, bool speculate = false)
    {
        if (slot < -1 || slot >= _selections.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(slot));
        }

        _speculate = speculate && _hasDraft;
        _traceBank = _acceptedUpdates = 0;
        _queued = -1;
        _adapted = slot == -1 ? null : _selections[slot];
        _position = 0;
        _previous = _last = Eos;
    }

    internal void Forward(int token, Span<float> logits) => Forward([token], logits);

    internal void Forward(ReadOnlySpan<int> tokens, Span<float> logits)
        => ForwardCore(tokens, logits, []);

    internal int Greedy(ReadOnlySpan<int> tokens, Qwen4Grammar? grammar = null)
    {
        Span<int> top = stackalloc int[1];
        ForwardCore(tokens, [], [], top);
        return grammar is null ? top[0] : Constrain(grammar, tokens[^1], top[0], 0);
    }

    private void ForwardCore(ReadOnlySpan<int> tokens, Span<float> logits, Span<int> verified, Span<int> top = default, bool verifyScores = false)
    {
        if (tokens.Length < 1 || tokens.Length > Chunk || _position > Capacity - tokens.Length
            || (verifyScores ? logits.Length != Vocab * tokens.Length : !logits.IsEmpty && logits.Length != Vocab))
        {
            throw new ArgumentException("Qwen4 position or output extent out of range.");
        }

        foreach (int token in tokens)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)token, (uint)Vocab);
        }

        if (_queued >= 0)
        {
            throw new InvalidOperationException("Consume or discard the pending draft before a target step.");
        }

        if (_position == 0)
        {
            _tiledPrompt = Qwen4Assets.Tiles && (!Qwen4Assets.LongOnly || tokens.Length == Chunk);
        }

        // The exact planner packs up to 1,024 routes. Only the final
        // chunk needs the vocabulary projection and any token selection.
        while (!_tiledPrompt && tokens.Length > PromptRows)
        {
            ForwardCore(tokens[..PromptRows], [], []);
            tokens = tokens[PromptRows..];
        }

        _verifying = !verified.IsEmpty || verifyScores;
        _rows = tokens.Length;
        for (int i = 0; i < _rows; ++i)
        {
            Gather(tokens[i], i);
        }

        _gpu.Upload<float>(_tableRow, _embedding.AsSpan(0, _rows * 2049));
        Run("embed", 8, _weights["embed_tokens.weight"], _residual, _tableRow, y: _rows * 2048);
        for (int i = 0; i < 40; ++i)
        {
            string layer = $"layers.{i}.";
            if (i == 1)
            {
                Ple();
            }

            _unfused = _adapted?.Unfused[2 * i] == true;
            Mix(layer + "attn_hyper_connection.", update: i > 1, joint: Join);
            if ((i % 4) == 3)
            {
                Attention(layer + "self_attn.", i);
            }
            else
            {
                Delta(layer + "linear_attn.", i);
            }

            _unfused = _adapted?.Unfused[(2 * i) + 1] == true;
            Mix(layer + "mlp_hyper_connection.", update: true);
            FeedForward(layer + "mlp.");
            if (i is 0 or 39)
            {
                Run("inject", 32, _residual, _inject, _result);
            }
        }

        _acceptedUpdates = 0;
        if (_verifying)
        {
            _traceBank ^= 1;
        }

        if (_speculate && !_verifying)
        {
            Prime(tokens, _position != 0, _position);
        }

        if (_verifying)
        {
            Mix("hyper_connection_mixer.", false);
            Project("lm_head", _mixed, _logits);
            if (verifyScores)
            {
                _gpu.Download(_logits, logits);
            }
            else
            {
                TopOne(verified);
            }

            _verifying = false;
        }
        else if (!logits.IsEmpty || !top.IsEmpty)
        {
            if (_rows > 1)
            {
                _rows = 1;
                Run("last_row", 32, _residual, x: tokens.Length - 1);
            }

            Mix("hyper_connection_mixer.", false);
            Project("lm_head", _mixed, _logits);
            if (top.IsEmpty)
            {
                _gpu.Download(_logits, logits);
            }
            else
            {
                TopOne(top);
            }
        }

        _position += tokens.Length;
    }

    public void Dispose()
    {
        _table.Dispose();
        _gpu.Dispose();
    }
}
