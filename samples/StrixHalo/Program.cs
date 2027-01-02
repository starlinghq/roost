using System.Collections.Immutable;
using System.Globalization;
using Starlings.Generation.Roost;
using Starlings.Roost.Abi;
using Starlings.Roost.Generation;
using Starlings.Roost.Server;
using Starlings.Roost.State;
using Starlings.Roost.Strix;
using Starlings.Roost.WorkerHost;
using Starlings.Tokenizers;

if (args.Length is not (3 or 4) || !int.TryParse(args[2], CultureInfo.InvariantCulture, out int port) || port is < 1 or > 65535)
{
    Console.Error.WriteLine("Usage: StrixHalo MODEL_DIRECTORY WORKER_EXECUTABLE PORT [ADAPTER_DIRECTORY]");
    return 2;
}

string directory = Path.GetFullPath(args[0]);
string worker = Path.GetFullPath(args[1]);
string? root = args.Length == 4 ? Path.GetFullPath(args[3]) : null;
var catalog = new AdapterCatalog(worker + ".dll", root);
string tokenizer = Path.Combine(directory, Qwen4Assets.Tokenizer);
if (!Qwen4Assets.Matches(tokenizer, Qwen4Assets.TokenizerHash))
{
    throw new InvalidDataException("Tokenizer digest mismatch.");
}

int stateFloats = (30 * (Qwen4Assets.DeltaFloats(Qwen4Assets.DraftEnabled) + (Qwen4Assets.ConvRing * 8192))) + (3 * Qwen4Assets.ConvRing * 8192) + (10 * Qwen4Assets.IndexRing * 128);
var encoder = Tokenizer.FromFile(tokenizer);
using var masks = Environment.GetEnvironmentVariable("ROOST_STRIX_GRAMMAR") == "1"
    ? new MaskDirectory { CountTokens = text => encoder.Encode(text, false).Ids.Count() }
    : null;
var profile = new RoostModelProfile
{
    ModelId = Qwen4Assets.Name,
    Tokenizer = encoder,
    ChatTemplate = new Qwen4TextTemplate(masks),
    ReasoningFormat = RoostReasoningFormat.ThinkTags,
    ToolCallFormat = RoostToolCallFormat.None,
    StopTokenIds = [248046, 248044],
    AttentionBlocks = Qwen4Assets.Blocks,
    MaxKvBlocksPerStep = Qwen4Assets.Blocks,
    MaxTokensPerStep = Qwen4Assets.TokensPerStep,
    RecurrentSlots = 1,
    MaxSequencesPerStep = 1,
    ManifestDigest = catalog.Manifest,
    ResidentLoraModels = [.. catalog.Models],
    WeightsDigest = ImmutableArray.Create(Convert.FromHexString(Qwen4Assets.ModelHash)),
    StateGroups =
    [
        new StateGroupDescriptor
        {
            Name = "attention", Index = 0, Kind = StateGroupKind.Full,
            Layers = [.. Enumerable.Range(0, 10).Select(i => new LayerKvShape((i * 4) + 3, 2, 256))],
            BlockSize = Qwen4Assets.BlockSize, DType = DType.F32,
            BytesPerBlock = 10L * ((2 * 512) + 32) * sizeof(float) * Qwen4Assets.BlockSize,
        },
        new StateGroupDescriptor
        {
            Name = "linear", Index = 1, Kind = StateGroupKind.Recurrent, Layers = [],
            BlockSize = 1, DType = DType.F32, RecurrentStateShape = [stateFloats],
            BytesPerBlock = stateFloats * sizeof(float),
        },
    ],
};
var options = new RoostChatClientOptions
{
    Model = profile,
    Worker = new RoostWorkerOptions
    {
        Command = new WorkerCommand
        {
            FileName = worker,
            Arguments = root is null ? [directory] : [directory, root],
            Environment = ImmutableDictionary<string, string>.Empty.Add(Qwen4Assets.GrammarDirectory, masks?.Root ?? ""),
        },
        BeforeSubmit = masks is null ? null : masks.Register,
        Sampler = RoostSampler.Cpu,
    },
};
await using var client = await RoostChatClient.StartAsync(options).ConfigureAwait(false);
await using var app = RoostServer.Create(client, new RoostServerOptions { Port = port });
app.Use((HttpContext context, RequestDelegate next) => StructuredChat.HandleAsync(context, next, masks));
await app.RunAsync().ConfigureAwait(false);
return 0;
