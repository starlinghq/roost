using System.Collections.Immutable;
using System.Globalization;
using Starlings.Generation.Roost;
using Starlings.Roost.Abi;
using Starlings.Roost.Generation;
using Starlings.Roost.Server;
using Starlings.Roost.State;
using Starlings.Roost.WorkerHost;
using Starlings.Tokenizers;
using Starlings.Weights;

if (args.Length is not (6 or 7) || !int.TryParse(args[5], CultureInfo.InvariantCulture, out int port)
    || port is < 1 or > 65535)
{
    Console.Error.WriteLine("Usage: DenseHost BUNDLE WORKER cuda|rocm MODEL_ID chatml|qwen3|gemma4|llama3|raw PORT [CONTEXT]");
    return 2;
}

string worker = Path.GetFullPath(args[1]);
var settings = new Settings(args[0], args[2], worker + ".dll",
    args.Length == 7 ? int.Parse(args[6], CultureInfo.InvariantCulture) : 0);
var p = settings.Bundle.Profile;
using var media = args[4] == "gemma4" && Gemma4Unified.IsGemma(p.Family) ? new GemmaRequests() : null;
var encoder = Tokenizer.FromFile(Path.Combine(settings.Root, DenseBundle.Tokenizer));
// Starling owns the per-sequence rolling state. In batch mode C4 grants
// each live request an exclusive slot until completion or preemption.
bool batch = settings.Slots > 1;
bool halfCache = p.Family == Gemma4Unified.Group32;
var cacheType = halfCache ? DType.F16 : DType.F32;
int elementBytes = halfCache ? sizeof(ushort) : sizeof(float);
var shapes = Enumerable.Range(0, p.Layers).Where(i => !batch || Gemma4Unified.Global(i)).Select(i =>
    Gemma4Unified.IsGemma(p.Family) && Gemma4Unified.Global(i)
        ? new LayerKvShape(i, 1, 512)
        : new LayerKvShape(i, p.KvHeads, p.HeadSize)).ToArray();
var groups = ImmutableArray.CreateBuilder<StateGroupDescriptor>();
groups.Add(new StateGroupDescriptor
{
    Name = "attention", Index = 0, Kind = StateGroupKind.Full,
    Layers = [.. shapes],
    BlockSize = Settings.Block, DType = cacheType,
    BytesPerBlock = 2L * shapes.Sum(s => s.KvHeads * s.HeadSize) * Settings.Block * elementBytes,
});
if (batch)
{
    int context = settings.Blocks * Settings.Block;
    int window = Math.Min(context, Gemma4Unified.Window + Math.Min(context, Settings.StepTokens) - 1);
    groups.Add(new StateGroupDescriptor
    {
        Name = "rolling", Index = 1, Kind = StateGroupKind.Recurrent, Layers = [],
        BlockSize = 1, DType = cacheType, RecurrentStateShape = [40, 2, window, 8, 256],
        BytesPerBlock = 40L * 2 * window * 8 * 256 * elementBytes,
    });
}

var profile = new RoostModelProfile
{
    ModelId = args[3],
    Tokenizer = encoder,
    ChatTemplate = new DenseTemplate(args[4], encoder, p, media),
    ReasoningFormat = RoostReasoningFormat.None,
    ToolCallFormat = RoostToolCallFormat.None,
    StopTokenIds = p.StopIds,
    AttentionBlocks = settings.Blocks,
    MaxTokensPerStep = Math.Min(Settings.StepTokens, settings.Blocks * Settings.Block),
    RecurrentSlots = batch ? settings.Slots : 0,
    MaxSequencesPerStep = settings.Slots,
    ManifestDigest = settings.Identity,
    WeightsDigest = [.. Convert.FromHexString(settings.Bundle.ModelSha256)],
    StateGroups = groups.ToImmutable(),
};
var options = new RoostChatClientOptions
{
    Model = profile,
    Worker = new RoostWorkerOptions
    {
        Command = new WorkerCommand
        {
            FileName = worker,
            Environment = ImmutableDictionary<string, string>.Empty.Add(MediaInput.DirectoryKey, media?.Root ?? ""),
            Arguments = [settings.Root, args[2], (settings.Blocks * Settings.Block).ToString(CultureInfo.InvariantCulture)],
        },
        BeforeSubmit = media == null ? null : media.Register,
        Sampler = RoostSampler.Cpu,
        TransportOptions = new WorkerTransportOptions { StartupTimeout = TimeSpan.FromMinutes(5) },
    },
};
await using var client = await RoostChatClient.StartAsync(options).ConfigureAwait(false);
await using var app = RoostServer.Create(client, new RoostServerOptions { Port = port });
if (media != null)
{
    app.Use((HttpContext context, RequestDelegate next) => media.HandleAsync(context, next));
}

await app.RunAsync().ConfigureAwait(false);
return 0;
