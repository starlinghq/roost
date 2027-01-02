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
    Console.Error.WriteLine("Usage: DenseHost BUNDLE WORKER cuda|rocm MODEL_ID chatml|qwen3|llama3|raw PORT [CONTEXT]");
    return 2;
}

string worker = Path.GetFullPath(args[1]);
var settings = new Settings(args[0], args[2], worker + ".dll",
    args.Length == 7 ? int.Parse(args[6], CultureInfo.InvariantCulture) : 0);
var p = settings.Bundle.Profile;
var encoder = Tokenizer.FromFile(Path.Combine(settings.Root, DenseBundle.Tokenizer));
var profile = new RoostModelProfile
{
    ModelId = args[3],
    Tokenizer = encoder,
    ChatTemplate = new DenseTemplate(args[4], encoder, p),
    ReasoningFormat = RoostReasoningFormat.None,
    ToolCallFormat = RoostToolCallFormat.None,
    StopTokenIds = p.StopIds,
    AttentionBlocks = settings.Blocks,
    MaxTokensPerStep = Math.Min(Settings.StepTokens, settings.Blocks * Settings.Block),
    RecurrentSlots = 0,
    MaxSequencesPerStep = 1,
    ManifestDigest = settings.Identity,
    WeightsDigest = [.. Convert.FromHexString(settings.Bundle.ModelSha256)],
    StateGroups =
    [
        new StateGroupDescriptor
        {
            Name = "attention", Index = 0, Kind = StateGroupKind.Full,
            Layers = [.. Enumerable.Range(0, p.Layers).Select(i => new LayerKvShape(i, p.KvHeads, p.HeadSize))],
            BlockSize = Settings.Block, DType = DType.F32,
            BytesPerBlock = 2L * p.Layers * p.KvHeads * p.HeadSize * Settings.Block * sizeof(float),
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
            Arguments = [settings.Root, args[2], (settings.Blocks * Settings.Block).ToString(CultureInfo.InvariantCulture)],
        },
        Sampler = RoostSampler.Cpu,
    },
};
await using var client = await RoostChatClient.StartAsync(options).ConfigureAwait(false);
await using var app = RoostServer.Create(client, new RoostServerOptions { Port = port });
await app.RunAsync().ConfigureAwait(false);
return 0;
