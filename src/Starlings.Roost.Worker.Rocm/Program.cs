using Starlings.Roost.Strix;
using Starlings.Roost.Worker.Rocm;
using Starlings.Roost.WorkerHost;

if (!WorkerEntry.IsWorkerInvocation(args))
{
    Console.Error.WriteLine("Start this ROCm worker through the StrixHalo host.");
    return 2;
}

return WorkerEntry.Run(args, options =>
{
    string? root = Array.IndexOf(options, WorkerEntry.SegmentFlag) switch
    {
        1 => null,
        2 => options[1],
        _ => throw new ArgumentException("Expected a model directory and optional adapter directory."),
    };
    return new Qwen4Executor(options[0], new AdapterCatalog(typeof(Qwen4Executor).Assembly.Location, root));
});
