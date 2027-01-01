using Starlings.Roost.WorkerHost;

if (!WorkerEntry.IsWorkerInvocation(args))
{
    Console.Error.WriteLine("Start this ROCm worker through the StrixHalo host.");
    return 2;
}

return WorkerEntry.Run(args, options => new Starlings.Roost.Worker.Rocm.Qwen4Executor(options[0]));
