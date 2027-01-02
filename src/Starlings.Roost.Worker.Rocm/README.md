# Roost on gfx1151

This experimental Linux worker library implements the C3 LoRA A and B projections on a single Strix Halo device. During session creation, [Starlings.Runtime.Rocm](https://www.nuget.org/packages/Starlings.Runtime.Rocm/0.7.0-preview.1) compiles its embedded HIP kernels for gfx1151. Roost loads the resulting module in the worker's own session. The worker calls the kernels through the pinned launch ABI, so there is no second model instance or per-token interprocess hop to Starling. The ROCm runtime and HIPRTC must provide their version 7 shared libraries. No other GPU is qualified.

The calling worker owns a single thread and stream. It uploads a contiguous stack of A matrices shaped `[adapters, rank, K]` and B matrices shaped `[adapters, N, rank]`. Every row selects an adapter index or -1. The host checks indices and buffer capacities before dispatch. A raw upload invalidates a selection. The GPU computes the scaled A projection and accumulates the B projection into existing output. Unadapted rows get zero scratch and no output write. All adapters in a stack use one rank and data type. The shrink call supplies a common scale. Distinct factors can be folded into individual A matrices before upload.

The device operations enqueue asynchronously. The current host upload and download helpers synchronize at each transfer. Device memory is session-owned. See [Qwen4](QWEN4.md) for the separate experimental model path. The [Strix sample](../../samples/StrixHalo/README.md) loads PEFT adapters at startup. General ROCm serving remains unsupported.

## Hardware test

Use .NET 10.0.403 with the repository's pinned dependencies. On a single gfx1151 host with ROCm libraries on the loader path, run these commands from the root of the checkout. The solution builds the managed library without loading HIP. The hardware harness stays outside the CPU solution.

```bash
t=tests/Starlings.Roost.Worker.Rocm.Tests.Rocm
dotnet restore "$t" --locked-mode
dotnet build "$t" -c Release --no-restore
export ROOST_NVIDIA_SMI="$PWD/spikes/s12-strix-halo/amd-smi.py"
tools/gpu-lease run --device gfx1151 --need-mib 512 --stream F -- \
  dotnet "$t/bin/Release/net10.0/Starlings.Roost.Worker.Rocm.Tests.Rocm.dll"
```

[Measured output](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/results/gfx1151.txt) was collected on the Radeon 8060S using .NET 10.0.14 and HIP 71626385. The test process ran in the same rootless ROCm container as the [initial S12 experiment](../../docs/m0/roost-s12-strix-halo.md). Only the runtime libraries and the mounted .NET build were used.

Each of the nine shape and precision combinations runs two different mixed batches and then an all-base batch. The CPU checks both stages element by element using exactly representable inputs, including ranks 3, 8 and 16, odd widths, repeated selections and row reordering. Negative tests cover invalid IDs, malformed spans, missing selections, stale selections and non-finite scales. This is an arithmetic and dispatch test using synthetic matrices. It does not evaluate model quality or throughput.
