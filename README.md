# Roost

Roost is a C# inference engine for running language models behind an OpenAI-compatible API or inside a .NET application through `IChatClient`. It uses [Starling](https://github.com/starlinghq/starling) packages and runs each GPU worker in a separate process. The serving path requires neither Python nor libtorch.

**Pre-release.** The GPU paths below are experimental. No profile has passed the protected fidelity gates for `supported` status. Build from source and check the requirements for your hardware.

| I want to… | Start here |
| --- | --- |
| Convert and serve a local Qwen2, Qwen3 or Llama checkpoint | [Dense HT4 on AMD or NVIDIA](samples/DenseHt4/README.md) |
| Run a local text server on AMD Strix Halo | [Strix Halo setup and first request](samples/StrixHalo/README.md) |
| Try a .NET chat client on NVIDIA | [ChatConsole](samples/ChatConsole) and [CUDA kernel build](kernels/README.md) |
| Build the main server or its container | [Deployment guide](deploy/README.md) |
| Contribute without a GPU | [Build and test on CPU](#building) |

## AMD Strix Halo

The [Strix Halo sample](samples/StrixHalo/README.md) runs **Qwen4-35B-A3B** on a Radeon 8060S (`gfx1151`). It serves one text sequence at a time with **16,384 tokens shared between the prompt, reasoning and answer**. The Linux worker loads the checkpoint with `Starlings.Weights`, prepares HT4 tiles with `Starlings.Quantization` and compiles the kernels from [Starlings.Runtime.Rocm](https://www.nuget.org/packages/Starlings.Runtime.Rocm/0.7.0-preview.1) using HIPRTC at startup. Packed weights stay on the APU.

For text generation directly in a .NET process, use the [Starling GPU packages](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.1/docs/releases/ai-0.7.0-preview.1.md). Roost adds the worker process, HTTP streaming, sampling, per-request adapter stacks, schema constraints and optional cached feedback.

### Start the server

Use Linux with one visible Radeon 8060S, the [pinned .NET SDK](global.json), HIP and HIPRTC 7. Supply the [exact model, n-gram table and tokenizer](src/Starlings.Roost.Worker.Rocm/Qwen4Assets.cs) in a read-only model directory. The worker verifies the assets at startup. The optional draft model needs its own pinned sidecar.

1. Follow the [build and launch instructions](samples/StrixHalo/README.md) from the repository root. Start with the default settings to establish a reference.
2. Keep the listener on loopback. The sample has no authentication. Use an authenticated gateway for remote access.
3. In a second shell, check the available models and send a request.

```bash
curl -fsS http://127.0.0.1:18742/v1/models
curl -fsS http://127.0.0.1:18742/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-abliterated",
    "messages": [{"role": "user", "content": "What is 23 + 19?"}],
    "temperature": 0,
    "max_tokens": 128
  }'
```

The sample supports streaming and off or low reasoning. Set `chat_template_kwargs.enable_thinking` to `true` for low reasoning and leave room for the visible answer. Vision, tool calls and prompt prefix reuse are unavailable in this profile.

### Tune generation and long prompts

The [HT4 kernels](src/Starlings.Roost.Worker.Rocm/HT4.md) pair packed words so each thread computes both halves of an output row. Verification shares decoded weights across candidate tokens and groups routes that select the same expert. The worker replays accepted recurrent updates after a speculative mismatch.

These options are independent of the CUDA worker. Set them in the host and worker environment **before launch**. The [sample guide](samples/StrixHalo/README.md#optional-speculation) covers prerequisites and verification commands.

| Setting | Effect |
| --- | --- |
| `ROOST_STRIX_MTP=1` | With the draft sidecar, propose up to six tokens per greedy step. The target checks the proposals and determines every emitted token. |
| `ROOST_STRIX_SAMPLE_MTP=1` | With MTP enabled, verify sampled requests too. The host samples from full target distributions. |
| `ROOST_STRIX_DRAFT_VOCAB=indexed-98304` | With MTP enabled, screen 98,304 draft IDs and rerank 768 candidates. Reserve another 408 MiB. The target still scores the full vocabulary. |
| `ROOST_STRIX_WMMA=long` | Use matrix instructions for prompts starting with a full 512-token chunk. Reduced input precision can change model output. |

Use the [hardware harness](src/Starlings.Roost.Worker.Rocm/QWEN4.md) to compare generated IDs and replay verified distributions against serial decoding. When comparing builds, time generation separately from the first token. Include long prompts and check answer correctness as well as speed.

### Load multiple LoRA adapters

The [resident adapter catalog](samples/StrixHalo/README.md#resident-adapters) maps model IDs to individual PEFT adapters or ordered stacks. Pass its read-only directory as the fourth argument to the sample. Select an alias with the request's `model` field, or use the base ID for unmodified output. Restart to replace the catalog.

The worker loads each adapter once. The target applies the selected deltas during verification and the drafter uses its original weights. Plain dense LoRA supports attention, shared expert and vocabulary projections. Routed expert stacks and DoRA are unsupported. Use `--check-adapters` to validate the catalog and estimate expanded factor memory before reserving the GPU.

## NVIDIA CUDA

The CUDA path uses a versioned C ABI, a Native AOT worker and a C# scheduler. The eager worker has run Qwen3.5-0.8B greedy decoding and chat on an RTX 3090 (SM 86) and RTX 4060 Ti (SM 89). See [the packaged worker checks](https://github.com/starlinghq/roost/issues/155) for the locally built ABI 1.3 libraries used in those tests.

The [kernel build guide](kernels/README.md) covers the CUDA toolkit and GPU-specific builds. The [console sample](samples/ChatConsole) also needs the locked checkpoint and a local package feed. Check the [capability table](docs/capabilities.md) for the scope of the NVIDIA evidence. GPU-specific results apply only to the tested profile.

## Architecture

```mermaid
flowchart LR
  A["Server or .NET client"] --> B["Host engine and scheduler"]
  B -->|"Shared memory"| C["CUDA worker"]
  C --> D["NVIDIA GPU"]
  E["Strix Halo HTTP sample"] --> F["Host sampler and transport"]
  F -->|"Shared memory"| G["ROCm worker"]
  G --> H["Radeon 8060S"]
```

Roost pins published Starling NuGet packages. The worker owns device state, execution and allocation. A separate host process handles requests and can isolate a device fault. See the [transport and kernel contracts](docs/contracts.md) for the boundaries between components.

## Building

Install the SDK version in [global.json](global.json). Run the default CPU suite from a source checkout.

```sh
git clone https://github.com/starlinghq/roost
cd roost
dotnet test --solution Roost.slnx
```

The solution uses `CpuOps` and small seeded models. It needs no GPU or checkpoint. Build and run the hardware projects separately using the instructions for your device. Reserve the device through [gpu-lease](tools/gpu-lease) for each GPU run.

## Status

The [build plan](docs/plan/build-plan.md) defines seven gates from M0 through M6 for the main engine. M0 covers the first protected model parity checks and promotion of the contracts to v1. The Strix Halo sample is an early hardware-specific experiment. General ROCm coverage remains a separate M7 milestone.

The [charter](.github/CHARTER.md#targets) describes the performance targets. Publishing throughput for a profile requires passing the [fidelity gates](evidence/) first. The [capability table](docs/capabilities.md) records the distinction between `supported`, `experimental`, `untested` and `unsupported`. There are no published Roost packages, kernel libraries or images.

## Repository layout

| Path | Contents |
| --- | --- |
| [src](src/) | Engine, server, workers, model compiler, reference operations and .NET integration |
| [kernels](kernels/) | CUDA library, manifest and Strix Halo HIP sources |
| [native](native/) | Host-side Rust libraries |
| [evidence](evidence/) and [benchmarks](benchmarks/) | Model registry, proposed fixtures and serving-load harness |
| [tests](tests/) | CPU tests and separate hardware projects |
| [deploy](deploy/) and [samples](samples/) | Container build, console client and Strix Halo server |
| [spikes](spikes/) and [docs/m0](docs/m0/) | Hardware investigations and reports |

## Documentation

- [Build plan](docs/plan/build-plan.md) and [triage plan](docs/plan/triage-2026-11.md)
- [Charter](.github/CHARTER.md) and [decision log](docs/kickoff.md)
- [Changelog](CHANGELOG.md) and [release process](docs/releasing.md)

## Contracts

[Contracts C1 through C9](docs/contracts.md) are frozen at v0 with contract version 6. Changes go through stream A until the M0 gate promotes them to v1.

## Contributing

Read [AGENTS.md](AGENTS.md), find the relevant backlog item in section 10 of the build plan and stay within the owning stream's paths. Only the maintainer changes protected fixtures and tolerances.

## License

Roost is licensed under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option. Third-party sources are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [PROVENANCE.md](PROVENANCE.md).
