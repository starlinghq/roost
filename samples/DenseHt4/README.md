# Serve a converted HT4 model

DenseHt4 is an experimental Roost host and worker for [Starling's dense HT4 bundles](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/tools/Starlings.Ht4/README.md). Sample profiles cover Qwen2 including Qwen2.5, dense Qwen3 and Llama text decoders. This is separate from the [Qwen4 Strix Halo service](../StrixHalo/README.md). Keep your existing server and assets intact and choose a free port.

The host uses Roost's `RoostChatClient`, scheduling, streaming and HTTP server. The child process uses the C8 transport, C2 step reader, CPU sampler and one Starling GPU session. Startup binds the model manifest, runtime, worker assembly and context size to the handshake. Each sequence starts with an empty KV cache. The GPU sees a contiguous cache for a single active sequence. Multiple clients queue.

## Build and convert

Use Linux x64 and the pinned [Roost SDK](../../global.json). Expose one device. Use CUDA 13 with NVRTC 13 on NVIDIA or ROCm 7 with HIPRTC 7 on Strix Halo gfx1151. Ensure native libraries are on the loader path and set `DOTNET_ROOT` when using a private SDK. No CUDA kernel download, driver build, Python package or model server is required to convert.

From the Roost repository root, build both processes against the public, exactly locked NuGets.

```bash
set -euo pipefail
sample="$PWD/samples/DenseHt4"
for project in Worker Host; do
  dotnet restore "$sample/$project" --locked-mode
  dotnet build "$sample/$project" -c Release --no-restore
done
host="$sample/Host/bin/Release/net10.0/DenseHost"
worker="$sample/Worker/bin/Release/net10.0/DenseWorker"
```

If you already have a converted bundle, skip this next block. Otherwise use a separate checkout of the [Starling preview](https://github.com/starlinghq/starling/releases/tag/ai-v0.7.0-preview.2) with its pinned SDK. Supply a local, unquantized Hugging Face checkpoint with config, tokenizer and safetensors. See the [converter guide](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/tools/Starlings.Ht4/README.md) for supported shapes, reproducible model revisions and the independent reference test.

```bash
source_dir=/data/Qwen3-0.6B
bundle=/data/my-qwen3.ht4
(
  cd /path/to/starling
  project=ai-dotnet/tools/Starlings.Ht4
  dotnet restore "$project" --locked-mode
  dotnet build "$project" -c Release --no-restore
  tool="$project/bin/Release/net10.0/Starlings.Ht4.dll"
  dotnet "$tool" convert "$source_dir" "$bundle"
  dotnet "$tool" verify "$bundle"
  dotnet "$tool" reproduce "$source_dir" "$bundle"
)
```

Keep `ht4.json`, `model.hgn` and `tokenizer.json` together on immutable storage. Authenticate the manifest hash separately before accepting a bundle from someone else.

## Start the server

```text
DenseHost BUNDLE WORKER cuda|rocm MODEL_ID chatml|qwen3|llama3|raw PORT [CONTEXT]
```

Use the template your fine-tune expects. The host checks framing tokens and the end marker against the tokenizer and stop IDs. It never evaluates checkpoint code. The host uses Roost's pinned tokenizer version. A tokenizer with unsupported components fails at load.

| Format | Use |
| --- | --- |
| `chatml` | Explicit system, user and assistant messages with im_start and im_end. Tested with Qwen2.5-Instruct and SmolLM2-Instruct. |
| `qwen3` | Standard Roost Qwen3 chat template with thinking disabled. Tested with Qwen3-0.6B. |
| `llama3` | Simple begin, role header and end-of-turn delimiters. Untested on real Llama 3 weights. |
| `raw` | One user message containing an already rendered prompt. Also use `/v1/completions` for direct text continuation. |

Run one of the following from the shell that built the sample. On shared hardware use the repository's [GPU lease](../../tools/gpu-lease) with the site's device adapter. The example reserves 4096 MiB for a small test bundle. Size it for your own weights and cache.

```bash
tools/gpu-lease run --device 4060 --need-mib 4096 --stream F -- \
  "$host" "$bundle" "$worker" cuda my-qwen3 qwen3 18761 4096
```

On an isolated Strix Halo installation with one visible device, the equivalent host command inside the GPU allocation is

```bash
"$host" "$bundle" "$worker" rocm my-qwen3 qwen3 18761 4096
```

Context is a multiple of 16 up to the smaller of the model limit and 65,536 tokens. Defaults to at most 4,096. The endpoint is unauthenticated. Keep it on loopback behind an authenticated gateway.

## Test in another shell

```bash
curl -fsS http://127.0.0.1:18761/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-qwen3","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"What is the capital of France?"}]}'

python3 samples/DenseHt4/check.py 18761 my-qwen3 \
  'What is the capital of France? Reply with only the city name.' \
  --system 'You are a helpful assistant.' --contains Paris --long-contains Paris
```

The standard-library test checks model discovery, a short greedy answer, a prefill above 1,024 tokens and a streamed replay of the first prompt. It exits nonzero on any failed expectation. Replace the prompt and substrings for your own model, or use `--long` to test long prefill without a semantic expectation. Add workload-specific checks before using lossy weights for coding or extraction.

The sample supports plain text, CPU sampling and logprobs. It does not expose tool calls, constrained JSON, Roost feedback, LoRA stacks, speculative generation, vision or cross-request prefix reuse. Qwen4's tuning options do not apply. This profile has no production fidelity or throughput qualification.

## What was checked

The preview check used the three source revisions in Starling's [conversion guide](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.2/ai-dotnet/tools/Starlings.Ht4/README.md) with the same bundle files on a Radeon 8060S and a GeForce RTX 4060 Ti. The request above, including the system message, produced the following prompt lengths. Both devices returned the expected substring on the short and long requests and replayed the short answer identically over SSE.

| Model | Template | Short tokens | Long tokens |
| --- | --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | chatml | 33 | 1,203 |
| Qwen3-0.6B | qwen3 | 37 | 1,207 |
| SmolLM2-135M-Instruct | chatml | 35 | 1,365 |

SmolLM2 added explanation on the long prompt. The three models also wrapped Python code in Markdown when prompted to return only code. A free-text ticket extraction probe included additional words in the JSON value or produced incomplete JSON. Always check final answers against the task. This smoke check measures transport, prefill and reset behavior. It cannot certify model quality.
