# Serve a converted HT4 model

DenseHt4 is an experimental Roost host and worker for [Starling's dense HT4 bundles](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md). Sample profiles cover Gemma 4 12B Unified, Qwen2 including Qwen2.5, dense Qwen3 and Llama. This is separate from the [Qwen4 Strix Halo service](../StrixHalo/README.md). Keep your existing server and assets intact and choose a free port.

The host uses Roost's `RoostChatClient`, scheduling, streaming and HTTP server. The child process uses the C8 transport, C2 step reader, CPU sampler and one Starling GPU session. Startup binds the model manifest, runtime, worker assembly and context size to the handshake. Each sequence starts with an empty KV cache. The default is one active sequence. Gemma group-32 also supports two to four independent caches.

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

If you already have a converted bundle, skip this next block. Otherwise use a separate checkout of the [Starling preview](https://github.com/starlinghq/starling/releases/tag/ai-v0.7.0-preview.3) with its pinned SDK. Supply a local, supported Hugging Face checkpoint with config, tokenizer and safetensors. See the [converter guide](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md) for supported shapes, reproducible model revisions and the independent reference test.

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
DenseHost BUNDLE WORKER cuda|rocm MODEL_ID chatml|qwen3|gemma4|llama3|raw PORT [CONTEXT]
```

Use the template your fine-tune expects. The host checks framing tokens and the end marker against the tokenizer and stop IDs. It never evaluates checkpoint code. The host uses Roost's pinned tokenizer version. A tokenizer with unsupported components fails at load.

| Format | Use |
| --- | --- |
| `chatml` | Explicit system, user and assistant messages with im_start and im_end. Tested with Qwen2.5-Instruct and SmolLM2-Instruct. |
| `qwen3` | Standard Roost Qwen3 chat template with thinking disabled. Tested with Qwen3-0.6B. |
| `gemma4` | Gemma 4 12B Unified with thinking disabled. Text, images, audio and sampled video frames. |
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

## Gemma 4 12B Unified

Use [Google’s packed group-32 checkpoint](https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct/tree/1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee), including the matching processor configuration and chat template. Convert it with the same commands above. Starling preserves those packed matrix codes and handles the GPU-specific layout. The separate BF16-to-HT4 conversion supports a single sequence.

For a four-slot group-32 host, run the following in the shell that built the sample. The reservation is for this example. Use the actual available memory for your device and requested context.

```bash
bundle=/data/gemma4.w4
export ROOST_DENSE_SEQUENCES=4
tools/gpu-lease run --device 3090 --need-mib 13950 --stream F -- \
  "$host" "$bundle" "$worker" cuda gemma4 gemma4 18762 4608
```

Use `4060` for the RTX 4060 Ti or run the same command with the site's Strix lease and the `rocm` backend. The slot count defaults to one. Each slot has a separate position and sliding cache. The scheduler shares the configured context budget across all requests. A single request can fill it, leaving the other slots waiting. Greedy batches can share weight reads. Other sampling options use Roost’s CPU sampler. The model stays loaded across requests.

Send user messages to `/v1/chat/completions`. The user content can be a string or an ordered list of parts. Supply base64 payloads in place of the ellipses.

| Part | Format |
| --- | --- |
| `{"type":"text","text":"Describe the image."}` | Plain text |
| `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` | Non-interlaced 8-bit RGB or grayscale PNG, optional alpha on white |
| `{"type":"input_audio","input_audio":{"data":"...","format":"wav"}}` | PCM16 mono WAVE at 16 kHz, at most 30 seconds |
| `{"type":"video","frames":[{"timestamp_ms":0,"url":"data:image/png;base64,..."}]}` | Sample extension for PNG frames with strictly increasing nonnegative timestamps |

Remote URLs, file paths and encoded video containers are unsupported. The sample limits the request body and decoded payload to 16 MiB each and accepts up to 32 media items including individual frames. The host and worker need a shared writable Linux `/dev/shm`. Decoded bytes pass through a private per-host directory for the lifetime of the request.

Run the live checks in a second shell. They generate images locally, replay one after a long prefix, check frame order, alternate concurrent requests, reject malformed media and request JSON from a build log. Add `--speech red.wav red --speech blue.wav blue` for local recordings of the corresponding color words.

```bash
python3 samples/DenseHt4/check_gemma.py 18762 gemma4
```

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

All profiles support plain text, CPU sampling and logprobs. Only Gemma supports the media parts above. It does not expose tool calls, constrained JSON, Roost feedback, LoRA stacks, speculative generation or cross-request prefix reuse. Qwen4's tuning options do not apply. This profile has no production fidelity or throughput qualification.

## What was checked

The earlier text-only preview check used the three source revisions in Starling's [conversion guide](https://github.com/starlinghq/starling/blob/ai-v0.7.0-preview.3/ai-dotnet/tools/Starlings.Ht4/README.md) with the same bundle files on a Radeon 8060S and a GeForce RTX 4060 Ti. The request above, including the system message, produced the following prompt lengths. Both devices returned the expected substring on the short and long requests and replayed the short answer identically over SSE.

| Model | Template | Short tokens | Long tokens |
| --- | --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | chatml | 33 | 1,203 |
| Qwen3-0.6B | qwen3 | 37 | 1,207 |
| SmolLM2-135M-Instruct | chatml | 35 | 1,365 |

SmolLM2 added explanation on the long prompt. The three models also wrapped Python code in Markdown when prompted to return only code. A free-text ticket extraction probe included additional words in the JSON value or produced incomplete JSON. Always check final answers against the task. This smoke check measures transport, prefill and reset behavior. It cannot certify model quality.

## Compare two local servers

[bench_gemma.py](bench_gemma.py) sends the same synthetic coding and log-analysis workload to a running loopback endpoint. Use two separate runs on the same otherwise idle GPU. Use the same pinned Google QAT checkpoint, four sequences, a 4,608-token context, greedy decoding and the default non-thinking Gemma template. Disable prefix caching. The Roost host uses the converted weights. A reference server such as vLLM 0.36.0 uses the original checkpoint.

```bash
python3 samples/DenseHt4/bench_gemma.py 18762 gemma4 > roost.jsonl
# After stopping Roost and starting the reference server on the leased GPU
python3 samples/DenseHt4/bench_gemma.py 18763 gemma4 > reference.jsonl
```

For example, with vLLM 0.36.0 available in a separate environment, expose only the leased GPU and start the reference server with the following options. Set `SOURCE` to the original local checkpoint.

```bash
HF_HUB_OFFLINE=1 vllm serve "$SOURCE" --served-model-name gemma4 --host 127.0.0.1 --port 18763 \
  --max-model-len 4608 --max-num-seqs 4 --gpu-memory-utilization 0.88 --no-enable-prefix-caching --seed 1
```

Add `--work` to each command for two separate tasks with room to finish. The client scores an ordered JSON array of failing modules from 4,096 input tokens and records a Python parser written from 2,048 input tokens. Check the finish reason and inspect the code before testing it. Include malformed lines, Unicode digits, incorrect internal whitespace and duplicate IDs. The client never executes model output.

The client excludes startup, warms up at each length and measures five streamed responses each at 38, 1,025 and 4,096 prompt tokens. It checks the input counts and requires 65 output tokens for timing. Time to first content begins before the HTTP request. Decode speed counts the remaining 64 tokens through the end of the stream. Three four-client trials include prompt processing in the aggregate rate.

Review the output before interpreting speed. The untimed prompts check arithmetic, bare Python, exact JSON and interval merging at two output limits. The client records completion reasons and generated text without running it. Short output limits can truncate a solution. In local tests both engines sometimes emitted Markdown fences for a bare-code request or supplied more than three assertions. Use [check_gemma.py](check_gemma.py) separately to test media handling and request isolation.
