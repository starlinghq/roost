# Strix Halo text server

Experimental loopback HTTP host for the [gfx1151 worker](../../src/Starlings.Roost.Worker.Rocm/QWEN4.md). Requires Linux, .NET 10.0.403, HIP and HIPRTC 7 on the loader path, one visible Radeon 8060S and the exact assets in [Qwen4Assets.cs](../../src/Starlings.Roost.Worker.Rocm/Qwen4Assets.cs). Point MODEL_DIRECTORY to an immutable local directory containing both HGN files and tokenizer/tokenizer.json. The worker hashes the large files on every startup.

```bash
dotnet restore samples/StrixHalo --locked-mode
dotnet build samples/StrixHalo -c Release --no-restore
dotnet restore src/Starlings.Roost.Worker.Rocm --locked-mode
dotnet build src/Starlings.Roost.Worker.Rocm -c Release --no-restore
worker="$PWD/src/Starlings.Roost.Worker.Rocm/bin/Release/net10.0/Starlings.Roost.Worker.Rocm"
export ROOST_NVIDIA_SMI="$PWD/spikes/s12-strix-halo/amd-smi.py"
tools/gpu-lease run --device gfx1151 --need-mib 24576 --stream F -- \
  dotnet samples/StrixHalo/bin/Release/net10.0/StrixHalo.dll "$MODEL_DIRECTORY" "$worker" 18742
```

From another shell on the same host run

```bash
curl -fsS http://127.0.0.1:18742/health
curl -fsS http://127.0.0.1:18742/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-abliterated","messages":[{"role":"user","content":"What is 23 + 19? Answer with the number only."}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":true}}'
```

The sample uses Roost's process isolation, C2 transport, host sampler and server. One sequence fits at a time with a 16,384-token total budget. Prompt chunks have at most 32 tokens. Requests must start at position zero and continue with the same handle. Text chat uses off or low reasoning. No vision, tools or prefix reuse. The endpoint has no authentication. Keep it on loopback behind an authenticated gateway. This profile is for testing.

On Radeon 8060S the arithmetic example returned 42 with separate reasoning, and a one-word geography prompt returned Rome. Longer reasoning can exhaust the total budget. Generated answers and timing can change across builds.

## Resident adapters

Pass an optional fourth argument to StrixHalo, the absolute path of a read-only directory shared with the worker. Place a `roost.json` there and give each adapter a subdirectory with its PEFT `adapter_config.json` and `adapter_model.safetensors`. For example, with subdirectories blue and red, the following configuration advertises three additional model IDs.

```json
{
  "ticket-blue": ["blue"],
  "ticket-red": ["red"],
  "ticket-both": ["blue", "red"]
}
```

Select a model through the ordinary `model` field in a chat or completion request. Check available aliases with `curl -fsS http://127.0.0.1:18742/v1/models`. The base ID always requests the original model. Each selection is fixed from the start to the end of one request. The worker stores each pair of factors once and adds the deltas in the listed order. Directories and file paths are never accepted over HTTP. Restart both processes to replace the catalog. Startup binds the catalog, config files, tensors and worker DLL to the handshake.

The supported format is plain dense LoRA with a uniform rank of 1–256 within each adapter, multiplied by lora_alpha / r. A and B have shapes [r, K] and [N, r]. F32, F16 and BF16 weights expand to F32. Use the same Qwen4 base and tokenizer for training. Supported targets are the HT4 dense projections in self_attn, linear_attn and mlp.shared_expert, plus lm_head. Routed expert stacks, bias, DoRA, rank patterns, quantized adapter weights and replacing full modules are unsupported. Each safetensors file is limited to 1 GiB. Keep total expanded weights within the device memory budget. At most 32 adapters, 64 model aliases and 16 distinct factors per alias are accepted.

Run the hardware test project's `--peft` command for CPU-only checks of loader conversions, offsets, geometry, nonfinite values, changed files, invalid directories and unsupported options. On Radeon 8060S, two local rank-2 lm_head adapters trained on twelve synthetic tickets returned the intended labels on four held-out prompts. One used FP32 and the other FP16. The sum produced a third label set. Twenty-four sequential and sixteen overlapping one-token HTTP requests exercised base, each adapter and the stack. The base output repeated after switches. The worker serialized these requests. These fixtures test dispatch and isolation only.
