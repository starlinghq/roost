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

The sample uses Roost's process isolation, C2 transport, host sampler and server. One sequence fits at a time with a 2,048-token total budget. Prompt chunks have at most 32 tokens. Requests must start at position zero and continue with the same handle. Text chat uses off or low reasoning. No vision, tools, prefix reuse or adapter loading. The endpoint has no authentication. Keep it on loopback behind an authenticated gateway. This profile is for testing.

On Radeon 8060S the arithmetic example returned 42 with separate reasoning, and a one-word geography prompt returned Rome. Longer reasoning can exhaust the total budget. Generated answers and timing can change across builds.
