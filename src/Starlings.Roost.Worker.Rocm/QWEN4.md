# Qwen4 HT4 on Strix Halo

This experimental text-only path runs the 40 decoder layers of Qwen4-35B-A3B from the [pinned HGN1 profile](HT4.md). The model keeps its packed weights on the APU. The host gathers sixteen embedding rows per input token from the mapped file cache. Each of the four residual streams has its own normalization and injection. Thirty Gated DeltaNet layers and ten full-attention layers use one resident recurrent and KV slot. Each feed-forward block activates eight routed experts and one shared expert. Prompt tokens enter sequentially. The output head runs on the last prompt token and each decoding step.

The context limit is **2,048 tokens including generation**. This implementation computes dense causal attention below the sparse selection budget and rejects larger contexts. The first step overwrites recurrent state and restarts the KV range. The temporal convolution reads only history from the same sequence. There is no prefix reuse, vision or speculative decoding in this path. This is a hardware smoke test. Layer parity, throughput and production readiness remain unqualified.

## Repeat the smoke test

Follow the [hardware setup](README.md) with the model, sidecar and lease variables from [HT4 verification](HT4.md). Use local immutable files with verified digests. The standalone harness consumes integer token IDs and emits raw greedy completion IDs. Each line starts an independent sequence. The first and last prompts are identical to check reset after unrelated requests.

```bash
t=tests/Starlings.Roost.Worker.Rocm.Tests.Rocm
tools/gpu-lease run --device gfx1151 --need-mib 24576 --stream F -- \
  dotnet "$app" --generate "$MODEL" "$TABLE" < "$t/qwen4-prompts.jsonl"
```

[Observed IDs and first-token logits](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/results/qwen4-smoke.jsonl) omit timing. On a Radeon 8060S these prompts generated the capital of France, the sum of 23 and 19, and the start of a Python function. The first and final outputs agreed for 18 tokens. The short smoke prompts were constructed with literal conversational framing. Use the model's full chat template for engine comparisons.
