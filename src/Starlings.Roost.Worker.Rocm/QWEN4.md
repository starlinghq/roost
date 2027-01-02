# Qwen4 HT4 on Strix Halo

This experimental text-only path runs the 40 decoder layers of Qwen4-35B-A3B from the [pinned HGN1 profile](HT4.md). The model keeps its packed weights on the APU. The host gathers sixteen embedding rows per input token from the mapped file cache. Each of the four residual streams has its own normalization and injection. Thirty Gated DeltaNet layers and ten full-attention layers use one resident recurrent and KV slot. Each feed-forward block activates eight routed experts and one shared expert. The worker processes up to 32 contiguous prompt positions together by default. In long-only tile mode the exact path processes up to 128 positions per chunk. A block groups up to 1,024 expert routes by expert and shares the decoded weights across up to four positions at once. Four-row dense projections share decoded HT4 weights. DeltaNet retains its matrix in registers through the chunk and the temporal convolutions advance in order. The attention and index stages only read through each row’s causal position. The output head runs on the last prompt token and each decoding step.

The context limit is **16,384 tokens including generation**. Each attention layer uses four additional 128-wide query heads. The indexer mean-pools keys in groups of four and applies normalization and rotary positions at the start of each group. Once there are more than 512 complete groups, the four rectified inner products per group determine its score. The top 512 groups are expanded in chronological order, with earlier groups breaking ties. The incomplete tail is always included. Below the selection threshold, attention is dense. The first step of a fresh conversation overwrites recurrent state and restarts the KV range. The temporal convolution reads only history from the same sequence. The [opt-in feedback turn](../../samples/StrixHalo/README.md#one-cached-correction) can reuse the last completed structured generation if its handle, LoRA slot and committed length match. There is no general prefix cache or vision. See the [server sample](../../samples/StrixHalo/README.md) for optional greedy speculation. This is a hardware smoke test. Layer parity, throughput and production readiness remain unqualified.

The hardware harness accepts `--index` in place of `--generate` and its arguments. It compares 55 device selections with a CPU sort for 513 to 4,096 candidates, including constant and tied scores. Run this under the same lease. This only tests the selection stage.

The hardware harness also accepts `--gqa`. It compares single-head, paired-head and split attention element for element, including the transition to sparse selection, partial groups and long histories. Prompt batches of 16 or more positions reuse each key and value load across two heads. Smaller batches use a single head per workgroup. Both kernels retain the per-head reduction order.

For one to ten rows with at least 128 total positions, a separate grid computes the causal dot products. Each wave shares a key between two heads. A second grid reads the scores from projection scratch, preserving the original softmax reduction and value accumulation order. The scratch stride covers 512 groups of four keys plus up to three tail keys.

## Repeat the smoke test

Follow the [hardware setup](README.md) with the model, sidecar and lease variables from [HT4 verification](HT4.md). Use local immutable files with verified digests. The standalone harness consumes integer token IDs and emits raw greedy completion IDs. Each line starts an independent sequence. An optional integer `chunk` between 1 and 32 sets the prompt chunk size. Set it to 1 for a serial comparison. The first and last prompts are identical to check reset after unrelated requests.

```bash
t=tests/Starlings.Roost.Worker.Rocm.Tests.Rocm
tools/gpu-lease run --device gfx1151 --need-mib 24576 --stream F -- \
  dotnet "$app" --generate "$MODEL" "$TABLE" < "$t/qwen4-prompts.jsonl"
```

[Observed IDs and first-token logits](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/results/qwen4-smoke.jsonl) omit timing. On a Radeon 8060S these prompts generated the capital of France, the sum of 23 and 19, and the start of a Python function. The first and final outputs agreed for 18 tokens. The short smoke prompts were constructed with literal conversational framing. Use the model's full chat template for engine comparisons.

## Adaptive verification

By default the v2 drafter verifies up to seven inputs per step. After each draft proposal the worker computes its top-token probability over the configured draft vocabulary. It looks up the most recent proposal's acceptance estimate in the checkpoint's 50-bin `mtp.spec_cost.cal_g` table. Below 0.75 it stops extending the candidate and verifies the prefix including that proposal. This threshold is a scheduling heuristic. The target still scores the entire vocabulary and supplies every returned ID. Sampled verification uses the companion `mtp.spec_cost.cal_s` table with the same threshold and window limit. Confidence only determines the work scheduled. The host sampler receives a full target distribution for each actual draw and advances its state only when requested.

With `ROOST_STRIX_DRAFT_VOCAB=compact-98304` the experimental greedy path verifies up to ten inputs per step. The sign screen selects the best token in each of 384 interleaved groups of 256. The draft computes a softmax over these reranked candidates. With current top probability p and product P of previous top probabilities in this window, it stops extending when p × P × √P falls below 0.6. P starts at one. This discounts the value of later guesses when earlier ones are uncertain. The final guess still goes to verification. Sampled requests retain the seven-input bound and calibrated decision. The n-gram lookup reads slices from a read-only mapping of the verified sidecar in compact mode. Keep the underlying files immutable throughout the worker lifetime.

The draft projections are independent of adapter selection. The target applies the selected factors to every verification row. Affected attention and feed-forward blocks take the individual projection path so joined projections cannot skip an update. A new request resets all queued work, including when switching between adapter selections.

Ten rows leave at most nine unaccepted inputs in the sixteen-entry convolution ring, preserving all three history positions needed at the next step. The worker retains one DeltaNet matrix per layer plus two alternating buffers of compact updates when drafting. The hardware `--mtp-check` harness compares forced acceptance lengths against serial distributions and checks adaptive greedy tokens against serial argmax.

The worker can queue the next proposal after the last accepted draw of a window. Only the draft block advances during this overlap. The next verification consumes the proposal after validating the sequence, position and input token. The worker skips this work at accepted stops and when the token budget or context cannot hold two more positions. A reset discards the queued result.

## Q8 input layout

The loader groups each lane's four adjacent byte pairs inside a 256-column chunk. Each pair belongs to a different 64-column group. The scale and offset pairs stay in file order at the end of each row. This applies to the target mixers and the Q8 draft projections. The tiled prompt path reads the same layout. In compact mode, only the draft attention and shared expert dense projections take a second packing step. Each Q8 code is rounded to the closest multiple of 17 and stored as a nibble. Scales and offsets are unchanged. The compact GPU projection reconstructs the rounded codes. Its test compares every result with the ordinary draft projection over the same rounded bytes. The mixer harness checks each packed byte against the file, including the scale and offset bytes.

## Short DeltaNet windows

The base verifier reads earlier inputs within its window directly from the QKV projection. Only predecessors before the window come from the convolution ring. The ten input positions and three predecessors occupy distinct slots. This permits independent work per row while the decay and beta projections run in other blocks of the same grid.

The recurrent state update still runs in token order. Its output uses the same normalization loop as serial execution before applying the gate and the left scale. The head fits a single H128 rotation. The hardware replay deliberately crosses the ring boundary several times and accepts one, several or all rows.

## Replaying accepted updates

The first state in a verification window is always accepted. Write it once and record the per-row correction, per-head decay and shared key for each later position. The next step first applies the accepted prefix of those records in registers, then runs the usual recurrence. Both paths multiply by the decay before the fused multiply-add. The next step reads and writes different buffers because several workgroups read the same key. Reset drops the accepted count and position zero ignores the previous matrix.

A record has 4,096 corrections, 32 decays and 2,048 key elements in an 8,192-float stride. The 30 layers reserve 76.875 MiB for their matrices and update records with a ten-row maximum. The previous seven full matrices per layer required 420 MiB. Without a drafter the worker only reserves the 60 MiB of matrices.
