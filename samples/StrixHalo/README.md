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

The sample uses Roost's process isolation, C2 transport, host sampler and server. One sequence fits at a time with a 16,384-token total budget. Prompt chunks have at most 32 tokens by default. Each submission starts at logical position zero. Text chat uses off or low reasoning. No vision, tools or general prefix cache. The endpoint has no authentication. Keep it on loopback behind an authenticated gateway. This profile is for testing.

On Radeon 8060S the arithmetic example returned 42 with separate reasoning, and a one-word geography prompt returned Rome. Longer reasoning can exhaust the total budget. Generated answers and timing can change across builds.

## JSON for coding clients

On `POST /v1/chat/completions`, request `"response_format":{"type":"json_object"}` for one object. Choose `json_schema` when the caller depends on field names, types or a top-level array. End the conversation with a user message containing text. For example, try this request against the running server.

```bash
curl -sS http://127.0.0.1:18742/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-35b-a3b-abliterated",
  "messages":[{"role":"user","content":"Compute 23 + 19. Return the integer in a field named sum."}],
  "temperature":0, "max_tokens":128,
  "response_format":{"type":"json_schema","json_schema":{
    "name":"arithmetic","strict":true,
    "schema":{"type":"object","properties":{"sum":{"type":"integer"}},"required":["sum"],"additionalProperties":false}
  }}
}'
```

Check the HTTP status first. On success, parse `choices[0].message.content` as JSON. The host gives the model the schema, checks the complete answer and removes at most one enclosing plain or JSON Markdown fence. It preserves keys, values and separate reasoning. It rejects duplicate keys, surrounding prose, incomplete replies and schema violations. This validation runs after decoding. It cannot verify facts or prove that generated code works. Check returned values against the input and run tests on code in an isolated environment.

| Status | Meaning |
| --- | --- |
| 400 | Invalid request or unsupported schema. Check `error.schema_path` and `error.keyword` for schema errors. |
| 422 `incomplete_output` | Generation ended early. Reduce context or allow more output, especially with thinking enabled. |
| 422 `invalid_output` | Check `error.output_path`, `error.keyword` and `error.attempts`. Failed generations are withheld. |

With a named schema, `strict:true` and an explicit `max_tokens` or `max_completion_tokens`, the server may regenerate one complete but invalid text reply. It adds a format reminder and the failed rule, discards the previous answer and uses only the remaining completion tokens. It skips regeneration if fewer than 16 tokens remain after reserving context for the reminder. The extra prompt can increase latency. Successful retries report `usage.validation_retries: 1` and include both attempts in token totals. Omit `strict` or set it to false for a single attempt with identical validation. Truncation, upstream errors and `json_object` requests never trigger regeneration.

Paths are JSON Pointers relative to the schema or the generated value. An empty path denotes the root. For example, `/changes/2/line` with `minimum` identifies the third change's line number. Undeclared properties are reported at the parent object so generated keys and values stay private.

### Constrained decoding on gfx1151

The Strix sample has an experimental token mask for `json_object` and `json_schema`. To enable it, build the existing [native grammar engine](../../native/roost-grammar/README.md) from the locked sources and copy its shared library beside the ROCm worker. After the .NET builds above, run these steps before the GPU lease command. Keep the native library and tokenizer read-only during serving.

```bash
(cd native/roost-grammar && cargo build --release --locked && cargo test --release --locked)
cp native/roost-grammar/target/release/libroost_grammar.so "$(dirname "$worker")/"
export ROOST_STRIX_GRAMMAR=1
```

By default the sample uses final validation alone. With the switch enabled, startup requires the native library. Each structured attempt gets a separate matcher. Reasoning remains unrestricted until the closing think token. For greedy generation, the worker checks the best target token against the mask. If it is disallowed, a HIP reduction selects the highest allowed score on that row. Temperature sampling applies the mask before top-k and probability filtering. Only accepted target tokens advance the matcher. Plain chat keeps its original path.

The `X-Roost-Constraint` response header reports which mask the worker applied. All modes still require the complete answer to pass the host validator. The `strict` option controls retries independently.

| Header value | During generation |
| --- | --- |
| `schema` | The native engine compiled the supplied schema. It uses a fixed property order, preferring the order of the required fields, and permits optional spaces after commas and colons. |
| `partial` | The host checks `uniqueItems` on the complete array. The engine compiles the remaining constraints. |
| `json` | Object syntax for `json_object`, or JSON syntax if the native compiler cannot represent a validated schema. |

This integration is specific to the Strix host and its custom worker. They must share a writable Linux `/dev/shm`. The host creates a private directory and registers the schema and any feedback metadata under the sequence handle before submitting the request. The worker acknowledges the first constrained target draw. The host unlinks the registration after each attempt, including cancellations, and withholds unconfirmed answers. Request text cannot register a grammar. This leaves the shared step format unchanged.

The [ROCm test executable](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm) accepts `--grammar "$MODEL_DIRECTORY"` for CPU mask checks when the native library is beside the test executable. Run `--masked-top` through the GPU lease on a free gfx1151 device to compare the HIP reduction with CPU selection.

### One cached correction

Experimental on the Strix host with token masks enabled. By default the server returns no ticket and starts fresh on the next request. To let a client check an answer and request **one** correction, include `"roost_feedback": true` in a non-streaming JSON request with an explicit model and output limit. Omit custom stop strings. Keep thinking enabled from the first request if reasoning matters. Turning it on only for the correction can yield an empty thinking block.

The client owns the check. For example, given a function `post(body)` that raises on HTTP errors and returns the decoded response, this client checks the result against a local calculation.

```python
import json

options = dict(
    model="qwen4-35b-a3b-abliterated",
    temperature=0,
    max_tokens=1024,
    chat_template_kwargs={"enable_thinking": True},
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "discount",
            "schema": {
                "type": "object",
                "properties": {"total": {"type": "integer"}},
                "required": ["total"],
                "additionalProperties": False,
            },
        },
    },
)
question = "Apply 12% off 12500 cents. Return integer cents in total."
reply = post(dict(options, messages=[{"role": "user", "content": question}], roost_feedback=True))
expected = 12500 * 88 // 100
for attempt in range(2):
    answer = json.loads(reply["choices"][0]["message"]["content"])
    if type(answer.get("total")) is int and answer["total"] == expected:
        break
    if attempt or not reply.get("roost_feedback"):
        raise ValueError("Unverified total")
    feedback = "The total failed the discount check. Keep 88% of the original cents and return the full object."
    reply = post(
        dict(options, messages=[{"role": "user", "content": feedback}], roost_feedback=reply["roost_feedback"])
    )
```

Send only the new user message and repeat the model, response format and generation options. The worker keeps the accepted attention and recurrent state, including prior reasoning. It processes the end of the last turn, new feedback and format instructions with a fresh grammar. The correction gets a separate output budget capped by the remaining 16,384-token context. Its usage includes the cached prefix in `prompt_tokens` and reports that count in `prompt_tokens_details.cached_tokens`. The first request retains the normal strict format retry. The correction has one attempt and returns no new ticket.

Treat the ticket as a secret granting access to the prior conversation. Keep it out of logs. Only one answer can be resident. The ticket expires after 60 seconds, on use, on another submission or on restart. A busy server can return a null ticket. An unavailable ticket returns HTTP 409 `feedback_expired`. The caller decides whether to resubmit the full conversation. Roost reserves no slot, runs no tests and calls no external verifier.

### Supported schema subset

| Scope | Constraints |
| --- | --- |
| Types | `object`, `array`, `string`, `integer` (signed 64-bit literal), `number` (finite double range), `boolean`, `null`. A two-type array can pair one type with null. |
| Objects | `properties`, `required`, boolean or schema-valued `additionalProperties`, `minProperties`, `maxProperties` |
| Arrays | Boolean or schema-valued `items`, `prefixItems`, `minItems`, `maxItems`, `uniqueItems` |
| Strings and numbers | `minLength` and `maxLength` count Unicode scalar values. Numeric bounds include `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`. Comparisons use the decimal digits and a signed 32-bit exponent. |
| Alternatives and constants | `anyOf`, scalar `const` and scalar `enum`. Give type-specific rules an explicit type. A reference, union, enum or constant can stand alone. |
| Reuse | Root `$defs` with nonrecursive `$ref` of the form `#/$defs/Name`. Names use ASCII letters, digits, dot, underscore and hyphen. No external resolution. |
| Annotations | `title`, `description`, `default`. The server never fills missing values from defaults. |

Use `const` for known IDs or fixed strings, and `enum` for allowed choices. For ordered records, use `prefixItems` with a constant ID per entry, set `minItems` to the required count and use `items:false` to reject a tail. This enforces the IDs and their order. Independently verify the remaining field values against their source.

The host rejects unsupported keywords such as `pattern`, remote references and recursive definitions. The limits are 16,384 UTF-16 code units for the schema, 12 levels below the root, 2,048 schema visits including expanded references and 128 entries per enum, prefix or alternative list. Validation of a generated value stops after 131,072 visits. The schema and formatting instructions share the model's context budget.

With `stream:true`, structured requests wait for validation, then return one complete message delta, a finish delta, optional usage and `[DONE]`. Token counts cover the raw generation. Time from first to last chunk cannot measure decode speed in this mode. Plain chat continues to stream incrementally. A final standalone instruction such as “No Markdown.” adds a short reminder to the template. Only explicit JSON modes enforce an output format.

Run the CPU checks without a model from the repository root.

```bash
dotnet restore samples/StrixHalo/Checks --locked-mode
dotnet run --project samples/StrixHalo/Checks -c Release --no-restore
```

## Optional prompt tiles

Set `ROOST_STRIX_WMMA=1` for both host and worker before launch to try wave32 matrix instructions on gfx1151. This increases the prompt chunk limit to 512. Chunks with at least 16 positions use FP16 operands and FP32 accumulation for HT4 and the Q8 channel mixers. The worker groups top-eight routes by expert on the GPU and scatters each result to its original token and selection slot. The injection rows retain full precision. The last tile masks absent rows. Smaller chunks and token generation use the ordinary kernels.

Set `ROOST_STRIX_WMMA=long` to opt in only for requests starting with a full 512-token chunk. Shorter requests use the reference precision in chunks of up to 128 positions. The prompt kernels group routes by expert and mask partial groups at the last position.

The lower input precision and different summation order can change routing, logits and sampled or greedy output. Compare on your own prompts before using this mode. Omit the variable to use the 32-token reference path. Both modes support the adapter catalog and optional greedy speculation.

After the [hardware setup](../../src/Starlings.Roost.Worker.Rocm/HT4.md), run the tile checks using the same immutable checkpoint. They compare full and partial HT4 tiles with the CPU reference and compare both mixer directions with the ordinary GPU reductions. The mixer test includes a guard row and checks all four injection outputs.

```bash
tools/gpu-lease run --device gfx1151 --need-mib 4608 --stream F -- \
  dotnet "$app" --wmma "$MODEL"
```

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

Before restarting a running service, validate a prospective catalog against the checkpoint directory entries on the CPU. With the [hardware harness](../../src/Starlings.Roost.Worker.Rocm/HT4.md) built, run

```bash
dotnet "$app" --check-adapters "$MODEL" "$ADAPTER_DIRECTORY"
```

This command checks the manifest, reads the PEFT weights and validates the dense HT4 tensor shapes without opening a device. On success it prints the aliases, number of unique adapters and expanded FP32 factor bytes as JSON. Shared factors are counted once. This estimate excludes device allocation overhead and scratch space. The service still checks model digests and performs device allocation at startup.

Run the hardware test project's `--peft` command for CPU-only checks of loader conversions, offsets, geometry, nonfinite values, changed files, invalid directories and unsupported options. On Radeon 8060S, two local rank-2 lm_head adapters trained on twelve synthetic tickets returned the intended labels on four held-out prompts. One used FP32 and the other FP16. The sum produced a third label set. Twenty-four sequential and sixteen overlapping one-token HTTP requests exercised base, each adapter and the stack. The base output repeated after switches. The worker serialized these requests. These fixtures test dispatch and isolation only.

## Optional speculation

Set `ROOST_STRIX_MTP=1` in the environment of both host and child to use the pinned `qwen4-35b-a3b-drafter-v2.hgn` sidecar in MODEL_DIRECTORY. The worker checks its SHA-256 before use. The default greedy mode uses up to six proposals and stops extending a window when the most recent calibrated acceptance estimate falls below 0.75. By default, sampling, penalties and logprobs take the ordinary path. Unpenalized greedy token selection can run on device with or without the sidecar.

The worker scores the current input and successive guesses together with the target model. It emits only target tokens, stopping verification at the first mismatch. A short queue can be consumed only by the same sequence at the expected position with its last emitted token. A fresh conversation resets the queue, n-gram history, recurrent state selection and attention range. An explicit feedback turn requires an empty queue and continues the resident history. There is still one token per C2 result. The host can stop or cancel without publishing a speculative suffix.

For a hardware regression, replace `--generate "$MODEL" "$TABLE"` in the [text harness](../../src/Starlings.Roost.Worker.Rocm/QWEN4.md) with `--mtp "$MODEL" "$TABLE" "$DRAFTER"`. The optional integer `width` per line ranges from 1 (serial) to 10. The default width is 7 or 10 depending on the selected draft mode. Compare all output IDs, including prompts with early EOS and small final windows. Standard greedy verification uses the greedy calibration table from the draft checkpoint.

Set `ROOST_STRIX_SAMPLE_MTP=1` alongside `ROOST_STRIX_MTP=1` to try adaptive verification for sampled requests. The draft uses the checkpoint’s sampled acceptance table to decide how many positions to propose, up to six. The draft still proposes greedily. The target computes a full distribution for each proposed position. The host sampler consumes one distribution per actual plan using its live seed, offset, penalties and logprob settings. A mismatch discards the remaining logits and rewinds the sequence state. Both modes work with a single adapter or a stack. The draft uses the same proposal weights across adapter selections. Only the target applies the adapters and determines the output. Acceptance and speed can fall when an adapter strongly changes the target distribution.

For optional draft vocabulary limits, set `ROOST_STRIX_DRAFT_VOCAB` to 16384, 32768, 65536 or 98304. This restricts the draft projection to the first token IDs. The target still scores the full vocabulary. Acceptance can fall on text using many IDs outside the selected prefix. Omit the variable for full draft scoring.

The experimental value `indexed-98304` reserves an additional 408 MiB on the device. It screens the first 98,304 draft IDs with a sign index, then reranks 768 candidates using half-precision vectors and fp32 accumulation. This changes proposal probabilities and adaptive window sizes. Greedy verification and sampled target distributions still use the full HT4 vocabulary. Include the extra memory when requesting a GPU lease.

To check the sampled path, use `--mtp-check "$MODEL" "$TABLE" "$DRAFTER"` with the same lease and harness. The fixture accepts different prefix lengths, forces corrections and compares each retained target logit with a serial replay. Append the adapter catalog directory to run the same checks for each model alias and the base model again after the last switch.

Use `ROOST_STRIX_DRAFT_VOCAB=compact-98304` to try the experimental compact draft on gfx1151. Set it for the host and worker, alongside `ROOST_STRIX_MTP=1`. This mode uses the same sign index and half vectors, reranks 384 candidates, stores four-bit codes for the drafter’s dense attention and shared expert projections and maps the read-only n-gram file. Leave the model files immutable while serving. Greedy requests can verify up to nine guesses with the current token. The [scheduling rule](../../src/Starlings.Roost.Worker.Rocm/QWEN4.md#adaptive-verification) considers confidence across the whole prefix. Sampled requests keep the seven-input bound. All accepted tokens come from the full target, including when a LoRA stack is selected. Evaluate your own workloads, including long prompts, before choosing a mode. Switch back to `indexed-98304` to use the original draft precision and window policy.
