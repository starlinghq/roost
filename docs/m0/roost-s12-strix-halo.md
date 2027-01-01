# S12 preliminary experiment on Strix Halo

**Decision.** Use a single Ryzen AI Max+ 395 with Radeon 8060S as a development target for a HIP worker. Start with the pinned Qwen3.5-0.8B model, BF16, one sequence and greedy decoding. Keep the existing service in place until the new worker passes layer, token and API tests.

The four kernel paths below are **experimental**. ROCm serving and runtime LoRA remain **unsupported**. This experiment supplies a subset of the evidence for [R-110](../plan/build-plan.md). It does not complete R-110, change any contract or move the M7 milestone. There is no Instinct run, general C1 library, `RocmOps` implementation, end-to-end generation or speed result here.

## Hardware evidence

Roost base commit `515c99f2eec398623dd9cde6ea626a63a69a96e4` supplied the header, CpuOps and test definitions. The experiment files for the repeat run are in `451499479ff40cf71679d0b08dd6eb7591f516fc`. The [repeat log](../../spikes/s12-strix-halo/results/gfx1151.txt) records SHA-256 digests of `strix.hip`, `check.py` and both inputs. The test used HIPRTC on Linux to compile [four HIP kernels](../../spikes/s12-strix-halo/strix.hip) for `gfx1151`. The test passed Roost's [C1](../../kernels/include/roost_kernels.h) 1.3 parameter structures by value to device functions. The compiler checked structure sizes against the real header. Production still needs native entry points, argument checks, workspace queries, stream handling, manifest validation and error propagation.

| Operation | Fixture coverage | Output values | Values unequal to CpuOps | Outside either tolerance |
| --- | --- | ---: | ---: | ---: |
| RMSNorm | 6 BF16 and FP16 cases, contiguous rows | 37,888 | 4 | 0 |
| SiLU × up projection | 6 BF16 and FP16 cases, including width 1,001 | 70,518 | 1 | 0 |
| Residual add | 6 BF16, FP16 and FP32 cases | 24,576 | 0 | 0 |
| Output projection | 2 BF16 and FP16 cases, M=1, N=1024, K=2048, transposed B | 2,048 | 1 | 0 |
| **Total per run** | **20 of 57 fixture cases** | **135,030** | **6** | **0** |

[First run](../../spikes/s12-strix-halo/results/gfx1151-first.txt) and [repeat after test harness formatting](../../spikes/s12-strix-halo/results/gfx1151.txt) gave the same per-case counts and printed error fractions. All six differences from CpuOps were FP16. The largest error used 41.7808% of its allowed bound against CpuOps and 24.7163% against the upstream golden. No output guard changed. Each case was checked against both references with the unchanged [proposed tolerances](../../tests/Starlings.Roost.Conformance/op-class-tolerances.proposal.json). The per-element bound is `rtol × abs(reference) + atol_rel × RMS(reference)`. This test covers finite inputs and separate contiguous outputs. It says nothing about other shapes, strides, aliasing, general GEMM or full-model fidelity.

The test used 256 threads per block. RMSNorm reduces eight 32-lane wave sums through shared memory. The projection assigns one 32-lane wave to each output column, reads adjacent pairs of 16-bit operands per lane, accumulates in FP32 and reduces across lanes. The projection assumes even K, unit alpha, zero beta and no bias. The layouts are candidates for tuning. No competing variant was timed.

## Engineering sequence

### Worker and kernel boundaries

- [Qwen35EagerModel](../../src/Starlings.Roost.Worker.Qwen35/Qwen35EagerModel.cs) already calls a generic forward pass. [IRoostOps](../../src/Starlings.Roost.Ops/IRoostOps.cs) has 14 mandatory M0 methods plus optional operations. Declare only tested capabilities and reject unsupported profiles at admission. A restricted experiment cannot advertise a complete backend.
- [EagerWorker](../../src/Starlings.Roost.Worker/Eager/EagerWorker.cs) sets up CUDA, checks the SM, initializes the session, copies plans and logits and zeros recurrent state through CUDA. Isolate those calls and the allocator, transfers, events and streams behind a device implementation. Preserve C8 transport. Bring any changes to C1 status codes, stream semantics or other contracts through stream A.
- [KernelManifest](../../src/Starlings.Roost.Kernels/KernelManifest.cs) assumes a CUDA toolkit and SMs. Give AMD explicit backend, GPU target and runtime fields. Key qualified variants on architecture, driver, runtime, precision, layout, shape bucket and binary digest. Never map gfx1151 to a fake NVIDIA SM.
- [Qwen3.5-0.8B](../../src/Starlings.Roost.Models.Qwen35/README.md) has six full-attention layers and eighteen Gated DeltaNet layers. Cover paged KV reads and writes, QK normalization, RoPE, convolution, recurrent state and gates as well as dense projections, embeddings, sampling and the output head. Include noncontiguous views and state reset across requests.

### Where Strix-specific work can help

1. **Decode.** Profile small batches. Try aligned packed-weight reads with on-the-fly dequantization, fused residual plus RMSNorm, fused gate activation and sparse expert evaluation. Measure memory traffic and dispatch gaps. Avoid materializing an entire dequantized model.
2. **Prompt processing.** Establish a correct library baseline for larger matrix products on this exact GPU. Compare eligible shapes against tiled wave matrix multiply-accumulate kernels. Keep the faster qualified path per shape. [AMD's WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) explains wave and register layouts.
3. **Shared memory.** Count weights, KV pages, recurrent state, adapters, scratch, the host and other tenants together. [AMD explains the GPUVM and GTT limits](https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html). The run observed 20,089 MiB available under the conservative lease check. This number is a snapshot, not an allocation guarantee. Avoid duplicate host and device weight copies when measured access patterns allow it.
4. **Qwen4.** The [model architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B) adds sparse attention, routed and shared experts and n-gram embeddings. [Halogen's checkpoint layout](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/qwen4-35b-a3b.md) uses its own HT4 weights, lookup table and draft head. A faithful comparison needs the same edited base, tokenizer, template and settings. Benchmark drafting separately. A stock checkpoint changes the comparison.
5. **Adapters.** Begin with one compatible PEFT adapter on dense projections. Test base, adapter, then base again. Include adapter identity and version in all prefix and recurrent cache keys and account for its memory. Add batching across adapters and expert adapters only after isolation tests. Training remains a separate job.
6. **Decision rule.** Preserve the reference service. Qualify per-layer output, deterministic decoding and held-out task scores first. Then compare time to first token, prompt rate, decode rate, tail latency, memory and errors with matched prompts, output budgets, concurrency and cache states. Run heavy head-to-head tests with exclusive access. Keep the experimental route opt-in.

## Reproduction

Use a clean disposable checkout with .NET SDK 10.0.403. The fixture is external. [prepare.py](../../spikes/s12-strix-halo/prepare.py) checks it against the pinned [lock](../../tests/Starlings.Roost.Conformance/goldens/goldens.lock.json). [cpu.sh](../../spikes/s12-strix-halo/cpu.sh) builds a transient console project referencing the checkout's actual CpuOps. Run from the checkout root with the fixture path in `GOLDENS`.

```bash
set -euo pipefail
umask 077
s=spikes/s12-strix-halo
stage=$(mktemp -d)
python3 -I "$s/prepare.py" "$GOLDENS" > "$stage/cases.json"
bash "$s/cpu.sh" "$stage/cases.json" "$stage/cpu.json"
tar -cf - tools/gpu-lease kernels/include/roost_kernels.h \
  "$s"/{run.sh,amd-smi.py,check.py,strix.hip} | tar -C "$stage" -xf -
```

Transfer just the staging tree to a new private directory on the test APU. The recorded run used rootless Podman with an existing local image (`ghcr.io/peonist-ai/halogen-flash-server@sha256:123162a2b7fb97091807e8e707214c8c52a514b05952e88b9aa6f7f38526bdc7`) as a source of ROCm libraries only, Python 3.12, NumPy 2.5.2, HIP runtime 71626385 and HIPRTC. The image is a local prerequisite. The test container has a read-only mount and no network or model access. Set `ROOST_STRIX_IMAGE` to the full local image ID or the repository digest before running [run.sh](../../spikes/s12-strix-halo/run.sh). The host can optionally check a local router health endpoint before and after the test by setting `ROOST_STRIX_HEALTH_URL`. Its response must include status, in_flight and queued. Its idle check is a snapshot and cannot reserve the machine against new API traffic.

Run `bash spikes/s12-strix-halo/run.sh` from the staged root. [The sysfs adapter](../../spikes/s12-strix-halo/amd-smi.py) supplies only the CSV query used by the unmodified lease tool. It verifies a single AMD render node and KFD gfx target, keys the lock by PCI address, and reports the lower of unused GTT and available host memory. The stream F lease requires 512 MiB. The container selects the single render device explicitly. The launcher prints hashes and per-case results. Retain the output as text and remove the temporary staging trees. Keep tensors and compiled binaries out of Git.
