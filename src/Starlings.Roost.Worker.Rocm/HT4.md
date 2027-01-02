# HT4 projection on gfx1151

Experimental, text checkpoint only. The HGN1 v2 reader checks the header, directory, shape products, layout, ranges, names and XOR32 integrity fields. The supported geometry is the Qwen4 HT4 checkpoint below. The per-tensor check detects accidental corruption. Authenticate model files separately with a trusted digest. Partial reads for the large embedding table require a previously verified, immutable file.

The projection operates directly on the compressed HT4 pk16 payload (`0x1308`). One 32-lane group loads a 128-byte tile and exchanges stream boundaries. Each thread decodes eight overlapping states without writing expanded weights to global memory. Input and output transforms use 128-element Walsh-Hadamard blocks. The split count partitions the reduction dimension for additional parallelism. Dense matrices have one vector. The fused gate/up stack shares a single input across the selected experts. The down projection takes distinct inputs for those experts. All three paths accumulate in FP32.

The internal caller is responsible for submitting valid expert IDs and for keeping inputs alive through the stream. Neither model routing nor token generation has been qualified by this test.

## Verification

The local sample was [blueandhack/Qwen4-35B-A3B-abliterated-hgn](https://huggingface.co/blueandhack/Qwen4-35B-A3B-abliterated-hgn/tree/63854dbf783444f8f8c845c1f23aa922a5348c01), revision `63854dbf783444f8f8c845c1f23aa922a5348c01`. Use the same build and lease environment as [the LoRA test](README.md). Set `MODEL` to the local path of the text checkpoint and `TABLE` to the n-gram sidecar.

```bash
app=tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/bin/Release/net10.0/Starlings.Roost.Worker.Rocm.Tests.Rocm.dll
dotnet "$app" --verify "$MODEL"
dotnet "$app" --verify "$TABLE"
tools/gpu-lease run --device gfx1151 --need-mib 2048 --stream F -- dotnet "$app" --ht4 "$MODEL"
```

All 1,687 text tensors and the single sidecar tensor passed file verification. [The GPU run](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/results/gfx1151-ht4.txt) covered seven matrices with split counts 1, 3 and 8. The input values are synthetic. The test scans every output for nonfinite values, then compares selected 128-row bands including both halves of the interleaved gate/up weights. The CPU reference uses a serial nibble decoder, an independently pinned 65,536-entry table digest and direct double-precision transforms. Expert IDs are 255, 0, 79 and 1 in that order. Local experimental limits are relative L2 below 0.000003 and peak error divided by reference RMS below 0.00002. These checks do not replace the Roost conformance suite or imply whole-model parity.

## Prompt and verification rows

The worker decodes each packed word once for up to four positions that select the same expert. For eight through 128 exact prompt positions, one block groups all top-eight routing decisions by expert. The first route in each group holds a two-bit count modulo four and up to three ten-bit route IDs. Other route slots hold zero. All output rows keep their original positions. A dense tail with fewer than four rows repeats the last live input and suppresses the extra writes.

[Hardware results for 48 projections](../../tests/Starlings.Roost.Worker.Rocm.Tests.Rocm/results/gfx1151-ht4-batch.txt) cover split counts 1, 3 and 8. In addition to the single-row cases, the harness checks 4, 7 and 28 rows with distinct activation vectors for a dense projection and both expert projections. The routing fixture includes singleton, double, triple and quadruple matches, a partial group and IDs 0 and 255. Every row contributes an independently evaluated output band to the error checks.

## Shared verifier projections

For two to ten verifier rows, projections with the same input and identical left scale vectors can reuse one rotation. The model loader compares the scales for each group. Any difference disables grouping. The eligible groups are the DeltaNet input and gate, the attention query/key/value and index projections, and the shared expert gate and up projections. Each output uses its own right scales. Groups occupy disjoint 128-column bands of the same eight-way reduction scratch. Serial and draft paths keep individual projection calls. An adapter disables joining only in the affected attention or feed-forward block. The vocabulary projection applies its adapters independently.

The hardware HT4 suite checks router tie order and normalized weights. The verification replay also compares complete distributions from the grouped path against separate serial projections after partial and full window acceptance.

## Device layout for dense matrices

After checking a tensor the loader reorders 1,024-byte blocks of 128 outputs by 16 inputs from [output band, input tile] to [input tile, output band]. It interleaves routed down projections within each expert. The vocabulary projection also uses this order. A draft prefix visits the first bands for each input tile and advances by the full physical band count. The routed gate/up stack retains the original block order.

Within each 32-word trellis tile the loader pairs words 0 and 16, 1 and 17, through 15 and 31. This in-place permutation applies to every HT4 matrix. A verification workgroup uses 128 threads to read 128 pairs. Each thread accumulates the two halves independently, maintaining the serial projection's rounding order. Serial, grouped and WMMA readers map the original word numbers to the same paired layout.

The hardware harness inverts both permutations and compares every word of each tested matrix with its original bytes. The independent serial reference reads the unmodified checkpoint.

## Verification experts

For five to seven rows the router builds a group across two sets of 32 routes. Each group shares one expert and stores up to four one-based route indices in a 32-bit word. Zero marks an unused byte or a route handled by another group. A fifth match starts another group. One to four rows use per-wave bit masks. For eight to ten verifier rows the worker reuses the prompt planner. A 32-bit word holds the group size modulo four and up to three ten-bit route indices after the leading route. All three formats write the original route slots so the weighted reduction order stays fixed.

On the base verifier the last gate/up reduction also applies the right scales, SiLU product, down input scales and normalized H128. The down projection reads this rotated scratch directly. The serial and adapter paths still materialize the intermediate activations. The BF16 router stores 32-column tiles across all 256 outputs, with the original per-lane accumulation order.

When the shared scales match, one launch computes top-eight routing, the shared expert score and both input rotations. The shared input uses the unused gate/up scratch until the routed projections finish. A second use of the fused activation kernel reads the two distinct dense right scale vectors and writes the shared down projection's rotated input. The output combination still applies the shared sigmoid before adding the eight weighted expert outputs in order.

The grouped optimization is disabled when the input scales differ or an adapter is active. The hardware replay covers odd row counts, full and partial acceptance and rollback against this separate projection path.
