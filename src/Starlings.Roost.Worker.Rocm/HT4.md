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
