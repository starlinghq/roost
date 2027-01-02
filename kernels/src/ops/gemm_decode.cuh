// Single-row BF16 projections for Qwen3.5 on SM86. The plan selects a reduction order. A wider
// shape bucket always stays on its pinned cuBLASLt algorithm, even for calls with one live row.
#pragma once

#if ROOST_SM == 86
namespace roost_gemm::decode {

using Bf16 = __nv_bfloat16;

template <int Lanes>
__device__ __forceinline__ float Reduce(float sum) {
#pragma unroll
  for (int delta = Lanes / 2; delta > 0; delta >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, delta, Lanes));
  }
  return sum;
}

// Each group accumulates a weight row in FP32, striding through K in lane order.
template <int K, int Lanes>
__global__ void Projection(const Bf16* weight, const Bf16* input, Bf16* output) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = tid / Lanes, lane = tid % Lanes;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < K; i += Lanes) {
    sum = __fmaf_rn(__bfloat162float(weight[row * K + i + lane]), __bfloat162float(input[i + lane]), sum);
  }
  sum = Reduce<Lanes>(sum);
  if (lane == 0) {
    output[row] = __float2bfloat16_rn(sum);
  }
}

// For the two narrow gates the pinned order instead gives each lane a contiguous range.
// Use aligned vector loads while retaining all 32 rounding points before the warp reduction.
__global__ void Gate(const Bf16* weight, const Bf16* input, Bf16* output) {
  const int row = blockIdx.x, first = threadIdx.x * 32;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    alignas(16) Bf16 a[8], b[8];
    *reinterpret_cast<uint4*>(a) = *reinterpret_cast<const uint4*>(weight + row * 1024 + first + i);
    *reinterpret_cast<uint4*>(b) = *reinterpret_cast<const uint4*>(input + first + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sum = __fmaf_rn(__bfloat162float(a[j]), __bfloat162float(b[j]), sum);
    }
  }
  sum = Reduce<32>(sum);
  if (threadIdx.x == 0) {
    output[row] = __float2bfloat16_rn(sum);
  }
}

// A warp computes 16 output rows with K=1024. Double-buffer 64 columns of weights and
// replicate the same input vector across the eight MMA columns. Only column zero is stored.
__global__ void WideProjection(const uint32_t* weight, const uint32_t* input, Bf16* output) {
  constexpr int kPairs = 1024 / 2;
  constexpr int kTile = 64 / 2;
  // Pad by one 16-byte vector to shift successive rows to different shared memory banks.
  __shared__ uint32_t stage[2][16][kTile + 4];
  const int first = blockIdx.x * 16;
  const int lane = threadIdx.x % 32;
  weight += first * kPairs;
  auto load = [&](int side, int start) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = lane + j * 32;
      const int row = idx / 8, col = (idx % 8) * 4;
      const uint32_t dst = __cvta_generic_to_shared(stage[side][row] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(weight + row * kPairs + start + col) : "memory");
    }
    asm volatile("cp.async.commit_group;");
  };

  float acc[4] = {};
  load(0, 0);
#pragma unroll 1
  for (int i = 0; i < kPairs; i += kTile) {
    const int side = (i / kTile) % 2;
    if (i + kTile < kPairs) {
      load(1 - side, i + kTile);
    } else {
      asm volatile("cp.async.commit_group;");  // empty lookahead for the final wait
    }
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
#pragma unroll
    for (int j = 0; j < kTile; j += 8) {
      const uint32_t addr = __cvta_generic_to_shared(stage[side][lane % 16] + j + (lane / 16) * 4);
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
      const int x = i + j + lane % 4;
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(input[x]), "r"(input[x + 4]));
    }
    __syncwarp();
  }
  if (lane % 4 == 0) {
    output[first + lane / 4] = __float2bfloat16_rn(acc[0]);
    output[first + lane / 4 + 8] = __float2bfloat16_rn(acc[2]);
  }
}

bool Launch(const Mm& mm, const PlanRecord& rec, cudaStream_t stream) {
  if (mm.m != 1 || rec.bucket_m != 1 || mm.in_dtype != ROOST_DTYPE_BF16 || !mm.transpose_b ||
      mm.ldb != mm.k || mm.alpha != 1.0f || rec.split_k != 1) {
    return false;
  }
  // These option numbers are specific to the manifest's cuBLASLt 13.8.0. Algorithm 13
  // with the same tile, stages and split count can still change its FP32 reduction order.
  // For example, option 74 gives each lane contiguous values and 75 uses a 32-lane stride.
  uint32_t option = 0;
  size_t written = 0;
  if (cublasLtGetVersion() != 130800 ||
      cublasLtMatmulAlgoConfigGetAttribute(&rec.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &option,
                                            sizeof(option), &written) != CUBLAS_STATUS_SUCCESS ||
      written != sizeof(option)) {
    return false;
  }
  auto* output = static_cast<Bf16*>(mm.d);
  if (rec.algo_id == 21 && rec.tile_id == 5 && rec.stages_id == 19 && option == 0 &&
      mm.k == 1024 && (mm.n == 7168 || mm.n == 6144)) {
    WideProjection<<<mm.n / 16, 32, 0, stream>>>(static_cast<const uint32_t*>(mm.b),
                                                 static_cast<const uint32_t*>(mm.a), output);
    return true;
  }
  if (rec.algo_id != 13 || rec.tile_id != 0 || rec.stages_id != 0) {
    return false;
  }
  auto* weight = static_cast<const Bf16*>(mm.b);
  auto* input = static_cast<const Bf16*>(mm.a);
  if (mm.n == 16 && mm.k == 1024 && option == 74) {
    Gate<<<16, 32, 0, stream>>>(weight, input, output);
  } else if (mm.n == 512 && mm.k == 1024 && option == 75) {
    Projection<1024, 32><<<128, 128, 0, stream>>>(weight, input, output);
  } else if (mm.n == 2048 && mm.k == 1024 && option == 81) {
    Projection<1024, 16><<<256, 128, 0, stream>>>(weight, input, output);
  } else if (mm.n == 1024 && mm.k == 2048 && option == 75) {
    Projection<2048, 32><<<256, 128, 0, stream>>>(weight, input, output);
  } else if (mm.n == 1024 && mm.k == 3584 && option == 75) {
    Projection<3584, 32><<<256, 128, 0, stream>>>(weight, input, output);
  } else {
    return false;
  }
  return true;
}

}  // namespace roost_gemm::decode
#endif
