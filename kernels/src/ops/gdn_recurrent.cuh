// CUDA recurrent GatedDeltaRule for the 16 x 128 BF16 specialization. Keep the FP32 state in registers
// for the entire sequence. Different blocks own disjoint columns of a head, including the final slot write.
// The reduction trees and rounding points below match the recurrent AOT variant used for decode.
#pragma once

#include <cuda_pipeline.h>

namespace roost_gdn_op::recurrent {

using Bf16 = __nv_bfloat16;
constexpr int kVectors = 82;  // 32 key, 32 query, 16 value, one decay/beta and one pad to a 32-byte boundary
constexpr int kSteps = 4;     // tokens per asynchronous copy
constexpr int kThreads = 128;
constexpr int kColumns = 4;   // state columns per group of 16 lanes
constexpr int kBlocks = kDim / (kThreads / 16 * kColumns);

__device__ __forceinline__ float Norm(const Bf16* ptr) {
  const float a = __bfloat162float(ptr[0]), b = __bfloat162float(ptr[1]);
  const float c = __bfloat162float(ptr[2]), d = __bfloat162float(ptr[3]);
  float sum = __fadd_rn(__fmaf_rn(a, a, __fmul_rn(b, b)), __fmaf_rn(c, c, __fmul_rn(d, d)));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, offset));
  }
  float root;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(__fadd_rn(sum, 1.e-6f)));
  return root;
}

__device__ __forceinline__ float Divide(float x, float y) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
  return result;
}

// One warp per (token, head). The views can be unaligned and have different row strides. Pack by head
// in time order, transposing groups of 16 rows so each lane can load its eight scalars as two float4s.
__global__ void Pack(const Bf16* q, const Bf16* k, const Bf16* v, const float* g, const Bf16* beta,
                     float4* packed, uint32_t n, uint32_t qs, uint32_t ks, uint32_t vs, float scale) {
  const uint32_t t = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
  if (t >= n) {
    return;
  }
  const int h = blockIdx.y, lane = threadIdx.x % 32;
  q += uint64_t{t} * qs + h * kDim;
  k += uint64_t{t} * ks + h * kDim;
  v += uint64_t{t} * vs + h * kDim;
  const float nq = Norm(q + lane * 4);
  const float nk = Norm(k + lane * 4);
  float4* row = packed + (uint64_t{blockIdx.y} * n + t) * kVectors;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = lane + i * 32;
    const int dst = (col % 16) * 4 + (col / 16) % 4 + (col / 64) * 64;
    reinterpret_cast<float*>(row)[dst] = Divide(__bfloat162float(k[col]), nk);
    reinterpret_cast<float*>(row + 32)[dst] = __fmul_rn(Divide(__bfloat162float(q[col]), nq), scale);
    reinterpret_cast<Bf16*>(row + 64)[col] = v[col];
  }
  if (lane == 0) {
    float decay;
    asm("ex2.approx.f32 %0, %1;" : "=f"(decay) : "f"(__fmul_rn(g[t * kHeads + h], 1.4426950408889634f)));
    row[80] = make_float4(decay, __bfloat162float(beta[t * kHeads + h]), 0, 0);
    row[81] = float4{};
  }
}

__device__ __forceinline__ float Dot4(float4 x, const float* a) {
  return __fadd_rn(__fmaf_rn(x.x, a[0], __fmul_rn(x.y, a[1])), __fmaf_rn(x.z, a[2], __fmul_rn(x.w, a[3])));
}

__device__ __forceinline__ float Dot(float4 x, float4 y, const float* a) {
  float sum = __fadd_rn(Dot4(x, a), Dot4(y, a + 4));
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d, 16));
  }
  return sum;
}

__device__ __forceinline__ void Prefetch(float4* dst, const float4* src, int start, int count) {
#pragma unroll
  for (int i = threadIdx.x; i < kSteps * kVectors; i += kThreads) {
    if (start + i / kVectors < count) {
      __pipeline_memcpy_async(dst + i, src + start * kVectors + i, sizeof(float4));
    }
  }
  __pipeline_commit();
}

__global__ void Update(const float4* __restrict__ packed, float* __restrict__ pool, Bf16* __restrict__ output,
                       const int32_t* slots, const int32_t* cu, uint32_t n, int64_t pool_size, bool initial) {
  const int b = blockIdx.x / kBlocks, h = blockIdx.y;
  const int start = cu[b], end = cu[b + 1];
  if (start < 0 || end <= start || end > static_cast<int>(n)) {
    return;
  }
  const int count = end - start;
  const int lane = threadIdx.x % 16;
  const int col = ((blockIdx.x % kBlocks) * (kThreads / 16) + threadIdx.x / 16) * kColumns;
  const int slot = slots[b];
  if (slot >= pool_size) {
    return;
  }
  const bool live = slot >= 0;
  float* state = pool + (live ? slot * kStateElems : 0) + h * kDim * kDim + lane * kDim + col;
  float a[kColumns][8];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[j][i] = initial && live ? state[i * 16 * kDim + j] : 0.0f;
    }
  }

  packed += (uint64_t{blockIdx.y} * n + start) * kVectors;
  output += static_cast<uint64_t>(start) * kRow + h * kDim + col;
  __shared__ float4 stage[2][kSteps * kVectors];
  Prefetch(stage[0], packed, 0, count);
  auto advance = [&](int base, int side, int step) {
    const int t = base + step;
    const float4* row = stage[side] + step * kVectors;
    const float4 k0 = row[lane], k1 = row[lane + 16], q0 = row[lane + 32], q1 = row[lane + 48];
    const float k[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    const float decay = row[80].x, beta = row[80].y;
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const float value = __bfloat162float(reinterpret_cast<const Bf16*>(row + 64)[col + j]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[j][i] = __fmul_rn(a[j][i], decay);
      }
      const float delta = __fmul_rn(beta, __fsub_rn(value, Dot(k0, k1, a[j])));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[j][i] = __fmaf_rn(k[i], delta, a[j][i]);
      }
      const float y = Dot(q0, q1, a[j]);
      if (lane == 0) {
        output[static_cast<uint64_t>(t) * kRow + j] = __float2bfloat16_rn(y);
      }
    }
  };
  // The full stages have no per-token branches. Only a final partial stage needs a bounds check.
  int base = 0;
  for (; base <= count - kSteps; base += kSteps) {
    const int side = (base / kSteps) % 2;
    Prefetch(stage[1 - side], packed, base + kSteps, count);
    __pipeline_wait_prior(1);
    __syncthreads();
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      advance(base, side, step);
    }
    __syncthreads();  // every warp has consumed this stage before the next copy can overwrite it
  }
  if (base < count) {
    __pipeline_wait_prior(0);
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < count - base; ++step) {
      advance(base, (base / kSteps) % 2, step);
    }
  }
  if (live) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        state[i * 16 * kDim + j] = a[j][i];
      }
    }
  }
}

constexpr uint64_t Bytes(uint64_t tokens) { return tokens * kHeads * kVectors * sizeof(float4); }

}  // namespace roost_gdn_op::recurrent

extern "C" RoostStatus roost_gdn_cuda_workspace(RoostContext* ctx, const void* params, RoostWorkspaceSizes* sizes) {
  ROOST_CHECK(roost_gdn_recurrent_workspace(ctx, params, sizes));
  sizes->device_bytes = roost_gdn_op::recurrent::Bytes(static_cast<const RoostGatedDeltaRuleParams*>(params)->tokens);
  return ROOST_STATUS_OK;
}

extern "C" RoostStatus roost_gdn_cuda_run(RoostContext* ctx, const void* params, const RoostWorkspace* ws, void* stream) {
  using namespace roost_gdn_op;
  using namespace roost_gdn_op::recurrent;
  if (ctx == nullptr || params == nullptr) {
    return Fail(ROOST_STATUS_INVALID_ARGUMENT, "GatedDeltaRule: ctx or params is NULL");
  }
  const auto& p = *static_cast<const RoostGatedDeltaRuleParams*>(params);
  ROOST_CHECK(Validate(p, false));
  if (p.batch == 0 || p.tokens == 0) {
    return ROOST_STATUS_OK;
  }
  if (!WorkspaceOk(ws, Bytes(p.tokens))) {
    return Fail(ROOST_STATUS_WORKSPACE_TOO_SMALL, "GatedDeltaRule: missing or undersized CUDA recurrent workspace");
  }
  auto* packed = static_cast<float4*>(ws->device);
  const auto s = static_cast<cudaStream_t>(stream);
  constexpr int warps = kThreads / 32;
  Pack<<<dim3((p.tokens + warps - 1) / warps, kHeads), kThreads, 0, s>>>(
      static_cast<const Bf16*>(p.q.address), static_cast<const Bf16*>(p.k.address), static_cast<const Bf16*>(p.v.address),
      static_cast<const float*>(p.g.address), static_cast<const Bf16*>(p.beta.address), packed, p.tokens,
      Stride(p.q_stride, kRow), Stride(p.k_stride, kRow), Stride(p.v_stride, kRow), Scale(p));
  ROOST_CHECK_CUDA(cudaGetLastError());
  Update<<<dim3(p.batch * kBlocks, kHeads), kThreads, 0, s>>>(
      packed, static_cast<float*>(p.state.address), static_cast<Bf16*>(p.output.address),
      static_cast<const int32_t*>(p.state_slots.address), static_cast<const int32_t*>(p.cu_seqlens.address),
      p.tokens, p.state.length / kStateElems, p.use_initial_state != 0);
  ROOST_CHECK_CUDA(cudaGetLastError());
  return ROOST_STATUS_OK;
}
