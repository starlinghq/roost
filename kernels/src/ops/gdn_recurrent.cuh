// CUDA recurrent GatedDeltaRule for the 16 x 128 BF16 specialization. Keep the FP32 state in registers
// for the entire sequence. Different blocks own disjoint columns of a head, including the final slot write.
// The reduction trees and rounding points below match the recurrent AOT variant.
#pragma once

#include <cuda_pipeline.h>

namespace roost_gdn_op::recurrent {

using Bf16 = __nv_bfloat16;
// Keep the full workspace reservation. On SM86 the packed rows contain just 32 key,
// 32 query and one decay/beta vector. A dense copy of V can follow them when needed.
constexpr int kReservedVectors = 82;
constexpr bool kSeparateValues = ROOST_SM == 86;
constexpr int kVectors = kSeparateValues ? 65 : kReservedVectors;
// On SM86 four lanes own a column. Each lane holds four of the original 16 partial sums,
// so two reduction levels stay in registers. Other architectures keep the 16-lane layout.
constexpr int kThreads = 128;
constexpr int kLanes = ROOST_SM == 86 ? 4 : 16;
constexpr int kColumns = ROOST_SM == 86 ? 1 : 4;
constexpr int kParts = 16 / kLanes;
static_assert(kParts == 1 || kParts == 4);
constexpr int kRows = kParts * 8;
constexpr int kBlockColumns = kThreads / kLanes * kColumns;
static_assert(kDim == kRows * kLanes && kDim % kBlockColumns == 0);
constexpr int kBlocks = kDim / kBlockColumns;
constexpr int kValueVectors = kBlockColumns / 8;
static_assert(!kSeparateValues || kVectors + kDim / 8 <= kReservedVectors);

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
// in time order. Transpose groups of 16 rows to load eight scalars as two float4s.
__global__ void Pack(const Bf16* q, const Bf16* k, const Bf16* v, const float* g, const Bf16* beta,
                     float4* packed, uint32_t n, uint32_t qs, uint32_t ks, uint32_t vs, float scale,
                     Bf16* staged_values) {
  // Adjacent SM86 blocks read adjacent heads of the same four input rows.
  const uint32_t group = kSeparateValues ? blockIdx.x / kHeads : blockIdx.x;
  const uint32_t t = group * (kThreads / 32) + threadIdx.x / 32;
  if (t >= n) {
    return;
  }
  const int h = kSeparateValues ? blockIdx.x % kHeads : blockIdx.y;
  const int lane = threadIdx.x % 32;
  q += uint64_t{t} * qs + h * kDim;
  k += uint64_t{t} * ks + h * kDim;
  const float nq = Norm(q + lane * 4);
  const float nk = Norm(k + lane * 4);
  float4* row = packed + (static_cast<uint64_t>(h) * n + t) * kVectors;
  if constexpr (kSeparateValues) {
    // Each lane writes a full vector in the order Update consumes it.
    const int c = lane % 16 + (lane / 16) * 64;
    auto key = [&](int i) { return Divide(__bfloat162float(k[c + i * 16]), nk); };
    auto query = [&](int i) { return __fmul_rn(Divide(__bfloat162float(q[c + i * 16]), nq), scale); };
    row[lane] = make_float4(key(0), key(1), key(2), key(3));
    row[lane + 32] = make_float4(query(0), query(1), query(2), query(3));
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = lane + i * 32;
      const int dst = (col % 16) * 4 + (col / 16) % 4 + (col / 64) * 64;
      reinterpret_cast<float*>(row)[dst] = Divide(__bfloat162float(k[col]), nk);
      reinterpret_cast<float*>(row + 32)[dst] = __fmul_rn(Divide(__bfloat162float(q[col]), nq), scale);
    }
  }
  if (!kSeparateValues || staged_values != nullptr) {
    v += uint64_t{t} * vs + h * kDim;
    auto* dst = kSeparateValues ? staged_values + uint64_t{t} * kRow + h * kDim : reinterpret_cast<Bf16*>(row + 64);
#pragma unroll
    for (int i = lane; i < kDim; i += 32) {
      dst[i] = v[i];
    }
  }
  if (lane == 0) {
    float decay;
    asm("ex2.approx.f32 %0, %1;" : "=f"(decay) : "f"(__fmul_rn(g[t * kHeads + h], 1.4426950408889634f)));
    row[kSeparateValues ? 64 : 80] = make_float4(decay, __bfloat162float(beta[t * kHeads + h]), 0, 0);
    if constexpr (!kSeparateValues) row[81] = float4{};
  }
}

__device__ __forceinline__ float Dot4(float4 x, const float* a) {
  return __fadd_rn(__fmaf_rn(x.x, a[0], __fmul_rn(x.y, a[1])), __fmaf_rn(x.z, a[2], __fmul_rn(x.w, a[3])));
}

// Part p in lane l owns rows l + p * kLanes + 16 * i for i in [0, 8).
// The same mapping indexes the persistent FP32 state and the transposed packed vectors.
__device__ __forceinline__ int StateRow(int i) {
  return (i / 8) * kLanes + (i % 8) * 16;
}

struct Part {
  float4 lo, hi;
};

__device__ __forceinline__ float Dot(const Part* x, const float* a) {
  float sum[kParts];
#pragma unroll
  for (int p = 0; p < kParts; ++p) {
    sum[p] = __fadd_rn(Dot4(x[p].lo, a + 8 * p), Dot4(x[p].hi, a + 8 * p + 4));
  }
  // Match XOR offsets 8 and 4 locally on SM86. The order matters for FP32 rounding.
  if constexpr (kParts == 4) {
    sum[0] = __fadd_rn(__fadd_rn(sum[0], sum[2]), __fadd_rn(sum[1], sum[3]));
  }
#pragma unroll
  for (int d = kLanes / 2; d > 0; d >>= 1) {
    sum[0] = __fadd_rn(sum[0], __shfl_xor_sync(0xffffffffu, sum[0], d, kLanes));
  }
  return sum[0];
}

template <int kSteps>
__device__ __forceinline__ void Prefetch(float4* dst, const float4* src, int start, int count,
                                         const float4* values, uint32_t value_stride) {
  if constexpr (kSeparateValues) {
    // Copy only this block's 32 BF16 columns per token into the end of the same stage.
    static_assert(kSteps * kValueVectors <= kThreads);
    const int t = threadIdx.x / kValueVectors;
    if (t < kSteps && start + t < count) {
      const auto* v = values + static_cast<uint64_t>(start + t) * value_stride + threadIdx.x % kValueVectors;
      __pipeline_memcpy_async(dst + kSteps * kVectors + threadIdx.x, v, sizeof(float4));
    }
  }
  // A full stage needs no per-vector bounds check. Commit one group even for an empty tail.
  if (ROOST_SM == 86 && start <= count - kSteps) {
#pragma unroll
    for (int i = threadIdx.x; i < kSteps * kVectors; i += kThreads) {
      __pipeline_memcpy_async(dst + i, src + start * kVectors + i, sizeof(float4));
    }
    __pipeline_commit();
    return;
  }
#pragma unroll
  for (int i = threadIdx.x; i < kSteps * kVectors; i += kThreads) {
    if (start + i / kVectors < count) {
      __pipeline_memcpy_async(dst + i, src + start * kVectors + i, sizeof(float4));
    }
  }
  __pipeline_commit();
}

// On SM86 both staging depths use at most two resident blocks per SM. Allow enough
// registers for the unrolled updates without spilling the FP32 state.
template <int kSteps>
__global__ void
#if ROOST_SM == 86
__maxnreg__(184)
#endif
Update(const float4* __restrict__ packed, float* __restrict__ pool, Bf16* __restrict__ output,
       const int32_t* slots, const int32_t* cu, uint32_t n, int64_t pool_size, bool initial,
       const float4* values, uint32_t value_stride) {
  const int b = blockIdx.x / kBlocks, h = blockIdx.y;
  const int start = cu[b], end = cu[b + 1];
  if (start < 0 || end <= start || end > static_cast<int>(n)) {
    return;
  }
  const int count = end - start;
  const int lane = threadIdx.x % kLanes;
  const int col = (blockIdx.x % kBlocks) * kBlockColumns + (threadIdx.x / kLanes) * kColumns;
  const int slot = slots[b];
  if (slot >= pool_size) {
    return;
  }
  const bool live = slot >= 0;
  float* state = pool + (live ? slot * kStateElems : 0) + h * kDim * kDim + lane * kDim + col;
  float a[kColumns][kRows];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      a[j][i] = initial && live ? state[StateRow(i) * kDim + j] : 0.0f;
    }
  }

  packed += (uint64_t{blockIdx.y} * n + start) * kVectors;
  output += static_cast<uint64_t>(start) * kRow + h * kDim + col;
  if constexpr (kSeparateValues) {
    values += static_cast<uint64_t>(start) * value_stride + h * (kDim / 8) + blockIdx.x % kBlocks * kValueVectors;
  }
  __shared__ float4 stage[2][kSteps * (kVectors + (kSeparateValues ? kValueVectors : 0))];
  static_assert(sizeof(stage) <= 48 * 1024);
  Prefetch<kSteps>(stage[0], packed, 0, count, values, value_stride);
  auto advance = [&](int base, int side, int step) {
    const int t = base + step;
    const float4* row = stage[side] + step * kVectors;
    Part key[kParts], query[kParts];
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      const int i = lane + p * kLanes;
      key[p] = {row[i], row[i + 16]};
      query[p] = {row[i + 32], row[i + 48]};
    }
    const float4 gates = row[kSeparateValues ? 64 : 80];
    const float decay = gates.x, beta = gates.y;
    const auto* v = kSeparateValues
                        ? reinterpret_cast<const Bf16*>(stage[side] + kSteps * kVectors) + step * kBlockColumns + col % kBlockColumns
                        : reinterpret_cast<const Bf16*>(row + 64) + col;
    float y[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const float value = __bfloat162float(v[j]);
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        a[j][i] = __fmul_rn(a[j][i], decay);
      }
      const float delta = __fmul_rn(beta, __fsub_rn(value, Dot(key, a[j])));
#pragma unroll
      for (int p = 0; p < kParts; ++p) {
        const auto [lo, hi] = key[p];
        const float k[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a[j][8 * p + i] = __fmaf_rn(k[i], delta, a[j][8 * p + i]);
        }
      }
      y[j] = Dot(query, a[j]);
    }
    if (lane == 0) {
      Bf16* out = output + static_cast<uint64_t>(t) * kRow;
#pragma unroll
      for (int j = 0; j < kColumns; ++j) out[j] = __float2bfloat16_rn(y[j]);
    }
  };
  // The full stages have no per-token branches. Only a final partial stage needs a bounds check.
  int base = 0;
  for (; base <= count - kSteps; base += kSteps) {
    const int side = (base / kSteps) % 2;
    if constexpr (ROOST_SM == 86) {
      // Only the current copy is outstanding. One barrier makes its rows visible to all
      // warps and finishes all reads of the opposite stage before we reuse that storage.
      __pipeline_wait_prior(0);
      __syncthreads();
      Prefetch<kSteps>(stage[1 - side], packed, base + kSteps, count, values, value_stride);
    } else {
      Prefetch<kSteps>(stage[1 - side], packed, base + kSteps, count, values, value_stride);
      __pipeline_wait_prior(1);
      __syncthreads();
    }
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      advance(base, side, step);
    }
    if constexpr (ROOST_SM != 86) {
      __syncthreads();  // the next iteration starts with a copy into this stage
    }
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
      for (int i = 0; i < kRows; ++i) {
        state[StateRow(i) * kDim + j] = a[j][i];
      }
    }
  }
}

template <int kSteps>
void LaunchUpdate(const RoostGatedDeltaRuleParams& p, const float4* packed, const Bf16* values,
                  uint32_t value_stride, cudaStream_t s) {
  Update<kSteps><<<dim3(p.batch * kBlocks, kHeads), kThreads, 0, s>>>(
      packed, static_cast<float*>(p.state.address), static_cast<Bf16*>(p.output.address),
      static_cast<const int32_t*>(p.state_slots.address), static_cast<const int32_t*>(p.cu_seqlens.address),
      p.tokens, p.state.length / kStateElems, p.use_initial_state != 0,
      reinterpret_cast<const float4*>(values), value_stride / 8);
}

// One warp for eight adjacent columns. A pair of lanes handles each row, keeping the FP32 pool
// transfers aligned and the reduction order identical to the prefill kernel. Only for a single
// token with disjoint output. The general Pack/Update pair also supports aliased input views.
__device__ __forceinline__ float DecodeDot(const float* x, const float* state) {
  const float4 lo = {x[0], x[1], x[2], x[3]};
  const float4 hi = {x[4], x[5], x[6], x[7]};
  float sum = __fadd_rn(Dot4(lo, state), Dot4(hi, state + 4));
#pragma unroll
  for (int d = 16; d > 1; d >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
  }
  return sum;
}

__global__ void Decode(const Bf16* q, const Bf16* k, const Bf16* v, const float* g, const Bf16* beta,
                       float4* pool, Bf16* output, const int32_t* slots, const int32_t* cu, int64_t pool_size,
                       bool initial, float scale) {
  const int h = blockIdx.y, lane = threadIdx.x;
  const int col = blockIdx.x * 8 + (lane % 2) * 4;
  const int slot = slots[0];
  if (cu[0] != 0 || cu[1] != 1 || slot >= pool_size) {
    return;
  }
  const int offset = (h * kDim * kDim + (lane / 2) * kDim + col) / 4;
  float4* state = pool + (slot >= 0 ? slot * (kStateElems / 4) : 0) + offset;
  float4 values[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] = initial && slot >= 0 ? state[i * 16 * kDim / 4] : float4{};
  }
  q += h * kDim;
  k += h * kDim;
  const float nq = Norm(q + lane * 4), nk = Norm(k + lane * 4);
  float decay;
  asm("ex2.approx.f32 %0, %1;" : "=f"(decay) : "f"(__fmul_rn(g[h], 1.4426950408889634f)));

  float query[8], key[8], a[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = lane / 2 + i * 16;
    key[i] = Divide(__bfloat162float(k[row]), nk);
    query[i] = __fmul_rn(Divide(__bfloat162float(q[row]), nq), scale);
    a[0][i] = __fmul_rn(values[i].x, decay);
    a[1][i] = __fmul_rn(values[i].y, decay);
    a[2][i] = __fmul_rn(values[i].z, decay);
    a[3][i] = __fmul_rn(values[i].w, decay);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float value = __bfloat162float(v[h * kDim + col + j]);
    const float delta = __fmul_rn(__bfloat162float(beta[h]), __fsub_rn(value, DecodeDot(key, a[j])));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[j][i] = __fmaf_rn(key[i], delta, a[j][i]);
    }
    const float y = DecodeDot(query, a[j]);
    if (lane < 2) {
      output[h * kDim + col + j] = __float2bfloat16_rn(y);
    }
  }
  if (slot >= 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      state[i * 16 * kDim / 4] = make_float4(a[0][i], a[1][i], a[2][i], a[3][i]);
    }
  }
}

// A warp can write before another block reads its query, key or gates. Keep the two-pass path
// when output overlaps any of these inputs. Check the first row alone for a one-token call.
bool CanDecode(const RoostGatedDeltaRuleParams& p) {
  if (p.batch != 1 || p.tokens != 1) {
    return false;
  }
  const auto dst = reinterpret_cast<uintptr_t>(p.output.address);
  auto separate = [dst](const void* input, uint64_t bytes) {
    const auto src = reinterpret_cast<uintptr_t>(input);
    return src < dst ? dst - src >= bytes : src - dst >= kRow * sizeof(Bf16);
  };
  return separate(p.q.address, kRow * sizeof(Bf16)) && separate(p.k.address, kRow * sizeof(Bf16)) &&
         separate(p.v.address, kRow * sizeof(Bf16)) && separate(p.g.address, kHeads * sizeof(float)) &&
         separate(p.beta.address, kHeads * sizeof(Bf16)) && separate(p.state_slots.address, sizeof(int32_t)) &&
         separate(p.cu_seqlens.address, 2 * sizeof(int32_t));
}

// Update can write output rows or state slots before another block reads its values.
// Stage V if any such write can overlap the input or a row lacks float4 alignment.
bool CanReadValues(const RoostGatedDeltaRuleParams& p, uint32_t stride) {
  const auto src = reinterpret_cast<uintptr_t>(p.v.address);
  if (src % alignof(float4) != 0 || stride % 8 != 0) {
    return false;
  }
  const uint64_t elements = (uint64_t{p.tokens} - 1) * stride + kRow;
  auto separate = [src, elements](const void* output, uint64_t count, uint64_t width) {
    const auto dst = reinterpret_cast<uintptr_t>(output);
    return src < dst ? (dst - src) / sizeof(Bf16) >= elements : (src - dst) / width >= count;
  };
  return separate(p.output.address, uint64_t{p.tokens} * kRow, sizeof(Bf16)) &&
         separate(p.state.address, p.state.length, sizeof(float));
}

constexpr uint64_t Bytes(uint64_t tokens) { return tokens * kHeads * kReservedVectors * sizeof(float4); }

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
  if (CanDecode(p)) {
    Decode<<<dim3(kDim / 8, kHeads), 32, 0, s>>>(
        static_cast<const Bf16*>(p.q.address), static_cast<const Bf16*>(p.k.address), static_cast<const Bf16*>(p.v.address),
        static_cast<const float*>(p.g.address), static_cast<const Bf16*>(p.beta.address), static_cast<float4*>(p.state.address),
        static_cast<Bf16*>(p.output.address), static_cast<const int32_t*>(p.state_slots.address),
        static_cast<const int32_t*>(p.cu_seqlens.address), p.state.length / kStateElems, p.use_initial_state != 0, Scale(p));
    ROOST_CHECK_CUDA(cudaGetLastError());
    return ROOST_STATUS_OK;
  }
  constexpr int warps = kThreads / 32;
  const uint32_t groups = (p.tokens + warps - 1) / warps;
  const dim3 grid = kSeparateValues ? dim3(groups * kHeads) : dim3(groups, kHeads);
  const auto* v = static_cast<const Bf16*>(p.v.address);
  const uint32_t vs = Stride(p.v_stride, kRow);
  Bf16* staged = nullptr;
  if (kSeparateValues && !CanReadValues(p, vs)) {
    staged = reinterpret_cast<Bf16*>(packed + uint64_t{p.tokens} * kHeads * kVectors);
  }
  Pack<<<grid, kThreads, 0, s>>>(
      static_cast<const Bf16*>(p.q.address), static_cast<const Bf16*>(p.k.address), v,
      static_cast<const float*>(p.g.address), static_cast<const Bf16*>(p.beta.address), packed, p.tokens,
      Stride(p.q_stride, kRow), Stride(p.k_stride, kRow), vs, Scale(p), staged);
  ROOST_CHECK_CUDA(cudaGetLastError());
  if constexpr (kSeparateValues) {
    const auto* values = staged ? staged : v;
    const uint32_t stride = staged ? kRow : vs;
    if (p.tokens < 512) {
      LaunchUpdate<16>(p, packed, values, stride, s);
    } else {
      LaunchUpdate<20>(p, packed, values, stride, s);
    }
  } else {
    LaunchUpdate<4>(p, packed, nullptr, 0, s);
  }
  ROOST_CHECK_CUDA(cudaGetLastError());
  return ROOST_STATUS_OK;
}
