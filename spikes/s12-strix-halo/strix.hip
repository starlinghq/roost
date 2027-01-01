// Single-APU experiment. Only the contiguous shapes selected in prepare.py are valid.
#include "roost_kernels.h"

#ifndef __gfx1151__
#error This experiment targets gfx1151.
#endif
static_assert(ROOST_ABI_MINOR == 3 && sizeof(RoostDeviceSpan) == 24);
static_assert(sizeof(RoostRmsNormParams) == 104 && sizeof(RoostActAndMulParams) == 72);
static_assert(sizeof(RoostResidualParams) == 88 && sizeof(RoostGemmParams) == 200);

__device__ inline float read_at(const RoostDeviceSpan& x, unsigned i) {
    if (x.dtype == ROOST_DTYPE_F32) return static_cast<const float*>(x.address)[i];
    if (x.dtype == ROOST_DTYPE_F16) return static_cast<const _Float16*>(x.address)[i];
    unsigned bits = unsigned(static_cast<const unsigned short*>(x.address)[i]) << 16;
    return __builtin_bit_cast(float, bits);
}

__device__ inline void write_at(const RoostDeviceSpan& y, unsigned i, float f) {
    if (y.dtype == ROOST_DTYPE_F32) {
        static_cast<float*>(y.address)[i] = f;
    } else if (y.dtype == ROOST_DTYPE_F16) {
        static_cast<_Float16*>(y.address)[i] = _Float16(f);
    } else {
        // Round a finite fp32 value to nearest-even bf16.
        unsigned bits = __builtin_bit_cast(unsigned, f);
        static_cast<unsigned short*>(y.address)[i] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
}

__device__ inline float wave_sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_down(v, i, 32);
    return v;
}

// One 256-thread block per row. Only the eight wave totals cross shared memory.
extern "C" __global__ void RmsNorm(RoostRmsNormParams p) {
    __shared__ float sums[8];
    const unsigned tid = threadIdx.x, row = blockIdx.x * p.dim;
    float ss = 0;
    for (unsigned j = tid; j < p.dim; j += 256) {
        float v = read_at(p.input, row + j);
        ss += v * v;
    }
    ss = wave_sum(ss);
    if ((tid & 31) == 0) sums[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float total = wave_sum(tid < 8 ? sums[tid] : 0.f);
        if (!tid) sums[0] = rsqrtf(total / p.dim + p.eps);
    }
    __syncthreads();
    for (unsigned j = tid; j < p.dim; j += 256)
        write_at(p.output, row + j, read_at(p.input, row + j) * sums[0] * read_at(p.weight, j));
}

extern "C" __global__ void SiluAndMul(RoostActAndMulParams p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.dim) return;
    unsigned j = i + (i / p.dim) * p.dim;
    float gate = read_at(p.input, j);
    write_at(p.output, i, gate / (1.f + expf(-gate)) * read_at(p.input, j + p.dim));
}

extern "C" __global__ void Residual(RoostResidualParams p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.elements) write_at(p.output, i, read_at(p.a, i) + read_at(p.b, i));
}

// One wave per output column for M=1, transposed B, alpha=1, beta=0, no bias.
// Each lane reads one adjacent pair of 16-bit values per iteration.
template<bool bf> __device__ inline float unpack(unsigned pair, int shift) {
    unsigned short x = pair >> shift;
    if constexpr (bf) return __builtin_bit_cast(float, unsigned(x) << 16);
    return float(__builtin_bit_cast(_Float16, x));
}

template<bool bf> __device__ inline void projection(const RoostGemmParams& p) {
    const unsigned n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= p.n) return;
    const unsigned lane = threadIdx.x & 31, pairs = p.k / 2;
    const unsigned* a = static_cast<const unsigned*>(p.a.address);
    const unsigned* b = static_cast<const unsigned*>(p.b.address) + n * pairs;
    float even = 0, odd = 0;
    for (unsigned i = lane; i < pairs; i += 32) {
        unsigned x = a[i], w = b[i];
        even += unpack<bf>(x, 0) * unpack<bf>(w, 0);
        odd += unpack<bf>(x, 16) * unpack<bf>(w, 16);
    }
    float dot = wave_sum(even + odd);
    if (!lane) write_at(p.d, n, dot);
}

extern "C" __global__ void Gemm(RoostGemmParams p) {
    if (p.a.dtype == ROOST_DTYPE_BF16) projection<true>(p);
    else projection<false>(p);
}
