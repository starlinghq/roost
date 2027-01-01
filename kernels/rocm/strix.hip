// Strix Halo, gfx1151. HIPRTC provides the device intrinsics and runtime types.
#ifndef __gfx1151__
#error Compile this module for gfx1151.
#endif
// Explicit width 32 on every shuffle partitions a wave into 32-lane groups.

using Index = unsigned long long;

// Matches the private launch packet in HipSession. Dtypes use the C3 numeric values.
struct LoraParams {
    const void* input;
    const void* weights;
    const int* indices;
    void* output;
    unsigned width, rank, adapters, dtype;
    float scale;
};
static_assert(sizeof(LoraParams) == 56);

template<unsigned T>
__device__ inline float load_value(const void* ptr, Index i) {
    if constexpr (T == 1) return static_cast<const float*>(ptr)[i];
    if constexpr (T == 2) return static_cast<const _Float16*>(ptr)[i];
    unsigned bits = unsigned(static_cast<const unsigned short*>(ptr)[i]) << 16;
    return __builtin_bit_cast(float, bits);
}

template<unsigned T>
__device__ inline void store_value(void* ptr, Index i, float value) {
    if constexpr (T == 1) {
        static_cast<float*>(ptr)[i] = value;
    } else if constexpr (T == 2) {
        static_cast<_Float16*>(ptr)[i] = _Float16(value);
    } else {
        unsigned b = __builtin_bit_cast(unsigned, value);
        unsigned rounded = (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
        static_cast<unsigned short*>(ptr)[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : rounded;
    }
}

__device__ inline float wave_sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_down(v, i, 32);
    return v;
}

// Parallelize a low-rank A projection over the full K dimension. Only eight fp32
// sums per workgroup cross wave boundaries. Each block owns one (row, rank) pair.
template<unsigned T>
__device__ inline void shrink(LoraParams p, float* sums) {
    unsigned lane = threadIdx.x, r = blockIdx.x;
    Index row = blockIdx.y;
    int adapter = p.indices[row];
    if (unsigned(adapter) >= p.adapters) {
        if (!lane) store_value<T>(p.output, row * p.rank + r, 0.f);
        return;
    }
    Index base = (Index(adapter) * p.rank + r) * p.width;
    float sum = 0.f;
    for (unsigned j = lane; j < p.width; j += 256) {
        sum = fmaf(load_value<T>(p.input, row * p.width + j), load_value<T>(p.weights, base + j), sum);
    }
    sum = wave_sum(sum);
    if ((lane & 31) == 0) sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = wave_sum(lane < 8 ? sums[lane] : 0.f);
        if (!lane) store_value<T>(p.output, row * p.rank + r, sum * p.scale);
    }
}

// One thread per output column. Preserve unadapted rows without touching the result.
template<unsigned T>
__device__ inline void expand(LoraParams p) {
    Index row = blockIdx.y;
    unsigned col = blockIdx.x * 256 + threadIdx.x;
    int adapter = p.indices[row];
    if (col >= p.width || unsigned(adapter) >= p.adapters) return;
    Index base = (Index(adapter) * p.width + col) * p.rank;
    float sum = 0.f;
    for (unsigned j = 0; j < p.rank; ++j) {
        sum = fmaf(load_value<T>(p.input, row * p.rank + j), load_value<T>(p.weights, base + j), sum);
    }
    Index i = row * p.width + col;
    store_value<T>(p.output, i, load_value<T>(p.output, i) + sum);
}

extern "C" __global__ void lora_shrink(LoraParams p) {
    __shared__ float sums[8];
    if (p.dtype == 1) shrink<1>(p, sums);
    else if (p.dtype == 2) shrink<2>(p, sums);
    else shrink<3>(p, sums);
}

extern "C" __global__ void lora_expand(LoraParams p) {
    if (p.dtype == 1) expand<1>(p);
    else if (p.dtype == 2) expand<2>(p);
    else expand<3>(p);
}
