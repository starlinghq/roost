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

// HGN1 HT4, codec 0x1308. Each band of 128 output channels comprises eight
// 16-row tiles per input tile. The two transforms are normalized H128.
// Store both words belonging to a row together. Serial and WMMA
// readers map their logical word number back to this device layout.
__device__ inline unsigned packed_lane(unsigned i) {
    return (i & ~31u) + (i & 15)*2 + ((i >> 4) & 1);
}

extern "C" __global__ void pair_weights(unsigned* words) {
    unsigned i = blockDim.x*blockIdx.x + threadIdx.x;
    unsigned lane = i & 31;
    words[i] = __shfl(words[i], lane/2 + (lane%2)*16, 32);
}

struct Ht4Params {
    const float* input;
    const unsigned* packed;
    const _Float16* left;
    const _Float16* right;
    const int* experts;
    float* rotated;
    float* partial;
    float* output;
    unsigned k, n, splits, gate_up, count, active;
    const unsigned* groups;
    unsigned rows, bands;
};
static_assert(sizeof(Ht4Params) == 104);

__device__ inline void butterfly(float& lo, float& hi) {
    float x = lo;
    lo = x + hi;
    hi = x - hi;
}

__device__ inline void hadamard(float (&a)[4]) {
    // Each lane owns the same column of four consecutive groups of 32.
    #pragma unroll
    for (unsigned bit = 1; bit < 32; bit *= 2) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            float other = __shfl_xor(a[j], bit, 32);
            a[j] = other + ((threadIdx.x & bit) ? -a[j] : a[j]);
        }
    }
    butterfly(a[0], a[1]);
    butterfly(a[2], a[3]);
    butterfly(a[0], a[2]);
    butterfly(a[1], a[3]);
}

extern "C" __global__ void ht4_input(Ht4Params p) {
    unsigned lane = threadIdx.x & 31;
    unsigned i = (blockIdx.x * 8 + threadIdx.x / 32) * 128 + lane;
    if (i >= p.k) return;
    unsigned row = blockIdx.y;
    unsigned e = p.experts && !p.gate_up ? unsigned(p.experts[row]) : 0;
    if (e >= p.count) return;
    float a[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = i + 32*j;
        a[j] = p.input[Index(row)*p.k + col] * float(p.left[Index(e)*p.k + col]);
    }
    hadamard(a);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        p.rotated[Index(row)*p.k + i + 32*j] = a[j] * 0.08838834764831844f;
}

__device__ inline float pk16(unsigned state) {
    // Replicate the low state halfword, multiplying by both factors at once.
    // 0x6400 is half(1024). Its next 1020 encodings are consecutive integers,
    // so the byte sum is an exact half operand with no numeric conversion.
    constexpr unsigned factors = 0xb27b8d27u;
    unsigned w;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(w) : "v"(state), "s"(factors));
    unsigned x = __builtin_amdgcn_sad_u8(w, 0u, 0x6400u);
    _Float16 h = __builtin_bit_cast(_Float16, static_cast<unsigned short>(x));
    return float(__builtin_fmaf16(h, (_Float16)0.00676727294921875f, (_Float16)-10.3828125f));
}

// Hardware conformance probe for all 16-bit decoder states.
extern "C" __global__ void ht4_codebook(float* table) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) table[i] = pk16(i);
}

// One workgroup reads 128 consecutive output rows. Each 32-lane group loads
// a 128-byte tile and shares the preceding 12 bits by shuffle, including wraparound.
using F4 = float __attribute__((ext_vector_type(4)));
__device__ inline F4 read4(const float* ptr) { return *reinterpret_cast<const F4*>(ptr); }

template<bool Gate>
__device__ inline void ht4_part(Ht4Params p) {
    const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const unsigned expert = p.experts ? unsigned(p.experts[blockIdx.z]) : 0;
    if (expert >= p.count) return;
    const unsigned band = blockIdx.x, tiles = p.k / 16;
    const unsigned row = Gate ? band % 4 : band;
    const unsigned pitch = Gate ? 16 : 8;
    const unsigned within = wave + (Gate && band >= 4 ? 8 : 0);
    const unsigned* weights = p.packed + Index(expert)*p.n*(p.k / 8)
                            + Index(row)*pitch*(p.bands ? 1 : tiles)*32 + within*32 + packed_lane(lane);
    const float* input = p.rotated + (Gate ? Index(blockIdx.z/p.active)*p.k : Index(blockIdx.z)*p.k) + (lane >= 16 ? 8 : 0);
    float acc0 = 0, acc1 = 0;
    unsigned iters = (tiles + p.splits-1 - blockIdx.y) / p.splits;
    #pragma unroll 2
    for (unsigned k=0; k<iters; ++k) {
        unsigned t = blockIdx.y + k*p.splits;
        // An ungrouped projection consumes each word once. Grouped prompt
        // launches can revisit the same expert in other route bundles.
        const unsigned* src = weights + Index(t)*(p.bands ? p.bands*8 : pitch)*32;
        unsigned word = p.groups ? *src : __builtin_nontemporal_load(src);
        unsigned previous = __shfl(word, (lane + 31) & 31, 32);
        Index stream = (Index(previous) << 32) | word;
        #pragma unroll
        for (unsigned u = 0; u < 8; u += 4) {
            F4 x = read4(input + t*16 + u);
            #pragma unroll
            for (unsigned j = 0; j < 4; j += 2) {
                unsigned a = unsigned(stream >> (28 - 4*(u+j)));
                unsigned b = unsigned(stream >> (24 - 4*(u+j)));
                acc0 = fmaf(pk16(a), x[j], acc0);
                acc1 = fmaf(pk16(b), x[j+1], acc1);
            }
        }
    }
    float dot = acc0 + acc1;
    dot += __shfl_xor(dot, 16, 32);
    if (lane < 16) {
        Index offset = (Index(blockIdx.z)*p.splits + blockIdx.y)*p.n;
        p.partial[offset + band*128 + wave*16 + lane] = dot;
    }
}

extern "C" __global__ void ht4_dot(Ht4Params p) {
    if (p.gate_up) ht4_part<true>(p);
    else ht4_part<false>(p);
}

// Each of 128 threads owns a complete output row. Both halves of a
// 16-column input tile now share one load. At lane zero the predecessor
// comes from the opposite half of the same circular trellis. Preserve
// the four FMA chains and the serial order of the final three additions.
using WordPair = unsigned __attribute__((ext_vector_type(2)));

template<unsigned Rows>
__device__ inline void pair_dot(Ht4Params p, const unsigned* band, unsigned stride,
                                unsigned step, unsigned iters, const unsigned (&input)[Rows],
                                const unsigned (&output)[Rows]) {
    unsigned lane = threadIdx.x & 15;
    float even[2][Rows] = {}, odd[2][Rows] = {};
    #pragma unroll 1
    for (unsigned k=0; k<iters; ++k) {
        unsigned t = blockIdx.y + k*step;
        auto src = reinterpret_cast<const WordPair*>(band + t*stride);
        auto v = __builtin_nontemporal_load(src);
        #pragma unroll
        for (unsigned h=0; h<2; ++h) {
            unsigned word = v[h];
            unsigned previous = __shfl(lane == 15 ? v[1-h] : word, (lane+15)&15, 16);
            Index stream = (Index(previous)<<32) | word;
            #pragma unroll
            for (unsigned u=0; u<8; u+=4) {
                float a = pk16(unsigned(stream >> (28-4*u)));
                float b = pk16(unsigned(stream >> (24-4*u)));
                float c = pk16(unsigned(stream >> (20-4*u)));
                float d = pk16(unsigned(stream >> (16-4*u)));
                #pragma unroll
                for (unsigned r=0; r<Rows; ++r) {
                    F4 x = read4(p.rotated + input[r] + 16*t + h*8 + u);
                    even[h][r] = fmaf(a, x[0], even[h][r]);
                    odd[h][r] = fmaf(b, x[1], odd[h][r]);
                    even[h][r] = fmaf(c, x[2], even[h][r]);
                    odd[h][r] = fmaf(d, x[3], odd[h][r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        if (output[r] == ~0u) continue;
        Index off = (Index(output[r])*p.splits + blockIdx.y)*p.n;
        p.partial[off + blockIdx.x*128 + threadIdx.x] =
            (even[0][r]+odd[0][r]) + (even[1][r]+odd[1][r]);
    }
}

template<unsigned Rows, bool Joined = false, bool Tail = false>
__device__ inline void pair_window(Ht4Params p, unsigned first = 0) {
    unsigned tiles = p.k/16;
    const unsigned* band = p.packed + Index(blockIdx.x-first)*(p.bands ? 1 : tiles)*256 + threadIdx.x*2;
    unsigned step = Joined ? 8 : p.splits;
    unsigned iters = Joined ? 16 : (tiles + step-1-blockIdx.y)/step;
    unsigned input[Rows], output[Rows];
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        unsigned row = blockIdx.z*Rows+r;
        bool pad = Tail && row >= p.rows;
        input[r] = (pad ? p.rows-1 : row)*p.k;
        output[r] = pad ? ~0u : row;
    }
    pair_dot(p, band, (p.bands ? p.bands : 1)*256, step, iters, input, output);
}

extern "C" __global__ void ht4_dense2(Ht4Params p) { pair_window<2>(p); }
extern "C" __global__ void ht4_dense3(Ht4Params p) { pair_window<3>(p); }
extern "C" __global__ void ht4_dense4(Ht4Params p) { pair_window<4>(p); }
extern "C" __global__ void ht4_dense5(Ht4Params p) { pair_window<5>(p); }
extern "C" __global__ void ht4_dense6(Ht4Params p) { pair_window<6>(p); }
extern "C" __global__ void ht4_dense7(Ht4Params p) { pair_window<7>(p); }
extern "C" __global__ void ht4_dense8(Ht4Params p) { pair_window<8>(p); }
extern "C" __global__ void ht4_dense9(Ht4Params p) { pair_window<9>(p); }
extern "C" __global__ void ht4_dense10(Ht4Params p) { pair_window<10>(p); }
extern "C" __global__ void ht4_prompt(Ht4Params p) { pair_window<4,false,true>(p); }

// Reuse a packed expert tile for matching routes across a four-token window.
// The wide planner emits up to four one-based route IDs instead of a
// 32-bit lane mask. For 8 to 128
// rows the two low bits encode the size modulo four. The leading
// route is implicit and the next three use ten bits apiece.
__device__ inline bool wide_plan(Ht4Params p) {
    return p.rows >= 5 && p.rows <= 7;
}

__device__ inline unsigned bundle_size(Ht4Params p, unsigned mask) {
    if (p.rows >= 8 && p.rows <= 128) return ((mask - 1) & 3) + 1;
    if (!wide_plan(p)) return __builtin_popcount(mask);
    return mask < 256 ? 1 : mask < 65536 ? 2 : 4;
}

template<bool Gate, unsigned Rows>
__device__ inline bool route_rows(Ht4Params p, unsigned mask, unsigned route,
                                  unsigned (&ids)[Rows], unsigned (&input)[Rows]) {
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        if (p.rows >= 8 && p.rows <= 128) {
            ids[r] = r && r < bundle_size(p,mask) ? (mask >> (10*r-8)) & 1023 : route;
        } else if (wide_plan(p)) {
            ids[r] = mask ? (mask & 255)-1 : route;
            mask >>= 8;
        } else {
            ids[r] = mask ? (route & ~31u) + __builtin_ctz(mask) : route;
            mask &= mask-1;
        }
        if (ids[r] >= p.rows*8) return false;
        input[r] = (Gate ? ids[r]/8 : ids[r])*p.k;
    }
    return true;
}

template<bool Gate, unsigned Rows, bool Fixed = false>
__device__ inline void ht4_group(Ht4Params p, unsigned mask, unsigned route = blockIdx.z) {
    unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    unsigned expert = unsigned(p.experts[route]);
    if (expert >= p.count) return;
    if constexpr (Fixed) {
        p.k = Gate ? 2048 : 512;
        p.n = Gate ? 1024 : 2048;
        p.splits = Gate ? 8 : 4;
    }
    unsigned tiles = p.k / 16, band = blockIdx.x;
    unsigned pitch = Gate ? 16 : 8;
    unsigned within = wave + (Gate && band >= 4 ? 8 : 0);
    const unsigned* w = p.packed + Index(expert)*p.n*(p.k / 8)
        + Index(Gate ? band%4 : band)*pitch*tiles*32 + within*32 + packed_lane(lane);
    // The down matrix is interleaved within each expert. The paired
    // gate/up projection still uses two halves of the original tile.
    if constexpr (!Gate) {
        if (p.bands) {
            w = p.packed + Index(expert)*p.n*(p.k / 8) + band*256 + packed_lane(threadIdx.x);
            pitch = p.n / 16;
        }
    }
    unsigned ids[Rows], input[Rows];
    if (!route_rows<Gate>(p, mask, route, ids, input)) return;
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) input[r] += (lane >= 16 ? 8 : 0);
    float lo[Rows] = {}, hi[Rows] = {};
    // The full verifier geometry gives a compile-time trip count. Keep the
    // generic tail when a split does not divide the number of tiles.
    unsigned iters = Fixed ? (Gate ? 16u : 8u) : (tiles + p.splits-1 - blockIdx.y) / p.splits;
    #pragma unroll 2
    for (unsigned k = 0; k < iters; ++k) {
        unsigned t = blockIdx.y + k*p.splits;
        const unsigned* src = w + t*pitch*32;
        unsigned word = Fixed ? __builtin_nontemporal_load(src) : *src;
        unsigned previous = __shfl(word,(lane+31)&31,32);
        Index stream = (Index(previous)<<32)|word;
        #pragma unroll
        for (unsigned u = 0; u < 8; u += 4) {
            float a = pk16(unsigned(stream >> (28 - 4*u)));
            float b = pk16(unsigned(stream >> (24 - 4*u)));
            float c = pk16(unsigned(stream >> (20 - 4*u)));
            float d = pk16(unsigned(stream >> (16 - 4*u)));
            #pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                F4 x = read4(p.rotated + input[r] + t*16 + u);
                lo[r] = fmaf(a, x[0], lo[r]);
                hi[r] = fmaf(b, x[1], hi[r]);
                lo[r] = fmaf(c, x[2], lo[r]);
                hi[r] = fmaf(d, x[3], hi[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        float dot = lo[r]+hi[r];
        dot += __shfl_xor(dot,16,32);
        if (lane<16 && (!r || ids[r]!=route)) {
            Index off = (Index(ids[r])*p.splits + blockIdx.y)*p.n;
            p.partial[off + band*128 + wave*16 + lane] = dot;
        }
    }
}

// Specialize the two Qwen4 expert shapes. Preserve the word and FMA order
// within each partial sum while issuing two independent tile reads together.
template<bool Gate>
__device__ inline void verifier_group(Ht4Params p, unsigned mask, unsigned route = blockIdx.z) {
    unsigned n = bundle_size(p,mask);
    if (n==1) ht4_group<Gate,1,true>(p,mask,route);
    else if (n==2) ht4_group<Gate,2,true>(p,mask,route);
    else ht4_group<Gate,4,true>(p,mask,route);
}

extern "C" __global__ void ht4_verify_group(Ht4Params p) {
    unsigned mask = p.groups[blockIdx.z];
    if (!mask) return;
    if (p.gate_up) verifier_group<true>(p,mask);
    else verifier_group<false>(p,mask);
}

extern "C" __global__ void ht4_grouped(Ht4Params p) {
    unsigned mask = p.groups[blockIdx.z];
    if (!mask) return;
    unsigned n = bundle_size(p,mask);
    if (p.gate_up) {
        if (n==1) ht4_part<true>(p);
        else if (n==2) ht4_group<true,2>(p,mask);
        else ht4_group<true,4>(p,mask);
    } else {
        if (n==1) ht4_part<false>(p);
        else if (n==2) ht4_group<false,2>(p,mask);
        else ht4_group<false,4>(p,mask);
    }
}

extern "C" __global__ void ht4_output(Ht4Params p) {
    unsigned i = (blockIdx.x * 8 + threadIdx.x / 32) * 128 + (threadIdx.x & 31);
    if (i >= p.n) return;
    unsigned e = p.experts ? unsigned(p.experts[blockIdx.y]) : 0;
    if (e >= p.count) return;
    float a[4] = {};
    for (unsigned s = 0; s < p.splits; ++s) {
        const float* tmp = p.partial + (Index(blockIdx.y)*p.splits + s)*p.n + i;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) a[j] += tmp[32*j];
    }
    hadamard(a);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = i + 32*j;
        p.output[Index(blockIdx.y)*p.n + col] =
            a[j] * 0.08838834764831844f * float(p.right[Index(e)*p.n + col]);
    }
}

// Dense projections sharing the same left transform can share a grid too.
struct Segment {
    const unsigned* packed;
    const _Float16* right;
    float* output;
    unsigned first, n;
};
struct Joint {
    Ht4Params p;
    Segment a, b, c, d;
};
static_assert(sizeof(Joint) == 232);

__device__ inline Segment segment(const Joint& j, unsigned col) {
    if (col < j.b.first) return j.a;
    if (col < j.c.first) return j.b;
    return col < j.d.first ? j.c : j.d;
}

template<unsigned Rows>
__device__ inline void ht4_join(Joint j) {
    Segment s = segment(j, blockIdx.x * 128);
    j.p.packed = s.packed;
    j.p.bands = s.n/128;
    j.p.k = 2048;
    j.p.splits = 8;
    pair_window<Rows,true>(j.p, s.first/128);
}

extern "C" __global__ void ht4_joint2(Joint j) { ht4_join<2>(j); }
extern "C" __global__ void ht4_joint3(Joint j) { ht4_join<3>(j); }
extern "C" __global__ void ht4_joint4(Joint j) { ht4_join<4>(j); }
extern "C" __global__ void ht4_joint5(Joint j) { ht4_join<5>(j); }
extern "C" __global__ void ht4_joint6(Joint j) { ht4_join<6>(j); }
extern "C" __global__ void ht4_joint7(Joint j) { ht4_join<7>(j); }
extern "C" __global__ void ht4_joint8(Joint j) { ht4_join<8>(j); }
extern "C" __global__ void ht4_joint9(Joint j) { ht4_join<9>(j); }
extern "C" __global__ void ht4_joint10(Joint j) { ht4_join<10>(j); }

extern "C" __global__ void ht4_scatter(Joint j) {
    unsigned i = (blockIdx.x * 8 + threadIdx.x / 32) * 128 + (threadIdx.x & 31);
    if (i >= j.p.n) return;
    Segment s = segment(j, i);
    float a[4] = {};
    #pragma unroll
    for (unsigned part = 0; part < 8; ++part) {
        const float* tmp = j.p.partial + (Index(blockIdx.y)*8 + part)*j.p.n + i;
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) a[r] += tmp[32*r];
    }
    hadamard(a);
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        unsigned col = i - s.first + 32*r;
        s.output[Index(blockIdx.y)*s.n + col] =
            a[r] * 0.08838834764831844f * float(s.right[col]);
    }
}

// The shared expert has the same output dimensions and split count
// as one routed expert. Give it the first one or two grid planes.
struct ExpertGrid {
    Ht4Params p;
    const unsigned *gate, *up;
    float* shared;
};
static_assert(sizeof(ExpertGrid) == 128);

template<bool Gate, unsigned Rows>
__device__ inline void pair_group(Ht4Params p, unsigned mask, unsigned route) {
    unsigned expert = unsigned(p.experts[route]);
    if (expert >= p.count) return;
    unsigned ids[Rows], input[Rows];
    if (!route_rows<Gate>(p, mask, route, ids, input)) return;
    #pragma unroll
    for (unsigned r=1; r<Rows; ++r) {
        if (ids[r] == route) ids[r] = ~0u;
    }

    // Gate and up share each 512-word tile. Down has sixteen
    // interleaved bands of 256 words each within one expert.
    const unsigned* band = p.packed + expert*(Gate ? 262144 : 131072) + threadIdx.x*2;
    if constexpr (Gate) band += (blockIdx.x%4)*65536 + (blockIdx.x>=4 ? 256 : 0);
    else band += blockIdx.x*256;
    pair_dot(p, band, Gate ? 512 : 4096, Gate ? 8 : 4, Gate ? 16 : 8, input, ids);
}

template<bool Gate>
__device__ inline void stack_experts(ExpertGrid grid) {
    auto p = grid.p;
    unsigned routes = p.rows * 8;
    unsigned shared = (p.rows+3)/4;
    if (blockIdx.z >= shared) {
        unsigned route = blockIdx.z - shared;
        unsigned mask = p.groups[route];
        if (mask) {
            unsigned n = bundle_size(p,mask);
            if (n == 1) pair_group<Gate,1>(p,mask,route);
            else if (n == 2) pair_group<Gate,2>(p,mask,route);
            else pair_group<Gate,4>(p,mask,route);
        }
        return;
    }
    p.packed = Gate && blockIdx.x >= 4 ? grid.up : grid.gate;
    p.bands = Gate ? 4 : 16;
    p.rotated = grid.shared;
    p.partial += routes*8192;
    p.k = Gate ? 2048 : 512;
    p.n = Gate ? 1024 : 2048;
    p.splits = Gate ? 8 : 4;
    pair_window<4,false,true>(p,Gate && blockIdx.x >= 4 ? 4 : 0);
}
extern "C" __global__ void ht4_gate_grid(ExpertGrid g) { stack_experts<true>(g); }
extern "C" __global__ void ht4_down_grid(ExpertGrid g) { stack_experts<false>(g); }
