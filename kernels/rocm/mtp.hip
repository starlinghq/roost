// Optional Qwen4 single-block MTP. Shift the target residuals one token
// behind the embedding, retaining the last accepted residual between chunks.
extern "C" __global__ void mtp_embed(Step p) {
    unsigned i = ix(), row = blockIdx.y;
    p.b[row*2048 + i] = q4c(p.a, (p.t == 1 ? p.x : unsigned(p.c[row]))*2048 + i, 248320*2048);
}

extern "C" __global__ void mtp_shift(Step p) {
    unsigned i = ix(), row = blockIdx.y;
    p.c[row*8192+i] = p.x && !row ? p.b[i] : p.a[(row-p.x)*8192+i];
}

extern "C" __global__ void mtp_carry(Step p) {
    unsigned i = ix();
    p.b[i] = p.a[p.x*8192+i];
}

// A wave owns one channel in all four streams. Reuse the two decoded
// hidden weights across streams and broadcast the embedding in registers.
extern "C" __global__ void mtp_fc(Step p) {
    unsigned lane = threadIdx.x & 31, channel = ix()/32, row = blockIdx.y;
    float sum[4] = {};
    affine_rows<2048,4>(p.a+row*8192, p.b, channel, sum);
    float embedding = affine<2048>(p.c + row*2048, p.d, channel);
    #pragma unroll
    for (unsigned t=0; t<4; ++t) {
        float value = wave_sum(sum[t]) + embedding;
        if (!lane) p.e[(row*4+t)*2048+channel] = value;
    }
}

extern "C" __global__ void mtp_linear(Step p) {
    unsigned j = ix()/32, row = blockIdx.y;
    if (j >= p.y) return;
    const float* input = p.a + row*p.x;
    float value = p.x == 2048 ? affine<2048>(input,p.b,j)
                : p.x == 4096 ? affine<4096>(input,p.b,j) : affine<512>(input,p.b,j);
    if (!(threadIdx.x & 31)) p.c[row*p.y+j] = value;
}

// Dense draft projections only. Consume four pairs per lane and
// keep the original Q8 scale and offset for each group of 64.
template<unsigned Width>
__device__ inline float compact_affine(const float* x, const float* packed, unsigned row) {
    unsigned lane = threadIdx.x & 31;
    const unsigned char* w = reinterpret_cast<const unsigned char*>(packed) + row*(Width/2 + Width/16);
    const MixScales* dm = reinterpret_cast<const MixScales*>(w + Width/2);
    float sum = 0.f;
    #pragma unroll 2
    for (unsigned start = 0; start < Width; start += 256) {
        unsigned codes = reinterpret_cast<const unsigned*>(w + start/2)[lane];
        MixScales scales = dm[start/256];
        #pragma unroll
        for (unsigned i=0; i<8; ++i) {
            float code = float((codes >> (4*i)) & 15)*17.f;
            float v = fmaf(code, float(scales[i & ~1]), float(scales[i | 1]));
            sum = fmaf(x[start + (i/2)*64 + lane*2 + (i&1)], v, sum);
        }
    }
    return wave_sum(sum);
}

extern "C" __global__ void mtp_compact(Step p) {
    unsigned j = ix()/32, row = blockIdx.y;
    if (j >= p.y) return;
    const float* input = p.a + row*p.x;
    float value = p.x == 2048 ? compact_affine<2048>(input,p.b,j)
                : p.x == 4096 ? compact_affine<4096>(input,p.b,j) : compact_affine<512>(input,p.b,j);
    if (!(threadIdx.x & 31)) p.c[row*p.y+j] = value;
}

// One wave transposes 256 four-bit codes in place. Each lane reads
// one original word before any writes, then gathers columns lane+32*t.
// Leave the leading codebook and the trailing scales untouched.
extern "C" __global__ void mtp_repack(unsigned* ptr) {
    unsigned lane = threadIdx.x & 31;
    unsigned* words = ptr + 16 + (ix()/32)*32;
    unsigned source = words[lane], packed = 0;
    #pragma unroll
    for (unsigned t=0; t<8; ++t) {
        unsigned bits = __shfl(source, 4*t + lane/8, 32);
        packed |= ((bits >> (4*(lane&7))) & 15) << (4*t);
    }
    words[lane] = packed;
}

template<unsigned K, unsigned N>
__device__ inline void mtp_routed(Step p) {
    unsigned r = blockIdx.y, j = ix()/32, lane = threadIdx.x & 31;
    unsigned expert = reinterpret_cast<const unsigned*>(p.d)[8*r + j/N];
    if (expert >= 256) return;
    const float* x = p.a + (K == 2048 ? r : (8*r + j/N))*K;
    unsigned base = (expert*N + j%N)*K;
    float s = 0.f;
    auto codes = reinterpret_cast<const unsigned char*>(p.b + 16);
    auto scales = reinterpret_cast<const _Float16*>(codes + 256*K*N/2);
    // Replicate the 16-entry table once per half wave. Every
    // iteration loads a single word of codes and eight shared scales.
    float entry = p.b[lane & 15];
    #pragma unroll 2
    for (unsigned i = 0; i < K; i += 256) {
        unsigned bits = reinterpret_cast<const unsigned*>(codes+(base+i)/2)[lane];
        MixScales scale = *reinterpret_cast<const MixScales*>(scales+(base+i)/32);
        #pragma unroll
        for (unsigned t=0; t<8; ++t) {
            unsigned code = (bits >> (4*t)) & 15;
            float value = __shfl(entry, code, 32)*float(scale[t]);
            s = fmaf(x[i+32*t+lane], value, s);
        }
    }
    s = wave_sum(s);
    if (!lane) p.c[r*8*N+j] = s;
}

extern "C" __global__ void mtp_experts(Step p) {
    if (p.x == 2048) mtp_routed<2048,1024>(p);
    else mtp_routed<512,2048>(p);
}

__device__ inline void argmax_pair(float& best, int& id, float next, int j) {
    if (next > best || (next == best && j < id)) {
        best = next;
        id = j;
    }
}

// Two-stage greedy reduction. Return the lowest token ID on ties and
// ignore NaNs and -infinity just as the reference sampler does.
template<bool masked>
__device__ __forceinline__ void reduce_top_one(Step p) {
    __shared__ float peaks[8];
    __shared__ int ids[8];
    unsigned lane = threadIdx.x & 31, wave = threadIdx.x/32, row = blockIdx.y;
    float best = -__builtin_inff();
    int id = -1;
    for (unsigned j = ix(); j < p.x; j += gridDim.x*256) {
        unsigned idx = (masked ? unsigned(p.y) : row)*p.x+j;
        if (masked && !(reinterpret_cast<const unsigned*>(p.b)[j >> 5] & (1u << (j & 31)))) continue;
        int token = !masked && p.b ? reinterpret_cast<int*>(p.b)[idx] : int(j);
        argmax_pair(best, id, p.a[idx], token);
    }
    for (int d=16; d; d>>=1)
        argmax_pair(best,id,__shfl_down(best,d,32),__shfl_down(id,d,32));
    if (!lane) {
        peaks[wave] = best;
        ids[wave] = id;
    }
    __syncthreads();
    if (!wave) {
        best = lane < 8 ? peaks[lane] : -__builtin_inff();
        id = lane < 8 ? ids[lane] : -1;
        for (int d=16; d; d>>=1)
            argmax_pair(best,id,__shfl_down(best,d,32),__shfl_down(id,d,32));
        if (!lane) {
            unsigned out = row*gridDim.x + blockIdx.x;
            if (p.c) p.c[out] = best;
            reinterpret_cast<int*>(p.d)[out] = id;
        }
    }

    // One partial normalizer per workgroup, rescaled to the global maximum
    // in the second pass. Only the draft scheduling hint uses these sums.
    if (!masked && p.e) {
        __shared__ float mass_sums[8];
        __shared__ float peak;
        if (!threadIdx.x) peak = best;
        __syncthreads();
        float mass = 0.f;
        for (unsigned j = ix(); j < p.x; j += gridDim.x*256) {
            float term = __expf(p.a[j] - peak);
            mass += p.c ? term : term*p.e[256+j];
        }
        mass = block_sum(mass, mass_sums);
        if (!threadIdx.x) {
            if (!p.c) p.d[1] = 1.f/mass;
            else p.e[256+blockIdx.x] = __builtin_isfinite(peak) ? mass : 0.f;
        }
    }
}

extern "C" __global__ void top_one(Step p) {
    reduce_top_one<false>(p);
}

// Only rerun selection for the target row whose unconstrained winner was
// rejected. The second pass uses the usual partial scores and global IDs.
extern "C" __global__ void masked_top_one(Step p) {
    reduce_top_one<true>(p);
}

// Experimental draft-only index. Decode one input column and 128
// output rows per wave. Each circular tile wraps to its own final word.
// The target uses the original HT4 projection.
extern "C" __global__ void head_decode(Step p) {
    unsigned lane = threadIdx.x & 31;
    unsigned k = blockIdx.y*8 + threadIdx.x/32;
    unsigned base = (k/16*p.x+blockIdx.x)*256;
    float a[4];
    #pragma unroll
    for (unsigned r=0;r<4;++r) {
        unsigned row = lane + r*32;
        unsigned i = base + (row/16)*32 + row%16 + (k%16)/8*16;
        auto w = reinterpret_cast<const unsigned*>(p.a);
        Index cur = (Index(w[packed_lane(i%32==0 ? i+31 : i-1)])<<32) | w[packed_lane(i)];
        a[r] = pk16(unsigned(cur>>(28-4*(k%8))));
    }
    hadamard(a);
    #pragma unroll
    for (unsigned r=0; r<4; ++r) {
        unsigned row = blockIdx.x*128 + lane + 32*r;
        reinterpret_cast<_Float16*>(p.c)[row*2048+k] = _Float16(a[r]*0.08838834764831844f);
    }
}

extern "C" __global__ void head_index(Step p) {
    unsigned id = blockIdx.x;
    unsigned lane = threadIdx.x&31;
    auto w = reinterpret_cast<const _Float16*>(p.a);
    for (unsigned j=threadIdx.x; j<2048; j+=256) {
        unsigned mask = unsigned(__ballot(float(w[id*2048+j]) > 0.f));
        if (!lane) reinterpret_cast<unsigned*>(p.b)[id*64+j/32] = mask;
    }
}

// Keep the full rotated query for reranking. For screening, encode
// four magnitude bit planes and a sign mask per 32 components.
extern "C" __global__ void head_query(Step p) {
    unsigned lane = threadIdx.x & 31;
    unsigned i = (threadIdx.x/32)*128 + lane + blockIdx.x*1024;
    auto left = reinterpret_cast<const _Float16*>(p.b);
    float a[4];
    #pragma unroll
    for (unsigned r=0;r<4;++r) a[r] = p.a[i+32*r]*float(left[i+32*r]);
    hadamard(a);
    float mx=0.f;
    #pragma unroll
    for (unsigned r=0;r<4;++r) mx = fmaxf(mx,fabsf(a[r]));
    for (unsigned j=16;j;j/=2) mx = fmaxf(mx,__shfl_xor(mx,j,32));
    #pragma unroll
    for (unsigned r=0;r<4;++r) {
        unsigned col=i+32*r;
        p.c[col] = a[r]*0.08838834764831844f;
        unsigned q = unsigned(rintf(fabsf(a[r])*(15.f / fmaxf(mx,1.e-12f))));
        unsigned off = (col/32)*6;
        unsigned sign = unsigned(__ballot(a[r] < 0));
        auto bits = reinterpret_cast<unsigned*>(p.d);
        if (!lane) {
            bits[off] = sign;
            p.d[off+1] = mx;
        }
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            unsigned mask = unsigned(__ballot(q & (1u<<j)));
            if (!lane) bits[off+2+j] = mask;
        }
    }
}

extern "C" __global__ void head_screen(Step p) {
    unsigned id = ix()/32, lane = threadIdx.x&31;
    float sum=0.f;
    #pragma unroll
    for (unsigned col=lane; col<64; col+=32) {
        auto q = reinterpret_cast<const unsigned*>(p.b) + col*6;
        unsigned signs = reinterpret_cast<const unsigned*>(p.a)[id*64+col] ^ q[0];
        int score = 0;
        #pragma unroll
        for (unsigned j=0;j<4;++j) {
            unsigned mask=q[2+j];
            // The query stores negative signs and the weights positive
            // signs, so XOR marks products with matching signs.
            score += (2*int(__popc(signs & mask)) - int(__popc(mask))) * (1<<j);
        }
        sum += score * p.b[col*6+1];
    }
    sum=wave_sum(sum);
    if (!lane) p.d[id]=sum*float(reinterpret_cast<const _Float16*>(p.c)[id]);
}

template<unsigned Size>
__device__ inline void select_group(Step p) {
    unsigned i = ix()/32, lane = threadIdx.x&31;
    float best = -__builtin_inff();
    int id = -1;
    #pragma unroll
    for (unsigned j=0; j<Size/32; ++j) {
        unsigned token = i + (lane + j*32)*p.x;
        argmax_pair(best, id, p.a[token], int(token));
    }
    for (int d=16; d; d>>=1)
        argmax_pair(best, id, __shfl_down(best,d,32), __shfl_down(id,d,32));
    if (!lane) reinterpret_cast<int*>(p.b)[i] = id;
}

extern "C" __global__ void head_select(Step p) { select_group<128>(p); }
extern "C" __global__ void head_select256(Step p) { select_group<256>(p); }

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
extern "C" __global__ void head_rerank(Step p) {
    unsigned lane = threadIdx.x & 31;
    unsigned i = ix()/32;
    unsigned id = reinterpret_cast<const unsigned*>(p.d)[i];
    if (id >= p.x) {
        if (!lane) p.e[i] = -__builtin_inff();
        return;
    }
    float sum=0.f;
    #pragma unroll 4
    for (unsigned k=lane; k<256;k+=32) {
        auto w = reinterpret_cast<const Half8*>(p.a)[id*256+k];
        #pragma unroll
        for (unsigned j=0;j<8;++j) sum=fmaf(p.b[k*8+j],float(w[j]),sum);
    }
    sum=wave_sum(sum);
    if (!lane) p.e[i] = sum*float(reinterpret_cast<const _Float16*>(p.c)[id]);
}
