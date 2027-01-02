// Prompt tiles on gfx1151. A route is an index into [position, selected expert].
// Compact equal expert IDs into batches of up to sixteen without a host readback.
extern "C" __global__ void wmma_plan(Step p) {
    auto selection = reinterpret_cast<const unsigned*>(p.a);
    auto plan = reinterpret_cast<unsigned*>(p.b);
    unsigned id = threadIdx.x;
    __shared__ unsigned size[256], offset[256];
    size[id] = 0;
    __syncthreads();
    for (unsigned j=id; j<p.t*8; j+=256)
        atomicAdd(&size[selection[j]],1u);
    __syncthreads();
    offset[id] = (size[id]+15)/16;
    __syncthreads();
    for (unsigned step=1; step<256; step*=2) {
        unsigned v = id>=step ? offset[id-step] : 0;
        __syncthreads();
        offset[id] += v;
        __syncthreads();
    }
    if (id==255) plan[0] = offset[id];
    unsigned first = id ? offset[id-1] : 0;
    for (unsigned j=first; j<offset[id]; ++j) {
        plan[1+18*j] = id;
        unsigned n = size[id] - 16*(j-first);
        plan[2+18*j] = n<16 ? n : 16;
    }
    size[id] = 0;
    __syncthreads();
    for (unsigned j=id; j<p.t*8; j+=256) {
        unsigned e = selection[j];
        unsigned n = atomicAdd(&size[e],1u);
        unsigned tile = (e ? offset[e-1] : 0) + n/16;
        plan[3+18*tile+n%16] = j;
    }
}

using Frag16 = _Float16 __attribute__((ext_vector_type(16)));
using Acc8 = float __attribute__((ext_vector_type(8)));

// One wave computes a [16 positions,16 outputs] tile. The two halves of
// the wave share a fragment but decode different halves of the K dimension.
template<bool Routed, bool Gate>
__device__ inline void ht4_wmma_tile(Ht4Params p) {
    unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5, col = lane & 15;
    unsigned tile = blockIdx.z, band = blockIdx.x, tiles = p.k/16;
    const unsigned* plan = p.groups;
    if (Routed && tile >= plan[0]) return;
    unsigned rest = p.rows - 16*tile;
    unsigned n = Routed ? plan[2+18*tile] : (rest<16 ? rest : 16);
    unsigned e = Routed ? plan[1+18*tile] : 0u;
    if (e>=p.count || n>16) return;
    unsigned rid = Routed ? (col<n ? plan[3+18*tile+col] : 0u) : 16*tile+(col<n ? col : 0);
    unsigned row = Gate ? band%4 : band;
    unsigned pitch = Gate ? 16 : 8;
    unsigned within = wave + (Gate && band>=4 ? 8 : 0);
    const unsigned* packed = p.packed + Index(e)*p.n*(p.k/8)
        + Index(row)*pitch*(p.bands ? 1 : tiles)*32 + within*32 + packed_lane(lane);
    const float* input = p.rotated + Index(Gate ? rid/8 : rid)*p.k;
    Acc8 out = {};
    for (unsigned t=blockIdx.y; t<tiles; t+=p.splits) {
        unsigned word = packed[t*(p.bands ? p.bands*8 : pitch)*32];
        unsigned prev = __shfl(word,(lane+31)&31,32);
        Index bits = (Index(prev)<<32)|word;
        Frag16 x, w;
        #pragma unroll
        for (unsigned j=0; j<16; ++j)
            x[j] = _Float16(input[t*16+j]);
        #pragma unroll
        for (unsigned j=0; j<8; ++j) {
            float v = pk16(unsigned(bits >> (28-4*j)));
            float other = __shfl_xor(v,16,32);
            w[j] = _Float16(lane<16 ? v : other);
            w[j+8] = _Float16(lane<16 ? other : v);
        }
        out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x,w,out);
    }
    #pragma unroll
    for (unsigned j=0; j<8; ++j) {
        unsigned r = 2*j + lane/16;
        if (r<n) {
            unsigned dst = Routed ? plan[3+18*tile+r] : 16*tile+r;
            Index offset = (Index(dst)*p.splits+blockIdx.y)*p.n;
            p.partial[offset + band*128+wave*16+col] = out[j];
        }
    }
}

extern "C" __global__ void ht4_wmma(Ht4Params p) {
    if (!p.experts) ht4_wmma_tile<false,false>(p);
    else if (p.gate_up) ht4_wmma_tile<true,true>(p);
    else ht4_wmma_tile<true,false>(p);
}

// Preserve the four injection dot products at full precision. The other
// waves tile the two Q8 channel mixer projections over prompt tokens.
template<unsigned Width, bool Down>
__device__ inline void mix_tile(Step p) {
    unsigned lane = threadIdx.x&31, col = lane&15;
    unsigned wave = threadIdx.x>>5;
    unsigned group = 16*blockIdx.y;
    if (Down && blockIdx.x==2) {
        if (!p.d) return;
        for (unsigned i=wave; i<64; i+=8) {
            unsigned token = group + i/4;
            if (token>=p.t) break;
            float v = affine<8192>(p.a+token*8192, p.d, i&3);
            if (!lane) p.e[token*4+(i&3)] = v*0.25f;
        }
        return;
    }
    unsigned row = blockIdx.x*128 + wave*16 + col;
    const unsigned char* w = reinterpret_cast<const unsigned char*>(p.b) + row*(Width + Width/16);
    const _Float16* dm = reinterpret_cast<const _Float16*>(w + Width);
    const float* src = p.a + (group + col < p.t ? group + col : group)*Width;
    Acc8 out = {};
    for (unsigned k=0; k<Width; k+=64) {
        float d = dm[k/32], m = dm[k/32+1];
        #pragma unroll
        for (unsigned i=0; i<64; i+=16) {
            Frag16 x, y;
            #pragma unroll
            for (unsigned j=0; j<16; ++j) {
                x[j] = _Float16(src[k+i+j]);
                // Read the same four pairs per lane as affine_rows.
                unsigned code = (k & ~255u) + ((i+j)/2)*8 + ((k/64)&3)*2 + (j&1);
                y[j] = _Float16(fmaf(float(w[code]),d,m));
            }
            out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x,y,out);
        }
    }
    #pragma unroll
    for (unsigned j=0; j<8; ++j) {
        unsigned token = group + 2*j + lane/16;
        if (token<p.t) p.c[token*(Down ? 256 : 8192)+row] = Down ? silu(out[j]*0.25f) : out[j];
    }
}

extern "C" __global__ void wmma_down(Step p) { mix_tile<8192,true>(p); }
extern "C" __global__ void wmma_up(Step p) { mix_tile<256,false>(p); }
