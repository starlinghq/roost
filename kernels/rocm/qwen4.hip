// One-token Qwen4 HT4 decode path for gfx1151. All intermediate activations are fp32.
// This internal launch packet is private to the Roost HIP worker.
struct Step {
    float *a, *b, *c, *d, *e, *f, *g, *h, *i, *j;
    unsigned x, y, z, t;
};
static_assert(sizeof(Step) == 96);

__device__ inline float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ inline float silu(float v) { return v * sigmoid(v); }
__device__ inline unsigned ix() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline float bf(const float* ptr, unsigned i) { return load_value<3>(ptr, i); }

__device__ inline float block_sum(float value, float* s) {
    unsigned lane = threadIdx.x;
    float sum = wave_sum(value);
    if ((lane & 31) == 0) s[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float total = wave_sum(lane < 8 ? s[lane] : 0.f);
        if (!lane) s[0] = total;
    }
    __syncthreads();
    float result = s[0];
    __syncthreads();
    return result;
}

// 16-value fp32 codebook, two adjacent codes per byte and one fp16 scale per 32 values.
__device__ inline float q4c(const float* w, unsigned i, unsigned elements) {
    auto codes = reinterpret_cast<const unsigned char*>(w + 16);
    auto scales = reinterpret_cast<const _Float16*>(codes + elements/2);
    return w[(codes[i/2] >> ((i & 1)*4)) & 15] * float(scales[i/32]);
}

extern "C" __global__ void embed(Step p) {
    p.x = unsigned(p.c[p.y + blockIdx.y]);
    p.b += blockIdx.y * 8192;
    unsigned j = ix();
    float v = q4c(p.a, p.x*2048 + j, 248320*2048);
    #pragma unroll
    for (unsigned s = 0; s < 4; ++s) p.b[s*2048 + j] = v;
}

// A wave consumes four 64-column groups at once. The loader keeps
// each lane's four byte pairs together and leaves scale/offset pairs
// at the end of the row. Preserve the original scalar FMA order.
using MixCodes = unsigned char __attribute__((ext_vector_type(8)));
using MixScales = _Float16 __attribute__((ext_vector_type(8)));

template<unsigned Width, unsigned Rows, bool Tail = false>
__device__ inline void affine_rows(const float* x, const float* packed, unsigned row,
                                   float (&sum)[Rows], unsigned live = Rows) {
    constexpr unsigned Stride = Width + Width/16;
    static_assert(Width % 256 == 0);
    unsigned lane = threadIdx.x & 31;
    const unsigned char* w = reinterpret_cast<const unsigned char*>(packed) + row*Stride;
    const MixScales* dm = reinterpret_cast<const MixScales*>(w + Width);
    constexpr unsigned Unroll = Rows == 1 ? 2 : 1;
    #pragma unroll Unroll
    for (unsigned start = 0; start < Width; start += 256) {
        auto codes = reinterpret_cast<const MixCodes*>(w+start)[lane];
        auto scales = dm[start/256];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned j = start + 64*i + lane*2;
            float d = scales[2*i], m = scales[2*i+1];
            float a = fmaf(float(codes[2*i]), d, m);
            float b = fmaf(float(codes[2*i+1]), d, m);
            #pragma unroll
            for (unsigned t = 0; t < Rows; ++t) {
                unsigned off = (Tail && t >= live ? 0 : t)*Width + j;
                sum[t] = fmaf(x[off], a, sum[t]);
                sum[t] = fmaf(x[off+1], b, sum[t]);
            }
        }
    }
}

template<unsigned Width>
__device__ inline float affine(const float* x, const float* packed, unsigned row) {
    float sum[1] = {};
    affine_rows<Width,1>(x,packed,row,sum);
    return wave_sum(sum[0]);
}

// Verification and prompt rows share Q8 loads in groups of four.
// Map the short tail to the first live input and suppress its stores.
extern "C" __global__ void mix_window_down(Step p) {
    constexpr unsigned Count = 4;
    unsigned lane = threadIdx.x & 31, row = ix() >> 5;
    bool extra = row >= 256;
    if (extra && (!p.d || row >= 260)) return;
    unsigned first = Count*blockIdx.y;
    float sum[Count] = {};
    affine_rows<8192, Count, true>(p.a+first*8192, extra ? p.d : p.b,
                                   extra ? row-256 : row, sum, p.t-first);
    #pragma unroll
    for (unsigned t=0; t<Count; ++t) {
        float v = wave_sum(sum[t]);
        if (!lane && first+t < p.t) {
            if (extra) p.e[(first+t)*4 + row-256] = v * 0.25f;
            else p.c[(first+t)*256+row] = silu(v*0.25f);
        }
    }
}

extern "C" __global__ void mix_down(Step p) {
    p.a += blockIdx.y * 8192;
    p.c += blockIdx.y * 256;
    p.e += blockIdx.y * 4;
    unsigned row = ix() >> 5;
    bool extra = row >= 256;
    if (extra && (!p.d || row >= 260)) return;
    float sum = affine<8192>(p.a, extra ? p.d : p.b, extra ? row - 256 : row);
    if (!(threadIdx.x & 31)) {
        if (extra) p.e[row-256] = sum * 0.25f;
        else p.c[row] = silu(sum * 0.25f);
    }
}

// Apply the same four groups of 64 Q8 weights to the verifier rows.
// Each row keeps the scalar kernel's column and wave reduction order.
template<unsigned Rows>
__device__ inline void mix_window(Step p) {
    const unsigned row = ix() >> 5, lane = threadIdx.x & 31;
    float sum[Rows] = {};
    affine_rows<256, Rows>(p.a,p.b,row,sum);
    #pragma unroll
    for (unsigned t = 0; t < Rows; ++t) {
        float v = wave_sum(sum[t]);
        if (lane == 0) p.c[t*8192 + row] = v;
    }
}

// Group ordinary prompt rows without rounding the products to FP16.
// The last wave group can cover fewer than four positions.
extern "C" __global__ void mix_prompt_up(Step p) {
    unsigned row = ix() >> 5, first = blockIdx.y*4;
    float sum[4] = {};
    affine_rows<256,4,true>(p.a+first*256, p.b, row, sum, p.t-first);
    #pragma unroll
    for (unsigned t=0; t<4; ++t) {
        float v = wave_sum(sum[t]);
        if (!(threadIdx.x&31) && first+t < p.t) p.c[(first+t)*8192+row] = v;
    }
}

extern "C" __global__ void mix_window_up(Step p) {
    if (p.t == 2) mix_window<2>(p);
    else if (p.t == 3) mix_window<3>(p);
    else if (p.t == 4) mix_window<4>(p);
    else if (p.t == 5) mix_window<5>(p);
    else if (p.t == 6) mix_window<6>(p);
    else if (p.t == 7) mix_window<7>(p);
    else if (p.t == 8) mix_window<8>(p);
    else if (p.t == 9) mix_window<9>(p);
    else if (p.t == 10) mix_window<10>(p);
}

extern "C" __global__ void mix_up(Step p) {
    p.a += blockIdx.y * 256;
    p.c += blockIdx.y * 8192;
    unsigned row = ix() >> 5;
    float sum = affine<256>(p.a, p.b, row);
    if (!(threadIdx.x & 31)) p.c[row] = sum;
}

using Bf4 = unsigned short __attribute__((ext_vector_type(4)));

// Each wave loads four columns per lane from a 128-column tile.
template<unsigned Rows>
__device__ inline void linear_window(Step p) {
    unsigned row = ix() >> 5, lane = threadIdx.x & 31;
    if (row >= p.y) return;
    float sum[Rows] = {};
    #pragma unroll 2
    for (unsigned j = lane; j < 2048; j += 128) {
        Bf4 v = reinterpret_cast<const Bf4*>(p.b)[((j/128)*p.y + row)*32 + lane];
        #pragma unroll
        for (unsigned i=0; i<4; ++i) {
            float w = __builtin_bit_cast(float, unsigned(v[i]) << 16);
            #pragma unroll
            for (unsigned r=0; r<Rows; ++r) sum[r] = fmaf(p.a[j+i*32+r*2048], w, sum[r]);
        }
    }
    #pragma unroll
    for (unsigned r=0; r<Rows; ++r) {
        float v = wave_sum(sum[r]);
        if (!lane) p.c[row + r*p.y] = v;
    }
}

extern "C" __global__ void linear_windowed(Step p) {
    if (p.t == 2) linear_window<2>(p);
    else if (p.t == 3) linear_window<3>(p);
    else if (p.t == 4) linear_window<4>(p);
    else if (p.t == 5) linear_window<5>(p);
    else if (p.t == 6) linear_window<6>(p);
    else if (p.t == 7) linear_window<7>(p);
    else if (p.t == 8) linear_window<8>(p);
    else if (p.t == 9) linear_window<9>(p);
    else if (p.t == 10) linear_window<10>(p);
}

extern "C" __global__ void linear(Step p) {
    p.a += blockIdx.y * 2048;
    p.c += blockIdx.y * p.y;
    unsigned row = ix() >> 5, lane = threadIdx.x & 31;
    if (row >= p.y) return;
    float sum = 0.f;
    #pragma unroll 2
    for (unsigned j = lane; j < 2048; j += 128) {
        Bf4 v = reinterpret_cast<const Bf4*>(p.b)[((j/128)*p.y + row)*32 + lane];
        #pragma unroll
        for (unsigned i=0; i<4; ++i) {
            float w = __builtin_bit_cast(float, unsigned(v[i]) << 16);
            sum = fmaf(p.a[j+i*32], w, sum);
        }
    }
    sum = wave_sum(sum);
    if (!lane) p.c[row] = sum;
}

extern "C" __global__ void small(Step p) {
    p.a += blockIdx.y * 2048;
    p.c += blockIdx.y * (p.d ? 512 : 1);
    if (p.e) p.e += blockIdx.y * 512;
    unsigned row = ix() >> 5, lane = threadIdx.x & 31;
    if (row >= (p.d ? 64u : 1u)) return;
    const float* packed = row >= 32 ? p.d : p.b;
    float sum = 0.f;
    #pragma unroll 16
    for (unsigned j = lane; j < 2048; j += 32) {
        float w = q4c(packed, (row & 31)*2048 + j, p.d ? 65536 : 2048);
        sum = fmaf(p.a[j], w, sum);
    }
    sum = wave_sum(sum);
    if (!lane) (row >= 32 ? p.e : p.c)[row & 31] = sum;
}

// Groups are the four residual streams, the attention heads or the GDN value heads.
extern "C" __global__ void grouped_norm(Step p) {
    unsigned stride = p.x * gridDim.x;
    p.a += blockIdx.y * stride;
    p.c += blockIdx.y * stride;
    if (p.d) p.d += blockIdx.y * stride;
    __shared__ float s[8];
    unsigned off = blockIdx.x * p.x;
    float ss = 0;
    for (unsigned j = threadIdx.x; j < p.x; j += 256) {
        float v = p.a[off+j];
        ss += v*v;
    }
    float inv = rsqrtf(block_sum(ss, s) / p.x + 1e-6f);
    for (unsigned j = threadIdx.x; j < p.x; j += 256) {
        unsigned i = off + j;
        float value = p.a[i] * inv * (bf(p.b, p.y ? j : i) + (p.d ? 0.f : 1.f));
        p.c[i] = p.d ? value*sigmoid(p.d[i]) : value;
    }
}

// Merge the residual update and the following four normalizations.
extern "C" __global__ void inject_norm(Step p) {
    unsigned lane = threadIdx.x, row = blockIdx.y, base = blockIdx.x * 2048;
    unsigned off = row * 8192 + base + lane;
    float scale = 2.f * sigmoid(p.b[row * 4 + blockIdx.x]);
    float ss = 0.f, vals[8];
    __shared__ float s[8];
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        float v = p.a[off+j*256] + scale * p.c[row*2048 + lane + j*256];
        vals[j] = v;
        ss += v*v;
        p.a[off+j*256] = v;
    }
    float inv = rsqrtf(block_sum(ss,s) / 2048.f + 1e-6f);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        p.e[off+j*256] = vals[j] * inv * (bf(p.d,base + lane + j*256) + 1.f);
}

extern "C" __global__ void mix_streams(Step p) {
    p.a += blockIdx.y * 8192;
    p.b += blockIdx.y * 8192;
    p.c += blockIdx.y * 2048;
    unsigned col = ix();
    float sum = 0;
    #pragma unroll
    for (unsigned j = col; j < 8192; j += 2048) sum += p.a[j] * sigmoid(p.b[j]);
    p.c[col] = sum * 0.25f;
}

// Keep the mixed vector for the small DeltaNet projections and rotate
// each 128-column segment directly into the joint projection input.
extern "C" __global__ void mix_rotate(Step p) {
    unsigned lane = threadIdx.x & 31;
    unsigned base = (blockIdx.x*8 + threadIdx.x/32)*128 + lane;
    unsigned row = blockIdx.y;
    const _Float16* left = reinterpret_cast<const _Float16*>(p.d);
    float a[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = base+32*j;
        float sum = 0.f;
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            unsigned i = (row*4+r)*2048+col;
            sum += p.a[i]*sigmoid(p.b[i]);
        }
        float v = sum*0.25f;
        p.c[row*2048+col] = v;
        a[j] = v*float(left[col]);
    }
    hadamard(a);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        p.e[row*2048+base+32*j] = a[j]*0.08838834764831844f;
}

extern "C" __global__ void inject(Step p) {
    p.a += blockIdx.y * 8192;
    p.b += blockIdx.y * 4;
    p.c += blockIdx.y * 2048;
    unsigned i = ix();
    p.a[i] += 2.f * sigmoid(p.b[i/2048]) * p.c[i%2048];
}

extern "C" __global__ void ple_gate(Step p) {
    p.a += blockIdx.y * 8192;
    p.b += blockIdx.y * 8192;
    p.c += blockIdx.y * 2048;
    p.d += blockIdx.y * 8192;
    __shared__ float s[8];
    unsigned start = blockIdx.x*2048;
    float dot = 0;
    for (unsigned j = threadIdx.x; j < 2048; j += 256) dot += p.a[start+j] * p.b[start+j];
    dot = block_sum(dot, s) * 0.02209708691207961f;
    float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    for (unsigned j = threadIdx.x; j < 2048; j += 256) p.d[start+j] = gate * p.c[j];
}

// Temporal convolution. One 16-entry ring (3 history + up to 9 unaccepted inputs) per dilation phase per channel.
// At position zero the whole history is logically zero, including after a sequence reset.
extern "C" __global__ void conv(Step p) {
    unsigned col = ix(), dil = p.y;
    for (unsigned r = 0; r < p.t; ++r) {
        unsigned pos = p.x + r;
        unsigned phase = pos % dil, now = pos / dil;
        unsigned offset = r*8192 + col;
        float sum = p.a[offset] * bf(p.b, col*4 + 3);
        #pragma unroll
        for (unsigned lag = 1; lag <= 3; lag++) {
            unsigned row = phase*16 + (now + 16 - lag)%16;
            if (now >= lag) sum += p.c[row*8192 + col] * bf(p.b, col*4 + 3 - lag);
        }
        p.c[(phase*16 + now%16)*8192 + col] = p.a[offset];
        if (p.e) p.d[offset] += p.e[offset] + silu(sum);
        else p.d[offset] = silu(sum);
    }
}

// DeltaNet uses 16 QK heads, with two consecutive value heads sharing each QK head.
extern "C" __global__ void delta_prepare(Step p) {
    p.a += blockIdx.y * 8192;
    p.b += blockIdx.y * 512;
    p.c += blockIdx.y * 512;
    __shared__ float s[8];
    unsigned head = blockIdx.x, i = threadIdx.x;
    float x = i < 128 ? p.a[128*head+i] : 0.f;
    float inv = rsqrtf(block_sum(x*x, s) + 1e-6f);
    if (i < 128) p.a[128*head+i] = x * inv * (head < 16 ? 0.08838834764831844f : 1.f);
    if (!i) {
        float a = p.b[head] + bf(p.d, head);
        float dt = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        p.b[head] = expf(-expf(bf(p.e, head))*dt);
        p.c[head] = sigmoid(p.c[head]);
    }
}

// The verification window plus its three history positions fits in the
// 16-entry ring. Within this window read predecessors from qkv directly.
// Only the prefix from the previous step comes from the ring, so all rows
// can advance concurrently without observing each other's stores.
struct DeltaInputs {
    const float *qkv, *filter;
    float *history, *gate;
    const float *mixed;
    float *decay, *beta;
    const float *proj_a, *proj_b, *bias, *log_a;
    unsigned position;
};
static_assert(sizeof(DeltaInputs) == 96);

extern "C" __global__ void delta_inputs(DeltaInputs p) {
    unsigned row = blockIdx.y, block = blockIdx.x, i = threadIdx.x;
    if (block >= 64) {
        unsigned lane = i&31, ch = (block-64)*8 + i/32, head = ch%32;
        float sum = 0.f;
        #pragma unroll 16
        for (unsigned j = lane; j < 2048; j += 32) {
            float w = q4c(ch < 32 ? p.proj_a : p.proj_b, head*2048+j, 65536);
            sum = fmaf(p.mixed[row*2048+j],w,sum);
        }
        sum = wave_sum(sum);
        if (!lane) {
            if (ch<32) {
                float a = sum + bf(p.bias, head);
                float dt = fmaxf(a,0.f) + log1pf(expf(-fabsf(a)));
                p.decay[row*512 + head] = expf(-expf(bf(p.log_a,head))*dt);
            } else p.beta[row*512 + head] = sigmoid(sum);
        }
        return;
    }
    unsigned col = block*128 + i, pos = p.position + row;
    float x = 0.f;
    if (i<128) {
        float v = p.qkv[row*8192+col];
        float sum = v * bf(p.filter,col*4+3);
        #pragma unroll
        for (unsigned lag = 1; lag<=3; ++lag) {
            if (pos>=lag) {
                float a = row>=lag ? p.qkv[(row-lag)*8192+col] : p.history[((pos-lag)%16)*8192+col];
                sum += a * bf(p.filter,col*4+3-lag);
            }
        }
        p.history[(pos%16)*8192+col] = v;
        x = silu(sum);
    }
    if (block<32) {
        __shared__ float s[8];
        float inv = rsqrtf(block_sum(x*x,s)+1e-6f);
        x = x*inv*(block<16 ? 0.08838834764831844f : 1.f);
    }
    if (i<128) p.gate[row*8192+col] = x;
}

// Retain the scalar grouped_norm loop even for the 128-value head. A
// direct square in the reduction can change FP32 rounding. After applying
// the gate and left scale, one wave rotates the complete head into H128.
extern "C" __global__ void delta_rotate(Step p) {
    unsigned i = threadIdx.x, col = blockIdx.x*128, off = blockIdx.y*4096 + col;
    __shared__ float sums[8], data[128];
    float ss = 0.f;
    for (unsigned j = i; j < p.x; j+=256) {
        float v = p.a[off+j];
        ss += v*v;
    }
    float inv = rsqrtf(block_sum(ss,sums)/p.x+1e-6f);
    if (i<128) {
        float v = p.a[off+i] * inv * bf(p.b,i);
        data[i] = v * sigmoid(p.d[off+i]) * float(reinterpret_cast<const _Float16*>(p.e)[col+i]);
    }
    __syncthreads();
    if (i>=32) return;
    float a[4];
    #pragma unroll
    for (unsigned j=0; j<4; ++j) a[j] = data[i+32*j];
    hadamard(a);
    #pragma unroll
    for (unsigned j=0; j<4; ++j) p.c[off+i+32*j] = a[j]*0.08838834764831844f;
}

// One wave maintains a column of the recurrent matrix. The first token resets state.
extern "C" __global__ void delta_update(Step p) {
    unsigned lane = threadIdx.x & 31, row = blockIdx.x*8 + (threadIdx.x >> 5);
    unsigned head = row/128, qk = (head/2)*128;
    float state[4];
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r)
        state[r] = p.x ? p.d[row*128 + lane + r*32] : 0.f;
    // A verified window always commits its first state. Store each remaining
    // rank-one correction once, then replay only the accepted prefix when
    // this layer runs again. Alternate banks to avoid read/write races
    // across blocks sharing a key head. A prefill with no draft never
    // addresses the banks.
    // y carries the first record and the accepted count. z is the
    // one-based first output record, or zero for a serial step.
    unsigned accepted = p.y & 65535;
    for (unsigned n = 0; n < accepted; ++n) {
        const float* entry = p.d + 524288 + ((p.y >> 16) + n)*8192;
        float delta = entry[row], decay = entry[4096+head];
        #pragma unroll
        for (unsigned r=0; r<4; ++r) {
            unsigned t=lane+32*r;
            float k = entry[4128+qk+t];
            // Round the decay first, as in the live update below.
            state[r] = fmaf(delta, k, state[r]*decay);
        }
    }
    for (unsigned n = 0; n < p.t; ++n) {
        const float* qkv = p.a + n*8192;
        float decay = p.b[n*512+head], beta = p.c[n*512+head];
        float sum = 0, k[4];
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            unsigned t = lane + r*32;
            state[r] *= decay;
            k[r] = qkv[qk+2048+t];
            sum += state[r]*k[r];
        }
        sum = __shfl(wave_sum(sum), 0, 32);
        float delta = (qkv[4096+row]-sum)*beta;
        float dot = 0;
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            unsigned t = lane + r*32;
            state[r] = fmaf(delta, k[r], state[r]);
            dot += state[r]*qkv[qk+t];
        }
        dot = wave_sum(dot);
        if (!lane) p.e[n*4096 + row] = dot;
        if (!p.z && n+1 < p.t) continue;
        if (!p.z || !n) {
            #pragma unroll
            for (unsigned r = 0; r < 4; ++r)
                p.d[row*128 + lane + r*32] = state[r];
        } else {
            // Each row owns its correction. One row per head also
            // writes the decay and one per pair writes the shared key.
            float* entry = p.d + 524288 + (p.z-1 + n-1)*8192;
            if (!lane) {
                entry[row] = delta;
                if (row%128==0) entry[4096+head] = decay;
            }
            if (row%256==0) {
                #pragma unroll
                for (unsigned r=0; r<4; ++r)
                    entry[4128+qk+lane+32*r] = k[r];
            }
        }
    }
}

// Query and gate are interleaved by head. Rotate the first quarter of each 256-wide head.
extern "C" __global__ void attention_prepare(Step p) {
    p.x += blockIdx.y;
    p.a += blockIdx.y * 8192;
    p.b += blockIdx.y * 512;
    p.c += blockIdx.y * 512;
    unsigned head = blockIdx.x + p.y, i = threadIdx.x;
    bool query = head < 16;
    float* src = query ? p.a + 512*head : p.b + 256*(head-16);
    const float* gamma = query ? p.d : p.e;
    __shared__ float s[8], data[256];
    float v = src[i];
    float inv = rsqrtf(block_sum(v*v, s) / 256.f + 1e-6f);
    float q = v * inv * (1.f + bf(gamma, i));
    data[i] = q;
    __syncthreads();
    if (i < 64) {
        float angle = float(p.x)*powf(1e7f, -float(i & 31)/32.f);
        q = cosf(angle)*q + (i < 32 ? -1.f : 1.f)*sinf(angle)*data[i ^ 32];
    }
    if (query) src[i] = q;
    else {
        unsigned j = (head-16)*256 + i;
        p.f[p.x*512+j] = q;
        p.g[p.x*512+j] = p.c[j];
    }
}

// Separate scatter before pooling. The power-of-two ring holds a full chunk plus
// any incomplete group retained from the preceding chunk.
extern "C" __global__ void index_scatter(Step p) {
    unsigned i = threadIdx.x;
    if (i < 128) p.b[((p.x + blockIdx.y) & p.z)*128+i] = p.a[blockIdx.y*640+512+i];
}

extern "C" __global__ void last_row(Step p) {
    unsigned j = ix();
    p.a[j] = p.a[p.x*8192+j];
}

// Four query heads and one compressed key. The key is the mean of four
// unnormalized vectors, normalized once and rotated at the group's starting position.
extern "C" __global__ void index_prepare(Step p) {
    p.x += blockIdx.y;
    p.a += blockIdx.y * 640;
    unsigned head = blockIdx.x + p.y, i = threadIdx.x;
    __shared__ float s[8], data[128];
    float v = i < 128 ? p.a[128*head+i] : 0.f;
    unsigned pos = p.x;
    if (head == 4) {
        if ((pos & 3) != 3) return;
        pos -= 3;
        if (i < 128) {
            const float* ring = p.d + (pos & p.z)*128 + i;
            v = (ring[0] + ring[128] + ring[256] + ring[384]) * 0.25f;
        }
    }
    float inv = rsqrtf(block_sum(v*v, s) / 128.f + 1e-6f);
    if (i < 128) data[i] = v*inv*(1.f + bf(head == 4 ? p.c : p.b, i));
    __syncthreads();
    if (i >= 128) return;
    float q = data[i];
    if (i < 64) {
        float angle = float(pos)*powf(1e7f, -float(i & 31)/32.f);
        q = cosf(angle)*q + (i < 32 ? -1.f : 1.f)*sinf(angle)*data[i ^ 32];
    }
    if (head < 4) p.a[128*head+i] = q;
    else p.e[128*(pos/4)+i] = q;
}

// One wave per candidate. The global positive 1/sqrt(128) factor does not affect rank.
extern "C" __global__ void index_score(Step p) {
    p.x = (p.x + blockIdx.y + 1)/4;
    p.a += blockIdx.y * 640;
    p.c += blockIdx.y * 4096;
    unsigned group = ix()/32, lane = threadIdx.x & 31;
    if (group >= p.x) return;
    float score = 0.f;
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
        float dot = 0.f;
        #pragma unroll
        for (unsigned j = lane; j < 128; j += 32)
            dot = fmaf(p.a[h*128+j], p.b[group*128+j], dot);
        score += fmaxf(wave_sum(dot), 0.f);
    }
    if (!lane) p.c[group] = score;
}

// Exact top 512 for nonnegative scores. Find the threshold from the most
// significant byte down. Equal scores use the earliest group. Emit selected
// indices in chronological order, then the incomplete group if present.
extern "C" __global__ void index_select(Step p) {
    if (p.t) p.x = (p.x + blockIdx.y + 1)/4;
    if (p.x <= 512) return;
    p.a += blockIdx.y * 4096;
    p.b += blockIdx.y * 513;
    unsigned t = threadIdx.x;
    __shared__ unsigned bins[256], prefix, remaining;
    __shared__ unsigned equal[256], greater[256];
    if (!t) {
        prefix = 0;
        remaining = 512;
    }
    __syncthreads();
    unsigned keys[16];
    unsigned span = (p.x + 255)/256;
    for (unsigned j=0; j<span; ++j) {
        unsigned idx = t*span+j;
        keys[j] = idx < p.x ? __float_as_uint(p.a[idx]) : 0;
    }
    unsigned mask = 0;
    for (int bit=24; bit>=0; bit-=8) {
        bins[t] = 0;
        __syncthreads();
        for (unsigned j=0; j<span; ++j) {
            unsigned key = keys[j];
            if (t*span+j < p.x && (key & mask) == prefix)
                atomicAdd(&bins[(key>>bit)&255], 1u);
        }
        __syncthreads();
        if (!t) {
            for (int bin=255; bin>=0; --bin) {
                unsigned n = bins[bin];
                if (remaining <= n) {
                    prefix |= unsigned(bin)<<bit;
                    break;
                }
                remaining -= n;
            }
        }
        mask |= 255u<<bit;
        __syncthreads();
    }
    unsigned e=0, g=0;
    for (unsigned j=0; j<span && t*span+j < p.x; ++j) {
        e += keys[j] == prefix;
        g += keys[j] > prefix;
    }
    equal[t]=e;
    greater[t]=g;
    __syncthreads();
    for (unsigned step=1; step<256; step*=2) {
        unsigned a = t>=step ? equal[t-step] : 0;
        unsigned b = t>=step ? greater[t-step] : 0;
        __syncthreads();
        equal[t]+=a;
        greater[t]+=b;
        __syncthreads();
    }
    unsigned before=equal[t]-e;
    unsigned out=greater[t]-g + (before < remaining ? before : remaining);
    auto dest = reinterpret_cast<int*>(p.b);
    for (unsigned j=0; j<span && t*span+j < p.x; ++j) {
        if (keys[j] > prefix || (keys[j] == prefix && before++ < remaining))
            dest[out++] = int(t*span+j);
    }
    if (!t) dest[512] = int(p.x);
}

__device__ inline unsigned source_token(Step p, unsigned pos) {
    return p.e ? unsigned(reinterpret_cast<const int*>(p.e)[pos/4])*4 + (pos&3) : pos;
}

// Distribute the causal dot products across position tiles for small
// decode batches. Each wave shares a key across two heads.
extern "C" __global__ void attention_dots(Step p) {
    unsigned end = p.x + blockIdx.y;
    if (end >= 2051) {
        p.e += blockIdx.y * 513;
        end = 2047 + ((end + 1) & 3);
    } else {
        p.e = nullptr;
    }
    unsigned h = (blockIdx.x % 8)*2;
    unsigned pos = (blockIdx.x/8)*8 + threadIdx.x/32, lane = threadIdx.x & 31;
    if (pos > end) return;
    unsigned slot = source_token(p,pos)*512 + (h/8)*256;
    const float* q = p.a + blockIdx.y*8192 + h*512;
    float sum = 0.f, other = 0.f;
    #pragma unroll
    for (unsigned i = lane; i < 256; i += 32) {
        float key = p.b[slot+i];
        sum += q[i]*key;
        other += q[512+i]*key;
    }
    sum = wave_sum(sum);
    other = wave_sum(other);
    if (!lane) {
        p.f[(blockIdx.y*16+h)*2080+pos] = sum * 0.0625f;
        p.f[(blockIdx.y*16+h+1)*2080+pos] = other * 0.0625f;
    }
}

// Share a key and value load across consecutive queries in a KV group.
// Keep per-head dot products and the token order of the scalar reference.
template<unsigned H, bool Separate = false>
__device__ inline void grouped_attention(Step p) {
    unsigned end = p.x + blockIdx.y;
    if (end >= 2051) {
        p.e += blockIdx.y * 513;
        end = 2047 + ((end + 1) & 3);
    } else {
        p.e = nullptr;
    }
    unsigned first = blockIdx.x * H;
    unsigned base = (first / 8)*256, col = threadIdx.x, lane = col & 31;
    const float* q = p.a + blockIdx.y*8192 + first*512;
    float* dest = p.d + blockIdx.y*4096 + first*256;
    __shared__ float scores[H][2051], sums[8];
    float den[H], result[H] = {};
    if constexpr (Separate) {
        for (unsigned pos = col; pos <= end; pos += 256)
            scores[0][pos] = p.f[(blockIdx.y*16+first)*2080+pos];
    } else {
        for (unsigned pos = col/32; pos <= end; pos += 8) {
            float dots[H] = {};
            unsigned slot = source_token(p,pos)*512 + base;
            #pragma unroll
            for (unsigned i = lane; i < 256; i += 32) {
                float key = p.b[slot+i];
                #pragma unroll
                for (unsigned h=0; h<H; ++h) dots[h] += q[512*h+i]*key;
            }
            #pragma unroll
            for (unsigned h=0; h<H; ++h) {
                float dot = wave_sum(dots[h]);
                if (!lane) scores[h][pos] = dot * 0.0625f;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned h=0; h<H; ++h) {
        float maximum = -__builtin_inff();
        for (unsigned pos = col; pos <= end; pos += 256) maximum = fmaxf(maximum, scores[h][pos]);
        for (int j = 16; j; j >>= 1) maximum = fmaxf(maximum, __shfl_down(maximum,j,32));
        if (!lane) sums[col/32] = maximum;
        __syncthreads();
        if (col < 32) {
            float z = col < 8 ? sums[col] : -__builtin_inff();
            for (int j = 16; j; j >>= 1) z = fmaxf(z, __shfl_down(z,j,32));
            if (!col) sums[0] = z;
        }
        __syncthreads();
        maximum = sums[0];
        __syncthreads();
        float denom = 0;
        for (unsigned pos = col; pos <= end; pos += 256) {
            float z = expf(scores[h][pos] - maximum);
            scores[h][pos] = z;
            denom += z;
        }
        den[h] = block_sum(denom, sums);
    }
    unsigned pos = 0;
    if constexpr (H == 1) {
        // Fetch a full strip before the dependent accumulation chain.
        // Each indexed group is four consecutive tokens. Keep the final
        // partial strip on the scalar path to respect the causal boundary.
        constexpr unsigned Strip = Separate ? 32 : 16;
        for (; pos+Strip-1 <= end; pos+=Strip) {
            float values[Strip];
            #pragma unroll
            for (unsigned j = 0; j < Strip; j += 4) {
                unsigned start = source_token(p,pos+j)*512 + base + col;
                #pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                    values[j+r] = p.c[start+r*512];
            }
            #pragma unroll
            for (unsigned j = 0; j < Strip; ++j)
                result[0] += scores[0][pos+j]*values[j];
        }
    }
    #pragma unroll 4
    for (; pos <= end; ++pos) {
        float value = p.c[source_token(p,pos)*512 + base + col];
        #pragma unroll
        for (unsigned h=0; h<H; ++h) result[h] += scores[h][pos]*value;
    }
    #pragma unroll
    for (unsigned h=0; h<H; ++h)
        dest[256*h+col] = result[h]/den[h]*sigmoid(q[h*512+256+col]);
}
extern "C" __global__ void attention_values(Step p) { grouped_attention<1,true>(p); }
extern "C" __global__ void attention2(Step p) { grouped_attention<2>(p); }
extern "C" __global__ void attention(Step p) { grouped_attention<1>(p); }

// Deterministic top eight, lower expert ID breaking equal logits.
// Keep eight candidates per lane. One wave per input, ties go to lower IDs.
__device__ inline void route_top(Step p) {
    unsigned lane = threadIdx.x;
    if (lane >= 32) return;
    const float* values = p.a + blockIdx.y * 256;
    int* ids = reinterpret_cast<int*>(p.b) + blockIdx.y * 8;
    float* weights = p.c + blockIdx.y * 8;
    float score[8];
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) score[j] = values[lane + j*32];
    float peak = 0.f, denom = 0.f, own = 0.f;
    for (unsigned r = 0; r < 8; ++r) {
        float v = score[0];
        unsigned index = lane;
        #pragma unroll
        for (unsigned j = 1; j < 8; ++j) {
            if (score[j] > v) {
                index = lane + j*32;
                v = score[j];
            }
        }
        #pragma unroll
        for (unsigned d = 16; d; d >>= 1) {
            float other = __shfl_xor(v, d, 32);
            unsigned id = __shfl_xor(index, d, 32);
            if (other > v || (other == v && id < index)) {
                index = id;
                v = other;
            }
        }
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            if (index == lane + j*32) score[j] = -__builtin_inff();
        if (!r) peak = v;
        float w = expf(v - peak);
        denom += w;
        if (lane == r) {
            ids[lane] = index;
            own = w;
        }
    }
    if (lane < 8) weights[lane] = own / denom;
}

extern "C" __global__ void route(Step p) { route_top(p); }

// Block zero routes with one wave and scores the shared expert with
// another. Four independent blocks prepare the two input rotations.
extern "C" __global__ void route_scale(Step p) {
    if (blockIdx.x) {
        bool shared = blockIdx.x >= 3;
        const _Float16* left = reinterpret_cast<const _Float16*>(shared ? p.i : p.g);
        float* output = (shared ? p.j : p.h) + blockIdx.y*2048;
        unsigned lane = threadIdx.x&31;
        unsigned base = ((blockIdx.x-1)%2)*1024 + (threadIdx.x/32)*128 + lane;
        float a[4];
        #pragma unroll
        for (unsigned j=0; j<4; j++) a[j] = p.d[blockIdx.y*2048+base+32*j]*float(left[base+32*j]);
        hadamard(a);
        #pragma unroll
        for (unsigned j=0; j<4; j++) output[base+32*j] = a[j]*0.08838834764831844f;
        return;
    }
    if (threadIdx.x < 32) route_top(p);
    else if (threadIdx.x < 64) {
        unsigned lane = threadIdx.x&31;
        float sum = 0.f;
        #pragma unroll 16
        for (unsigned j = lane; j < 2048; j += 32)
            sum = fmaf(p.d[blockIdx.y*2048+j],q4c(p.e,j,2048),sum);
        sum = wave_sum(sum);
        if (!lane) p.f[blockIdx.y] = sum;
    }
}

// For five to seven rows the route list no longer fits a wave32 ballot.
// Match across both halves, then let every fourth matching lane emit a
// group of up to four byte-sized, one-based route indices. Zero is padding.
extern "C" __global__ void window_plan(Step p) {
    unsigned lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    auto selection = reinterpret_cast<const unsigned*>(p.a);
    auto plan = reinterpret_cast<unsigned*>(p.b);
    unsigned a = lane < 8*p.t ? selection[lane] : 256;
    unsigned b = lane+32 < 8*p.t ? selection[lane+32] : 256;
    #pragma unroll
    for (unsigned group = 0; group < 64; group += 32) {
        unsigned needle = group ? b : a;
        unsigned lo = unsigned(__ballot(a < 256));
        unsigned hi = unsigned(__ballot(b < 256));
        #pragma unroll
        for (unsigned bit=1; bit<256; bit*=2) {
            unsigned l = unsigned(__ballot(a & bit));
            unsigned h = unsigned(__ballot(b & bit));
            lo &= (needle & bit) ? l : ~l;
            hi &= (needle & bit) ? h : ~h;
        }
        Index mask = (Index(hi)<<32)|lo;
        unsigned index = lane + group;
        unsigned earlier = __builtin_popcountll(mask & ((Index(1)<<index)-1));
        unsigned pack = 0;
        if (earlier%4 == 0) {
            mask &= ~Index(0)<<index;
            #pragma unroll
            for (unsigned j=0; j<4; j++) {
                if (mask) pack |= (1+unsigned(__builtin_ctzll(mask))) << (8*j);
                mask &= mask-1;
            }
        }
        if (index < p.t*8) plan[index] = pack;
    }
}

// One block can see all 1,024 routes of a 128-token prompt chunk. Each
// expert owns 32 masks. Emit a count and up to three more 10-bit route IDs
// at the leading route, preserving the original per-token output slots.
extern "C" __global__ void prompt_plan(Step p) {
    __shared__ unsigned masks[32][256];
    unsigned i = threadIdx.x;
    auto plan = reinterpret_cast<unsigned*>(p.b);
    unsigned words = (p.t+3)/4;
    for (unsigned j=0; j<words; ++j) masks[j][i] = 0;
    __syncthreads();
    for (unsigned route=i; route<p.t*8; route+=256) {
        unsigned expert = reinterpret_cast<const unsigned*>(p.a)[route];
        if (expert < 256) atomicOr(&masks[route/32][expert], 1u << (route%32));
    }
    __syncthreads();
    unsigned head = 0, count = 0, pack = 0;
    for (unsigned j=0; j<words; ++j) {
        unsigned m = masks[j][i];
        while (m) {
            unsigned id = 32*j + __builtin_ctz(m);
            if (!count) head = id;
            else {
                pack |= id << (10*count-8);
                plan[id] = 0;
            }
            if (++count == 4) {
                // Count zero means four. Later route IDs are strictly positive.
                plan[head] = pack;
                count = pack = 0;
            }
            m &= m-1;
        }
    }
    if (count) plan[head] = pack | count;
}

// Group equal expert IDs among 32 routes without reordering the reduction.
extern "C" __global__ void bundle(Step p) {
    unsigned i = ix(), lane = i & 31;
    bool valid = i < 8*p.t;
    unsigned expert = valid ? reinterpret_cast<const unsigned*>(p.a)[i] : 0;
    unsigned mask = unsigned(__ballot(valid));
    #pragma unroll
    for (unsigned bit=1; bit<256; bit*=2) {
        unsigned ones = unsigned(__ballot(expert & bit));
        mask &= (expert & bit) ? ones : ~ones;
    }
    if (valid) reinterpret_cast<unsigned*>(p.b)[i] = __builtin_ctz(mask)==lane ? mask : 0;
}

// Combine the gate and up transforms directly into the next rotated input.
__device__ inline void activate(Ht4Params p, const _Float16* ur, unsigned start = 0) {
    unsigned route = (blockIdx.x-start) * 2 + threadIdx.x/128;
    unsigned lane = threadIdx.x&31;
    unsigned base = ((threadIdx.x/32)&3)*128 + lane;
    if (!p.experts && route >= p.rows) return;
    unsigned e = p.experts ? unsigned(p.experts[route]) : 0;
    if (e >= p.count) return;
    float gate[4] = {}, up[4] = {};
    #pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
        const float* src = p.partial + (route*8+s)*1024 + base;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            gate[j] += src[32*j];
            up[j] += src[512+32*j];
        }
    }
    hadamard(gate);
    hadamard(up);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned i = base+32*j;
        float g = gate[j] * 0.08838834764831844f * float(p.right[e*1024+i]);
        float u = up[j] * 0.08838834764831844f * float(ur[e*1024+i]);
        gate[j] = silu(g) * u * float(p.left[e*512+i]);
    }
    hadamard(gate);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        p.rotated[route*512+base+32*j] = gate[j] * 0.08838834764831844f;
}

struct ExpertActivation {
    Ht4Params p;
    const _Float16 *down_left, *gate_right, *up_right;
    float* shared;
};
static_assert(sizeof(ExpertActivation) == 136);

extern "C" __global__ void ht4_gate_both(ExpertActivation j) {
    unsigned base = j.p.rows*4;
    if (blockIdx.x < base) {
        activate(j.p,j.p.right+512);
    } else {
        j.p.experts = nullptr;
        j.p.left = j.down_left;
        j.p.right = j.gate_right;
        j.p.rotated = j.shared;
        j.p.partial += base*2*8192;
        activate(j.p,j.up_right,base);
    }
}

extern "C" __global__ void gate_up(Step p) {
    p.a += blockIdx.y * (p.c ? 512 : 8192);
    p.b += blockIdx.y * (p.c ? 512 : 4096);
    if (p.c) p.c += blockIdx.y * 512;
    unsigned i = ix();
    if (p.c) p.c[i] = silu(p.a[i]) * p.b[i];
    else {
        unsigned src = (i / 512)*1024 + (i % 512);
        p.b[i] = silu(p.a[src])*p.a[src+512];
    }
}

extern "C" __global__ void combine_experts(Step p) {
    p.a += blockIdx.y * 16384;
    p.b += blockIdx.y * 8;
    p.c += blockIdx.y * 2048;
    p.d += blockIdx.y * 1;
    p.e += blockIdx.y * 2048;
    unsigned i = ix();
    float sum = p.c[i]*sigmoid(*p.d);
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) sum += p.a[j*2048 + i]*p.b[j];
    p.e[i] = sum;
}

// One wave per routed expert. The first wave adds these to the shared
// projection in route order, retaining the original fp32 scale rounding.
extern "C" __global__ void finish_experts(Step p) {
    unsigned lane = threadIdx.x&31, wave = threadIdx.x>>5;
    unsigned row = blockIdx.y, route = row*8+wave;
    unsigned i = blockIdx.x * 128 + lane;
    __shared__ float tmp[8][128];
    unsigned expert = reinterpret_cast<const unsigned*>(p.g)[route];
    const auto* right = reinterpret_cast<const _Float16*>(p.h);
    float a[4] = {};
    #pragma unroll
    for (unsigned s=0; s<4; ++s) {
        const float* src = p.a + (route*4+s)*2048 + i;
        #pragma unroll
        for (unsigned j=0;j<4;++j) a[j] += src[32*j];
    }
    hadamard(a);
    #pragma unroll
    for (unsigned j=0; j<4; ++j) {
        float s = expert < 256 ? float(right[expert*2048+i+32*j]) : 0.f;
        tmp[wave][lane+32*j] = a[j] * 0.08838834764831844f * s;
    }
    __syncthreads();
    if (wave) return;
    float b[4] = {};
    #pragma unroll
    for (unsigned s=0; s<4; ++s) {
        const float* src = p.c + (row*4+s)*2048 + i;
        #pragma unroll
        for (unsigned j=0;j<4;++j) b[j] += src[32*j];
    }
    hadamard(b);
    float gate = sigmoid(p.d[row]);
    const _Float16* scale = reinterpret_cast<const _Float16*>(p.f);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = i + 32*j;
        float sum = b[j] * 0.08838834764831844f * float(scale[col]) * gate;
        #pragma unroll
        for (unsigned e = 0; e < 8; ++e) sum += tmp[e][lane+32*j]*p.b[row*8+e];
        p.e[row*2048+col] = sum;
    }
}
