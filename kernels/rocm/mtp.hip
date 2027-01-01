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
    const unsigned char* w = reinterpret_cast<const unsigned char*>(p.b) + channel*2176;
    const _Float16* dm = reinterpret_cast<const _Float16*>(w + 2048);
    float sum[4] = {};
    #pragma unroll 4
    for (unsigned start = 0; start < 2048; start += 64) {
        unsigned j = start + 2*lane;
        float m = dm[start/32 + 1], d = dm[start/32];
        float a = fmaf(float(w[j]), d, m), b = fmaf(float(w[j+1]), d, m);
        #pragma unroll
        for (unsigned t=0; t<4; ++t) {
            unsigned off = (row*4+t)*2048 + j;
            sum[t] = fmaf(p.a[off], a, sum[t]);
            sum[t] = fmaf(p.a[off+1], b, sum[t]);
        }
    }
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

template<unsigned K, unsigned N>
__device__ inline void mtp_routed(Step p) {
    unsigned r = blockIdx.y, j = ix()/32, lane = threadIdx.x & 31;
    unsigned expert = reinterpret_cast<const unsigned*>(p.d)[8*r + j/N];
    if (expert >= 256) return;
    const float* x = p.a + (K == 2048 ? r : (8*r + j/N))*K;
    unsigned base = (expert*N + j%N)*K;
    float s = 0.f;
    #pragma unroll 8
    for (unsigned i = lane; i < K; i += 32)
        s = fmaf(x[i], q4c(p.b,base+i,256*K*N), s);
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
extern "C" __global__ void top_one(Step p) {
    __shared__ float peaks[8];
    __shared__ int ids[8];
    unsigned lane = threadIdx.x & 31, wave = threadIdx.x/32, row = blockIdx.y;
    float best = -__builtin_inff();
    int id = -1;
    for (unsigned j = ix(); j < p.x; j += gridDim.x*256) {
        unsigned idx = row*p.x+j;
        int token = p.b ? reinterpret_cast<int*>(p.b)[idx] : int(j);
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
    if (p.e) {
        __shared__ float mass_sums[8];
        __shared__ float peak;
        if (!threadIdx.x) peak = best;
        __syncthreads();
        float mass = 0.f;
        for (unsigned j = ix(); j < p.x; j += gridDim.x*256) {
            float term = __expf(p.a[j] - peak);
            mass += p.b ? term*p.e[256+j] : term;
        }
        mass = block_sum(mass, mass_sums);
        if (!threadIdx.x) {
            if (p.b) p.d[1] = 1.f/mass;
            else p.e[256+blockIdx.x] = __builtin_isfinite(peak) ? mass : 0.f;
        }
    }
}
