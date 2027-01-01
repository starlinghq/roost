// Optional Qwen4 single-block MTP. Shift the target residuals one token
// behind the embedding, retaining the last accepted residual between chunks.
extern "C" __global__ void mtp_embed(Step p) {
    unsigned i = ix(), row = blockIdx.y;
    p.b[row*2048 + i] = q4c(p.a, unsigned(p.c[row])*2048 + i, 248320*2048);
}

extern "C" __global__ void mtp_shift(Step p) {
    unsigned i = ix(), row = blockIdx.y;
    p.c[row*8192+i] = p.x && !row ? p.b[i] : p.a[(row-p.x)*8192+i];
}

extern "C" __global__ void mtp_carry(Step p) {
    unsigned i = ix();
    p.b[i] = p.a[p.x*8192+i];
}

// Project the normalized embedding once per position and normalized trunk
// hidden separately for each of the four streams.
extern "C" __global__ void mtp_fc(Step p) {
    unsigned j = ix()/32, channel = j%2048;
    unsigned row = blockIdx.y;
    float value = j < 8192
        ? affine<2048>(p.a + row*8192 + (j/2048)*2048, p.b, channel)
        : affine<2048>(p.c + row*2048, p.d, channel);
    if (!(threadIdx.x & 31)) {
        if (j < 8192) p.e[row*8192+j] = value;
        else p.f[row*2048+channel] = value;
    }
}

extern "C" __global__ void mtp_add(Step p) {
    unsigned i = ix(), row = blockIdx.y;
    p.a[row*8192+i] += p.b[row*2048 + i%2048];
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
}

// Confidence is a scheduling hint only. The target still verifies every ID.
extern "C" __global__ void draft_confidence(Step p) {
    unsigned i = threadIdx.x;
    __shared__ float sums[8];
    unsigned best = reinterpret_cast<const unsigned*>(p.b)[0];
    if (best >= p.x) {
        if (!i) p.b[1] = 0.f;
        return;
    }
    float maximum = p.a[best];
    float mass = 0.f;
    for (unsigned j=i; j<p.x; j+=256) mass += __expf(p.a[j]-maximum);
    mass = block_sum(mass, sums);
    if (!i) p.b[1] = 1.f/mass;
}
