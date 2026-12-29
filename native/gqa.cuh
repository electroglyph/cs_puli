#pragma once
// Each block handles 16 query heads sharing one KV head. Four warps
// stream disjoint 16-token stripes and combine their online softmax states.
template <bool Split> __global__ void groupedAttention(float *X, const uint *C, const uint *M, Args p) {
    // Single-token decode spreads the context across independent
    // one-warp blocks. Prefill reduces four warps within each block.
    constexpr uint S = Split ? 1 : 4;
    constexpr float scale = 0.1275174308246f; // log2(e)/sqrt(128)
    uint t = blockIdx.y, head = blockIdx.x % 2;
    uint warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    uint endPos = POS + 1;
    uint first = p.a && endPos > 2048 ? endPos - 2048 : 0;
    if constexpr (Split) {
        uint span = (endPos - first + 16 * p.g - 1) / (16 * p.g) * 16;
        first += blockIdx.x / 2 * span;
        endPos = min(endPos, first + span);
    }
    uint query = p.c + t * 4096 + head * 2048 + row * 128 + pair * 2;
    uint4 q[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        uint base = query + k * 16;
        q[k] = make_uint4(packPair(X[base], X[base + 1]), packPair(X[base + 1024], X[base + 1025]),
                          packPair(X[base + 8], X[base + 9]), packPair(X[base + 1032], X[base + 1033]));
    }
    // Reuse V tile storage for FP32 numerators after every warp finishes.
    __shared__ union {
        uint tile[S][16][72];
        float4 sums[S][16][32];
    } memory;
    __shared__ float2 maxima[S][8], denoms[S][8];
    auto &tile = memory.tile[warp];
    float4 result[16] = {};
    float2 maximum = make_float2(-1e30f, -1e30f), total = make_float2(0, 0);
    for (uint base = first + warp * 16; base < endPos; base += 16 * S) {
        uint n = min(16u, endPos - base);
        uint a = CACHE(base + min(n - 1, row)) + head * 64;
        uint b = CACHE(base + min(n - 1, row + 8)) + head * 64;
        float4 lo = {}, hi = {};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            uint i = k * 8 + pair;
            mma(lo, q[k].x, q[k].y, q[k].z, q[k].w, C[a + i], C[a + i + 4]);
            mma(hi, q[k].x, q[k].y, q[k].z, q[k].w, C[b + i], C[b + i + 4]);
            tile[row][i] = C[a + 128 + i];
            tile[row][i + 4] = C[a + 132 + i];
            tile[row + 8][i] = C[b + 128 + i];
            tile[row + 8][i + 4] = C[b + 132 + i];
        }
        uint id = pair * 2;
        if (id >= n)
            lo.x = lo.z = -1e30f;
        if (id + 1 >= n)
            lo.y = lo.w = -1e30f;
        if (id + 8 >= n)
            hi.x = hi.z = -1e30f;
        if (id + 9 >= n)
            hi.y = hi.w = -1e30f;
        float2 peak = make_float2(fmaxf(fmaxf(lo.x, lo.y), fmaxf(hi.x, hi.y)),
                                  fmaxf(fmaxf(lo.z, lo.w), fmaxf(hi.z, hi.w)));
#pragma unroll
        for (int h = 1; h <= 2; h *= 2) {
            peak.x = fmaxf(peak.x, __shfl_xor_sync(0xffffffff, peak.x, h));
            peak.y = fmaxf(peak.y, __shfl_xor_sync(0xffffffff, peak.y, h));
        }
        peak.x = fmaxf(peak.x, maximum.x);
        peak.y = fmaxf(peak.y, maximum.y);
        float ax = exp2f((maximum.x - peak.x) * scale), ay = exp2f((maximum.y - peak.y) * scale);
        maximum = peak;
        lo.x = exp2f((lo.x - peak.x) * scale);
        lo.y = exp2f((lo.y - peak.x) * scale);
        hi.x = exp2f((hi.x - peak.x) * scale);
        hi.y = exp2f((hi.y - peak.x) * scale);
        lo.z = exp2f((lo.z - peak.y) * scale);
        lo.w = exp2f((lo.w - peak.y) * scale);
        hi.z = exp2f((hi.z - peak.y) * scale);
        hi.w = exp2f((hi.w - peak.y) * scale);
        total.x = total.x * ax + (lo.x + lo.y + hi.x + hi.y);
        total.y = total.y * ay + (lo.z + lo.w + hi.z + hi.w);
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 16; k += 2) {
            // Load two adjacent 16x8 V fragments and transpose in hardware.
            // Padding to 72 words keeps each row 16-byte aligned.
            uint a = __cvta_generic_to_shared(&tile[lane % 16][k * 4 + lane / 16 * 4]);
            uint v[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                         : "r"(a)
                         : "memory");
#pragma unroll
            for (int d = 0; d < 2; d++) {
                float4 &r = result[k + d];
                r.x *= ax;
                r.y *= ax;
                r.z *= ay;
                r.w *= ay;
                mma(r, packPair(lo.x, lo.y), packPair(lo.z, lo.w), packPair(hi.x, hi.y),
                    packPair(hi.z, hi.w), v[d * 2], v[d * 2 + 1]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int h = 1; h <= 2; h *= 2) {
        total.x += __shfl_xor_sync(0xffffffff, total.x, h);
        total.y += __shfl_xor_sync(0xffffffff, total.y, h);
    }
    if constexpr (Split) {
        // Store an unnormalized FP32 numerator, maximum and denominator
        // per head. The generic merge expects natural-log score units.
        uint dst = p.f + ((t * 32 + head * 16 + row) * p.g + blockIdx.x / 2) * 130;
        uint high = dst + 8 * p.g * 130;
        if (pair == 0) {
            X[dst + 128] = maximum.x * 0.08838834764831845f;
            X[dst + 129] = total.x;
            X[high + 128] = maximum.y * 0.08838834764831845f;
            X[high + 129] = total.y;
        }
#pragma unroll
        for (int k = 0; k < 16; k++) {
            uint i = k * 8 + pair * 2;
            X[dst + i] = result[k].x;
            X[dst + i + 1] = result[k].y;
            X[high + i] = result[k].z;
            X[high + i + 1] = result[k].w;
        }
        return;
    }
    if (pair == 0) {
        maxima[warp][row] = maximum;
        denoms[warp][row] = total;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; k++)
        memory.sums[warp][k][lane] = result[k];
    float2 top = maximum;
#pragma unroll
    for (int w = 0; w < S; w++) {
        top.x = fmaxf(top.x, maxima[w][row].x);
        top.y = fmaxf(top.y, maxima[w][row].y);
    }
    float2 z[S];
    total = make_float2(0, 0);
#pragma unroll
    for (int w = 0; w < S; w++) {
        z[w] = make_float2(exp2f((maxima[w][row].x - top.x) * scale),
                           exp2f((maxima[w][row].y - top.y) * scale));
        total.x += denoms[w][row].x * z[w].x;
        total.y += denoms[w][row].y * z[w].y;
    }
    __syncthreads();
#pragma unroll
    for (int k = warp; k < 16; k += S) {
        uint i = query - p.c + 8 * k;
        float4 r = {};
#pragma unroll
        for (int w = 0; w < S; w++) {
            float4 y = memory.sums[w][k][lane];
            r.x += y.x * z[w].x;
            r.y += y.y * z[w].x;
            r.z += y.z * z[w].y;
            r.w += y.w * z[w].y;
        }
        X[p.e + i] = r.x / total.x / (1.f + expf(-X[p.d + i]));
        X[p.e + i + 1] = r.y / total.x / (1.f + expf(-X[p.d + i + 1]));
        X[p.e + i + 1024] = r.z / total.y / (1.f + expf(-X[p.d + i + 1024]));
        X[p.e + i + 1025] = r.w / total.y / (1.f + expf(-X[p.d + i + 1025]));
    }
}
