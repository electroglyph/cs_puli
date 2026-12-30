#pragma once
// The 512-wide Walsh-Hadamard transform factors into a 32-point warp
// butterfly and a 16-point register butterfly. No block synchronization.
__global__ void rotate(const uint *__restrict__ W, float *X, Args p) {
    bool ternary = p.g != 0;
    if (p.i) {
        uint section = blockIdx.x / 13;
        ternary = section < 2;
        p.b += p.h * section;
        p.d = section == 0 ? p.d : section == 1 ? p.e : section == 2 ? p.f : p.g;
        p.h = 0;
    }
    auto tiles = reinterpret_cast<uint *>(X + p.b);
    uint lane = threadIdx.x, base = (p.i ? blockIdx.x % 13 : blockIdx.x) * 512;
    uint offset = blockIdx.y * p.c + base;
    float a[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        int j = i * 32 + lane;
        float z = X[p.a + offset + j];
        if (p.h) {
            float gate = X[p.h + offset + j];
            z *= gate / (1.f + expf(-gate));
        }
        a[i] = z * HALF(p.d, base + j);
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float other = __shfl_xor_sync(0xffffffff, a[i], h);
            a[i] = other + ((lane & h) ? -a[i] : a[i]);
        }
    }
#pragma unroll
    for (int h = 1; h < 16; h *= 2) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            if (!(i & h)) {
                float y = a[i + h];
                a[i + h] = a[i] - y;
                a[i] += y;
            }
    }
    constexpr float f = 0.04419417382415922f;
    {
        // One lane owns 16 adjacent values. Transpose the warp register
        // block through padded shared storage and pack (k,k+8) as half2.
        __shared__ float sw[16][33];
#pragma unroll
        for (int i = 0; i < 16; i++)
            sw[i][lane] = a[i] * f;
        __syncwarp();
        auto dst = reinterpret_cast<uint *>(X + p.b) + offset / 2;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            uint col = (lane % 2) * 16 + i;
            uint v = packPair(sw[lane / 2][col], sw[lane / 2][col + 8]);
            if (ternary && gridDim.y == 1)
                dst[lane * 8 + i] = v;
            else if (!ternary && p.i && gridDim.y <= 2)
                dst[i * 32 + lane] = v;
            else {
                uint t = blockIdx.y;
                tiles[(t / 8) * 4 * p.c + base * 4 + (lane / 4) * 256 + (i / 4) * 128 +
                      ((t % 8) * 4 + lane % 4) * 4 + i % 4] = v;
            }
        }
    }
}
__device__ __forceinline__ float reduceSum(float v) {
#pragma unroll
    for (int h = 16; h > 0; h /= 2)
        v += __shfl_down_sync(0xffffffff, v, h);
    return v;
}
template <bool Fused> __global__ void rms(const uint *W, float *X, const uint *M, Args p) {
    uint t = blockIdx.x, l = threadIdx.x;
    uint src = p.a + ((p.d & 4) ? M[t * 4 + 3] : t) * 6656, dst = p.b + t * 6656;
    // Issue reads for the residual and both scale vectors before the first
    // reduction. The fused path holds all four vectors in registers.
    float a[13], residual[13], weight[13], next[13], sum = 0;
#pragma unroll
    for (int i = 0; i < 13; i++) {
        uint j = l + i * 512;
        a[i] = X[src + j];
        sum = fmaf(a[i], a[i], sum);
        if (Fused) {
            residual[i] = X[dst + j];
            weight[i] = 1.f + bitsFloat(READ16(p.c, j) << 16);
            next[i] = 1.f + bitsFloat(READ16(p.e, j) << 16);
        }
    }
    __shared__ float s[32];
    sum = reduceSum(sum);
    if (!(l % 32))
        s[l / 32] = sum;
    __syncthreads();
    float all = reduceSum((l % 32) < 16 ? s[l % 32] : 0.f);
    float scale = rsqrtf(__shfl_sync(0xffffffff, all, 0) * (1.f / 6656) + ((p.d & 2) ? 1.e-8f : 1.e-5f));
#pragma unroll
    for (int i = 0; i < 13; i++) {
        uint j = l + i * 512;
        float w = Fused ? weight[i] : p.c ? bitsFloat(READ16(p.c, j) << 16) + float(p.d & 1) : 1.0f;
        a[i] = a[i] * scale * w + (Fused ? residual[i] : ((p.d & 2) ? X[dst + j] : 0.f));
        X[dst + j] = a[i];
    }
    if (Fused) {
        sum = 0;
#pragma unroll
        for (int i = 0; i < 13; i++)
            sum = fmaf(a[i], a[i], sum);
        sum = reduceSum(sum);
        if (!(l % 32))
            s[16 + l / 32] = sum;
        __syncthreads();
        all = reduceSum((l % 32) < 16 ? s[16 + l % 32] : 0.f);
        scale = rsqrtf(__shfl_sync(0xffffffff, all, 0) * (1.f / 6656) + 1.e-5f);
#pragma unroll
        for (int i = 0; i < 13; i++) {
            uint j = l + i * 512;
            X[src + j] = a[i] * scale * next[i];
        }
    }
}
// Turn offset-binary trits into half sign and exponent bits. Pairs of
// values eight positions apart become { -2, 0, 2 } with a shift and mask.
__device__ __forceinline__ uint recode(uint q) {
    return (~q & 0x55555555u) | (~(q | (q << 1)) & 0xaaaaaaaau);
}
__device__ __forceinline__ half2 pairBits(uint v) {
    return __halves2half2(__ushort_as_half(v & 0xffffu), __ushort_as_half(v >> 16));
}
__device__ __forceinline__ half2 tritPair(uint q, int i) {
    return pairBits((q << (14 - i * 2)) & 0xc000c000u);
}
// The table covers all 256 block scales and their four gain codes.
// Each metadata word describes two rows in one 16 x 64 weight tile.
constexpr int factorCount = 256 * 4;
__device__ __forceinline__ uint factorIndex(uint word, int lane) {
    return (((word >> 8) & 255) * 4) + ((word >> (2 * (lane % 4))) & 3);
}
__device__ __forceinline__ float factor(const uint *W, uint word, int lane) {
    return __uint_as_float(W[256 + factorIndex(word, lane)]);
}
__global__ void packFactors(uint *W) {
    int i = blockIdx.x * 256 + threadIdx.x;
    uint bits = __half_as_ushort(__float2half_rn(__uint_as_float(W[256 + i]) * 0.5f));
    W[i - factorCount] = bits | (bits << 16);
}
__device__ __forceinline__ half2 packedFactor(const uint *W, uint word, int lane) {
    return pairBits((W - factorCount)[factorIndex(word, lane)]);
}
// Interleave nibbles k and k+8 in opposite halves of each word.
__device__ __forceinline__ uint2 interleave(uint2 q) {
    return make_uint2(__byte_perm(q.x, q.y, 0x5410), __byte_perm(q.x, q.y, 0x7632));
}
__global__ void interleaveQuad(uint2 *data) {
    uint j = blockIdx.x * 256 + threadIdx.x;
    data[j] = interleave(data[j]);
}
// A warp reads all 16 channels of a 64-input Q4 tile in one
// contiguous range. Pair rows r and r+8 to match MMA's two output fragments.
__global__ void tileQ4(const uint2 *codes, const uint *scales, uint4 *dst, uint *meta, uint groups) {
    uint i = blockIdx.x * 256 + threadIdx.x;
    uint row = i / (32 * groups) * 16 + (i / 4) % 8;
    uint j = row * groups * 4 + (i / 32) % groups * 4 + i % 4;
    uint2 a = interleave(codes[j]), b = interleave(codes[j + 32 * groups]);
    dst[i] = make_uint4(a.x, a.y, b.x, b.y);
    if (i % 4 == 0) {
        uint k = j / 4;
        meta[i / 4] = __byte_perm(scales[k / 2], scales[k / 2 + 4 * groups], k % 2 ? 0x7632 : 0x5410);
    }
}
__device__ __forceinline__ half2 quadPair(uint2 q, int i) {
    uint w = ((i < 4 ? q.x : q.y) >> ((i % 4) * 4)) & 0xf000fu;
    // FP16 has half-unit spacing at 512, so the Q4 midpoint is exact.
    return __hsub2(pairBits((w << 1) | 0x60006000u), __float2half2_rn(519.5f));
}
// One thread block per K/V channel for one or two rows.
template <int N>
__global__ void quadDot(const uint *__restrict__ W, const uint *__restrict__ x, float *out, Args p,
                        Args other = {}) {
    if (blockIdx.y) {
        x = x - p.a + other.a;
        out = out - p.b + other.b;
        p = other;
    }
    uint lane = threadIdx.x % 32;
    uint row = blockIdx.x;
    float sum[N] = {};
#pragma unroll 2
    for (uint i = threadIdx.x; i < 416; i += 128) {
        uint j = row * 416 + i;
        uint2 codes = reinterpret_cast<const uint2 *>(W + p.e)[j];
        float f = HALF(p.f, j / 4);
        half2 weights[8];
#pragma unroll
        for (int k = 0; k < 8; k++)
            weights[k] = quadPair(codes, k);
#pragma unroll
        for (int n = 0; n < N; n++) {
            half2 a = __float2half2_rn(0), b = a;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint pos = n * 3328 + (i - lane) * 8 + k * 32 + lane;
                a = __hfma2(weights[k], pairBits(x[pos]), a);
                b = __hfma2(weights[k + 1], pairBits(x[pos + 32]), b);
            }
            float2 d = __half22float2(__hadd2(a, b));
            sum[n] += (d.x + d.y) * f;
        }
    }
    __shared__ float partial[N][4];
#pragma unroll
    for (int n = 0; n < N; n++) {
        float val = reduceSum(sum[n]);
        if (!lane)
            partial[n][threadIdx.x / 32] = val;
    }
    __syncthreads();
    if (threadIdx.x < N) {
        int n = threadIdx.x;
        out[n * p.d + row] = (partial[n][0] + partial[n][1]) + (partial[n][2] + partial[n][3]);
    }
}
template <bool ternary, bool draft> __device__ __forceinline__ uint scaledPair(uint2 q, half2 f, int i) {
    half2 w;
    if constexpr (draft) {
        // The symmetric draft matrix has an integer zero point after the
        // loader biases the signed nibbles. Target Q4 uses a half step.
        uint v = ((i < 4 ? q.x : q.y) >> ((i % 4) * 4)) & 0xf000fu;
        w = __hsub2(pairBits(v | 0x64006400u), __float2half2_rn(1032.f));
    } else
        w = ternary ? tritPair(q.x, i) : quadPair(q, i);
    half2 h = __hmul2(w, f);
    return __half_as_ushort(h.x) | (uint(__half_as_ushort(h.y)) << 16);
}
__device__ __forceinline__ void mma(float4 &a, uint u, uint v, uint w, uint z, uint x, uint y) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
                 : "r"(u), "r"(v), "r"(w), "r"(z), "r"(x), "r"(y));
#else
#error "Build the CUDA backend for SM80 or newer"
#endif
}

enum class Projection { Ternary, KV, Head, Draft };
// Each warp multiplies 16*R output channels by 8*T token rows.
// Four consecutive K16 MMA instructions consume one packed group per lane.
// Activation pairs have the same K permutation as the ternary weight pairs.
template <int T, Projection kind, int R, bool Prefill, bool Pair = false>
__device__ __forceinline__ void multiplyTiles(const uint *__restrict__ W, const uint *__restrict__ x,
                                              float *__restrict__ out, Args p) {
    uint lane = threadIdx.x % 32;
    constexpr bool ternary = kind == Projection::Ternary;
    // With two fragments per warp the grid visits token tiles first.
    uint xTile = R == 2 ? blockIdx.y : blockIdx.x;
    uint yTile = R == 2 ? blockIdx.x : blockIdx.y;
    // Let the compiler schedule the larger grids separately. A fixed
    // channel stride performs better on the small decode grids.
    uint stride = Prefill ? blockDim.x / 2 : 64;
    uint ch = xTile * stride * R + (threadIdx.x / 32) * 16 * R + lane / 4;
    if constexpr (Pair)
        yTile -= yTile >= gridDim.y / 2 ? gridDim.y / 2 : 0;
    uint token = yTile * T * 8;
    float4 acc[R][T] = {};
#pragma unroll(R == 2 ? 4 : 1)
    for (uint b = blockIdx.z; b < p.c / 64; b += gridDim.z) {
        uint2 us[R], vs[R];
        half2 fs[R], hs[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint row = ch + r * 16;
            uint index = (row / 16) * (p.c / 2) + b * 32 + lane;
            auto &u = us[r], &v = vs[r];
            auto &f = fs[r], &h = hs[r];
            if constexpr (ternary) {
                uint2 z = reinterpret_cast<const uint2 *>(W + p.e)[index];
                u = make_uint2(z.x, 0);
                v = make_uint2(z.y, 0);
                uint info = W[p.f + (row / 16) * (p.c / 8) + b * 8 + lane / 4];
                // The 9–16 row projection runs faster with conversion
                // in registers. Other tiles use prepacked scale pairs.
                if constexpr (T == 2) {
                    f = __float2half2_rn(factor(W, info, lane) * 0.5f);
                    h = __float2half2_rn(factor(W, info >> 16, lane) * 0.5f);
                } else {
                    f = packedFactor(W, info, lane);
                    h = packedFactor(W, info >> 16, lane);
                }
            } else if constexpr (kind == Projection::Head || kind == Projection::Draft) {
                uint4 q = reinterpret_cast<const uint4 *>(W + p.e)[index];
                u = make_uint2(q.x, q.y);
                v = make_uint2(q.z, q.w);
                half2 scales = pairBits(W[p.f + index / 4]);
                f = __low2half2(scales);
                h = __high2half2(scales);
            } else {
                uint j = row * (p.c / 16) + b * 4 + lane % 4, k = j + p.c / 2;
                auto packed = reinterpret_cast<const uint2 *>(W + p.e);
                u = packed[j];
                v = packed[k];
                f = __float2half2_rn(HALF(p.f, j / 4));
                h = __float2half2_rn(HALF(p.f, k / 4));
            }
        }
#pragma unroll
        for (int pair = 0; pair < 8; pair += 4) {
            uint a[R][8];
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    a[r][i * 2] = scaledPair<ternary, kind == Projection::Draft>(us[r], fs[r], pair + i);
                    a[r][i * 2 + 1] = scaledPair<ternary, kind == Projection::Draft>(vs[r], hs[r], pair + i);
                }
            }
#pragma unroll
            for (int n = 0; n < T; n++) {
                uint start = token + 8 * n;
                uint off = start * (p.c / 2) + b * 256 + pair * 32 + lane * 4;
                uint4 z = *reinterpret_cast<const uint4 *>(x + off);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    mma(acc[r][n], a[r][0], a[r][1], a[r][2], a[r][3], z.x, z.y);
                    mma(acc[r][n], a[r][4], a[r][5], a[r][6], a[r][7], z.z, z.w);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        uint row = ch + r * 16;
#pragma unroll
        for (int n = 0; n < T; n++) {
            uint col = token + n * 8 + lane % 4 * 2;
            if (col < p.i) {
                uint z = blockIdx.z;
                if constexpr (Pair)
                    z = z * 2 + (blockIdx.y >= gridDim.y / 2);
                uint dst = (z * p.i + col) * p.d + row;
                float r0 = ternary ? HALF(p.h, row) : 1.f, r1 = ternary ? HALF(p.h, row + 8) : 1.f;
                out[dst] = acc[r][n].x * r0;
                out[dst + 8] = acc[r][n].z * r1;
                if (col + 1 < p.i) {
                    out[dst + p.d] = acc[r][n].y * r0;
                    out[dst + p.d + 8] = acc[r][n].w * r1;
                }
            }
        }
    }
}
template <int T, Projection kind = Projection::Ternary, int R = 1>
__global__ void packedGemm(const uint *__restrict__ W, const uint *__restrict__ x, float *__restrict__ out,
                           Args p) {
    multiplyTiles<T, kind, R, false>(W, x, out, p);
}
// Limiting the block size improves prefill instruction scheduling here,
// but applying the same bounds to the decode kernels costs throughput.
template <int T>
__global__ __launch_bounds__(128, 1) void prefillGemm(const uint *__restrict__ W,
                                                      const uint *__restrict__ x, float *__restrict__ out,
                                                      Args p) {
    multiplyTiles<T, Projection::Ternary, 2, true>(W, x, out, p);
}
// Give both 256-channel projections a single grid. grid.y spans all
// key tiles followed by all value tiles. Each split writes both matrices.
template <int T>
__global__ void pairedKVProduct(const uint *__restrict__ W, const uint *__restrict__ x,
                                float *__restrict__ out, Args k, Args v) {
    bool second = blockIdx.y >= gridDim.y / 2;
    Args p = second ? v : k;
    multiplyTiles<T, Projection::KV, 1, false, true>(W, x + p.a, out, p);
}
__global__ void mergeKV(const float *partial, float *work, Args k, Args v, uint splits) {
    uint j = blockIdx.x * 256 + threadIdx.x;
    uint size = k.i * 256;
    float sum = 0;
    for (uint i = 0; i < splits; i++)
        sum += partial[i * size * 2 + j];
    work[j < size ? k.b + j : v.b + j - size] = sum;
}
__global__ void mergeK(const float *partial, float *out, uint size, uint splits) {
    uint j = blockIdx.x * 256 + threadIdx.x;
    if (j >= size)
        return;
    float sum = 0;
    for (uint i = 0; i < splits; i++)
        sum += partial[i * size + j];
    out[j] = sum;
}

// Each thread converts 16 digits. Recover the base-3 byte position from the
// original flattened index, including groups crossing matrix row boundaries.
__global__ void convertPack(const uint *input, uint *dst, uint K, uint n) {
    uint id = blockIdx.x * 256 + threadIdx.x;
    if (id >= K * n / 16)
        return;
    uint row = id / (K / 16), i = id % (K / 16);
    uint start = id * 16;
    uint v = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        uint byte = start / 5 + k;
        uint code = (((input[byte / 4] >> ((byte % 4) * 8)) & 255));
#pragma unroll
        for (int digit = 0; digit < 5; digit++) {
            int shift = 2 * (5 * k + digit - int(start % 5));
            if (shift >= 0 && shift < 32)
                v |= (code % 3) << shift;
            code /= 3;
        }
    }
    uint pos = (row / 16) * K + (i / 4) * 64 + (row % 8) * 8 + (i % 4) * 2 + (row % 16) / 8;
    dst[pos] = recode(v);
}

__global__ void transposeMeta(const uint *W, uint *dst, uint K, uint N) {
    uint i = blockIdx.x * 256 + threadIdx.x;
    if (i >= K * N / 128)
        return;
    uint row = (i / (K / 8)) * 16 + i % 8;
    uint a = row * (K / 64) + (i % (K / 8)) / 8, b = a + K / 8;
    uint G = K * N / 512;
    dst[i] = READ8(G, a) | (READ8(0, a / 2) << 8) | (READ8(G, b) << 16) | (READ8(0, b / 2) << 24);
}

// A block streams 16 outputs. All 32 lanes fetch adjacent pairs of rows,
// reducing four K slices within the warp before combining warp totals.
template <int Warps, bool dual = false>
__global__ void stripe(const uint *__restrict__ W, const uint *__restrict__ x, float *out, Args p,
                       Args other = {}) {
    if (dual && blockIdx.y) {
        x = x - p.a + other.a;
        out = out - p.b + other.b;
        p = other;
    }
    uint lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    uint start = blockIdx.x * p.c;
    float sa = 0, sb = 0;
#pragma unroll 2
    for (uint i = warp; i < p.c / 64; i += Warps) {
        uint2 q = reinterpret_cast<const uint2 *>(W + p.e + start)[i * 32 + lane];
        uint info = W[p.f + start / 8 + i * 8 + lane / 4];
        float fa = factor(W, info, lane), fb = factor(W, info >> 16, lane);
        half2 a = __float2half2_rn(0), b = a;
#pragma unroll
        for (int t = 0; t < 8; t += 4) {
            uint4 z = *reinterpret_cast<const uint4 *>(x + i * 32 + (lane % 4) * 8 + t);
            uint v[] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                a = __hfma2(tritPair(q.x, t + k), pairBits(v[k]), a);
                b = __hfma2(tritPair(q.y, t + k), pairBits(v[k]), b);
            }
        }
        float2 av = __half22float2(a), bv = __half22float2(b);
        sa += (av.x + av.y) * fa;
        sb += (bv.x + bv.y) * fb;
    }
    __shared__ float totals[Warps][16];
    for (int h = 2; h; h >>= 1) {
        sa += __shfl_down_sync(0xffffffff, sa, h);
        sb += __shfl_down_sync(0xffffffff, sb, h);
    }
    if (!(lane % 4)) {
        totals[warp][lane / 4] = sa;
        totals[warp][lane / 4 + 8] = sb;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < Warps; w++)
            sum += totals[w][lane];
        uint r = blockIdx.x * 16 + lane;
        out[r] = sum * 0.5f * HALF(p.h, r);
    }
}
