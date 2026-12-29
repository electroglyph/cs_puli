#pragma once
// DFlash uses the same 8-row MMA fragments and stream as the CUDA target.
// The first 256 metadata words hold embedding IDs and output gathers. The
// remaining records contain source row, history mapping, position and KV row.
namespace draft {
constexpr uint records = 256;
constexpr uint width = 6656;

__device__ __forceinline__ float bf(const uint *w, uint base, uint j) {
    return __uint_as_float((w[base + j / 2] >> (16 * (j % 2))) << 16);
}

__global__ void pack(float *x, const uint *m, Args p, uint featureRows) {
    uint t = blockIdx.y, pair = blockIdx.x * 128 + threadIdx.x;
    uint tile = pair / 8, r = pair % 8;
    uint j = tile * 16 + (p.g ? 2 * r : r), h = p.g ? 1 : 8;
    uint src = p.a + t * p.c + j;
    if (p.e)
        src = (j / width * featureRows + m[records + 4 * t]) * width + j % width;
    float a = x[src], b = x[src + h];
    if (p.f) {
        uint gate = p.f + t * p.c + j;
        float u = x[gate], v = x[gate + h];
        a *= u / (1.f + expf(-u));
        b *= v / (1.f + expf(-v));
    }
    uint offset = (t / 8) * 4 * p.c + tile / 4 * 256 + r / 4 * 128 + ((t % 8) * 4 + tile % 4) * 4 + r % 4;
    reinterpret_cast<uint *>(x + p.b)[offset] = packPair(a, b);
}

// Convert the two BF16 convolution projections per layer and the selector
// once. Each warp then reads four contiguous vectors per lane and K64 tile.
__global__ void tileDense(const uint *w, uint4 *dst) {
    uint i = blockIdx.x * 256 + threadIdx.x, lane = i % 32;
    uint tile = i / 128, row = tile / 104 * 16 + lane / 4 + i / 32 % 2 * 8;
    uint col = tile % 104 * 64 + lane % 4 * 16 + i / 64 % 2 * 8;
    uint4 v;
    v.x = packPair(bf(w, 0, row * width + col), bf(w, 0, row * width + col + 1));
    v.y = packPair(bf(w, 0, row * width + col + 2), bf(w, 0, row * width + col + 3));
    v.z = packPair(bf(w, 0, row * width + col + 4), bf(w, 0, row * width + col + 5));
    v.w = packPair(bf(w, 0, row * width + col + 6), bf(w, 0, row * width + col + 7));
    dst[i] = v;
}

template <int T> __global__ void dense(const uint *w, const uint *x, float *out, Args p) {
    uint lane = threadIdx.x % 32;
    uint row = blockIdx.x * 64 + threadIdx.x / 32 * 16 + lane / 4;
    uint token = blockIdx.y * T * 8;
    float4 acc[T] = {};
    for (uint b = blockIdx.z; b < p.c / 64; b += gridDim.z) {
        auto a = w + p.e + (row / 16 * 104 + b) * 512 + lane * 4;
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            uint4 u = *reinterpret_cast<const uint4 *>(a + i * 64);
            uint4 v = *reinterpret_cast<const uint4 *>(a + i * 64 + 128);
#pragma unroll
            for (int n = 0; n < T; n++) {
                uint off = (token + 8 * n) * (p.c / 2) + b * 256 + i * 32 + lane * 4;
                uint4 z = *reinterpret_cast<const uint4 *>(x + off);
                mma(acc[n], u.x, v.x, u.y, v.y, z.x, z.y);
                mma(acc[n], u.z, v.z, u.w, v.w, z.z, z.w);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < T; n++) {
        uint col = token + n * 8 + lane % 4 * 2;
        if (col < p.i) {
            uint dst = (blockIdx.z * p.i + col) * p.d + row;
            out[dst] = acc[n].x;
            out[dst + 8] = acc[n].z;
            if (col + 1 < p.i) {
                out[dst + p.d] = acc[n].y;
                out[dst + p.d + 8] = acc[n].w;
            }
        }
    }
}

__global__ void convolve(const uint *w, float *x, Args p) {
    uint t = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    uint src = p.a + t * width + j, dst = p.b + t * width + j;
    uint off = p.c + t * 1664 + p.e * 832 + j / 16;
    float y = x[src] * (bf(w, p.d, p.e * 13312 + j) + x[off]);
    if (t % p.f)
        y += x[src - width] * (bf(w, p.d, p.e * 13312 + width + j) + x[off + 416]);
    x[dst] = y + (p.e ? x[dst] : 0.f);
}

__global__ void rotary(const uint *w, float *x, uint *kv, const uint *m, Args p) {
    uint t = blockIdx.y, g = blockIdx.x, l = threadIdx.x;
    bool key = g < 8;
    if (!key && t < p.f)
        return;
    uint src = key ? p.b + t * 1024 + g * 128 : p.a + (t - p.f) * 4096 + (g - 8) * 128;
    float a = x[src + l];
    __shared__ float sums[4];
    float sum = reduceSum(a * a);
    if (l % 32 == 0)
        sums[l / 32] = sum;
    __syncthreads();
    float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / 128.f + 1e-5f);
    uint h = l % 64, norm = key ? p.e : p.d;
    float u = x[src + h] * bf(w, norm, h) * inv;
    float v = x[src + h + 64] * bf(w, norm, h + 64) * inv;
    uint rec = records + 4 * t;
    float phase = m[rec + 2] * exp2f(-18.9315685693f * h / 64.f);
    float s, c;
    sincosf(phase, &s, &c);
    float z = l < 64 ? u * c - v * s : u * s + v * c;
    if (key)
        kv[m[rec + 3] * 1024 + g * 128 + l] = packPair(z, x[p.c + t * 1024 + g * 128 + l]);
    else {
        __syncthreads();
        x[src + l] = z;
    }
}

__global__ void attention(float *x, const uint *kv, const uint *m, Args p) {
    uint t = blockIdx.y, g = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    uint rec = records + 4 * (p.c + t), end = m[rec + 2] - t % p.d;
    uint n = min(2048u, end), first = (end - n) % 16;
    uint history = m[rec + 1], queryStart = m[rec + 3] - t % p.d;
    uint base = (g / 4) * 128 + lane * 4;
    uint off = t * 4096 + g * 128 + lane * 4;
    float4 query = *reinterpret_cast<float4 *>(x + p.a + off);
    float mx = -1e30f, total = 0;
    float4 value = {};
    for (uint i = warp; i < n + p.d; i += 4) {
        uint row = queryStart + i - n;
        if (i < n) {
            uint j = first + i;
            row = p.e ? m[history + j / 16] * 16 + j % 16 : history + i;
        }
        uint4 pair = *reinterpret_cast<const uint4 *>(kv + base + row * 1024);
        float2 a = unpackPair(pair.x), b = unpackPair(pair.y), c = unpackPair(pair.z),
               d = unpackPair(pair.w);
        float z = WARP_SUM(query.x * a.x + query.y * b.x + query.z * c.x + query.w * d.x) * 0.08838834765f;
        float next = fmaxf(mx, z), s = expf(mx - next), v = expf(z - next);
        total = total * s + v;
        value.x = value.x * s + a.y * v;
        value.y = value.y * s + b.y * v;
        value.z = value.z * s + c.y * v;
        value.w = value.w * s + d.y * v;
        mx = next;
    }
    __shared__ float4 partial[128];
    __shared__ float2 stats[4];
    partial[threadIdx.x] = value;
    if (!lane)
        stats[warp] = make_float2(mx, total);
    __syncthreads();
    if (!warp) {
        mx = fmaxf(fmaxf(stats[0].x, stats[1].x), fmaxf(stats[2].x, stats[3].x));
        total = 0;
        value = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float scale = expf(stats[i].x - mx);
            float4 u = partial[i * 32 + lane];
            total += stats[i].y * scale;
            value.x += u.x * scale;
            value.y += u.y * scale;
            value.z += u.z * scale;
            value.w += u.w * scale;
        }
        *reinterpret_cast<float4 *>(x + p.b + off) =
            make_float4(value.x / total, value.y / total, value.z / total, value.w / total);
    }
}

__global__ void select(const uint *w, float *x, const uint *m, Args p) {
    uint t = blockIdx.y, l = threadIdx.x, lane = l % 32, warp = l / 32;
    __shared__ float logits[64], scores[16];
    __shared__ uint ids[16], prev;
    if (!l)
        prev = m[4 * t * (p.c + 1)];
    __syncthreads();
    for (uint step = 0; step < p.c; step++) {
        uint row = t * p.c + step, src = p.a + row * 128;
        if (l < 64)
            logits[l] = x[src + l];
        __syncthreads();
        if (l < 64) {
            uint rank = 0;
            float id = x[src + 64 + l];
            for (int i = 0; i < 64; i++)
                rank += logits[i] > logits[l] || (logits[i] == logits[l] && x[src + 64 + i] < id);
            if (rank < 16) {
                ids[rank] = uint(id);
                scores[rank] = logits[l];
            }
        }
        __syncthreads();
        float v = 0;
        uint pred = prev, succ = ids[warp];
#pragma unroll
        for (int j = lane; j < 256; j += 32)
            v += bf(w, p.d, pred * 256 + j) * x[p.b + row * 256 + j] * bf(w, p.e, succ * 256 + j);
        v = reduceSum(v);
        if (!lane)
            scores[warp] += v;
        __syncthreads();
        if (!l) {
            uint winner = 0;
            for (uint i = 1; i < 16; i++)
                if (scores[i] > scores[winner])
                    winner = i;
            prev = ids[winner];
            reinterpret_cast<uint *>(x + p.f)[row] = prev;
        }
        __syncthreads();
    }
}

__global__ void copyPrefix(uint *kv, const uint *m) {
    uint j = blockIdx.x * 128 + threadIdx.x, token = j / 1024;
    kv[m[2 * token + 1] * 1024 + j % 1024] = kv[m[2 * token] * 1024 + j % 1024];
}
} // namespace draft

// K and V (or gate and up) consume the same packed input. The two halves
// of grid.y select a matrix, without padding either destination.
template <int T> __global__ void draftPair(const uint *w, const uint *x, float *out, Args a, Args b) {
    Args p = blockIdx.y >= gridDim.y / 2 ? b : a;
    multiplyTiles<T, Projection::Draft, 1, false, true>(w, x, out, p);
}

__global__ void mergeDraftPair(const float *partial, float *x, Args a, Args b, uint splits) {
    uint j = blockIdx.x * 256 + threadIdx.x;
    uint size = a.i * a.d;
    float sum = 0;
    for (uint i = 0; i < splits; ++i)
        sum += partial[i * size * 2 + j];
    x[j < size ? a.b + j : b.b + j - size] = sum;
}
