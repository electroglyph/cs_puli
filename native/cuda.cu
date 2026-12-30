#include "abi.h"
#include <algorithm>
#include <iterator>
#include <cuda_fp16.h>
#include <cuda/std/bit>

#define CHECK(call)                                                                                        \
    do {                                                                                                   \
        auto status = (call);                                                                              \
        if (status != cudaSuccess)                                                                         \
            throw std::runtime_error(std::string(#call) + " " + cudaGetErrorString(status));               \
    } while (0)
__device__ float halfValue(uint v) { return __half2float(__ushort_as_half((unsigned short)v)); }
__device__ uint packPair(float a, float b) {
    return __half_as_ushort(__float2half(a)) | (uint(__half_as_ushort(__float2half(b))) << 16);
}
__device__ float2 unpackPair(uint a) { return make_float2(halfValue(a), halfValue(a >> 16)); }
template <bool Maximum> __device__ __forceinline__ float warpAggregate(float value) {
#pragma unroll
    for (int i = 16; i; i /= 2) {
        float other = __shfl_xor_sync(0xffffffff, value, i);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    return value;
}
#define FLOAT_BITS __float_as_uint
#define ADD_BIN(i, v) atomicAdd(bins + (i), v)
#define FAST_ATTENTION
#define XOR_LANE(v, k) __shfl_xor_sync(0xffffffff, v, k)
#define WARP_MAX(v) warpAggregate<true>(v)
#define WARP_SUM(v) warpAggregate<false>(v)
#define PAIR float2
#define BARRIER __syncthreads()
#define UNROLL _Pragma("unroll")
#define bitsFloat __uint_as_float
#define inversesqrt rsqrtf
template <int OP, int TILE = 1>
__global__ void run(const uint *__restrict__ W, float *X, uint *C, const uint *M, Args p) {
    __shared__ float s[512];
    __shared__ uint bins[259];
    uint l = threadIdx.x, group = blockIdx.x, t = blockIdx.y;
#include "ops.inc"
}
#include "fast.cuh"
#include "gqa.cuh"
#include "draft.cuh"
constexpr uint kvTileBudget = 80;
// Tune the K partition by projection shape. Each CTA produces 64 or 128
// channels. The 19968-wide gate and up matrices already span many SMs,
// whereas the 4096-wide Q and attention gate need more parallelism.
static uint partitions(const Args &p) {
    uint rows = p.i;
    if (!p.g) {
        if (rows <= 64)
            return rows <= 32 ? 24 : 32;
        // Paired K/V launches eight blocks per 32-row tile per split.
        // Cap the grid at 640 blocks to limit FP32 partial writes and reads.
        uint tiles = (rows + 31) / 32;
        return std::min(16u, kvTileBudget / tiles); // 5 to 16 splits for up to 512 rows.
    }
    if (p.d == 4096)
        return rows <= 16 ? 12 : rows <= 32 ? 10 : rows <= 64 ? 5 : rows <= 128 ? 4 : rows <= 256 ? 2 : 1;
    if (p.d == 19968)
        return rows <= 16 ? 3 : rows <= 32 ? 2 : 1;
    if (p.c == 19968)
        return rows <= 32 ? 8 : rows <= 64 ? 4 : rows <= 128 ? 2 : 1;
    return rows <= 16 ? 8 : rows <= 32 ? 6 : rows <= 64 ? 3 : 1;
}
static void projectHead(const uint *w, float *work, Args p, cudaStream_t stream) {
    auto x = reinterpret_cast<const uint *>(work + p.a);
    auto y = work + p.b;
    uint blocks = p.d / 64;
    if (p.i <= 8)
        packedGemm<1, Projection::Head><<<blocks, 128, 0, stream>>>(w, x, y, p);
    else if (p.i <= 16)
        packedGemm<2, Projection::Head><<<blocks, 128, 0, stream>>>(w, x, y, p);
    else if (p.i <= 32)
        packedGemm<4, Projection::Head><<<blocks, 128, 0, stream>>>(w, x, y, p);
    else
        packedGemm<8, Projection::Head><<<blocks, 128, 0, stream>>>(w, x, y, p);
}

constexpr uint minPartialWords = 256 * 4096 * 2;
struct Device {
    Profile profile, draftProfile;
    bool draftEager = std::getenv("PULI_DRAFT_EAGER") != nullptr;
    // Selection mode, full-context partition count, then row count.
    cudaGraphExec_t decode[2 * 4 * 17]{};

    int index;
    uint *weights[60]{}, *cache[60]{}, *meta{};
    uint *draftMeta{}, draftBytes{}, draftCursor{};
    struct DraftGraph {
        std::vector<Command> commands;
        cudaGraphExec_t exec{};
    } draftGraphs[24];
    float *work{};
    float *features{};
    uint featureRows{};
    float *partialSums{};
    uint *scratch{};

    cudaStream_t stream{};
    ~Device() {
        cudaSetDevice(index);
        for (auto graph : decode)
            if (graph)
                cudaGraphExecDestroy(graph);

        for (auto &graph : draftGraphs)
            if (graph.exec)
                cudaGraphExecDestroy(graph.exec);
        cudaFree(draftMeta);
        if (stream)
            cudaStreamDestroy(stream);
        for (int i = 0; i < 60; i++)
            if (weights[i])
                cudaFree(weights[i] - (i < 52 ? factorCount : 0));
        for (auto c : cache)
            cudaFree(c);
        cudaFree(meta);
        cudaFree(features);
        cudaFree(work);
        cudaFree(scratch);
    }
    // A single launch covers both outputs when their dimensions and kernel
    // are identical. The paired matrices have separate rotation diagonals.
    void launch(const Command *cmds, int &i, int count) {
        auto cmd = cmds[i];
        // The residual occupies the first work rows. Copy before the next
        // layer overwrites them, on the same stream (including graph replay).
        if (features && i && cmd.layer != cmds[i - 1].layer && cmd.layer <= 50 &&
            cmd.layer % 12 == 2 && cmd.op != 8) {
            CHECK(cudaMemcpyAsync(features + (cmd.layer / 12) * featureRows * 6656, work,
                                  cmd.rows * 6656 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        Args p = cmd.args;
        uint *w = weights[cmd.layer];
        uint *kv = cache[cmd.layer];
        dim3 grid(cmd.groups, cmd.rows);
#define DISPATCH(id)                                                                                       \
    case id:                                                                                               \
        run<id><<<grid, 128, 0, stream>>>(w, work, kv, meta, p);                                           \
        break
        switch (cmd.op) {
        case 0:
            if (p.e && !p.i)
                run<0><<<grid, 128, 0, stream>>>(w, work, kv, meta, p);
            else
                rotate<<<grid, 32, 0, stream>>>(w, work, p);
            break;
        case 1:
            if (p.e)
                rms<true><<<cmd.rows, 512, 0, stream>>>(w, work, meta, p);
            else
                rms<false><<<cmd.rows, 512, 0, stream>>>(w, work, meta, p);
            break;
            DISPATCH(3);
            DISPATCH(4);
        case 5:
            if (p.g > 1)
                groupedAttention<true><<<dim3(2 * p.g, cmd.rows), 32, 0, stream>>>(work, kv, meta, p);
            else if (cmd.rows >= 4 && p.g == 1)
                groupedAttention<false><<<dim3(2, cmd.rows), 128, 0, stream>>>(work, kv, meta, p);
            else
                run<5><<<grid, 128, 0, stream>>>(w, work, kv, meta, p);
            break;
            DISPATCH(6);
            DISPATCH(7);
            DISPATCH(8);
            DISPATCH(9);
        case 2:
            // Vocabulary tiles use MMA even for a single row. Keep the
            // two vector thresholds in sync with the activation rotation.
            if (!p.g && p.d != 256) {
                projectHead(w, work, p, stream);
            } else if (p.i > (p.g ? 1 : 2)) {
                int tile = p.i <= 8 ? 1 : p.i <= 16 ? 2 : 4;
                if (!p.g)
                    tile = p.i <= 32 ? 1 : p.i <= 64 ? 2 : 4;
                uint splits = partitions(p);
                dim3 gridM(p.d / 64, (p.i + tile * 8 - 1) / (tile * 8), splits);
                auto partial = splits > 1 ? partialSums : work + p.b;
                auto x = reinterpret_cast<const uint *>(work + p.a);
                if (!p.g && pairedKV(cmds, i, count)) {
                    Args v = cmds[++i].args;
                    gridM.y *= 2;
                    auto input = reinterpret_cast<const uint *>(work);
                    if (tile == 1)
                        pairedKVProduct<1><<<gridM, 128, 0, stream>>>(w, input, partial, p, v);
                    else if (tile == 2)
                        pairedKVProduct<2><<<gridM, 128, 0, stream>>>(w, input, partial, p, v);
                    else
                        pairedKVProduct<4><<<gridM, 128, 0, stream>>>(w, input, partial, p, v);
                    mergeKV<<<p.i * 2, 256, 0, stream>>>(partial, work, p, v, splits);
                    break;
                }
                if (p.g) {
                    switch (tile) {
                    case 1:
                        packedGemm<1><<<gridM, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    case 2:
                        packedGemm<2><<<gridM, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    default: {
                        // Adjacent blocks process different rows with the same weights.
                        dim3 grid(gridM.y, p.d / 128, splits);
                        // On large prompt grids, doubling the token tile halves
                        // weight decoding. Q and its gate need more independent blocks.
                        bool tall = p.d != 4096 && (p.i == 192 || p.i >= 384) && (p.i - 1) % 64 >= 32;
                        if (tall) {
                            grid.x = (p.i + 63) / 64;
                            prefillGemm<8><<<grid, 128, 0, stream>>>(w, x, partial, p);
                        } else if (p.i > 64)
                            prefillGemm<4><<<grid, 128, 0, stream>>>(w, x, partial, p);
                        else
                            packedGemm<4, Projection::Ternary, 2>
                                <<<grid, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    }
                    }
                } else {
                    switch (tile) {
                    case 1:
                        packedGemm<1, Projection::KV><<<gridM, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    case 2:
                        packedGemm<2, Projection::KV><<<gridM, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    default:
                        packedGemm<4, Projection::KV><<<gridM, 128, 0, stream>>>(w, x, partial, p);
                        break;
                    }
                }
                if (splits > 1)
                    mergeK<<<(p.i * p.d + 255) / 256, 256, 0, stream>>>(partial, work + p.b, p.i * p.d,
                                                                        splits);
            } else {
                auto x = reinterpret_cast<uint *>(work + p.a);
                if (p.d == 4096 || p.d == 19968 || p.d == 256) {
                    bool paired = i + 1 < count && cmds[i + 1].op == 2 && cmds[i + 1].layer == cmd.layer &&
                                  cmds[i + 1].args.d == p.d && cmds[i + 1].args.c == p.c &&
                                  cmds[i + 1].args.i == p.i;
                    Args other = paired ? cmds[++i].args : Args{};
                    dim3 pairGrid(p.d == 256 ? 256 : p.d / 16, paired ? 2 : 1);
                    if (p.d == 4096)
                        stripe<12, true><<<pairGrid, 384, 0, stream>>>(w, x, work + p.b, p, other);
                    else if (p.d == 19968)
                        stripe<16, true><<<pairGrid, 512, 0, stream>>>(w, x, work + p.b, p, other);
                    else if (p.i == 1)
                        quadDot<1><<<pairGrid, 128, 0, stream>>>(w, x, work + p.b, p, other);
                    else
                        quadDot<2><<<pairGrid, 128, 0, stream>>>(w, x, work + p.b, p, other);
                } else if (p.c == 19968)
                    stripe<16><<<p.d / 16, 512, 0, stream>>>(w, x, work + p.b, p);
                else
                    stripe<8><<<p.d / 16, 256, 0, stream>>>(w, x, work + p.b, p);
            }
            break;
        }
    }
};
API const char *create(Device **out, int index, uint work, uint meta, uint rows, uint partialOffset, const char *) try {
    CHECK(cudaSetDevice(index));
    auto d = *out = new Device{};
    d->index = index;
    d->featureRows = rows;
    CHECK(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking));

    // The managed offset counts floats. The target head and DFlash run
    // sequentially on this stream, after earlier reductions have finished.
    work = std::max(work, (partialOffset + minPartialWords) * 4u);
    CHECK(cudaMalloc(&d->work, work));
    CHECK(cudaMalloc(&d->meta, meta));
    // The largest split ternary grid writes 256 x 4096 x 2 floats.
    // Paired K/V needs at most 80 tiles x 32 rows x 2 x 256 floats.
    static_assert(kvTileBudget * 32 * 2 * 256 <= minPartialWords);
    d->partialSums = d->work + partialOffset;
    CHECK(cudaMemsetAsync(d->work, 0, work, d->stream));
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

// Called once before the first forward pass. Export only a dedicated
// allocation, never the workspace or weights. The importer exits first.
API const char *draft_buffer(Device *d, void *out) try {
    static_assert(sizeof(cudaIpcMemHandle_t) == 64);
    CHECK(cudaSetDevice(d->index));
    if (d->features || std::any_of(std::begin(d->decode), std::end(d->decode),
                                   [](auto graph) { return graph != nullptr; }))
        throw std::runtime_error("Initialize the drafter before decoding");
    CHECK(cudaMalloc(&d->features, 5 * d->featureRows * 6656 * sizeof(float)));
    cudaIpcMemHandle_t handle;
    CHECK(cudaIpcGetMemHandle(&handle, d->features));
    std::memcpy(out, &handle, sizeof(handle));
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

API const char *upload(Device *d, int layer, const void *data, uint bytes, uint cache) try {
    CHECK(cudaSetDevice(d->index));
    // Keep the original FP32 table for single-row reductions. MMA
    // consumes the same factors as duplicated FP16 values, including
    // the half-scale correction for the offset-binary trit representation.
    uint prefix = layer < 52 ? factorCount : 0;
    CHECK(cudaMalloc(&d->weights[layer], bytes + prefix * sizeof(uint)));
    d->weights[layer] += prefix;
    if (cache)
        CHECK(cudaMalloc(&d->cache[layer], cache));
    CHECK(cudaMemcpyAsync(d->weights[layer], data, bytes, cudaMemcpyHostToDevice, d->stream));
    if (layer != 52 && !d->scratch)
        CHECK(cudaMalloc(&d->scratch, 19968 * 6656 / 4));
    if (layer < 52) {
        packFactors<<<factorCount / 256, 256, 0, d->stream>>>(d->weights[layer]);
        for (int i = 0; i < 6; i++) {
            auto table = static_cast<const uint *>(data) + 8 * i;
            uint *q = d->weights[layer] + table[0];
            uint K = table[1], N = table[2];
            CHECK(cudaMemcpyAsync(d->scratch, q, (K * N + 4) / 5, cudaMemcpyDeviceToDevice, d->stream));
            convertPack<<<K * N / 4096, 256, 0, d->stream>>>(d->scratch, q, K, N);
            uint *info = d->weights[layer] + table[3];
            CHECK(
                cudaMemcpyAsync(d->scratch, info, 3 * (K * N / 128), cudaMemcpyDeviceToDevice, d->stream));
            transposeMeta<<<(K * N / 128 + 255) / 256, 256, 0, d->stream>>>(d->scratch, info, K, N);
        }
        for (int i = 0; i < 2; i++) {
            auto q = d->weights[layer] + static_cast<const uint *>(data)[48 + i];
            interleaveQuad<<<416, 256, 0, d->stream>>>(reinterpret_cast<uint2 *>(q));
        }
    } else if (layer >= 53) {
        // Reuse the vocabulary layout for the drafter. Split uploads on
        // 16-channel boundaries so a chunk never needs the entire matrix.
        auto table = static_cast<const uint *>(data);
        uint count = layer == 53 ? 1 : *table++;
        for (uint i = 0; i < count; ++i) {
            auto desc = table + i * 4;
            uint groups = desc[1] / 64, codeWords = groups * 8, scaleWords = groups / 2;
            uint chunk = (19968 * 6656 / 16 / (codeWords + scaleWords)) / 16 * 16;
            for (uint row = 0; row < desc[2]; row += chunk) {
                uint rows = std::min(chunk, desc[2] - row);
                uint *q = d->weights[layer] + desc[0] + row * codeWords;
                uint *scales = d->weights[layer] + desc[3] + row * scaleWords;
                uint *meta = d->scratch + rows * codeWords;
                tileQ4<<<rows * codeWords / 4 / 256, 256, 0, d->stream>>>(
                    reinterpret_cast<const uint2 *>(q), scales, reinterpret_cast<uint4 *>(d->scratch), meta, groups);
                CHECK(cudaMemcpyAsync(q, d->scratch, rows * codeWords * sizeof(uint), cudaMemcpyDeviceToDevice,
                                      d->stream));
                CHECK(cudaMemcpyAsync(scales, meta, rows * scaleWords * sizeof(uint), cudaMemcpyDeviceToDevice,
                                      d->stream));
            }
        }
        if (layer >= 54) {
            const uint *dense = static_cast<const uint *>(data) + 61;
            uint words = (layer == 59 ? 256 : 1664) * 6656 / 2;
            for (uint i = 0; i < dense[0]; ++i) {
                uint *w = d->weights[layer] + dense[i + 1];
                draft::tileDense<<<words / 4 / 256, 256, 0, d->stream>>>(w, reinterpret_cast<uint4 *>(d->scratch));
                CHECK(cudaMemcpyAsync(w, d->scratch, words * sizeof(uint), cudaMemcpyDeviceToDevice, d->stream));
            }
        }
    }
    CHECK(cudaStreamSynchronize(d->stream));
    if (layer == 53 || layer == 59) {
        CHECK(cudaFree(d->scratch));
        d->scratch = nullptr;
    }
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

API const char *execute(Device *d, const Command *cmds, int n, const uint *m, uint bytes, float *output,
                        uint offset, uint size) try {
    CHECK(cudaSetDevice(d->index));
    if (bytes)
        CHECK(cudaMemcpyAsync(d->meta, m, bytes, cudaMemcpyHostToDevice, d->stream));
    // Metadata and page tables change in place. Capture only batches with a head
    // result for each row, so the output gather never changes the graph.
    uint rows = cmds[0].rows;
    if (cmds->op != 8 && d->profile.wants(rows)) {
        std::vector<cudaEvent_t> events(n + 1);
        for (auto &ev : events)
            CHECK(cudaEventCreate(&ev));
        CHECK(cudaEventRecord(events[0], d->stream));
        for (int i = 0; i < n; i++) {
            int first = i;
            d->launch(cmds, i, n);
            for (int j = first; j <= i; j++)
                CHECK(cudaEventRecord(events[j + 1], d->stream));
        }
        CHECK(cudaEventSynchronize(events[n]));
        d->profile.report(cmds, n, [&](int i) {
            float ms;
            CHECK(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
            return ms;
        });
        for (auto ev : events)
            cudaEventDestroy(ev);
    } else if (n > 100 && rows <= 16 && (cmds[n - 1].op == 7 || cmds[n - 1].op == 6) &&
               cmds[n - 1].rows == rows) {
        // A full-context layer has at least as many partitions as any
        // sliding layer. Its count uniquely determines the graph schedule.
        uint bucket = 0;
        for (int i = 0; i < n; i++)
            if (cmds[i].op == 5 && !cmds[i].args.a) {
                uint parts = cmds[i].args.g;
                bucket = parts == 1 ? 0 : parts == 16 ? 1 : parts == 32 ? 2 : 3;
                break;
            }
        auto &exec = d->decode[rows + 17 * bucket + (cmds[n - 1].op == 6 ? 68 : 0)];
        if (!exec) {
            CHECK(cudaStreamBeginCapture(d->stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < n; i++)
                d->launch(cmds, i, n);
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(d->stream, &graph));
            auto instantiateResult = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            CHECK(instantiateResult);
        }
        CHECK(cudaGraphLaunch(exec, d->stream));
    } else
        for (int i = 0; i < n; i++)
            d->launch(cmds, i, n);
    CHECK(cudaGetLastError());
    if (size)
        CHECK(cudaMemcpyAsync(output, d->work + offset, size, cudaMemcpyDeviceToHost, d->stream));
    CHECK(cudaStreamSynchronize(d->stream));
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

API uint attention_tile(Device *) { return 16; }
API void destroy(Device *d) { delete d; }

#include "draft_cuda.inc"
