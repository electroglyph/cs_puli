// The scheduler owns both engines on one stream. Only the compact proposal
// IDs cross back to the CPU. The target page table survives every draft step.
API uint draft_tile(Device *) { return 16; }

API const char *draft_init(Device *d, uint bytes) try {
    CHECK(cudaSetDevice(d->index));
    if (d->features ||
        std::any_of(std::begin(d->decode), std::end(d->decode), [](auto g) { return g != nullptr; }))
        throw std::runtime_error("Initialize DFlash before target decoding");
    CHECK(cudaMalloc(&d->features, bytes));
    CHECK(cudaMalloc(&d->draftMeta, 65536));
    d->draftBytes = bytes;
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, d->index));
    fprintf(stderr, "CUDA %d: %s\n", d->index, prop.name);
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

template <int T>
static void launchProduct(Device *d, const uint *w, Args p, dim3 grid, bool dense, const Args *other) {
    auto x = reinterpret_cast<const uint *>(d->features + p.a);
    auto dst = grid.z > 1 ? d->partialSums : d->features + p.b;
    if (dense)
        draft::dense<T><<<grid, 128, 0, d->stream>>>(w, x, dst, p);
    else if (other)
        draftPair<T><<<grid, 128, 0, d->stream>>>(w, x, dst, p, *other);
    else
        packedGemm<T, Projection::Draft><<<grid, 128, 0, d->stream>>>(w, x, dst, p);
}

static void projectDraft(Device *d, const uint *w, const Command *commands, uint &i, uint n) {
    auto &cmd = commands[i];
    auto p = cmd.args;
    bool dense = cmd.op == 53;
    // Keep narrow K/V and adapter projections occupied by splitting K.
    // Split reductions share target scratch, bounded by its minimum size.
    uint tile = p.i <= 8 ? 1 : p.i <= 16 ? 2 : 4;
    uint groups = (p.i + tile * 8 - 1) / (tile * 8);
    uint blocks = p.d / 64;
    uint splits = std::clamp(768u / (groups * blocks), 1u, p.c == 33280 ? 16u : 32u);
    if (p.i * p.d * splits > minPartialWords)
        splits = 1;
    const Args *other = nullptr;
    if (i + 1 < n && !dense && splits > 1 && p.i * p.d * splits * 2 <= minPartialWords) {
        auto &next = commands[i + 1];
        if (cmd.op == next.op && cmd.layer == next.layer && next.args.a == p.a && next.args.c == p.c &&
            next.args.d == p.d && next.args.i == p.i) {
            other = &next.args;
            groups *= 2;
            ++i;
        }
    }
    dim3 grid(blocks, groups, splits);
    if (tile == 1)
        launchProduct<1>(d, w, p, grid, dense, other);
    else if (tile == 2)
        launchProduct<2>(d, w, p, grid, dense, other);
    else
        launchProduct<4>(d, w, p, grid, dense, other);
    if (other)
        mergeDraftPair<<<p.i * p.d * 2 / 256, 256, 0, d->stream>>>(d->partialSums, d->features, p, *other,
                                                                   splits);
    else if (splits > 1)
        mergeK<<<(p.i * p.d + 255) / 256, 256, 0, d->stream>>>(d->partialSums, d->features + p.b, p.i * p.d,
                                                               splits);
}

static void launchDraft(Device *d, const Command *commands, uint n, cudaEvent_t *events = nullptr) {
    auto x = d->features;
    auto m = d->draftMeta;
    auto stream = d->stream;
    for (uint i = 0; i < n; ++i) {
        uint first = i;
        const auto &cmd = commands[i];
        auto p = cmd.args;
        auto layer = cmd.layer >= 60 ? cmd.layer - 8 : cmd.layer;
        auto w = d->weights[layer], kv = d->cache[layer];
        dim3 grid(cmd.groups, cmd.rows);
        switch (cmd.op) {
        case 0:
            if (cmd.layer == 60)
                run<0><<<grid, 128, 0, stream>>>(w, x, kv, m, p);
            else {
                p.i = 0;
                rotate<<<grid, 32, 0, stream>>>(w, x, p);
            }
            break;
        case 6:
            run<6><<<grid, 128, 0, stream>>>(w, x, kv, m, p);
            break;
        case 14:
            rms<false><<<cmd.rows, 512, 0, stream>>>(w, x, m, p);
            break;
        case 36:
            projectHead(w, x, p, stream);
            break;
        case 51:
        case 53:
        case 61:
            projectDraft(d, w, commands, i, n);
            break;
        case 54:
            draft::pack<<<grid, 128, 0, stream>>>(x, m, p, d->featureRows);
            break;
        case 55:
            draft::convolve<<<grid, 128, 0, stream>>>(w, x, p);
            break;
        case 56:
            draft::rotary<<<grid, 128, 0, stream>>>(w, x, kv, m, p);
            break;
        case 57:
            draft::attention<<<grid, 128, 0, stream>>>(x, kv, m, p);
            break;
        case 59:
            draft::select<<<grid, 512, 0, stream>>>(w, x, m, p);
            break;
        case 60:
            draft::copyPrefix<<<grid, 128, 0, stream>>>(kv, m);
            break;
        default:
            throw std::runtime_error("Unsupported CUDA draft command");
        }
        if (events)
            for (uint j = first; j <= i; ++j)
                CHECK(cudaEventRecord(events[j + 1], stream));
    }
}

API const char *draft_run(Device *d, const Command *commands, uint n, const uint *meta, uint bytes,
                          uint *ids, uint offset, uint size) try {
    CHECK(cudaSetDevice(d->index));
    if (!n || !d->draftMeta || bytes > 65536 || uint64_t(offset) * 4 + size > d->draftBytes)
        throw std::runtime_error("Invalid CUDA DFlash submission");
    CHECK(cudaMemcpyAsync(d->draftMeta, meta, bytes, cudaMemcpyHostToDevice, d->stream));
    // Cache only recurring decode shapes. Positions and page mappings use
    // a stable metadata address and change independently of the graph.
    if (size && commands[0].rows <= 16 &&
        d->draftProfile.wants(commands[n - 1].args.c * commands[n - 1].rows)) {
        std::vector<cudaEvent_t> events(n + 1);
        for (auto &ev : events)
            CHECK(cudaEventCreate(&ev));
        CHECK(cudaEventRecord(events[0], d->stream));
        launchDraft(d, commands, n, events.data());
        CHECK(cudaEventSynchronize(events[n]));
        float totals[63]{};
        for (uint i = 0; i < n; ++i) {
            float ms;
            CHECK(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
            totals[commands[i].op] += ms;
        }
        for (auto ev : events)
            cudaEventDestroy(ev);
        fprintf(stderr, "DFlash GPU ms (%u proposals):", commands[n - 1].args.c * commands[n - 1].rows);
        for (uint i = 0; i < std::size(totals); ++i)
            if (totals[i])
                fprintf(stderr, " op%u=%.3f", i, totals[i]);
        fprintf(stderr, "\n");
    } else if (!d->draftEager && size && commands[0].rows <= 16 && commands[0].args.e <= 64) {
        auto *entry = std::find_if(std::begin(d->draftGraphs), std::end(d->draftGraphs), [&](auto &v) {
            return v.exec && v.commands.size() == n &&
                   std::memcmp(v.commands.data(), commands, n * sizeof(Command)) == 0;
        });
        if (entry == std::end(d->draftGraphs)) {
            entry = &d->draftGraphs[d->draftCursor++ % std::size(d->draftGraphs)];
            if (entry->exec) {
                CHECK(cudaGraphExecDestroy(entry->exec));
                entry->exec = nullptr;
            }
            entry->commands.assign(commands, commands + n);
            CHECK(cudaStreamBeginCapture(d->stream, cudaStreamCaptureModeThreadLocal));
            launchDraft(d, commands, n);
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(d->stream, &graph));
            auto created = cudaGraphInstantiate(&entry->exec, graph, 0);
            cudaGraphDestroy(graph);
            CHECK(created);
        }
        CHECK(cudaGraphLaunch(entry->exec, d->stream));
    } else
        launchDraft(d, commands, n);
    CHECK(cudaGetLastError());
    if (size)
        CHECK(cudaMemcpyAsync(ids, d->features + offset, size, cudaMemcpyDeviceToHost, d->stream));
    CHECK(cudaStreamSynchronize(d->stream));
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}
