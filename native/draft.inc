// The target and drafter share the device, queue, embedding and tiled head.
// A separate command pool preserves the target replay when draft shapes change.
API uint draft_tile(Device *d) { return d->direct == Direct16 ? 16 : d->direct == Trit8 ? 8 : 0; }

// The tree verifier uses wave32 attention and the path-aware cache copy.
API uint draft_tree(Device *d) { return d->rdna && d->direct == Direct16; }

API const char *draft_init(Device *d, uint bytes) try {
    uint tile = draft_tile(d);
    if (!tile || d->features.buffer)
        throw std::runtime_error("Native DFlash requires a verified Vulkan matrix layout");
    d->allocate(d->features, bytes);
    d->allocate(d->draftMeta, 65536, true);
    d->bind(60, 52);
    d->bind(61, 53);
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = d->familyIndex;
    VK(vkCreateCommandPool(d->device, &pc, nullptr, &d->draftPool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = d->draftPool;
    ca.commandBufferCount = Device::draftVariants;
    VK(vkAllocateCommandBuffers(d->device, &ca, d->draftCmd));
    for (uint op = DraftQ8; op < PipelineCount; op++) {
        bool matrix = op < DraftPack || op >= DraftWide16;
        if (matrix && (op % 2 ? 16u : 8u) != tile)
            continue;
        std::ifstream file(d->shaderFile(op), std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Missing DFlash shader. Rebuild Vulkan.");
        std::vector<uint> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        file.read(reinterpret_cast<char *>(code.data()), code.size() * 4);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = code.size() * 4;
        sm.pCode = code.data();
        VkShaderModule module;
        VK(vkCreateShaderModule(d->device, &sm, nullptr, &module));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        req.requiredSubgroupSize = matrix && tile == 8 ? 8 : 32;
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.layout = d->pipelineLayout;
        cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    &req,
                    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    module,
                    "main",
                    nullptr};
        auto result =
            vkCreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &cp, nullptr, &d->pipelines[op]);
        vkDestroyShaderModule(d->device, module, nullptr);
        VK(result);
    }
    d->recorded.clear();
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}

API const char *draft_run(Device *d, const Command *commands, uint n, const uint *meta, uint bytes,
                          uint *ids, uint offset, uint size) try {
    if (bytes > d->draftMeta.size || size > d->staging.size)
        throw std::runtime_error("Invalid DFlash submission");
    if (bytes)
        memcpy(d->draftMeta.mapped, meta, bytes);
    bool measure = d->queries && size && !d->draftMeasured;
    uint slot = 0;
    for (; slot < Device::draftVariants; ++slot) {
        auto &r = d->draftRecorded[slot];
        if (r.commands.size() == n && r.output == offset && r.size == size &&
            !memcmp(commands, r.commands.data(), n * sizeof(Command)))
            break;
    }
    if (slot == Device::draftVariants || measure) {
        slot = d->draftCursor++ % Device::draftVariants;
        auto &r = d->draftRecorded[slot];
        r.commands.assign(commands, commands + n);
        r.output = offset;
        r.size = size;
        auto cmd = d->draftCmd[slot];
        VK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &bi));
        if (measure) {
            vkCmdResetQueryPool(cmd, d->queries, 0, n + 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d->queries, 0);
        }
        uint last = 0;
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (uint i = 0; i < n; i++) {
            auto &c = commands[i];
            // K/V and gate/up consume the same activation tile and write disjoint results.
            if (!i || c.op != commands[i - 1].op || (c.op != DraftQ8 && c.op != DraftQ16))
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                                     nullptr);
            if (c.layer != last) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipelineLayout, 0, 1,
                                        &d->sets[c.layer], 0, nullptr);
                last = c.layer;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipelines[c.op]);
            // Pack dense and G64 inputs for wave32. The shared vocabulary
            // head uses the target rotation kernel and its layout selector.
            Args args = c.args;
            if (d->rdna && c.op == DraftPack)
                args.d = 32;
            if (d->rdna && c.op == 0 && args.i == 32)
                args.i = 64;
            vkCmdPushConstants(cmd, d->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Args),
                               &args);
            vkCmdDispatch(cmd, c.groups, c.rows, 1);
            if (measure)
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d->queries, i + 1);
        }
        if (size) {
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
            VkBufferCopy copy{4ull * offset, 0, size};
            vkCmdCopyBuffer(cmd, d->features.buffer, d->staging.buffer, 1, &copy);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                 &barrier, 0, nullptr, 0, nullptr);
        }
        VK(vkEndCommandBuffer(cmd));
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &d->draftCmd[slot];
    VK(vkQueueSubmit(d->queue, 1, &si, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(d->queue));
    if (measure) {
        std::vector<uint64_t> ts(n + 1);
        VK(vkGetQueryPoolResults(d->device, d->queries, 0, n + 1, ts.size() * 8, ts.data(), 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double ms[PipelineCount]{};
        for (uint i = 0; i < n; i++)
            ms[commands[i].op] += (ts[i + 1] - ts[i]) * d->tick;
        fprintf(stderr, "DFlash GPU ms (%u proposals):", commands[n - 1].args.c * commands[n - 1].rows);
        for (uint i = 0; i < PipelineCount; i++)
            if (ms[i])
                fprintf(stderr, " op%u=%.3f", i, ms[i]);
        fprintf(stderr, "\n");
        d->draftRecorded[slot].commands.clear();
        d->draftMeasured = true;
    }
    if (size)
        memcpy(ids, d->staging.mapped, size);
    return nullptr;
} catch (const std::exception &ex) {
    error = ex.what();
    return error.c_str();
}
