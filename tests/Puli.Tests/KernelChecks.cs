using System.Runtime.InteropServices;
using Puli;

internal static class KernelChecks
{
    // Use the real embedding kernel to seed device work buffers. This avoids
    // adding privileged upload commands to the production inference ABI.
    internal static void Run(EngineOptions options)
    {
        const int chunk = 64, pageBase = chunk * 4, ring = 2048 + chunk;
        const int key = 4096 * chunk, value = key + 256 * chunk, output = value + 256 * chunk, scratch = output + 4096 * chunk;
        const int rows = 64, qOffset = 1, scales = qOffset + 624 * rows, diagonal = scales + 52 * rows;
        var bytes = new byte[4 * (diagonal + 3328)];
        var random = new Random(803);
        random.NextBytes(bytes.AsSpan(4, rows * 624 * 4));
        MemoryMarshal.Cast<byte, Half>(bytes.AsSpan(scales * 4)).Fill((Half)0.5f);
        // Use the last embedding as an all-zero vocabulary for the tie test.
        bytes.AsSpan((scales + 52 * (rows - 1)) * 4, 52 * 4).Clear();
        var meta = new int[pageBase + 8192];
        for (int i = 0; i < 144; i++)
            meta[pageBase + i] = 143 - i;
        using var gpu = new Device(options with
        {
            BatchTokens = 512
        }, Math.Max(ProjectionChecks.WorkBytes, 4 * (scratch + 32 * 128 * 130)), meta.Length * 4);
        gpu.Upload(52, bytes, 2304 * 1024);
        var seed = new Command(0, 52, 13, chunk, 0, 0, 6656, diagonal, qOffset, scales);
        var data = new float[chunk * 6656];
        for (int i = 0; i < chunk; i++)
            meta[i * 4] = i;
        // Upload layer zero first so the register probe also runs before attention.
        ProjectionChecks.Run(gpu, seed, meta, options.Backend);
        gpu.Execute([seed], meta, data, 0);
        var candidates = new float[Forward.Candidates];
        gpu.Execute([new(6, 52, 50, 1, 0, scratch), new(6, 52, 1, 1, scratch, output, 1)], meta, candidates, output);
        for (int i = 0; i < 32; i++)
        {
            int expected = PuliEngine.Pick(data.AsSpan(0, 202048), 1, new Random(i));
            int actual = PuliEngine.Pick(candidates, 1, new Random(i), true);
            if (actual != expected)
                throw new Exception("Sharded sampling mismatch");
        }
        var topIds = Enumerable.Range(0, 202048).OrderByDescending(i => data[i]).Take(64);
        var compact = Enumerable.Range(0, 64).OrderByDescending(i => candidates[i]).ThenBy(i => candidates[i + 64]).Select(i => (int)candidates[i + 64]);
        if (!topIds.SequenceEqual(compact))
            throw new Exception("GPU top-64 ID mismatch");
        var greedy = new float[1];
        gpu.Execute([new(4, 52, 128, 1, 0, output), new(7, 52, 1, 1, output, scratch)], meta, greedy, scratch);
        if (greedy[0] != PuliEngine.Pick(data.AsSpan(0, 202048), 0, random))
            throw new Exception("Argmax mismatch");

        for (int j = 0; j < chunk; j++)
            meta[j * 4] = rows - 1;
        gpu.Execute([seed, new(6, 52, 50, 1, 0, scratch), new(6, 52, 1, 1, scratch, output, 1)], meta, candidates, output);
        if (!compact.SequenceEqual(Enumerable.Range(0, 64)))
            throw new Exception("GPU tie resolution mismatch");
        double maxError = 0;
        foreach (int capacity in options.Backend == Backend.Vulkan ? new[] { 0, 1, ring } : new[] { 0, ring })
        {
            var keys = new List<float[]>();
            var values = new List<float[]>();
            var logits = new float[chunk * 4096];
            var actual = new float[chunk * 4096];
            for (int block = 0; block < 35; block++)
            {
                for (int j = 0; j < chunk; j++)
                {
                    meta[j * 4] = (j + block * 7) % rows;
                    meta[j * 4 + 1] = block * chunk + j;
                }
                gpu.Execute([seed], meta, data, 0);
                // Cache-only chunks must leave queries untouched and supply
                // the same keys and values to later full and sliding reads.
                bool cacheOnly = block is > 2 and < 31;
                gpu.Execute([new(3, 52, cacheOnly ? 2 : 34, chunk, 0, key, capacity, pageBase, value, cacheOnly ? 32 : 0)], meta, logits, 0);
                if (cacheOnly && !logits.AsSpan().SequenceEqual(data.AsSpan(0, logits.Length)))
                    throw new Exception("Cache-only dispatch modified queries");
                for (int j = 0; j < chunk; j++)
                {
                    var k = new float[256];
                    var v = new float[256];
                    for (int head = 0; head < 2; head++)
                    {
                        int off = 256 * j + 128 * head;
                        double norm = 0;
                        for (int d = 0; d < 128; d++)
                            norm += Math.Pow(data[key + off + d], 2);
                        norm = Math.Sqrt(norm / 128 + 1e-5);
                        for (int d = 0; d < 128; d++)
                        {
                            double angle = capacity == 0 ? 0 : (block * chunk + j) * Math.Pow(500000, -(d % 64) / 64.0);
                            double rotated = data[key + off + d] * Math.Cos(angle) + (d < 64 ? -1 : 1) * data[key + off + (d ^ 64)] * Math.Sin(angle);
                            k[128 * head + d] = (float)(Half)(rotated / norm);
                            v[128 * head + d] = (float)(Half)data[value + off + d];
                        }
                    }
                    keys.Add(k);
                    values.Add(v);
                }
                if (block is not (0 or 1 or 2 or 31 or 32 or 33 or 34))
                    continue;
                gpu.Execute([new(5, 52, 32, chunk, capacity, pageBase, 0, 0, output, scratch, 1)], meta, actual, output);
                foreach (int j in new[] { 0, 14, 15, 16, 31, 63 })
                    foreach (int h in new[] { 0, 15, 16, 31 })
                    {
                        int pos = block * chunk + j;
                        int start = capacity == 0 ? 0 : Math.Max(0, pos - 2047);
                        int q = j * 4096 + h * 128, kv = h / 16 * 128;
                        var sum = new double[128];
                        double total = 0;
                        for (int token = start; token <= pos; token++)
                        {
                            double dot = 0;
                            for (int d = 0; d < 128; d++)
                                dot += logits[q + d] * keys[token][kv + d];
                            double weight = Math.Exp(dot / Math.Sqrt(128));
                            total += weight;
                            for (int d = 0; d < 128; d++)
                                sum[d] += weight * values[token][kv + d];
                        }
                        for (int d = 0; d < 128; d++)
                        {
                            double expected = sum[d] / total / (1 + Math.Exp(-logits[q + d]));
                            maxError = Math.Max(maxError, Math.Abs(actual[q + d] - expected));
                        }
                    }
                {
                    // Compare the switch between the single-head and grouped
                    // kernels against the same paged or sliding cache contents.
                    int narrowRows = options.Backend == Backend.Vulkan ? 15 : 3;
                    var narrow = new float[narrowRows * 4096];
                    gpu.Execute([new(5, 52, 32, narrowRows, capacity, pageBase, 0, 0, output, scratch, 1)], meta, narrow, output);
                    for (int j = 0; j < narrow.Length; j++)
                        maxError = Math.Max(maxError, Math.Abs(narrow[j] - actual[j]));
                }
                // Cover both multi-row split schedules, including empty
                // partitions at the start of the prompt.
                foreach (int batch in new[] { 2, 8, 16 })
                {
                    int parts = batch == 16 ? 8 : 16;
                    var result = new float[batch * 4096];
                    gpu.Execute([new(5, 52, 32 * parts, batch, capacity, pageBase, 0, 0, output, scratch, parts),
                                 new(9, 52, 32, batch, 0, 0, 0, 0, output, scratch, parts)], meta, result, output);
                    for (int j = 0; j < result.Length; j++)
                        maxError = Math.Max(maxError, Math.Abs(result[j] - actual[j]));
                }
                if (gpu.SupportsDraftTree())
                {
                    // Compare the split wave32 path with scalar attention.
                    // Every row sees the root and itself, skipping siblings.
                    for (int j = 1; j < 16; j++) meta[4 * j + 2] = (1 | 1 << j) << 16;
                    var scalar = new float[16 * 4096];
                    var grouped = new float[16 * 4096];
                    gpu.Execute([new(5, 52, 32, 16, capacity, pageBase, 0, 0, output, scratch, 1)], meta, scalar, output);
                    gpu.Execute([new(5, 52, 256, 16, capacity, pageBase, 0, 0, output, scratch, 8),
                                 new(9, 52, 32, 16, 0, 0, 0, 0, output, scratch, 8)], meta, grouped, output);
                    for (int j = 0; j < grouped.Length; j++)
                        maxError = Math.Max(maxError, Math.Abs(scalar[j] - grouped[j]));
                    for (int j = 1; j < 16; j++) meta[4 * j + 2] = 0;
                }
                var split = new float[4096];
                foreach (int parts in new[] { 4, 6, 8, 16, 32, 64 })
                {
                    gpu.Execute([new(5, 52, 32 * parts, 1, capacity, pageBase, 0, 0, output, scratch, parts),
                                 new(9, 52, 32, 1, 0, 0, 0, 0, output, scratch, parts)], meta, split, output);
                    for (int j = 0; j < 4096; j++)
                        maxError = Math.Max(maxError, Math.Abs(split[j] - actual[j]));
                }
            }
        }
        Console.WriteLine($"Selection passed. Maximum absolute attention error {maxError:G4}");
        if (!(maxError < 0.015))
            throw new Exception("Attention parity failed");
    }
}
