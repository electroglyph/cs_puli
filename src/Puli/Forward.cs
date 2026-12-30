namespace Puli;

internal sealed class Forward : IDisposable
{
    internal const int Candidates = 128;
    private const int Shards = 50;
    private readonly EngineOptions options;
    private readonly Device device;
    private readonly Weights weights;
    private readonly int attentionTile;
    private readonly bool rdna;
    private readonly Command[] commands = new Command[1600];
    private (int Rows, int Outputs, bool Sample, int Partitions, int FinalRow) lastShape;
    private int commandCount;
    private readonly int hidden, normalized, rotated, q, k, v, gate, temp, up, partials, logits, ids;
    internal readonly int[] Meta;
    internal readonly float[] Result;
    private bool pagesChanged = true;
    internal NativeDraft? OpenDraft(string path)
    {
        if (Environment.GetEnvironmentVariable("PULI_DRAFT_DEVICE") != null)
            return null;
        int tile = device.DraftTile();
        return tile != 0 && NativeDraft.Supports(path)
            ? new NativeDraft(path, device, weights, options, tile, Meta) : null;
    }
    internal byte[] DraftBuffer() => device.DraftBuffer();
    internal void InvalidatePages() => pagesChanged = true;
    private ReadOnlySpan<int> Updates(int rows)
    {
        if (!pagesChanged)
            return Meta.AsSpan(0, rows * 4);
        pagesChanged = false;
        return Meta;
    }

    public Forward(EngineOptions options, CancellationToken cancellationToken)
    {
        this.options = options;
        int cursor = 0;
        int Reserve(int width)
        {
            int offset = cursor;
            cursor += width * options.BatchTokens;
            return offset;
        }
        hidden = Reserve(6656);
        normalized = Reserve(6656);
        rotated = cursor;
        cursor += 4 * 6656 * ((options.BatchTokens + 63) / 64 * 64);
        // Attention finishes before the MLP writes its up projection.
        // Its gate uses the first 4096 columns of the MLP gate allocation.
        gate = Reserve(19968);
        up = Reserve(19968);
        q = up;
        k = q + 4096 * options.BatchTokens;
        v = k + 256 * options.BatchTokens;
        temp = v + 256 * options.BatchTokens;
        System.Diagnostics.Debug.Assert(temp + 4096 * options.BatchTokens <= cursor);

        // Split projections and split attention reduce before the next stage.
        // The vocabulary head runs last and needs neither MLP buffer nor partials.
        partials = cursor;
        // Up to 8 × 16 or 16 × 8 partials, or one row with up to 64.
        cursor += Math.Max(64, Math.Min(options.BatchTokens, 8) * 16) * 32 * 130;
        logits = gate;
        ids = logits + options.HeadRows * 202048;
        Meta = new int[options.PageBase + options.Slots * 8192];
        Result = new float[Candidates * options.HeadRows];
        int workWords = Math.Max(cursor, ids + Shards * Candidates * options.HeadRows);
        device = new(options, workWords * 4, Meta.Length * 4, partials);
        try
        {
            if (options.Backend == Backend.Vulkan)
                options.CheckVulkanBudget(device.VulkanAvailable());
            weights = new(options, device, cancellationToken);
            attentionTile = device.AttentionTile();
            rdna = options.Backend == Backend.Vulkan && device.SupportsDraftTree();
        }
        catch { device.Dispose(); throw; }
    }

    internal void CompactPath(int path)
    {
        lastShape = default;
        Meta[0] = path;
        for (int layer = 0; layer < 52; layer++)
            commands[layer] = new(8, layer, 1, 1, options.CacheMode(layer), options.PageBase, E: 2);
        device.Execute(commands.AsSpan(0, 52), Updates(1), Span<float>.Empty, 0);
    }

    internal void CopyPrefixes(int count, int tokens, bool save)
    {
        lastShape = default; // Prefix copies overwrite the beginning of commands.
        for (int layer = 0; layer < 52; layer++)
        {
            int ring = options.CacheMode(layer);
            int staging = options.LayerCapacity(layer);
            commands[layer] = new(8, layer, tokens, count, ring, options.PageBase, 0, staging, save ? 1 : 0);
        }
        device.Execute(commands.AsSpan(0, 52), Updates(count), Span<float>.Empty, 0);
    }

    internal void Run(int rows, int outputs, bool sample)
    {
        int partitions = 1;
        if (rows == 1 && attentionTile != 0)
        {
            int position = Meta[1];
            partitions = attentionTile == 64
                ? position switch
                {
                    // On Arc, a single row already launches 32 workgroups per
                    // partition. Keep enough positions in each to amortize
                    // the FP32 partial writes and the separate merge.
                    < 384 => 1,
                    < 1536 => 4,
                    < 8192 => 6,
                    _ => 32
                }
                : position switch
                {
                    < 128 => 1,
                    < 1024 => 16,
                    < 4096 => 32,
                    _ => 64
                };
        }
        else if (rows <= 8)
        {
            for (int i = 0; i < rows; i++)
            {
                if (Meta[4 * i + 1] >= (attentionTile == 16 ? 128 : 384))
                {
                    partitions = 16;
                    break;
                }
            }
        }
        // CUDA already distributes these rows over four warps. On
        // wave32 Vulkan, split long verification blocks over more groups.
        else if (rows <= 16 && options.Backend == Backend.Vulkan && attentionTile == 16 &&
                 Meta[1] >= (rdna ? 128 : 384))
        {
            partitions = 8;
        }
        // For one prompt, the final residual only needs the row selected
        // for logits. In mixed batches this need not be the last input row.
        int finalRow = outputs == 1 && rows >= 32 ? Meta[3] : -1;
        var shape = (rows, outputs, sample, partitions, finalRow);
        if (shape != lastShape)
        {
            commandCount = BuildCommands(rows, outputs, sample, partitions, finalRow);
            lastShape = shape;
        }
        device.Execute(commands.AsSpan(0, commandCount), Updates(rows), Result.AsSpan(0, sample ? outputs * Candidates : outputs), sample ? logits : ids);
    }

    // Diagnostic path for a single sequence. Split only at complete decoder
    // layer boundaries so fused CUDA operations still see their full inputs.
    internal void RunWithFeatures(int rows, int outputs, Span<float> features)
    {
        if (rows < 1 || rows > options.BatchTokens || outputs < 1 ||
            outputs > Math.Min(rows, options.HeadRows) || features.Length != 5 * rows * 6656)
            throw new ArgumentOutOfRangeException(nameof(rows));
        lastShape = default;
        int count = BuildCommands(rows, outputs, false, 1, -1);
        int start = 0;
        for (int tap = 0; tap < 5; tap++)
        {
            int next = 2 + 12 * tap;
            int end = start;
            while (end < count && commands[end].Layer != next) end++;
            if (end == count) throw new InvalidOperationException("Missing feature boundary");
            device.Execute(commands.AsSpan(start, end - start), tap == 0 ? Updates(rows) : [],
                features.Slice(tap * rows * 6656, rows * 6656), hidden);
            start = end;
        }
        device.Execute(commands.AsSpan(start, count - start), [], Result.AsSpan(0, outputs), ids);
    }

    private int BuildCommands(int rows, int outputs, bool sample, int partitions, int finalRow)
    {
        int count = 0, layer = 52;
        var e = weights.Embedding;
        commands[count++] = new(0, layer, 13, rows, 0, hidden, 6656, e.D, e.Q, e.S);
        commands[count++] = new(1, layer, 1, rows, hidden, hidden);
        // Reserve a distinct transform per diagonal. Packing these into one
        // grid fills more SMs than four independent 13-block launches.
        int stride = 6656 * ((rows + 63) / 64 * 64);
        void Multiply(Matrix m, int dst, int index)
        {
            commands[count++] = new(2, layer, m.N, rows, rotated + stride * index, dst, m.K, m.N, m.Q, m.S, m.G, m.R, rows);
        }
        void Project(Matrix m, int src, int dst, int n, int activationGate = 0)
        {
            commands[count++] = new(0, layer, m.K / 512, n, src, rotated, m.K, m.D, G: m.G, H: activationGate);
            commands[count++] = new(2, layer, m.N, n, rotated, dst, m.K, m.N, m.Q, m.S, m.G, m.R, n);
        }
        for (layer = 0; layer < 52; layer++)
        {
            var w = weights.Layers[layer];
            int ring = options.CacheMode(layer);
            if (layer == 0)
                commands[count++] = new(1, layer, 1, rows, hidden, normalized, w.InputNorm, 1);
            // On the matrix paths, K/V use the Q input packing from three
            // rows up. Other paths need their original rotation sections.
            if (layer == 51 && outputs == 0 && rows >= 3 && attentionTile != 0)
            {
                commands[count++] = new(0, layer, 26, rows, normalized, rotated, 6656, w.Key.D, w.Value.D, 0, 0, stride, 2);
                Multiply(w.Key, k, 0);
                Multiply(w.Value, v, 1);
                commands[count++] = new(3, layer, 2, rows, q, k, ring, options.PageBase, v, 32);
                return count;
            }
            commands[count++] = new(0, layer, 52, rows, normalized, rotated, 6656, w.Query.D, w.AttentionGate.D, w.Key.D, w.Value.D, stride, 4);
            Multiply(w.Query, q, 0);
            Multiply(w.AttentionGate, gate, 1);
            Multiply(w.Key, k, 2);
            Multiply(w.Value, v, 3);
            commands[count++] = new(3, layer, 34, rows, q, k, ring, options.PageBase, v);
            // An intermediate prefill chunk only needs the final layer's
            // cache writes. No downstream layer or output consumes its MLP.
            if (layer == 51 && outputs == 0)
                return count;
            // Sliding layers never attend to more than the last 2,048 tokens.
            int parts = ring == 0 ? partitions : Math.Min(partitions, rows == 1 && attentionTile == 64 ? 6 : 32);
            commands[count++] = new(5, layer, 32 * parts, rows, ring, options.PageBase, q, gate, temp, partials, parts);
            if (parts > 1)
                commands[count++] = new(9, layer, 32, rows, 0, 0, 0, gate, temp, partials, parts);
            int attention = temp, residual = hidden;
            if (layer == 51 && finalRow >= 0)
            {
                // K/V for every prompt row is now resident. No later layer
                // reads the remaining attention outputs or residuals.
                attention += finalRow * 4096;
                residual += finalRow * 6656;
                rows = 1;
            }
            Project(w.Output, attention, normalized, rows);
            commands[count++] = new(1, layer, 1, rows, normalized, residual, w.PostAttention, 3, w.PreMlp);
            commands[count++] = new(0, layer, 26, rows, normalized, rotated, 6656, w.Gate.D, w.Up.D, 0, 0, stride, 2);
            Multiply(w.Gate, gate, 0);
            Multiply(w.Up, up, 1);
            Project(w.Down, up, normalized, rows, gate);
            commands[count++] = new(1, layer, 1, rows, normalized, residual, w.PostMlp, 3, w.NextNorm);
        }
        if (outputs != 0)
        {
            layer = 53;
            commands[count++] = new(1, layer, 1, outputs, hidden, normalized, weights.FinalNorm, 4);
            Project(weights.Head, normalized, logits, outputs);
            if (sample)
            {
                commands[count++] = new(6, layer, Shards, outputs, logits, ids);
                commands[count++] = new(6, layer, 1, outputs, ids, logits, 1);
            }
            else
            {
                commands[count++] = new(4, layer, 128, outputs, logits, ids + options.HeadRows);
                commands[count++] = new(7, layer, 1, outputs, ids + options.HeadRows, ids);
            }
        }
        return count;
    }
    public void Dispose() => device.Dispose();
}
