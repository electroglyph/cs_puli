using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Puli;

// All draft work and per-slot KV live on the target device. Descriptor
// sets 54..58 hold draft layers, 59 the adapter and selector, 60/61 reuse
// the target's embedding and head. Offsets count 32-bit words.
internal sealed class NativeDraft
{
    private const int Width = 6656, Window = 2048, Records = 256, MaxQuery = 64;
    private readonly Device device;
    private readonly Weights weights;
    private readonly int tile;
    internal readonly DraftTree? Tree;
    private readonly int[] meta = new int[16384];
    private readonly int[] targetMeta;
    private readonly EngineOptions options;
    private readonly int historyRows;
    private readonly bool paged;
    private readonly Command[] commands = new Command[256];
    private readonly Dictionary<string, int> tensors = new();
    private readonly int packed, context, hidden, norm, delta, z, q, k, v, att, gate, up, temp,
        logits, shortlist, scores, projection, result;
    private int used;
    private (int Rows, int Context, int Queries, int Count) last;

    internal static bool Supports(string path)
    {
        using var cfg = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(path, "config.json")));
        var root = cfg.RootElement;
        return root.TryGetProperty("quantization_config", out var quant) &&
            quant.GetProperty("quant_method").GetString() == "puli_dflash_symmetric_g64_v1" &&
            quant.GetProperty("group_size").GetInt32() == 64 &&
            root.GetProperty("num_hidden_layers").GetInt32() == 5 &&
            root.GetProperty("dflash_config").GetProperty("target_layer_ids").Deserialize<int[]>()!
                .SequenceEqual([1, 13, 25, 37, 49]);
    }

    internal NativeDraft(string path, Device device, Weights weights, EngineOptions options, int tile, int[] targetMeta)
    {
        this.device = device;
        this.weights = weights;
        this.tile = tile;
        if (options.VerificationLimit == 15 && Environment.GetEnvironmentVariable("PULI_TREE") == "1" && device.SupportsDraftTree())
            Tree = new DraftTree();
        this.options = options;
        this.targetMeta = targetMeta;
        // Use the smaller of per-slot rings and the shared target page pool.
        // Pages are already exclusively owned until the scheduler retires the slot.
        paged = options.CacheTokens < options.Slots * Window;
        historyRows = options.DraftHistory;
        int batch = options.BatchTokens;
        int cursor = batch * Width * 5;
        int Reserve(int words)
        {
            int offset = cursor;
            cursor += words;
            return offset;
        }
        int padded = (batch + MaxQuery + 31) / 32 * 32;
        packed = Reserve(padded * Width * 5 / 2);
        context = Reserve((batch + MaxQuery) * Width);
        hidden = Reserve(MaxQuery * Width);
        norm = Reserve(MaxQuery * Width);
        delta = Reserve(MaxQuery * 1664);
        z = Reserve(MaxQuery * Width);
        q = Reserve(MaxQuery * 4096);
        k = Reserve((batch + MaxQuery) * 1024);
        v = Reserve((batch + MaxQuery) * 1024);
        att = Reserve(MaxQuery * 4096);
        gate = Reserve(MaxQuery * 19968);
        up = Reserve(MaxQuery * 19968);
        temp = Reserve(MaxQuery * Width);
        logits = Reserve(MaxQuery * 202048);
        shortlist = Reserve(MaxQuery * 6400);
        scores = Reserve(MaxQuery * 128);
        projection = Reserve(MaxQuery * 256);
        result = Reserve(Tree == null ? MaxQuery : DraftTree.Words);
        device.InitDraft(cursor * 4);
        Upload(path, options.DraftRows);
        Console.Error.WriteLine($"Native {(options.Backend == Backend.Cuda ? "CUDA" : "Vulkan")} DFlash-2 INT4 G64, matrix tile {tile}" + (Tree == null ? "" : ", tree verification"));
    }

    private void Upload(string path, int cacheRows)
    {
        using var file = File.OpenRead(Path.Combine(path, "model.safetensors"));
        using var reader = new BinaryReader(file);
        long length = reader.ReadInt64();
        if (length is <= 0 or > 16777216)
            throw new InvalidDataException("Invalid draft header");
        using var header = JsonDocument.Parse(reader.ReadBytes((int)length));
        byte[] data = GC.AllocateUninitializedArray<byte>(384 << 20);
        int cursor, matrices;
        int Add(string key, string type, params int[] shape)
        {
            var entry = header.RootElement.GetProperty(key);
            var offsets = entry.GetProperty("data_offsets");
            long start = offsets[0].GetInt64();
            int size = shape.Aggregate(type == "U8" ? 1 : 2, (a, b) => checked(a * b));
            if (entry.GetProperty("dtype").GetString() != type ||
                !entry.GetProperty("shape").Deserialize<int[]>()!.SequenceEqual(shape) ||
                start < 0 || start > file.Length - 8 - length - size || offsets[1].GetInt64() != start + size)
                throw new InvalidDataException("Unexpected draft tensor " + key);
            int offset = cursor / 4;
            tensors.Add(key, offset);
            file.Position = start + 8 + length;
            var target = data.AsSpan(cursor, size);
            file.ReadExactly(target);
            if (type == "U8")
            {
                // Each G64 matrix has a whole number of SIMD vectors.
                var bias = new Vector<byte>(0x88);
                foreach (ref var word in MemoryMarshal.Cast<byte, Vector<byte>>(target))
                    word ^= bias;
            }
            cursor += size;
            return offset;
        }
        void Matrix(string key, int input, int output)
        {
            int codes = Add(key + ".weight.q4", "U8", output, input / 2);
            int scales = Add(key + ".weight.scale", "F16", output, input / 64);
            var desc = MemoryMarshal.Cast<byte, int>(data.AsSpan(4 + 16 * matrices++, 16));
            desc[0] = codes;
            desc[1] = input;
            desc[2] = output;
            desc[3] = scales;
        }
        for (int i = 0; i < 6; i++)
        {
            cursor = 256;
            matrices = 0;
            if (i == 5)
            {
                Matrix("fc", 5 * Width, Width);
                Add("hidden_norm.weight", "BF16", Width);
                Add("norm.weight", "BF16", Width);
                Add("candidate_selector.hidden_projection.weight", "BF16", 256, Width);
                Add("candidate_selector.predecessor_codebook", "BF16", 202048, 256);
                Add("candidate_selector.successor_codebook", "BF16", 202048, 256);
            }
            else
            {
                string p = $"layers.{i}.";
                string a = p + "self_attn.";
                Matrix(a + "q_proj", Width, 4096);
                Matrix(a + "k_proj", Width, 1024);
                Matrix(a + "v_proj", Width, 1024);
                Matrix(a + "o_proj", 4096, Width);
                Matrix(p + "mlp.gate_proj", Width, 19968);
                Matrix(p + "mlp.up_proj", Width, 19968);
                Matrix(p + "mlp.down_proj", 19968, Width);
                Add(a + "q_norm.weight", "BF16", 128);
                Add(a + "k_norm.weight", "BF16", 128);
                Add(p + "input_layernorm.weight", "BF16", Width);
                Add(p + "post_attention_layernorm.weight", "BF16", Width);
                foreach (string conv in new[] { "attention_conv.", "mlp_conv." })
                {
                    Add(p + conv + "kernel_projection.weight", "BF16", 1664, Width);
                    Add(p + conv + "base_kernel", "BF16", 2, 2, Width);
                }
            }
            // CUDA pretiles the BF16 projections at upload. The final three
            // header words contain their count and word offsets.
            if (options.Backend == Backend.Cuda)
            {
                var dense = MemoryMarshal.Cast<byte, int>(data.AsSpan(244, 12));
                dense[0] = i == 5 ? 1 : 2;
                dense[1] = tensors[i == 5 ? "candidate_selector.hidden_projection.weight"
                    : $"layers.{i}.attention_conv.kernel_projection.weight"];
                dense[2] = i == 5 ? 0 : tensors[$"layers.{i}.mlp_conv.kernel_projection.weight"];
            }
            BitConverter.TryWriteBytes(data.AsSpan(), matrices);
            device.Upload(54 + i, data.AsSpan(0, cursor), i == 5 ? 0 : cacheRows * 1024 * 4);
        }
    }

    private void Emit(Command command) => commands[used++] = command;
    private int Address(int slot, int position)
    {
        if (slot == options.Slots)
            return historyRows + 16 * options.Slots + position;
        if (!paged)
            return slot * Window + position % Window;
        return 16 * targetMeta[options.PageBase + slot * 8192 + position / 16] + position % 16;
    }

    internal void RestorePrefixes(ReadOnlySpan<int> slots)
    {
        int rows = 0;
        for (int i = 0; i < slots.Length; i += 4)
        {
            int length = slots[i];
            // Each row uses two metadata words and eight workgroups.
            if (rows + length > Math.Min(meta.Length / 2, 65535 / 8))
            {
                CopyRows(rows);
                rows = 0;
            }
            MapPrefix(options.Slots, slots[i + 2], length, rows);
            rows += length;
        }
        if (rows != 0)
            CopyRows(rows);
    }

    internal void CopyPrefix(int from, int to, int length)
    {
        MapPrefix(from, to, length, 0);
        CopyRows(length);
    }

    private void MapPrefix(int from, int to, int length, int start)
    {
        for (int j = 0; j < length; j++)
        {
            meta[2 * (start + j)] = Address(from, j);
            meta[2 * (start + j) + 1] = Address(to, j);
        }
    }

    private void CopyRows(int length)
    {
        used = 0;
        last = default;
        for (int i = 0; i < 5; i++)
            Emit(new(60, 54 + i, length * 8, 1));
        device.RunDraft(commands.AsSpan(0, used), meta.AsSpan(0, 2 * length), [], 0);
    }

    // Adaptive decoding alternates between short and full verification blocks.
    // Score only the requested depths, even when the result buffer holds 15.
    private bool Branch(int count, int batch) => Tree != null && count > 1 && batch == 1;

    internal void Run(int rows, ReadOnlySpan<int> requests, int count, Span<int> ids, int path)
    {
        int records = requests.Length / 5;
        int batch = count == 0 ? 0 : ids.Length / count;
        int queries = count == 0 ? 0 : batch * (count + 1);
        if (batch > records || queries > MaxQuery || ids.Length != batch * count)
            throw new InvalidOperationException("DFlash query budget exceeded");
        int n = 0;
        for (int i = 0; i < records; i++)
        {
            var r = requests.Slice(5 * i, 5);
            for (int j = 0; j < r[3]; j++, n++)
            {
                int pos = r[1] + j, m = Records + 4 * n;
                meta[m] = path == 0 ? r[2] + j : System.Numerics.BitOperations.TrailingZeroCount((uint)path);
                path &= path - 1;
                meta[m + 1] = r[0];
                meta[m + 2] = pos;
                meta[m + 3] = Address(r[0], pos);
            }
        }
        int words = Records + 4 * (n + queries);
        for (int i = 0; i < batch && count > 0; i++)
        {
            var r = requests.Slice(5 * i, 5);
            int end = r[1] + r[3];
            int index = r[0] * Window;
            if (paged)
            {
                // At most 129 physical pages per window, including partial edges.
                index = words;
                int firstPage = Math.Max(0, end - Window) / 16;
                int pages = (end + 15) / 16 - firstPage;
                targetMeta.AsSpan(options.PageBase + r[0] * 8192 + firstPage, pages).CopyTo(meta.AsSpan(words));
                words += pages;
            }
            for (int j = 0; j <= count; j++)
            {
                int token = i * (count + 1) + j;
                int m = Records + 4 * (n + token);
                meta[4 * token] = j == 0 ? r[4] : 201818;
                // RMSNorm gathers the non-anchor rows with the same metadata
                // field used by the target's final normalization.
                if (j != 0)
                    meta[4 * (i * count + j - 1) + 3] = token;
                meta[m + 1] = index;
                meta[m + 2] = end + j;
                meta[m + 3] = historyRows + r[0] * 16 + j;
            }
        }
        var shape = (rows, n, queries, count);
        if (shape != last)
        {
            Build(rows, n, queries, count, batch);
            last = shape;
        }
        if (Branch(count, batch))
        {
            device.RunDraft(commands.AsSpan(0, used), meta.AsSpan(0, words), Tree!.Scores.AsSpan(0, count * DraftTree.WordsPerDepth), result);
            Tree.Record(requests[0], ids);
        }
        else
            device.RunDraft(commands.AsSpan(0, used), meta.AsSpan(0, words), ids, result);
    }

    private void Build(int rows, int n, int queries, int count, int batch)
    {
        used = 0;
        int layer = 59;
        int T(string name) => tensors[name];
        void Pack(int src, int width, int size, bool dense = false, int featureRows = 0, int activation = 0) =>
            Emit(new(54, layer, width / 256, size, src, packed, width, tile, featureRows, activation, dense ? 1 : 0));
        void Project(string name, int width, int output, int dst, int size, bool dense = false)
        {
            int op = (dense ? 52 : 50) + (tile == 16 ? 1 : 0);
            // A larger prefill can reuse every decoded G64 block across two tiles.
            int rowsPerGroup = tile;
            if (!dense && size > tile)
            {
                op = tile == 16 ? 61 : 62;
                rowsPerGroup *= 2;
            }
            int codes = T(name + (dense ? ".weight" : ".weight.q4"));
            int scale = dense ? 0 : T(name + ".weight.scale");
            Emit(new(op, layer, output / tile, (size + rowsPerGroup - 1) / rowsPerGroup, packed, dst, width, output, codes, scale, I: size));
        }
        void Prepare(string prefix, string normalizer, int destination)
        {
            Emit(new(14, layer, 1, queries, hidden, norm, T(normalizer + ".weight")));
            Pack(norm, Width, queries, true);
            Project(prefix + ".kernel_projection", Width, 1664, delta, queries, true);
            Emit(new(55, layer, 52, queries, norm, destination, delta, T(prefix + ".base_kernel"), 0, count + 1));
        }
        Pack(0, 5 * Width, n, featureRows: rows);
        Project("fc", 5 * Width, Width, context, n);
        Emit(new(14, layer, 1, n, context, context, T("hidden_norm.weight")));
        var embed = weights.Embedding;
        if (queries > 0)
            Emit(new(0, 60, 13, queries, 0, hidden, Width, embed.D, embed.Q, embed.S));
        for (int i = 0; i < 5; i++)
        {
            layer = 54 + i;
            string p = $"layers.{i}.", a = p + "self_attn.";
            if (queries > 0)
            {
                // Append the noncausal query block directly after the verified rows.
                Prepare(p + "attention_conv", p + "input_layernorm", context + n * Width);
                Pack(context + n * Width, Width, queries);
                Project(a + "q_proj", Width, 4096, q, queries);
            }
            // History-only steps reuse the same normalized tile across all five layers.
            if (i == 0 || queries != 0)
                Pack(context, Width, n + queries);
            Project(a + "k_proj", Width, 1024, k, n + queries);
            Project(a + "v_proj", Width, 1024, v, n + queries);
            Emit(new(56, layer, 40, n + queries, q, k, v, T(a + "q_norm.weight"), T(a + "k_norm.weight"), n));
            if (queries == 0)
                continue;
            Emit(new(57, layer, 32, queries, q, att, n, count + 1, paged ? 1 : 0));
            Pack(att, 4096, queries);
            Project(a + "o_proj", 4096, Width, temp, queries);
            Emit(new(55, layer, 52, queries, temp, hidden, delta, T(p + "attention_conv.base_kernel"), 1, count + 1));
            Prepare(p + "mlp_conv", p + "post_attention_layernorm", z);
            Pack(z, Width, queries);
            Project(p + "mlp.gate_proj", Width, 19968, gate, queries);
            Project(p + "mlp.up_proj", Width, 19968, up, queries);
            Pack(up, 19968, queries, activation: gate);
            Project(p + "mlp.down_proj", 19968, Width, temp, queries);
            Emit(new(55, layer, 52, queries, temp, hidden, delta, T(p + "mlp_conv.base_kernel"), 1, count + 1));
        }
        if (queries == 0)
            return;
        layer = 59;
        int tokens = count * batch;
        Emit(new(14, layer, 1, tokens, hidden, norm, T("norm.weight"), 4));
        Pack(norm, Width, tokens, true);
        Project("candidate_selector.hidden_projection", Width, 256, projection, tokens, true);
        var head = weights.Head;
        Emit(new(0, 61, 13, tokens, norm, packed, Width, head.D, I: tile == 8 ? 16 : 32));
        Emit(new(tile == 8 ? 26 : 36, 61, 202048 / tile, (tokens + tile - 1) / tile, packed, logits, Width, 202048, head.Q, head.S, I: tokens));
        Emit(new(6, 61, 50, tokens, logits, shortlist));
        Emit(new(6, 61, 1, tokens, shortlist, scores, 1));
        bool branch = Branch(count, batch);
        Emit(new(59, layer, branch ? count : 1, batch, scores, projection, count, T("candidate_selector.predecessor_codebook"),
            T("candidate_selector.successor_codebook"), result, branch ? 1 : 0));
    }
}
