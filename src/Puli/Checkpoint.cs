using System.Runtime.InteropServices;
using System.Buffers.Binary;
using System.Text.Json;

namespace Puli;

public static class Checkpoint
{
    private static readonly string[] RequiredFiles =
    [
        "chat_template.jinja", "config.json", "generation_config.json", "pack.json", "tokenizer.json",
        "embedding.st", "head.st", "scales.st",
        .. Enumerable.Range(0, 52).Select(i => $"layer-{i:00}.st")
    ];

    public static void Verify(string directory)
    {
        Parallel.ForEach(RequiredFiles, new ParallelOptions { MaxDegreeOfParallelism = 4 },
            name => CheckFile(directory, name));
        ValidateConfiguration(directory);
    }

    internal static void CheckFile(string directory, string name)
    {
        string path = Path.Combine(directory, name);
        if (name.EndsWith(".st", StringComparison.Ordinal))
        {
            TensorFile.CheckFile(path, name);
            return;
        }
        using var stream = File.OpenRead(path);
        if (name.EndsWith(".json", StringComparison.Ordinal))
        {
            using var document = JsonDocument.Parse(stream);
        }
        else if (stream.Length == 0)
            throw new InvalidDataException($"Empty checkpoint file: {name}");
    }

    internal static void ValidateConfiguration(string directory)
    {
        using var pack = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "pack.json")));
        var metadata = pack.RootElement;
        if (metadata.GetProperty("format").GetString() != "glimmer-ternary-v1" ||
            metadata.GetProperty("layers").GetInt32() != 52 ||
            metadata.GetProperty("modality").GetString() != "text")
            throw new InvalidDataException("Unsupported target pack structure");
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        var text = config.RootElement.GetProperty("text_config");
        if (text.GetProperty("num_hidden_layers").GetInt32() != 52 ||
            text.GetProperty("hidden_size").GetInt32() != 6656 ||
            text.GetProperty("intermediate_size").GetInt32() != 19968 ||
            text.GetProperty("num_attention_heads").GetInt32() != 32 ||
            text.GetProperty("num_key_value_heads").GetInt32() != 2 ||
            text.GetProperty("head_dim").GetInt32() != 128 ||
            text.GetProperty("vocab_size").GetInt32() != 202048 ||
            text.GetProperty("sliding_window").GetInt32() != 2048 ||
            text.GetProperty("layer_types").GetArrayLength() != 52 ||
            text.GetProperty("layer_rope_theta").GetArrayLength() != 52)
            throw new InvalidDataException("Unsupported target model configuration");
    }
}

internal sealed class TensorFile
{
    private sealed record Entry(int Start, int Length, string Type, int[] Shape);
    private readonly record struct MatrixSpec(string Name, int K, int N, bool Ternary);
    private static readonly MatrixSpec[] Matrices =
    [
        new("self_attn.q_proj", 6656, 4096, true),
        new("self_attn.k_proj", 6656, 256, false),
        new("self_attn.v_proj", 6656, 256, false),
        new("self_attn.gate_proj", 6656, 4096, true),
        new("self_attn.o_proj", 4096, 6656, true),
        new("mlp.gate_proj", 6656, 19968, true),
        new("mlp.up_proj", 6656, 19968, true),
        new("mlp.down_proj", 19968, 6656, true)
    ];

    private readonly byte[] bytes;
    private readonly Dictionary<string, Entry> offsets;

    private TensorFile(string directory, string name, byte[]? storage)
    {
        using var stream = File.OpenRead(Path.Combine(directory, name));
        // Reuse the standard layer allocation when possible, but permit larger
        // headers and additional tensors in otherwise compatible checkpoints.
        if (storage is not null && storage.Length < stream.Length)
            storage = null;
        bytes = storage ?? GC.AllocateUninitializedArray<byte>(checked((int)stream.Length));
        stream.ReadExactly(bytes.AsSpan(0, checked((int)stream.Length)));
        int size = HeaderSize(bytes.AsSpan(0, 8), stream.Length, name);
        using var header = JsonDocument.Parse(bytes.AsMemory(8, size));
        offsets = ReadEntries(header.RootElement, stream.Length - 8 - size, 8 + size, name);
    }

    private static int HeaderSize(ReadOnlySpan<byte> prefix, long fileLength, string name)
    {
        long size = BinaryPrimitives.ReadInt64LittleEndian(prefix);
        if (size <= 0 || size > 64 * 1024 * 1024 || size > fileLength - 8 || size > int.MaxValue)
            throw new InvalidDataException($"Invalid tensor header: {name}");
        return (int)size;
    }

    private static Dictionary<string, Entry> ReadEntries(JsonElement header, long dataLength, long dataBase, string name)
    {
        var entries = new Dictionary<string, Entry>();
        var ranges = new List<(long Start, long End, string Name)>();
        foreach (var item in header.EnumerateObject())
        {
            if (item.Name == "__metadata__")
                continue;
            var range = item.Value.GetProperty("data_offsets");
            if (range.GetArrayLength() != 2)
                throw new InvalidDataException($"Invalid tensor range {item.Name} in {name}");
            long start = range[0].GetInt64(), end = range[1].GetInt64();
            if (start < 0 || end < start || end > dataLength || dataBase + end > int.MaxValue)
                throw new InvalidDataException($"Invalid tensor range {item.Name} in {name}");
            string type = item.Value.GetProperty("dtype").GetString() ??
                throw new InvalidDataException($"Missing tensor dtype {item.Name} in {name}");
            int[] shape = item.Value.GetProperty("shape").Deserialize<int[]>() ??
                throw new InvalidDataException($"Missing tensor shape {item.Name} in {name}");
            entries.Add(item.Name, new(checked((int)(dataBase + start)), checked((int)(end - start)), type, shape));
            ranges.Add((start, end, item.Name));
        }
        ranges = ranges.OrderBy(r => r.Start).ThenBy(r => r.End).ToList();
        for (int i = 1; i < ranges.Count; i++)
        {
            var previous = ranges[i - 1];
            var current = ranges[i];
            if (current.Start < previous.End)
                throw new InvalidDataException($"Overlapping tensors {previous.Name} and {current.Name} in {name}");
        }
        ValidateModel(name, entries);
        return entries;
    }

    private static void Expect(Dictionary<string, Entry> entries, string file, string key, string type, params int[] shape)
    {
        if (!entries.TryGetValue(key, out var entry) || entry.Type != type || !entry.Shape.SequenceEqual(shape))
            throw new InvalidDataException($"Unexpected tensor {key} in {file}");
        int size = shape.Aggregate(type == "U8" ? 1 : 2, (a, b) => checked(a * b));
        if (entry.Length != size)
            throw new InvalidDataException($"Unexpected tensor size {key} in {file}");
    }

    private static void ValidateModel(string name, Dictionary<string, Entry> entries)
    {
        if (name.StartsWith("layer-", StringComparison.Ordinal) &&
            int.TryParse(name.AsSpan(6, 2), out int layer) && layer is >= 0 and < 52)
        {
            foreach (var matrix in Matrices)
            {
                string prefix = matrix.Name + ".weight.";
                if (matrix.Ternary)
                {
                    Expect(entries, name, prefix + "q", "U8", checked((matrix.K * matrix.N + 4) / 5));
                    Expect(entries, name, prefix + "g", "U8", matrix.N, matrix.K / 64);
                    Expect(entries, name, prefix + "r", "F16", matrix.N, 1);
                }
                else
                    Expect(entries, name, prefix + "q", "U8", matrix.N, matrix.K / 2);
            }
            return;
        }
        if (name == "scales.st")
        {
            for (int i = 0; i < 52; i++)
            {
                foreach (string norm in new[] { "input", "post_attention", "pre_feedforward", "post_feedforward" })
                    Expect(entries, name, $"{i}.{norm}_layernorm.weight", "BF16", 6656);
                foreach (var matrix in Matrices)
                {
                    string prefix = $"{i}.{matrix.Name}.weight.";
                    Expect(entries, name, prefix + "s", matrix.Ternary ? "U8" : "F16",
                        matrix.N, matrix.K / (matrix.Ternary ? 128 : 64));
                    Expect(entries, name, prefix + "d", "F16", matrix.K);
                }
            }
            return;
        }
        if (name == "embedding.st")
        {
            Expect(entries, name, "model.language_model.embed_tokens.weight.q", "U8", 202048, 2496);
            Expect(entries, name, "model.language_model.embed_tokens.weight.s", "F16", 202048, 104);
            Expect(entries, name, "model.language_model.embed_tokens.weight.d", "F16", 6656);
            return;
        }
        if (name == "head.st")
        {
            Expect(entries, name, "lm_head.weight.q", "U8", 202048, 3328);
            Expect(entries, name, "lm_head.weight.s", "F16", 202048, 104);
            Expect(entries, name, "lm_head.weight.d", "F16", 6656);
            Expect(entries, name, "model.language_model.norm.weight", "BF16", 6656);
            return;
        }
        throw new InvalidDataException($"Unexpected tensor file: {name}");
    }

    internal static void CheckFile(string path, string name)
    {
        using var stream = File.OpenRead(path);
        Span<byte> prefix = stackalloc byte[8];
        stream.ReadExactly(prefix);
        int size = HeaderSize(prefix, stream.Length, name);
        byte[] header = new byte[size];
        stream.ReadExactly(header);
        using var document = JsonDocument.Parse(header);
        ReadEntries(document.RootElement, stream.Length - 8 - size, 8 + size, name);
    }

    // Read the next files while the engine packs and uploads the current one.
    // At most four standard layer buffers are live, plus the three shared files.
    internal static IEnumerable<TensorFile> ReadOrdered(string path, CancellationToken cancellationToken)
    {
        const int layerBytes = 105_438_666;
        var pending = new Queue<Task<TensorFile>>();
        var large = new Queue<Task<TensorFile>>();
        Task<TensorFile> Read(string name, byte[]? buffer = null) =>
            Task.Run(() => new TensorFile(path, name, buffer), cancellationToken);
        int workers = Math.Clamp(Environment.ProcessorCount, 1, 4);
        // A buffer is recycled only after its consumer finishes Upload.
        var slots = new byte[workers][];
        int next = 0;
        try
        {
            while (next <= 52 || pending.Count != 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                while (next <= 52 && pending.Count < workers)
                {
                    int index = next++;
                    // Hide the two large vocabulary reads behind the last 36 layers.
                    if (index == 16)
                    {
                        large.Enqueue(Read("embedding.st"));
                        large.Enqueue(Read("head.st"));
                    }
                    if (index == 0)
                        pending.Enqueue(Read("scales.st"));
                    else
                        pending.Enqueue(Read($"layer-{index - 1:00}.st", slots[index % workers] ??= GC.AllocateUninitializedArray<byte>(layerBytes)));
                }
                yield return pending.Dequeue().GetAwaiter().GetResult();
            }
            while (large.Count > 0)
                yield return large.Dequeue().GetAwaiter().GetResult();
        }
        finally
        {
            // Preserve the original failure when a read or upload aborts.
            Task.WhenAll(pending.Concat(large).Cast<Task>()).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing).GetAwaiter().GetResult();
        }
    }

    public ReadOnlySpan<byte> Get(string key)
    {
        var entry = offsets[key];
        return bytes.AsSpan(entry.Start, entry.Length);
    }
}

// Four base-3 bytes become twenty 2-bit codes. Preserve packing across row ends.
internal static class Ternary
{
    private static readonly uint[] Table = Enumerable.Range(0, 243).Select(v =>
    {
        uint bits = 0;
        for (int i = 0; i < 5; i++, v /= 3)
            bits |= (uint)(v % 3) << (2 * i);
        return bits;
    }).ToArray();

    internal static void WriteLookup(Span<byte> output) => Table.CopyTo(MemoryMarshal.Cast<byte, uint>(output));

    internal static void Repack(ReadOnlySpan<byte> src, Span<byte> dst)
    {
        int input = 0, output = 0;
        while (output + 5 <= dst.Length)
        {
            ulong bits = Table[src[input]] | (Table[src[input + 1]] << 10) | (Table[src[input + 2]] << 20) | ((ulong)Table[src[input + 3]] << 30);
            BinaryPrimitives.WriteUInt32LittleEndian(dst[output..], (uint)bits);
            dst[output + 4] = (byte)(bits >> 32);
            input += 4;
            output += 5;
        }
        ulong tail = 0;
        for (int i = input; i < src.Length; i++)
            tail |= (ulong)Table[src[i]] << ((i - input) * 10);
        while (output < dst.Length)
        {
            dst[output++] = (byte)tail;
            tail >>= 8;
        }
    }
}

internal readonly record struct Matrix(int K, int N, int Q, int S, int D, int G, int R);
internal sealed class Layer
{
    public Matrix Query, Key, Value, AttentionGate, Output, Gate, Up, Down;
    public int InputNorm, PostAttention, PreMlp, PostMlp, NextNorm;
}

internal sealed class Weights
{
    internal readonly Layer[] Layers = new Layer[52];
    internal readonly Matrix Embedding, Head;
    internal readonly int FinalNorm;

    // Only the Vulkan upload runs on a worker. Keep one operation in
    // flight so packing the next layer can overlap transfers and conversion.
    private sealed class LayerUpload(Device device, byte[] spare) : IDisposable
    {
        private Task pending = Task.CompletedTask;
        public byte[] Submit(int layer, byte[] packed, int bytes, int cache)
        {
            pending.GetAwaiter().GetResult();
            var next = spare;
            spare = packed;
            pending = Task.Run(() => device.Upload(layer, packed.AsSpan(0, bytes), cache));
            return next;
        }

        public void Dispose() => pending.GetAwaiter().GetResult();
    }

    internal Weights(EngineOptions options, Device device, CancellationToken cancellationToken)
    {
        string path = options.ModelPath;
        foreach (string name in new[] { "pack.json", "config.json", "generation_config.json" })
            Checkpoint.CheckFile(path, name);
        Checkpoint.ValidateConfiguration(path);
        using var files = TensorFile.ReadOrdered(path, cancellationToken).GetEnumerator();
        TensorFile ReadNext() => files.MoveNext() ? files.Current : throw new EndOfStreamException();
        var scales = ReadNext();
        var buffer = GC.AllocateUninitializedArray<byte>(160 * 1024 * 1024);
        int cursor = 256;
        int Add(ReadOnlySpan<byte> source)
        {
            int word = cursor / 4;
            source.CopyTo(buffer.AsSpan(cursor));
            cursor += source.Length;
            return word;
        }
        // Six 32-byte matrix descriptors, two Q4 offsets, then lookups.
        // Build once in the prefix that survives all 52 layer uploads.
        int scaleTable = options.Backend == Backend.Cuda ? 1024 : 1280;
        if (options.Backend == Backend.Vulkan)
            Ternary.WriteLookup(buffer.AsSpan(256, 1024));
        var lookup = MemoryMarshal.Cast<byte, float>(buffer.AsSpan(scaleTable, 4096));
        ReadOnlySpan<float> gainTable = [0.62f, 0.86f, 1.12f, 1.48f];
        for (int j = 0; j < 1024; j++)
            lookup[j] = MathF.Pow(2f, (j / 4 - 128) / 24f) * gainTable[j % 4];
        LayerUpload? uploads = null;
        if (options.Backend == Backend.Vulkan && Environment.ProcessorCount >= 8)
        {
            byte[] spare = GC.AllocateUninitializedArray<byte>(buffer.Length);
            buffer.AsSpan(0, scaleTable + 4096).CopyTo(spare);
            uploads = new(device, spare);
        }
        using (uploads)
        for (int i = 0; i < 52; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            cursor = scaleTable + 4096;
            int maps = 0, quads = 0;
            var file = ReadNext();
            Matrix Load(string name, int k, int n, bool ternary = true)
            {
                string w = name + ".weight.";
                string prefix = $"{i}." + w;
                int q = cursor / 4;
                if (ternary)
                {
                    var map = MemoryMarshal.Cast<byte, int>(buffer.AsSpan(32 * maps++, 32));
                    map[0] = q;
                    map[1] = k;
                    map[2] = n;
                    map[3] = (cursor + k * n / 4) / 4;
                    file.Get(w + "q").CopyTo(buffer.AsSpan(cursor));
                    cursor += k * n / 4;
                    // Keep scales and gains adjacent for the tiled Vulkan upload.
                    int meta = Add(scales.Get(prefix + "s"));
                    int gains = Add(file.Get(w + "g"));
                    if (options.Backend == Backend.Cuda)
                        cursor += k * n / 128;
                    return new(k, n, q, meta, Add(scales.Get(prefix + "d")), gains, Add(file.Get(w + "r")));
                }
                if (options.Backend == Backend.Cuda)
                    MemoryMarshal.Cast<byte, int>(buffer.AsSpan(192, 8))[quads++] = q;
                Add(file.Get(w + "q"));
                return new(k, n, q, Add(scales.Get(prefix + "s")), Add(scales.Get(prefix + "d")), 0, 0);
            }
            int Norm(string key) => Add(scales.Get($"{i}.{key}_layernorm.weight"));
            Layers[i] = new()
            {
                Query = Load("self_attn.q_proj", 6656, 4096),
                Key = Load("self_attn.k_proj", 6656, 256, false),
                Value = Load("self_attn.v_proj", 6656, 256, false),
                AttentionGate = Load("self_attn.gate_proj", 6656, 4096),
                Output = Load("self_attn.o_proj", 4096, 6656),
                Gate = Load("mlp.gate_proj", 6656, 19968),
                Up = Load("mlp.up_proj", 6656, 19968),
                Down = Load("mlp.down_proj", 19968, 6656),
                InputNorm = Norm("input"),
                PostAttention = Norm("post_attention"),
                PreMlp = Norm("pre_feedforward"),
                PostMlp = Norm("post_feedforward"),
                NextNorm = i == 51 ? 0 : Add(scales.Get($"{i + 1}.input_layernorm.weight"))
            };
            int capacity = options.LayerCapacity(i);
            int cache = checked((capacity + options.PrefixCapacity) * 1024);
            if (uploads == null)
                device.Upload(i, buffer.AsSpan(0, cursor), cache);
            else
                buffer = uploads.Submit(i, buffer, cursor, cache);
        }
        buffer = GC.AllocateUninitializedArray<byte>(715_000_000);
        Matrix Special(int index, string name)
        {
            cancellationToken.ThrowIfCancellationRequested();
            cursor = 256;
            var file = ReadNext();
            var matrix = new Matrix(6656, 202048, Add(file.Get(name + ".q")), Add(file.Get(name + ".s")), Add(file.Get(name + ".d")), 0, 0);
            if (index == 53)
            {
                Add(file.Get("model.language_model.norm.weight"));
                var head = MemoryMarshal.Cast<byte, int>(buffer.AsSpan(0, 16));
                head[0] = matrix.Q;
                head[1] = matrix.K;
                head[2] = matrix.N;
                head[3] = matrix.S;
            }
            device.Upload(index, buffer.AsSpan(0, cursor), 0);
            return matrix;
        }
        Embedding = Special(52, "model.language_model.embed_tokens.weight");
        Head = Special(53, "lm_head.weight");
        FinalNorm = cursor / 4 - 3328;
    }
}
