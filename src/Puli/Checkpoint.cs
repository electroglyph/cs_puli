using System.Runtime.InteropServices;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace Puli;

public static class Checkpoint
{
    private static readonly Dictionary<string, string> Hashes = ReadManifest();
    private static Dictionary<string, string> ReadManifest()
    {
        using var stream = typeof(Checkpoint).Assembly.GetManifestResourceStream("Puli.Checkpoint.sha256")!;
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd().Split('\n', StringSplitOptions.RemoveEmptyEntries).ToDictionary(line => line[66..].Trim(), line => line[..64]);
    }
    public static void Verify(string directory)
    {
        Parallel.ForEach(Hashes.Keys, new ParallelOptions { MaxDegreeOfParallelism = 4 },
            name => CheckFile(directory, name));
    }
    internal static void Validate(string name, byte[] hash)
    {
        if (!Convert.ToHexString(hash).Equals(Hashes[name], StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Wrong checkpoint or corrupt file: {name}");
    }
    internal static void CheckFile(string directory, string name)
    {
        using var input = File.OpenRead(Path.Combine(directory, name));
        Validate(name, SHA256.HashData(input));
    }
}

internal sealed class TensorFile
{
    private readonly byte[] bytes;
    private readonly Dictionary<string, (int Start, int Length)> offsets = [];
    private TensorFile(string directory, string name, byte[]? storage)
    {
        using var stream = File.OpenRead(Path.Combine(directory, name));
        if (storage is not null && storage.Length != stream.Length)
            throw new InvalidDataException($"Unexpected size for {name}");
        bytes = storage ?? GC.AllocateUninitializedArray<byte>(checked((int)stream.Length));
        stream.ReadExactly(bytes);
        // Exact file digests also pin all tensor shapes, types and offsets.
        Checkpoint.Validate(name, SHA256.HashData(bytes));
        int size = checked((int)BinaryPrimitives.ReadInt64LittleEndian(bytes));
        using var header = JsonDocument.Parse(bytes.AsMemory(8, size));
        foreach (var entry in header.RootElement.EnumerateObject())
        {
            if (entry.Name == "__metadata__")
                continue;
            var range = entry.Value.GetProperty("data_offsets");
            int start = range[0].GetInt32();
            offsets.Add(entry.Name, (checked(8 + size + start), range[1].GetInt32() - start));
        }
    }
    // Hash the next files while the engine packs and uploads the current one.
    // At most four 101 MiB layer buffers are live, plus the three shared files.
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
        var (start, length) = offsets[key];
        return bytes.AsSpan(start, length);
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
