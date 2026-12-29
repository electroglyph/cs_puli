using System.Text.Json;
using Puli;

// Evaluate both drafters at every possible anchor, even those skipped
// by an earlier successful proposal. Timing this replay would be misleading.
internal static class Anchors
{
    internal static void Run(string[] args)
    {
        if (args.Length != 6)
            throw new ArgumentException("anchors MODEL BACKEND DEVICE V1 V2 COMPARISON.jsonl");
        var config = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            Slots: 1, BatchTokens: 512, CacheTokens: 4096, Lookahead: 15);
        using var chat = new Chat(args[0]);
        var references = new Dictionary<string, int[]>();
        foreach (string line in File.ReadLines(args[5]))
        {
            using var doc = JsonDocument.Parse(line);
            var row = doc.RootElement;
            if (row.GetProperty("version").GetInt32() != 0 || row.GetProperty("concurrency").GetInt32() != 1)
                continue;
            if (row.GetProperty("backend").GetString() != args[1] || row.GetProperty("device").GetInt32() != config.DeviceIndex)
                throw new InvalidDataException("Wrong reference device");
            var result = row.GetProperty("results")[0];
            references.Add(result.GetProperty("Name").GetString()!, result.GetProperty("Ids").Deserialize<int[]>()!);
        }
        foreach (int version in new[] { 1, 2 })
        {
            var options = config with { DraftPath = args[version + 2] };
            string hash = Suite.DraftHash(options.DraftPath);
            using var target = new Forward(options, default);
            using var draft = new DraftWorker(options, target);
            if (draft.Tree != null) throw new InvalidOperationException("Disable PULI_TREE");
            for (int page = 0; page < options.CacheTokens / 16; page++)
                target.Meta[options.PageBase + page] = page;
            foreach (var (name, text) in Comparison.Tasks)
            {
                int[] prompt = Comparison.Encode(chat, text), ids = references[name];
                if (prompt.Length + ids.Length > options.CacheTokens) throw new InvalidDataException(name);
                foreach (int width in new[] { 3, config.Backend == Backend.Cuda ? 6 : 7, 15 })
                {
                    var matches = Replay(target, draft, prompt, ids, width, options.BatchTokens);
                    Console.WriteLine(JsonSerializer.Serialize(new {
                        backend = args[1], device = config.DeviceIndex, version, draft_sha256 = hash, name, width, matches
                    }));
                }
            }
        }
    }

    private static int[] Replay(Forward target, DraftWorker draft, int[] prompt, int[] ids, int width, int batch)
    {
        void ForwardChunk(ReadOnlySpan<int> tokens, int position)
        {
            for (int j = 0; j < tokens.Length; j++)
            {
                target.Meta[4 * j] = tokens[j];
                target.Meta[4 * j + 1] = position + j;
                target.Meta[4 * j + 2] = 0;
            }
            target.Run(tokens.Length, 0, false);
        }
        int pos = 0;
        while (prompt.Length - pos > batch)
        {
            ForwardChunk(prompt.AsSpan(pos, batch), pos);
            draft.Add(0, pos, 0, batch);
            draft.Run(batch, 0, [], 0);
            pos += batch;
        }
        int rows = prompt.Length - pos;
        ForwardChunk(prompt.AsSpan(pos), pos);
        var result = new int[ids.Length - 1];
        Span<int> proposals = stackalloc int[width];
        for (int i = 0; i < result.Length; i++)
        {
            // Causal target activations can be computed together. Expose
            // only the next verified feature row to the assistant each time.
            if (i == 0)
                draft.Add(0, pos, 0, rows, ids[0]);
            else
            {
                if (i == 1)
                {
                    rows = ids.Length - 2;
                    ForwardChunk(ids.AsSpan(0, rows), prompt.Length);
                }
                draft.Add(0, prompt.Length + i - 1, i - 1, 1, ids[i]);
            }
            draft.Run(rows, width, proposals, width);
            result[i] = proposals.CommonPrefixLength(ids.AsSpan(i + 1));
        }
        return result;
    }
}
