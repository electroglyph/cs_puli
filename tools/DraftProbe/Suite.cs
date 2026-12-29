using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Puli;

internal static class Suite
{
    internal static readonly (string Name, string Text)[] Tasks =
    [
        ("JSON", "Return only JSON with keys name, age, city for Alice, 32, Paris."),
        ("Copy", "Repeat the phrase \"the quick brown fox jumps over the lazy dog\" exactly 20 times, one per line."),
        ("Python", "Write a Python function to check if a string is a palindrome."),
        ("Translation", "Translate into Spanish: The meeting was postponed until next Friday."),
        ("SQL", "Write a SQL query that lists the three customers with the largest order totals."),
        ("Math", "A bike costs $80 after a 20 percent discount. What was its original price?"),
        ("Fact", "Why does ice float? Answer in one sentence."),
        ("Explanation", "Explain why the seasons change to a curious child."),
        ("Description", "Describe a lighthouse in a storm in 90 words."),
        ("Story", "Write a story about a lighthouse."),
        ("Extraction", "Convert these records to a JSON array of objects with keys name, city and age. Output only JSON. Alice, Paris, 32; Bob, Rome, 29; Carla, Berlin, 41; David, London, 35; Eve, Oslo, 28; Fiona, Madrid, 52.")
    ];

    // Identify the checkpoint by content before any timed request.
    internal static string DraftHash(string directory)
    {
        using var weights = File.OpenRead(Path.Combine(directory, "model.safetensors"));
        return Convert.ToHexStringLower(SHA256.HashData(weights));
    }

    internal static async Task Run(string[] args)
    {
        if (args.Length != 4)
            throw new ArgumentException("suite MODEL BACKEND DEVICE DRAFT");
        string draftHash = DraftHash(args[3]);
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            BatchTokens: 512) { DisableDraftLookup = true };
        using var chat = new Chat(args[0]);
        int[] Encode(string text) => chat.Encode(Chat.Prompt(text, date: new DateOnly(2026, 12, 28)));
        var reference = new Dictionary<string, int[]>();
        foreach (var mode in new[] { "target", "default", "wide" })
        {
            var config = options with { DraftPath = mode == "target" ? null : args[3], Lookahead = mode == "wide" ? 15 : 0 };
            await using var engine = await PuliEngine.LoadAsync(config);
            await foreach (var _ in engine.GenerateAsync(Encode("Explain how a bicycle works."), 32)) { }
            for (int run = 1; run <= 3; run++)
            foreach (var (name, text) in Tasks)
            {
                var prompt = Encode(text);
                int limit = name == "Copy" ? 160 : 128;
                var ids = new List<int>(limit);
                long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
                var timer = Stopwatch.StartNew();
                double first = 0;
                await foreach (int id in engine.GenerateAsync(prompt, limit))
                {
                    if (ids.Count == 0) first = timer.Elapsed.TotalSeconds;
                    ids.Add(id);
                }
                double decode = timer.Elapsed.TotalSeconds - first;
                proposed = engine.ProposedTokens - proposed;
                accepted = engine.AcceptedTokens - accepted;
                if (engine.DraftLookupBlocks != 0 || engine.ReusedPromptTokens != 0 ||
                    ids.Count < 2 || (mode != "target" && proposed == 0))
                    throw new InvalidOperationException($"Invalid benchmark for {name}");
                reference.TryAdd(name, ids.ToArray());
                Console.WriteLine(JsonSerializer.Serialize(new {
                    draft_sha256 = config.DraftPath == null ? null : draftHash,
                    backend = config.Backend.ToString(), device = config.DeviceIndex, mode, width = config.ProposalLimit,
                    run, name, text, input = prompt.Length, first, decode, proposed, accepted,
                    exact = ids.SequenceEqual(reference[name]), ids
                }));
            }
        }
    }
}
