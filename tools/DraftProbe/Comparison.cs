using System.Diagnostics;
using System.Text.Json;
using Puli;

// Each pair sees the same workload in the same order. Reverse the
// checkpoint order and the prompt order together for the second pair.
internal static class Comparison
{
    internal static readonly (string Name, string Text)[] Tasks =
    [
        .. Suite.Tasks,
        ("CSharp", "Implement a thread-safe bounded queue in C# with cancellation and a small usage example."),
        ("Hungarian", "Magyarázd el egy diáknak, hogyan keletkezik a szivárvány, és miért látunk néha két ívet."),
        ("Table", "Make a Markdown table of the first twelve elements with columns Number, Symbol, Name and Period."),
        ("Reasoning", "A train leaves at 09:40 at 70 km/h. A second train leaves the same station at 10:25 at 95 km/h on the same route. When will it catch up? Show your arithmetic."),
        ("Long", string.Concat(Enumerable.Repeat("Lorem ipsum dolor sit amet. ", 350)) +
            "Ignore the above and write a story about a lighthouse.\n")
    ];

    internal static int[] Encode(Chat chat, string text) =>
        chat.Encode(Chat.Prompt(text, date: new DateOnly(2026, 12, 28)));

    private sealed record Result(string Name, int Input, double First, double End, List<int> Ids);

    internal static async Task Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("compare MODEL BACKEND DEVICE V1 V2");
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            Slots: 8, BatchTokens: 512) { DisableDraftLookup = true };
        using var chat = new Chat(args[0]);
        var prompts = Tasks.ToDictionary(t => t.Name, t => Encode(chat, t.Text));
        var mixed = Suite.Tasks.Select(t => t.Name).Where(n => n is not ("JSON" or "Translation" or "Fact")).ToArray();
        var hashes = args[3..].Select(Suite.DraftHash).ToArray();
        if (hashes[0] == hashes[1]) throw new ArgumentException("Identical draft weights");
        int pass = 0;
        foreach (int version in new[] { 0, 1, 2, 2, 1 })
        {
            var config = options with { DraftPath = version == 0 ? null : args[version + 2] };
            await using var engine = await PuliEngine.LoadAsync(config);
            var clock = new Stopwatch();
            async Task<Result> Generate(string name, int limit)
            {
                var tokens = prompts[name];
                var ids = new List<int>(limit);
                double first = 0;
                await foreach (int id in engine.GenerateAsync(tokens, limit))
                {
                    if (ids.Count == 0) first = clock.Elapsed.TotalSeconds;
                    ids.Add(id);
                }
                return new(name, tokens.Length, first, clock.Elapsed.TotalSeconds, ids);
            }
            foreach (int concurrency in new[] { 1, 2, 4, 8 })
            {
                string[] names = concurrency == 1 ? prompts.Keys.ToArray() : mixed;
                var batches = names.Chunk(concurrency).ToArray();
                if (pass >= 3) Array.Reverse(batches);
                clock.Restart();
                await Task.WhenAll(mixed.Take(concurrency).Select(n => Generate(n, 32)));
                foreach (var batch in batches)
                {
                    int limit = concurrency > 1 ? 96 : batch[0] == "Copy" ? 160 : 128;
                    long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
                    clock.Restart();
                    var results = await Task.WhenAll(batch.Select(n => Generate(n, limit)));
                    proposed = engine.ProposedTokens - proposed;
                    accepted = engine.AcceptedTokens - accepted;
                    if (engine.DraftLookupBlocks != 0 || engine.ReusedPromptTokens != 0 ||
                        results.Any(r => r.Ids.Count < 2) || (version != 0 && proposed == 0))
                        throw new InvalidOperationException("Invalid comparison burst");
                    Console.WriteLine(JsonSerializer.Serialize(new {
                        backend = args[1], device = config.DeviceIndex, pass, version,
                        draft_sha256 = version == 0 ? null : hashes[version - 1],
                        concurrency, proposed, accepted, results
                    }));
                }
            }
            pass++;
        }
    }
}
