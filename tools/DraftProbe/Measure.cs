using System.Diagnostics;
using System.Text.Json;
using Puli;

// Replay the target rows of a paired probe through the production scheduler.
// Reference IDs are only used after generation for the equality check.
internal static class Measure
{
    internal static async Task Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("measure MODEL BACKEND DEVICE DRAFT REFERENCE.jsonl");
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            BatchTokens: 512, Lookahead: 15, DraftPath: args[3]) { DisableDraftLookup = true };
        using var chat = new Chat(args[0]);
        int[] Encode(string text) => chat.Encode(Chat.Prompt(text, date: new DateOnly(2026, 12, 28)));
        await using var engine = await PuliEngine.LoadAsync(options);
        await foreach (var _ in engine.GenerateAsync(Encode("Explain how a bicycle works."), 32)) { }
        int tokens = 0, prompts = 0;
        double seconds = 0, elapsed = 0;
        foreach (string line in File.ReadLines(args[4]))
        {
            using var doc = JsonDocument.Parse(line);
            var row = doc.RootElement;
            if (row.GetProperty("length").GetInt32() != 0) continue;
            string prompt = row.GetProperty("prompt").GetString()!;
            var expected = row.GetProperty("ids").Deserialize<int[]>()!;
            var input = Encode(prompt);
            var ids = new List<int>();
            long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
            double first = 0;
            var timer = Stopwatch.StartNew();
            await foreach (int id in engine.GenerateAsync(input, 80))
            {
                if (ids.Count == 0) first = timer.Elapsed.TotalSeconds;
                ids.Add(id);
            }
            double total = timer.Elapsed.TotalSeconds;
            // The paired probe includes EOS. The scheduler consumes it.
            bool exact = ids.SequenceEqual(expected.TakeWhile(id => id is not (200001 or 200008)));
            if (!exact || ids.Count < 2 || engine.ReusedPromptTokens != 0 || engine.DraftLookupBlocks != 0)
                throw new InvalidDataException($"Invalid replay for {prompt}");
            prompts++;
            tokens += ids.Count;
            elapsed += total;
            seconds += total - first;
            Console.WriteLine(JsonSerializer.Serialize(new {
                prompt, input = input.Length, first, decode = total - first,
                proposed = engine.ProposedTokens - proposed, accepted = engine.AcceptedTokens - accepted,
                exact, ids
            }));
        }
        if (prompts == 0) throw new InvalidDataException("No target reference rows");
        Console.Error.WriteLine($"{prompts} matches, {(tokens - prompts) / seconds:F2} decode tokens/s, " +
            $"{tokens / elapsed:F2} output tokens/s, {(elapsed - seconds) / prompts:F3}s mean first token");
    }
}
