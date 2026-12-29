using System.Diagnostics;
using System.Text.Json;
using Puli;

internal static class ParallelSuite
{
    private const int Limit = 96;
    private sealed record Request(string Name, int[] Prompt);
    private sealed record Result(string Name, int Input, double First, double End, List<int> Ids);

    private static async Task<Result> Generate(PuliEngine engine, Request request, Stopwatch clock, int limit)
    {
        List<int> ids = new(limit);
        double first = 0;
        await foreach (int id in engine.GenerateAsync(request.Prompt, limit))
        {
            if (ids.Count == 0) first = clock.Elapsed.TotalSeconds;
            ids.Add(id);
        }
        return new(request.Name, request.Prompt.Length, first, clock.Elapsed.TotalSeconds, ids);
    }

    internal static async Task Run(string[] args)
    {
        if (args.Length != 4)
            throw new ArgumentException("parallel MODEL BACKEND DEVICE DRAFT");
        string draftHash = Suite.DraftHash(args[3]);
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            Slots: 8, BatchTokens: 128, DraftPath: args[3]) { DisableDraftLookup = true };
        using var chat = new Chat(args[0]);
        var tasks = Suite.Tasks.Where(t => t.Name is not ("JSON" or "Translation" or "Fact"))
            .Select(t => new Request(t.Name, chat.Encode(Chat.Prompt(t.Text, date: new DateOnly(2026, 12, 28))))).ToArray();
        foreach (int slots in new[] { 8, 16 })
        {
            var config = options with { Slots = slots };
            await using var engine = await PuliEngine.LoadAsync(config);
            foreach (int parallel in slots == 8 ? new[] { 8, 4, 2, 1 } : new[] { 16 })
            {
                var clock = new Stopwatch();
                Task<Result[]> Burst(int offset, int limit)
                {
                    clock.Restart();
                    return Task.WhenAll(Enumerable.Range(offset, parallel)
                        .Select(i => Generate(engine, tasks[i % tasks.Length], clock, limit)));
                }
                await Burst(0, 32);
                for (int run = 1; run <= 3; run++)
                for (int offset = 0; offset < tasks.Length; offset += parallel)
                {
                    long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
                    var results = await Burst(offset, Limit);
                    proposed = engine.ProposedTokens - proposed;
                    accepted = engine.AcceptedTokens - accepted;
                    if (engine.DraftLookupBlocks != 0 || engine.ReusedPromptTokens != 0 ||
                        results.Any(r => r.Ids.Count < 2) || (parallel < 16 && proposed == 0))
                        throw new InvalidOperationException("Invalid parallel benchmark");
                    Console.WriteLine(JsonSerializer.Serialize(new {
                        draft_sha256 = draftHash,
                        backend = config.Backend.ToString(), device = config.DeviceIndex, slots, parallel,
                        run, offset, proposed, accepted, results
                    }));
                }
            }
        }
    }
}
