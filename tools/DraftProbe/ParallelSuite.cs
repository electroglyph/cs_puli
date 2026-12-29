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

    private static Request[] Tasks(Chat chat) => Suite.Tasks
        .Where(t => t.Name is not ("JSON" or "Translation" or "Fact"))
        .Select(t => new Request(t.Name, Comparison.Encode(chat, t.Text))).ToArray();

    private static Task<Result[]> Burst(PuliEngine engine, Request[] tasks, Stopwatch clock, int parallel,
        int offset, int limit)
    {
        clock.Restart();
        return Task.WhenAll(Enumerable.Range(offset, parallel)
            .Select(i => Generate(engine, tasks[i % tasks.Length], clock, limit)));
    }

    internal static async Task Crossover(string[] args)
    {
        if (args.Length < 6)
            throw new ArgumentException("crossover MODEL BACKEND DEVICE DRAFT MODE REQUESTS...");
        int threshold = int.Parse(args[4]);
        int[] levels = args[5..].Select(int.Parse).ToArray();
        if (threshold < 0 || levels.Any(n => n is < 1 or > 16))
            throw new ArgumentOutOfRangeException(nameof(args));
        string? path = threshold == 0 ? null : args[3];
        string? hash = path == null ? null : Suite.DraftHash(path);
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            Slots: 16, BatchTokens: 512, DraftPath: path)
            { DisableDraftLookup = true, DraftBypassAt = threshold < 2 ? 0 : threshold };
        using var chat = new Chat(args[0]);
        var tasks = Tasks(chat);
        await using var engine = await PuliEngine.LoadAsync(options);
        var clock = new Stopwatch();
        foreach (int parallel in levels)
        {
            await Burst(engine, tasks, clock, parallel, 0, 32);
            for (int run = 0; run < 3; run++)
            {
                long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
                var results = await Burst(engine, tasks, clock, parallel, 3 * run, Limit);
                proposed = engine.ProposedTokens - proposed;
                accepted = engine.AcceptedTokens - accepted;
                Console.WriteLine(JsonSerializer.Serialize(new {
                    draft_sha256 = hash, backend = options.Backend.ToString(), device = options.DeviceIndex,
                    threshold, parallel, run, proposed, accepted, results
                }));
            }
        }
    }

    internal static async Task Run(string[] args)
    {
        if (args.Length is not (4 or 6))
            throw new ArgumentException("parallel MODEL BACKEND DEVICE DRAFT [ROWS REQUESTS]");
        bool sweep = args.Length == 6;
        int rows = sweep ? int.Parse(args[4]) : 16;
        int requests = sweep ? int.Parse(args[5]) : 0;
        if (sweep && (rows is < 0 or > 64 || requests is not (4 or 8 or 16)))
            throw new ArgumentOutOfRangeException(nameof(args));
        string? draftHash = rows == 0 ? null : Suite.DraftHash(args[3]);
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            Slots: 8, BatchTokens: sweep ? 512 : 128, DraftPath: rows == 0 ? null : args[3])
            { DisableDraftLookup = true, VerificationRows = rows == 0 ? 16 : rows };
        using var chat = new Chat(args[0]);
        var tasks = Tasks(chat);
        foreach (int slots in sweep ? new[] { Math.Max(8, requests) } : new[] { 8, 16 })
        {
            var config = options with { Slots = slots };
            await using var engine = await PuliEngine.LoadAsync(config);
            int[] levels = sweep ? [requests] : slots == 8 ? [8, 4, 2, 1] : [16];
            foreach (int parallel in levels)
            {
                var clock = new Stopwatch();
                await Burst(engine, tasks, clock, parallel, 0, 32);
                for (int run = 1; run <= 3; run++)
                for (int offset = 0; offset < tasks.Length; offset += parallel)
                {
                    long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens;
                    var results = await Burst(engine, tasks, clock, parallel, offset, Limit);
                    proposed = engine.ProposedTokens - proposed;
                    accepted = engine.AcceptedTokens - accepted;
                    if (engine.DraftLookupBlocks != 0 || engine.ReusedPromptTokens != 0 ||
                        results.Any(r => r.Ids.Count < 2) || (parallel < rows && proposed == 0))
                        throw new InvalidOperationException("Invalid parallel benchmark");
                    Console.WriteLine(JsonSerializer.Serialize(new {
                        draft_sha256 = draftHash,
                        backend = config.Backend.ToString(), device = config.DeviceIndex, slots, parallel,
                        rows, run, offset, proposed, accepted, results
                    }));
                }
            }
        }
    }
}
