using System.Diagnostics;
using Puli;

internal static class PrefixMiss
{
    internal static async Task Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("prefix MODEL BACKEND DEVICE DRAFT REVISION");
        var options = new EngineOptions(args[0], Enum.Parse<Backend>(args[1], true), int.Parse(args[2]),
            BatchTokens: 512, PrefixCache: true);
        using var chat = new Chat(args[0]);
        Console.WriteLine("revision,mode,scene,input_tokens,first_ms,prefill_tokens_per_s,output_ids");
        foreach (var mode in new[] { "target", "draft" })
        {
            await using var engine = await PuliEngine.LoadAsync(options with { DraftPath = mode == "draft" ? args[3] : null });
            for (int scene = 0; scene <= 5; scene++)
            {
                var tokens = chat.Encode($"Scene {scene}. " +
                    string.Concat(Enumerable.Repeat("The light on the hill flickered. ", 20)) + "The old house");
                var ids = new List<int>(8);
                double first = 0;
                var timer = Stopwatch.StartNew();
                await foreach (int id in engine.GenerateAsync(tokens, 8))
                {
                    if (ids.Count == 0) first = timer.Elapsed.TotalSeconds;
                    ids.Add(id);
                }
                if (engine.ReusedPromptTokens != 0 || ids.Count != 8)
                    throw new InvalidOperationException($"Unexpected reuse or short output at scene {scene}");
                if (scene != 0)
                    Console.WriteLine(FormattableString.Invariant($"{args[4]},{mode},{scene},{tokens.Length},{first * 1000:F4},{tokens.Length / first:F2},\"{string.Join(',', ids)}\""));
            }
        }
    }
}
