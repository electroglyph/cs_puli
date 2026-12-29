using Puli;
using System.Diagnostics;
using System.Text.Json;

internal static class Paired
{
    internal static void Run(EngineOptions options, Chat chat, string draftPath, int limit, int[] lengths)
    {
        (options with { DraftPath = draftPath }).Validate();
        var prompts = JsonSerializer.Deserialize<string[]>(Console.ReadLine()!)!;
        int[] Encode(string s) => chat.Encode(Chat.Prompt(s, date: new DateOnly(2026, 12, 28)));
        var inputs = prompts.Select(Encode).ToArray();
        if (inputs.Any(p => p.Length > options.BatchTokens))
            throw new ArgumentException("Prompt exceeds the probe batch size");
        int[][] reference = new int[prompts.Length][];
        foreach (bool useDraft in new[] { false, true })
        {
            using var target = new Forward(useDraft ? options with { DraftPath = draftPath } : options, default);
            using var draft = useDraft ? new DraftWorker(options with { DraftPath = draftPath }, target) : null;
            for (int page = 0; page < options.CacheTokens / 16; page++)
                target.Meta[options.PageBase + page] = page;
            int[] widths = useDraft ? lengths : [0];
            foreach (int width in widths)
                Decode(target, draft, Encode("Warmup"), width, 20);
            for (int i = 0; i < inputs.Length; i++)
            foreach (int length in widths)
            {
                var (ids, rounds, accepted, seconds) = Decode(target, draft, inputs[i], length, limit);
                if (!useDraft) reference[i] = ids;
                Console.WriteLine(JsonSerializer.Serialize(new {
                    prompt = prompts[i], length, tokens = ids.Length, rounds, proposed = length * rounds,
                    accepted, decode_s = seconds, tok_s = Math.Round((ids.Length - 1) / seconds, 2),
                    exact = ids.SequenceEqual(reference[i]), ids
                }));
            }
        }
    }

    private static (int[], int, int, double) Decode(Forward target, DraftWorker? draft, int[] prompt, int width, int limit)
    {
        void Verify(int pos, ReadOnlySpan<int> tokens, int heads)
        {
            for (int j = 0; j < tokens.Length; j++)
            {
                target.Meta[4*j] = tokens[j];
                target.Meta[4*j+1] = pos+j;
                target.Meta[4*j+3] = tokens.Length-heads+j;
            }
            target.Run(tokens.Length, heads, false);
        }
        Verify(0, prompt, 1);
        var ids = new List<int>(limit) { (int)target.Result[0] };
        int pos = 0, rows = prompt.Length, used = rows, accepted = 0, rounds = 0;
        Span<int> block = stackalloc int[width+1];
        var timer = Stopwatch.StartNew();
        while (ids.Count < limit && ids[^1] is not (200001 or 200008))
        {
            block[0] = ids[^1];
            if (draft != null)
            {
                draft.Add(0, pos, 0, used, block[0]);
                draft.Run(rows, width, block[1..], width);
            }
            pos += used;
            rows = block.Length;
            Verify(pos, block, rows);
            rounds++;
            used = 0;
            while (used < rows)
            {
                int id = (int)target.Result[used++];
                ids.Add(id);
                if (used == rows || id != block[used]) break;
                accepted++;
                if (ids.Count == limit || id is 200001 or 200008) break;
            }
        }
        return (ids.ToArray(), rounds, accepted, timer.Elapsed.TotalSeconds);
    }
}
