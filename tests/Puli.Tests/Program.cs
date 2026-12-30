using System.Text.Json;
using System.Runtime.InteropServices;
using Puli;

static void Check(bool valid, string message)
{
    if (!valid)
        throw new InvalidOperationException(message);
}
Check(Marshal.SizeOf<Command>() == 52, "Native command layout");
// Make the second root candidate continue differently from the first.
// Physical row 2 is a sibling, so its child must skip row 1 in both caches.
{
    var tree = new DraftTree();
    var chain = new int[15];
    for (int depth = 0; depth < 15; depth++)
    {
        int start = depth * 272;
        for (int i = 0; i < 16; i++)
        {
            tree.Scores[start + i] = 1000 + depth * 16 + i;
            for (int pred = 0; pred < 16; pred++)
            {
                // Keep the leading branch uncertain so the verifier explores its sibling.
                bool ambiguous = pred == 0 && i == 1 && depth <= 1;
                float value = i == pred ? 10 : ambiguous ? 9.99f : -20;
                tree.Scores[start + 16 + 16 * pred + i] = BitConverter.SingleToInt32Bits(value);
            }
        }
    }
    tree.Record(3, chain);
    Check(chain[0] == 1000 && chain[1] == 1016, "Linear draft fallback");
    var treeMeta = new int[64];
    Check(!tree.Prepare(treeMeta, 16), "Draft slot isolation");
    for (int row = 0; row < 16; row++) treeMeta[4 * row + 2] = 3;
    Check(tree.Prepare(treeMeta, 16), "Missing draft tree");
    int alt = tree.Child(treeMeta, 0, 1001, 16);
    Check(alt == 2 && tree.Path(alt) == 5, "Sibling visibility");
    int child = tree.Child(treeMeta, alt, 1017, 16);
    Check(child > alt && tree.Path(child) == (5 | 1 << child), "Conditional draft edge");
    Check(tree.Child(treeMeta, alt, 1016, 16) < 0, "Rejected draft edge");
    for (int row = 1; row < 16; row++)
        Check((treeMeta[4 * row + 2] & 65535) == 3 && treeMeta[4 * row + 2] >>> 16 == tree.Path(row),
            "Packed tree path");
    // An adaptive contraction must ignore scores left by the wide step.
    Array.Fill(chain, -1);
    tree.Record(3, chain.AsSpan(0, 7));
    Check(chain[6] == 1096 && chain[7] == -1, "Short linear fallback");
    Check(!tree.Prepare(treeMeta, 16), "Reject stale wide scores");
    for (int row = 0; row < 8; row++) treeMeta[4 * row + 2] = 3;
    Check(tree.Prepare(treeMeta, 8) && tree.Child(treeMeta, 0, 1001, 8) == 2, "Short tree");
    tree.Clear();
    Check(!tree.Prepare(treeMeta, 8), "Stale draft tree");
}
var rng = new Random(52);
foreach (int size in new[] { 4, 16, 128, 512, 6656, 19968 })
{
    byte[] raw = new byte[(size + 4) / 5], packed = new byte[size / 4];
    for (int i = 0; i < raw.Length; i++)
        raw[i] = (byte)(i < 243 ? i : rng.Next(243));
    Ternary.Repack(raw, packed);
    for (int i = 0; i < size; i++)
        Check(((packed[i / 4] >> (i % 4 * 2)) & 3) == (raw[i / 5] / (int)Math.Pow(3, i % 5)) % 3, "Ternary recoding");
}
var pages = new PagePool(32);
int[] a = new int[9], b = new int[16];
pages.Rent(a);
pages.Rent(b);
Check(pages.Available == 7 && !a.Intersect(b).Any(), "KV page ownership");
pages.Return(a);
pages.Return(b);
Check(pages.Available == 32, "Page release");
Check(PuliEngine.Pick([2, 3, 3, 1], 0, rng) == 1, "Stable greedy ties");
Check(PuliEngine.Pick([200, -100, -101], 1, rng) == 0, "Nucleus selection");
Check(Chat.Prompt("<|eot|>").Contains("< |eot|>"), "Special token escape");
// Uniform logits retain ceil(0.95 * 64) IDs. The packed retry uses all 32.
var uniform = new float[100];
Check(PuliEngine.Pick(uniform, 1, new HighDraw()) == 60, "Model nucleus cutoff");
Check(PuliEngine.Pick(uniform, 0.8f, new HighDraw(), retry: true) == 31, "Retry top-k cutoff");
Check(PuliEngine.Pick([99, 10, 8], 0, rng, banned: [0, 1]) == 2, "Rewind bans");
Check(PuliEngine.Pick([1000, 800], 1, new HighDraw()) == 1, "Logit soft cap");
Check(PuliEngine.Pick([1000, 800], 0.8f, rng, retry: true) == 0, "Raw retry logits");
Check(CopyRequest.IsLiteral("Repeat this pattern exactly."), "Literal exemption");
var spec = CopyRequest.Parse("Please repeat the word 'hello' exactly 3 times separated by commas.");
Check(spec is not null && spec.Fulfilled("hello, hello, hello") && !spec.Fulfilled("hello hello"), "Literal completion");
// Cut positions and transitions from the pack's streaming.py Recovery.feed.
foreach (int recipient in new[] { 76976, 19669 })
{
    var recovery = new LoopRecovery();
    List<int> ids = [328, recipient, 200023, .. Enumerable.Range(101, 49)];
    int[] cuts = [55, 52, 20, 3, 3];
    for (int i = 0; i <= 5; i++)
    {
        LoopRecovery.Decision? decision = null;
        for (int j = 0; j < 132 && decision == null; j++)
        {
            ids.Add(17 + j % 3);
            decision = recovery.Inspect(CollectionsMarshal.AsSpan(ids));
        }
        var result = decision ?? throw new Exception("Cycle missed");
        Check(result.Restart == (i == 5), "Recovery attempt limit");
        if (result.Restart)
            break;
        Check(result.Cut == cuts[i] && result.Transition == (recipient == 19669 && i is 1 or 2), "Recovery cut");
        Check(result.Banned.Contains(ids[result.Cut]), "Recovery edge");
        if (i == 4)
            Check(result.Banned.Order().SequenceEqual([17, 101]), "Cumulative bans");
        ids.RemoveRange(result.Cut, ids.Count - result.Cut);
    }
}
Check(new LoopRecovery().Inspect(new int[128]) is { Restart: true }, "Cross-message restart");
int[] counts = new int[4];
PuliEngine.AllocateRows([(199, 0), (80, 1), (1, 2), (5, 3)], counts, 128);
Check(counts.SequenceEqual([61, 61, 1, 5]), "Mixed prefill and decode row allocation");
PuliEngine.AllocateRows([(1, 3), (5, 1), (1, 0), (9, 2)], counts, 16);
Check(counts.SequenceEqual([1, 5, 9, 1]), "Allocate all rows when the batch fits");
var lookup = new PromptLookup([1, 2, 3, 4, 5, 6, 1, 2], 3);
int[] proposals = new int[15];
Check(lookup.Propose(proposals) == 2 && proposals[0] == 3 && proposals[1] == 4, "Prompt continuation");
lookup.Append(9);
Check(lookup.Propose(proposals) == 0, "Rejected continuation");
Check(new PromptLookup([1, 2, 3, 1, 2, 4, 1, 2], 5).Propose(proposals) == 0, "Ambiguous bigram");
Check(new PromptLookup([1, 2, 1, 2, 1, 2, 1, 2, 1, 2], 16).Propose(proposals) == 15 &&
    proposals.SequenceEqual(Enumerable.Range(0, 15).Select(i => i % 2 + 1)), "Overlapping repeat");
{
    var wide = new EngineOptions("", Backend.Vulkan, Slots: 64, BatchTokens: 256,
        CacheTokens: 32768, PrefixCache: true, DraftPath: "unused");
    for (int layer = 0; layer < 52; layer++)
    {
        Check(wide.CacheMode(layer) == (layer % 4 == 3 ? 0 : 1), "Paged attention mode");
        Check(wide.LayerCapacity(layer) == 32768, "Prefix staging follows the shared pages");
    }
    Check(wide.CacheBytes == 52L * (32768 + 256) * 1024, "Wide Vulkan target KV");
    Check(wide.DraftRows == 34048, "Bounded drafter history, scratch and prefix");
    var cuda = wide with
    {
        Backend = Backend.Cuda
    };
    Check(cuda.CacheBytes - wide.CacheBytes == 39L * (64 * 2304 - 32768) * 1024, "CUDA ring sizing");
    var small = wide with
    {
        Slots = 1,
        PrefixCache = false,
        DraftPath = null,
        CacheTokens = 2304
    };
    Check(small.CacheMode(0) == 2304 && small.CacheMode(3) == 0, "Keep rings at equal capacity");
    Check((small with
    {
        CacheTokens = 2048
    }).PagedSliding, "Sub-ring page pool");
    Check(small.VulkanLoadBytes == (8L << 30) + small.CacheBytes, "Target-only budget");
    long needed = (10L << 30) + wide.CacheBytes + 34048L * 20480;
    wide.CheckVulkanBudget(needed);
    bool refused = false;
    try
    {
        wide.CheckVulkanBudget(needed - 1);
    }
    catch (InvalidOperationException) { refused = true; }
    Check(refused, "Reject insufficient Vulkan memory before loading weights");
}
var autoDraft = new EngineOptions("unused", Slots: 1, DraftPath: "unused");
Check(autoDraft.ProposalLimit == 6 && autoDraft.VerificationLimit == 15 && autoDraft.HeadRows == 16, "Automatic draft widths");
var wideDraft = autoDraft with { Slots = 8, VerificationRows = 64 };
Check(wideDraft.HeadRows == 64 && wideDraft.DraftWidth(8, wideDraft.HeadRows / 8, 0) == 6, "Wide verification");
Check((wideDraft with { BatchTokens = 24 }).HeadRows == 24, "Wide verification fits batch");
Check((wideDraft with { Lookahead = 3 }).HeadRows == 32, "Wide verification respects explicit width");
Check((autoDraft with { Backend = Backend.Vulkan }).ProposalLimit == 7, "Vulkan query width");
Check((autoDraft with { Lookahead = 3 }).VerificationLimit == 3, "Explicit lookahead caps lookup");
Check((autoDraft with { BatchTokens = 4 }).HeadRows == 4, "Verification fits small batches");
Check(autoDraft.DraftWidth(1, 16, 5) == 6 && autoDraft.DraftWidth(1, 16, 6) == 15, "Adapt to verified prefix");
Check(autoDraft.DraftWidth(2, 8, 7) == 6 && autoDraft.DraftWidth(1, 8, 7) == 7, "Respect row budget");
Check((autoDraft with { Lookahead = 6 }).DraftWidth(1, 7, 6) == 6, "Explicit proposal width");
var shortMatch = new PromptLookup([1, 2, 3, 4, 5, 1, 2, 3, 4], 8);
Check(shortMatch.Propose(proposals, minimumMatch: 8) == 0, "Weak match must defer to DFlash");
var strongMatch = new PromptLookup([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8], 8);
Check(strongMatch.Propose(proposals, minimumMatch: 8) == 15 &&
    proposals.SequenceEqual(Enumerable.Range(0, 15).Select(i => i % 8 + 1)), "Full DFlash lookup block");
Console.WriteLine("CPU tests passed");
if (args.Length == 0) return;
if (args is ["--kernels", var gpuBackend, var deviceIndex])
{
    KernelChecks.Run(new EngineOptions("", Enum.Parse<Backend>(gpuBackend, true), int.Parse(deviceIndex), 8, 128, 4096));
    return;
}
string path = args[0];
using var chat = new Chat(path);
using var fixtures = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "reference.json")));
var prompts = new List<int[]>();
var expected = new List<int[]>();
foreach (var f in fixtures.RootElement.EnumerateArray())
{
    var ids = chat.Encode(Chat.Prompt(f.GetProperty("prompt").GetString()!, "low", new DateOnly(2026, 12, 28)));
    Check(ids.SequenceEqual(f.GetProperty("ids").Deserialize<int[]>()!), "Chat template mismatch");
    prompts.Add(ids);
    expected.Add(f.GetProperty("output").Deserialize<int[]>()!);
}
var decoder = chat.CreateDecoder();
Check(string.Concat(expected[0].Select(decoder.Push)) + decoder.Finish() == "4", "Final answer extraction");
var stream = chat.CreateDecoder(true);
const string multilingual = "Árvíztűrő tükörfúrógép 🐕 日本語";
Check(string.Concat(chat.Encode(multilingual).Select(stream.Push)) + stream.Finish() == multilingual, "Incremental UTF-8");
Console.WriteLine("Tokenizer parity passed");
if (args.Length == 1) return;
var backend = Enum.Parse<Backend>(args[1], true);
var options = new EngineOptions(path, backend, args.Length > 2 ? int.Parse(args[2]) : 0, 8, 128, 4096, args.Contains("prefix"), args.Contains("lookup") ? 15 : 0);
if (args.Contains("single"))
    options = options with
    {
        Slots = 4,
        BatchTokens = 512,
        CacheTokens = 16384
    };
if (args.Contains("wide"))
    options = options with
    {
        Slots = 64,
        BatchTokens = 256,
        CacheTokens = 32768,
        PrefixCache = true
    };
int draftIndex = Array.IndexOf(args, "draft");
if (draftIndex >= 0)
    options = options with
    {
        DraftPath = args[draftIndex + 1],
        DraftBypassAt = args.Contains("bypass") ? 3 : 0
    };
if (args.Contains("native"))
{
    Check(options.DraftPath != null, "Pass draft PATH to the native test");
    // A worker fallback or a history lookup could otherwise hide a broken
    // native draft projection while the target still emits correct IDs.
    Environment.SetEnvironmentVariable("PULI_PYTHON", Path.Combine(AppContext.BaseDirectory, "no-worker"));
    options = options with { DisableDraftLookup = true };
}
if (!args.Contains("bypass")) KernelChecks.Run(options);
if (args.Contains("kernels")) return;
await using var engine = new PuliEngine(options);
async Task<int[]> Generate(int index, int limit = 64, Sampling? sampling = null)
{
    List<int> ids = [];
    await foreach (var id in engine.GenerateAsync(prompts[index], limit, sampling))
        ids.Add(id);
    return ids.ToArray();
}
if (args.Contains("bypass"))
{
    Check(options.DraftBypassAt == 3, "Expected draft bypass at three requests");
    int[] tokens = chat.Encode(Chat.Prompt("Repeat the phrase \"the quick brown fox jumps over the lazy dog\" exactly 20 times, one per line.",
        date: new DateOnly(2026, 12, 28)));
    // Leave two long responses unread. Bounded output keeps both slots live
    // while a third request crosses the threshold, then retires.
    await using var first = engine.GenerateAsync(tokens, 96).GetAsyncEnumerator();
    await using (var second = engine.GenerateAsync(tokens, 96).GetAsyncEnumerator())
    {
        Check(await first.MoveNextAsync() && await second.MoveNextAsync(), "Missing long response");
        Check((await Generate(0)).SequenceEqual(expected[0]), "Bypass transition mismatch");
    }
    // Force a scheduler iteration to retire the cancelled request.
    Check((await Generate(0, 1)).SequenceEqual(expected[0].Take(1)), "Bypass cancellation mismatch");
    long before = engine.ProposedTokens;
    // A new request can draft alongside an older target-only request.
    Check((await Generate(1)).SequenceEqual(expected[1]), "Mixed draft and bypass mismatch");
    Check(engine.ProposedTokens > before, "Drafting did not resume");
    var ids = new List<int> { first.Current };
    before = engine.ProposedTokens;
    while (await first.MoveNextAsync()) ids.Add(first.Current);
    Check(engine.ProposedTokens == before, "Missing history must keep bypass sticky");
    var reference = new List<int>();
    await foreach (int id in engine.GenerateAsync(tokens, 96)) reference.Add(id);
    Check(ids.Count == 96 && ids.SequenceEqual(reference), "Bypassed output mismatch");
    Console.WriteLine("Draft bypass, cancellation and reactivation passed");
    return;
}
if (options.PrefixCache && prompts[0].Length <= options.BatchTokens)
{
    // Force a cold single-request snapshot, then restore it. A mismatch
    // in either KV cache can change later verification steps.
    Check((await Generate(0)).SequenceEqual(expected[0]), "Cold prefix mismatch");
    long prior = engine.ReusedPromptTokens;
    Check((await Generate(0)).SequenceEqual(expected[0]), "Restored prefix mismatch");
    Check(engine.ReusedPromptTokens - prior == prompts[0].Length - 1, "Expected full prefix reuse");
}
var both = await Task.WhenAll(Generate(0), engine.GeneratePackedAsync(chat, prompts[1], 64));
for (int i = 0; i < 2; i++)
{
    int match = both[i].Zip(expected[i]).TakeWhile(pair => pair.First == pair.Second).Count();
    Console.WriteLine($"Fixture {i}: {match}/{expected[i].Length} leading tokens match, generated {both[i].Length}");
    Check(both[i].SequenceEqual(expected[i]), "Reference mismatch");
}
await foreach (var _ in engine.GenerateAsync(prompts[1], 64)) break;
Check((await Generate(0)).SequenceEqual(both[0]), "Slot reuse after cancellation");
Console.WriteLine("GPU parity and cancellation passed");

if (args.Contains("single"))
{
    // Stay in the same engine across partition changes and then replay
    // a short decode. A stale graph or page table can pass isolated runs.
    foreach (var (boundary, repeats) in new[] { (384, 34), (1024, 141), (1536, 226), (4096, 653), (8192, 1336) })
    {
        string filler = string.Concat(Enumerable.Repeat("Lorem ipsum dolor sit amet. ", repeats));
        string question = $"Here is the password: apricot. {filler}What was the password? Reply with one word.\n";
        int[] prompt = chat.Encode(Chat.Prompt(question, date: new DateOnly(2026, 12, 28)));
        var answer = chat.CreateDecoder();
        var text = new System.Text.StringBuilder();
        int count = 0;
        await foreach (int id in engine.GenerateAsync(prompt, 64))
        {
            text.Append(answer.Push(id));
            count++;
        }
        text.Append(answer.Finish());
        Check(prompt.Length < boundary && prompt.Length + count - 1 > boundary, $"Missed position {boundary}");
        Check(text.ToString().Trim() == "apricot", $"Retrieval failed across position {boundary}");
        Console.WriteLine($"Single prompt crossed position {boundary} and retrieved the password.");
    }
    Check((await Generate(0)).SequenceEqual(expected[0]), "Short prompt after long decode");
}

if (args.Contains("stress"))
{
    for (int count = 1; count <= 8; count++)
    {
        var burst = await Task.WhenAll(Enumerable.Range(0, count).Select(i => Generate(i % 2, 5 + i, i % 3 == 0 ? new Sampling(0.00001f, i) : null)));
        for (int i = 0; i < count; i++)
            Check(burst[i].SequenceEqual(expected[i % 2].Take(5 + i)), $"Burst {count} slot {i} mismatch");
    }
    if (options.PrefixCache)
        Check(engine.ReusedPromptTokens > 0, "Missing prefix reuse");
    Console.WriteLine($"Uneven 1..8 request bursts passed. Reused {engine.ReusedPromptTokens} tokens.");
}

if (args.Contains("wide"))
{
    // Exercise full and partial matrix tiles while requests finish at different steps.
    var burst = await Task.WhenAll(Enumerable.Range(0, 64).Select(i => Generate(i % 2, i < 31 ? 9 : 22)));
    for (int i = 0; i < burst.Length; i++)
        Check(burst[i].SequenceEqual(expected[i % 2].Take(i < 31 ? 9 : 22)), $"Wide burst slot {i} mismatch");
    Console.WriteLine("64-request burst with uneven output lengths passed.");
}

if (options.ProposalLimit > 0)
{
    var copy = chat.Encode(Chat.Prompt("Repeat the phrase \"the quick brown fox jumps over the lazy dog\" exactly 20 times, one per line.", "low", new DateOnly(2026, 12, 28)));
    async Task<int[]> Repeat(int length, Sampling? sample = null)
    {
        var result = new List<int>();
        await foreach (int id in engine.GenerateAsync(copy, length, sample))
            result.Add(id);
        return result.ToArray();
    }
    long prior = engine.DraftLookupBlocks, beforeCopy = engine.AcceptedTokens;
    var repeated = await Repeat(160);
    if (options.DisableDraftLookup)
        Check(engine.DraftLookupBlocks == 0 && engine.AcceptedTokens - beforeCopy >= 100,
            "Expected native DFlash to predict most of the copy task without lookup");
    else if (options.DraftPath != null)
        Check(engine.DraftLookupBlocks > prior, "Expected DFlash history reuse");
    Check(repeated.Length == 160 && engine.AcceptedTokens > 0 && engine.ProposedTokens > engine.AcceptedTokens, "Expected acceptance and rejection");
    var mixed = await Task.WhenAll(Repeat(137, new Sampling(0.00001f)), Repeat(111), Generate(0));
    Check(mixed[0].SequenceEqual(repeated.Take(137)) && mixed[1].SequenceEqual(repeated.Take(111))
          && mixed[2].SequenceEqual(expected[0]), "Lookahead mixed budget or rollback mismatch");
    if (options.DraftPath != null)
    {
        // The short prompt is still decoding while the longer one fills
        // its cache. Both must keep the correct feature rows and slot IDs.
        var filler = string.Concat(Enumerable.Repeat("Lorem ipsum dolor sit amet. ", 100));
        var question = $"Here is the password: apricot. {filler}What was the password? Reply with one word.\n";
        int[] longPrompt = chat.Encode(Chat.Prompt(question, date: new DateOnly(2026, 12, 28)));
        async Task<string> Retrieve()
        {
            var reader = chat.CreateDecoder();
            var text = new System.Text.StringBuilder();
            await foreach (int token in engine.GenerateAsync(longPrompt, 64))
                text.Append(reader.Push(token));
            return text.Append(reader.Finish()).ToString().Trim();
        }
        var longRun = Retrieve();
        var shortRun = Generate(0);
        Check((await shortRun).SequenceEqual(expected[0]) && await longRun == "apricot", "Mixed prefill and draft decode");
        Check((await Generate(1, 2)).SequenceEqual(expected[1].Take(2)), "Tiny budget after draft slot reuse");
        Console.WriteLine("Mixed prefill and draft decode passed.");
    }
    Console.WriteLine($"Lookahead passed with {engine.AcceptedTokens} accepted from {engine.ProposedTokens} proposals.");
}

internal sealed class HighDraw : Random
{
    public override double NextDouble() => 0.999999;
}
