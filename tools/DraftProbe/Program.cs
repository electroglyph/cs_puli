using Puli;
using System.Runtime.InteropServices;
using System.Text.Json;

if (args is ["anchors", ..])
{
    Anchors.Run(args[1..]);
    return;
}

if (args is ["compare", ..])
{
    await Comparison.Run(args[1..]);
    return;
}

if (args is ["crossover", ..])
{
    await ParallelSuite.Crossover(args[1..]);
    return;
}

if (args is ["prefix", ..])
{
    await PrefixMiss.Run(args[1..]);
    return;
}

if (args is ["parallel", ..])
{
    await ParallelSuite.Run(args[1..]);
    return;
}

if (args is ["measure", ..])
{
    await Measure.Run(args[1..]);
    return;
}

if (args is ["suite", ..])
{
    await Suite.Run(args[1..]);
    return;
}

// A private stdin/stdout bridge for the paired greedy benchmark.
var options = new EngineOptions(args[0], Slots: 1, BatchTokens: 512, CacheTokens: 2048, Lookahead: 15);
using var chat = new Chat(args[0]);
if (args.Length > 1)
{
    Paired.Run(options with { Backend = Enum.Parse<Backend>(args[1], true), DeviceIndex = int.Parse(args[2]) }, chat, args[3],
        int.Parse(args[4]), args[5..].Select(int.Parse).ToArray());
    return;
}
using var model = new Forward(options, default);
for (int page = 0; page < options.CacheTokens / 16; page++)
    model.Meta[options.PageBase + page] = page;
using var output = Console.OpenStandardOutput();
var buffer = new float[5 * 512 * 6656];
while (Console.ReadLine() is string line)
{
    var req = JsonSerializer.Deserialize<Request>(line)!;
    int[] tokens = req.Prompt == null ? req.Ids : chat.Encode(Chat.Prompt(req.Prompt, date: new DateOnly(2026, 12, 28)));
    int rows = tokens.Length, heads = req.Prompt == null ? rows : 1;
    if (rows < 1 || rows > options.BatchTokens || heads > options.HeadRows ||
        req.Pos < 0 || req.Pos > options.CacheTokens - rows || tokens.Any(i => i < 0 || i >= 202048))
        throw new ArgumentException("Invalid probe request");
    for (int i = 0; i < rows; i++)
    {
        model.Meta[4*i] = tokens[i];
        model.Meta[4*i+1] = req.Pos + i;
        model.Meta[4*i+3] = rows - heads + i;
    }
    var features = buffer.AsSpan(0, req.Capture ? 5 * rows * 6656 : 0);
    if (req.Capture) model.RunWithFeatures(rows, heads, features);
    else model.Run(rows, heads, false);
    output.Write(BitConverter.GetBytes(rows));
    output.Write(MemoryMarshal.AsBytes(model.Result.AsSpan(0, heads)));
    output.Write(MemoryMarshal.AsBytes(features));
    output.Flush();
}
record Request(string? Prompt, int Pos, int[] Ids, bool Capture);
