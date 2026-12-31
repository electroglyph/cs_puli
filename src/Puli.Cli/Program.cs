using System.Diagnostics;
using System.Globalization;
using Puli;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args is ["--version"])
{
    Console.WriteLine(typeof(Program).Assembly.GetName().Version!.ToString(3));
    return 0;
}
if (args.Length == 0 || args[0] is "help" or "-h" or "--help")
{
    Console.WriteLine("""
    puli inspect | verify | chat "prompt" | generate "text" | bench "prompt"
      --version             Print the application version
      --model PATH          Checkpoint directory (or PULI_MODEL)
      --backend cuda|vulkan --device 0
      --slots 4             Concurrent sequence limit (bench grows to --parallel, max 64)
      --batch N             Rows per step (512 for a single prompt, 128 for parallel runs or >4 slots)
      --cache 32768         Shared full-attention token capacity, multiple of 16
      --profile packed      Chat defaults to buffered greedy with loop recovery
      --profile model       Serving defaults, temperature 1, top-k 64, top-p 0.95, xhigh
      --profile stream      Immediate greedy decoding with low reasoning strength
      --max N               Token budget (bench 64, stream 512, model 4096, packed uses available context)
      --temperature T       Override for streaming or model sampling, zero is greedy
      --seed 42             Per-request sampling seed
      --strength LEVEL        low, medium, high, xhigh
      --draft PATH          DFlash-2 assistant directory (CUDA 6, Vulkan 7 proposals)
      --draft-bypass-at N   Stop drafting for active requests at N concurrent requests (off by default)
      --lookahead 0         Verify up to 15 proposed continuation tokens per step
      --interactive         Keep chat loaded for independent prompts, one per line
      --prefix              Reuse the first prompt chunk across requests
      --raw                 Include generated control tokens
      --parallel 1          Bench request count
      --bench-date DATE     Fix the bench prompt date (yyyy-MM-dd)
      --runs 3              Timed repetitions after warmup
    Chat and bench apply the text chat template. Generate accepts preformatted text.
    Bench defaults to stream and generate defaults to model. An explicit temperature
    on chat selects stream unless a profile is specified. Use - to read stdin.
    """);
    return 0;
}
using var stop = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; stop.Cancel(); };
try
{
    string command = args[0];
    if (command is not ("inspect" or "verify" or "chat" or "generate" or "bench"))
        throw new ArgumentException("Unknown command. See --help.");
    var flags = new Dictionary<string, string>();
    string? prompt = null;
    for (int i = 1; i < args.Length; i++)
    {
        string arg = args[i];
        if (arg is "--raw" or "--prefix" or "--interactive")
            flags.Add(arg, "true");
        else if (arg is "--model" or "--backend" or "--device" or "--slots" or "--batch" or "--cache" or "--max" or "--temperature" or "--seed" or "--strength" or "--parallel" or "--runs" or "--profile" or "--lookahead" or "--draft" or "--draft-bypass-at" or "--bench-date")
        {
            if (++i >= args.Length)
                throw new ArgumentException($"Missing value for {arg}");
            flags.Add(arg, args[i]);
        }
        else if (!arg.StartsWith("--", StringComparison.Ordinal) && prompt == null)
            prompt = arg;
        else
            throw new ArgumentException($"Unexpected argument {arg}");
    }
    string Get(string key, string fallback) => flags.GetValueOrDefault("--" + key, fallback);
    int Number(string key, int fallback) => int.Parse(Get(key, fallback.ToString()));
    string path = Get("model", Environment.GetEnvironmentVariable("PULI_MODEL") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "LLM", "Loyal-Puli-1.5-30B"));
    bool Installed(string name) => File.Exists(Path.Combine(AppContext.BaseDirectory,
        OperatingSystem.IsWindows() ? $"puli_{name}.dll" : $"libpuli_{name}.so"));
    var backend = Get("backend", !Installed("cuda") && Installed("vulkan") ? "vulkan" : "cuda") switch
    {
        "cuda" => Backend.Cuda,
        "vulkan" => Backend.Vulkan,
        _ => throw new ArgumentException("Expected cuda or vulkan")
    };
    int parallel = Number("parallel", 1), runs = Number("runs", 3);
    int defaultSlots = command == "bench" ? Math.Clamp(parallel, 4, 64) : 4;
    int slots = Number("slots", defaultSlots);
    // A single prompt can fill the larger prefill kernels without delaying
    // other requests. Keep the smaller allocation for parallel workloads.
    int batch = Number("batch", parallel == 1 && slots <= 4 ? 512 : 128);
    var options = new EngineOptions(path, backend, Number("device", 0), slots, batch,
        Number("cache", 32768), flags.ContainsKey("--prefix"), Number("lookahead", 0), flags.GetValueOrDefault("--draft"))
        { DraftBypassAt = Number("draft-bypass-at", 0) };
    if (command is "inspect" or "verify")
    {
        if (command == "verify")
            Checkpoint.Verify(path);
        Console.WriteLine(File.ReadAllText(Path.Combine(path, "pack.json")));
        Console.WriteLine($"KV allocation {options.CacheBytes / 1048576.0:F2} MiB for {options.Slots} slots and {options.CacheTokens} shared tokens");
        if (command == "verify")
            Console.WriteLine("Checkpoint structure verified.");
        return 0;
    }
    bool interactive = flags.ContainsKey("--interactive");
    if (interactive && (command != "chat" || prompt != null))
        throw new ArgumentException("Use chat --interactive without a prompt argument.");
    if (!interactive && prompt == null)
        throw new ArgumentException("Missing prompt. See --help.");
    if (prompt == "-")
        prompt = await Console.In.ReadToEndAsync(stop.Token);
    string profile = Get("profile", command switch
    {
        "chat" when !flags.ContainsKey("--temperature") => "packed",
        "generate" => "model",
        _ => "stream"
    });
    if (profile is not ("packed" or "model" or "stream"))
        throw new ArgumentException("Expected packed, model or stream.");
    if (profile == "packed" && (command != "chat" || flags.ContainsKey("--temperature")))
        throw new ArgumentException("Packed mode requires chat and controls its own temperature. Use --profile model or stream for a custom temperature.");
    if (parallel is < 1 or > 128 || runs < 1)
        throw new ArgumentException("Expected 1..128 requests and positive runs.");
    var sampling = new Sampling(float.Parse(Get("temperature", profile == "model" ? "1" : "0")), Number("seed", 42));
    DateOnly? benchDate = null;
    if (flags.TryGetValue("--bench-date", out string? dateText))
    {
        if (command != "bench" || !DateOnly.TryParseExact(dateText, "yyyy-MM-dd", CultureInfo.InvariantCulture,
                DateTimeStyles.None, out var date))
            throw new ArgumentException("Use --bench-date yyyy-MM-dd with bench.");
        benchDate = date;
    }
    var load = Stopwatch.StartNew();
    using var chat = new Chat(path);
    (int[] Tokens, int Limit) Encode(string text)
    {
        string strength = Get("strength", profile == "model" ? "xhigh" : "low");
        int[] input = chat.Encode(command == "generate" ? text : Chat.Prompt(text, strength, benchDate));
        int available = Math.Min(131072, options.CacheTokens) - input.Length;
        int budget = Number("max", command == "bench" ? 64 : profile == "packed" ? available : Math.Min(profile == "model" ? 4096 : 512, available));
        if (input.Length == 0 || budget < 1 || budget > available)
            throw new ArgumentException("Empty or oversized request. Check --cache and --max.");
        return (input, budget);
    }
    var (tokens, limit) = interactive ? (Array.Empty<int>(), 0) : Encode(prompt!);
    await using var engine = await PuliEngine.LoadAsync(options, stop.Token);
    string description = interactive ? "independent prompts" : $"{tokens.Length} input tokens";
    Console.Error.WriteLine($"{backend} device {options.DeviceIndex}, {description}, loaded in {load.Elapsed.TotalSeconds:F2}s");
    void ReportLookup(long proposed = 0, long accepted = 0, long lookupBlocks = 0)
    {
        if (options.Lookahead != 0 || options.DraftPath != null)
            Console.Error.WriteLine($"Accepted {engine.AcceptedTokens - accepted} of {engine.ProposedTokens - proposed} proposed tokens.");
        if (options.DraftPath != null)
            Console.Error.WriteLine($"Verified history supplied {engine.DraftLookupBlocks - lookupBlocks} proposal blocks.");
    }
    if (command == "bench")
    {
        async Task<(int Count, double First, List<double> Gaps)> Run(int max)
        {
            var watch = Stopwatch.StartNew();
            double first = 0, last = 0;
            int count = 0;
            List<double> gaps = [];
            await foreach (var _ in engine.GenerateAsync(tokens, max, sampling, stop.Token))
            {
                double now = watch.Elapsed.TotalMilliseconds;
                if (count++ == 0)
                    first = now;
                else
                    gaps.Add(now - last);
                last = now;
            }
            return (count, first, gaps);
        }
        await Run(Math.Min(options.DraftPath == null ? 2 : 20, limit));
        long before = engine.ReusedPromptTokens;
        long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens, lookupBlocks = engine.DraftLookupBlocks;
        Console.WriteLine("run,requests,generated,wall_s,output_tokens_per_s,mean_ttft_ms,p50_gap_ms,p95_gap_ms,p99_gap_ms");
        for (int run = 1; run <= runs; run++)
        {
            var watch = Stopwatch.StartNew();
            var results = await Task.WhenAll(Enumerable.Range(0, parallel).Select(_ => Run(limit)));
            double seconds = watch.Elapsed.TotalSeconds;
            var gaps = results.SelectMany(r => r.Gaps).Order().ToArray();
            double P(double p) => gaps.Length == 0 ? 0 : gaps[(int)Math.Ceiling(p * gaps.Length) - 1];
            int count = results.Sum(r => r.Count);
            Console.WriteLine($"{run},{parallel},{count},{seconds:F3},{count / seconds:F2},{results.Average(r => r.First):F2},{P(.5):F2},{P(.95):F2},{P(.99):F2}");
        }
        ReportLookup(proposed, accepted, lookupBlocks);
        if (options.PrefixCache)
            Console.Error.WriteLine($"Reused {engine.ReusedPromptTokens - before} prompt tokens across timed runs.");
        return 0;
    }
    async Task Respond(int[] tokens, int limit)
    {
        long proposed = engine.ProposedTokens, accepted = engine.AcceptedTokens, lookupBlocks = engine.DraftLookupBlocks;
        var decoder = chat.CreateDecoder(command == "generate" || flags.ContainsKey("--raw"));
        var timer = Stopwatch.StartNew();
        if (profile == "packed")
        {
            var answer = await engine.GeneratePackedAsync(chat, tokens, limit, stop.Token);
            double seconds = timer.Elapsed.TotalSeconds;
            ReportLookup(proposed, accepted, lookupBlocks);
            foreach (var token in answer)
                Console.Write(decoder.Push(token));
            Console.WriteLine(decoder.Finish());
            if (!decoder.Visible)
                Console.Error.WriteLine("No final answer within token budget.");
            Console.Error.WriteLine($"{answer.Length} generated, buffered answer in {seconds:F3}s, {answer.Length / seconds:F2} tokens/s including prefill");
            return;
        }
        int generated = 0;
        double firstTime = 0;
        await foreach (int id in engine.GenerateAsync(tokens, limit, sampling, stop.Token))
        {
            if (generated++ == 0)
                firstTime = timer.Elapsed.TotalSeconds;
            Console.Write(decoder.Push(id));
        }
        Console.WriteLine(decoder.Finish());
        if (!decoder.Visible)
            Console.Error.WriteLine("No final answer within token budget.");
        double duration = timer.Elapsed.TotalSeconds - firstTime;
        ReportLookup(proposed, accepted, lookupBlocks);
        Console.Error.WriteLine($"{generated} generated, first token {firstTime:F3}s, decode {(generated > 1 ? (generated - 1) / duration : 0):F2} tokens/s");
    }
    if (!interactive)
        await Respond(tokens, limit);
    else
    {
        Console.Error.WriteLine("Enter one independent prompt per line. Use /quit to exit.");
        while (!stop.IsCancellationRequested)
        {
            if (!Console.IsInputRedirected) Console.Error.Write("> ");
            string? line = await Console.In.ReadLineAsync(stop.Token);
            if (line is null or "/quit") break;
            if (string.IsNullOrWhiteSpace(line)) continue;
            try { (tokens, limit) = Encode(line); }
            catch (ArgumentException ex) { Console.Error.WriteLine(ex.Message); continue; }
            long before = engine.ReusedPromptTokens;
            await Respond(tokens, limit);
            if (options.PrefixCache)
                Console.Error.WriteLine($"Reused {engine.ReusedPromptTokens - before} prompt tokens.");
        }
    }
    return 0;
}
catch (OperationCanceledException) { return 130; }
catch (Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}
