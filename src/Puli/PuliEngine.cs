using System.Runtime.CompilerServices;
using System.Threading.Channels;

namespace Puli;

public enum Backend
{
    Cuda, Vulkan
}
public sealed record EngineOptions(string ModelPath, Backend Backend = Backend.Cuda, int DeviceIndex = 0,
    int Slots = 4, int BatchTokens = 128, int CacheTokens = 32768, bool PrefixCache = false, int Lookahead = 0,
    string? DraftPath = null)
{
    /// <summary>
    /// At this many concurrent requests, stop drafting for all active requests
    /// until they finish. Zero leaves the drafter enabled at every concurrency.
    /// </summary>
    public int DraftBypassAt { get; init; }
    internal bool DisableDraftLookup { get; init; }
    // Keep speculative rows inside the small-batch projection kernels.
    internal int ProposalLimit => DraftPath != null && Lookahead == 0
        ? (Backend == Backend.Vulkan ? 7 : 6) : Lookahead;
    // A confident copy needs no assistant query, so it can fill the
    // verifier tile. An explicit lookahead still caps both sources.
    internal int VerificationLimit => DraftPath != null && Lookahead == 0 ? 15 : ProposalLimit;
    internal int DraftWidth(int active, int perSlot, int verified) =>
        active == 1 && Lookahead == 0 && verified >= 6
            ? perSlot - 1 : Math.Min(perSlot - 1, ProposalLimit);
    // DraftProbe can test larger batches up to the native Vulkan query capacity.
    internal int VerificationRows { get; init; } = 16;
    internal int HeadRows => Math.Max(Slots, Math.Min(Math.Min(VerificationRows, BatchTokens), Slots * (VerificationLimit + 1)));
    // 0 = full attention on pages, 1 = sliding attention on pages,
    // larger values are per-slot ring lengths. Page ownership is unchanged.
    internal int Ring => 2048 + BatchTokens;
    internal bool PagedSliding => Backend == Backend.Vulkan && CacheTokens < Slots * Ring;
    internal int CacheMode(int layer) => layer % 4 == 3 ? 0 : PagedSliding ? 1 : Ring;
    internal int LayerCapacity(int layer) => CacheMode(layer) <= 1 ? CacheTokens : Slots * Ring;
    internal int DraftHistory => Math.Min(Slots * 2048, CacheTokens);
    internal int DraftRows => DraftHistory + Slots * 16 + PrefixCapacity;
    internal int PageBase => BatchTokens * 4;
    internal int PrefixCapacity => PrefixCache ? BatchTokens : 0;
    public long CacheBytes => 1024L * (39L * LayerCapacity(0) + 13L * CacheTokens + 52L * PrefixCapacity);
    // The fixed pack fits in 8 GiB after expansion. The native G64 weights
    // and scratch fit in another 2 GiB. Target work buffers are already allocated.
    internal long VulkanLoadBytes => (8L << 30) + CacheBytes +
        (DraftPath == null ? 0 : (2L << 30) + 5L * 4096 * DraftRows);
    internal void CheckVulkanBudget(long available)
    {
        if (VulkanLoadBytes > available)
            throw new InvalidOperationException($"Vulkan load needs about {VulkanLoadBytes >> 20} MiB, " +
                $"but only {available >> 20} MiB are available after reserving headroom. " +
                "Reduce --cache or --slots, or free GPU memory.");
    }

    internal void Validate()
    {
        if (DraftPath != null && (!File.Exists(Path.Combine(DraftPath, "config.json")) ||
                                  !File.Exists(Path.Combine(DraftPath, "model.safetensors"))))
            throw new DirectoryNotFoundException($"Expected config.json and model.safetensors in {DraftPath}");
        if (DraftBypassAt != 0 && (DraftBypassAt < 2 || DraftBypassAt > Slots || DraftPath == null))
            throw new ArgumentOutOfRangeException(nameof(DraftBypassAt), "Draft bypass requires a drafter and a threshold from 2 through the slot count.");
        if (VerificationRows is < 1 or > 64)
            throw new ArgumentOutOfRangeException(nameof(VerificationRows));
        if (Lookahead is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(Lookahead));
        if (DeviceIndex < 0 || Slots is < 1 or > 64 || BatchTokens < Slots || BatchTokens > 512 ||
            CacheTokens is < 16 or > 1048576 || CacheTokens % 16 != 0)
            throw new ArgumentException("Require 1..64 slots, slots..512 batch tokens, 16..1048576 cache tokens (multiple of 16), and a nonnegative device index.");
    }
}

public sealed record Sampling(float Temperature = 0, int Seed = 42)
{
    public static Sampling ModelDefault { get; } = new(1);
    internal int[] Banned { get; init; } = [];
    internal Random? RecoveryRandom
    {
        get; init;
    }
}
internal sealed class PagePool(int capacity)
{
    private readonly Stack<int> pages = new(Enumerable.Range(0, capacity));
    internal int Available => pages.Count;
    internal void Rent(Span<int> destination)
    {
        if (destination.Length > Available)
            throw new InvalidOperationException("Insufficient pages");
        foreach (ref int page in destination)
            page = pages.Pop();
    }
    internal void Return(ReadOnlySpan<int> source)
    {
        foreach (int page in source)
            pages.Push(page);
    }
}

public sealed partial class PuliEngine : IAsyncDisposable
{
    private sealed class Request(int[] tokens, int limit, Sampling sampling, CancellationToken cancel)
    {
        public readonly int[] Tokens = tokens;
        public readonly int Limit = limit, Pages = (tokens.Length + limit + 15) / 16;
        public readonly float Temperature = sampling.Temperature;
        public readonly Random Random = sampling.RecoveryRandom ?? new(sampling.Seed);
        public readonly bool Retry = sampling.RecoveryRandom is not null;
        public readonly int[] Banned = sampling.Banned;
        public readonly CancellationToken Cancel = cancel;
        public readonly Channel<int> Output = Channel.CreateBounded<int>(64);
        public int Position, Generated, Next;
        public PromptLookup? Lookup;
        public bool BypassDraft;
        public int DraftCount;
        public int VerifiedPrefix;
    }
    private readonly Channel<Request> queue = Channel.CreateBounded<Request>(128);
    private readonly CancellationTokenSource shutdown = new();
    private readonly EngineOptions options;
    private readonly Forward forward;
    private readonly DraftWorker? draft;
    private readonly Task worker;
    private int disposed;
    private long reused, proposed, accepted, lookupBlocks;
    /// <summary>Full proposal blocks supplied by verified history in place of DFlash.</summary>
    public long DraftLookupBlocks => Interlocked.Read(ref lookupBlocks);
    public long ProposedTokens => Interlocked.Read(ref proposed);
    public long AcceptedTokens => Interlocked.Read(ref accepted);
    public long ReusedPromptTokens => Interlocked.Read(ref reused);
    // The scheduler owns one immutable copy of the first chunk, separate from
    // pageable and ring KV. Always re-evaluate at least the last prompt token.
    private int[] prefix = [];
    private void SavePrefix(int slot, int length)
    {
        draft?.CopyPrefix(slot, options.Slots, length);
        forward.Meta[0] = length;
        forward.Meta[2] = slot;
        forward.CopyPrefixes(1, length, save: true);
    }

    private int RestorePrefixes(Request?[] slots, bool buildSnapshot, bool single = false)
    {
        int Restore()
        {
            int first = -1, count = 0, longest = 0, total = 0;
            for (int i = 0; i < slots.Length; i++)
            {
                if (slots[i] is not { Position: 0 } request)
                    continue;
                int common = prefix.AsSpan().CommonPrefixLength(request.Tokens.AsSpan(0, request.Tokens.Length - 1));
                if (common >= 16)
                {
                    forward.Meta[count * 4] = common;
                    forward.Meta[count * 4 + 2] = i;
                    count++;
                    longest = Math.Max(longest, common);
                    request.Position = common;
                    total += common;
                }
                else if (first < 0 && request.Tokens.Length > 16)
                    first = i;
            }
            if (count > 0)
            {
                draft?.RestorePrefixes(options.Slots, forward.Meta.AsSpan(0, 4 * count));
                forward.CopyPrefixes(count, longest, save: false);
                Interlocked.Add(ref reused, total);
            }
            return first;
        }
        int first = Restore();
        if (!buildSnapshot || first < 0)
            return -1;
        // Build the snapshot before other prompts in this burst. A slot
        // restored above already owns an independent copy of the old prefix.
        var leader = slots[first]!;
        int length = Math.Min(options.PrefixCapacity, leader.Tokens.Length - 1);
        if (length < 16)
            return -1;
        // A lone short prompt fits in one submission including its final
        // token. Save its KV after selection instead of launching a second
        // full forward pass. Tiny draft budgets skip the history update.
        if (single && leader.Tokens.Length <= options.BatchTokens && (draft == null || leader.Limit >= 3))
            return first;
        prefix = leader.Tokens[..length];
        for (int j = 0; j < length; j++)
        {
            forward.Meta[4 * j] = prefix[j];
            forward.Meta[4 * j + 1] = j;
            forward.Meta[4 * j + 2] = first;
        }
        forward.Run(length, 0, false);
        if (draft != null)
        {
            draft.Add(first, 0, 0, length);
            draft.Run(length, 0, [], 0);
        }
        SavePrefix(first, length);
        leader.Position = length;
        Restore();
        return -1;
    }
    /// <summary>Load one weight set on a background thread. Cancellation is checked between layers.</summary>
    public static Task<PuliEngine> LoadAsync(EngineOptions options, CancellationToken cancellationToken = default) =>
        Task.Run(() => new PuliEngine(options, cancellationToken), cancellationToken);

    public PuliEngine(EngineOptions options, CancellationToken cancellationToken = default)
    {
        options.Validate();
        this.options = options;
        forward = new(options, cancellationToken);
        try
        {
            if (options.DraftPath != null)
                draft = new DraftWorker(options, forward);
        }
        catch { forward.Dispose(); throw; }
        worker = Task.Factory.StartNew(Schedule, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
    }
    public async IAsyncEnumerable<int> GenerateAsync(ReadOnlyMemory<int> prompt, int maxTokens,
        Sampling? sampling = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(disposed != 0, this);
        sampling ??= new();
        if (prompt.IsEmpty || maxTokens <= 0 || (long)prompt.Length + maxTokens > Math.Min(131072, options.CacheTokens))
            throw new ArgumentException("Prompt and token budget exceed cache or context limit, or are empty.");
        if (!float.IsFinite(sampling.Temperature) || sampling.Temperature < 0)
            throw new ArgumentOutOfRangeException(nameof(sampling));
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var item = new Request(prompt.ToArray(), maxTokens, sampling, stop.Token);
        if (item.Tokens.Any(id => id is < 0 or >= 202048))
            throw new ArgumentException("Invalid token ID");
        try
        {
            await queue.Writer.WriteAsync(item, cancellationToken).ConfigureAwait(false);
            await foreach (int id in item.Output.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                yield return id;
        }
        finally { stop.Cancel(); }
    }
    // Satisfy short requests first, sharing what remains evenly across
    // long prompts. Slot order cannot strand an unused prefill budget.
    internal static void AllocateRows(Span<(int Count, int Slot)> demand, Span<int> counts, int budget)
    {
        int total = 0;
        foreach (var (want, _) in demand)
            total += want;
        if (total <= budget)
        {
            foreach (var (want, slot) in demand)
                counts[slot] = want;
            return;
        }
        demand.Sort();
        for (int i = 0; i < demand.Length; i++)
        {
            var (want, slot) = demand[i];
            int rows = Math.Min(want, budget / (demand.Length - i));
            counts[slot] = rows;
            budget -= rows;
        }
    }
    private void Schedule()
    {
        var pool = new PagePool(options.CacheTokens / 16);
        var slots = new Request?[options.Slots];
        var output = new (Request Item, int Start, int Count)[slots.Length];
        Span<int> proposals = stackalloc int[slots.Length * options.VerificationLimit];
        Span<int> counts = stackalloc int[slots.Length];
        Span<(int Count, int Slot)> demand = stackalloc (int, int)[slots.Length];
        var meta = forward.Meta;
        Span<int> Table(int slot, int length) => meta.AsSpan(options.PageBase + 8192 * slot, length);
        int active = 0;
        bool Admit()
        {
            int previous = active;
            for (int i = 0; i < slots.Length; i++)
            {
                if (slots[i] != null)
                    continue;
                while (queue.Reader.TryPeek(out var next))
                {
                    if (next.Cancel.IsCancellationRequested)
                    {
                        queue.Reader.TryRead(out _);
                        continue;
                    }
                    if (next.Pages > pool.Available)
                        break;
                    queue.Reader.TryRead(out _);
                    pool.Rent(Table(i, next.Pages));
                    slots[i] = next;
                    active++;
                    break;
                }
            }
            if (active == previous)
                return false;
            // Once we skip any history, this request must stay target-only.
            // Future admissions can draft again when concurrency falls.
            if (draft != null && options.DraftBypassAt > 0 && active >= options.DraftBypassAt)
                foreach (var request in slots)
                    if (request != null)
                    {
                        request.Lookup = null;
                        request.BypassDraft = true;
                        request.DraftCount = 0;
                    }
            forward.InvalidatePages();
            return true;
        }
        Exception? failure = null;
        try
        {
            while (!shutdown.IsCancellationRequested)
            {
                // Retire every completed request before testing page capacity.
                for (int i = 0; i < slots.Length; i++)
                {
                    if (slots[i] is { } r && (r.Cancel.IsCancellationRequested || r.Generated >= r.Limit))
                    {
                        pool.Return(Table(i, r.Pages));
                        r.Output.Writer.TryComplete();
                        slots[i] = null;
                        active--;
                    }
                }
                int snapshot = -1;
                if (active < slots.Length && Admit() && options.PrefixCache)
                {
                    snapshot = RestorePrefixes(slots, buildSnapshot: true, single: active == 1);
                    // Prefix copies and prefill can outlast an incoming burst.
                    // Fill free slots once more without waiting or building a
                    // second snapshot ahead of requests already decoding.
                    if (snapshot < 0 && active < slots.Length && Admit())
                        RestorePrefixes(slots, buildSnapshot: false);
                }
                int rows = 0, outputs = 0, groups = 0;
                bool sample = false;
                if (active == 0)
                {
                    if (!queue.Reader.WaitToReadAsync(shutdown.Token).AsTask().GetAwaiter().GetResult())
                        break;
                    continue;
                }
                int perSlot = Math.Min(options.VerificationLimit + 1, Math.Max(1, options.HeadRows / active));
                int ready = 0;
                counts.Clear();
                for (int slot = 0; slot < slots.Length; slot++)
                {
                    if (slots[slot] is not { } r)
                        continue;
                    int writable = 64 - r.Output.Reader.Count;
                    if (writable <= 0)
                        continue;
                    int want = r.Tokens.Length - r.Position;
                    if (want <= 0)
                    {
                        int cap = Math.Min(perSlot, Math.Min(writable, r.Limit - r.Generated));
                        want = draft != null ? Math.Min(cap, r.DraftCount + 1)
                            : cap > 1 ? 1 + r.Lookup!.Propose(proposals.Slice(slot * options.VerificationLimit, cap - 1)) : 1;
                    }
                    demand[ready++] = (want, slot);
                }
                AllocateRows(demand[..ready], counts, options.BatchTokens);
                for (int slot = 0; slot < slots.Length; slot++)
                {
                    int n = counts[slot];
                    if (n == 0)
                        continue;
                    var r = slots[slot]!;
                    bool decoding = r.Position >= r.Tokens.Length;
                    for (int j = 0; j < n; j++, rows++, r.Position++)
                    {
                        meta[4 * rows] = !decoding ? r.Tokens[r.Position] : j == 0 ? r.Next : proposals[slot * options.VerificationLimit + j - 1];
                        meta[4 * rows + 1] = r.Position;
                        meta[4 * rows + 2] = slot;
                    }
                    if (r.Position >= r.Tokens.Length)
                    {
                        sample |= r.Temperature > 0 || (r.Generated == 0 && r.Banned.Length > 0);
                        // Gather only the final prefill row, or every decode
                        // row so the target model can verify each proposal.
                        int heads = decoding ? n : 1;
                        output[groups++] = (r, outputs, heads);
                        for (int j = rows - heads; j < rows; j++)
                            meta[4 * (outputs++) + 3] = j;
                    }
                }
                if (rows == 0)
                {
                    Thread.Sleep(1);
                    continue;
                }
                // A single greedy request can spend some verification
                // rows on alternatives. Other shapes keep the linear chain.
                DraftTree? tree = active == 1 && rows > 2 && rows <= 16 && outputs == rows && !sample
                    ? draft?.Tree : null;
                if (tree != null && !tree.Prepare(meta, rows)) tree = null;
                draft?.Tree?.Clear();
                int path = 0;
                forward.Run(rows, outputs, sample);
                for (int group = 0; group < groups; group++)
                {
                    var (r, start, heads) = output[group];
                    output[group] = default;
                    if (!r.BypassDraft && options.ProposalLimit > 0 && (draft == null || !options.DisableDraftLookup))
                        r.Lookup ??= new(r.Tokens, r.Limit);
                    if (heads > 1)
                        Interlocked.Add(ref proposed, heads - 1);
                    int before = r.Generated;
                    for (int i = start; i < start + heads; i++)
                    {
                        // Draw only for reachable rows. A rejected suffix must
                        // not consume RNG state, including on a packed retry.
                        int id = sample ? Pick(forward.Result.AsSpan(i * Forward.Candidates, Forward.Candidates),
                            r.Temperature, r.Random, true, r.Retry, r.Generated == 0 ? r.Banned : []) : (int)forward.Result[i];
                        if (id is 200001 or 200008)
                        {
                            r.Generated = r.Limit;
                            break;
                        }
                        r.Next = id;
                        r.Generated++;
                        r.Lookup?.Append(id);
                        if (!r.Output.Writer.TryWrite(id))
                            throw new InvalidOperationException("Output overflow");
                        if (tree != null)
                        {
                            int child = tree.Child(meta, i, id, rows);
                            if (child < 0)
                            {
                                path = tree.Path(i);
                                r.Position -= heads - System.Numerics.BitOperations.PopCount((uint)path);
                                if ((path & (path + 1)) != 0) forward.CompactPath(path);
                                break;
                            }
                            Interlocked.Increment(ref accepted);
                            i = child - 1;
                            continue;
                        }
                        if (i + 1 == start + heads)
                            break;
                        int nextRow = meta[4 * (i + 1) + 3];
                        if (id != meta[nextRow * 4])
                        {
                            // Causality hides the invalid suffix. The next step
                            // overwrites it. The ring has a full chunk of slack.
                            r.Position -= start + heads - i - 1;
                            break;
                        }
                        Interlocked.Increment(ref accepted);
                    }
                    // Widen only after a long verified prefix. Return to the
                    // cheaper tile when the request becomes less predictable.
                    if (draft != null)
                        r.VerifiedPrefix = Math.Max(0, r.Generated - before - 1);
                }
                if (draft != null)
                {
                    // Rejections rewound Position above. Never cache the unverified suffix.
                    int row = 0, width = 0;
                    for (int slot = 0; slot < slots.Length; slot++)
                    {
                        int n = counts[slot];
                        if (n == 0)
                            continue;
                        var r = slots[slot]!;
                        if (!r.BypassDraft && r.Generated < r.Limit && !r.Cancel.IsCancellationRequested)
                        {
                            int pos = meta[4 * row + 1];
                            r.DraftCount = r.Position < r.Tokens.Length ? 0 :
                                Math.Min(perSlot - 1, r.Limit - r.Generated - 1);
                            // Long matches can supply the entire block. The assistant
                            // still needs verified history for a later miss.
                            int anchor = -1;
                            if (r.DraftCount > 0)
                            {
                                var block = proposals.Slice(slot * options.VerificationLimit, r.DraftCount);
                                if (r.Lookup == null || r.Lookup.Propose(block, minimumMatch: 8) != block.Length)
                                {
                                    width = options.DraftWidth(active, perSlot, r.VerifiedPrefix);
                                    r.DraftCount = Math.Min(r.DraftCount, width);
                                    anchor = r.Next;
                                }
                                else
                                    Interlocked.Increment(ref lookupBlocks);
                            }
                            // Only the final window of a long prompt is visible to DFlash.
                            // Retain absolute positions so rotary phases and ring rows agree.
                            int first = Math.Max(pos, r.Tokens.Length - 2048);
                            if (r.Position > first && r.Limit - r.Generated > 1)
                                draft.Add(slot, first, row + first - pos, r.Position - first, anchor);
                        }
                        row += n;
                    }
                    draft.Run(rows, width, proposals, options.VerificationLimit, path);
                }
                if (snapshot >= 0)
                {
                    var leader = slots[snapshot]!;
                    if (!leader.Cancel.IsCancellationRequested && leader.Generated == 1)
                    {
                        prefix = leader.Tokens[..^1];
                        SavePrefix(snapshot, prefix.Length);
                    }
                }
            }
        }
        catch (OperationCanceledException) when (shutdown.IsCancellationRequested) { }
        catch (Exception ex) { failure = ex; }
        finally
        {
            queue.Writer.TryComplete(failure);
            failure ??= new ObjectDisposedException(nameof(PuliEngine));
            foreach (var r in slots)
                r?.Output.Writer.TryComplete(failure);
            while (queue.Reader.TryRead(out var r))
                r.Output.Writer.TryComplete(failure);
        }
    }
    internal static int Pick(ReadOnlySpan<float> logits, float temperature, Random random, bool compact = false, bool retry = false, ReadOnlySpan<int> banned = default)
    {
        Span<int> top = stackalloc int[64];
        int count = 0;
        Span<int> ids = stackalloc int[64];
        for (int i = 0; i < (compact ? 64 : logits.Length); i++)
        {
            if (!float.IsFinite(logits[i]))
                throw new ArithmeticException("Nonfinite logit");
            int id = compact ? (int)logits[i + 64] : i;
            if (banned.Contains(id))
                continue;
            int j = count;
            while (j > 0 && (logits[i] > logits[top[j - 1]] ||
                (logits[i] == logits[top[j - 1]] && id < ids[j - 1])))
            {
                if (j < 64)
                {
                    top[j] = top[j - 1];
                    ids[j] = ids[j - 1];
                }
                j--;
            }
            if (j < 64)
            {
                top[j] = i;
                ids[j] = id;
            }
            count = Math.Min(count + 1, 64);
        }
        if (count == 0)
            throw new InvalidOperationException("No legal candidates");
        if (temperature == 0)
            return ids[0];
        Span<double> cdf = stackalloc double[64];
        // The packed runner retries on the raw head output. Normal sampling
        // applies the Muse Glimmer multiplier and soft cap before temperature.
        if (retry)
            count = Math.Min(count, 32);
        double Cap(float x) => retry ? x : 20 * Math.Tanh(x * 0.19611613513818404 / 20);
        double total = 0, best = Cap(logits[top[0]]);
        for (int i = 0; i < count; i++)
            cdf[i] = total += Math.Exp((Cap(logits[top[i]]) - best) / temperature);
        int last = 0;
        while (last < count - 1 && (retry || cdf[last] < total * 0.95))
            last++;
        double target = random.NextDouble() * cdf[last];
        for (int i = 0; i < last; i++)
            if (target < cdf[i])
                return ids[i];
        return ids[last];
    }
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
            return;
        queue.Writer.TryComplete();
        shutdown.Cancel();
        await worker.ConfigureAwait(false);
        try
        {
            draft?.Dispose();
        }
        finally
        {
            forward.Dispose();
            shutdown.Dispose();
        }
    }
}
