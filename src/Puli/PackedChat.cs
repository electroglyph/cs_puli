using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace Puli;

public sealed partial class PuliEngine
{
    /// <summary>
    /// Buffered decoding following the checkpoint's packed chat runner.
    /// The prompt should include the chat template and the generation header.
    /// No provisional answer is exposed to callers.
    /// </summary>
    public async Task<int[]> GeneratePackedAsync(Chat chat, ReadOnlyMemory<int> prompt, int maxTokens,
        CancellationToken cancellationToken = default)
    {
        if (maxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxTokens));
        int[] original = prompt.ToArray();
        var text = chat.Decode(original);
        const string user = "<|start|>user<|message|>";
        int start = text.LastIndexOf(user, StringComparison.Ordinal);
        if (start >= 0)
            text = text[(start + user.Length)..];
        int end = text.IndexOf("<|eot|>", StringComparison.Ordinal);
        if (end >= 0)
            text = text[..end];
        var copies = CopyRequest.Parse(text.Trim());
        bool literal = copies is not null || CopyRequest.IsLiteral(text);
        for (int attempt = 0; attempt < 2; attempt++)
        {
            var recovery = new LoopRecovery();
            var reply = new List<int>();
            int draws = 0;
            Random? retry = attempt == 0 ? null : new Random(72431);
            Sampling sampling = retry is null ? new() : new(0.8f, 72431)
            {
                RecoveryRandom = retry
            };
            while (reply.Count < maxTokens)
            {
                // Replaying the retained suffix through prefill reconstructs the
                // sliding rings even if the bad loop has already wrapped them.
                int[] input = reply.Count == 0 ? original : [.. original, .. reply];
                LoopRecovery.Decision? repair = null;
                await foreach (int id in GenerateAsync(input, maxTokens - reply.Count, sampling, cancellationToken).ConfigureAwait(false))
                {
                    draws++;
                    reply.Add(id);
                    if (literal)
                    {
                        if (copies?.Complete(chat, reply) == true)
                            return reply.ToArray();
                        continue;
                    }
                    repair = recovery.Inspect(CollectionsMarshal.AsSpan(reply));
                    if (repair.HasValue)
                        break;
                }
                if (repair is not { } action)
                    return reply.ToArray();
                if (action.Restart)
                    break;
                reply.RemoveRange(action.Cut, reply.Count - action.Cut);
                if (action.Transition)
                    reply.Add(200007);
                // Ignore any unconsumed tokens that were queued before cancellation.
                // Rebuild the private retry stream at the last accepted draw.
                if (attempt != 0)
                {
                    retry = new Random(72431);
                    for (int i = 0; i < draws; i++)
                        retry.NextDouble();
                }
                sampling = sampling with
                {
                    RecoveryRandom = retry,
                    Banned = action.Transition ? [] : action.Banned
                };
                if (reply.Count == maxTokens)
                    return reply.ToArray();
            }
        }
        throw new InvalidOperationException("Persistent repetition after the packed runner's retry. Answer withheld.");
    }
}

internal sealed class LoopRecovery
{
    internal readonly record struct Decision(int Cut, int[] Banned, bool Transition, bool Restart = false);
    private readonly List<(int Boundary, int Cut, int[] Context, int Token)> repairs = [];

    // Only a sustained periodic suffix qualifies. Comparing shifted spans
    // checks all copies at once without allocating a table of prior n-grams.
    internal Decision? Inspect(ReadOnlySpan<int> y)
    {
        int n = y.Length;
        if (n < 128)
            return null;
        for (int p = 1; p <= Math.Min(256, n / 4); p++)
        {
            if (y[^1] != y[n - p - 1])
                continue;
            int start = n - p * Math.Max(4, (127 + p) / p);
            if (start < 0 || !y[start..^p].SequenceEqual(y[(start + p)..]))
                continue;
            while (start > 0 && y[start - 1] == y[start - 1 + p])
                start--;
            int boundary = y.LastIndexOf(200023) + 1;
            if (repairs.Count >= 5 || boundary == 0 || start < boundary)
                return new(0, [], false, true);
            int previous = 0;
            foreach (var repair in repairs)
                if (repair.Boundary == boundary)
                    previous++;
            int cut = Math.Max(boundary, start + (previous == 0 ? p : -Math.Min(192, 32 * (previous - 1))));
            bool transition = boundary >= 3 && y[boundary - 3] == 328 && y[boundary - 2] == 19669 && previous > 0 && cut > boundary;
            var context = y[Math.Max(0, cut - 12)..cut];
            repairs.Add((boundary, cut, context.ToArray(), y[cut]));
            List<int> banned = [];
            foreach (var repair in repairs)
                if (repair.Cut == cut && context.SequenceEqual(repair.Context))
                    banned.Add(repair.Token);
            return new(cut, banned.ToArray(), transition);
        }
        return null;
    }
}

internal sealed partial record CopyRequest(string Unit, int Count)
{
    private const RegexOptions Flags = RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Singleline;
    [GeneratedRegex(@"\b(?:repeat(?:ed|ing)?|loop|tile|duplicate|repetition)\b.{0,70}\b(?:times|copies|verbatim|exactly|consecutively|in a row|pattern)\b|\b(?:repeat|print|write|output|echo|say)\b.{0,90}\b\d+\s*(?:x|times|copies|repetitions)\b", Flags)]
    private static partial Regex Literal();
    internal static bool IsLiteral(string text) => Literal().IsMatch(text);

    [GeneratedRegex("""
        ^(?:please\s+)?(?:repeat|print|output|write|echo|say)\s+
        (?:(?:the\s+)?(?:word|letter|character|number|phrase|pattern|string|line|symbol|text)\s+)?
        (?:"(?<unit>[^"\n]{1,120})"|'(?<unit>[^'\n]{1,120})'|\x60(?<unit>[^\x60\n]{1,120})\x60|(?<unit>\S{1,60}))
        \s+(?:exactly\s+)?(?<count>[1-9]\d{0,7})\s*(?:times|x)
        (?:\s*,?\s*(?:in\s+a\s+row|consecutively|(?:one\s+)?(?:per|on\s+each)\s+line|
        (?:separated|delimited)\s+by\s+(?:spaces?|commas?|newlines?|tabs?|semicolons?)|
        with\s+(?:a\s+)?(?:space|comma|newline|tab|semicolon)\s+between\s+(?:them|each\s+pair)|
        (?:with\s+)?(?:no|without)\s+(?:spaces?|separators?)))?[.!]?$
        """, Flags | RegexOptions.IgnorePatternWhitespace)]
    private static partial Regex Copies();
    internal static CopyRequest? Parse(string text)
    {
        var match = Copies().Match(text);
        return match.Success && int.TryParse(match.Groups["count"].Value, out int count)
            ? new(match.Groups["unit"].Value, count) : null;
    }
    private ChatDecoder? decoder;
    private readonly System.Text.StringBuilder body = new();
    internal bool Complete(Chat chat, List<int> tokens)
    {
        if (tokens[^1] == 200023)
        {
            decoder = tokens.Count >= 3 && tokens[^3] == 328 && tokens[^2] == 76976
                ? chat.CreateDecoder(raw: true) : null;
            body.Clear();
            return false;
        }
        if (decoder is null)
            return false;
        string text = decoder.Push(tokens[^1]);
        if (body.Length == 0)
            text = text.TrimStart();
        if (text.Length == 0)
            return false;
        body.Append(text);
        int added = text.AsSpan().TrimEnd().Length;
        if (added == 0)
            return false;
        int length = body.Length - text.Length + added;
        long extra = length - (long)Unit.Length * Count;
        // Valid separators have length 0, 1 or 2. Only materialize a
        // string at those possible end points, even for long copy requests.
        if (extra < 0 || extra > 2L * (Count - 1) || (Count > 1 && extra % (Count - 1) != 0))
            return false;
        return Fulfilled(body.ToString(0, length));
    }
    internal bool Fulfilled(string answer)
    {
        if (Count == 1)
            return answer == Unit;
        long extra = answer.Length - (long)Unit.Length * Count;
        if (extra < 0 || extra % (Count - 1) != 0 || extra / (Count - 1) > 4)
            return false;
        int width = (int)(extra / (Count - 1));
        var gap = answer.AsSpan(Unit.Length, width);
        if (gap is not ("" or " " or "," or ", " or ";" or "; " or "\n" or "\n\n" or "\t" or "\r\n"))
            return false;
        for (int i = 0; i < answer.Length; i += Unit.Length + width)
        {
            if (!answer.AsSpan(i, Unit.Length).SequenceEqual(Unit))
                return false;
            if (i > 0 && !answer.AsSpan(i - width, width).SequenceEqual(gap))
                return false;
        }
        return true;
    }
}
