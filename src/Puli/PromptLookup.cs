namespace Puli;

/// <summary>
/// Index previous occurrences of each token. Only this request's prompt and
/// verified tokens enter the index. A match proposes a continuation, never
/// a result. A bounded search keeps long, repetitive prompts cheap.
/// </summary>
internal sealed class PromptLookup
{
    private readonly Dictionary<int, int> last = [];
    private readonly int[] tokens, previous;
    private int count;

    public PromptLookup(ReadOnlySpan<int> prompt, int limit)
    {
        tokens = new int[prompt.Length + limit];
        previous = new int[tokens.Length];
        foreach (int token in prompt)
            Append(token);
    }

    public void Append(int token)
    {
        previous[count] = last.GetValueOrDefault(token, -1);
        last[token] = count;
        tokens[count++] = token;
    }

    public int Propose(Span<int> destination, int minimumMatch = 2)
    {
        if (count < 3 || destination.IsEmpty)
            return 0;
        int end = count - 1;
        int best = 1, match = -1, probes = 0;
        bool ambiguous = false;
        for (int pos = previous[end]; pos >= 1 && probes++ < 48; pos = previous[pos])
        {
            int length = 1;
            while (length <= pos && length < 32 && tokens[pos - length] == tokens[end - length])
                length++;
            // Skip weak matches with conflicting next tokens, e.g. delimiters in a list.
            if (length == best && match >= 0 && tokens[pos + 1] != tokens[match + 1])
                ambiguous = true;
            if (length <= best)
                continue;
            ambiguous = false;
            match = pos;
            best = length;
            if (best == 32)
                break;
        }
        if (best < minimumMatch || match < 0 || (ambiguous && best < 8))
            return 0;
        int distance = end - match;
        int n = Math.Min(destination.Length, best >= 8 ? 15 : best >= 4 ? 7 : best == 3 ? 4 : 2);
        // A suffix may overlap its previous occurrence (e.g. a short cycle).
        for (int j = 0; j < n; j++)
            destination[j] = tokens[match + 1 + j % distance];
        return n;
    }
}
