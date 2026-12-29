namespace Puli;

// Each depth has 16 token IDs and a 16x16 table of conditional logits.
// Rows are allocated parent-first. The path mask gives visible rows in
// increasing physical order, including the anchor and the current row.
internal sealed class DraftTree
{
    internal const int WordsPerDepth = 272, Words = 15 * WordsPerDepth;
    internal readonly int[] Scores = new int[Words];
    private readonly int[] parent = new int[16];
    private readonly int[] path = new int[16];
    private int slot = -1, depths;

    internal void Clear() => slot = -1;
    private float Logit(int depth, int pred, int rank) =>
        BitConverter.Int32BitsToSingle(Scores[WordsPerDepth * depth + 16 + pred * 16 + rank]);

    // Keep the ordinary chain available if the scheduler admits more work.
    internal void Record(int querySlot, Span<int> chain)
    {
        slot = querySlot;
        depths = chain.Length;
        int pred = 0;
        for (int depth = 0; depth < depths; depth++)
        {
            int best = 0;
            for (int i = 1; i < 16; i++)
                if (Logit(depth, pred, i) > Logit(depth, pred, best)) best = i;
            chain[depth] = Scores[WordsPerDepth * depth + best];
            pred = best;
        }
    }

    internal bool Prepare(Span<int> meta, int rows)
    {
        if (slot < 0 || slot != meta[2] || rows > depths + 1) return false;
        // Allocate rows by cumulative confidence. A certain continuation
        // costs almost nothing. At ambiguous positions favor branching,
        // with a small extra cost for each departure from the best path.
        // Each expansion adds 16 candidates and removes one.
        Span<(float Cost, int Parent, int Depth, int Rank)> queue = stackalloc (float, int, int, int)[15 * 15 + 1];
        int size = 0, node = 0, depth = 0, pred = 0;
        float cost = 0;
        path[0] = 1;
        for (int row = 1; row < rows; row++)
        {
            int leading = 0;
            for (int i = 1; i < 16; i++)
                if (Logit(depth, pred, i) > Logit(depth, pred, leading)) leading = i;
            float bestScore = Logit(depth, pred, leading);
            float sum = 0;
            for (int i = 0; i < 16; i++) sum += MathF.Exp(Logit(depth, pred, i) - bestScore);
            float penalty = 1.5f * MathF.Log(sum);
            for (int index = 0; index < 16; index++)
            {
                float gap = bestScore - Logit(depth, pred, index);
                queue[size++] = (cost + penalty + gap + (index == leading ? 0 : 0.5f), node, depth, index);
            }
            int best = 0;
            for (int i = 1; i < size; i++)
                if (queue[i].Cost < queue[best].Cost) best = i;
            var next = queue[best];
            queue[best] = queue[--size];
            int token = Scores[WordsPerDepth * next.Depth + next.Rank];
            if ((uint)token >= 202048) throw new InvalidDataException("Invalid tree proposal");
            parent[row] = next.Parent;
            path[row] = path[next.Parent] | (1 << row);
            meta[4 * row] = token;
            meta[4 * row + 2] |= path[row] << 16;
            node = row;
            depth = next.Depth + 1;
            pred = next.Rank;
            cost = next.Cost;
        }
        return true;
    }

    internal int Child(ReadOnlySpan<int> meta, int current, int token, int rows)
    {
        for (int i = current + 1; i < rows; i++)
            if (parent[i] == current && meta[i * 4] == token) return i;
        return -1;
    }

    internal int Path(int row) => path[row];
}
