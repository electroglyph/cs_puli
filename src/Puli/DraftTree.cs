namespace Puli;

// Each depth has 16 token IDs and a 16x16 table of conditional logits.
// Rows are allocated parent-first. The path mask gives visible rows in
// increasing physical order, including the anchor and the current row.
internal sealed class DraftTree
{
    internal const int Words = 15 * 272;
    internal readonly int[] Scores = new int[Words];
    private readonly int[] parent = new int[16];
    private readonly int[] path = new int[16];
    private int slot = -1;

    internal void Clear() => slot = -1;
    private float Logit(int depth, int pred, int rank) =>
        BitConverter.Int32BitsToSingle(Scores[272 * depth + 16 + pred * 16 + rank]);

    // Keep the ordinary chain available if the scheduler admits more work.
    internal void Record(int querySlot, Span<int> chain)
    {
        slot = querySlot;
        int pred = 0;
        for (int depth = 0; depth < 15; depth++)
        {
            int best = 0;
            for (int i = 1; i < 16; i++)
                if (Logit(depth, pred, i) > Logit(depth, pred, best)) best = i;
            chain[depth] = Scores[272 * depth + best];
            pred = best;
        }
    }

    internal bool Prepare(Span<int> meta, int rows)
    {
        if (slot < 0 || slot != meta[2]) return false;
        // Rank by cumulative confidence with a per-step penalty. This
        // only allocates rows, never selects tokens for the response.
        Span<(float Cost, int Parent, int Depth, int Rank)> queue = stackalloc (float, int, int, int)[46];
        Span<int> top = stackalloc int[4];
        int size = 0, node = 0, depth = 0, pred = 0;
        float cost = 0;
        path[0] = 1;
        for (int row = 1; row < rows; row++)
        {
            for (int i = 0; i < 16; i++)
            {
                int j = Math.Min(i, 4);
                while (j > 0 && Logit(depth, pred, i) > Logit(depth, pred, top[j - 1]))
                {
                    if (j < 4) top[j] = top[j - 1];
                    j--;
                }
                if (j < 4) top[j] = i;
            }
            float bestScore = Logit(depth, pred, top[0]);
            float sum = 0;
            foreach (int index in top) sum += MathF.Exp(Logit(depth, pred, index) - bestScore);
            float penalty = 0.25f + MathF.Log(sum);
            foreach (int index in top)
            {
                float gap = bestScore - Logit(depth, pred, index);
                queue[size++] = (cost + penalty + gap, node, depth, index);
            }
            int best = 0;
            for (int i = 1; i < size; i++)
                if (queue[i].Cost < queue[best].Cost) best = i;
            var next = queue[best];
            queue[best] = queue[--size];
            int token = Scores[272 * next.Depth + next.Rank];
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
