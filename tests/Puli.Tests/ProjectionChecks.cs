using System.Runtime.InteropServices;
using Puli;

internal static class ProjectionChecks
{
    // Use the real 13 blocks per hidden vector. Groups of five trits straddle
    // output rows. The first projection is wide enough to test both split-K
    // schedules. Leave all but the first 128 row scales at zero.
    private const int Width = 6656, Channels = 128, Outputs = 4096, Words = Width * Outputs / 16;
    // Space for both upload formats. CUDA expands the metadata to four
    // bytes per 128 inputs. Vulkan leaves the extra byte unused.
    private const int WordsPerPair = Width / 8 + Width / 64 + 1;
    private const int Packed = 1344, Scale = Packed + Words, Gain = Scale + Words / 32;
    private const int RowScale = Scale + Words / 8, Quad = Packed + WordsPerPair * ((Outputs + 5 * Channels) / 2);
    private const int QuadScale = Quad + Width * 256 / 8, SecondQuad = QuadScale + Width * 256 / 128;
    private const int ValueScale = SecondQuad + Width * 256 / 8, Diagonal = ValueScale + Width * 256 / 128;
    private const int ValueDiagonal = Diagonal + Width / 2;
    private const int PrefillRows = 512, Stride = Width * PrefillRows, Output = 5 * Stride;
    internal const int WorkBytes = (Output + Outputs * PrefillRows) * sizeof(float);

    public static void Run(Device gpu, Command seed, int[] meta, Backend backend)
    {
        var bytes = new byte[4 * (ValueDiagonal + Width / 2)];
        var words = MemoryMarshal.Cast<byte, int>(bytes);
        var halves = MemoryMarshal.Cast<byte, Half>(bytes);
        var lookup = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(backend == Backend.Cuda ? 1024 : 1280, 4096));
        if (backend == Backend.Vulkan)
            Ternary.WriteLookup(bytes.AsSpan(256, 1024));
        ReadOnlySpan<float> gains = [0.62f, 0.86f, 1.12f, 1.48f];
        for (int i = 0; i < lookup.Length; i++)
            lookup[i] = MathF.Pow(2, (i / 4 - 128) / 24f) * gains[i % 4];
        var random = new Random(211);
        int cursor = Packed;
        for (int m = 0; m < 6; m++)
        {
            int count = m == 0 ? Outputs : Channels;
            words[8 * m] = cursor;
            words[8 * m + 1] = Width;
            words[8 * m + 2] = count;
            words[8 * m + 3] = cursor + Width * count / 16;
            cursor += WordsPerPair * (count / 2);
        }
        var ternary = new float[Width * Channels];
        var quad = new float[Width * 256];
        random.NextBytes(bytes.AsSpan(Gain * 4, ternary.Length / 64));
        random.NextBytes(bytes.AsSpan(Quad * 4, quad.Length / 2));
        for (int i = 0; i < ternary.Length / 128; i++)
            bytes[4 * Scale + i] = (byte)random.Next(80, 177);
        for (int i = 0; i < Channels; i++)
            halves[2 * RowScale + i] = (Half)((i % 9 + 1) / 512f);
        int power = 1;
        for (int i = 0; i < ternary.Length; i++)
        {
            int trit = random.Next(3);
            bytes[4 * Packed + i / 5] += (byte)(power * trit);
            power = power == 81 ? 1 : power * 3;
            int g = (bytes[4 * Gain + i / 64] >> (2 * (i / 16 % 4))) & 3;
            ternary[i] = (trit - 1) * lookup[4 * bytes[4 * Scale + i / 128] + g] * (float)halves[2 * RowScale + i / Width];
        }
        for (int i = 0; i < quad.Length; i++)
        {
            var scale = (Half)((i / 64 % 9 + 1) / 2048f);
            halves[2 * QuadScale + i / 64] = scale;
            quad[i] = (((bytes[Quad * 4 + i / 2] >> (4 * (i % 2))) & 15) - 7.5f) * (float)scale;
        }
        for (int i = 0; i < Width; i++)
            halves[2 * Diagonal + i] = (Half)(0.5f + random.NextSingle());
        // Give V separate offsets, scales and rotated inputs. Flipping every
        // nibble negates the centered Q4 weights, making V equal to -K/4.
        for (int i = 0; i < Width * 256 / 8; i++)
            words[SecondQuad + i] = ~words[Quad + i];
        for (int i = 0; i < Width * 256 / 64; i++)
            halves[2 * ValueScale + i] = halves[2 * QuadScale + i] * (Half)0.5f;
        for (int i = 0; i < Width; i++)
            halves[2 * ValueDiagonal + i] = halves[2 * Diagonal + i] * (Half)0.5f;
        words[48] = Quad;
        words[49] = SecondQuad;
        gpu.Upload(0, bytes, 4);
        words[0] = Quad;
        words[1] = Width;
        words[2] = 256;
        words[3] = QuadScale;
        gpu.Upload(53, bytes, 4);
        var input = new float[Stride];
        // Distinct row orders make swapped tiles visible at each prefill boundary.
        var extra = (int[])meta.Clone();
        for (int start = 0; start < PrefillRows; start += 64)
        {
            for (int t = 0; t < 64; t++)
                extra[t * 4] = (t + start / 64 * 17) % 64;
            gpu.Execute([seed with { B = Width * start }], extra,
                start + 64 == PrefillRows ? input : Span<float>.Empty, 0);
        }
        for (int i = 0; i < input.Length; i++)
            input[i] *= (float)halves[2 * Diagonal + i % Width];
        for (int h = 1; h < 512; h *= 2)
            for (int j = 0; j < input.Length; j += 2 * h)
                for (int i = j; i < j + h; i++)
                    (input[i], input[i + h]) = (input[i] + input[i + h], input[i] - input[i + h]);

        double worst = 0;
        foreach (var (weights, channels) in new[] { (ternary, Channels), (quad, 256), (quad, Channels) })
        {
            bool trits = weights == ternary;
            int layer = trits || channels == 256 ? 0 : 53;
            int maxRows = layer == 53 ? 64 : PrefillRows;
            var expected = new double[maxRows * channels];
            for (int j = 0; j < expected.Length; j++)
            {
                double sum = 0;
                for (int k = 0; k < Width; k++)
                    sum += (double)input[j / channels * Width + k] * weights[j % channels * Width + k];
                expected[j] = sum / Math.Sqrt(512);
            }
            // Include the first row of each new CUDA K/V split count above 160.
            foreach (int rows in new[]
            {
                1, 2, 3, 4, 7, 8, 9, 11, 12, 15, 16, 17, 24, 32, 33, 64, 65, 97, 128, 159, 160,
                161, 165, 192, 193, 225, 256, 257, 289, 321, 353, 383, 384, 385, 417, 449, 512
            })
            {
                if (rows > maxRows)
                    continue;
                int src = channels == 256 ? 3 * Stride : Stride;
                Command rotate = channels == 256
                    ? new(0, 0, 52, rows, 0, Stride, Width, Diagonal, Diagonal, Diagonal, ValueDiagonal, Stride, 4)
                    : new(0, layer, 13, rows, 0, src, Width, Diagonal, G: trits ? Gain : 0);
                int outputs = trits ? Outputs : channels;
                // Select the 64-row CUDA kernel on both full and partial
                // tiles. Its first 128 channels use the same packed codes.
                if (backend == Backend.Cuda && trits && rows >= 384)
                    outputs = Channels;
                Command multiply = new(2, layer, outputs, rows, src, Output, Width, outputs,
                    trits ? Packed : Quad, trits ? Scale : QuadScale, trits ? Gain : 0, trits ? RowScale : 0, rows);
                var actual = new float[outputs * rows];
                gpu.Execute([rotate, multiply], meta, actual, Output);
                if (channels == 256)
                {
                    var value = multiply with
                    {
                        A = 4 * Stride,
                        B = Output + actual.Length,
                        E = SecondQuad,
                        F = ValueScale
                    };
                    var pair = new float[2 * actual.Length];
                    gpu.Execute([rotate, multiply, value], meta, pair, Output);
                    if (!actual.AsSpan().SequenceEqual(pair.AsSpan(0, actual.Length)))
                        throw new Exception($"Paired K differs from standalone K at {rows} rows");
                    CheckProjection(pair.AsSpan(actual.Length), -0.25);
                    if (rows >= 3 && gpu.AttentionTile() != 0)
                    {
                        Command cacheRotate = new(0, 0, 26, rows, 0, Stride, Width, Diagonal, ValueDiagonal, 0, 0, Stride, 2);
                        var cache = new float[pair.Length];
                        gpu.Execute([cacheRotate, multiply with { A = Stride }, value with { A = 2 * Stride }], meta, cache, Output);
                        if (!cache.AsSpan().SequenceEqual(pair))
                            throw new Exception($"Cache-only K/V mismatch at {rows} rows");
                    }
                }
                CheckProjection(actual, 1);

                void CheckProjection(ReadOnlySpan<float> result, double factor)
                {
                    double error = 0, norm = 0;
                    for (int j = 0; j < result.Length; j++)
                    {
                        double target = j % outputs < channels ? factor * expected[j / outputs * channels + j % outputs] : 0;
                        error += Math.Pow(result[j] - target, 2);
                        norm += target * target;
                    }
                    double relative = Math.Sqrt(error / norm);
                    if (!(relative < 0.002))
                        throw new Exception($"Projection mismatch for {rows} × {channels}, ternary={trits}, relative L2={relative:G5}");
                    worst = Math.Max(worst, relative);
                }
            }
        }
        Console.WriteLine($"{backend} projections passed. Worst relative L2 {worst:G4}");
    }
}
