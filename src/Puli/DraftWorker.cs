using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Puli;

// One worker per engine, exclusively owned by its scheduler. Each response
// fences the feature buffer before the next target submission can reuse it.
internal sealed class DraftWorker : IDisposable
{
    private readonly NativeDraft? native;
    private readonly Process process = null!;
    private readonly Stream input = null!, output = null!;
    private readonly nint mapped;
    private readonly int[] packet, answer;
    private int pending, queries;

    internal DraftWorker(EngineOptions options, Forward forward)
    {
        string draft = Path.GetFullPath(options.DraftPath!);
        packet = new int[3 + 5 * options.Slots];
        answer = new int[15 * options.Slots];
        native = forward.OpenDraft(draft);
        if (native != null)
            return;
        bool ipc = options.Backend == Backend.Cuda;
        string local = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".venv/bin/python");
        string python = Environment.GetEnvironmentVariable("PULI_PYTHON") ?? (File.Exists(local) ? local : "python3");
        var info = new ProcessStartInfo(python)
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            ArgumentList = {
                "-B", Path.Combine(AppContext.BaseDirectory, "dflash.py"), Path.GetFullPath(options.ModelPath),
                draft, (options.Slots + (options.PrefixCache ? 1 : 0)).ToString(), options.BatchTokens.ToString(),
                ipc ? options.DeviceIndex.ToString() : Environment.GetEnvironmentVariable("PULI_DRAFT_DEVICE") ?? "auto",
                ipc ? "1" : "0", Math.Min(options.ProposalLimit, options.HeadRows - 1).ToString()
            }
        };
        var handle = forward.DraftBuffer();

        process = Process.Start(info) ?? throw new InvalidOperationException("Cannot start DFlash worker");
        input = process.StandardInput.BaseStream;
        output = process.StandardOutput.BaseStream;
        try
        {
            if (ipc)
                input.Write(handle);
            else
                mapped = (nint)BitConverter.ToInt64(handle);
            // Older workers return IDs for every slot, which can desynchronize
            // the pipe on mixed history/query batches. Check before scheduling.
            if (output.ReadByte() != '2')
                throw new IOException("DFlash worker startup failed or incompatible dflash.py. Check the packaged worker, Python dependencies, checkpoint and GPU memory.");
        }
        catch { Dispose(); throw; }
    }

    private void Ready()
    {
        if (output.ReadByte() != 'R')
            throw new IOException("DFlash worker failed. Check Python dependencies, checkpoint and GPU memory.");
    }

    internal void RestorePrefixes(int snapshot, ReadOnlySpan<int> slots)
    {
        if (native != null)
            native.RestorePrefixes(slots);
        else
            for (int i = 0; i < slots.Length; i += 4)
                CopyPrefix(snapshot, slots[i + 2], slots[i]);
    }

    internal void CopyPrefix(int from, int to, int length)
    {
        if (native != null)
        {
            native.CopyPrefix(from, to, length);
            return;
        }
        ReadOnlySpan<int> header = [-1, from, to, length];
        input.Write(MemoryMarshal.AsBytes(header));
    }

    internal void Add(int slot, int position, int firstRow, int count, int anchor = -1)
    {
        // Binary request record consumed by dflash.py. firstRow points into
        // this submission, while position addresses the per-slot KV ring.
        // Keep query records first. A negative anchor only updates history.
        // Move the first history-only record into the new space if needed.
        int end = 3 + pending++ * 5;
        int offset = anchor < 0 ? end : 3 + queries++ * 5;
        if (offset != end)
            packet.AsSpan(offset, 5).CopyTo(packet.AsSpan(end));
        packet[offset] = slot;
        packet[offset + 1] = position;
        packet[offset + 2] = firstRow;
        packet[offset + 3] = count;
        packet[offset + 4] = anchor;
    }

    internal DraftTree? Tree => native?.Tree;
    internal unsafe void Run(int rows, int count, Span<int> proposals, int stride, int path = 0)
    {
        if (pending == 0)
            return;
        packet[0] = rows;
        packet[1] = pending;
        packet[2] = count;
        var ids = answer.AsSpan(0, queries * count);
        if (native != null)
            native.Run(rows, packet.AsSpan(3, pending * 5), count, ids, path);
        else
        {
            input.Write(MemoryMarshal.AsBytes(packet.AsSpan(0, 3 + pending * 5)));
            if (mapped != 0)
                input.Write(new ReadOnlySpan<byte>((void*)mapped, 5 * rows * 6656 * sizeof(float)));
            if (count == 0)
                Ready();
            else
                output.ReadExactly(MemoryMarshal.AsBytes(ids));
        }
        if (count > 0)
        {
            foreach (int token in ids)
                if ((uint)token >= 202048)
                    throw new InvalidDataException("Invalid DFlash proposal");
            for (int i = 0; i < queries; i++)
                ids.Slice(i * count, count).CopyTo(proposals.Slice(packet[3 + i * 5] * stride, count));
        }
        pending = queries = 0;
    }

    public void Dispose()
    {
        if (native != null)
            return;
        input.Dispose();
        if (!process.WaitForExit(5000))
        {
            process.Kill();
            process.WaitForExit();
        }
        output.Dispose();
        process.Dispose();
    }
}
