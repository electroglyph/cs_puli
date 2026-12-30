using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace Puli;

[StructLayout(LayoutKind.Sequential)]
internal readonly record struct Command(int Op, int Layer, int Groups, int Rows,
    int A = 0, int B = 0, int C = 0, int D = 0, int E = 0, int F = 0, int G = 0, int H = 0, int I = 0);

// Resolve the same narrow C ABI from either independently deployable library.
internal sealed unsafe class Device : SafeHandleZeroOrMinusOneIsInvalid
{
    private readonly nint library;
    private readonly delegate* unmanaged[Cdecl]<nint, void> destroy;
    private readonly delegate* unmanaged[Cdecl]<nint, int, byte*, int, int, nint> upload;
    private readonly delegate* unmanaged[Cdecl]<nint, Command*, int, int*, int, float*, int, int, nint> execute;

    internal Device(EngineOptions options, int workSize, int metaSize, int? partialOffset = null) : base(true)
    {
        string backend = options.Backend switch
        {
            Backend.Cuda => "cuda",
            Backend.Vulkan => "vulkan",
            _ => throw new ArgumentOutOfRangeException(nameof(options))
        };
        string name = OperatingSystem.IsWindows() ? $"puli_{backend}.dll" : $"libpuli_{backend}.so";
        string directory = RuntimeAssets.Directory;
        library = NativeLibrary.Load(Path.Combine(directory, name));
        try
        {
            if (!NativeLibrary.TryGetExport(library, "puli_abi", out nint abi) ||
                ((delegate* unmanaged[Cdecl]<int>)abi)() != 8)
                throw new InvalidOperationException($"Incompatible {name}. Rebuild the native libraries and shaders.");
            destroy = (delegate* unmanaged[Cdecl]<nint, void>)NativeLibrary.GetExport(library, "destroy");
            upload = (delegate* unmanaged[Cdecl]<nint, int, byte*, int, int, nint>)NativeLibrary.GetExport(library, "upload");
            execute = (delegate* unmanaged[Cdecl]<nint, Command*, int, int*, int, float*, int, int, nint>)NativeLibrary.GetExport(library, "execute");
            var create = (delegate* unmanaged[Cdecl]<nint*, int, int, int, int, int, byte*, nint>)NativeLibrary.GetExport(library, "create");
            nint device = 0;
            fixed (byte* path = Encoding.UTF8.GetBytes(directory + "\0"))
            {
                var error = create(&device, options.DeviceIndex, workSize, metaSize, options.BatchTokens,
                    partialOffset ?? workSize / sizeof(float), path);
                SetHandle(device);
                Check(error);
            }
        }
        catch
        {
            if (IsInvalid)
                NativeLibrary.Free(library);
            else
                Dispose();
            throw;
        }
    }
    internal void Upload(int layer, ReadOnlySpan<byte> data, int cacheBytes)
    {
        fixed (byte* ptr = data)
            Check(upload(handle, layer, ptr, data.Length, cacheBytes));
        GC.KeepAlive(this);
    }
    internal long VulkanAvailable()
    {
        var query = (delegate* unmanaged[Cdecl]<nint, long>)NativeLibrary.GetExport(library, "vulkan_available");
        long available = query(handle);
        GC.KeepAlive(this);
        return available;
    }
    internal int DraftTile()
    {
        if (!NativeLibrary.TryGetExport(library, "draft_tile", out nint query))
            return 0;
        var tile = (delegate* unmanaged[Cdecl]<nint, int>)query;
        int result = tile(handle);
        GC.KeepAlive(this);
        return result;
    }
    internal bool SupportsDraftTree()
    {
        bool supported = NativeLibrary.TryGetExport(library, "draft_tree", out nint query) &&
            ((delegate* unmanaged[Cdecl]<nint, int>)query)(handle) != 0;
        GC.KeepAlive(this);
        return supported;
    }
    internal void InitDraft(int bytes)
    {
        var init = (delegate* unmanaged[Cdecl]<nint, int, nint>)NativeLibrary.GetExport(library, "draft_init");
        Check(init(handle, bytes));
        GC.KeepAlive(this);
    }
    internal void RunDraft(ReadOnlySpan<Command> commands, ReadOnlySpan<int> meta, Span<int> ids, int offset)
    {
        var run = (delegate* unmanaged[Cdecl]<nint, Command*, int, int*, int, int*, int, int, nint>)
            NativeLibrary.GetExport(library, "draft_run");
        fixed (Command* c = commands)
        fixed (int* m = meta)
        fixed (int* r = ids)
            Check(run(handle, c, commands.Length, m, meta.Length * 4, r, offset, ids.Length * 4));
        GC.KeepAlive(this);
    }
    internal byte[] DraftBuffer()
    {
        var open = (delegate* unmanaged[Cdecl]<nint, byte*, nint>)NativeLibrary.GetExport(library, "draft_buffer");
        byte[] buffer = new byte[64];
        fixed (byte* ptr = buffer)
            Check(open(handle, ptr));
        GC.KeepAlive(this);
        return buffer;
    }
    internal int AttentionTile()
    {
        var query = (delegate* unmanaged[Cdecl]<nint, int>)NativeLibrary.GetExport(library, "attention_tile");
        int tile = query(handle);
        GC.KeepAlive(this);
        return tile;
    }
    internal void Execute(ReadOnlySpan<Command> commands, ReadOnlySpan<int> meta, Span<float> result, int offset)
    {
        fixed (Command* ptr = commands)
        fixed (int* m = meta)
        fixed (float* r = result)
            Check(execute(handle, ptr, commands.Length, m, meta.Length * 4, r, offset, result.Length * 4));
        GC.KeepAlive(this);
    }
    private static void Check(nint error)
    {
        if (error != 0)
            throw new InvalidOperationException(Marshal.PtrToStringUTF8(error));
    }
    protected override bool ReleaseHandle()
    {
        destroy(handle);
        NativeLibrary.Free(library);
        return true;
    }
}
