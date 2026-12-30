using System.Runtime.InteropServices;

namespace Puli;

internal static class RuntimeAssets
{
    // Portable NuGet builds retain the RID folders. RID-specific publish
    // and source builds put the libraries and their data beside the app.
    internal static string Directory
    {
        get
        {
            string rid = OperatingSystem.IsWindows() ? "win-x64" : "linux-x64";
            string path = Path.Combine(AppContext.BaseDirectory, "runtimes", rid, "native");
            return RuntimeInformation.ProcessArchitecture == Architecture.X64 &&
                (OperatingSystem.IsLinux() || OperatingSystem.IsWindows()) &&
                File.Exists(Path.Combine(path, "dflash.py")) ? path : AppContext.BaseDirectory;
        }
    }
}
