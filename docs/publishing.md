# Publishing cs_puli

The [publish workflow](../.github/workflows/publish.yml) follows the release process used by [qdrant_edge_cs](https://github.com/electroglyph/qdrant_edge_cs). It builds both backends for Windows x64 and Linux x64 on separate runners. The CLI archives contain .NET and all Puli runtime files. The NuGet package contains the managed library and both sets of native assets. Neither distribution includes model weights, GPU drivers or a Python environment.

## One-time setup

In the `electroglyph` account on nuget.org, create a trusted publishing policy for the GitHub owner `electroglyph`, repository `cs_puli` and workflow file `publish.yml`. Allow the first publication of the new package ID `cs_puli`, then scope the policy to new versions of that package. Only the publish job requests an OIDC token. No stored API key is needed.

## Releases

1. Set the CLI `VersionPrefix` in [Directory.Build.props](../Directory.Build.props) and the NuGet `VersionPrefix` in [Puli.csproj](../src/Puli/Puli.csproj). Increment both patch versions for a fix release.
2. Push or merge to `master`. The workflow builds the CLI archives and packs the library once. On both systems it restores the candidate into an isolated consumer, runs the CPU suite and checks the hashes of the native libraries, 80 shaders and worker in portable and RID-specific output.
3. After both checks pass, the workflow checks the tested version on nuget.org. If it already exists, the workflow skips login and upload. If a previous build failed before publishing, push the fix to `master` with the same version to retry. No tag is required.

Use **Run workflow** to build and test without publishing. Download `nuget`, `puli-win-x64` or `puli-linux-x64` from the run. Unpack the Linux tarball with `tar -xzf puli-linux-x64.tar.gz` to preserve executable permissions. Hosted runners do not run GPU inference. See the [runtime checks](runtime.md#build-from-source) for hardware testing.

## Local checks

For the Linux x64 release build, set `VULKAN_SDK` to the SDK's `x86_64` directory and run `./build.sh --portable` with Docker available. The host compiles shaders and publishes the .NET CLI. Rocky Linux 8 builds the two native libraries against glibc 2.28. Run `python3 tools/package/check-linux.py artifacts/puli` with pyelftools installed to check the engines and tokenizer. The ordinary `./build.sh` uses the host toolchain and glibc.

On Windows, `./build.ps1` links the MSVC runtime statically. Run `./tools/package/check-windows.ps1` to verify the DLL imports before packaging.

Run the [normal build](runtime.md#build-from-source) with both backends enabled. From the repository root in PowerShell 7.3 or newer, use the RID for the current machine.

```powershell
$rid = if ($IsWindows) { 'win-x64' } else { 'linux-x64' }
./tools/package/stage.ps1 $rid
dotnet pack src/Puli -c Release --no-restore -p:LocalPackage=true -o artifacts/packages
./tools/package/test.ps1 $rid
```

The local override permits a single-platform test package. For a release, merge the two workflow native artifacts under `artifacts/runtimes/<rid>/native/` and omit the override. Keep local test packages off the public feed.
