param(
    [switch]$VulkanOnly,
    [switch]$CudaOnly,
    [string]$CudaArchitecture = '80'
)
$ErrorActionPreference = 'Stop'
if ($CudaOnly -and $VulkanOnly) { throw 'Select at least one GPU backend.' }
$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
if (!$cmake) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $cmake = & $vswhere -latest -products * -find 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' |
            Select-Object -First 1
    }
    if (!$cmake) { throw 'Install CMake 3.24+ or Visual Studio C++ CMake tools.' }
}
Push-Location $PSScriptRoot
try {
    & $cmake -S . -B artifacts/build -A x64 "-DPULI_CUDA=$(-not $VulkanOnly)" "-DPULI_VULKAN=$(-not $CudaOnly)" "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitecture"
    if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
    & $cmake --build artifacts/build --config Release --parallel
    if ($LASTEXITCODE) { throw 'Native build failed.' }
    dotnet restore Puli.slnx --locked-mode
    if ($LASTEXITCODE) { throw 'Package restore failed.' }
    dotnet build Puli.slnx --configuration Release --no-restore
    if ($LASTEXITCODE) { throw 'Managed build failed.' }
    dotnet tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll
    if ($LASTEXITCODE) { throw 'CPU tests failed.' }
    dotnet publish src/Puli.Cli -c Release -r win-x64 --self-contained true -p:NuGetLockFilePath=obj/publish.lock.json -o artifacts/puli
    if ($LASTEXITCODE) { throw 'Publish failed.' }
} finally {
    Pop-Location
}
