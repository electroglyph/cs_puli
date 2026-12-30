param([string]$Directory = "$PSScriptRoot/../../artifacts/puli")
$ErrorActionPreference = 'Stop'
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$dumpbin = Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" | Sort-Object FullName -Descending | Select-Object -First 1
foreach ($name in 'puli_cuda.dll', 'puli_vulkan.dll', 'gigatoken_cabi.dll') {
    $deps = & $dumpbin.FullName /dependents "$Directory/$name"
    if ($LASTEXITCODE) { throw "Cannot inspect $name" }
    $unexpected = $deps -match '^\s+(VCRUNTIME|MSVCP|api-ms-win-crt|ucrtbase|cudart).*\.dll'
    if ($unexpected) { throw "$name imports shared runtime libraries $unexpected" }
    Write-Host "$name passed runtime checks"
}
