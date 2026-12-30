param([Parameter(Mandatory)][ValidateSet('linux-x64','win-x64')][string]$Rid)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot/../.."
$target = "$root/artifacts/runtimes/$Rid/native"
New-Item -ItemType Directory -Force $target | Out-Null
$files = if ($Rid -eq 'win-x64') { 'puli_cuda.dll','puli_vulkan.dll' } else { 'libpuli_cuda.so','libpuli_vulkan.so' }
$files += 'dflash.py'
$files += 0..62 | ForEach-Object { "$_.spv" }
$files += '66.spv'
$files += 18,21,35,36,37,38,40,41,42,48,51,53,61,63,64,65 | ForEach-Object { "rdna$_.spv" }
foreach ($name in $files) {
    $file = Get-Item -LiteralPath "$root/artifacts/puli/$name"
    if (!$file.Length) { throw "Empty asset $name" }
    Copy-Item -LiteralPath $file.FullName -Destination $target
}
