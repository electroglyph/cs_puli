param([Parameter(Mandatory)][ValidateSet('linux-x64','win-x64')][string]$Rid)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Resolve-Path "$PSScriptRoot/../.."
$version = ([xml](Get-Content "$root/src/Puli/Puli.csproj" -Raw)).Project.PropertyGroup.VersionPrefix
$feed = "$root/artifacts/packages"
$package = Get-Item "$feed/cs_puli.$version.nupkg"
# Build the existing tests as an external consumer, outside the repository's
# Directory.Build.props so source-build DLLs cannot mask missing NuGet assets.
$consumer = New-Item -ItemType Directory -Path ([IO.Path]::Combine([IO.Path]::GetTempPath(), "puli-$([guid]::NewGuid())"))
Copy-Item "$root/tests/Puli.Tests/*.cs","$root/tests/Puli.Tests/reference.json","$root/global.json" $consumer
@"
<configuration>
  <packageSources>
    <clear />
    <add key="candidate" value="$([Security.SecurityElement]::Escape($feed))" />
    <add key="nuget" value="https://api.nuget.org/v3/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="candidate"><package pattern="cs_puli" /></packageSource>
    <packageSource key="nuget"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
"@ | Set-Content "$consumer/NuGet.Config"
@"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <RuntimeIdentifiers>$Rid</RuntimeIdentifiers>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="cs_puli" Version="[$version]" />
    <None Update="reference.json" CopyToOutputDirectory="PreserveNewest" />
  </ItemGroup>
</Project>
"@ | Set-Content "$consumer/Puli.Tests.csproj"
Push-Location $consumer
try {
    # Extract the exact candidate to a private package cache for this run.
    dotnet restore --packages "$consumer-cache"
    dotnet build -c Release --no-restore
    dotnet bin/Release/net11.0/Puli.Tests.dll
    dotnet publish -c Release -r $Rid --self-contained false --no-restore -o flat
    $assets = Get-ChildItem "$root/artifacts/runtimes/$Rid/native" -File
    if ($assets.Count -ne 83) { throw "Incomplete staging directory for $Rid" }
    foreach ($dir in "bin/Release/net11.0/runtimes/$Rid/native", 'flat') {
        foreach ($asset in $assets) {
            if ((Get-FileHash "$dir/$($asset.Name)").Hash -ne (Get-FileHash $asset).Hash) {
                throw "Package asset mismatch in $dir for $asset"
            }
        }
    }
    Write-Host "Tested $($package.Name) in $consumer"
} finally {
    Pop-Location
}
