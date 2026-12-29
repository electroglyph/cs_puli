#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmake -S . -B artifacts/build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build artifacts/build --config Release --parallel
dotnet restore Puli.slnx --locked-mode
dotnet build Puli.slnx --configuration Release --no-restore
dotnet tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll
dotnet publish src/Puli.Cli -c Release -r linux-x64 --self-contained true \
  -p:NuGetLockFilePath=obj/publish.lock.json -o artifacts/puli
