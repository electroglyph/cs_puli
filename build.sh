#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == --portable ]]; then
  # Run the SDK's shader compiler on the host, independent of the target libc.
  cmake -S . -B artifacts/shaders -DPULI_CUDA=OFF -DPULI_VULKAN=ON \
    -DVulkan_INCLUDE_DIR="$VULKAN_SDK/include" -DVulkan_GLSLC_EXECUTABLE="$VULKAN_SDK/bin/glslc"
  cmake --build artifacts/shaders --target puli_shaders --parallel
  docker build -t puli-native-el8 -f tools/package/rocky8.Dockerfile tools/package
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/src" -w /src \
    -v "$VULKAN_SDK/include:/sdk/include:ro" puli-native-el8
else
  cmake -S . -B artifacts/build -DCMAKE_BUILD_TYPE=Release "$@"
  cmake --build artifacts/build --config Release --parallel
fi
dotnet restore Puli.slnx --locked-mode
dotnet build Puli.slnx --configuration Release --no-restore
dotnet tests/Puli.Tests/bin/Release/net11.0/Puli.Tests.dll
dotnet publish src/Puli.Cli -c Release -r linux-x64 --self-contained true \
  -p:NuGetLockFilePath=obj/publish.lock.json -o artifacts/puli
