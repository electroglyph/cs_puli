FROM rockylinux:8

# Rocky 8 supplies glibc 2.28, GCC 8 and the matching static C++ archives.
RUN curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo \
      -o /etc/yum.repos.d/cuda.repo && \
    dnf -y --enablerepo=powertools install \
      gcc-c++ libstdc++-static make cmake vulkan-loader-devel \
      cuda-nvcc-13-1 cuda-cudart-devel-13-1 && \
    dnf clean all

ENV PATH="/usr/local/cuda-13.1/bin:${PATH}"
CMD cmake -S . -B artifacts/native-el8 -DCMAKE_BUILD_TYPE=Release \
      -DPULI_BUILD_SHADERS=OFF -DVulkan_INCLUDE_DIR=/sdk/include && \
    cmake --build artifacts/native-el8 --parallel && \
    /usr/libexec/platform-python -c 'import ctypes, sys; \
libs = [ctypes.CDLL(path) for path in sys.argv[1:]]; \
sys.exit(0 if all(lib.puli_abi() == 8 for lib in libs) else "Unexpected Puli ABI")' \
      artifacts/native/libpuli_cuda.so artifacts/native/libpuli_vulkan.so
