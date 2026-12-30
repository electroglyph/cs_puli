"""Verify the Linux native dependencies of the published CLI before staging."""
import sys
from pathlib import Path

from elftools.elf.elffile import ELFFile


def check(path):
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        needed = {tag.needed for tag in elf.get_section_by_name(".dynamic").iter_tags("DT_NEEDED")}
        versions = elf.get_section_by_name(".gnu.version_r")
        glibc = max(
            tuple(map(int, symbol.name.removeprefix("GLIBC_").split(".")))
            for _, symbols in versions.iter_versions()
            for symbol in symbols
            if symbol.name.startswith("GLIBC_")
        )
    print(f"{path.name}: glibc {'.'.join(map(str, glibc))}, {sorted(needed)}")
    if glibc > (2, 28):
        raise SystemExit(f"{path.name} requires glibc newer than 2.28")
    if path.name.startswith("libpuli_") and any(
        lib.startswith(("libstdc++.", "libgcc_s.", "libcudart.")) for lib in needed
    ):
        raise SystemExit(f"{path.name} requires a shared compiler or CUDA runtime")


if __name__ == "__main__":
    for name in ("libpuli_cuda.so", "libpuli_vulkan.so", "libgigatoken_cabi.so"):
        check(Path(sys.argv[1]) / name)
