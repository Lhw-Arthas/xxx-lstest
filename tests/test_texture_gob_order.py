"""The XC3 GPU-texture write-back uses the same legacy GOB order as upload.

`bbb9a0d` made XC3 uploads explicitly use the Switch 1/Tegra X1 order, but the
write-back call in ``gpu/vk/vk_texture.cpp`` still used texdecode's native-order
default.  That can make a GPU-written compressed texture get scrambled when the
game later uploads it again.  This check reads the real call site and also runs
a Switch-1 swizzle/deswizzle fixture against the real decoder.

Run with the Builder Clang runtime on Windows, for example:
python -I -B tests/test_texture_gob_order.py --cxx <clang++.exe>
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r"""
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>
#include "texdecode/texdecode.h"
using namespace mkwvk::texdecode;
int main() {
    constexpr uint32_t bpb = 8, width = 128, height = 40, depth = 1, tile_h = 2, tile_d = 0;
    std::vector<uint8_t> linear(size_t(width) * height * bpb), sw(block_linear_size(bpb, width, height, depth, tile_h, tile_d, true));
    for (size_t i = 0; i < linear.size(); ++i) linear[i] = uint8_t((i * 37u + 11u) ^ (i >> 3));
    std::vector<uint8_t> back(linear.size()), wrong(linear.size());
    if (!swizzle(sw, linear, bpb, width, height, depth, tile_h, tile_d, true) ||
        !deswizzle(back, sw, bpb, width, height, depth, tile_h, tile_d, true) || back != linear)
        return std::puts("FAIL: Switch-1 write-back/upload round trip"), 1;
    if (!deswizzle(wrong, sw, bpb, width, height, depth, tile_h, tile_d, false) || wrong == linear)
        return std::puts("FAIL: native-order control did not distinguish the fixture"), 1;
    std::puts("PASS: XC3 write-back and upload use one legacy GOB order");
}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default="c++")
    a = p.parse_args()
    src = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    # This is the production write-back call, not a copied helper. The explicit
    # argument is required because texdecode defaults to Switch-2 native order.
    if "p.g.tile_d, true))" not in src:
        raise SystemExit("FAIL: flush_finish() still swizzles guest texture bytes in native order")
    # The optional diagnostic comparison must use the same order as the upload.
    if "g.tile_h, g.tile_d, true)" not in src:
        raise SystemExit("FAIL: RX_VK_UNSWIZZLE_CHECK still compares against native order")
    with tempfile.TemporaryDirectory(prefix="texture-gob-order-") as tmp:
        cpp = Path(tmp) / "fixture.cpp"
        exe = Path(tmp) / "fixture.exe"
        cpp.write_text(FIXTURE, encoding="utf-8")
        subprocess.run([a.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "gpu/vk"),
                        str(cpp), str(ROOT / "gpu/vk/texdecode/block_linear.cpp"), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
