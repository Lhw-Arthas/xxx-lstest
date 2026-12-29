"""BC7 block-linear layout seam test (gpu/vk/vk_texture.cpp bc7_seam_score, texture_decode_bc7.h).

host/nvn_layout.c forces single-level BC1/BC7 textures without a packaged layout to tileH=2 for the upgrade pack's UI
atlases, but base-game pre-tiled BC textures follow the automatic height*1.5 rule: a 64x64 BC7 sprite's automatic
height is 0. choose_bc1_decode_tile_h now compares the decoded block seams of tileH 2 and the automatic height for BC7
as well as BC1. This check cuts bc7_seam_score out of the real vk_texture.cpp, decodes real BC7 mode-6 blocks through
texture_decode.cpp's decoder, and shows the seam score picks the layout the data was actually swizzled with.

python -I -B tests/test_texture_bc7_layout.py [--cxx clang++]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from srccut import block

RUN_ALL_ARGS = ["--cxx", "g++"]

HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>
#include "texture_decode_bc7.h"
#include "texdecode/texdecode.h"
namespace texdecode = mkwvk::texdecode;

@SEAM@

struct Writer {
    uint8_t b[16]{};
    uint32_t at = 0;
    void put(uint32_t v, uint32_t n) {
        for (uint32_t i = 0; i < n; i++, at++)
            if (v >> i & 1) b[at >> 3] |= (uint8_t)(1u << (at & 7));
    }
};

// A BC7 mode-6 block of one even RGBA colour (both endpoints the same, shared p-bit 0, all indices 0)
static void solid_block(uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t out[16]) {
    Writer w;
    w.put(1u << 6, 7);
    const uint8_t ch[4] = {r, g, b, a};
    for (int c = 0; c < 4; c++)
        for (int i = 0; i < 2; i++) w.put(ch[c] >> 1, 7);
    w.put(0, 1);
    w.put(0, 1);
    w.put(0, 3);
    for (int i = 1; i < 16; i++) w.put(0, 4);
    for (int i = 0; i < 16; i++) out[i] = w.b[i];
}

int main() {
    const uint32_t tw = 16, th = 16;   // 64x64 BC7
    std::vector<uint8_t> lin((size_t)tw * th * 16);
    for (uint32_t by = 0; by < th; by++)
        for (uint32_t bx = 0; bx < tw; bx++)
            solid_block((uint8_t)(bx * 16), (uint8_t)(by * 16), 128, 254,
                        &lin[((size_t)by * tw + bx) * 16]);
    // Host layout (tileH 2): the game's storage is big enough for it (8192 bytes)
    std::vector<uint8_t> raw_host(8192, 0);
    if (!texdecode::swizzle(std::span<uint8_t>(raw_host.data(), raw_host.size()), lin, 16, tw, th, 1, 2, 0))
        { std::puts("swizzle tileH 2 failed"); return 1; }
    // Automatic layout (tileH 0): 4096 bytes of data in the host-sized storage, the rest untouched
    std::vector<uint8_t> raw_auto(8192, 0);
    if (!texdecode::swizzle(std::span<uint8_t>(raw_auto.data(), raw_auto.size()), lin, 16, tw, th, 1, 0, 0))
        { std::puts("swizzle tileH 0 failed"); return 1; }

    const std::span<const uint8_t> host_span(raw_host.data(), raw_host.size());
    const std::span<const uint8_t> auto_span(raw_auto.data(), raw_auto.size());
    const uint64_t h2_host = bc7_seam_score(host_span, tw, th, 2), h0_host = bc7_seam_score(host_span, tw, th, 0);
    const uint64_t h2_auto = bc7_seam_score(auto_span, tw, th, 2), h0_auto = bc7_seam_score(auto_span, tw, th, 0);
    std::printf("host-swizzled: tileH2 %llu tileH0 %llu\n", (unsigned long long)h2_host, (unsigned long long)h0_host);
    std::printf("auto-swizzled: tileH2 %llu tileH0 %llu\n", (unsigned long long)h2_auto, (unsigned long long)h0_auto);
    if (!(h0_auto * 100 < h2_auto * 98)) { std::puts("FAIL: auto data did not prefer tileH 0"); return 1; }
    if (h0_host * 100 < h2_host * 98) { std::puts("FAIL: tileH 2 data preferred tileH 0"); return 1; }
    // The reference solid block must decode to its colour: the seam score is reading real BC7 texels
    uint8_t px[64];
    mkwvk::bc7_block_rgba(&lin[0], px);
    if (px[0] != 0 || px[1] != 0 || px[2] != 128 || px[3] != 254) { std::puts("FAIL: BC7 solid block decode"); return 1; }
    std::puts("bc7 seam layout test passes");
    return 0;
}
"""


def check_source():
    tex = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    dec = (ROOT / "gpu/vk/texture_decode.cpp").read_text(encoding="utf-8")
    hdr = (ROOT / "gpu/vk/texture_decode_bc7.h").read_text(encoding="utf-8")
    for needle in ('#include "texture_decode_bc7.h"', "uint64_t bc7_seam_score(", "NVN_FORMAT_BPTC_UNORM",
                   "NVN_FORMAT_BPTC_UNORM_SRGB", "const uint64_t s_host = bc7 ? bc7_seam_score(",
                   "const uint64_t s_auto = bc7 ? bc7_seam_score("):
        if needle not in tex:
            raise SystemExit("vk_texture.cpp no longer has: " + needle)
    choose = block(tex, "void choose_bc1_decode_tile_h(Texture& tex)")
    for needle in ("const bool bc7 = tex.d.format == NVN_FORMAT_BPTC_UNORM || tex.d.format == NVN_FORMAT_BPTC_UNORM_SRGB",
                   "const uint32_t bpb = bc1 ? 8 : bc7 ? 16 : 0",
                   "tex.bpb != bpb"):
        if needle not in choose:
            raise SystemExit("choose_bc1_decode_tile_h no longer has: " + needle)
    if "void bc7_block_rgba(const uint8_t block[16], uint8_t out[64])" not in dec:
        raise SystemExit("texture_decode.cpp no longer defines bc7_block_rgba")
    if "void bc7_block_rgba(const uint8_t block[16], uint8_t out[64]);" not in hdr:
        raise SystemExit("texture_decode_bc7.h no longer declares bc7_block_rgba")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    tex = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    seam = block(tex, "uint64_t bc7_seam_score(std::span<const uint8_t> raw, uint32_t tw, uint32_t th, unsigned tile_h)")
    with tempfile.TemporaryDirectory(prefix="bc7-layout-", ignore_cleanup_errors=True) as tmp:
        src = Path(tmp) / "main.cpp"
        exe = Path(tmp) / "bc7-layout"
        src.write_text(HARNESS.replace("@SEAM@", seam), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "gpu/vk"),
                        str(src), str(ROOT / "gpu/vk/texdecode/block_linear.cpp"),
                        str(ROOT / "gpu/vk/texdecode/astc.cpp"),
                        str(ROOT / "gpu/vk/texture_decode.cpp"), "-o", str(exe)],
                       check=True, timeout=180)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("BC7 layout seam test passes")


if __name__ == "__main__":
    main()
