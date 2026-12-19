"""A sampled stencil-plane view keeps the combined depth-stencil image's format.

XC3's deferred-lighting prepass samples the stencil plane of a
D32_SFLOAT_S8_UINT / D24_UNORM_S8_UINT render target in NVN STENCIL mode through
an integer sampler.  On NVIDIA, a VK_FORMAT_S8_UINT view of a D32S8 image is
misinterpreted as an 8-bit surface over the depth plane (the prepass read the
depth word's high byte, so its depth test passed in one column out of eight and
the scene rendered black with vertical stripes; a compute fetch of that view
even lost the device).  Sampling the stencil aspect of a view that keeps the
image's combined format returns the stencil byte to an integer sampler, as the
reference renderer's tex_sampled_view does.

This cuts the production stencil_plane_view_format function out of
gpu/vk/vk_texture.cpp.  No GPU or game.

Run: python -I -B tests/test_stencil_plane_view.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]


def block(text, start):
    at = text.index("{", start) + 1
    depth = 1
    while depth:
        depth += (text[at] == "{") - (text[at] == "}")
        at += 1
    return text[start:at]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default="clang++")
    a = p.parse_args()
    source = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    start = source.index("VkFormat stencil_plane_view_format(")
    fn = block(source, start)
    fixture = r'''
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
using VkFormat = int;
enum {
    VK_FORMAT_UNDEFINED = 0, VK_FORMAT_D16_UNORM = 124, VK_FORMAT_D32_SFLOAT = 126,
    VK_FORMAT_S8_UINT = 127, VK_FORMAT_D24_UNORM_S8_UINT = 129, VK_FORMAT_D32_SFLOAT_S8_UINT = 130,
};
@FN@
int main() {
    CHECK(stencil_plane_view_format(VK_FORMAT_D32_SFLOAT_S8_UINT) == VK_FORMAT_D32_SFLOAT_S8_UINT);
    CHECK(stencil_plane_view_format(VK_FORMAT_D24_UNORM_S8_UINT) == VK_FORMAT_D24_UNORM_S8_UINT);
    CHECK(stencil_plane_view_format(VK_FORMAT_D16_UNORM) == VK_FORMAT_UNDEFINED);
    CHECK(stencil_plane_view_format(VK_FORMAT_D32_SFLOAT) == VK_FORMAT_UNDEFINED);
    CHECK(stencil_plane_view_format(VK_FORMAT_S8_UINT) == VK_FORMAT_UNDEFINED);
    std::puts("PASS: stencil-plane views keep the combined depth-stencil image format");
}
'''
    fixture = fixture.replace("@FN@", fn)
    with tempfile.TemporaryDirectory(prefix="stencil-plane-view-") as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test.exe"
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([a.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
