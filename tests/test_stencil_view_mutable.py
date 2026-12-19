"""The stencil view of a combined depth-stencil image needs MUTABLE_FORMAT.

XC3 creates combined depth-stencil render targets that are sampled through
stencil-aspect views.  Combined depth-stencil images keep
VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT (as the reference renderer's base_flags
does), which Vulkan requires for any view whose format differs from the
image's (e.g. VK_FORMAT_S8_UINT).

This cuts the production depth-image flag branch of gpu/vk/vk_texture.cpp and
runs it over depth-only and depth-stencil formats.  No GPU or game.

Run: python -I -B tests/test_stencil_view_mutable.py [--cxx clang++]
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
    anchor = source.index("VkImageCreateFlags flags = 0;")
    # The image creation block with the depth branch (the first flags = 0 is the texture image creation).
    start = source.index("    if (depth) {", anchor)
    branch = block(source, start)
    fixture = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
enum { VK_IMAGE_USAGE_TRANSFER_SRC_BIT = 1, VK_IMAGE_USAGE_TRANSFER_DST_BIT = 2,
       VK_IMAGE_USAGE_SAMPLED_BIT = 4, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 8,
       VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT = 16 };
enum { VK_FORMAT_D16_UNORM = 1, VK_FORMAT_D32_SFLOAT = 2,
       VK_FORMAT_D24_UNORM_S8_UINT = 3, VK_FORMAT_D32_SFLOAT_S8_UINT = 4 };
using VkImageCreateFlags = uint32_t;
struct X { VkImageCreateFlags usage = 0; int format = 0; };
static bool has_stencil(int f) { return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT; }
static unsigned run(int format) {
    X x; x.format = format;
    VkImageCreateFlags flags = 0;
    bool depth = true;
    (void)depth;
@BRANCH@
    CHECK(x.usage == VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    return flags;
}
int main() {
    CHECK(run(VK_FORMAT_D16_UNORM) == 0);
    CHECK(run(VK_FORMAT_D32_SFLOAT) == 0);
    CHECK(run(VK_FORMAT_D24_UNORM_S8_UINT) == VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    CHECK(run(VK_FORMAT_D32_SFLOAT_S8_UINT) == VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    std::puts("PASS: combined depth-stencil images are created MUTABLE_FORMAT for their stencil views");
}
'''
    fixture = fixture.replace("@BRANCH@", branch)
    with tempfile.TemporaryDirectory(prefix="stencil-view-mutable-") as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test.exe"
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([a.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
