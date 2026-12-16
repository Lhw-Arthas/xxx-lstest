"""A 3D sampled-image view must not be silently changed to a 2D view.

Cuts the real 3D-view branch from gpu/vk/vk_texture.cpp and checks the
image/view dimensionality contract without a game or Vulkan device.

python -I -B tests/test_3d_view_rejects_2d_image.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r'''#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
enum { VK_IMAGE_TYPE_2D = 1, VK_IMAGE_TYPE_3D = 2 };
enum { VK_IMAGE_VIEW_TYPE_2D = 1, VK_IMAGE_VIEW_TYPE_3D = 2 };
enum { VK_NULL_HANDLE = 0 };
enum class ViewUse { Sample, Attachment, Storage };
struct Texture { int type; uint32_t depth; };
int resolve(Texture* tex, int requested, ViewUse use, uint32_t& layer0, uint32_t& nlayers) {
    (void)use;
    int type = requested;
    switch (type) {
@BRANCH@
    default: break;
    }
    return type;
}
int main() {
    uint32_t layer = 7, layers = 4;
    Texture two_d{VK_IMAGE_TYPE_2D, 1};
    CHECK(resolve(&two_d, VK_IMAGE_VIEW_TYPE_3D, ViewUse::Sample, layer, layers) == VK_NULL_HANDLE);
    CHECK(layer == 7 && layers == 4);
    Texture three_d{VK_IMAGE_TYPE_3D, 8};
    layer = 7; layers = 4;
    CHECK(resolve(&three_d, VK_IMAGE_VIEW_TYPE_3D, ViewUse::Sample, layer, layers) == VK_IMAGE_VIEW_TYPE_3D);
    CHECK(layer == 0 && layers == 1);
    std::puts("PASS: a 3D shader view is never rebound to a 2D image view");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    source = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    switch = source.index("    switch (type) {", source.index("VkImageView texture_view("))
    begin = source.index("    case VK_IMAGE_VIEW_TYPE_3D:", switch)
    end = source.index("    case VK_IMAGE_VIEW_TYPE_CUBE:", begin)
    branch = source[begin:end]
    with tempfile.TemporaryDirectory(prefix="3d-view-dimension-") as tmp:
        folder = Path(tmp)
        cpp, exe = folder / "fixture.cpp", folder / "fixture.exe"
        cpp.write_text(FIXTURE.replace("@BRANCH@", branch), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
