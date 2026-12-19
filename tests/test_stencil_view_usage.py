"""Depth/stencil image views must inherit the image's usages.

Views of the depth and stencil aspects are created without a
VkImageViewUsageCreateInfo, matching the reference renderer's view_for: on a
combined depth-stencil image they keep the image's own usages.  Colour views
still restrict their usage to the requested subset (e.g. an sRGB view of a
linear image cannot be stored to).

This cuts the production make_view function out of gpu/vk/vk_texture.cpp and
runs it with a stub vkCreateImageView.  No GPU or game.

Run: python -I -B tests/test_stencil_view_usage.py [--cxx clang++]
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
    start = source.index("VkImageView make_view(")
    fn = block(source, start)
    fixture = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
using VkFormat = int;
using VkImageViewType = int;
using VkImageAspectFlags = uint32_t;
using VkImageUsageFlags = uint32_t;
using VkImageView = void*;
using VkImage = void*;
using VkDevice = void*;
using VkResult = int;
using VkDeviceSize = uint64_t;
enum { VK_SUCCESS = 0, VK_ERROR_FORMAT_NOT_SUPPORTED = -1, VK_ERROR_OUT_OF_HOST_MEMORY = -2,
       VK_ERROR_OUT_OF_DEVICE_MEMORY = -3 };
enum { VK_IMAGE_USAGE_SAMPLED_BIT = 1, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 2,
       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT = 4 };
enum { VK_IMAGE_ASPECT_COLOR_BIT = 1, VK_IMAGE_ASPECT_DEPTH_BIT = 2, VK_IMAGE_ASPECT_STENCIL_BIT = 4 };
enum { VK_IMAGE_VIEW_TYPE_2D = 0, VK_IMAGE_VIEW_TYPE_2D_ARRAY = 1 };
enum { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO = 0, VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO = 1 };
struct VkComponentMapping { int r = 0, g = 0, b = 0, a = 0; };
struct VkImageViewSubresourceRange { VkImageAspectFlags aspectMask = 0; uint32_t baseMipLevel = 0, levelCount = 0, baseArrayLayer = 0, layerCount = 0; };
struct VkImageViewCreateInfo {
    int sType = 0; const void* pNext = nullptr; VkImage image = nullptr; VkImageViewType viewType = 0; VkFormat format = 0;
    VkComponentMapping components{}; VkImageViewSubresourceRange subresourceRange{};
};
struct VkImageViewUsageCreateInfo { int sType = 0; const void* pNext = nullptr; VkImageUsageFlags usage = 0; };
static constexpr VkImageView VK_NULL_HANDLE = nullptr;
struct Texture { VkFormat format; VkImageUsageFlags usage; VkImage image; };
struct { VkDevice device; } dev;
static bool is_bc(VkFormat) { return false; }
static VkImageUsageFlags seen_pnext_usage;
static bool seen_pnext;
static VkImageAspectFlags seen_aspect;
static VkResult vkCreateImageView(VkDevice, const VkImageViewCreateInfo* vi, const void*, VkImageView* out) {
    seen_aspect = vi->subresourceRange.aspectMask;
    seen_pnext = vi->pNext != nullptr;
    seen_pnext_usage = 0;
    if (auto* u = static_cast<const VkImageViewUsageCreateInfo*>(vi->pNext)) seen_pnext_usage = u->usage;
    *out = reinterpret_cast<VkImageView>(0x1);
    return VK_SUCCESS;
}
@FN@
int main() {
    Texture t{};
    t.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    t.image = reinterpret_cast<VkImage>(0x2);
    VkComponentMapping id{};
    // The stencil plane of a depth-stencil image: no VkImageViewUsageCreateInfo.
    VkImageView v = make_view(&t, VK_IMAGE_VIEW_TYPE_2D, 4, VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1, id,
                              VK_IMAGE_USAGE_SAMPLED_BIT);
    CHECK(v != nullptr && seen_aspect == VK_IMAGE_ASPECT_STENCIL_BIT && !seen_pnext);
    // The depth plane and an attachment view (both aspects) inherit the image's usages too.
    v = make_view(&t, VK_IMAGE_VIEW_TYPE_2D, 4, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1, id,
                  VK_IMAGE_USAGE_SAMPLED_BIT);
    CHECK(v != nullptr && seen_aspect == VK_IMAGE_ASPECT_DEPTH_BIT && !seen_pnext);
    v = make_view(&t, VK_IMAGE_VIEW_TYPE_2D, 4, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1,
                  id, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    CHECK(v != nullptr && !seen_pnext);
    // A colour view still carries the requested subset of the image's usages.
    Texture c{};
    c.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    c.image = reinterpret_cast<VkImage>(0x3);
    v = make_view(&c, VK_IMAGE_VIEW_TYPE_2D, 3, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, id,
                  VK_IMAGE_USAGE_SAMPLED_BIT);
    CHECK(v != nullptr && seen_aspect == VK_IMAGE_ASPECT_COLOR_BIT && seen_pnext &&
          seen_pnext_usage == VK_IMAGE_USAGE_SAMPLED_BIT);
    std::puts("PASS: depth/stencil image views inherit the image usages; colour views restrict theirs");
}
'''
    fixture = fixture.replace("@FN@", fn)
    with tempfile.TemporaryDirectory(prefix="stencil-view-usage-") as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test.exe"
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([a.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
