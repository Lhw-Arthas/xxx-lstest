"""Depth targets and full constant blocks in the RX_VK_PROBE diagnostics (gpu/vk/vk_draw.cpp).

probe_image used to take colour targets only, so the depth buffer the #13 effect pass tests against
(0x730627c000, D32_SFLOAT_S8_UINT) could not be read beside the colour layer that flashes. It now copies a
depth target's depth plane as the 32-bit float the format holds (aspect DEPTH only, from
TRANSFER_SRC_OPTIMAL, the layout dump_image copies depth from), and end_pass probes the pass's depth target too.
probe_draw's H rows (RX_VK_PROBE_UBO_HEX) now carry up to 1024 bytes of each constant block: the #13 programs'
blocks are 0x2b0, 0x2d0 and 0x360 bytes, so the 512-byte cap hid their tail constants (the volumetric fog's
color/LUT/layer words 128..169 among them).

RX_VK_PROBE_PASS_PROG names a program whose passes' colour targets are probed past RX_VK_PROBE_SELECT (probe_image's
force argument); the test checks both ways: an unlisted target is skipped without force and copied with it.

RX_VK_PROBE_DRAW_TARGET names a target address; after each draw of a pass that renders into it the pass is ended and
the target probed (kind 'w'), naming the program and draw that changed it.

Compiles and runs the real probe_image cut out of gpu/vk/vk_draw.cpp against stand-ins that record what it copies.

python -I -B tests/test_probe_depth.py [--cxx g++]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

RUN_ALL_ARGS = ["--cxx", "g++"]

ROOT = Path(__file__).resolve().parents[1]


def need(where, text, needles):
    for needle in needles:
        if needle not in text:
            raise SystemExit(where + " no longer has: " + needle)


def check_source(draw):
    end = draw[draw.index("void end_pass(VkCommandBuffer cmd"):]
    end = end[:end.index("if (pass_trace_on())", end.index("probe_image("))]
    need("vk_draw.cpp: end_pass", end, ["if (probe_on()) {",
                                        "getenv(\"RX_VK_PROBE_PASS_PROG\")",
                                        "if (ps.depth && ps.depth_tex) {",
                                        "probe_image(cmd, ps.depth_tex, ps.depth_level, ps.depth_layer, ps.prog, 'p', ps.draws, 0.5f, 0.5f, forced);",
                                        "probe_image(cmd, ps.depth_tex, ps.depth_level, ps.depth_layer, ps.prog, 'p', ps.draws, 0.25f, 0.75f, forced);",
                                        "probe_image(cmd, ps.tex[i], ps.level[i], ps.layer[i], ps.prog, 'p', ps.draws, 0.5f, 0.5f, forced);"])
    head = draw[draw.index("void probe_image(VkCommandBuffer cmd, Texture* tex"):]
    head = head[:head.index("RX_VK_PROBE_MIN")]
    need("vk_draw.cpp: probe_image", head, ["bool force = false", "if (!force && sel && *sel)"])
    probe_draw = draw[draw.index("void probe_draw(const NvnState& s"):]
    probe_draw = probe_draw[:probe_draw.index("void probe_dump_all(")]
    need("vk_draw.cpp: probe_draw", probe_draw, ["std::min<uint64_t>(k, 1024)", "for (uint64_t j = 0; j + 4 <= hk; j += 4)"])
    if "std::min<uint64_t>(k, 512)" in probe_draw:
        raise SystemExit("probe_draw still caps the H words at 512 bytes")
    per_draw = draw[draw.index("RX_VK_PROBE_DRAW_TARGET"):]
    need("vk_draw.cpp: per-draw probe", per_draw[:per_draw.index("\n}\n")],
         ["getenv(\"RX_VK_PROBE_DRAW_TARGET\")", "if (hit && ps.draws <= 32) {", "end_pass(cmd);",
          "probe_image(cmd, hit, hl, hy, p.key, 'w', dn, 0.5f, 0.5f, true);"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    check_source(draw)
    start = draw.index("void probe_image(VkCommandBuffer cmd, Texture* tex")
    # (the function alone: from its signature to the closing brace at column 0)
    end = draw.index("\n}\n", start) + 3
    probe_image = draw[start:end]
    fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>
typedef struct VkCmd* VkCommandBuffer;
typedef struct VkImg* VkImage;
typedef struct VkBuf* VkBuffer;
typedef void* VmaAllocation;
typedef uint32_t VkImageAspectFlags;
typedef int32_t VkImageLayout;
enum { VK_IMAGE_ASPECT_COLOR_BIT = 1, VK_IMAGE_ASPECT_DEPTH_BIT = 2, VK_IMAGE_ASPECT_STENCIL_BIT = 4 };
enum { VK_SAMPLE_COUNT_1_BIT = 1, VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x20 };
enum { VK_IMAGE_LAYOUT_GENERAL = 1000, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL = 1001 };
struct Sub { uint32_t aspectMask, mipLevel, baseArrayLayer, layerCount; };
struct Off { int32_t x, y, z; };
struct Ext { uint32_t width, height, depth; };
struct VkBufferImageCopy { uint64_t bufferOffset; uint32_t bufferRowLength, bufferImageHeight; Sub imageSubresource; Off imageOffset; Ext imageExtent; };
struct Texture { VkImage image; uint32_t aspect; int samples; bool astc, bc; uint32_t width, height, levels, layers, format; uint64_t gpu; };
static std::mutex probe_mu;
static VkBuffer probe_buf = nullptr;
static VmaAllocation probe_mem = nullptr;
static void* probe_map = nullptr;
constexpr uint32_t kProbeFrames = 16, kProbePerFrame = 1536;
struct ProbeEntry { uint64_t prog, gpu; uint32_t fmt, w, h; char kind; int draws; };
static ProbeEntry probe_meta[kProbeFrames][kProbePerFrame];
static uint32_t probe_n[kProbeFrames];
static uint64_t probe_frame[kProbeFrames];
static bool on = true;
static int copies, transitions, barriers, last_layout;
static VkBufferImageCopy last;
bool probe_on() { return on; }
bool probe_lite() { return false; }
uint64_t texture_frame_no() { return 5; }
bool create_buffer(uint64_t, uint32_t, bool, VkBuffer& b, VmaAllocation&, void** map) {
    static char buf[kProbeFrames * kProbePerFrame * 16];
    b = (VkBuffer)1, *map = buf;
    return true;
}
void full_barrier(VkCommandBuffer, const char* = "barrier (other)") { barriers++; }
void texture_transition_layout(VkCommandBuffer, Texture*, VkImageLayout target, bool = false) { transitions++, last_layout = (int)target; }
void vkCmdCopyImageToBuffer(VkCommandBuffer, VkImage, VkImageLayout layout, VkBuffer, uint32_t n, const VkBufferImageCopy* c) {
    copies++, last = *c, (void)n;
    last_layout = (int)layout;
}
''' + probe_image + r'''
static void reset() { copies = transitions = barriers = last_layout = 0; probe_n[5 % kProbeFrames] = 0; probe_frame[5 % kProbeFrames] = 5; }
int main() {
    // round84: RX_VK_PROBE_SELECT is read once (static) on probe_image's first call, so set it here: it lists the
    // colour and depth targets of the tests below by address, not the unlisted 0x7400000000 target of the force test
#ifdef _WIN32
    _putenv_s("RX_VK_PROBE_SELECT", "nope,731a660000,730627c000");
#else
    setenv("RX_VK_PROBE_SELECT", "nope,731a660000,730627c000", 1);
#endif
    reset();
    Texture colour{}; colour.image = (VkImage)1; colour.aspect = VK_IMAGE_ASPECT_COLOR_BIT; colour.samples = 1;
    colour.width = 3840, colour.height = 2160, colour.levels = 1, colour.layers = 1, colour.format = 97, colour.gpu = 0x731a660000ull;
    probe_image((VkCommandBuffer)1, &colour, 0, 0, 0xabcull, 'p', 12);
    assert(copies == 1 && barriers == 2 && transitions == 0);
    assert(last_layout == VK_IMAGE_LAYOUT_GENERAL);
    assert(last.imageSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT);
    assert(last.imageSubresource.mipLevel == 0 && last.imageSubresource.baseArrayLayer == 0 && last.imageSubresource.layerCount == 1);
    assert(last.imageOffset.x == 1920 && last.imageOffset.y == 1080);
    assert(last.imageExtent.width == 1 && last.imageExtent.height == 1);
    assert(last.bufferOffset == (uint64_t)(5 % kProbeFrames) * kProbePerFrame * 16);
    assert(probe_meta[5 % kProbeFrames][0].gpu == 0x731a660000ull && probe_meta[5 % kProbeFrames][0].fmt == 97);
    assert(probe_n[5 % kProbeFrames] == 1);

    // a depth target: the depth plane, copied as the format's 32-bit float, from TRANSFER_SRC_OPTIMAL
    reset();
    Texture depth{}; depth.image = (VkImage)2; depth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT; depth.samples = 1;
    depth.width = 3840, depth.height = 2160, depth.levels = 1, depth.layers = 1, depth.format = 130, depth.gpu = 0x730627c000ull;
    probe_image((VkCommandBuffer)1, &depth, 0, 0, 0xdefull, 'p', 12, 0.25f, 0.75f);
    assert(copies == 1 && barriers == 2 && transitions == 1);
    assert(last_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    assert(last.imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
    assert(last.imageOffset.x == 960 && last.imageOffset.y == 1620);
    assert(last.imageExtent.width == 1 && last.imageExtent.height == 1);
    assert(probe_meta[5 % kProbeFrames][0].gpu == 0x730627c000ull && probe_meta[5 % kProbeFrames][0].fmt == 130);

    // a stencil-only plane, a null texture and a switched-off probe copy nothing
    reset();
    Texture stencil = depth; stencil.aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
    probe_image((VkCommandBuffer)1, &stencil, 0, 0, 1, 'p', 1);
    probe_image((VkCommandBuffer)1, nullptr, 0, 0, 1, 'p', 1);
    on = false;
    probe_image((VkCommandBuffer)1, &depth, 0, 0, 1, 'p', 1);
    on = true;
    assert(copies == 0 && barriers == 0 && probe_n[5 % kProbeFrames] == 0);

    // round84: an unlisted target is kept out without force, and force (the pass's own colour targets named by
    // RX_VK_PROBE_PASS_PROG) lets it through; force does not bypass a null texture or a switched-off probe
    reset();
    Texture other = colour; other.gpu = 0x7400000000ull;
    probe_image((VkCommandBuffer)1, &other, 0, 0, 0xabcull, 'p', 12);
    assert(copies == 0 && probe_n[5 % kProbeFrames] == 0);
    probe_image((VkCommandBuffer)1, &other, 0, 0, 0xabcull, 'p', 12, 0.5f, 0.5f, true);
    assert(copies == 1 && probe_n[5 % kProbeFrames] == 1);
    on = false;
    probe_image((VkCommandBuffer)1, &other, 0, 0, 0xabcull, 'p', 12, 0.5f, 0.5f, true);
    on = true;
    assert(copies == 1);
#ifdef _WIN32
    _putenv_s("RX_VK_PROBE_SELECT", "");
#else
    unsetenv("RX_VK_PROBE_SELECT");
#endif
    return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="probe-depth-", ignore_cleanup_errors=True) as tmp:
        src = Path(tmp) / "probe_depth.cpp"
        exe = Path(tmp) / "probe_depth"
        src.write_text(fixture, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("depth targets and full constant blocks in the probe pass")


if __name__ == "__main__":
    main()
