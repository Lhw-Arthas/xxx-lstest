"""A self-sampled colour attachment must take the FeedbackSnap copy by default.

gpu/vk/vk_draw.cpp feedback_snapshot_view short-circuited to the zero-copy hardware
feedback loop for opaque self-samples (`hw_feedback && !blended`). XC3's opaque feedback
passes (programs bfdddc0caceaa503, d1bde4d468f52277, aab089fbfefab2de, f1773cb25d22f3a2,
colour targets #4, #5, #6, #8) therefore read and wrote one image, cutting sharp
rectangles and grid lines at the tile boundaries. The gate now takes the snapshot for
every self-sampled colour target unless RX_VK_FEEDBACK_INPLACE=1 is set (the old
zero-copy path).

Cuts the gating statements from vk_draw.cpp and compiles them with stand-ins; the test
runs the binary twice, with the switch unset and with RX_VK_FEEDBACK_INPLACE=1, and
checks both ways plus the blended case (always a snapshot).

How: python -I -B tests/test_feedback_inplace.py --cxx <clang++>
"""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "static const bool feedback_inplace = env_on(\"RX_VK_FEEDBACK_INPLACE\");"
END = "if (vt != VK_IMAGE_VIEW_TYPE_2D || att->type != VK_IMAGE_TYPE_2D"

HARNESS = r'''
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using VkImageView = uint64_t;
constexpr VkImageView VK_NULL_HANDLE = 0;
constexpr uint32_t VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT = 0x40000000u;
static bool env_on(const char* n) {
    const char* e = std::getenv(n);
    return e && *e && std::strcmp(e, "0") != 0;
}
static void logf(const char*, ...) {}
struct Texture { uint32_t id, width, height; int format; uint32_t usage; };
struct Dev { bool attachment_feedback_loop; } dev;
static Texture g_att{5, 3840, 2160, 37, VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT};
static uint32_t fb_mask = 0;
static uint32_t fb_blend_mask() { return fb_mask; }
static uint64_t fb_prog() { return 0xbfdddc0caceaa503ull; }
// 99 stands for the snapshot view the rest of feedback_snapshot_view returns.
static VkImageView gate(bool hw_ok, bool blended_in) {
    Texture* att = &g_att;
    Texture* t = &g_att;
    const int ti = 0;
    dev.attachment_feedback_loop = hw_ok;
    fb_mask = blended_in ? 1u : 0u;
    (void)t; (void)ti;
    REPLACE_ME
    return 99;
}
int main() {
    const bool inplace = env_on("RX_VK_FEEDBACK_INPLACE");
    // Opaque self-sample on a device with the feedback loop: snapshot by default, in place only with the switch.
    VkImageView opaque = gate(true, false);
    if (inplace) {
        if (opaque != VK_NULL_HANDLE) { std::puts("FAIL: RX_VK_FEEDBACK_INPLACE=1 did not keep the zero-copy path"); return 1; }
    } else {
        if (opaque != 99) { std::puts("FAIL: opaque self-sample did not take the FeedbackSnap copy"); return 1; }
    }
    if (gate(true, true) != 99) { std::puts("FAIL: blended self-sample lost its snapshot"); return 1; }
    if (gate(false, false) != 99) { std::puts("FAIL: self-sample without the hardware loop lost its snapshot"); return 1; }
    std::printf("PASS: feedback gate (%s)\n", inplace ? "RX_VK_FEEDBACK_INPLACE=1" : "default");
    return 0;
}
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cxx", default="clang++")
    args = ap.parse_args()
    cxx = shutil.which(args.cxx)
    if not cxx:
        raise SystemExit("C++ compiler not found: " + args.cxx)
    src = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    start = src.find(START)
    end = src.find(END, start)
    if start < 0 or end < 0:
        raise SystemExit("feedback gate statements changed; update this test from vk_draw.cpp")
    cut = src[start:end].strip()
    if "return VK_NULL_HANDLE;" not in cut:
        raise SystemExit("FAIL: the cut feedback gate has no in-place return")
    cpp = HARNESS.replace("REPLACE_ME", cut)
    with tempfile.TemporaryDirectory(prefix="longshot-feedback-inplace-") as td:
        path = Path(td) / "t.cpp"
        exe = Path(td) / ("t.exe" if os.name == "nt" else "t")
        path.write_text(cpp, encoding="utf-8")
        r = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", str(path), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stdout + r.stderr)
            raise SystemExit("FAIL: fixture compile failed")
        for env_inplace in (None, "1"):
            env = dict(os.environ)
            if env_inplace is None:
                env.pop("RX_VK_FEEDBACK_INPLACE", None)
            else:
                env["RX_VK_FEEDBACK_INPLACE"] = env_inplace
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
            print(r.stdout + r.stderr, end="")
            if r.returncode:
                raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
