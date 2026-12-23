"""The texture-descriptor memo MISS path must substitute a feedback snapshot on a self-read.

Cuts the descriptor construction statements from gpu/vk/vk_draw.cpp, compiles them against
small stand-ins, and checks both feedback and ordinary descriptor binding. Run with
  python -I tests/test_feedback_memo_miss.py --cxx <clang++>
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
START = "const VkImageView snap_view = raw_view && tex && !d.is_depth"
END = "const VkSampler samp = sampler_for("

HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <vector>
using VkImageView = uint64_t;
using VkSampler = uint64_t;
enum VkImageLayout { VK_IMAGE_LAYOUT_GENERAL = 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL = 2 };
constexpr VkImageView VK_NULL_HANDLE = 0;
struct Texture { bool depth = false; uint32_t levels = 1; };
struct Descriptor { bool is_depth = false; };
static Descriptor d{};
static int st_dummy_textures = 0;
static bool feedback = false;
static VkImageView dummy_view = 7, raw_view = 11;
static Texture texture{};
static Texture* tex = &texture;
static uint32_t handle = 1;
static bool is_depth_texture(Texture* t) { return t && t->depth; }
VkImageView feedback_snapshot_view(Texture* t, int) { return feedback && t ? 99 : 0; }
static constexpr int vt = 0;
static VkImageView memo_miss_view() {
    // Real descriptor memo MISS view-selection statements cut from vk_draw.cpp follow.
    REPLACE_ME
    return view;
}
int main() {
    feedback = true;
    if (memo_miss_view() != 99) {
        std::printf("FAIL: memo MISS self-feedback bound raw view\\n"); return 1;
    }
    feedback = false;
    if (memo_miss_view() != 11) {
        std::printf("FAIL: ordinary memo MISS changed view\\n"); return 1;
    }
    std::puts("PASS: memo MISS uses snapshot only for feedback");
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
        raise SystemExit("memo MISS descriptor statements changed; update this test from vk_draw.cpp")
    cut = src[start:end].strip()
    # The surrounding production scope defines these values; preserve its statements verbatim.
    cpp = HARNESS.replace("REPLACE_ME", cut)
    with tempfile.TemporaryDirectory(prefix="longshot-feedback-memo-miss-") as td:
        path = Path(td) / "test.cpp"
        exe = Path(td) / "test.exe"
        path.write_text(cpp, encoding="utf-8")
        r = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", str(path), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stdout + r.stderr)
            raise SystemExit("fixture compile failed")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(r.stdout + r.stderr)
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
