"""XC3's DLSS output is composited to the window target before the UI pass.

Cuts the actual window-composite decision from gpu/vk/vk_draw.cpp and checks the
cases the 2560x1440 fixed-resolution path needs: a smaller DLSS output goes to
the larger window target once a frame, while native-resolution targets (source
same size as target), non-window targets, stale DLSS output and repeated draws
in the same frame are left alone.

python -I -B tests/test_xc3_window_composite.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block

FIXTURE = r'''#include <cstdint>
#include <cstdio>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); fails++; } } while (0)
struct Texture { uint64_t gpu; uint32_t width, height; };
@FUNCTIONS@
int main() {
    int fails = 0;
    Texture dlss{0x7349c1e600ull, 2560, 1440};
    const uint64_t window_gpu = 0x7217600800ull;
    const uint64_t frame = 10745;
    CHECK(xc3_window_composite_needed(&dlss, window_gpu, 3840, 2160, true, true, frame - 1, frame));
    CHECK(!xc3_window_composite_needed(&dlss, window_gpu, 3840, 2160, true, true, frame, frame));
    CHECK(!xc3_window_composite_needed(&dlss, window_gpu, 3840, 2160, true, false, frame - 1, frame));
    CHECK(!xc3_window_composite_needed(&dlss, window_gpu, 3840, 2160, false, true, frame - 1, frame));
    CHECK(!xc3_window_composite_needed(nullptr, window_gpu, 3840, 2160, true, true, frame - 1, frame));
    CHECK(!xc3_window_composite_needed(&dlss, dlss.gpu, 3840, 2160, true, true, frame - 1, frame));
    Texture native{0x7349c1e600ull, 3840, 2160};
    CHECK(!xc3_window_composite_needed(&native, window_gpu, 3840, 2160, true, true, frame - 1, frame));
    // A smaller presented texture (a movie frame shown directly) is never overwritten with the larger DLSS output.
    CHECK(!xc3_window_composite_needed(&dlss, 0x7219900000ull, 1024, 576, true, true, frame - 1, frame));
    // A clear-only frame (no draw into the presented window target this frame): composite at present.
    CHECK(xc3_present_composite_needed(&dlss, window_gpu, 3840, 2160, true, true, frame - 1, frame - 1, frame));
    // The draw-time path already composited, or the game drew the window itself this frame: leave it alone.
    CHECK(!xc3_present_composite_needed(&dlss, window_gpu, 3840, 2160, true, true, frame, frame - 1, frame));
    CHECK(!xc3_present_composite_needed(&dlss, window_gpu, 3840, 2160, true, true, frame - 1, frame, frame));
    CHECK(!xc3_present_composite_needed(&dlss, window_gpu, 3840, 2160, true, false, frame - 1, frame - 1, frame));
    CHECK(!xc3_present_composite_needed(&native, window_gpu, 3840, 2160, true, true, frame - 1, frame - 1, frame));
    if (!fails) std::puts("PASS: the XC3 DLSS output composites once to the window target");
    return fails != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    functions = block(draw, "static bool xc3_window_composite_needed(") + "\n" + block(
        draw, "static bool xc3_present_composite_needed(")
    with tempfile.TemporaryDirectory(prefix="xc3-window-composite-") as tmp:
        folder = Path(tmp)
        cpp, exe = folder / "fixture.cpp", folder / "fixture.exe"
        cpp.write_text(FIXTURE.replace("@FUNCTIONS@", functions), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
