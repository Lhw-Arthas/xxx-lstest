"""XC3's own DLSS evaluation publishes the debug counter's Resolution footer line.

gpu/vk/vk_draw.cpp eval_dlss() drew XC3's gameplay picture but never called
upscale_route::publish, so the FPS counter footer read no recent Sample and printed
"Resolution: not in gameplay" (gpu/vk/upscale_route.h footer_lines(nullptr)).
This cuts route_xc3_dlss from vk_draw.cpp, links the real upscale_route.cpp and checks
the footer's Resolution/Upscaling lines for 4K native, 2K native and 50% rendering.
XC3's NNVN DLSS call falls back to the game's built-in network path (Longshot's own compute
shader) when no upscaler engine draws (Upscaler Off/Built-in, or the engine unavailable), so
that path's method line must say Built-in, not DLSS. With an engine selected (NVIDIA DLSS,
AMD FSR, Intel XeSS) eval_dlss() goes through vk_temporal.cpp's temporal_xc3_upscale(), which
publishes Route::Engine with the engine's row instead.

How: python -I -B tests/test_xc3_upscale_footer.py [--cxx clang++]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

HARNESS = r'''
#include <cstdio>
#include <string>
#include "upscale_route.h"

namespace mkwvk {
@ROUTE@
}   // namespace mkwvk

using namespace mkwvk;

static int fail(const char* msg) {
    std::printf("FAIL: %s\n", msg);
    return 1;
}

static int check_footer(uint32_t iw, uint32_t ih, uint32_t ow, uint32_t oh,
                        const char* line0, const char* line1) {
    route_xc3_dlss(iw, ih, ow, oh);
    upscale_route::Sample s;
    if (!upscale_route::latest(&s, 1000000000000ll)) return fail("route_xc3_dlss did not publish a sample");
    if (s.route != upscale_route::Route::Network || s.engine != upscaler_rows::GAME ||
        s.in_w != iw || s.in_h != ih || s.out_w != ow || s.out_h != oh)
        return fail("published sample is not the game's built-in network in/out");
    std::string lines[2];
    upscale_route::footer_lines(&s, upscaler_rows::GAME, 1, lines);
    if (lines[0] != line0) {
        std::printf("FAIL: line0 '%s' != '%s'\n", lines[0].c_str(), line0);
        return 1;
    }
    if (lines[1] != line1) {
        std::printf("FAIL: line1 '%s' != '%s'\n", lines[1].c_str(), line1);
        return 1;
    }
    return 0;
}

int main() {
    upscale_route::Sample s;
    route_xc3_dlss(3840, 2160, 3840, 2160);
    if (upscale_route::latest(&s, 1000000000000ll))
        return fail("published while the footer was not reading");
    upscale_route::want();
    if (check_footer(3840, 2160, 3840, 2160, "Resolution 3840x2160 (100%)", "AA: Built-in")) return 1;
    if (check_footer(2560, 1440, 2560, 1440, "Resolution 2560x1440 (100%)", "AA: Built-in")) return 1;
    if (check_footer(1280, 720, 2560, 1440, "Resolution 1280x720 to 2560x1440 (50%)", "Upscaling: Built-in"))
        return 1;
    std::puts("PASS: XC3 DLSS route fills the Resolution footer line");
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
    src = (ROOT / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    route = block(src, "static void route_xc3_dlss(")
    eval_fn = block(src, "void eval_dlss(")
    call = "route_xc3_dlss((uint32_t)in_w, (uint32_t)in_h, (uint32_t)out_w, (uint32_t)out_h);"
    if call not in eval_fn:
        raise SystemExit("FAIL: eval_dlss does not publish the XC3 DLSS route")
    if eval_fn.index("texture_written(out") > eval_fn.index(call):
        raise SystemExit("FAIL: eval_dlss publishes the route before its draw is recorded")
    cpp = HARNESS.replace("@ROUTE@", route)
    with tempfile.TemporaryDirectory(prefix="xc3-upscale-footer-") as td:
        path = Path(td) / "t.cpp"
        exe = Path(td) / ("t.exe" if os.name == "nt" else "t")
        path.write_text(cpp, encoding="utf-8")
        r = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "gpu" / "vk"),
                            str(path), str(ROOT / "gpu" / "vk" / "upscale_route.cpp"), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stdout + r.stderr)
            raise SystemExit("FAIL: fixture compile failed")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(r.stdout + r.stderr, end="")
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
