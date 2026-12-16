"""The XC3 SDR composition curve and its Vulkan compute route (gpu/vk/xc3_sdr_tonemap.h, vk_draw.cpp).

Compiles the curve cut from the real C++ header and checks that it preserves SDR values near black, rolls highlights
smoothly below white instead of clipping them, and stays monotone and bounded. Also checks the draw route uses the
curve shader for the observed B10G11R11 -> RGBA8 composition, and compiles that shader when glslang is available.

python -I -B tests/test_xc3_sdr_composite.py [--cxx clang++] [--glslang PATH]
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from compiler_command import parse_compiler  # noqa: E402
from srccut import block  # noqa: E402

FIXTURE = r'''#include <algorithm>
#include <cmath>
#include <cstdio>
@FUNCTION@
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); fails++; } } while (0)
int main() {
    int fails = 0;
    CHECK(xc3_sdr_aces(0.0f) == 0.0f);
    CHECK(xc3_sdr_aces(-2.0f) == 0.0f);
    CHECK(std::fabs(xc3_sdr_aces(0.18f) - 0.2669f) < 0.002f);
    CHECK(std::fabs(xc3_sdr_aces(1.0f) - 0.8038f) < 0.002f);
    CHECK(xc3_sdr_aces(4.0f) > xc3_sdr_aces(1.0f));
    CHECK(xc3_sdr_aces(4.0f) < 1.0f);
    CHECK(xc3_sdr_aces(1e6f) <= 1.0f);
    float prev = 0.0f;
    for (int i = 0; i <= 10000; ++i) {
        const float x = static_cast<float>(i) * 0.01f;
        const float y = xc3_sdr_aces(x);
        CHECK(y >= prev && y >= 0.0f && y <= 1.0f);
        prev = y;
    }
    if (!fails) std::puts("PASS: the XC3 SDR shoulder is bounded and monotone");
    return fails != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    parser.add_argument("--glslang", default=shutil.which("glslangValidator") or shutil.which("glslang"))
    args = parser.parse_args()

    header = ROOT / "gpu" / "vk" / "xc3_sdr_tonemap.h"
    function = block(header.read_text(encoding="utf-8"), "inline float xc3_sdr_aces(", str(header))
    draw = (ROOT / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    shader = ROOT / "gpu" / "vk" / "shaders" / "xc3_sdr_composite.comp"
    assert "xc3_sdr_composite(cmd, src, dst)" in draw
    assert shader.is_file(), "the SDR compute pass source is missing"
    shader_text = shader.read_text(encoding="utf-8")
    for token in ("2.51", "2.43", "textureLod", "imageStore"):
        assert token in shader_text, token
    assert "srgb_encode" not in shader_text, "the SDR transfer belongs after linear compositing, at presentation"

    with tempfile.TemporaryDirectory(prefix="xc3-sdr-") as tmp:
        src = Path(tmp) / "curve.cpp"
        exe = Path(tmp) / "curve.exe"
        src.write_text(FIXTURE.replace("@FUNCTION@", function), encoding="utf-8")
        subprocess.run([*parse_compiler(args.cxx), "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
        run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30)
        print(run.stdout + run.stderr, end="")
        if run.returncode:
            return run.returncode
        if args.glslang:
            generated = Path(tmp) / "xc3_sdr_composite_comp_spv.h"
            subprocess.run([args.glslang, "-V", "--target-env", "vulkan1.3", "--vn", "XC3_SDR_COMPOSITE_COMP_SPV",
                            str(shader), "-o", str(generated)], check=True)
            checked_in = ROOT / "gpu" / "vk" / "shaders" / "xc3_sdr_composite_comp_spv.h"
            assert generated.read_bytes() == checked_in.read_bytes(), "SPIR-V header is stale; regenerate from the shader source"
            print("PASS: XC3 SDR compute shader compiles and its SPIR-V header is current")
        else:
            print("SKIP: glslangValidator not found; shader compilation not checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
