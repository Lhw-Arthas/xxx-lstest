"""The XC3 SDR compositor can be disabled for a controlled scene-path A/B.

Compiles the actual compositor-selection expression from gpu/vk/vk_draw.cpp.
The disabled case must not call the compute pass; the enabled case keeps the
existing result and call behavior.

python -I -B tests/test_xc3_sdr_composite_toggle.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = r'''#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); fails++; } } while (0)
static bool feature_enabled;
static bool composite_result;
static int composite_calls;
bool env_on_or(const char*, int) { return feature_enabled; }
bool xc3_sdr_composite(int, int, int) { ++composite_calls; return composite_result; }
bool run_selection() {
    const int cmd = 0;
    int src = 1, dst = 2;
    @STATEMENT@
    return sdr_composited;
}
int main() {
    int fails = 0;
    feature_enabled = false; composite_result = true; composite_calls = 0;
    CHECK(!run_selection());
    CHECK(composite_calls == 0);
    feature_enabled = true; composite_calls = 0;
    CHECK(run_selection());
    CHECK(composite_calls == 1);
    composite_result = false; composite_calls = 0;
    CHECK(!run_selection());
    CHECK(composite_calls == 1);
    if (!fails) std::puts("PASS: the XC3 SDR compositor toggle selects the compute or blit fallback");
    return fails != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    marker = 'const bool xc3_sdr_composite_enabled = env_on_or('
    start = draw.index(marker)
    selection = draw.index("const bool sdr_composited =", start)
    end = draw.index(";", selection) + 1
    statement = draw[start:end]
    with tempfile.TemporaryDirectory(prefix="xc3-sdr-toggle-") as tmp:
        folder = Path(tmp)
        cpp, exe = folder / "fixture.cpp", folder / "fixture.exe"
        cpp.write_text(FIXTURE.replace("@STATEMENT@", statement), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
