"""The NVN2 DLSS host API reports the NGX render-size range that lets XC3 call EvaluateDlss.

Cuts dlss_optimal from host/nvn_native.c and checks the optimal, minimum and maximum render sizes the
game queries through nvnDlssNetworkBuilderGetOptimalSettings: method 0 (up to 2x) is 0.58x with a
0.5x..1x dynamic range, so XC3's 1280x720 scene is inside the range of its 2560x1440 and 1920x1080
outputs (the old placeholder reported min = max = output, leaving the scene outside and DLSS unused).
Method 2 (1x/DLAA) is 0.99x..1x.

python -I -B tests/test_xc3_nvn_dlss.py [--cc clang]
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

RUN_ALL_ARGS = ["--cc", "{cc}"]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from srccut import block  # noqa: E402

FIXTURE = r'''#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
@FUNCTION@
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); fails++; } } while (0)
static int fails;
static void check(int ow, int oh, int method, int ew, int eh, int nw, int nh, int xw, int xh) {
    int a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
    dlss_optimal(ow, oh, method, &a, &b, &c, &d, &e, &f);
    CHECK(a == ew && b == eh);
    CHECK(c == nw && d == nh);
    CHECK(e == xw && f == xh);
    CHECK(c <= a && a <= e && d <= b && b <= f);
}
int main(void) {
    check(2560, 1440, 0, 1485, 835, 1280, 720, 2560, 1440);
    check(1920, 1080, 0, 1114, 626, 960, 540, 1920, 1080);
    check(2560, 1440, 1, 853, 480, 853, 480, 853, 480);
    check(2560, 1440, 2, 2560, 1440, 2534, 1426, 2560, 1440);
    /* XC3's 1280x720 scene is inside the range of both output sizes (the old stub's min == max failed) */
    int a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
    dlss_optimal(2560, 1440, 0, &a, &b, &c, &d, &e, &f);
    CHECK(1280 >= c && 1280 <= e && 720 >= d && 720 <= f);
    if (!fails) puts("PASS: NVN2 DLSS optimal settings range includes XC3's 1280x720 scene");
    return fails != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="clang")
    args = parser.parse_args()
    nvn = (ROOT / "host/nvn_native.c").read_text(encoding="utf-8", errors="replace")
    fn = block(nvn, "static void dlss_optimal(")
    with tempfile.TemporaryDirectory(prefix="xc3-nvn-dlss-") as tmp:
        src = Path(tmp) / "fixture.c"
        exe = Path(tmp) / ("fixture.exe" if sys.platform == "win32" else "fixture")
        src.write_text(FIXTURE.replace("@FUNCTION@", fn), encoding="utf-8")
        subprocess.run([args.cc, "-std=c11", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
