"""The samples-passed report placeholder when RX_VK_OCC_LAST=1 (gpu/vk/occ_placeholder.h) and its use in vk_replay.cpp.

Compiles and runs the placeholder rule, and checks that vk_replay.cpp writes the report through the rule, keeps each
slot's last collected count (`e.last`, `e.has`) and resets it when a slot entry is reused.

python -I -B tests/test_occ_placeholder.py [--cxx g++]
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


def check_source():
    rep = (ROOT / "gpu/vk/vk_replay.cpp").read_text(encoding="utf-8")
    need("vk_replay.cpp", rep, ['#include "occ_placeholder.h"',
                                 "occ_placeholder::sample_count_placeholder(samples, s.samples_passed, occ_fixed,",
                                 'env_on("RX_VK_OCC_LAST")',
                                 "e.last = sum, e.has = true;",
                                 "if (e.addr != addr) e.last = 0, e.has = false;"])
    # (the report's rec[0] must come from the rule, not the old inline fixed expression)
    if "const uint64_t rec[2] = {samples ? (occ_fixed" in rep:
        raise SystemExit("vk_replay.cpp still writes the placeholder inline instead of through occ_placeholder.h")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="occ-placeholder-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "occ-placeholder"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_occ_placeholder.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("occ placeholder rule passes")


if __name__ == "__main__":
    main()
