"""XC3's own NVN2 DLSS evaluation fed to the temporal chain's engines (gpu/vk/xc3_upscale_math.h): the prep pass's
constants for the game's low- and output-resolution motion vectors, the jitter difference, the depth and HDR flags, FSR's
depth choice, the synthetic projection and the output pass's constants. Built as C++ and run; no game, GPU or SDK needed.

python -I -B tests/test_xc3_upscale_math.py [--cxx g++]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="xc3-upscale-math-") as tmp:
        exe = Path(tmp) / ("xc3-math.exe" if subprocess.os.name == "nt" else "xc3-math")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "gpu" / "vk"),
                        str(ROOT / "tests" / "test_xc3_upscale_math.cpp"), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
