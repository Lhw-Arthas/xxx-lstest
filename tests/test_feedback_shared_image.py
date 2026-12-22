"""Self-sampled colour targets match a texture over the same GPU storage (gpu/vk/vk_draw.cpp).

feedback_same_image is cut from vk_draw.cpp and compiled with a fake Texture. Two Texture objects over one piece of GPU
storage (same non-zero gpu address) are the same image, as are one object with itself; null textures and objects with
no GPU storage do not share.

python -I -B tests/test_feedback_shared_image.py [--cxx g++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

RUN_ALL_ARGS = ["--cxx", "{cxx}"]

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = r"""
#include <cstdint>
#include <cstdio>
struct Texture { uint64_t gpu = 0; };
@BLOCK@
int failures;
void check(bool ok, const char* label) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label);
}
int main() {
    Texture a{0x1000}, b{0x1000}, c{0x2000}, zero1{0}, zero2{0};
    check(!feedback_same_image(nullptr, &a), "null shares nothing");
    check(!feedback_same_image(&a, nullptr), "null shares nothing (rhs)");
    check(feedback_same_image(&a, &a), "the same object shares");
    check(feedback_same_image(&a, &b), "two objects over one GPU address share");
    check(!feedback_same_image(&a, &c), "different GPU addresses do not share");
    check(!feedback_same_image(&zero1, &zero2), "objects without GPU storage do not share");
    check(feedback_same_image(&zero1, &zero1), "the same object shares without GPU storage");
    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--source", type=Path, default=ROOT)
    args = parser.parse_args()
    src = (args.source / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    start = src.index("static bool feedback_same_image(")
    end = src.index("\n}\n", start) + len("\n}\n")
    with tempfile.TemporaryDirectory(prefix="feedback-image-", ignore_cleanup_errors=True) as tmp:
        cpp, exe = Path(tmp) / "test.cpp", Path(tmp) / "test.exe"
        cpp.write_text(FIXTURE.replace("@BLOCK@", src[start:end]), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                       check=True, timeout=120)
        result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    print(result.stdout + result.stderr, end="")
    if result.returncode != 0 or "0 failures" not in result.stdout.splitlines():
        raise SystemExit("feedback_same_image does not match shared GPU storage")
    print("feedback_same_image matches shared GPU storage")


if __name__ == "__main__":
    main()
