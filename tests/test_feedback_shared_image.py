"""Self-sampled colour targets match only the same Vulkan image (gpu/vk/vk_draw.cpp).

feedback_same_image is cut from vk_draw.cpp and compiled with a fake Texture. Distinct Texture objects with equal guest
GPU addresses but different VkImages must not alias; wrappers of the same non-null VkImage do alias. A texture object
matches itself even before it has an image.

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
using VkImage = uintptr_t;
#define VK_NULL_HANDLE 0
struct Texture { uint64_t gpu = 0; VkImage image = VK_NULL_HANDLE; };
@BLOCK@
int failures;
void check(bool ok, const char* label) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label);
}
int main() {
    Texture a{0x1000, 0x10}, same_addr_other_image{0x1000, 0x20}, same_image_other_addr{0x2000, 0x10};
    Texture other_image{0x3000, 0x30}, zero1{0, VK_NULL_HANDLE}, zero2{0, VK_NULL_HANDLE};
    check(!feedback_same_image(nullptr, &a), "null shares nothing");
    check(!feedback_same_image(&a, nullptr), "null shares nothing (rhs)");
    check(feedback_same_image(&a, &a), "the same object shares");
    check(!feedback_same_image(&a, &same_addr_other_image), "same guest address with different images does not share");
    check(feedback_same_image(&a, &same_image_other_addr), "wrappers of the same Vulkan image share");
    check(!feedback_same_image(&a, &other_image), "different images do not share");
    check(!feedback_same_image(&zero1, &zero2), "objects without images do not share");
    check(feedback_same_image(&zero1, &zero1), "the same object shares without an image");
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
    print("feedback_same_image matches VkImage identity")


if __name__ == "__main__":
    main()
