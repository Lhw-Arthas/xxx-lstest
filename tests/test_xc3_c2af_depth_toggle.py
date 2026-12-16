"""The XC3 c2af draw can keep NVN's dynamic depth-test state for an A/B.

Cuts the actual key-specific state override from gpu/vk/vk_draw.cpp and checks
that the default keeps its current depth-test disable, enabling the toggle
preserves the dynamic state, and other program keys remain unaffected.

python -I -B tests/test_xc3_c2af_depth_toggle.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = r'''#include <cstdint>
#include <cstdio>
#define VK_FALSE false
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); fails++; } } while (0)
static bool preserve_depth;
static int depth_calls;
static bool depth_enabled;
static bool dyn_valid;
bool env_on_or(const char*, int) { return preserve_depth; }
void vkCmdSetDepthTestEnable(int, bool enabled) { ++depth_calls; depth_enabled = enabled; }
void apply(uint64_t key) {
    int cmd = 0;
    struct { uint64_t key; } p{key};
    struct { bool dyn_valid; } cb{::dyn_valid};
    @BLOCK@
    ::dyn_valid = cb.dyn_valid;
}
int main() {
    int fails = 0;
    constexpr uint64_t key = 0xc2af664cf280cafaull;
    preserve_depth = false; depth_calls = 0; depth_enabled = true; dyn_valid = true;
    apply(key);
    CHECK(depth_calls == 1 && !depth_enabled && !dyn_valid);
    preserve_depth = true; depth_calls = 0; depth_enabled = true; dyn_valid = true;
    apply(key);
    CHECK(depth_calls == 0 && depth_enabled && dyn_valid);
    preserve_depth = false; depth_calls = 0; depth_enabled = true; dyn_valid = true;
    apply(key ^ 1);
    CHECK(depth_calls == 0 && depth_enabled && dyn_valid);
    if (!fails) std::puts("PASS: c2af depth override is selectable without changing other programs");
    return fails != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    marker = "p.key == 0xc2af664cf280cafaull && !env_on_or("
    key_at = draw.index(marker)
    start = draw.rindex("if (", 0, key_at)
    end = draw.index("\n", key_at)
    block = draw[start:end]
    with tempfile.TemporaryDirectory(prefix="xc3-c2af-depth-") as tmp:
        src, exe = Path(tmp) / "fixture.cpp", Path(tmp) / "fixture.exe"
        src.write_text(FIXTURE.replace("@BLOCK@", block), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    main()
