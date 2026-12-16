"""The real Ampere lowerer keeps five-value nonbindless TEX coordinates in Ra.

Run with: python -I -B tests/test_lower_tex_five_values.py [--cxx clang++]
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = r'''#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
static constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0x000fea00}};
static Instruction tex(uint32_t a, uint32_t b, uint32_t dimension, bool dc, uint32_t lod) {
    return {{0xb60U | (7U << 12) | (a << 24), b | (0x10U << 8) | (2U << 22) | (dimension << 29),
             0xffU | (1U << 8) | (uint32_t{dc} << 14) | (7U << 17) | (lod << 23), 0x001fc200}};
}
static uint64_t mov(uint32_t d, uint32_t s) {
    return 0x5c98000000000000ULL | (uint64_t{7} << 16) | d | (uint64_t{15} << 39) | (uint64_t{s} << 20);
}
static bool has(const auto& r, uint64_t word) {
    return std::find(r.instructions.begin(), r.instructions.end(), word) != r.instructions.end();
}
int main() {
    // TEX.LL.DC.ARRAY_2D: layer,x,y | LOD,reference; the five operands split 3+2.
    const auto r = LowerToMaxwell(std::array{tex(4, 8, 5, true, 3), EXIT});
    CHECK(r);
    CHECK(has(r, mov(250, 4)) && has(r, mov(251, 5)) && has(r, mov(252, 6)));
    CHECK(has(r, mov(246, 8)) && has(r, mov(247, 9)));
    CHECK(!has(r, mov(246, 7)));
    std::puts("PASS: five-value nonbindless TEX keeps coordinates in Ra");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=shutil.which("clang++") or "g++")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lower-tex-five-") as tmp:
        source = Path(tmp) / "fixture.cpp"
        binary = Path(tmp) / "fixture.exe"
        source.write_text(FIXTURE, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-w",
                        "-I" + str(ROOT / "gpu/vk/eden"), "-I" + str(ROOT / "gpu/vk/compat"),
                        str(source), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
