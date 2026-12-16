"""Geometry-stage ISBERD lowers the selected vertex ordinal as a MOV.

Run with: python -I -B tests/test_lower_geometry_isberd_ordinal.py [--cxx clang++]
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
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
static constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0x000fea00}};
int main() {
    const Instruction read{{0x030c7923, 0, 0, 0x000e2800}};
    const auto geometry = LowerToMaxwell(std::array{read, EXIT}, true);
    CHECK(geometry && geometry.instructions.front() == 0x5c9807800037000cULL);
    for (const Instruction invalid : std::array{
             Instruction{{0xff0c7923, 0, 0, 0}},
             Instruction{{0x030c7923, 1, 0, 0}},
             Instruction{{0x030c7923, 0, 1, 0}}})
        CHECK(!LowerToMaxwell(std::array{invalid, EXIT}, true));
    const Instruction task_read{{0xff057923, 0x00001000, 0x00003800, 0x000e2200}};
    const auto task = LowerToMaxwell(std::array{task_read, EXIT});
    CHECK(task && task.instructions.front() ==
          (0xefc0000000000000ULL | (7ULL << 16) | 5 | (255ULL << 8) | (0x10ULL << 20) |
           (1ULL << 44) | (1ULL << 45)));
    std::puts("PASS: geometry ISBERD ordinal MOV and task stage-buffer behavior");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=shutil.which("clang++") or "g++")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lower-geometry-isberd-") as tmp:
        source = Path(tmp) / "fixture.cpp"
        binary = Path(tmp) / "fixture.exe"
        source.write_text(FIXTURE, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-O1", "-w",
                        "-I" + str(ROOT / "gpu/vk/eden"), "-I" + str(ROOT / "gpu/vk/compat"),
                        str(source), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
