"""The shader IR recognizes every component of all 32 generic vertex attributes.

Generic31Y/Z/W have enum values after Generic31X but are still generic inputs. The SPIR-V backend routes them through
EmitGetAttribute's generic-input handling. A failure here makes a valid shader fail translation rather than render those
inputs. This compiles IsGeneric cut from the real attribute.h, not a pasted copy.

python -I -B tests/test_generic_attribute.py [--cxx clang++]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from compiler_command import parse_compiler  # noqa: E402
from srccut import block  # noqa: E402

FIXTURE = r'''#include <cstdio>
#include <initializer_list>
namespace Shader::IR {
enum class Attribute : unsigned { Generic0X=32, Generic0Y=33, Generic31X=156, Generic31Y=157,
    Generic31Z=158, Generic31W=159, ColorFrontDiffuseR=160 };
@FUNCTION@
}
int main() {
    using Shader::IR::Attribute;
    using Shader::IR::IsGeneric;
    int failed = 0;
    for (Attribute a : {Attribute::Generic0X, Attribute::Generic0Y, Attribute::Generic31X,
                        Attribute::Generic31Y, Attribute::Generic31Z, Attribute::Generic31W})
        if (!IsGeneric(a)) { std::fprintf(stderr, "expected generic attribute value %u\n", (unsigned)a); failed++; }
    if (IsGeneric(Attribute::ColorFrontDiffuseR)) { std::fprintf(stderr, "classified a non-generic attribute as generic\n"); failed++; }
    if (!failed) std::puts("PASS: all generic attribute components are recognized");
    return failed != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    header = ROOT / "gpu" / "vk" / "eden" / "shader_recompiler" / "frontend" / "ir" / "attribute.h"
    fn = block(header.read_text(encoding="utf-8"), "inline bool IsGeneric(", str(header))
    with tempfile.TemporaryDirectory(prefix="generic-attribute-") as tmp:
        source, exe = Path(tmp) / "test.cpp", Path(tmp) / "test.exe"
        source.write_text(FIXTURE.replace("@FUNCTION@", fn), encoding="utf-8")
        subprocess.run([*parse_compiler(args.cxx), "-std=c++17", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(exe)], check=True)
        result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(result.stdout + result.stderr, end="")
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
