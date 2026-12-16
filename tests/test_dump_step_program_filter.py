"""RX_VK_DUMP_STEPS and RX_VK_DUMP_PROGS both constrain the real frame-dump filter.

Cuts step_wanted from gpu/vk/vk_dump.cpp; runs each environment in a fresh process
because the production step range is cached. No game or GPU.

Run: python -I -B tests/test_dump_step_program_filter.py [--cxx clang++] [--source <checkout>]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL_ARGS = ["--cxx", "{cxx}"]
sys.path.insert(0, str(ROOT / "tests"))
from compiler_command import parse_compiler
from srccut import block


CASES = [
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 10, "draw wanted", True),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 13, "draw wanted", False),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 7, "draw wanted", False),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 10, "draw other", False),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 8, "draw wanted", True),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "wanted"}, 12, "draw wanted", True),
    ({"RX_VK_DUMP_STEPS": "8-12"}, 10, "draw other", True),
    ({"RX_VK_DUMP_STEPS": "8-12"}, 13, "draw other", False),
    ({"RX_VK_DUMP_PROGS": "wanted"}, 13, "draw wanted", True),
    ({"RX_VK_DUMP_PROGS": "wanted"}, 13, "draw other", False),
    ({"RX_VK_DUMP_STEPS": "10"}, 10, "draw other", True),
    ({"RX_VK_DUMP_STEPS": "10"}, 11, "draw other", False),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "first,wanted,last"}, 10, "draw wanted", True),
    ({"RX_VK_DUMP_STEPS": "8-12", "RX_VK_DUMP_PROGS": "first,wanted,last"}, 13, "draw last", False),
    ({}, 0, "draw other", True),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--source-ref", help="Read vk_dump.cpp from this local Git revision instead of the working tree")
    args = parser.parse_args()
    source_path = args.source / "gpu/vk/vk_dump.cpp"
    source = (subprocess.run(["git", "-C", str(args.source), "show", f"{args.source_ref}:gpu/vk/vk_dump.cpp"],
                             check=True, capture_output=True, text=True, encoding="utf-8").stdout
              if args.source_ref else source_path.read_text(encoding="utf-8"))
    function = block(source, "bool step_wanted(int step, const char* what)", str(source_path))
    fixture = """
#include <cstdlib>
#include <cstring>
#include <string>
@FUNCTION@
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    return step_wanted(std::atoi(argv[1]), argv[2]) == (std::atoi(argv[3]) != 0) ? 0 : 1;
}
""".replace("@FUNCTION@", function)
    with tempfile.TemporaryDirectory(prefix="dump-step-program-") as tmp:
        tmp = Path(tmp)
        cpp, exe = tmp / "fixture.cpp", tmp / ("fixture.exe" if os.name == "nt" else "fixture")
        cpp.write_text(fixture, encoding="utf-8")
        command = [*parse_compiler(args.cxx), *(["-static"] if os.name == "nt" else []),
                   "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)]
        subprocess.run(command, check=True)
        for env, step, what, expected in CASES:
            child_env = {k: v for k, v in os.environ.items() if not k.startswith("RX_VK_DUMP_")}
            child_env.update(env)
            result = subprocess.run([str(exe), str(step), what, "1" if expected else "0"],
                                    env=child_env, check=False, timeout=10)
            assert result.returncode == 0, (env, step, what, expected, result.returncode)
    print(f"PASS: {len(CASES)} dump step/program filter cases")


if __name__ == "__main__":
    main()
