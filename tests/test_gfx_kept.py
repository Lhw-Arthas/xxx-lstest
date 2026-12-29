"""Graphics storage kept ranges (gpu/vk/gfx_kept.h, RX_VK_GFX_STORAGE_WB=0) and their use in mirror_sync.

Compiles and runs the table's truth table: a GPU-written range left in the mirror by a graphics storage binding
without write-back must stay in the mirror when a CPU page sync would copy the same 4 KiB page over it (XC3's
492a799e exposure output at 0x7206940500 shares its page with the CPU-written report slots at +0x600..), while a
later capture of CPU-written data (the particle buffers written by both CPU and GPU) still copies whole. A later
capture whose bytes in the kept range equal the previous capture's (the CPU did not write the range) keeps the GPU's
bytes too. Also checks that vk_memory.cpp records the ranges where the write-back is left out and splits
mirror_sync's page copy around them, passing the capture's page bytes.

python -I -B tests/test_gfx_kept.py [--cxx g++]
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
    mem = (ROOT / "gpu/vk/vk_memory.cpp").read_text(encoding="utf-8")
    need("vk_memory.cpp", mem, ['#include "gfx_kept.h"', "gfx_kept::note(", "gfx_kept::copy_pieces(",
                                 "gfx_kept::prune(", "no_writeback"])
    bind = mem[mem.index("p->gpu_written = true;   // (its mirror kept: mirrors_give_back)"):]
    bind = bind[:bind.index("return remember({p->mirror, off, size, 0});")]
    need("vk_memory.cpp: written binding", bind, ["if (no_writeback)", "gfx_kept_note(wlo, whi, mem_rec_value);"])
    sync = mem[mem.index("void mirror_sync(Pool& p)"):]
    sync = sync[:sync.index("} // namespace", sync.index("void mirror_sync(Pool& p)"))]
    need("vk_memory.cpp: mirror_sync", sync, ["gfx_kept_pieces(page, ga, gb, true, b->second.value,",
                                               "gfx_kept_pieces(page, ga, gb, false, 0,"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="gfx-kept-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "gfx-kept"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_gfx_kept.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("graphics storage kept ranges pass")


if __name__ == "__main__":
    main()
