"""Graphics-stage storage write-back rule (gpu/vk/gfx_storage_wb.h, RX_VK_GFX_STORAGE_WB=0) and its use.

Compiles and runs the rule's truth table. Also checks that vk_draw.cpp builds each storage buffer binding with the
rule and vk_memory.cpp leaves that binding's end-of-submission write-back out only when asked, while still marking the
pool mirror as GPU-written. A graphics program's written storage buffer (XC3's vertex-shader particle buffers) must
stay in the mirror without writing over guest memory; compute dispatches and default runs keep write-back.
Round122e: the movie draw-once gate read (40d07f's VS ssbo0 at c0+0x130) is bound from a stream copy of guest memory,
not the mirror (where the gate writer's 100000.0f stays), whatever address the movie's gate buffer has.

python -I -B tests/test_gfx_storage_wb.py [--cxx g++]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

RUN_ALL_ARGS = ["--cxx", "g++"]

ROOT = Path(__file__).resolve().parents[1]


def block(text, marker):
    start = text.index(marker)
    end = text.index("{", start) + 1
    depth = 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


def need(where, text, needles):
    for needle in needles:
        if needle not in text:
            raise SystemExit(where + " no longer has: " + needle)


def check_source():
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    mem = (ROOT / "gpu/vk/vk_memory.cpp").read_text(encoding="utf-8")
    hdr = (ROOT / "gpu/vk/vk_internal.h").read_text(encoding="utf-8")
    sw = (ROOT / "gpu/vk/switches.def").read_text(encoding="utf-8")
    need("vk_draw.cpp", draw, ['#include "gfx_storage_wb.h"', 'env_on_or("RX_VK_GFX_STORAGE_WB", 1)',
                               'getenv("RX_VK_GFX_STORAGE_WB_MAX_KB")'])
    need("vk_draw.cpp: build_descriptors", block(draw, "void build_descriptors(const NvnState& s, const Program& p)"),
         ["gfx_storage_wb::leave_out_writeback(",
          "!p.compute, d.is_written && !bare, bare, gfx_storage_writeback_on()",
          "gfx_storage_wb::small_binding_written_back(gfx_storage_writeback_max_bytes(), n)",
          "gpu_buffer_bind(base, n, d.is_written && !bare, leave_out_wb)",
          "gpu_buffer_bind(base, m, d.is_written && !bare, leave_out_wb)",
          # (round122e: the movie draw-once gate is read from guest memory, not the mirror's GPU-written 100000.0f)
          "gfx_storage_wb::movie_gate_read(p.key, !p.compute, ns, d.cbuf_index, off, d.is_written, d.count)",
          "host->gpu_ptr(ga, &avail)", "stream_copy(gs, 16)"])
    bd = block(draw, "void build_descriptors(const NvnState& s, const Program& p)")
    if "tex_desc_memo::c0_ssbo_can_read" in bd and bd.index("movie_gate_read(p.key") > bd.index("tex_desc_memo::c0_ssbo_can_read"):
        raise SystemExit("vk_draw.cpp: the gate read must be bound before the storage memo/fast paths")
    need("vk_internal.h", hdr, ["gpu_buffer_bind(uint64_t gpu, uint64_t size, bool written, bool no_writeback = false)"])
    need("vk_memory.cpp", mem, ["BufferRef gpu_buffer_bind(uint64_t gpu, uint64_t size, bool written, bool no_writeback)"])
    bind = mem[mem.index("p->gpu_written = true;   // (its mirror kept: mirrors_give_back)"):]
    bind = bind[:bind.index("return remember({p->mirror, off, size, 0});")]
    need("vk_memory.cpp: written binding", bind, ["if (no_writeback)", "st_gfx_wb_left++",
                                                   "if (!wb_leave_out(wlo, whi, keep)) writebacks.push_back({p, off, whi - p->lo});"])
    if not bind.index("if (no_writeback)") < bind.index("wb_leave_out(wlo, whi, keep)"):
        raise SystemExit("vk_memory.cpp: no_writeback must gate the write-back")
    need("switches.def", sw, ['SW(RX_VK_GFX_STORAGE_WB,', 'SW(RX_VK_GFX_STORAGE_WB_MAX_KB,'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="gfx-storage-wb-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "gfx-storage-wb"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_gfx_storage_wb.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("graphics storage write-back rule passes")


if __name__ == "__main__":
    main()
