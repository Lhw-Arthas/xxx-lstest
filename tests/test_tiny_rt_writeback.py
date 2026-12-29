"""The 1x1 CPU-read colour render-target write-back rule (gpu/vk/tiny_rt_writeback.h, RX_VK_TINY_RT_WB) and its wiring.

Compiles and runs the gating rule (1 x 1, single-level, single-layer, single-sample, uncompressed colour targets in pool
memory; the copy applied once its recording's value completes on the timeline), and checks the wiring: texture_written
notes a 1x1 target, memory_end_submission records its copy (flush_record into a staging buffer with a transfer-write ->
host-read barrier), vk_replay.cpp drains the completed copies under the replay lock (after the game's waits, at
invalidate, at the present, and at begin_recording), and flush_finish writes them into the texture's guest memory
(destroying the staging buffer when the texture is gone).

python -I -B tests/test_tiny_rt_writeback.py [--cxx g++]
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
    tex = (ROOT / "gpu/vk/vk_texture.cpp").read_text(encoding="utf-8")
    need("vk_texture.cpp", tex, ['#include "tiny_rt_writeback.h"',
                                 'env_on("RX_VK_TINY_RT_WB")',
                                 "tiny_rt_writeback::wanted(tiny_rt_writeback_on(),",
                                 "tex->uploaded = true;\n    tiny_rt_writeback_note(tex);",
                                 "tiny_rt_writeback_note(Texture* t)",
                                 "tiny_rt_writeback_record(VkCommandBuffer cmd)",
                                 "bool whole = false;",
                                 "if (ok && !f.whole && t.gpu < (1ull << 40)) memory_written_runs(t.gpu, t.guest_size, t.gpu_gen, cpu_runs);",
                                 "p.f.only_untouched = false;",
                                 "p.f.whole = true;",
                                 "if (!flush_record(p.f, cmd)) continue;",
                                 "VK_PIPELINE_STAGE_2_COPY_BIT",
                                 "VK_ACCESS_2_TRANSFER_WRITE_BIT",
                                 "VK_PIPELINE_STAGE_2_HOST_BIT",
                                 "VK_ACCESS_2_HOST_READ_BIT",
                                 "tiny_rt_writeback_drain(uint64_t completed_value)",
                                 "flush_finish(p.f, true);",
                                 "destroy_buffer(p.f.buf, p.f.alloc);"])
    head = (ROOT / "gpu/vk/vk_texture.h").read_text(encoding="utf-8")
    need("vk_texture.h", head, ["bool tiny_rt_writeback_on();",
                                "void tiny_rt_writeback_note(Texture* t);",
                                "bool tiny_rt_writeback_pending();",
                                "void tiny_rt_writeback_record(VkCommandBuffer cmd);",
                                "void tiny_rt_writeback_drain(uint64_t completed_value);"])
    mem = (ROOT / "gpu/vk/vk_memory.cpp").read_text(encoding="utf-8")
    need("vk_memory.cpp", mem, ["tiny_rt_writeback_record(cmd);"])
    rep = (ROOT / "gpu/vk/vk_replay.cpp").read_text(encoding="utf-8")
    need("vk_replay.cpp", rep, ["void tiny_writeback_after_wait()",
                                "std::lock_guard lk(replay_mu);\n    tiny_rt_writeback_drain(completed());",
                                "if (!tiny_rt_writeback_pending()) return;",
                                "if (ok) tiny_writeback_after_wait();",
                                "tiny_writeback_after_wait();\n                return 1;",
                                "if (res == VK_SUCCESS) tiny_writeback_after_wait();",
                                "wait_value(pushed.load());\n    tiny_writeback_after_wait();",
                                "tiny_rt_writeback_drain(completed());   // (RX_VK_TINY_RT_WB:",
                                "tiny_rt_writeback_drain(completed());   // (RX_VK_TINY_RT_WB: completed 1x1 render targets"])
    # (no caller may drain without the replay's lock held)
    if "tiny_rt_writeback_poll" in rep:
        raise SystemExit("vk_replay.cpp still drains without taking replay_mu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="tiny-rt-writeback-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "tiny-rt-writeback"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_tiny_rt_writeback.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("tiny rt write-back rule passes")


if __name__ == "__main__":
    main()
