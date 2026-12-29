"""Transform feedback control slot written flags across arm (gpu/vk/xfb_slot.h, RX_VK_XFB_KEEP_COUNT).

Checks the behaviour the bug broke: a section whose Begin was missed (its draw left out before BeginTransformFeedback)
leaves the armed slot's last End count in the private counter buffer, so the next frame's DrawTransformFeedback from
that control still runs and the ping-pong pair recovers; the old arm cleared the slot's written flag, so that draw and
then the other parity's were skipped too and the particle system stayed dead. Also checks the new "nobegin" probe
diagnostic that records why a DrawTransformFeedback section never began, and that a draw whose Begin is still owed
never takes a pipeline-not-ready skip (xfb_draw_may_skip).

python -I -B tests/test_xfb_keep_count.py [--cxx g++]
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
    sw = (ROOT / "gpu/vk/switches.def").read_text(encoding="utf-8")
    need("vk_draw.cpp", draw, [
        '#include "xfb_slot.h"',
        'static XfbSlotFlags xfb_slot_flags() { return XfbSlotFlags{env_on_or("RX_VK_XFB_KEEP_COUNT", 1)}; }',
    ])
    arm = block(draw, "void game_xfb_arm(VkCommandBuffer cmd, uint64_t counter_addr) {")
    need("vk_draw.cpp: game_xfb_arm", arm, ["g_xfb.slot_written[slot] = xfb_slot_flags().after_arm(g_xfb.slot_written[slot]);"])
    if "\n    g_xfb.slot_written[slot] = false;" in arm:
        raise SystemExit("vk_draw.cpp: game_xfb_arm still clears the slot's written flag unconditionally")
    new_slot = block(draw, "static uint32_t game_xfb_slot_for(uint64_t addr) {")
    need("vk_draw.cpp: game_xfb_slot_for", new_slot, ["g_xfb.slot_written[slot] = xfb_slot_flags().after_new_slot();"])
    end_in_pass = block(draw, "void game_xfb_end_in_pass(VkCommandBuffer cmd) {")
    need("vk_draw.cpp: game_xfb_end_in_pass", end_in_pass, ["xfb_slot_flags().after_end()"])
    # the diagnostic: a DrawTransformFeedback section with no Begin records skip line, stream-out pipeline outcome,
    # begin failure reason and program key into the probe
    gdraw = block(draw, "void game_xfb_draw(VkCommandBuffer cmd, NvnState& s, int mode, uint64_t control) {")
    need("vk_draw.cpp: game_xfb_draw", gdraw, [
        "const uint64_t begins_before = g_xfb.begins;",
        "if (g_xfb.active && g_xfb.begins == begins_before) {",
        '"nobegin skip=%d pipe=%d/%d begin=%d prog=%016llx"',
    ])
    begin = block(draw, "void game_xfb_begin(VkCommandBuffer cmd, NvnState&) {")
    need("vk_draw.cpp: game_xfb_begin", begin, ["tl_xfb_draw_trace.begin_fail = 4;", "tl_xfb_draw_trace.begin_fail = 3;"])
    need("vk_draw.cpp", draw, ["tl_xfb_draw_trace.pipe_checked = 1;", "tl_xfb_draw_trace.pipe_why = 2;", "tl_xfb_draw_trace.pipe_why = 4;"])
    # round94: the readiness skips (translation wait, quick-pipeline brief wait) do not apply while a section owes Begin
    if draw.count("xfb_draw_may_skip(g_xfb.active != 0, g_xfb.began)") < 3:
        raise SystemExit("vk_draw.cpp: a pipeline-not-ready skip is not guarded by xfb_draw_may_skip")
    need("switches.def", sw, ["SW(RX_VK_XFB_KEEP_COUNT, kill, bool,"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="xfb-keep-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "xfb-keep"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_xfb_keep_count.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("xfb keep-count slot flags pass")


if __name__ == "__main__":
    main()
