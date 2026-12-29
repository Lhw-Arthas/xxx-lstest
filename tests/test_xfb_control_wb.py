"""Transform feedback control word write-out (gpu/vk/vk_draw.cpp, RX_VK_XFB_CONTROL_WB).

Checks that the frame's transform-feedback section writes its byte count into the game's control word in guest memory
at End/Pause (NVN's semantics, as the reference runtime does): the copy comes after vkCmdEndTransformFeedbackEXT, copies
4 bytes from the private counter slot into the control word's binding (written, so it lands in the mirror and the
submission's write-back puts it in guest memory), stamps the control page for the GPU write, and is behind the
RX_VK_XFB_CONTROL_WB switch (default on). Also compiles and runs the switch's env truth table.

python -I -B tests/test_xfb_control_wb.py [--cxx g++]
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
    need("vk_draw.cpp", draw, ['static bool xfb_control_wb_on() { return env_on_or("RX_VK_XFB_CONTROL_WB", 1); }'])
    body = block(draw, "void game_xfb_end_in_pass(VkCommandBuffer cmd) {")
    need("vk_draw.cpp: game_xfb_end_in_pass", body, [
        "game_xfb_end_fn(cmd, 0, 1, &cb, &off);",
        "xfb_control_wb_on()",
        "gpu_buffer_bind(g_xfb.counter_addr, 4, true)",
        "c.srcOffset = (VkDeviceSize)g_xfb.cur * kGameXfbSlotBytes;",
        "c.size = 4;",
        "vkCmdCopyBuffer(cmd, g_xfb.counter_buf, dst.buffer, 1, &c);",
        "memory_stamp_gpu(g, 4);",
    ])
    order = ["game_xfb_end_fn(cmd, 0, 1, &cb, &off);", "xfb_control_wb_on()", "vkCmdCopyBuffer(cmd, g_xfb.counter_buf",
             "memory_stamp_gpu(g, 4);"]
    at = -1
    for token in order:
        nxt = body.find(token, at + 1)
        if nxt < 0:
            raise SystemExit("vk_draw.cpp: game_xfb_end_in_pass is missing or reorders: " + token)
        at = nxt
    # (the copy path has a barrier before and after it, and counter_addr is checked so an unarmed section copies nothing)
    need("vk_draw.cpp: game_xfb_end_in_pass", body, [
        'full_barrier(cmd, "barrier (transform feedback control word)");',
        "g_xfb.counter_buf && g_xfb.counter_addr && g_xfb.cur < kGameXfbSlots && xfb_control_wb_on()",
    ])
    need("switches.def", sw, ["SW(RX_VK_XFB_CONTROL_WB, kill, bool,"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="xfb-control-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "xfb-control"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_xfb_control_wb.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("transform feedback control word write-out passes")


if __name__ == "__main__":
    main()
