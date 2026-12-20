"""NVN color logic op in graphics pipelines (gpu/vk/draw_key.h logic_op_active, logic_op_enabled, configure_logic_op; no GPU).

The light-list shaders write one bit per light to an integer target and depend on NVN's logic op OR to accumulate the mask
into the target. The pipeline must enable Vulkan's logic op for those draws, with blending off on every attachment (Vulkan
has no blend with a logic op), and leave every other draw as it was: COPY and the unset 0 do not enable it.

python -I -B tests/test_logic_op.py [--cxx g++] [--headers <Vulkan headers>]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

RUN_ALL_ARGS = ["--cxx", "{cxx}", "--headers", "{vulkan_headers}"]

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default="g++")
    p.add_argument("--headers", type=Path, help="the Vulkan headers, where the compiler does not find them itself")
    a = p.parse_args()
    draw = (ROOT / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    key = (ROOT / "gpu" / "vk" / "draw_key.h").read_text(encoding="utf-8")
    if '#include "draw_key.h"' not in draw:
        raise SystemExit("vk_draw.cpp does not include draw_key.h: the checks below are not what a draw runs")
    for fn in ("inline void configure_logic_op(", "inline bool logic_op_enabled("):
        if fn not in key:
            raise SystemExit("draw_key.h is missing " + fn)
    if "configure_logic_op(s.color.logic_op, dev.features.logicOp" not in draw:
        raise SystemExit("build_graphics does not configure its colour blend state with the draw's logic op")
    if "logic_op_enabled(s.color.logic_op, dev.features.logicOp)" not in draw:
        raise SystemExit("dynamic_state does not turn blending off for an active logic op")
    fixture = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); std::exit(1); } } while (0)
#include "draw_key.h"
using namespace mkwvk;

static void check_enabled(uint32_t op, bool supported, bool want) {
    CHECK(logic_op_active(op) == (op != 0 && op != 3));
    CHECK(logic_op_enabled(op, supported) == want);
}

static void check_configure(uint32_t op, bool supported, int n, bool want_on, VkLogicOp want_op) {
    VkPipelineColorBlendAttachmentState cb[8]{};
    for (int i = 0; i < 8; i++) cb[i].blendEnable = (i & 1) ? VK_TRUE : VK_FALSE;
    const VkPipelineColorBlendAttachmentState before[8] = {
        cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]};
    VkPipelineColorBlendStateCreateInfo bs{};
    bs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    configure_logic_op(op, supported, n, cb, bs);
    CHECK(bs.sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
    CHECK(bs.logicOpEnable == (want_on ? VK_TRUE : VK_FALSE));
    CHECK(bs.logicOp == want_op);
    for (int i = 0; i < 8; i++) {
        if (want_on && i < n) CHECK(cb[i].blendEnable == VK_FALSE);
        else CHECK(cb[i].blendEnable == before[i].blendEnable);
    }
}

int main() {
    // NVN's numbers are Vulkan's: CLEAR=0, AND=1, COPY=3, OR=7, SET=15.
    CHECK(NVN_LOGIC_OP_CLEAR == 0 && NVN_LOGIC_OP_COPY == 3 && NVN_LOGIC_OP_OR == 7 && NVN_LOGIC_OP_SET == 15);
    CHECK((int)VK_LOGIC_OP_OR == NVN_LOGIC_OP_OR && (int)VK_LOGIC_OP_SET == NVN_LOGIC_OP_SET);

    check_enabled(NVN_LOGIC_OP_CLEAR, true, false);
    check_enabled(NVN_LOGIC_OP_COPY, true, false);
    check_enabled(NVN_LOGIC_OP_OR, true, true);
    check_enabled(NVN_LOGIC_OP_OR, false, false);
    check_enabled(NVN_LOGIC_OP_AND, true, true);
    check_enabled(NVN_LOGIC_OP_SET, true, true);

    // Active OR on a 2-target light-list pass: logic op on, both targets' blending off.
    check_configure(NVN_LOGIC_OP_OR, true, 2, true, VK_LOGIC_OP_OR);
    // Active SET too (the game may use any NVN logic op; they map one to one).
    check_configure(NVN_LOGIC_OP_SET, true, 1, true, VK_LOGIC_OP_SET);
    // COPY, unset 0, or a device without logicOp: the pipeline is as before, blending left as NVN asked.
    check_configure(NVN_LOGIC_OP_COPY, true, 2, false, VK_LOGIC_OP_COPY);
    check_configure(NVN_LOGIC_OP_CLEAR, true, 2, false, VK_LOGIC_OP_COPY);
    check_configure(NVN_LOGIC_OP_OR, false, 2, false, VK_LOGIC_OP_COPY);
    std::printf("PASS: logic op enables Vulkan's logic op with blending off, and only when active\n");
}
'''
    with tempfile.TemporaryDirectory(prefix="logic-op-") as tmp:
        cpp = Path(tmp) / "fixture.cpp"
        exe = Path(tmp) / "fixture"
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([a.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "gpu" / "vk"),
                        *(["-I", str(a.headers)] if a.headers else []), str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
