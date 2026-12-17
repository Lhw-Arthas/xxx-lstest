"""Replay still executes a graphics draw with rasterizer discard enabled, preserving vertex/mesh shader side effects.

Cuts the actual NOP_DRAW handlers out of gpu/vk/vk_replay.cpp and compiles them with a small fake draw() counter. This
checks replay dispatch only: it does not model the Vulkan driver's discard behavior or prove XC3 uses each path.

    python -I -B tests/test_vk_raster_discard_draw.py [--cxx clang++]
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "gpu" / "vk" / "vk_replay.cpp"

FIXTURE = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
enum : int { NOP_DRAW = 1, NOP_DRAW_IDX, NOP_DRAW_INDIRECT, NOP_DRAW_MESH };
struct nvn_p_draw { int prim = 3; int first = 0; int count = 12; int base_instance = 0; int instances = 1; };
struct nvn_p_draw_idx { int prim = 3; int itype = 2; int count = 12; int base_vertex = 0; int base_instance = 0; int instances = 1; int ibuf = 0; };
struct nvn_p_draw_indirect { int prim = 3; bool indexed = false; int itype = 2; int indirect = 0; int count_addr = 0; int max = 1; int stride = 0; int ibuf = 0; };
struct nvn_p_draw_mesh { int kind = 0; int x = 0; int y = 1; int z = 1; int indirect = 0; int count_addr = 0; int max = 1; int stride = 0; };
struct NvnState { bool render_enabled = true, raster_discard = false; int samples_passed = 0; };
struct DrawArgs { int prim = 0, first = 0, count = 0, base_instance = 0, instances = 0, base_vertex = 0, itype = 0, ibuf = 0; bool indexed = false, indirect = false, mesh = false; int count_addr = 0, max = 0, stride = 0, first_task = 0; int groups[3] = {}; const uint8_t* op = nullptr; };
template<class T> T payload(const uint8_t*, uint32_t) { return T{}; }
void occ_take(NvnState&, DrawArgs&) {}
int draw_calls = 0, discarded_draw_calls = 0;
void draw(int, NvnState& s, const DrawArgs&) { ++draw_calls; if (s.raster_discard) ++discarded_draw_calls; }
void logf(const char*, ...) {}
bool dump_on() { return false; }
int run(int op, bool enabled, bool discard) {
    NvnState s; s.render_enabled = enabled; s.raster_discard = discard;
    const uint8_t* p = nullptr; const uint8_t* a = nullptr; uint32_t avail = 0; int cmd = 0;
    switch (op) {
        %CASES%
        default: break;
    }
    return s.samples_passed;
}
int main() {
    for (int op = NOP_DRAW; op <= NOP_DRAW_MESH; ++op) {
        draw_calls = discarded_draw_calls = 0;
        run(op, true, true);
        CHECK(draw_calls == 1 && discarded_draw_calls == 1);
        draw_calls = discarded_draw_calls = 0;
        run(op, true, false);
        CHECK(draw_calls == 1 && discarded_draw_calls == 0);
        run(op, false, true);
        CHECK(draw_calls == 1); // render-enable false does not add a second draw
    }
    std::puts("PASS: all direct, indexed, indirect and mesh replay handlers preserve draws under rasterizer discard");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    replay = REPLAY.read_text(encoding="utf-8")
    cases = "\n".join(block(replay, "case NOP_DRAW" + ("_" + suffix if suffix else "") + ": {") for suffix in ("", "IDX", "INDIRECT", "MESH"))
    src = FIXTURE.replace("%CASES%", cases)
    with tempfile.TemporaryDirectory(prefix="vk-raster-discard-") as tmp:
        cpp = Path(tmp) / "replay.cpp"
        exe = Path(tmp) / ("replay.exe" if __import__("os").name == "nt" else "replay")
        cpp.write_text(src, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
