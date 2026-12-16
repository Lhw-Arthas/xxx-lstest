"""Fragment-only bind diagnostics survive normal XC3 startup bindings (mask 0xdf).

Cuts the actual NOP_BIND_PROGRAM replay case and compiles it with a fake guest reader/logger.
Checks that normal binds cannot exhaust the trace budget, that a fragment-only bind logs the
preceding vertex/compute bindings, and that the accumulated stages remain stable across repeated binds.
No game or GPU. This tests diagnostics, not a fix for the game's missing geometry.

python -I -B tests/test_program_bind_trace.py [--cxx clang++]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from compiler_command import parse_compiler
from srccut import block

FIXTURE = r'''
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstdarg>
#include <string>
#include <vector>
constexpr int NOP_BIND_PROGRAM = 1;
enum { NVN_SHADER_STAGE_ALL_GRAPHICS_BITS = 31, NVN_SHADER_STAGE_COMPUTE_BIT = 32,
       NVN_SHADER_STAGE_VERTEX_BIT = 1, NVN_SHADER_STAGE_FRAGMENT_BIT = 2 };
struct nvn_stage_data { uint64_t data, control; };
struct nvn_prog { uint32_t magic = 0, nstage = 0; nvn_stage_data sd[6]{}; uint64_t serial = 0; };
struct nvn_p_bind_program { const nvn_prog* prog; int32_t stages; };
struct NvnState { nvn_prog prog{}; bool has_prog = false; uint64_t bind_gen = 0; };
struct Host {
    bool gpu_read(uint64_t a, void* out, uint64_t n) {
        if (!a) return false;
        std::memcpy(out, reinterpret_cast<const void*>(a), static_cast<size_t>(n));
        return true;
    }
} host_object;
auto* host = &host_object;
std::vector<std::string> lines;
void logf(const char* fmt, ...) {
    char text[1024]; va_list args; va_start(args, fmt);
    std::vsnprintf(text, sizeof text, fmt, args); va_end(args); lines.emplace_back(text);
}
uint64_t texture_frame_no() { return 123; }
template<class T> T payload(const void* a, size_t) { return *static_cast<const T*>(a); }
void apply(NvnState& s, const nvn_p_bind_program& bind) {
    const void* a = &bind; size_t avail = sizeof bind;
    switch (NOP_BIND_PROGRAM) { @CASE@ }
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)
bool contains(const char* s) { for (const auto& l : lines) if (l.find(s) != std::string::npos) return true; return false; }
int main() {
    uint8_t vertex[0x60]{}, fragment[0x60]{}, compute[0x60]{};
    uint16_t st = 0; std::memcpy(vertex + 0x56, &st, 2);
    st = 1; std::memcpy(fragment + 0x56, &st, 2);
    st = 5; std::memcpy(compute + 0x56, &st, 2);
    nvn_prog gfx{}, fs{}, cs{};
    gfx.serial = 0xabc; gfx.nstage = 2;
    gfx.sd[0] = {1, reinterpret_cast<uint64_t>(vertex)};
    gfx.sd[1] = {2, reinterpret_cast<uint64_t>(fragment)};
    fs.serial = 0xdef; fs.nstage = 1; fs.sd[0] = gfx.sd[1];
    cs.serial = 0x123; cs.nstage = 1; cs.sd[0] = {3, reinterpret_cast<uint64_t>(compute)};
    NvnState s;
    for (int i = 0; i < 100; ++i) apply(s, {&gfx, 0xdf});
    CHECK(lines.empty());  // The old trace consumed all 24 entries here.
    CHECK(s.bind_gen == 1 && s.prog.serial == gfx.serial && s.has_prog);
    apply(s, {&cs, 0x20});
    apply(s, {&fs, 2});
    CHECK(contains("fragment-only BindProgram"));
    CHECK(contains("mask=0x2"));
    CHECK(contains("incoming def stages=0x2"));
    CHECK(contains("program abc"));  // Still visible despite the compute bind between graphics and FS.
    CHECK(contains("program 123"));
    CHECK(s.bind_gen == 2 && s.prog.nstage == 3 && s.prog.sd[0].data == 1 && s.prog.sd[1].data == 2 &&
          s.prog.sd[2].data == 3 && s.has_prog);
    const size_t first = lines.size();
    for (int i = 0; i < 100; ++i) apply(s, {&fs, 2});
    CHECK(lines.size() > first && lines.size() < 250);  // Bounded output, without dropping the first relevant bind.
    CHECK(s.bind_gen == 2);
    apply(s, {nullptr, 2});
    CHECK(s.has_prog && s.prog.nstage == 2 && s.prog.sd[0].data == 1 && s.prog.sd[1].data == 3 && s.bind_gen == 3);
    std::puts("PASS: startup binds preserve trace budget; fragment-only bind history is visible; merged stages remain stable");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    src = ROOT / "gpu/vk/vk_replay.cpp"
    case = block(src.read_text(encoding="utf-8"), "case NOP_BIND_PROGRAM: {", str(src))
    with tempfile.TemporaryDirectory(prefix="program-bind-trace-") as tmp:
        cpp, exe = Path(tmp) / "fixture.cpp", Path(tmp) / "fixture.exe"
        cpp.write_text(FIXTURE.replace("@CASE@", case), encoding="utf-8")
        subprocess.run([*parse_compiler(args.cxx), *(["-static"] if sys.platform == "win32" else []), "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-error=sign-compare", str(cpp), "-o", str(exe)], check=True)
        return subprocess.run([str(exe)], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
