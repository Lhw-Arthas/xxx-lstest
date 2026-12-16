"""A stage-masked BindProgram retains previously bound shader stages.

NVN binds programs per stage: vertex mask 0x1 followed by fragment mask 0x2 leaves both bound.
This cuts the actual NOP_BIND_PROGRAM replay case and checks its resulting stage set, with a fake
GPU reader. No game or GPU.

python -I -B tests/test_program_bind_merge.py [--cxx clang++]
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
enum { NOP_BIND_PROGRAM = 1, NVN_SHADER_STAGE_ALL_GRAPHICS_BITS = 31, NVN_SHADER_STAGE_COMPUTE_BIT = 32,
       NVN_SHADER_STAGE_VERTEX_BIT = 1, NVN_SHADER_STAGE_FRAGMENT_BIT = 2 };
struct nvn_stage_data { uint64_t data, control; };
struct nvn_prog { uint32_t magic = 0, nstage = 0; nvn_stage_data sd[6]{}; uint64_t serial = 0; };
struct nvn_p_bind_program { const nvn_prog* prog; int32_t stages; };
struct NvnState { nvn_prog prog{}; bool has_prog = false; uint64_t bind_gen = 0; };
struct Host { bool gpu_read(uint64_t a, void* out, uint64_t n) {
    if (!a) return false; std::memcpy(out, reinterpret_cast<const void*>(a), static_cast<size_t>(n)); return true;
} } host_object;
auto* host = &host_object;
std::vector<std::string> lines;
void logf(const char* fmt, ...) { char text[1024]; va_list ap; va_start(ap,fmt); std::vsnprintf(text,sizeof text,fmt,ap); va_end(ap); lines.emplace_back(text); }
uint64_t texture_frame_no() { return 1; }
template<class T> T payload(const void* a, size_t) { return *static_cast<const T*>(a); }
void apply(NvnState& s, const nvn_p_bind_program& bind) {
    const void* a = &bind; size_t avail = sizeof bind;
    switch (NOP_BIND_PROGRAM) { @CASE@ }
}
uint32_t stages(const nvn_prog& p) {
    uint32_t out = 0;
    for (uint32_t i = 0; i < p.nstage && i < 6; ++i) {
        uint16_t st = 0xffff;
        if (p.sd[i].control && host->gpu_read(p.sd[i].control + 0x56, &st, 2) && st < 32) out |= 1u << st;
    }
    return out;
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    uint8_t vctl[0x60]{}, fctl[0x60]{}; uint16_t v=0, f=1;
    std::memcpy(vctl+0x56,&v,2); std::memcpy(fctl+0x56,&f,2);
    nvn_prog vp{}, fp{}; vp.serial=10; vp.nstage=1; vp.sd[0]={100,reinterpret_cast<uint64_t>(vctl)};
    fp.serial=11; fp.nstage=1; fp.sd[0]={200,reinterpret_cast<uint64_t>(fctl)};
    NvnState s{};
    apply(s,{&vp,1}); CHECK(s.has_prog && stages(s.prog)==1u);
    apply(s,{&fp,2});
    CHECK(s.has_prog && s.prog.nstage==2 && stages(s.prog)==3u);
    CHECK(s.prog.sd[0].data==100 && s.prog.sd[1].data==200);
    CHECK(s.prog.serial != vp.serial && s.prog.serial != fp.serial);
    CHECK(s.bind_gen==2);
    uint8_t v2ctl[0x60]{}; std::memcpy(v2ctl+0x56,&v,2);
    nvn_prog vp2{}; vp2.serial=12; vp2.nstage=1; vp2.sd[0]={300,reinterpret_cast<uint64_t>(v2ctl)};
    apply(s,{&vp2,1});
    CHECK(s.prog.nstage==2 && stages(s.prog)==3u && s.prog.sd[0].data==300 && s.prog.sd[1].data==200);
    apply(s,{nullptr,2});
    CHECK(s.has_prog && s.prog.nstage==1 && stages(s.prog)==1u && s.prog.sd[0].data==300);
    apply(s,{nullptr,1});
    CHECK(!s.has_prog && s.prog.nstage==0 && s.bind_gen==5);
    std::puts("PASS: stage-scoped binds accumulate, replace and unbind only selected stages");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    source = ROOT / "gpu/vk/vk_replay.cpp"
    case = block(source.read_text(encoding="utf-8"), "case NOP_BIND_PROGRAM: {", str(source))
    with tempfile.TemporaryDirectory(prefix="program-bind-merge-") as tmp:
        cpp, exe = Path(tmp) / "fixture.cpp", Path(tmp) / "fixture.exe"
        cpp.write_text(FIXTURE.replace("@CASE@", case), encoding="utf-8")
        cmd = [*parse_compiler(args.cxx), *( ["-static"] if sys.platform == "win32" else []),
               "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-error=sign-compare", str(cpp), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        return subprocess.run([str(exe)], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
