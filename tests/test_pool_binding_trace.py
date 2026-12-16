"""Run the real final-binding trace logger with typed stand-ins; no game or GPU.

Checks F9/program/environment gates, actual descriptor values, unknown origins,
1024-byte log-line limits and the per-frame budget. Source is cut from vk_draw.cpp.
Run: python -I -B tests/test_pool_binding_trace.py [--cxx clang++]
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

FIXTURE = r'''
#include "gpu/vk/pool_trace.h"
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace mkwvk;
struct NvnState { nvn_pool_trace trace_tex_pool{}, trace_samp_pool{}; };
struct Program { uint64_t key=0xc2af664cf280cafaull, variant=9; };
struct Stage { int nvn_stage=1; };
struct Texture { uint32_t id=71, width=64, height=64; uint64_t gpu=0x900000; int format=145; };
struct VkDescriptorImageInfo { void* sampler; void* imageView; int imageLayout; };
std::vector<std::string> lines;
int queries=0;
bool dumping=true, known=true;
uint64_t frame_no=1;
bool env_on(const char* name) { const char* v=std::getenv(name); return v && std::strcmp(v,"0"); }
bool dump_on() { return dumping; }
int dump_seq() { return 885; }
uint64_t texture_frame_no() { return frame_no; }
void logf(const char* fmt, ...) {
    char line[1024]; va_list args; va_start(args,fmt); std::vsnprintf(line,sizeof line,fmt,args); va_end(args);
    lines.emplace_back(line);
}
void registration_pool_trace(bool sampler, const nvn_pool_trace& pool, uint32_t,
                             pool_trace::Entry* expected, pool_trace::Entry* winner, uint64_t* dropped) {
    ++queries;
    *expected={}; *winner={};
    expected->known=winner->known=known;
    expected->pool=pool; winner->pool=pool; winner->pool.cookie=2;
    expected->serial=11; winner->serial=12;
    expected->gpu=0x800000; winner->gpu=0x900000;
    expected->width=1280; expected->height=720; winner->width=winner->height=64;
    expected->format=0x25; winner->format=0x4e;
    expected->fingerprint=1; winner->fingerprint=2;
    if (sampler) winner->fingerprint=expected->fingerprint;
    *dropped=0;
}
@LOGGER@
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL:%d %s\n",__LINE__,#x); return 1; } } while (0)
int main(int argc,char** argv) {
    NvnState state{}; state.trace_tex_pool={0x7000,1,0x100000,2048,0}; state.trace_samp_pool={0x8000,3,0x200000,256,1};
    Program program{}; Stage stage{}; Texture texture{};
    const VkDescriptorImageInfo image{reinterpret_cast<void*>(0x5678),reinterpret_cast<void*>(0x1234),5};
    auto log=[&] { log_pool_descriptor(state,program,stage,8,0,2,0x20,0x00100011,image,&texture,true); };
    if (argc>1 && std::strcmp(argv[1],"off")==0) {
        log(); CHECK(lines.empty() && !queries); return 0;
    }
    dumping=false; log(); CHECK(lines.empty() && !queries);
    dumping=true; program.key=0; log(); CHECK(lines.empty() && !queries);
    program.key=0xc2af664cf280cafaull; log();
    CHECK(lines.size()==2 && queries==2);
    CHECK(lines[0].find("binding 8[0] c2+0x20 handle 00100011 slot 17 sampler 1")!=std::string::npos);
    CHECK(lines[0].find("cross-pool-diff 1 dropped 0")!=std::string::npos);
    CHECK(lines[1].find("texture #71 gpu 900000 64x64 vkfmt 145")!=std::string::npos);
    char pointers[100];
    std::snprintf(pointers,sizeof pointers,"sampler %p view %p layout 5",image.sampler,image.imageView);
    CHECK(lines[1].find(pointers)!=std::string::npos);
    CHECK(lines[1].find("cross-pool-diff 0 dropped 0")!=std::string::npos);
    known=false; log();
    CHECK(lines[2].find("expected known 0")!=std::string::npos);
    CHECK(lines[2].find("cross-pool-diff 0 dropped 0")!=std::string::npos);
    for(int i=0;i<1000;++i) log();
    CHECK(lines.size()==256 && queries==256);
    ++frame_no; log(); CHECK(lines.size()==258 && queries==258);
    for (const auto& line:lines) CHECK(line.size()<1023 && line.find("dropped 0")!=std::string::npos);
    std::puts("PASS: F9/program/off gates, exact final descriptor, unknown origins, line lengths and frame budget");
}
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx",default="clang++")
    a=p.parse_args()
    source=(ROOT/"gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    fixture=FIXTURE.replace("@LOGGER@",block(source,"void log_pool_descriptor("))
    with tempfile.TemporaryDirectory(prefix="pool-binding-trace-") as tmp:
        cpp=Path(tmp)/"test.cpp"
        exe=Path(tmp)/("test.exe" if os.name=="nt" else "test")
        cpp.write_text(fixture,encoding="utf-8")
        subprocess.run([*parse_compiler(a.cxx),*(["-static"] if os.name=="nt" else []),"-std=c++20",
                        "-Wall","-Wextra","-Werror","-I"+str(ROOT),str(cpp),"-o",str(exe)],check=True)
        for switch in ("0","1"):
            env=dict(os.environ,RX_VK_POOL_TRACE=switch)
            subprocess.run([str(exe),"off" if switch=="0" else "on"],env=env,check=True,timeout=15)

if __name__=="__main__": main()
