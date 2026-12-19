"""Pool-scoped shader answers and runtime program-selection memos; no GPU/game.

Cuts the production answer helpers, Env's type/format methods and program_for
with tests/srccut.py. A/B/A uses the same raw handle, local ID, global slot
version and bind_gen: neither the per-slot answer memo nor either program memo
may reuse another pool's answer. Also checks integer formats and invalidation.
Portable variant hashes are not changed by the production patch.

Run: python -I -B tests/test_shader_pool_resolution.py --cxx clang++
Optional: --source-ref HEAD --case answers (the pre-fix behavioral failure).
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL_ARGS = ["--cxx", "{cxx}"]
sys.path.insert(0, str(ROOT / "tests"))
from compiler_command import parse_compiler
from srccut import block

FIXTURE = r'''
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
using u32 = uint32_t;
using VkFormat = int;
struct nvn_pool_trace { uint64_t cookie = 0; };
struct nvn_tex_desc { int target = 0, format = 999; };
struct nvn_tex { nvn_tex_desc d; uint8_t depth_stencil_mode = 0; };
struct nvn_view { bool set_target = false, set_format = false; int target = 0, format = 0;
    bool set_depth_stencil = false; uint8_t ds_mode = 0; };
static inline int nvn_depth_stencil_mode(const nvn_tex* t, const nvn_view* v) {
    if (v && v->set_depth_stencil) return (int)v->ds_mode;
    return t ? (int)t->depth_stencil_mode : 0;
}
enum { NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL = 1 };
namespace Shader {
enum class TextureType : uint8_t { Color2D=0, Color1D=1, Color3D=2, ColorArray1D=3,
    ColorArray2D=4, Color2DRect=5, ColorCube=6, ColorArrayCube=7, Buffer=8 };
}
enum { NVN_TEXTURE_TARGET_1D=1, NVN_TEXTURE_TARGET_3D=2, NVN_TEXTURE_TARGET_1D_ARRAY=3,
       NVN_TEXTURE_TARGET_2D_ARRAY=4, NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY=5,
       NVN_TEXTURE_TARGET_RECTANGLE=6, NVN_TEXTURE_TARGET_CUBEMAP=7,
       NVN_TEXTURE_TARGET_CUBEMAP_ARRAY=8, NVN_TEXTURE_TARGET_BUFFER=9 };
@FORMATS@
struct Format { int format; };
Format vk_format(int f) { return {f}; }
namespace mkwvk {
struct Registration { nvn_tex tex; nvn_view view; bool has_view; };
std::unordered_map<uint64_t, std::unordered_map<int, Registration>> registrations;
std::unordered_map<int, Registration> legacy;
uint32_t versions[1 << 20]{};
uint32_t texture_slot_version(int id) { return id >= 0 && id < (1<<20) ? versions[id] : 0; }
void put(const nvn_pool_trace& p, int id, nvn_tex t, const nvn_view* v = nullptr) {
    Registration r{t,v ? *v : nvn_view{},v!=nullptr};
    registrations[p.cookie][id]=r; legacy[id]=r;
}
bool texture_of(const nvn_pool_trace& p, int id, nvn_tex* t, nvn_view* v, bool* hv) {
    auto pool=registrations.find(p.cookie);
    if (pool==registrations.end()) return false;
    auto entry=pool->second.find(id);
    if (entry==pool->second.end()) return false;
    *t=entry->second.tex; *v=entry->second.view; *hv=entry->second.has_view; return true;
}
bool texture_of(int id, nvn_tex* t, nvn_view* v, bool* hv) {
    auto entry=legacy.find(id);
    if (entry==legacy.end()) return false;
    *t=entry->second.tex; *v=entry->second.view; *hv=entry->second.has_view; return true;
}
@TEXTURE_TYPE@
@HANDLE_TYPE@
@INTEGER@
@ANSWER@
struct NvnState {
    nvn_pool_trace trace_tex_pool;
    bool has_prog = true;
    struct Prog {
        uint64_t serial = 17;
        uint32_t nstage = 0, magic = 0;
        struct Data { uint64_t data = 0, control = 0; } sd[6];
    } prog;
    uint64_t bind_gen = 100, tex_gen[8]{0,100};
    uint32_t vattr[16]{};
    int nvattr = 0;
    uint32_t handle = 0x1010039f;
};
using nvn_prog = NvnState::Prog;
struct Forced { uint8_t answer(uint32_t, uint8_t, uint8_t plain) { return plain; } };
Forced* forced = nullptr;
uint8_t question_answer(uint8_t live) { return live; }
struct BaseEnv {
    virtual Shader::TextureType ReadTextureType(u32) = 0;
    virtual bool IsTexturePixelFormatInteger(u32) = 0;
    virtual ~BaseEnv() = default;
};
struct Env : BaseEnv {
    const NvnState& s;
    int texture_questions = 0;
    explicit Env(const NvnState& state): s(state) {}
@ENV_TYPE@
@ENV_INTEGER@
};
constexpr int kNvnStages=8;
struct Descriptor { uint32_t handle_program=~0U, cbuf_index=2, secondary_cbuf_index=2; bool has_secondary=false; };
struct Stage { int nvn_stage=1; struct Info { std::vector<Descriptor> texture_descriptors, image_descriptors; } info; };
struct Program {
    struct Answer { uint16_t stage=0, desc=0; uint8_t type=0; bool image=false; };
    std::atomic<bool> ready{true};
    bool failed=false;
    std::vector<Answer> answers;
    std::vector<Stage> stages;
};
enum class ProgramKind { Graphics, Compute, Mesh };
template<class K, class V> using FlatMap = std::unordered_map<K,V>;
uint32_t answer_handle(const NvnState& s, const Program&, const Program::Answer&) { return s.handle; }
@PICK@
@PICK_INPUTS@
@HANDLES@
@PROG_SAME@
@STAGE_SIG@
@STAGE_MASK@
@PROG_FAST@
thread_local ProgFast prog_fast[2];
thread_local FlatMap<uint64_t, Pick> picks;
namespace program_hooks { struct Table { uint64_t curves_hash; }; }
const program_hooks::Table* program_hooks_now() { return nullptr; }
uint64_t registrations_generation() { return 9; }
uint64_t ub_generation() { return 5; }
uint64_t turf_program_key(uint64_t key, bool) { return key; }
void logf(const char*, ...) {}
Program pa, pb;
int pick_calls=0;
const Program* program_pick(const NvnState& s, ProgramKind, const uint8_t[8], bool) {
    ++pick_calls; return s.trace_tex_pool.cookie==1 ? &pa : &pb;
}
const Program* mesh_program_for(const NvnState& s, const uint8_t ct[8], bool actor) {
    return program_pick(s,ProgramKind::Mesh,ct,actor);
}
bool still_valid(const NvnState&, const Program&) { return false; }
@PROGRAM_FOR@
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL:%d %s\n",__LINE__,#x); return 1; } } while(0)
int main(int argc,char** argv) {
    using namespace mkwvk;
    const nvn_pool_trace a{1}, b{0x100000001ull};
    nvn_tex ta{}, tb{};
    ta.d.target=0; tb.d.target=NVN_TEXTURE_TARGET_2D_ARRAY; tb.d.format=VK_FORMAT_R32_UINT;
    const int id=927;
    put(a,id,ta); put(b,id,tb); versions[id]=1;
    const uint32_t handle=0x1010039f;
    NvnState qa{}, qb{}; qa.trace_tex_pool=a; qb.trace_tex_pool=b;
    const char* which=argc>1 ? argv[1] : "answers";
    if (!std::strcmp(which,"answers")) {
        CHECK(texture_answer(a,handle)==(uint8_t)Shader::TextureType::Color2D);
        CHECK(texture_answer(b,handle)==((uint8_t)Shader::TextureType::ColorArray2D | 0x80));
        CHECK(texture_answer(a,handle)==(uint8_t)Shader::TextureType::Color2D);
        CHECK(texture_answer(a,0)==0xff);
        nvn_view view{}; view.set_target=true; view.target=NVN_TEXTURE_TARGET_3D;
        view.set_format=true; view.format=VK_FORMAT_R32_UINT;
        put(a,id,ta,&view); ++versions[id];
        CHECK(texture_answer(a,handle)==((uint8_t)Shader::TextureType::Color3D | 0x80));
    } else if (!std::strcmp(which,"env")) {
        Env ea(qa), eb(qb);
        CHECK(ea.ReadTextureType(handle)==Shader::TextureType::Color2D);
        CHECK(eb.ReadTextureType(handle)==Shader::TextureType::ColorArray2D);
        CHECK(!ea.IsTexturePixelFormatInteger(handle) && eb.IsTexturePixelFormatInteger(handle));
        CHECK(ea.texture_questions==2 && eb.texture_questions==2);
        // A depth-stencil target read through its stencil plane is an integer sampler; the depth plane is not.
        nvn_tex ds{}; ds.d.format=VK_FORMAT_D32_SFLOAT_S8_UINT;
        const int did=928; put(a,did,ds); versions[did]=1;
        CHECK(!ea.IsTexturePixelFormatInteger(0x101003a0));
        nvn_view dv{}; dv.set_format=true; dv.format=VK_FORMAT_D32_SFLOAT_S8_UINT;
        dv.set_depth_stencil=true; dv.ds_mode=NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL;
        put(a,did,ds,&dv); ++versions[did];
        CHECK(ea.IsTexturePixelFormatInteger(0x101003a0));
        dv.set_depth_stencil=false; put(a,did,ds,&dv); ++versions[did];
        CHECK(!ea.IsTexturePixelFormatInteger(0x101003a0));
        nvn_tex ds2{}; ds2.d.format=VK_FORMAT_D24_UNORM_S8_UINT; ds2.depth_stencil_mode=NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL;
        put(a,did,ds2); ++versions[did];
        CHECK(ea.IsTexturePixelFormatInteger(0x101003a0));
    } else {
        pa.answers.push_back({}); pb.answers.push_back({});
        Stage st; st.info.texture_descriptors.push_back({}); pa.stages.push_back(st); pb.stages.push_back(st);
        uint8_t ct[8]{};
        const bool pick_only=!std::strcmp(which,"pick");
        CHECK(program_for(qa,ProgramKind::Graphics,ct,false)==&pa);
        if (pick_only) prog_fast[0].on=prog_fast[1].on=false;
        CHECK(program_for(qb,ProgramKind::Graphics,ct,false)==&pb);
        if (pick_only) prog_fast[0].on=prog_fast[1].on=false;
        CHECK(program_for(qa,ProgramKind::Graphics,ct,false)==&pa);
        CHECK(pick_calls==(pick_only ? 3 : 2));
        // The same discrimination must hold for variants with no recorded texture answers.
        pa.answers.clear(); pb.answers.clear();
        picks.clear(); prog_fast[0].on=prog_fast[1].on=false;
        CHECK(program_for(qa,ProgramKind::Graphics,ct,false)==&pa);
        prog_fast[0].on=prog_fast[1].on=false;
        CHECK(program_for(qb,ProgramKind::Graphics,ct,false)==&pb);
    }
    std::printf("PASS: shader pool resolution %s\n",which);
}
'''


def build_fixture(source):
    markers = {
        "TEXTURE_TYPE": "Shader::TextureType texture_type(int target) {",
        "HANDLE_TYPE": "Shader::TextureType handle_texture_type(",
        "INTEGER": "bool handle_is_integer(",
        "ANSWER": "uint8_t texture_answer(",
        "ENV_TYPE": "Shader::TextureType ReadTextureType(u32 handle)",
        "ENV_INTEGER": "bool IsTexturePixelFormatInteger(u32 handle)",
        "PICK": "struct Pick {", "PICK_INPUTS": "uint64_t pick_inputs(",
        "HANDLES": "void answer_handles(", "PROG_SAME": "bool prog_same(",
        "STAGE_SIG": "uint64_t prog_stage_sig(", "STAGE_MASK": "uint32_t answer_stage_mask(",
        "PROG_FAST": "struct ProgFast {", "PROGRAM_FOR": "const Program* program_for(",
    }
    pieces = {key: block(source, marker) for key, marker in markers.items()}
    for key in ("PICK", "PROG_FAST"):
        pieces[key] += ";"
    if "Shader::TextureType handle_texture_type(const nvn_pool_trace&" not in source:
        pieces["HANDLE_TYPE"] += "\nShader::TextureType handle_texture_type(const nvn_pool_trace&, uint32_t h) { return handle_texture_type(h); }"
        pieces["INTEGER"] += "\nbool handle_is_integer(const nvn_pool_trace&, uint32_t h) { return handle_is_integer(h); }"
        pieces["ANSWER"] += "\nuint8_t texture_answer(const nvn_pool_trace&, uint32_t h) { return texture_answer(h); }"
    format_names = sorted(set(re.findall(r"case (VK_FORMAT_[A-Z0-9_]+)", pieces["INTEGER"])) |
                          {"VK_FORMAT_D32_SFLOAT_S8_UINT", "VK_FORMAT_D24_UNORM_S8_UINT"})
    pieces["FORMATS"] = "enum { " + ", ".join(f"{name}={100+i}" for i,name in enumerate(format_names)) + " };"
    fixture = FIXTURE
    for key, piece in pieces.items():
        fixture = fixture.replace("@"+key+"@",piece)
    return fixture


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cxx", default="clang++")
    ap.add_argument("--source-ref")
    ap.add_argument("--case", choices=["answers","env","fast","pick"])
    args = ap.parse_args()
    if args.source_ref:
        source = subprocess.check_output(["git","-C",str(ROOT),"show",args.source_ref+":gpu/vk/vk_shader.cpp"],encoding="utf-8")
    else:
        source = (ROOT / "gpu/vk/vk_shader.cpp").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="shader-pool-resolution-") as td:
        cpp, exe = Path(td) / "test.cpp", Path(td) / ("test.exe" if os.name=="nt" else "test")
        cpp.write_text(build_fixture(source),encoding="utf-8")
        subprocess.run([*parse_compiler(args.cxx), *(["-static"] if os.name=="nt" else []),
                        "-std=c++20","-Wall","-Wextra","-Werror",str(cpp),"-o",str(exe)],check=True)
        for case in [args.case] if args.case else ["answers","env","fast","pick"]:
            subprocess.run([str(exe),case],check=True,timeout=20)


if __name__ == "__main__":
    main()
