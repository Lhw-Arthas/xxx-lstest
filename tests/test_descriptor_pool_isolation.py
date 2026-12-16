"""Resolve two NVN pools with the same local IDs using the real vk_bank.cpp code.

Cuts production registrations, lookup, generation and release functions with
srccut; no renderer/GPU is needed. Checks full texture/view and sampler copies,
A/B/A selection, legacy isolation, slot bounds, texture release and pool reuse.
The old unscoped lookup signature is adapted only to run the same behavioral
assertions against the pre-fix source (it must fail, not fail to compile).

Run: python -I -B tests/test_descriptor_pool_isolation.py --cxx clang++
Optional: --bank-source PATH (a saved pre-fix vk_bank.cpp).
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
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
using namespace mkwvk;
void logf(const char*, ...) {}
bool env_on(const char*) { return false; }
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL:%d %s\n",__LINE__,#x); return 1; } } while (0)
@GLOBALS@
@FUNCTIONS@
bool get_tex(const nvn_pool_trace& pool, int id, nvn_tex* t, nvn_view* v, bool* hv) {
    (void)pool;
    return texture_of(@TEX_POOL@id,t,v,hv);
}
bool get_samp(const nvn_pool_trace& pool, int id, nvn_samp_par* p) {
    (void)pool;
    return sampler_of(@SAMP_POOL@id,p);
}
void drop_pool(const nvn_pool_trace& pool) { (void)pool; @DROP@ }
int main() {
    nvn_pool_trace a{0x1000,1,0x100000,40960,0}, b{0x2000,3,0x200000,2048,0};
    nvn_pool_trace sa{0x1100,2,0x110000,4096,1}, sb{0x2100,4,0x210000,2048,1};
    nvn_tex ta{}, tb{}, got{};
    ta.serial=2011; ta.gpu=0x72d2d3c000; ta.d.width=1280; ta.d.height=720; ta.d.levels=4; ta.d.format=0x25;
    tb.serial=16072; tb.gpu=0x72a5313200; tb.d.width=128; tb.d.height=128; tb.d.levels=1; tb.d.format=0x4e;
    nvn_view va{}, vb{}, view{}; bool hv=false;
    va.set_levels=1; va.base_level=2; va.nlevels=1;
    const int id=927;
    register_texture_copy(id,ta,&va,&a);
    CHECK(get_tex(a,id,&got,&view,&hv) && got.serial==ta.serial && hv && view.base_level==2);
    const auto v0=texture_slot_version(id);
    const auto g0=registrations_generation();
    register_texture_copy(id,tb,nullptr,&b);
    CHECK(texture_slot_version(id)!=v0 && registrations_generation()!=g0);
    // Captured failure: pool 1's 1280x720 G-buffer became pool 3's 128x128 material.
    CHECK(get_tex(a,id,&got,&view,&hv) && got.gpu==ta.gpu && got.d.width==1280 && hv && view.base_level==2);
    CHECK(get_tex(b,id,&got,&view,&hv) && got.gpu==tb.gpu && got.d.width==128 && !hv);
    CHECK(get_tex(a,id,&got,&view,&hv) && got.serial==2011);
    nvn_pool_trace unseen=a; unseen.cookie=99;
    CHECK(!get_tex(unseen,id,&got,&view,&hv));
    CHECK(!get_tex({},id,&got,&view,&hv)); // scoped entries never leak to legacy/unbound lookups
    register_texture_copy(id,tb,&vb,nullptr);
    CHECK(get_tex({},id,&got,&view,&hv) && got.serial==tb.serial && hv);
    CHECK(get_tex(a,id,&got,&view,&hv) && got.serial==ta.serial && view.base_level==2);
    register_texture_copy(5000,ta,nullptr,&a);
    register_texture_copy(5000,tb,nullptr,&b); // outside B, must not alias A
    CHECK(get_tex(a,5000,&got,&view,&hv) && got.serial==ta.serial);
    CHECK(!get_tex(b,5000,&got,&view,&hv));
    CHECK(!get_tex(a,-1,&got,&view,&hv));
    CHECK(!get_tex(a,1<<20,&got,&view,&hv));
    nvn_samp_par pa{}, pb{}, par{}; pa.ws=1; pa.lod_bias=-0.5f; pb.ws=2; pb.lod_bias=1.5f;
    register_sampler_copy(257,pa,&sa);
    register_sampler_copy(257,pb,&sb);
    CHECK(get_samp(sa,257,&par) && par.ws==1 && par.lod_bias==-0.5f);
    CHECK(get_samp(sb,257,&par) && par.ws==2 && par.lod_bias==1.5f);
    CHECK(!get_samp({},257,&par));
    const auto sg=sampler_registrations_generation();
    register_sampler_copy(257,pb,&sb);
    CHECK(sampler_registrations_generation()==sg); // same params in this pool: no global content change
    pb.ws=3; register_sampler_copy(257,pb,&sb);
    CHECK(sampler_registrations_generation()!=sg && get_samp(sa,257,&par) && par.ws==1);
    // Reverse serial index must retain both pools when one local ID is replaced.
    register_texture_copy(31,ta,nullptr,&a); register_texture_copy(31,ta,nullptr,&b);
    register_texture_copy(31,tb,nullptr,&b);
    const auto vr=texture_slot_version(31);
    texture_released(ta.serial);
    CHECK(texture_slot_version(31)!=vr);
    const auto before_drop=texture_slot_version(id);
    drop_pool(a);
    CHECK(texture_slot_version(id)!=before_drop);
    CHECK(!get_tex(a,id,&got,&view,&hv));
    CHECK(get_tex(b,id,&got,&view,&hv) && got.serial==tb.serial);
    nvn_pool_trace reused=a; reused.cookie=5;
    register_texture_copy(id,ta,&va,&reused);
    CHECK(get_tex(reused,id,&got,&view,&hv) && got.serial==ta.serial);
    CHECK(!get_tex(a,id,&got,&view,&hv));
    drop_pool(sa);
    CHECK(!get_samp(sa,257,&par) && get_samp(sb,257,&par) && par.ws==3);
    // A stale serial index must not invalidate a reused slot/pool after its old namespace was removed.
    register_texture_copy(31,tb,nullptr,&reused);
    drop_pool(reused);
    const auto done=texture_slot_version(31);
    texture_released(ta.serial);
    CHECK(texture_slot_version(31)==done);
    std::puts("PASS: real pool-scoped registrations, A/B/A lookups, samplers, bounds, releases and reuse");
}
'''


def fixture(source):
    globals_ = source[source.index("struct TexReg {"):source.index("// NVN2 compute's c0:")]
    markers = ["void register_texture_copy(", "uint32_t texture_slot_version(",
               "uint64_t registrations_generation(", "void register_sampler_copy(",
               "uint32_t sampler_slot_version(", "uint64_t sampler_registrations_generation(",
               "void texture_released(", "bool texture_of(", "bool sampler_of("]
    functions = "\n".join(block(source, marker) for marker in markers)
    release = "void descriptor_pool_released(" in source
    if release:
        functions += "\n" + block(source, "void descriptor_pool_released(")
    return (FIXTURE.replace("@GLOBALS@", globals_).replace("@FUNCTIONS@", functions)
            .replace("@TEX_POOL@", "pool," if "bool texture_of(const nvn_pool_trace&" in source else "")
            .replace("@SAMP_POOL@", "pool," if "bool sampler_of(const nvn_pool_trace&" in source else "")
            .replace("@DROP@", "descriptor_pool_released(pool);" if release else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default="clang++")
    p.add_argument("--bank-source", type=Path, default=ROOT / "gpu/vk/vk_bank.cpp")
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="descriptor-pool-isolation-") as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / ("test.exe" if os.name == "nt" else "test")
        cpp.write_text(fixture(a.bank_source.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run([*parse_compiler(a.cxx), *(["-static"] if os.name == "nt" else []),
                        "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I"+str(ROOT),
                        str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
