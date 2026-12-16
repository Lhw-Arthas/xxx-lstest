"""Check bounded, ordered descriptor-pool provenance using production code, without a game or GPU.

Includes gpu/vk/pool_trace.h and cuts the host snapshot/early-registration and
renderer queue/state functions with tests/srccut.py. Checks pool reuse, range and
capacity limits, descriptor fingerprints, copied origins, FIFO order and both
synchronous/asynchronous registration and pool-retirement paths. Pool identity
is also checked with diagnostics disabled and more than 256 live pools.

Run: python -I -B tests/test_descriptor_pool_trace.py [--cxx clang++]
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
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
using namespace mkwvk;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)
// Stand-ins for Windows primitives, the guest address conversion, and logging.
using LONG64 = long long;
using SRWLOCK = int;
#define SRWLOCK_INIT 0
void AcquireSRWLockExclusive(SRWLOCK*) {}
void ReleaseSRWLockExclusive(SRWLOCK*) {}
void AcquireSRWLockShared(SRWLOCK*) {}
void ReleaseSRWLockShared(SRWLOCK*) {}
LONG64 InterlockedIncrement64(volatile LONG64* x) { LONG64 n = *x + 1; *x = n; return n; }
bool enabled = true;
int pool_trace_on() { return enabled; }
uint64_t h2g(const void* p) { return reinterpret_cast<uint64_t>(p); }
#define POOL(p) (p)
void hos_log(const char*, ...) {}
struct PoolTracePool { const nvn_dpool* object; nvn_pool_trace trace; };
PoolTracePool* pool_trace_pools=nullptr;
size_t pool_trace_count=0, pool_trace_capacity=0;
void* hos_xrealloc(void* p, size_t n, const char*) {
    void* q=std::realloc(p,n); if (!q) std::abort(); return q;
}
std::vector<nvn_pool_trace> retired;
void rx_nvn_descriptor_pool_released(const nvn_pool_trace* trace) { retired.push_back(*trace); }
SRWLOCK pool_trace_lock = SRWLOCK_INIT;
volatile LONG64 pool_trace_next_cookie = 0;
@HOST_SNAPSHOTS@
struct NvnState { nvn_pool_trace trace_tex_pool{}, trace_samp_pool{}; };
@SELECTION@
enum { JOB_REGISTER_TEXTURE, JOB_REGISTER_SAMPLER, JOB_SUBMIT, JOB_DESCRIPTOR_POOL_RELEASED };
struct Job {
    int kind;
    int id = 0;
    nvn_tex tex{};
    nvn_view view{};
    nvn_samp_par samp{};
    nvn_pool_trace trace{};
    bool has_view = false;
};
bool asynchronous = true;
bool async_on() { return asynchronous; }
std::vector<Job> jobs, applied;
void enqueue(Job&& j) { jobs.push_back(j); }
const void* descriptor_ok(const void* p, size_t) { return p; }
void register_texture_locked(int id, const nvn_tex* t, const nvn_view* v, const nvn_pool_trace* trace) {
    Job j{JOB_REGISTER_TEXTURE}; j.id=id; j.tex=*t;
    if (v) j.view=*v, j.has_view=true;
    if (trace) j.trace=*trace;
    applied.push_back(j);
}
void register_sampler(int id, const nvn_samp_par* p, const nvn_pool_trace* trace) {
    Job j{JOB_REGISTER_SAMPLER}; j.id=id; j.samp=*p;
    if (trace) j.trace=*trace;
    applied.push_back(j);
}
void descriptor_pool_released(const nvn_pool_trace& trace) {
    Job j{JOB_DESCRIPTOR_POOL_RELEASED}; j.trace=trace; applied.push_back(j);
}
@QUEUED@
struct early_call {
    int kind, id;
    nvn_tex t{};
    nvn_view v{};
    nvn_samp_par p{};
    bool has_view = false;
    nvn_pool_trace trace{};
};
bool started = false;
std::vector<early_call> early;
int keep_early(const early_call* c) { early.push_back(*c); return 1; }
void forward_texture_registration(int id, const nvn_tex* t, const nvn_view* v, const nvn_pool_trace* trace) {
    register_texture_queued(id,t,v,trace);
}
void forward_sampler_registration(int id, const nvn_samp_par* p, const nvn_pool_trace* trace) {
    register_sampler_queued(id,p,trace);
}
@EARLY@
int main() {
    nvn_pool backing{}; backing.gpu=0x100000;
    nvn_dpool object{}; object.pool=&backing; object.off=0x200; object.n=2048;
    pool_trace_init(&object,0);
    const nvn_pool_trace a=pool_trace_snapshot(&object,0);
    CHECK(a.cookie && a.size==2048 && a.gpu==0x100200);
    NvnState q1{}, q2{};
    trace_pool_selection(q1,true,a);
    object.n=40960; object.off=0x300;
    pool_trace_finalize(&object,0);
    CHECK(!pool_trace_snapshot(&object,0).cookie && retired.size()==1 && retired[0].cookie==a.cookie);
    pool_trace_init(&object,0);
    const nvn_pool_trace b=pool_trace_snapshot(&object,0);
    CHECK(b.object==a.object && b.cookie!=a.cookie && b.size==40960 && b.gpu==0x100300);
    trace_pool_selection(q2,true,b);
    CHECK(q1.trace_tex_pool.cookie==a.cookie && q1.trace_tex_pool.size==2048);
    CHECK(q2.trace_tex_pool.cookie==b.cookie && !q1.trace_samp_pool.cookie);
    trace_pool_selection(q1,false,b);
    CHECK(q1.trace_tex_pool.cookie==a.cookie && q1.trace_samp_pool.cookie==b.cookie);
    enabled=false;
    CHECK(pool_trace_snapshot(&object,0).cookie==b.cookie); // namespace semantics never depend on diagnostics
    std::vector<nvn_dpool> many(300, object);
    for (auto& pool : many) {
        pool_trace_init(&pool,0);
        CHECK(pool_trace_snapshot(&pool,0).cookie);
    }
    CHECK(pool_trace_snapshot(&object,0).cookie==b.cookie); // no fixed 256-pool diagnostic truncation
    for (auto& pool : many) pool_trace_finalize(&pool,0);
    enabled=true;

    nvn_tex tex{}; tex.serial=100; tex.gpu=0x800000; tex.d.width=1280; tex.d.height=720;
    tex.d.levels=1; tex.d.depth=1; tex.d.target=1; tex.d.format=0x25;
    nvn_view view{};
    auto ea=pool_trace::texture(&a,tex,&view);
    auto eb=pool_trace::texture(&b,tex,&view);
    pool_trace::Ledger ledger(3);
    CHECK(ledger.note(17,ea) && ledger.note(17,eb));
    CHECK(!pool_trace::disagrees(ledger.get(a,17),ledger.get(b,17))); // two pools alone prove nothing
    tex.serial=101;
    CHECK(pool_trace::texture(&a,tex,&view).fingerprint==ea.fingerprint); // identity is not image content
    tex.gpu=0x900000; tex.d.width=64;
    eb=pool_trace::texture(&b,tex,&view);
    CHECK(ledger.note(17,eb));
    CHECK(pool_trace::disagrees(ledger.get(a,17),ledger.get(b,17)));
    CHECK(!pool_trace::disagrees(ledger.get(a,18),eb)); // unobserved is unknown, not a match
    CHECK(!ledger.note(2048,ea)); // slot must lie inside its own pool
    CHECK(ledger.note(5000,eb)); // no fixed low-slot truncation
    CHECK(!ledger.note(5001,eb) && ledger.dropped==1);
    tex.d.height=32; eb=pool_trace::texture(&b,tex,&view);
    CHECK(ledger.note(17,eb) && ledger.get(b,17).height==32); // updates still work after capacity
    nvn_pool_trace unknown{};
    CHECK(!ledger.get(unknown,17).known);
    CHECK(!ledger.note(17,pool_trace::texture(&unknown,tex,&view)));
    tex.d.levels=4;
    const auto implicit_view=pool_trace::texture(&a,tex,nullptr).fingerprint;
    CHECK(pool_trace::texture(&a,tex,&view).fingerprint==implicit_view);
    auto equivalent=view;
    equivalent.set_levels=1; equivalent.nlevels=4;
    equivalent.set_layers=1; equivalent.nlayers=1;
    equivalent.set_format=1; equivalent.format=(uint16_t)tex.d.format;
    equivalent.set_target=1; equivalent.target=(uint8_t)tex.d.target;
    equivalent.set_swizzle=1;
    equivalent.swz[0]=(uint8_t)tex.d.swizzle_r; equivalent.swz[1]=(uint8_t)tex.d.swizzle_g;
    equivalent.swz[2]=(uint8_t)tex.d.swizzle_b; equivalent.swz[3]=(uint8_t)tex.d.swizzle_a;
    CHECK(pool_trace::texture(&a,tex,&equivalent).fingerprint==implicit_view);
    auto padding=view; padding.pad1[0]=123; padding.pad1[1]=45;
    CHECK(pool_trace::texture(&a,tex,&padding).fingerprint==pool_trace::texture(&a,tex,&view).fingerprint);
    padding.set_levels=1; padding.base_level=1; padding.nlevels=1;
    CHECK(pool_trace::texture(&a,tex,&padding).fingerprint!=pool_trace::texture(&a,tex,&view).fingerprint);
    nvn_samp_par par{};
    auto sa=pool_trace::sampler(&a,par);
    par.ws=2;
    auto sb=pool_trace::sampler(&b,par);
    CHECK(sa.fingerprint!=sb.fingerprint);
    pool_trace::Ledger samplers;
    CHECK(samplers.note(17,sa) && samplers.note(17,sb));
    CHECK(pool_trace::disagrees(samplers.get(a,17),samplers.get(b,17)));

    nvn_pool_trace origin=a;
    asynchronous=true;
    register_texture_queued(17,&tex,&view,&origin);
    enqueue(Job{JOB_SUBMIT});
    register_sampler_queued(3,&par,&origin);
    const auto serial=tex.serial;
    origin=b; tex.serial=999; view.set_levels=1; par.ws=7;
    CHECK(jobs.size()==3 && jobs[0].kind==JOB_REGISTER_TEXTURE && jobs[1].kind==JOB_SUBMIT);
    CHECK(jobs[0].trace.cookie==a.cookie && jobs[0].tex.serial==serial && !jobs[0].view.set_levels);
    CHECK(jobs[2].trace.cookie==a.cookie && jobs[2].samp.ws==2);
    CHECK(applied.empty());
    asynchronous=false;
    register_texture_queued(17,&tex,&view,&origin);
    register_sampler_queued(3,&par,&origin);
    CHECK(applied.size()==2 && applied[0].trace.cookie==b.cookie && applied[1].trace.cookie==b.cookie);
    asynchronous=true; jobs.clear();
    register_texture_queued(17,&tex,nullptr);
    CHECK(jobs.size()==1 && !jobs[0].trace.cookie && !jobs[0].has_view);
    rx_nvn_register_texture_trace(17,&tex,&view,&origin);
    rx_nvn_register_sampler_trace(3,&par,&origin);
    origin=a; tex.serial=1000; par.ws=8;
    CHECK(early.size()==2 && early[0].trace.cookie==b.cookie && early[0].t.serial==999);
    CHECK(early[1].trace.cookie==b.cookie && early[1].p.ws==7);
    started=true; jobs.clear();
    rx_nvn_register_texture_trace(17,&tex,&view,&origin);
    CHECK(early.size()==2 && jobs.size()==1 && jobs[0].trace.cookie==a.cookie);
    jobs.clear(); origin=a;
    descriptor_pool_released_queued(&origin); origin=b;
    CHECK(jobs.size()==1 && jobs[0].kind==JOB_DESCRIPTOR_POOL_RELEASED && jobs[0].trace.cookie==a.cookie);
    asynchronous=false;
    descriptor_pool_released_queued(&origin);
    CHECK(applied.back().trace.cookie==b.cookie && applied.back().kind==JOB_DESCRIPTOR_POOL_RELEASED);
    std::free(pool_trace_pools);
    std::puts("PASS: pool identity independent of tracing, bounded diagnostics, early copies and FIFO lifecycle");
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default="clang++")
    a = p.parse_args()
    native = (ROOT / "host/nvn_native.c").read_text(encoding="utf-8")
    replay = (ROOT / "gpu/vk/vk_replay.cpp").read_text(encoding="utf-8")
    backend = (ROOT / "host/rx_backend.c").read_text(encoding="utf-8")
    state = (ROOT / "gpu/vk/vk_state.h").read_text(encoding="utf-8")
    fixture = FIXTURE.replace("@HOST_SNAPSHOTS@", "\n".join(block(native, marker) for marker in (
        "static void pool_trace_init(", "static nvn_pool_trace pool_trace_snapshot(", "static void pool_trace_finalize(")))
    fixture = fixture.replace("@SELECTION@", block(state, "inline void trace_pool_selection("))
    fixture = fixture.replace("@QUEUED@", "\n".join(block(replay, marker) for marker in (
        "void register_texture_queued(int id", "void register_sampler_queued(int id", "void descriptor_pool_released_queued(")))
    fixture = fixture.replace("@EARLY@", "\n".join(block(backend, marker) for marker in (
        "void rx_nvn_register_texture_trace(int id", "void rx_nvn_register_sampler_trace(int id")))
    with tempfile.TemporaryDirectory(prefix="descriptor-pool-trace-") as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / ("test.exe" if os.name == "nt" else "test")
        cpp.write_text(fixture, encoding="utf-8")
        subprocess.run([*parse_compiler(a.cxx), *(["-static"] if os.name == "nt" else []), "-std=c++20",
                        "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-I"+str(ROOT),
                        str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == "__main__":
    main()
