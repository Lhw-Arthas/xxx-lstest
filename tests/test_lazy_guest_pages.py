"""Windows guest pages are committed as they are touched (host/hos_mem.c pages_commit_all).

XC3 maps up to 9809 MB of pages through AllocateMemoryPages with a 0 MB heap, and touches a fraction of them; committing
them all (and every AllocateAddressRegion, 60 GiB in XC3) put its private commit near three times the working set and
reached Windows' commit limit (the renderer's texture retirement then stuttered the game). AllocateAddressRegion and
AllocateMemoryPages now leave the pages reserved on Windows unless HOS_PAGES_COMMIT=1, as the heap already did
(mkw_glue.c commit_on_touch); host APIs given guest memory commit their range (nn_fs.c), a Vulkan pool import commits
the pool's pages (vk_memory.cpp), and a freed address region decommits its committed pages so the commit comes back
(MEM_DECOMMIT, a plain discard kept the commit charge and failed on mixed reserved/committed ranges).

The fixture compiles the real host/hos_mem.c over a real 4 MB VirtualAlloc reservation standing in for the guest window,
with stand-ins for what it calls outside the file. Run once with HOS_PAGES_COMMIT unset and once with =1:

- AllocateMemoryPages (above 4 GB): the range is MEM_RESERVE with the switch unset and MEM_COMMIT with it set;
  FreeMemoryPages makes it MEM_RESERVE again and gives the mapped pages back;
- an address region from hos_region_alloc: MEM_RESERVE unset, MEM_COMMIT with the switch set; a 64 KB chunk committed
  inside it is MEM_RESERVE again after hos_region_free, the rest of the window untouched.

python -I -B tests/test_lazy_guest_pages.py [--cc clang]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))   # (python -I leaves this folder off the path)
from srccut import block   # noqa: E402

RUN_ALL_ARGS = ["--cc", "{cc}"]
RUN_ALL_SKIP = {"linux": "Windows guest-page commit semantics (MEM_RESERVE / MEM_DECOMMIT)"}

ROOT = Path(__file__).resolve().parents[1]
ENV_ON_H = str(ROOT / "gpu" / "vk" / "compat" / "longshot_env.h")

HOS_H = r'''
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
extern const char hos_main_build_id[];
typedef struct { uint64_t x[32]; } Ctx;
#define HLE(sym) void imp_##sym(Ctx *c)
#define ARG(n) (c->x[n])
#define RET(v) (c->x[0] = (uint64_t)(v))
#define HOS_SYSTEM_BASE 0x01000000ULL
#define HOS_SYSTEM_END 0x07000000ULL
#define HOS_HEAP_BASE 0x1000000000ULL
#define HOS_GUEST_SPACE (1ULL << 39)
#define HOS_SPACE_END 0x8000000000ULL
#define WIN_BYTES 0x400000ULL
#define WIN_BASE (HOS_SPACE_END - WIN_BYTES)
extern uint8_t *win;
#define GP(a) ((void *)(win + ((uint64_t)(a) - WIN_BASE)))
#define G64(a) (*(uint64_t *)GP(a))
#define G32(a) (*(uint32_t *)GP(a))
static inline void *hos_guest_range(uint64_t a, uint64_t n) {
    return a >= WIN_BASE && a < HOS_SPACE_END && n <= HOS_SPACE_END - a ? GP(a) : (void *)0;
}
#define HOS_WRITTEN(p, n) ((void)(p), (void)(n))
@HELPERS@
extern const uint64_t hos_image_base, hos_image_end;
int hos_commit(uint64_t addr, uint64_t size);
void hos_log(const char *fmt, ...);
void hos_fatal(Ctx *c, const char *fmt, ...);
int64_t hos_now_ns(void);
int hos_vcore_away(void);
void hos_vcore_back(void);
#define HOS_TRACE_CALL(name) ((void)0)
'''

FIXTURE = r'''
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#include "hos.h"
const uint64_t hos_image_base = 0x80000000ULL, hos_image_end = 0x80001000ULL;
const char hos_main_build_id[] = "test";
int hos_large_pages;
uint8_t *win;
int commit_calls;
int rx_guest_imported(uint64_t lo, uint64_t hi) { (void)lo, (void)hi; return 0; }
uint32_t hos_output_size(int height) { return height ? 720 : 1280; }
int hos_commit(uint64_t addr, uint64_t size) {
    if (!size) return 1;
    const uint64_t lo = addr & ~0xFFFFULL, hi = (addr + size + 0xFFFF) & ~0xFFFFULL;
    commit_calls++;
    return VirtualAlloc(GP(lo), (SIZE_T)(hi - lo), MEM_COMMIT, PAGE_READWRITE) != NULL;
}
void hos_log(const char *fmt, ...) { (void)fmt; }
void hos_fatal(Ctx *c, const char *fmt, ...) { (void)c; fprintf(stderr, "FAIL: hos_fatal: %s\n", fmt); exit(1); }
int64_t hos_now_ns(void) { return 0; }
int hos_vcore_away(void) { return 1; }
void hos_vcore_back(void) {}
#include "hos_mem.c"

static DWORD state_of(uint64_t a) {
    MEMORY_BASIC_INFORMATION mi;
    if (VirtualQuery(GP(a), &mi, sizeof mi) != sizeof mi) return 0;
    return mi.State;
}
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
    Ctx c = {{0}};
    const int eager = getenv("HOS_PAGES_COMMIT") && atoi(getenv("HOS_PAGES_COMMIT")) != 0;
    win = (uint8_t *)VirtualAlloc(NULL, WIN_BYTES, MEM_RESERVE, PAGE_NOACCESS);
    CHECK(win != NULL);
    hos_total_memory = 9809ULL << 20;
    const uint64_t a = WIN_BASE, n = 0x100000;   /* (1 MB above 4 GB: FreeMemoryPages' own branch) */

    c.x[0] = a, c.x[1] = n;
    imp__ZN2nn2os19AllocateMemoryPagesEmm(&c);
    CHECK(c.x[0] == 0);
    CHECK(state_of(a) == (eager ? MEM_COMMIT : MEM_RESERVE));
    CHECK(hos_used_memory(0) == n);
    c.x[0] = a, c.x[1] = n;
    imp__ZN2nn2os15FreeMemoryPagesEmm(&c);
    CHECK(c.x[0] == 0);
    CHECK(state_of(a) == MEM_RESERVE);
    CHECK(hos_used_memory(0) == 0);

    const uint64_t r = hos_region_alloc(0x80000, 0x10000);
    CHECK(r >= WIN_BASE && r + 0x80000 <= HOS_SPACE_END);
    CHECK(state_of(r) == (eager ? MEM_COMMIT : MEM_RESERVE));
    CHECK(VirtualAlloc(GP(r + 0x10000), 0x10000, MEM_COMMIT, PAGE_READWRITE) != NULL);
    CHECK(state_of(r + 0x10000) == MEM_COMMIT);
    hos_region_free(r);
    CHECK(state_of(r + 0x10000) == MEM_RESERVE);
    CHECK(state_of(r) == MEM_RESERVE);

    CHECK(VirtualFree(win, 0, MEM_RELEASE) != 0);
    puts("ok");
    return 0;
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", default="gcc")
    a = p.parse_args()
    if os.name != "nt":
        print("skip: Windows guest-page commit semantics (MEM_RESERVE / MEM_DECOMMIT)")
        return
    hos = (ROOT / "host" / "hos.h").read_text(encoding="utf-8")
    helpers = "".join(block(hos, marker) + "\n" for marker in ("static inline void hos_guest_fill(",
                                                                "static inline void hos_guest_copy(") if marker in hos)
    with tempfile.TemporaryDirectory(prefix="lazy-guest-pages-") as tmp:
        tmp = Path(tmp)
        (tmp / "hos.h").write_text(HOS_H.replace("@HELPERS@", helpers), encoding="utf-8")
        # (hos_mem.c's host/options_path.h: no run sets the Output resolution here)
        (tmp / "options_path.h").write_text("static inline int hos_options_run_set(const char *key) { (void)key; return 0; }\n",
                                            encoding="utf-8")
        # (hos_mem.c's host/game_settings.h: no game here, every setting its Auto)
        (tmp / "game_settings.h").write_text("#define HOS_SETTING_START(field, otherwise) (otherwise)\n", encoding="utf-8")
        (tmp / "hos_mem.c").write_text((ROOT / "host" / "hos_mem.c").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "mem.c").write_text(FIXTURE, encoding="utf-8")
        exe = tmp / "mem.exe"
        subprocess.run([a.cc, "-std=gnu11", "-include", ENV_ON_H, "-Wall", "-Wextra", "-I", str(tmp), str(tmp / "mem.c"),
                        "-o", str(exe)], check=True)
        base_env = {k: v for k, v in os.environ.items() if k not in ("HOS_PAGES_COMMIT", "HOS_KEEP_FREED_PAGES")}
        for mode in (None, "1"):
            env = dict(base_env)
            if mode:
                env["HOS_PAGES_COMMIT"] = mode
            out = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
            if out.returncode or "ok" not in out.stdout:
                sys.stderr.write(out.stdout + out.stderr)
                raise SystemExit("FAIL: lazy guest pages check failed (HOS_PAGES_COMMIT=%s)" % mode)
    print("PASS: Windows guest pages are committed on first touch, and a freed region decommits its committed pages")


if __name__ == "__main__":
    main()
