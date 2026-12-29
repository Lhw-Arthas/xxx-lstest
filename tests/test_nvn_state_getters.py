"""The NVN colour/blend state getters must read back the fields the setters write.

nvnColorStateGetBlendEnable, nvnColorStateGetLogicOp and nvnColorStateGetAlphaTest were
missing from host/nvn_native.c's impls table (logged as unimplemented, answered 0:
the engine's colour state machine saw blending off and HDR particles added without
attenuation), and the nullary nvnBlendStateGet* getters were missing too. The functions
are cut from host/nvn_native.c (and the state structs from gpu/render/rx_nvn.h), compiled
against a small stand-in context, and exercised both ways: defaults, set bits, clear,
BOOL's low byte only, out-of-range index, and round trips. The impls table is checked to
register every getter.

How: python -I -B tests/test_nvn_state_getters.py [--cc clang]
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block, between  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cc", default="clang")
    args = ap.parse_args()
    cc = shutil.which(args.cc)
    if not cc:
        raise SystemExit("C compiler not found: " + args.cc)

    nvn = (ROOT / "host/nvn_native.c").read_text(encoding="utf-8")
    hdr = (ROOT / "gpu/render/rx_nvn.h").read_text(encoding="utf-8")
    color_st = between(hdr, "typedef struct { uint32_t blend_en", "\n")
    blend_st = between(hdr, "typedef struct { uint64_t target", "\n")

    need = [
        "nvnColorStateGetBlendEnable", "nvnColorStateGetLogicOp", "nvnColorStateGetAlphaTest",
        "nvnBlendStateGetBlendTarget", "nvnBlendStateGetAdvancedMode", "nvnBlendStateGetAdvancedOverlap",
        "nvnBlendStateGetAdvancedPremultipliedSrc", "nvnBlendStateGetAdvancedNormalizedDst",
    ]
    for name in need:
        row = '{"%s", n_%s},' % (name, name)
        if row not in nvn:
            raise SystemExit("FAIL: impls table lacks " + row)

    parts = []
    for marker in [
        "NV(nvnColorStateSetDefaults)", "NV(nvnColorStateSetBlendEnable)", "NV(nvnColorStateSetLogicOp)",
        "NV(nvnColorStateSetAlphaTest)", "NV(nvnColorStateGetBlendEnable)", "NV(nvnColorStateGetLogicOp)",
        "NV(nvnColorStateGetAlphaTest)", "NV(nvnBlendStateSetDefaults)", "NV(nvnBlendStateSetBlendTarget)",
        "NV(nvnBlendStateGetBlendTarget)", "NV(nvnBlendStateGetAdvancedMode)", "NV(nvnBlendStateGetAdvancedOverlap)",
        "NV(nvnBlendStateGetAdvancedPremultipliedSrc)", "NV(nvnBlendStateGetAdvancedNormalizedDst)",
    ]:
        try:
            parts.append(block(nvn, marker))
        except Exception as e:
            raise SystemExit("FAIL: host/nvn_native.c lacks %s (%s)" % (marker, e))

    fixture = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint64_t x[32]; } Ctx;
''' + color_st + "\n" + blend_st + r'''
#define ST(T, p) ((T *)(p))
#define P(i) ((void *)(uintptr_t)c->x[i])
#define I(i) ((int)c->x[i])
#define U32(i) ((uint32_t)c->x[i])
#define BOOL(i) ((int)(c->x[i] & 0xff))
#define RET(v) (c->x[0] = (uint64_t)(v))
#define NV(name) static void n_##name(Ctx *c, void *u_)
enum { NVN_LOGIC_OP_CLEAR = 0, NVN_LOGIC_OP_COPY = 3 };
enum { NVN_ALPHA_FUNC_NEVER = 1, NVN_ALPHA_FUNC_ALWAYS = 8 };
enum { NVN_BLEND_FUNC_ZERO = 1, NVN_BLEND_FUNC_ONE = 2 };
enum { NVN_BLEND_EQUATION_ADD = 1 };
''' + "\n".join(parts) + r'''
static void require(int ok, const char *m) { if (!ok) { fprintf(stderr, "FAIL: %s\n", m); exit(1); } }
/* fresh: zero the state and the context; call: keep the state, reset only the context (argument registers). */
static void fresh(Ctx *c, void *s, size_t n) { memset(c, 0, sizeof *c); memset(s, 0, n); c->x[0] = (uint64_t)(uintptr_t)s; }
static void call(Ctx *c, void *s) { memset(c, 0, sizeof *c); c->x[0] = (uint64_t)(uintptr_t)s; }
int main(void) {
    nvn_color_st s; nvn_blend_st b; Ctx c;
    fresh(&c, &s, sizeof s);
    n_nvnColorStateSetDefaults(&c, NULL);
    require(s.blend_en == 0 && s.logic_op == NVN_LOGIC_OP_COPY && s.alpha_func == NVN_ALPHA_FUNC_ALWAYS,
            "colour defaults: no blend, logic copy, alpha always");
    for (int i = 0; i < 8; i++) {
        call(&c, &s); c.x[1] = (uint64_t)i;
        n_nvnColorStateGetBlendEnable(&c, NULL);
        require(c.x[0] == 0, "default blend enable is off for every index");
    }
    call(&c, &s); n_nvnColorStateGetLogicOp(&c, NULL); require(c.x[0] == NVN_LOGIC_OP_COPY, "default logic op");
    call(&c, &s); n_nvnColorStateGetAlphaTest(&c, NULL); require(c.x[0] == NVN_ALPHA_FUNC_ALWAYS, "default alpha test");

    call(&c, &s); c.x[1] = 3; c.x[2] = 1; n_nvnColorStateSetBlendEnable(&c, NULL);
    call(&c, &s); c.x[1] = 5; c.x[2] = 1; n_nvnColorStateSetBlendEnable(&c, NULL);
    for (int i = 0; i < 8; i++) {
        call(&c, &s); c.x[1] = (uint64_t)i;
        n_nvnColorStateGetBlendEnable(&c, NULL);
        require(c.x[0] == ((i == 3 || i == 5) ? 1u : 0u), "blend enable reads back the set bits only");
    }
    call(&c, &s); c.x[1] = 3; c.x[2] = 0; n_nvnColorStateSetBlendEnable(&c, NULL);
    call(&c, &s); c.x[1] = 3; n_nvnColorStateGetBlendEnable(&c, NULL);
    require(c.x[0] == 0, "clearing a blend enable bit");
    call(&c, &s); c.x[1] = 0; c.x[2] = 0x100; n_nvnColorStateSetBlendEnable(&c, NULL);
    call(&c, &s); c.x[1] = 0; n_nvnColorStateGetBlendEnable(&c, NULL);
    require(c.x[0] == 0, "NVNboolean is the low byte only");
    call(&c, &s); c.x[1] = 8; c.x[2] = 0xff; n_nvnColorStateSetBlendEnable(&c, NULL);
    call(&c, &s); c.x[1] = 8; n_nvnColorStateGetBlendEnable(&c, NULL);
    require(c.x[0] == 0, "index 8 is out of range");
    call(&c, &s); c.x[1] = (uint64_t)-1; n_nvnColorStateGetBlendEnable(&c, NULL);
    require(c.x[0] == 0, "negative index is out of range");

    call(&c, &s); c.x[1] = 7; n_nvnColorStateSetLogicOp(&c, NULL);
    call(&c, &s); n_nvnColorStateGetLogicOp(&c, NULL);
    require(c.x[0] == 7, "logic op round trip");
    call(&c, &s); c.x[1] = 5; n_nvnColorStateSetAlphaTest(&c, NULL);
    call(&c, &s); n_nvnColorStateGetAlphaTest(&c, NULL);
    require(c.x[0] == 5, "alpha test round trip");

    fresh(&c, &b, sizeof b);
    n_nvnBlendStateSetDefaults(&c, NULL);
    call(&c, &b); n_nvnBlendStateGetBlendTarget(&c, NULL);
    require(c.x[0] == 0, "blend target default 0");
    call(&c, &b); c.x[1] = 5; n_nvnBlendStateSetBlendTarget(&c, NULL);
    call(&c, &b); n_nvnBlendStateGetBlendTarget(&c, NULL);
    require(c.x[0] == 5, "blend target round trip");
    call(&c, &b);
    n_nvnBlendStateGetAdvancedMode(&c, NULL); require(c.x[0] == 0, "advanced mode default 0");
    call(&c, &b);
    n_nvnBlendStateGetAdvancedOverlap(&c, NULL); require(c.x[0] == 0, "advanced overlap default 0");
    call(&c, &b);
    n_nvnBlendStateGetAdvancedPremultipliedSrc(&c, NULL); require(c.x[0] == 0, "advanced premultiplied src default 0");
    call(&c, &b);
    n_nvnBlendStateGetAdvancedNormalizedDst(&c, NULL); require(c.x[0] == 0, "advanced normalized dst default 0");
    puts("PASS: NVN colour/blend state getters read back the setter bit-fields and are registered");
    return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="longshot-nvn-state-getters-") as td:
        src = Path(td) / "t.c"
        exe = Path(td) / ("t.exe" if sys.platform == "win32" else "t")
        src.write_text(fixture, encoding="utf-8")
        r = subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", str(src), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stdout + r.stderr)
            raise SystemExit("FAIL: fixture compile failed")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(r.stdout + r.stderr, end="")
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
