"""Check the movie initialization HLE's Result values across its lifecycle.

Run: python -I -B tests/test_movie_initialized.py [--cc clang] [--source host/nn_video.c]
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block
from compiler_command import compiler_command, parse_compiler

RUN_ALL_ARGS = ["--cc", "{cc}"]
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc")
    parser.add_argument("--source", type=Path, default=ROOT / "host" / "nn_video.c")
    args = parser.parse_args()
    cc = parse_compiler(args.cc) if args.cc else compiler_command("CC", "clang", "gcc")
    if not cc or not cc[0]:
        raise SystemExit("missing C compiler (set CC or pass --cc)")
    source = args.source.read_text(encoding="utf-8")
    functions = "\n".join(block(source, "HLE(" + symbol + ")") for symbol in (
        "_ZN2nn5movie10InitializeEv",
        "_ZN2nn5movie13IsInitializedEv",
        "_ZN2nn5movie8FinalizeEv",
    ))
    harness = r'''
#include <stdint.h>
#include <stdio.h>
typedef int32_t LONG;
typedef struct { uint64_t x[32]; } Ctx;
#define HLE(sym) static void sym(Ctx *c)
#define RET(value) (c->x[0] = (uint64_t)(value))
static volatile LONG movie_initialized;
static LONG InterlockedExchange(volatile LONG *p, LONG value) {
    LONG old = *p;
    *p = value;
    return old;
}
static LONG InterlockedCompareExchange(volatile LONG *p, LONG value, LONG expected) {
    LONG old = *p;
    if (old == expected) *p = value;
    return old;
}
static void hos_log(const char *format, ...) { (void)format; }
''' + functions + r'''
static int check(Ctx *c, uint64_t expected, const char *stage) {
    c->x[0] = UINT64_MAX;
    _ZN2nn5movie13IsInitializedEv(c);
    if (c->x[0] == expected) return 0;
    fprintf(stderr, "FAIL: %s: expected Result %#llx, got %#llx\n", stage,
            (unsigned long long)expected, (unsigned long long)c->x[0]);
    return 1;
}
int main(void) {
    Ctx c = {0};
    int bad = check(&c, 0x3eb00, "before initialization");
    _ZN2nn5movie10InitializeEv(&c);
    if (c.x[0] != 0) return 1;
    bad += check(&c, 0, "initialized player must not take its nonzero-Result abort branch");
    bad += check(&c, 0, "a status query must not clear initialization");
    _ZN2nn5movie8FinalizeEv(&c);
    bad += check(&c, 0x3eb00, "after finalization");
    _ZN2nn5movie10InitializeEv(&c);
    if (c.x[0] != 0) return 1;
    bad += check(&c, 0, "reinitialized player");
    _ZN2nn5movie8FinalizeEv(&c);
    if (!bad) puts("PASS: movie initialization returns SDK Result values, not booleans");
    return bad != 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="movie-initialized-") as tmp:
        cfile = Path(tmp) / "movie_initialized.c"
        exe = Path(tmp) / ("movie_initialized.exe" if sys.platform == "win32" else "movie_initialized")
        cfile.write_text(harness, encoding="utf-8")
        subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                             str(cfile), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
