"""OutputStream statistics use X8's 64-byte return buffer; queued PCM drains in order.

Run: python -I -B tests/test_audio_output_stream.py --cc clang
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block, between
from compiler_command import compiler_command, parse_compiler

RUN_ALL_ARGS = ["--cc", "{cc}"]
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cc")
    parser.add_argument("--case", choices=("stats", "ring", "all"), default="all")
    args = parser.parse_args()
    cc = parse_compiler(args.cc) if args.cc else compiler_command("CC", "clang", "gcc")
    if not cc or not cc[0]:
        raise SystemExit("missing C compiler")
    source = (ROOT / "host/nn_audio.c").read_text(encoding="utf-8")
    stats = "_ZN2nn5audio25GetOutputStreamStatisticsEPNS0_16OutputStreamTypeEb"
    harness = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
typedef struct { uint64_t x[31]; } Ctx;
#define HLE(name) static void name(Ctx *c)
#define ARG(i) (c->x[i])
#define RET(v) (c->x[0] = (v))
static unsigned char guest[256];
#define GP(p) (guest + (p))
static void *hos_guest_range(uint64_t p, size_t n) { return p <= sizeof guest && n <= sizeof guest - p ? GP(p) : NULL; }
typedef int SRWLOCK;
#define SRWLOCK_INIT 0
static void AcquireSRWLockExclusive(SRWLOCK *p) { (void)p; }
static void ReleaseSRWLockExclusive(SRWLOCK *p) { (void)p; }
static int signals;
static void hos_system_event_signal(uint64_t ev) { assert(ev == 1); ++signals; }
''' + between(source, "enum { OS_FREE, OS_OPEN, OS_STARTED };", "static OutStream *ostr_of(") + "\n" + block(source, "static void ostr_pull(") + "\n" + block(source, "static int ostr_push(") + "\n" + block(source, "HLE(" + stats + ")") + r'''
static void stats_test(void) {
    memset(guest, 0xA5, sizeof guest);
    Ctx c = {0};
    c.x[0] = 16;
    c.x[1] = 1;
    c.x[8] = 128;
    STATS(&c);
    for (size_t i = 0; i < sizeof guest; ++i) {
        unsigned char expected = i >= 128 && i < 192 ? 0 : 0xA5;
        if (guest[i] != expected) {
            fprintf(stderr, "statistics changed byte %zu to %u, expected %u\n", i, guest[i], expected);
            exit(1);
        }
    }
}
static void ring_test(void) {
    for (int ch = 1; ch <= 2; ++ch) {
        OutStream *s = &ostr[0];
        int16_t ring[8] = {0}, input[12], out[8];
        for (int i = 0; i < 12; ++i) input[i] = (int16_t)(i + 1);
        *s = (OutStream){.used = 1, .state = OS_STARTED, .ch = ch, .cap = 4, .ring = ring, .event = 1};
        assert(ostr_push(s, input, ch, 4) == 4);
        ostr_pull(s, (uint8_t *)out, 2 * ch * 2);
        assert(memcmp(out, input, (size_t)2 * ch * 2) == 0);
        assert(ostr_push(s, input + 4 * ch, ch, 2) == 2);
        ostr_pull(s, (uint8_t *)out, 4 * ch * 2);
        if (memcmp(out, input + 2 * ch, (size_t)4 * ch * 2)) {
            fprintf(stderr, "PCM order broken after partial drain and refill (%d channels)\n", ch);
            exit(1);
        }
        assert(s->count == 0);
        assert(ostr_push(s, input, ch, 3) == 3);
        assert(ostr_push(s, input + 3 * ch, ch, 3) == 3);
        ostr_pull(s, (uint8_t *)out, 4 * ch * 2);
        assert(memcmp(out, input + 2 * ch, (size_t)4 * ch * 2) == 0);
        memset(out, 0x7F, sizeof out);
        ostr_pull(s, (uint8_t *)out, 4 * ch * 2);
        for (int i = 0; i < 4 * ch; ++i) assert(out[i] == 0);
    }
    assert(signals == 6);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    if (!strcmp(argv[1], "stats")) stats_test(); else ring_test();
    puts("PASS");
    return 0;
}
'''.replace("STATS(&c)", stats + "(&c)")
    with tempfile.TemporaryDirectory(prefix="audio-output-stream-") as tmp:
        cfile = Path(tmp) / "stream.c"
        exe = Path(tmp) / ("stream.exe" if sys.platform == "win32" else "stream")
        cfile.write_text(harness, encoding="utf-8")
        subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", str(cfile), "-o", str(exe)], check=True)
        for case in (("stats", "ring") if args.case == "all" else (args.case,)):
            subprocess.run([str(exe), case], check=True)


if __name__ == "__main__":
    main()
