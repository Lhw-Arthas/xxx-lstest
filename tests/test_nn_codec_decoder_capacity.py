"""Initialize 128 mono and 72 stereo decoders through the real allocator, then exhaust its slots.

Run: python -I -B tests/test_nn_codec_decoder_capacity.py [--cc clang] [--source host/nn_codec.c]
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
    parser.add_argument("--source", type=Path, default=ROOT / "host" / "nn_codec.c")
    args = parser.parse_args()
    cc = parse_compiler(args.cc) if args.cc else compiler_command("CC", "clang", "gcc")
    if not cc or not cc[0]:
        raise SystemExit("missing C compiler (set CC or pass --cc)")
    source = args.source.read_text(encoding="utf-8")
    definitions = between(source, "#define CODEC_MAGIC", "typedef struct {\n    int used;")
    functions = block(source, "static uint32_t opus_make_decoder(") + "\n" + block(source, "static Dec *dec_of(")
    harness = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#define OPUS_OK 0
#define HOS_LOG_DEBUG 0
typedef int16_t opus_int16;
typedef struct OpusDecoder { int unused; } OpusDecoder;
''' + definitions + r'''
static Dec decs[MAX_DECODERS];
static uint64_t guest_objects[MAX_DECODERS + 202];
static int live_decoders;
#define G64(obj) guest_objects[(obj)]
static void dlock(void) {}
static void dunlock(void) {}
static OpusDecoder *opus_decoder_create(int rate, int channels, int *err) {
    (void)rate; (void)channels;
    *err = OPUS_OK;
    OpusDecoder *d = malloc(sizeof *d);
    if (d) ++live_decoders;
    return d;
}
static void opus_decoder_destroy(OpusDecoder *d) { --live_decoders; free(d); }
static void hos_log(const char *fmt, ...) { (void)fmt; }
static void hos_log_at(int level, const char *fmt, ...) { (void)level; (void)fmt; }
''' + functions + r'''
static int make(int i, int channels) {
    uint64_t obj = (uint64_t)i + 1;
    if (opus_make_decoder(obj, 48000, channels, 123) != 0) {
        fprintf(stderr, "decoder %d failed at capacity %d\n", i + 1, MAX_DECODERS);
        return 1;
    }
    Dec *d = dec_of(obj);
    if (d != &decs[i] || d->rate != 48000 || d->channels != channels || d->mgr != 123 || !d->pcm)
        return 1;
    return 0;
}
int main(void) {
    for (int i = 0; i < 200; ++i)
        if (make(i, i < 128 ? 1 : 2)) return 1;
    for (int i = 200; i < MAX_DECODERS; ++i)
        if (make(i, 1)) return 1;
    uint64_t overflow = MAX_DECODERS + 1;
    guest_objects[overflow] = 0xDEADBEEF;
    if (opus_make_decoder(overflow, 48000, 1, 0) != 0x1F0 ||
        guest_objects[overflow] != 0xDEADBEEF || live_decoders != MAX_DECODERS) {
        fprintf(stderr, "full pool did not fail cleanly\n");
        return 1;
    }
    for (int i = 0; i < MAX_DECODERS; ++i) {
        free(decs[i].pcm);
        opus_decoder_destroy(decs[i].dec);
    }
    puts("PASS: 200 game decoders, remaining slots, and clean capacity exhaustion");
    return live_decoders != 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="nn-codec-capacity-") as tmp:
        cfile = Path(tmp) / "capacity.c"
        exe = Path(tmp) / ("capacity.exe" if sys.platform == "win32" else "capacity")
        cfile.write_text(harness, encoding="utf-8")
        subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", str(cfile), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
