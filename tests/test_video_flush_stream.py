"""A Flush or Stop leaves nothing of the last stream for the next one (host/nn_video.c, round122i).

dec_flush cleared the queued pictures and the end-of-stream flags, but kept each buffer's last picture time (slot_pts),
the last time handed out (last_pts) and the shown buffer (shown_slot). The DLC's cutscene plays two films on one
decoder: the first ends at 74 s (Flush), the second's pts start again at 0. The first buffer handed out after the
Flush still reported 74 s to the game; the engine's movie layer resets its clock from the first frame it takes (impl
+644) and drops every frame more than 40 ms late, so every picture of the second film (pts 0, 33 ms ...) was 74 s late
and dropped without a copy: black screen. A Flush or Stop now clears the buffer times, the last picture time, the
shown buffer and the end flags.

python -I -B tests/test_video_flush_stream.py [--cxx clang++] [--source host/nn_video.c]
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_video_catchup as catchup  # noqa: E402  (its source cuts and stand-ins)

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]

MAIN = r"""
static int bad;
static void check(int ok, const char *what) { if (!ok) { printf("FAIL: %s\n", what); bad = 1; } }
static void make_pool(Pool *o, int by_api) {
    memset(o, 0, sizeof *o);
    o->w = o->h = 4, o->count = 1, o->read_by_api = by_api;
    o->nv12 = (uint8_t *)calloc(1, 4 * 4 * 3 / 2);
}
static void queue_picture(int at, int ms, int last, int fill) {
    Picture *p = &dec.queue[at];
    p->w = p->h = 4, p->pts = (int64_t)ms * 1000000, p->last = last;
    p->nv12 = (uint8_t *)calloc(1, 4 * 4 * 3 / 2);
    memset(p->nv12, fill, 4 * 4 * 3 / 2);
}
static uint32_t index_out;
static uint64_t acquire(void) {
    static uint64_t sync;
    Ctx c;
    memset(&c, 0, sizeof c);
    c.x[0] = (uint64_t)(uintptr_t)&index_out, c.x[1] = (uint64_t)(uintptr_t)&sync, c.x[2] = 1;
    dec_acquire(&c);
    return c.x[0];
}
static void flush(void) {
    Ctx c;
    memset(&c, 0, sizeof c);
    c.x[0] = 1;   /* the decoder guest handle: host_of(DEC_MAGIC) */
    c.x[30] = 0x8234915c;
    dec_flush(&c, "Flush");
}
/* the properties the game reads for buffer i: w, h, display w, display h, pts, last */
static void properties(uint32_t i, uint16_t *w, uint16_t *h, uint64_t *pts, uint8_t *last) {
    Ctx c;
    memset(&c, 0, sizeof c);
    c.x[0] = c.x[1] = c.x[2] = c.x[3] = 0;
    c.x[4] = (uint64_t)(uintptr_t)pts;
    c.x[5] = (uint64_t)(uintptr_t)last;
    c.x[6] = 1;
    c.x[7] = i;
    (void)w, (void)h;
    dec_properties(&c);
}
int main(void) {
    memset(&dec, 0, sizeof dec);
    make_pool(&pool, 1);
    dec.ctx = NULL, dec.mf = (void *)1, dec.av1 = &fake_av1;
    dec.slots[0] = 2;
    /* the end of the first film: its last picture (74 s) handed out into buffer 0, the stream at its end */
    dec.slot_pts[0] = 74000000000, dec.slot_last[1] = 1;
    dec.last_pts = 74000000000, dec.shown_slot = 1, dec.out_ns = 5000000000;
    dec.clock_set = 1, dec.eos = 1, dec.submits = 2231, dec.acquires = 5259;
    flush();
    check(dec.slot_pts[0] == 0 && dec.slot_last[1] == 0, "Flush clears the buffers' picture time and end flags");
    check(dec.last_pts == 0, "Flush forgets the last picture time handed out");
    check(dec.shown_slot == 0, "Flush forgets the shown buffer");
    check(dec.eos == 0 && dec.clock_set == 0 && dec.qn == 0 && dec.stopped == 1,
          "Flush empties the queue, the clock and the end flag as before");

    /* the first acquire after the Flush: nothing decoded yet (the second film's packets just went in): the buffer's
       time reported to the game is the start of the new stream, not the first film's last time */
    clock_ns = 100000000;
    uint64_t r = acquire();
    uint64_t pts = 0xDEADBEEF;
    uint8_t last = 1;
    properties(index_out, NULL, NULL, &pts, &last);
    check(r == 0 && index_out == 0, "an idle acquire still hands out a buffer");
    check(dec.slot_pts[0] == 0, "the idle buffer keeps no time of the old film after Flush");
    check(pts == 0 && last == 0, "the game reads time 0 and not the old film's last picture for that buffer");

    /* the second film's first picture (33 ms): handed out at once, not held as "the last again" of the old film */
    dec.busy[0] = 0;
    queue_picture(0, 33, 0, 0x55);
    dec.qn = 1, dec.decoded = 1;
    clock_ns = 116000000;
    r = acquire();
    check(r == 0 && dec.last_pts == 33000000 && dec.slot_pts[0] == 33000000 && pool.nv12[0] == 0x55,
          "the new film's first picture is handed out, not the old film's last again");
    flush();
    check(dec.slot_pts[0] == 0 && dec.last_pts == 0 && dec.shown_slot == 0,
          "a second Flush clears the new film's time too");

    if (!bad) puts("ok");
    return bad;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    parser.add_argument("--source", type=Path, default=ROOT / "host/nn_video.c")
    args = parser.parse_args()
    src = args.source.read_text(encoding="utf-8")
    harness = catchup.HARNESS[:catchup.HARNESS.index("static int bad;")]
    defines = "\n".join(re.findall(r"^#define (?:RESULT_NO_OUTPUT|POOL_MAGIC|DEC_MAGIC|MAX_SLOTS|MAX_QUEUE|SYNC_IDLE_TAG|"
                                   r"SYNC_IDLE_MASK)\b.*$", src, re.M))
    extra = r"""
typedef int LONG;
static LONG InterlockedIncrement(volatile LONG *p) { return ++*p; }   /* (dec_properties' HOS_VIDEO_LOG count) */
static void avcodec_flush_buffers(AVCodecContext *c) { (void)c; }
static void worker_stop(Dec *d) { (void)d; }
static void movie_report(Dec *d) { (void)d; }
static void pending_free(Dec *d) { (void)d; }
static void overflow_clear(Dec *d) { (void)d; }
static void fake_flush(void *m) { (void)m; }
static const Av1Decoder fake_av1 = {"fake", NULL, NULL, fake_flush, NULL};
"""
    types = "\n".join((defines,
                       catchup.through(src, "typedef struct {\n    int w, h, format, count;", "} Pool;"),
                       catchup.through(src, "typedef struct { uint8_t *rgba, *nv12;", "} Picture;"),
                       catchup.through(src, "typedef struct Pending {", "} Pending;"),
                       catchup.through(src, "typedef struct Overflow {", "} Overflow;"),
                       catchup.through(src, "typedef void (*mf_av1_picture_fn)", "int64_t pts);"),
                       catchup.through(src, "typedef struct {\n    const char *name;", "} Av1Decoder;"),
                       catchup.through(src, "typedef struct {\n    AVCodecContext *ctx;", "} Dec;"),
                       "static volatile LONG64 submissions;",
                       extra))
    cuts = "\n".join((catchup.block(src, "static void dec_stream_reset(Dec *d) {"),
                      catchup.block(src, "static void dec_flush(Ctx *c, const char *what) {"),
                      catchup.block(src, "static void dec_acquire(Ctx *c) {"),
                      catchup.block(src, "static void dec_properties(Ctx *c) {")))
    fixture = harness.replace("@TYPES@", types).replace("@ACQUIRE@", cuts) + MAIN
    compiler = shutil.which(args.cxx)
    if not compiler:
        raise SystemExit("C++ compiler not found: " + args.cxx)
    with tempfile.TemporaryDirectory(prefix="video-flush-") as temporary:
        folder = Path(temporary)
        (folder / "fixture.cpp").write_text(fixture, encoding="utf-8")
        exe = folder / ("fixture.exe" if os.name == "nt" else "fixture")
        subprocess.run([compiler, "-std=c++17", "-include", catchup.ENV_ON_H, "-O1", "-w",
                        str(folder / "fixture.cpp"), "-o", str(exe)], check=True, timeout=120)
        env = os.environ.copy()
        for name in ("HOS_VIDEO_NO_CATCHUP", "HOS_VIDEO_LOG", "HOS_VIDEO_NO_HOLD"):
            env.pop(name, None)
        result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
        print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="")
        if result.returncode or "ok" not in result.stdout:
            raise SystemExit("a Flush leaves the old stream's time for the next one")


if __name__ == "__main__":
    main()
