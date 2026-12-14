"""Check that WaitAny consumes an auto-clear periodic timer once per deadline.

python -I -B tests/test_multiwait_timer.py [--cxx clang++]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL_ARGS = ["--cxx", "{cxx}"]


HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <initializer_list>
enum { K_EVENT, K_TIMER, K_SEMA, K_QUEUE };
enum { H_EVENT, H_TIMER, H_THREAD, H_SEMA, H_QUEUE_NOT_EMPTY, H_QUEUE_NOT_FULL, H_NATIVE };
typedef struct { int held; } SRWLOCK;
typedef struct { int wakes; } CONDITION_VARIABLE;
static void AcquireSRWLockExclusive(SRWLOCK *lk) { if (lk->held++) __builtin_trap(); }
static void ReleaseSRWLockExclusive(SRWLOCK *lk) { if (--lk->held) __builtin_trap(); }
typedef struct Obj { uint64_t key, event; int sem_max, sem, qlen, qcap; int autoclear; int signaled; int64_t due_ns, period_ns; SRWLOCK lk; CONDITION_VARIABLE cv; } Obj;
static Obj timer;
static int64_t now_ns = 100;
static Obj *obj_nockpt(uint64_t key, int kind) { (void)key; (void)kind; return &timer; }
static int64_t hos_now_ns(void) { return now_ns; }
static int event_peek(Obj *e) { if (!e->signaled) return 0; if (!e->autoclear) return 1; e->signaled = 0; return 1; }
typedef struct { uint64_t x[32]; } Ctx;
#define ARG(i) (c->x[i])
#define HLE(name) static void name(Ctx *c)
static Obj *obj(uint64_t key, int kind) { return obj_nockpt(key, kind); }
static void WakeAllConditionVariable(CONDITION_VARIABLE *cv) { cv->wakes++; }
static int pokes;
static void poke_multiwait(Obj *t) { if (t->lk.held) __builtin_trap(); pokes++; }
TIMER_STOP
HOLDER_READY
int main(void) {
    Obj holder = {0};
    holder.event = 1;
    holder.sem_max = H_TIMER;
    timer.due_ns = 100;
    timer.period_ns = 10;
    timer.autoclear = 1;
    if (!holder_ready(&holder, 1)) { puts("FAIL: due timer was not ready"); return 1; }
    if (holder_ready(&holder, 1)) { puts("FAIL: auto-clear periodic timer stayed ready after consumption"); return 1; }
    now_ns = 110;
    if (!holder_ready(&holder, 1)) { puts("FAIL: periodic timer was not ready at its next deadline"); return 1; }
    if (holder_ready(&holder, 1)) { puts("FAIL: periodic timer fired more than once at one deadline"); return 1; }
    timer.due_ns = 100;
    timer.period_ns = 0;
    now_ns = 100;
    if (!holder_ready(&holder, 1) || holder_ready(&holder, 1)) { puts("FAIL: auto-clear one-shot timer was not consumed"); return 1; }
    timer.due_ns = 100;
    timer.period_ns = 10;
    now_ns = 145;
    if (!holder_ready(&holder, 1) || timer.due_ns != 150 || holder_ready(&holder, 1)) {
        puts("FAIL: missed periodic ticks were not coalesced"); return 1;
    }
    timer.autoclear = 0;
    now_ns = 150;
    if (!holder_ready(&holder, 1) || !holder_ready(&holder, 1) || timer.due_ns != 150) {
        puts("FAIL: a manual-clear timer lost its signal"); return 1;
    }
    timer.autoclear = 1;
    timer.period_ns = INT64_MAX;
    timer.due_ns = now_ns = 100;
    if (!holder_ready(&holder, 1) || timer.due_ns != 0 || holder_ready(&holder, 1)) {
        puts("FAIL: an unrepresentable deadline wrapped into a ready timer"); return 1;
    }
    timer.period_ns = 10;
    timer.due_ns = now_ns = 100;
    if (!holder_ready(&holder, 0) || timer.due_ns != 100 || !holder_ready(&holder, 1)) {
        puts("FAIL: a diagnostic snapshot consumed the timer"); return 1;
    }
    holder.sem_max = H_EVENT;
    timer.signaled = 1;
    if (!holder_ready(&holder, 0) || !timer.signaled || !holder_ready(&holder, 1) || timer.signaled) {
        puts("FAIL: a diagnostic snapshot consumed the event"); return 1;
    }
    holder.sem_max = H_TIMER;
    Ctx c = {{1}};
    for (int ac = 0; ac < 2; ac++) {
        for (int64_t period : {int64_t{0}, int64_t{10}}) {
            timer.autoclear = ac;
            timer.due_ns = 100;
            timer.period_ns = period;
            timer.signaled = 1;
            _ZN2nn2os14StopTimerEventEPNS0_14TimerEventTypeE(&c);
            if (timer.due_ns || timer.period_ns || timer.signaled != 1 || timer.lk.held) {
                puts("FAIL: stop did not disarm the timer while preserving its signal"); return 1;
            }
            now_ns = 1000;
            if (!holder_ready(&holder, 1) || holder_ready(&holder, 1) != !ac) {
                puts("FAIL: stopped timer lost its observable signal or clear mode"); return 1;
            }
            timer.signaled = 0;
            if (holder_ready(&holder, 1)) { puts("FAIL: stopped deadline fired again"); return 1; }
            _ZN2nn2os14StopTimerEventEPNS0_14TimerEventTypeE(&c);
        }
    }
    if (pokes != 8 || timer.cv.wakes != 8) { puts("FAIL: stopped timer waiters not notified"); return 1; }
    puts("ok: timer deadlines, clear modes, snapshots and stop lifecycle");
    return 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    parser.add_argument("--source", type=Path, default=ROOT / "host/nn_os_sync.c")
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8")
    compiler = shutil.which(args.cxx)
    if not compiler:
        raise SystemExit("C++ compiler not found: " + args.cxx)
    fixture = HARNESS.replace("HOLDER_READY", block(source, "static int holder_ready("))
    marker = "HLE(_ZN2nn2os14StopTimerEventEPNS0_14TimerEventTypeE)"
    if marker not in source:
        raise SystemExit("FAIL: StopTimerEvent has no host implementation; the guest SDK reads uninitialized timer internals")
    fixture = fixture.replace("TIMER_STOP", block(source, marker))
    with tempfile.TemporaryDirectory(prefix="multiwait-timer-") as temporary:
        folder = Path(temporary)
        (folder / "fixture.cpp").write_text(fixture, encoding="utf-8")
        exe = folder / ("fixture.exe" if os.name == "nt" else "fixture")
        subprocess.run([compiler, "-std=c++17", "-O1", "-w", str(folder / "fixture.cpp"), "-o", str(exe)], check=True,
                       timeout=120)
        result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(result.stdout.strip())
        if result.returncode:
            raise SystemExit("FAIL: extracted timer holder behavior")


if __name__ == "__main__":
    main()
