"""Check RequestSyncPointEvent clears a prior manual-reset signal before arming a new fence.

Run: python -I -B tests/test_nn_syncpoint_event.py [--cc clang]
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block
from compiler_command import compiler_command, parse_compiler

ROOT = Path(__file__).resolve().parents[1]
SYMBOL = "_ZN2nn6syncpt3sdk21RequestSyncPointEventEPNS1_18SyncPointEventTypeERKNS1_15SyncPointHandleE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc")
    parser.add_argument("--source", type=Path, default=ROOT / "host" / "nn_syncpt.c")
    args = parser.parse_args()
    cc = parse_compiler(args.cc) if args.cc else compiler_command("CC", "clang", "gcc")
    if not cc or not cc[0]:
        raise SystemExit("missing C compiler (set CC or pass --cc)")

    function = block(args.source.read_text(encoding="utf-8"), "HLE(" + SYMBOL + ")")
    harness = r'''
#include <stdint.h>
#include <stdio.h>
typedef struct { uint64_t x[32]; } Ctx;
typedef long LONG;
#define HLE(sym) static void sym(Ctx *c)
#define ARG(n) (c->x[n])
#define RET(value) (c->x[0] = (uint64_t)(value))
#define G64(address) (*(uint64_t *)(uintptr_t)(address))
static LONG InterlockedIncrement(volatile LONG *value) { return ++*value; }
static void hos_log(const char *format, ...) { (void)format; }
static int event_signaled, clear_calls, signal_calls;
static uint64_t cleared_event, deferred_event, deferred_handle, signaled_event;
static void imp__ZN2nn2os16ClearSystemEventEPNS0_15SystemEventTypeE(Ctx *c) {
    clear_calls++;
    cleared_event = c->x[0];
    event_signaled = 0;
    c->x[0] = 0;
}
static int hos_video_sync_defer(uint64_t event, uint64_t handle) {
    deferred_event = event;
    deferred_handle = handle;
    return handle == 0x1234;
}
static void hos_system_event_signal(uint64_t event) {
    signal_calls++;
    signaled_event = event;
    event_signaled = 1;
}
''' + function + r'''
int main(void) {
    Ctx c = {0};
    uint64_t handle = 0x1234;
    c.x[0] = 0x1000;
    c.x[1] = (uint64_t)(uintptr_t)&handle;
    event_signaled = 1;
    ''' + SYMBOL + r'''(&c);
    if (clear_calls != 1 || cleared_event != 0x1000 || deferred_event != 0x1000 || deferred_handle != 0x1234 ||
        signal_calls != 0 || event_signaled) {
        fprintf(stderr, "FAIL: deferred fence request kept a stale signal or lost its event/handle\n");
        return 1;
    }
    handle = 0;
    c.x[0] = 0x2000;
    event_signaled = 1;
    ''' + SYMBOL + r'''(&c);
    if (clear_calls != 2 || cleared_event != 0x2000 || deferred_event != 0x2000 || deferred_handle != 0 ||
        signal_calls != 1 || signaled_event != 0x2000 || !event_signaled) {
        fprintf(stderr, "FAIL: an already-reached fence was not signaled after clearing\n");
        return 1;
    }
    puts("PASS: sync-point requests clear stale signals and signal reached fences");
    return 0;
}
'''
    with tempfile.TemporaryDirectory(prefix="nn-syncpoint-event-") as tmp:
        cfile = Path(tmp) / "syncpoint_event.c"
        exe = Path(tmp) / ("syncpoint_event.exe" if sys.platform == "win32" else "syncpoint_event")
        cfile.write_text(harness, encoding="utf-8")
        subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-Wno-unused-function",
                             str(cfile), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
