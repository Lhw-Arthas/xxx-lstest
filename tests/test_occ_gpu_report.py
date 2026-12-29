"""The GPU-side samples-passed report copy rule (gpu/vk/occ_gpu_report.h, RX_VK_OCC_GPU_REPORT) and its wiring.

Compiles and runs the gating rule, and checks that vk_replay.cpp copies a single begun query's result into the report
buffer with vkCmdCopyQueryPoolResults and a transfer-write -> shader-read barrier at NOP_REPORT_COUNTER, keeps only the
timestamp word CPU-owned, clears the begun flag when a query is handed out, and that vk_draw.cpp sets it in
OccGuard::issue only when the query is really begun.

python -I -B tests/test_occ_gpu_report.py [--cxx g++]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

RUN_ALL_ARGS = ["--cxx", "g++"]

ROOT = Path(__file__).resolve().parents[1]


def need(where, text, needles):
    for needle in needles:
        if needle not in text:
            raise SystemExit(where + " no longer has: " + needle)


def check_source():
    rep = (ROOT / "gpu/vk/vk_replay.cpp").read_text(encoding="utf-8")
    need("vk_replay.cpp", rep, ['#include "occ_gpu_report.h"',
                                  'env_on("RX_VK_OCC_GPU_REPORT")',
                                  "occ_gpu_report::cpu_owns_timestamp_only(samples, occ_gpu_report_on())",
                                  "occ_gpu_report::gpu_copy_wanted(samples, occ_gpu_report_on(), occ_run.n, occ_run.counted, occ_run.color,",
                                  "occ_query_begun_clear(da.occ_query);",
                                  "vkCmdCopyQueryPoolResults(cmd, occ_pool, (uint32_t)(occ_run.first % kOccPool), 1, dst.buffer, dst.offset, 8,",
                                  "VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT",
                                  "VK_ACCESS_2_TRANSFER_WRITE_BIT",
                                  "VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_HOST_READ_BIT"])
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    need("vk_draw.cpp", draw, ["occ_query_begun_set(q);",
                               "void occ_query_begun_set(uint32_t q)",
                               "void occ_query_begun_clear(uint32_t q)",
                               "bool occ_queries_begun(uint64_t first, uint64_t n)"])
    head = (ROOT / "gpu/vk/vk_draw.h").read_text(encoding="utf-8")
    need("vk_draw.h", head, ["void occ_query_begun_set(uint32_t q);",
                             "void occ_query_begun_clear(uint32_t q);",
                             "bool occ_queries_begun(uint64_t first, uint64_t n);"])
    # (the report's CPU ownership must go through the rule, not the old unconditional whole-record ownership)
    if "memory_cpu_owned(host->gpu_guest(c.addr), sizeof rec);" in rep:
        raise SystemExit("vk_replay.cpp still keeps the whole report out of write-backs unconditionally")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    check_source()
    with tempfile.TemporaryDirectory(prefix="occ-gpu-report-", ignore_cleanup_errors=True) as tmp:
        exe = Path(tmp) / "occ-gpu-report"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        str(ROOT / "tests/test_occ_gpu_report.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("occ gpu report rule passes")


if __name__ == "__main__":
    main()
