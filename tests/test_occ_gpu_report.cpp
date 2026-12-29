// The GPU-side report copy rule (gpu/vk/occ_gpu_report.h, RX_VK_OCC_GPU_REPORT): tests/test_occ_gpu_report.py compiles
// and runs this.
#include "../gpu/vk/occ_gpu_report.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    using namespace occ_gpu_report;
    // (a single begun, counted samples-passed report with no colour draw: copied on the GPU)
    CHECK(gpu_copy_wanted(true, true, 1, true, false, false, 0x7206940600ull, true));
    // (the switch off: no GPU copy)
    CHECK(!gpu_copy_wanted(true, false, 1, true, false, false, 0x7206940600ull, true));
    // (a run of several queries: summed on the CPU)
    CHECK(!gpu_copy_wanted(true, true, 0, true, false, false, 0x7206940600ull, true));
    CHECK(!gpu_copy_wanted(true, true, 2, true, false, false, 0x7206940600ull, true));
    // (overflowed run, colour draw, flag-only report, address 0, query never begun: CPU path)
    CHECK(!gpu_copy_wanted(true, true, 1, false, false, false, 0x7206940600ull, true));
    CHECK(!gpu_copy_wanted(true, true, 1, true, true, false, 0x7206940600ull, true));
    CHECK(!gpu_copy_wanted(true, true, 1, true, false, true, 0x7206940600ull, true));
    CHECK(!gpu_copy_wanted(true, true, 1, true, false, false, 0, true));
    CHECK(!gpu_copy_wanted(true, true, 1, true, false, false, 0x7206940600ull, false));
    // (other counter types are untouched)
    CHECK(!gpu_copy_wanted(false, true, 1, true, false, false, 0x7206940600ull, true));
    // (only the timestamp word stays the replay's CPU word for samples reports with the switch on)
    CHECK(cpu_owns_timestamp_only(true, true));
    CHECK(!cpu_owns_timestamp_only(true, false));
    CHECK(!cpu_owns_timestamp_only(false, true));
    return 0;
}
