#pragma once
#include <cstdint>
// (longshot, RX_VK_OCC_GPU_REPORT) Whether a samples-passed report's single occlusion query can be copied into the
// report's mirror buffer on the GPU at the report (vkCmdCopyQueryPoolResults), before the game's next draw reads it.
// The console writes the report on the GPU timeline: XC3's 492a799e reads the counter record in the same frame as the
// report (a ping-ponged pair of 11-slot banks, 0x7206940600 / 0x7206941100) as a vertex-shader UBO. The CPU-side
// write-then-collect path (occ_collect) put the placeholder in the mirror first, then the collected count a recording
// or two later: the exposure range alternated between placeholder and count every other frame (flashes).
// Conditions: one query whose draw really drew (begun), counted (not overflowed), no colour draw (marked overflow), not
// a flag-only report, and an address. Runs of several queries need their sum on the CPU (occ_collect); they keep that.
namespace occ_gpu_report {
inline bool gpu_copy_wanted(bool samples, bool enabled, uint64_t run_n, bool counted, bool color, bool flag_written,
                            uint64_t addr, bool begun) {
    return samples && enabled && run_n == 1 && counted && !color && !flag_written && addr != 0 && begun;
}
// (RX_VK_OCC_GPU_REPORT) The count word is the GPU's now: only the timestamp stays the replay's CPU word, kept out of
// the mirrors' write-backs (memory_cpu_owned on the timestamp alone lets the write-back carry the GPU count to guest
// memory and tell the shadow of it)
inline bool cpu_owns_timestamp_only(bool samples, bool enabled) { return samples && enabled; }
}   // namespace occ_gpu_report
