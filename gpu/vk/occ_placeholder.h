// (longshot) The value a samples-passed report writes into its counter slot before the GPU's count is collected
// (RX_VK_OCC_LAST). XC3's exposure counter page (0x7206940000) has two banks of 11 slots that the game reports into
// and 492a799e reads as UBOs; the game ping-pongs them, so a frame reads the bank reported a frame before. Longshot
// writes the visible placeholder 4096 in stream order and the real count later (occ_collect, 1.3-1.7 recordings
// after the report); on the frames whose bank was reported again before its read, 492a799e saw 4096 for all 11 slots
// while the next frame read the collected real counts (probe_4277: c4..c14 word 0 = 00001000/00000000/… vs
// 00000000/00000000/…/000005ea/00002cb5/…, alternating every frame), making the exposure range jump every other frame
// and the #13 haze/blue layer flash. With RX_VK_OCC_LAST=1 a report writes the slot's last collected real count (one
// frame old, as a ping-ponged console read would be) instead of 4096, until a count is collected or the slot is first
// seen; RX_VK_OCC_FIXED set explicitly keeps that value.
#pragma once

#include <cstdint>

namespace occ_placeholder {

inline uint64_t sample_count_placeholder(bool samples, uint64_t samples_passed, int64_t fixed, bool fixed_set,
                                         bool keep_previous, bool has_previous, uint64_t previous) {
    if (!samples) return 0;
    if (fixed_set) return fixed >= 0 ? (uint64_t)fixed : samples_passed;
    if (keep_previous && has_previous) return previous;
    return fixed >= 0 ? (uint64_t)fixed : samples_passed;
}

}   // namespace occ_placeholder
