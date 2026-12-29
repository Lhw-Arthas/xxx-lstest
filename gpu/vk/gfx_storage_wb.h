// (longshot) Which written storage buffers a draw's descriptor binding leaves out of the end-of-submission write-back.
//
// XC3's (NS2) effects update their particles from vertex programs over roughly 300 KiB ranges that the game also writes
// on the CPU. Writing the whole range back from the mirror over guest memory replaced the CPU's next-frame words and
// the waterfall mist blinked at high render scale; the reference runtime turns [nvn] mirror_gfx_storage_writeback off
// for XC3. RX_VK_GFX_STORAGE_WB=0 ports that rule: a graphics program's written storage buffer stays in the mirror (and
// is read there and synced from CPU pages as before), with no write-back to guest memory. Compute dispatches, XFB and
// other written buffers keep their write-back.
#pragma once
#include <cstdint>

namespace gfx_storage_wb {

/// A storage buffer descriptor of `program_is_graphics`, written by the program, not a bare pointer range, and the
/// switch's state: true leaves out the end-of-submission write-back for this binding.
inline bool leave_out_writeback(bool program_is_graphics, bool written, bool bare, bool writeback_on) {
    return program_is_graphics && written && !bare && !writeback_on;
}

/// (round90) RX_VK_GFX_STORAGE_WB_MAX_KB (`max_bytes`, 0: none): a binding left out by the rule above whose range is at most
/// `max_bytes` is written back after all. XC3's vertex-shader particle buffers the CPU also writes are a few hundred KiB;
/// the large pools the CPU never reads are left in the mirror.
inline bool small_binding_written_back(uint64_t max_bytes, uint64_t binding_bytes) {
    return max_bytes != 0 && binding_bytes <= max_bytes;
}

} // namespace gfx_storage_wb
