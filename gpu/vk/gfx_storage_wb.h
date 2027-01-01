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

/// (round122e) XC3's movie draw-once gate read: the movie's YUV-to-RGB vertex program (40d07f17daa38260, its ssbo0 at
/// c0+0x130, one 16 B binding, read-only) adds the gate's xy to its screen position. The gate's writer program
/// (84f5cbfc61564ea5, 16 B ssbo0) stores vec4(100000.0f) into it, pushing the movie quad off screen; the game's CPU
/// resets the same buffer to 0.0f each frame. The gate buffer is allocated per movie (base: 0x7206944e00 / 4f00 / 5000,
/// a DLC movie: 0x7206949500 / 9600), so this is recognised by the reading program and its binding, not its address.
/// build_descriptors binds it from guest memory as it is now (the console's memory is one): the pool mirror holds the
/// GPU's 100000.0f, because the CPU's same-byte 0.0f reset is kept out of the mirror (gfx_kept.h round74) and the
/// write-back is left out (leave_out_writeback).
inline bool movie_gate_read(uint64_t program_key, bool program_is_graphics, uint32_t stage, uint32_t cbuf_index,
                            uint32_t cbuf_offset, bool written, uint32_t count) {
    return program_is_graphics && program_key == 0x40d07f17daa38260ull && stage == 0 && cbuf_index == 0 &&
           cbuf_offset == 0x130 && !written && count == 1;
}

} // namespace gfx_storage_wb
