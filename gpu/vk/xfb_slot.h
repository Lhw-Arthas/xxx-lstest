#pragma once
// (round93) The written flags of the transform feedback control slots (game_xfb_arm / game_xfb_end_in_pass /
// game_xfb_draw in vk_draw.cpp). Each control buffer address owns a slot in the private counter buffer; `written` says
// that slot holds a byte count an EndTransformFeedback wrote there. DrawTransformFeedback reads that count (none: the
// draw is skipped, zero vertices, as the reference runtime does).
//
// BeginTransformFeedback does not clear the counter memory: a slot keeps the count its last End wrote until this
// section's End overwrites it, so re-arming the same control address keeps `written` (RX_VK_XFB_KEEP_COUNT, default
// on). The arm used to clear it on every call. When one section's Begin was missed (a draw skipped, a pipeline not
// ready) its End wrote no count, the next frame's DrawTransformFeedback from that slot was skipped as well and cleared
// the other parity's flag in turn: the pair stayed dead with its two ping-pong buffers frozen at different frames' states
// (the #13 fog layer's alternating flash). RX_VK_XFB_KEEP_COUNT=0 restores the clearing.
struct XfbSlotFlags {
    bool keep_on_arm = true;   // set from RX_VK_XFB_KEEP_COUNT (env_on_or("RX_VK_XFB_KEEP_COUNT", 1))
    bool after_new_slot() const { return false; }   // a control address the table has not seen (or whose slot was evicted)
    bool after_arm(bool written_before) const { return keep_on_arm ? written_before : false; }
    bool after_end() const { return true; }   // EndTransformFeedback wrote this section's byte count into the slot
};

// (round94) A draw inside a transform feedback section whose BeginTransformFeedback is still owed (g_xfb.active and not
// g_xfb.began) must not take a "pipeline not ready" skip: leaving the draw out leaves BeginTransformFeedback unissued
// too, EndTransformFeedback writes no count, and the section's control buffer is never marked written. The reference
// runtime builds the pipeline and begins the section in the same begin_draw; it never drops the section's draw.
// Only a draw after Begin may be left out, and a draw outside a section as before.
inline bool xfb_draw_may_skip(bool xfb_active, bool xfb_began) { return !xfb_active || xfb_began; }
