// The 1x1 render targets whose texels the game's CPU reads from the texture's storage (vk_texture.cpp, RX_VK_TINY_RT_WB).
// tests/test_tiny_rt_writeback.py
//
// On the console a drawn texture is in its memory once the GPU has drawn it. XC3's ping-pong 1x1 R16F auto-exposure
// luminance targets are read by the game's CPU straight from the storage, without nvnTextureReadTexels /
// nvnTextureInvalidateTexels, so nothing asks the renderer to write them back: the CPU reads the bytes the storage
// had before. The reference renderer copies small (1x1) uncompressed colour render targets into their guest pool
// storage at the end of each submission for the same reason (fefw-recomp MODIFICATIONS.md, "1x1 CPU-accessible
// uncompressed colour render targets", issues #149/#168).
#pragma once
#include <cstdint>

namespace tiny_rt_writeback {

// A 1 x 1, single-level, single-layer, single-sample, uncompressed colour target in a pool's own memory (not a virtual
// pool's). `special`: ASTC/BC/sparse/skipped storage that is not its texels laid out as rendered; `type3d`: a 3D image.
inline bool wanted(bool on, uint32_t width, uint32_t height, uint32_t depth, uint32_t layers, uint32_t levels,
                   uint32_t samples, bool color_aspect, bool special, bool type3d, int bpb, uint32_t skip, uint64_t gpu,
                   uint64_t guest_size) {
    return on && width == 1 && height == 1 && depth == 1 && layers == 1 && levels == 1 && skip == 0 && samples == 1 &&
           color_aspect && !special && !type3d && bpb > 0 && bpb <= 16 && gpu < (1ull << 40) &&
           guest_size >= (uint64_t)bpb && guest_size <= 65536;
}

// The copy is in a recording that signals `copy_value` on the recordings' timeline; it may be applied once the GPU has
// completed that value.
inline bool due(uint64_t copy_value, uint64_t completed) { return copy_value != 0 && completed >= copy_value; }

} // namespace tiny_rt_writeback
