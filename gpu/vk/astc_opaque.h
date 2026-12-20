// (longshot) What a texture's ASTC blocks all are, read from their colour endpoints without decoding their texels
// (texdecode::astc_block_kind): a big ASTC texture kept as BC whose blocks are all opaque can be BC1 (4 bits a texel) rather than
// BC3 (8), half the VRAM, its alpha being 255 everywhere (vk_texture.cpp, RX_VK_ASTC_BC1); one whose blocks are all gray, its
// red, green and blue one value, can be BC5 (two channels: the gray and the alpha), a quarter of RGBA8 (RX_VK_ASTC_BC5).
// tests/test_astc_opaque.py
//
// A block counts as opaque only when every texel's alpha decodes to 255 whatever its weights: an LDR void extent of alpha 255,
// or every partition's two endpoint alphas at 255; as gray when every texel's red, green and blue are one, whatever its weights.
// An error block and an HDR mode count as neither. An all-zero block is an error block too, which decodes to transparent black
// (alpha 0): it clears opaque (alpha 0 is not 255), and leaves gray alone (red, green and blue are one value: zero). Where such a
// block is a texel block, BC1's punch-through code and BC5's red and alpha both zero keep its transparent black (bc3_encode.glsl)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "texdecode/texdecode.h"

namespace astc_opaque {

using mkwvk::texdecode::kAstcGray;
using mkwvk::texdecode::kAstcOpaque;

/// All 16 bytes zero: no block an encoder writes (a reserved mode); the padding of a layout, or an error block
inline bool block_zero(const uint8_t* b) {
    uint64_t lo, hi;
    std::memcpy(&lo, b, 8);
    std::memcpy(&hi, b + 8, 8);
    return (lo | hi) == 0;
}

/// `bytes` of a texture's storage, whole blocks of footprint bw x bh (16 bytes each) and the zero padding between them: the kinds
/// of `want` every block is (`any` set where a block was seen). Stops once none is left. A part of a storage, read on its own
/// (vk_texture.cpp reads a large one on several threads)
inline uint32_t blocks_kinds(const uint8_t* p, size_t bytes, uint32_t bw, uint32_t bh, uint32_t want, bool& any) {
    for (size_t at = 0; at + 16 <= bytes && want; at += 16) {
        if (block_zero(p + at)) {
            // 全零块解码为透明黑 (0,0,0,0)：Alpha=0，不满足任何要求 Alpha=255 的位。
            // 仅保留与其几何性质无关的灰度位；保守起见清除 opaque。
            want &= ~kAstcOpaque;
            any = true;
            continue;
        }
        want = mkwvk::texdecode::astc_block_kind(p + at, bw, bh, want);
        any = true;
    }
    return want;
}

/// No block that is not opaque (`any` set where a block was seen)
inline bool blocks_scan(const uint8_t* p, size_t bytes, uint32_t bw, uint32_t bh, bool& any) {
    return blocks_kinds(p, bytes, bw, bh, kAstcOpaque, any) != 0;
}

/// The whole of a storage: every block opaque, and one at least
inline bool blocks_opaque(const uint8_t* p, size_t bytes, uint32_t bw, uint32_t bh) {
    bool any = false;
    return blocks_scan(p, bytes, bw, bh, any) && any;
}

} // namespace astc_opaque
