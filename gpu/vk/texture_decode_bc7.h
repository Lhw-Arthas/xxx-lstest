// (longshot) One BC7 (BPTC) block decoded to RGBA8 texels, for the renderer's block-linear layout seam test
// (vk_texture.cpp choose_bc1_decode_tile_h): the decoder itself is texture_decode.cpp's bc7_block.
#pragma once
#include <cstdint>

namespace mkwvk {
void bc7_block_rgba(const uint8_t block[16], uint8_t out[64]);
}   // namespace mkwvk
