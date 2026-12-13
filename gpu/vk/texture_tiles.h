// CPU upload of complete 64-byte by 8-row Switch 1 GOBs (Tegra X1 order).
// XC3 Switch 2 Edition runs the Switch 1 graphics stack (Maxwell shaders) on Switch 2
// hardware, so its pre-tiled texture data uses the legacy GOB byte order (bits 5/6 NOT swapped).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace mkwvk::texture_tiles {
inline bool unswizzle(std::span<uint8_t> dest, std::span<const uint8_t> src,
                      uint64_t pitch, uint32_t height, uint32_t tile_height) {
    if (!pitch || pitch % 64 || !height || height % 8 || tile_height > 5 || pitch > dest.size() / height)
        return false;
    const std::size_t columns = std::size_t(pitch / 64);
    const std::size_t rows = height / 8;
    const std::size_t rows_per_block = std::size_t{1} << tile_height;
    const std::size_t padded_rows = (rows + rows_per_block - 1) / rows_per_block * rows_per_block;
    if (columns > src.size() / padded_rows / 512) return false;

    // Switch 1 (Tegra X1) GOB row layout (matches XC3-PC-PORT GPU untile shader for sw2=0):
    // row_offset(y) = (y/2)*64 + (y%2)*16
    // four 16-byte segments per row at: base, base+32, base+256, base+288
    for (std::size_t y = 0; y < rows; ++y) {
        const std::size_t top = y & ~(rows_per_block - 1);
        for (std::size_t x = 0; x < columns; ++x) {
            const uint8_t* in = src.data() + (top * columns + x * rows_per_block + (y - top)) * 512;
            uint8_t* out = dest.data() + y * 8 * pitch + x * 64;
            for (std::size_t line = 0; line < 8; ++line) {
                const std::size_t base = (line >> 1) * 64 + (line & 1) * 16;
                const uint8_t* row = in + base;
                auto* d = out + line * pitch;
                std::memcpy(d, row, 16);
                std::memcpy(d + 16, row + 32, 16);
                std::memcpy(d + 32, row + 256, 16);
                std::memcpy(d + 48, row + 288, 16);
            }
        }
    }
    return true;
}
} // namespace mkwvk::texture_tiles
