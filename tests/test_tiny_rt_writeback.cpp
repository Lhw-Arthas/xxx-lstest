// The 1x1 render-target write-back rule (gpu/vk/tiny_rt_writeback.h, RX_VK_TINY_RT_WB): tests/test_tiny_rt_writeback.py
// compiles and runs this.
#include "../gpu/vk/tiny_rt_writeback.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    // (XC3's ping-pong 1x1 R16F colour targets: 2 bytes a texel, in pool memory, switch on)
    CHECK(tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    // (a 4-byte 1x1 colour target, the top of the size range)
    CHECK(tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 16, 0, 0x7219e2b600ull, 65536));
    // (the switch off: nothing copied)
    CHECK(!tiny_rt_writeback::wanted(false, 1, 1, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    // (not a single 1 x 1, single-level, single-layer, single-sample colour target)
    CHECK(!tiny_rt_writeback::wanted(true, 2, 1, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 2, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 2, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 2, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 2, 1, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 2, true, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, false, false, false, 2, 0, 0x7219e2b600ull, 0x1000));
    // (special storage: ASTC/BC/sparse/skipped; and 3D)
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, true, false, 2, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, true, 2, 0, 0x7219e2b600ull, 0x1000));
    // (no texel size, too large a texel, skipped storage, virtual pool, storage too small or too large)
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 0, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 17, 0, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 2, 1, 0x7219e2b600ull, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 2, 0, 1ull << 40, 0x1000));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 1));
    CHECK(!tiny_rt_writeback::wanted(true, 1, 1, 1, 1, 1, 1, true, false, false, 2, 0, 0x7219e2b600ull, 65537));
    // (the copy is applied once the timeline completed the value it is in)
    CHECK(!tiny_rt_writeback::due(0, 100));
    CHECK(!tiny_rt_writeback::due(50, 49));
    CHECK(tiny_rt_writeback::due(50, 50));
    CHECK(tiny_rt_writeback::due(50, 51));
    return 0;
}
