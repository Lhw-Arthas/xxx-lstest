// The samples-passed report placeholder (gpu/vk/occ_placeholder.h, RX_VK_OCC_LAST): tests/test_occ_placeholder.py compiles
// and runs this.
#include "../gpu/vk/occ_placeholder.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    using namespace occ_placeholder;
    // (RX_VK_OCC_LAST off: the visible placeholder 4096 as before)
    CHECK(sample_count_placeholder(true, 77, 4096, false, false, true, 1514) == 4096);
    CHECK(sample_count_placeholder(true, 77, 4096, false, false, false, 0) == 4096);
    // (RX_VK_OCC_LAST on: a slot with a collected count keeps it for the next report's placeholder, one frame old)
    CHECK(sample_count_placeholder(true, 77, 4096, false, true, true, 1514) == 1514);
    CHECK(sample_count_placeholder(true, 77, 4096, false, true, true, 0) == 0);   // (a real 0 count is kept too: dark frame)
    // (first report into a slot: no count collected yet: the visible placeholder)
    CHECK(sample_count_placeholder(true, 77, 4096, false, true, false, 0) == 4096);
    // (other counter types are 0)
    CHECK(sample_count_placeholder(false, 77, 4096, false, true, true, 1514) == 0);
    // (an explicit RX_VK_OCC_FIXED keeps its value and overrides the previous count; -1 is the per-draw count)
    CHECK(sample_count_placeholder(true, 77, 4096, true, true, true, 1514) == 4096);
    CHECK(sample_count_placeholder(true, 77, 1, true, true, true, 1514) == 1);
    CHECK(sample_count_placeholder(true, 77, -1, true, true, true, 1514) == 77);
    CHECK(sample_count_placeholder(true, 77, -1, false, false, false, 0) == 77);
    return 0;
}
