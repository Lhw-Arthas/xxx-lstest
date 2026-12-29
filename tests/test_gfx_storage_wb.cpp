// The graphics storage write-back rule (gpu/vk/gfx_storage_wb.h): tests/test_gfx_storage_wb.py compiles and runs this.
#include "../gpu/vk/gfx_storage_wb.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    using namespace gfx_storage_wb;
    // (RX_VK_GFX_STORAGE_WB=0, writeback_on false): a graphics program's written ordinary storage buffer is left out
    CHECK(leave_out_writeback(true, true, false, false));
    // (writeback on, the default): every written binding is written back as before
    CHECK(!leave_out_writeback(true, true, false, true));
    // (a bare pointer's range is handled by its own first-64-byte rule, not this one)
    CHECK(!leave_out_writeback(true, true, true, false));
    // (a read binding is never written back)
    CHECK(!leave_out_writeback(true, false, false, false));
    // (compute dispatches and XFB keep their write-back)
    CHECK(!leave_out_writeback(false, true, false, false));
    // (round90 RX_VK_GFX_STORAGE_WB_MAX_KB: a small binding gets its write-back even where the rule leaves graphics storage out)
    CHECK(small_binding_written_back(384u << 10, 0x14de0));
    CHECK(!small_binding_written_back(384u << 10, (384u << 10) + 1));
    CHECK(!small_binding_written_back(0, 0x600));
    return 0;
}
