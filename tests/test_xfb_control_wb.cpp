// The transform feedback control word write-out switch (gpu/vk/compat/longshot_env.h): tests/test_xfb_control_wb.py
// compiles and runs this. Unset: on (NVN's control word holds the byte count at End/Pause). Set off: off, the old
// private-counter-only behaviour.
#include "../gpu/vk/compat/longshot_env.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

#if defined(_WIN32)
static void set_env(const char* v) {
    char buf[64];
    if (!v) {
        _putenv("RX_VK_XFB_CONTROL_WB=");
        return;
    }
    std::snprintf(buf, sizeof buf, "RX_VK_XFB_CONTROL_WB=%s", v);
    _putenv(buf);
}
#else
static void set_env(const char* v) {
    if (v) setenv("RX_VK_XFB_CONTROL_WB", v, 1);
    else unsetenv("RX_VK_XFB_CONTROL_WB");
}
#endif

int main() {
    set_env(nullptr);
    CHECK(env_on_or("RX_VK_XFB_CONTROL_WB", 1));
    set_env("0");
    CHECK(!env_on_or("RX_VK_XFB_CONTROL_WB", 1));
    set_env("off");
    CHECK(!env_on_or("RX_VK_XFB_CONTROL_WB", 1));
    set_env("1");
    CHECK(env_on_or("RX_VK_XFB_CONTROL_WB", 1));
    std::printf("xfb control write-out switch passes\n");
    return 0;
}
