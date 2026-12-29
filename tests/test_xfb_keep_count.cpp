// The transform feedback slot written flags across arm (gpu/vk/xfb_slot.h): tests/test_xfb_keep_count.py compiles and
// runs this. A control buffer address's slot keeps the count its last EndTransformFeedback wrote when it is armed
// again (RX_VK_XFB_KEEP_COUNT on, the default), so one section whose Begin was missed does not deadlock the ping-pong
// pair; with the switch off arming clears it again, as before, and the pair stays skipped forever.
#include "../gpu/vk/xfb_slot.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

// One frame of a ping-pong pair: Begin(arm) on one control address, then DrawTransformFeedback from the other.
// Returns whether the DrawTransformFeedback ran (its count was written); `begin_ran` says the section reached
// BeginTransformFeedback (false: the draw was left out before it, so End writes no count).
struct Pair {
    XfbSlotFlags f;
    bool written[2] = {false, false};
    int cur = 0;
    bool draw(int other, bool begin_ran) {
        const bool runs = written[other];
        // the section's counter slot is the armed one: End marks it written only when Begin ran
        if (begin_ran && runs) written[cur] = f.after_end();
        return runs;
    }
    void arm(int slot) {
        cur = slot;
        written[slot] = f.after_arm(written[slot]);
    }
};

int main() {
    // default (on): a brand-new slot is unwritten, End writes it, re-arming keeps it
    {
        XfbSlotFlags f{};
        CHECK(f.after_new_slot() == false);
        CHECK(f.after_end() == true);
        CHECK(f.after_arm(false) == false);
        CHECK(f.after_arm(true) == true);
    }
    // switch off: arming clears, as the old code did
    {
        XfbSlotFlags f{};
        f.keep_on_arm = false;
        CHECK(f.after_new_slot() == false);
        CHECK(f.after_end() == true);
        CHECK(f.after_arm(false) == false);
        CHECK(f.after_arm(true) == false);
    }
    // round94: a draw whose Begin is still owed is never left out for an unready pipeline; outside a section, or after
    // Begin, the pipeline-not-ready skip stays allowed
    CHECK(xfb_draw_may_skip(false, false) == true);
    CHECK(xfb_draw_may_skip(false, true) == true);
    CHECK(xfb_draw_may_skip(true, false) == false);
    CHECK(xfb_draw_may_skip(true, true) == true);
    // a pair that has run for some frames (both counts written), then one frame whose Draw ran but whose Begin was
    // missed: no End count this frame
    for (const bool keep : {true, false}) {
        Pair p;
        p.f.keep_on_arm = keep;
        p.written[0] = p.written[1] = true;
        // frame N: arm slot 0, draw from slot 1 (ran), Begin missed
        p.arm(0);
        CHECK(p.draw(1, false) == true);
        // frame N+1: arm slot 1, draw from slot 0
        p.arm(1);
        const bool next = p.draw(0, true);
        if (keep) {
            CHECK(next == true);   // the slot kept its last End's count: the pair recovers at once
        } else {
            CHECK(next == false);  // cleared on arm: skipped, so slot 1 stays unwritten too: dead forever
            p.arm(0);
            CHECK(p.draw(1, true) == false);
            p.arm(1);
            CHECK(p.draw(0, true) == false);
        }
    }
    std::printf("xfb keep-count slot flags pass\n");
    return 0;
}
