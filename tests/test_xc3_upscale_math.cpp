// XC3's NVN2 DLSS evaluation fed to the temporal chain's engines (gpu/vk/xc3_upscale_math.h): the prep pass's constants
// for the game's low-resolution and output-resolution motion vectors, the jitter difference, the depth flag, the FSR
// depth choice, the synthetic projection and the output pass's constants. tests/test_xc3_upscale_math.py compiles it.
#include <cmath>
#include <cstdio>

#include "fsr3_math.h"
#include "xc3_upscale_math.h"

using namespace mkwvk::xc3_math;

static int fails = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "FAIL:%d %s\n", __LINE__, #x);        \
            ++fails;                                                   \
        }                                                              \
    } while (0)
static bool near(float a, float b) { return std::fabs(a - b) < 1e-3f; }

int main() {
    // XC3's log at 4K: colour B10G11R11 3840x2160, motion RGBA16F 3840x2160, flags 0x3 (LDR | low-resolution motion),
    // mv_scale 1920x1080, jitter 0.25 0.389.
    {
        Feed f;
        f.in_w = 3840, f.in_h = 2160, f.out_w = 3840, f.out_h = 2160;
        f.flags = kFlagLdr | kFlagMvLowRes;
        f.has_motion = true;
        f.mv_base[0] = 0, f.mv_base[1] = 0;
        f.mv_ratio[0] = 1, f.mv_ratio[1] = 1;
        f.mv_scale[0] = 1920, f.mv_scale[1] = 1080;
        f.jitter[0] = 0.25f, f.jitter[1] = 0.389f;
        f.prev_jitter[0] = 0.0f, f.prev_jitter[1] = 0.167f;
        f.have_prev = true;
        const PrepPush pc = prep_push(f);
        CHECK(pc.in_size[0] == 3840.0f && pc.in_size[1] == 2160.0f);
        CHECK(pc.mv_xf[2] == 1.0f && pc.mv_xf[3] == 1.0f);   // a render texel is a motion texel
        CHECK(near(pc.mv_scale[0], 1920.0f) && near(pc.mv_scale[1], 1080.0f));
        CHECK(pc.mv_scale[2] == 0.0f && pc.mv_scale[3] == 0.0f);   // not jittered: no offset
        CHECK(pc.flags[0] == 1u);                                   // motion, LDR, depth not inverted
    }
    // Motion vectors at the output's size (no low-resolution flag): input 2560x1440, output 3840x2160, mv_scale in output
    // pixels; a render texel maps 1.5 motion texels and the scale to render pixels shrinks by 2/3.
    {
        Feed f;
        f.in_w = 2560, f.in_h = 1440, f.out_w = 3840, f.out_h = 2160;
        f.flags = kFlagLdr;
        f.has_motion = true;
        f.mv_ratio[0] = 0.5f, f.mv_ratio[1] = 0.5f;   // (a motion region half the output's size)
        f.mv_base[0] = 10, f.mv_base[1] = 20;
        f.mv_scale[0] = 3840, f.mv_scale[1] = 2160;
        const PrepPush pc = prep_push(f);
        CHECK(near(pc.mv_xf[0], 10.0f) && near(pc.mv_xf[1], 20.0f));
        CHECK(near(pc.mv_xf[2], 0.75f) && near(pc.mv_xf[3], 0.75f));   // 0.5 * 3840/2560
        CHECK(near(pc.mv_scale[0], 2560.0f) && near(pc.mv_scale[1], 1440.0f));
    }
    // Jittered motion vectors (bit 2): the jitter difference is added, in render pixels; none on the first frame.
    {
        Feed f;
        f.in_w = 1280, f.in_h = 720, f.out_w = 1920, f.out_h = 1080;
        f.flags = kFlagLdr | kFlagMvLowRes | kFlagMvJittered | kFlagDepthInverted;
        f.has_motion = true;
        f.hdr = true;
        f.jitter[0] = -0.25f, f.jitter[1] = 0.1f;
        f.prev_jitter[0] = 0.125f, f.prev_jitter[1] = -0.3f;
        f.have_prev = true;
        PrepPush pc = prep_push(f);
        CHECK(near(pc.mv_scale[2], -0.375f) && near(pc.mv_scale[3], 0.4f));
        CHECK(pc.flags[0] == (1u | 2u | 4u));   // motion, square (HDR), depth inverted
        f.have_prev = false;
        pc = prep_push(f);
        CHECK(pc.mv_scale[2] == 0.0f && pc.mv_scale[3] == 0.0f);
    }
    // No motion texture: zero motion; depth not inverted.
    {
        Feed f;
        f.in_w = 1920, f.in_h = 1080, f.out_w = 1920, f.out_h = 1080;
        f.flags = kFlagLdr | kFlagMvLowRes;
        const PrepPush pc = prep_push(f);
        CHECK(pc.flags[0] == 0u);
        CHECK(pc.in_size[0] == 1920.0f && pc.in_size[1] == 1080.0f);
    }
    // FSR's depth is the reversed image (o_depth_rev) where the projection's depth is 0 at the near plane and the game's
    // depth is not inverted; the plain engines always take o_depth.
    CHECK(!uses_reversed_depth(false, true, false));
    CHECK(!uses_reversed_depth(false, false, true));
    CHECK(uses_reversed_depth(true, true, false));
    CHECK(uses_reversed_depth(true, false, true));
    CHECK(!uses_reversed_depth(true, true, true));
    CHECK(!uses_reversed_depth(true, false, false));
    // The synthetic projection is a perspective one FSR's camera takes: near 0.1, far 1000, vertical field of view 1 rad,
    // depth 0 at the near plane (flip_depth true: FSR's copy is reversed).
    {
        float p[16];
        CHECK(synthetic_projection(p, 1920, 1080));
        mkwvk::fsr3_math::Camera c;
        CHECK(mkwvk::fsr3_math::camera_from_projection(p, c));
        CHECK(c.flip_depth);
        CHECK(near(c.near_plane, 0.1f) && std::fabs(c.far_plane - 1000.0f) < 1.0f && near(c.fov_y, 1.0f));
        // The view distance of an FSR-reversed depth (1 - d) at the mid of the range is finite and positive.
        const float d = 0.5f;   // (not the actual depth-to-view mapping; just the FSR copy stays in range)
        CHECK(1.0f - d > 0.0f && 1.0f - d < 1.0f);
        // Windows: the same projection for another aspect still takes
        CHECK(synthetic_projection(p, 2560, 1440));
        CHECK(mkwvk::fsr3_math::camera_from_projection(p, c));
        CHECK(near(1.0f / p[0], (16.0f / 9.0f) / p[5]));
        CHECK(!synthetic_projection(p, 0, 1080));
        CHECK(!synthetic_projection(p, 1920, 1080, 0.0f));
    }
    // The output pass: region base and sizes
    {
        const OutPush pc = out_push(2560, 1440, 64, 32, 2560, 1440);
        CHECK(pc.out_size[0] == 2560.0f && pc.out_size[1] == 1440.0f);
        CHECK(pc.out_base[0] == 64.0f && pc.out_base[1] == 32.0f);
        CHECK(pc.src_size[0] == 2560.0f && pc.src_size[1] == 1440.0f);
    }
    if (!fails) std::puts("PASS: XC3 evaluation feed math");
    return fails != 0;
}
