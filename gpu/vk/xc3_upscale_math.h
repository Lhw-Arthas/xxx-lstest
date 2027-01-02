// (longshot) XC3's own NVN2 DLSS evaluation fed to the temporal chain's engines (vk_temporal.cpp temporal_xc3_upscale):
// the plain arithmetic, no Vulkan. tests/test_xc3_upscale_math.cpp checks it.
//
// The game hands over its tone-mapped colour region, depth, motion vectors, jitter, history reset and network builder
// flags (host/nvn_native.c's NVN2 DLSS API; the flags are the NVN2 driver's: LDR 1, motion vectors low resolution 2,
// motion vectors jittered 4, depth inverted 8, auto exposure 0x40). shaders/xc3_dlss_prep.comp copies the three images at
// the render size into the chain's images: colour RGBA16F (raw LDR, or linear light when HDR), depth R32F plain (0 at the
// near plane) and reversed (1 at the near plane: AMD FSR's copy), motion RG16F in render pixels towards the frame before.
// This header works out that pass's constants: the region bases and ratios, the motion's scale to render pixels
// (the game's motion texel * motion scale is in pixels of the input region when the low-resolution flag is set, of the
// output region otherwise: motion vectors at the output's size) and the jitter difference the game's jittered vectors carry.
#pragma once

#include <cmath>
#include <cstdint>

namespace mkwvk::xc3_math {

// The network builder's flags (NVN2's, as fefw-recomp's api_dlss.h has them)
constexpr int32_t kFlagLdr = 0x1;
constexpr int32_t kFlagMvLowRes = 0x2;
constexpr int32_t kFlagMvJittered = 0x4;
constexpr int32_t kFlagDepthInverted = 0x8;
constexpr int32_t kFlagAutoExposure = 0x40;

/// shaders/xc3_dlss_prep.comp's push constants (std430: vec4-aligned, 96 bytes)
struct PrepPush {
    float in_size[4];    ///< xy: the render size (the input region)
    float in_base[4];    ///< xy: the colour region's base in the colour texture
    float depth_xf[4];   ///< xy: the depth region's base, zw: render texel -> depth texel ratio
    float mv_xf[4];      ///< xy: the motion region's base, zw: render texel -> motion texel ratio
    float mv_scale[4];   ///< xy: motion texel -> render pixels, zw: added in render pixels (the jitter difference)
    uint32_t flags[4];   ///< x: bit 0 has motion, bit 1 square the colour (HDR), bit 2 the depth is inverted (near is 1)
};
static_assert(sizeof(PrepPush) == 96, "xc3_dlss_prep.comp's push constants");

/// shaders/xc3_dlss_out.comp's push constants (48 bytes)
struct OutPush {
    float out_size[4];   ///< xy: the output region's size
    float out_base[4];   ///< xy: the output region's base in the game's output texture
    float src_size[4];   ///< xy: the engine's picture size
};
static_assert(sizeof(OutPush) == 48, "xc3_dlss_out.comp's push constants");

/// What the game's evaluation gives the prep pass
struct Feed {
    uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;   ///< render (input region) and output sizes
    int32_t flags = 0;                                    ///< the network builder's flags
    bool has_motion = false, hdr = false;                 ///< no motion texture: zero motion; HDR colour (square it)
    bool have_prev = false;                               ///< a frame before this one (for jittered motion vectors)
    float color_base[2] = {}, depth_base[2] = {}, depth_ratio[2] = {};
    float mv_base[2] = {}, mv_ratio[2] = {};              ///< the motion region's base and ratio, in input or output texels
    float mv_scale[2] = {};                               ///< the game's motion vector scale (x, y)
    float jitter[2] = {}, prev_jitter[2] = {};            ///< the game's jitter, render pixels (x right, y down)
};

/// The input or output region the motion vectors are in (per_w x per_h)
inline void motion_space(int32_t flags, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, uint32_t& per_w,
                         uint32_t& per_h) {
    const bool low = (flags & kFlagMvLowRes) != 0;
    per_w = low ? in_w : out_w, per_h = low ? in_h : out_h;
}

/// The prep pass's constants for the game's evaluation
inline PrepPush prep_push(const Feed& f) {
    PrepPush pc{};
    uint32_t per_w = 0, per_h = 0;
    motion_space(f.flags, f.in_w, f.in_h, f.out_w, f.out_h, per_w, per_h);
    const float pw = (float)(per_w ? per_w : 1), ph = (float)(per_h ? per_h : 1);
    const float iw = (float)(f.in_w ? f.in_w : 1), ih = (float)(f.in_h ? f.in_h : 1);
    pc.in_size[0] = (float)f.in_w, pc.in_size[1] = (float)f.in_h;
    pc.in_base[0] = f.color_base[0], pc.in_base[1] = f.color_base[1];
    pc.depth_xf[0] = f.depth_base[0], pc.depth_xf[1] = f.depth_base[1];
    pc.depth_xf[2] = f.depth_ratio[0], pc.depth_xf[3] = f.depth_ratio[1];
    // (a render texel maps to the motion region's texels at the region's own rate; the ratio the game's region gives is
    // per input or output texel, whichever the motion vectors are at)
    pc.mv_xf[0] = f.mv_base[0], pc.mv_xf[1] = f.mv_base[1];
    pc.mv_xf[2] = f.mv_ratio[0] * pw / iw, pc.mv_xf[3] = f.mv_ratio[1] * ph / ih;
    // (the game's motion texel * scale is in pixels of that region; in render pixels: scale * render / region)
    pc.mv_scale[0] = f.mv_scale[0] * iw / pw, pc.mv_scale[1] = f.mv_scale[1] * ih / ph;
    if ((f.flags & kFlagMvJittered) != 0 && f.have_prev)
        pc.mv_scale[2] = f.jitter[0] - f.prev_jitter[0], pc.mv_scale[3] = f.jitter[1] - f.prev_jitter[1];
    pc.flags[0] = (f.has_motion ? 1u : 0u) | (f.hdr ? 2u : 0u) | ((f.flags & kFlagDepthInverted) != 0 ? 4u : 0u);
    return pc;
}

/// The prep pass writes two depths: o_depth (0 at the near plane: the plain engines' and the reference scene's) and
/// o_depth_rev (1 at the near plane: AMD FSR's passes, vk_fsr3.cpp fsr_depth, and its frame interpolation). FSR's copy of
/// the game's depth is 1 - d when the camera's projection puts the game's depth at 0 near (fsr3_math Camera::flip_depth),
/// and as it is when the projection's depth is already reversed. The prep's o_depth is the game's depth with its depth
/// inverted flag applied (near 0), so FSR's copy is o_depth_rev unless the projection and the game's flag disagree.
inline bool uses_reversed_depth(bool engine_fsr_depth, bool projection_flip_depth, bool game_depth_inverted) {
    if (!engine_fsr_depth) return false;   // (the plain engines: o_depth, 0 at the near plane)
    return projection_flip_depth != game_depth_inverted;
}

/// The output pass's constants: the engine's picture (src_w x src_h) into the game's output region (out_w x out_h at
/// out_base)
inline OutPush out_push(uint32_t out_w, uint32_t out_h, uint32_t out_base_x, uint32_t out_base_y, uint32_t src_w,
                        uint32_t src_h) {
    OutPush pc{};
    pc.out_size[0] = (float)out_w, pc.out_size[1] = (float)out_h;
    pc.out_base[0] = (float)out_base_x, pc.out_base[1] = (float)out_base_y;
    pc.src_size[0] = (float)src_w, pc.src_size[1] = (float)src_h;
    return pc;
}

/// A plain OpenGL-style perspective projection (row major, clip = p * view; its w row 0 0 -1 0), the game's depth 0 at
/// the near plane and 1 at the far: what the chain's engines take when the game's own camera was not found this frame
/// (fsr3_math::camera_from_projection reads near, far, field of view and the depth direction from it). False for sizes
/// or planes that are not one.
inline bool synthetic_projection(float p[16], uint32_t w, uint32_t h, float near_z = 0.1f, float far_z = 1000.0f,
                                 float fov_y = 1.0f) {
    for (int i = 0; i < 16; i++) p[i] = 0.0f;
    if (!w || !h || !(near_z > 0.0f) || !(far_z > near_z) || !(fov_y > 0.0f) || !(fov_y < 3.14159265f)) return false;
    const float f = 1.0f / std::tan(fov_y * 0.5f);
    const float aspect = (float)w / (float)h;
    p[0] = f / aspect;
    p[5] = f;
    p[10] = -(far_z + near_z) / (far_z - near_z);
    p[11] = -2.0f * far_z * near_z / (far_z - near_z);
    p[14] = -1.0f;
    return true;
}

} // namespace mkwvk::xc3_math
