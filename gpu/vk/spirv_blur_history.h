// Depth-of-field history blend fix for XC3's half-resolution depth-of-field first pass SPIR-V (ported from
// xc3-ns2-recomp's fefw-recomp nvn_spirv_blur_history.h, [nvn] blur_history).
//
// Xenoblade Chronicles 3's depth of field makes a half-size picture first and then blurs it. For every pixel that first
// pass takes the darkest of four points of the scene, which the game shifts by a part of a pixel each frame, and mixes
// the result with the previous frame's:
//     weight of the new frame = 1 / (difference * 20 + 1)
// so only a large difference is held back. On rock in shade (and wherever the four points find a dark crack in one frame
// and miss it in the next) that step is too small for the formula and the blur spreads the difference into a spot that
// flickers from frame to frame. With `frames` in place of the 1 the new frame never weighs more than 1 / frames, which
// steadies the blend; the rest of the shader stays.
//
// Only a fragment shader with exactly that one division is changed. Longshot's translator (suyu/eden lineage) lowers
// fabs(x) of this shader as bitcast(bitcast(x) & 0x7fffffff) rather than GLSL.std.450 FAbs, so both forms of |x| are
// recognised: the masked bitcast and GLSL FAbs. Idempotent once patched (the |x| * 20 + 1 sum is no longer the divisor
// of 1.0). Leaves every other shader untouched (out is not written unless the patch applies).
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace mkwvk::spirv_blur_history {

inline bool fix(const std::vector<uint32_t>& in, std::vector<uint32_t>& out, float frames = 8.0f) {
    enum : uint32_t {
        OpExtInstImportOp = 11,
        OpExtInstOp = 12,
        OpEntryPointOp = 15,
        OpTypeIntOp = 21,
        OpTypeFloatOp = 22,
        OpConstantOp = 43,
        OpFunctionOp = 54,
        OpBitcastOp = 124,
        OpFDivOp = 136,
        OpBitwiseAndOp = 199,
        ModelFragment = 4,
        GlslFAbs = 4,
        GlslFma = 50,
        kOne = 0x3f800000u,
        kTwenty = 0x41a00000u,
        kAbsMask = 0x7fffffffu,
    };
    if (in.size() < 5 || in[0] != 0x07230203u) return false;
    bool fragment = false;
    uint32_t f32 = 0, glsl = 0;
    size_t first_function_at = 0, hit = 0, divisions = 0;
    std::map<uint32_t, uint32_t> fvalue;  // float constant id -> bits
    std::map<uint32_t, uint32_t> ivalue;  // integer constant id -> value
    std::map<uint32_t, size_t> sums;      // |x| * 20 + 1, by result id
    std::map<uint32_t, bool> absolute;    // float ids that hold |x|
    std::map<uint32_t, bool> masked;      // integer ids that hold bits(x) & 0x7fffffff
    auto is_f = [&](uint32_t id, uint32_t v) {
        const auto c = fvalue.find(id);
        return c != fvalue.end() && c->second == v;
    };
    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16, op = in[i] & 0xffffu;
        if (!len || len > in.size() - i) return false;
        const uint32_t* w = &in[i];
        if (op == OpEntryPointOp && len >= 3) fragment = w[1] == ModelFragment;
        else if (op == OpExtInstImportOp && len >= 6 && std::memcmp(w + 2, "GLSL.std.450", 12) == 0) glsl = w[1];
        else if (op == OpTypeFloatOp && len >= 3 && w[2] == 32) f32 = w[1];
        else if (op == OpConstantOp && len == 4) {
            if (f32 && w[1] == f32) fvalue[w[2]] = w[3];
            else ivalue[w[2]] = w[3];
        }
        else if (op == OpFunctionOp && !first_function_at) first_function_at = i;
        else if (op == OpBitwiseAndOp && len == 5) {
            const auto a = ivalue.find(w[3]), b = ivalue.find(w[4]);
            if ((a != ivalue.end() && a->second == kAbsMask) || (b != ivalue.end() && b->second == kAbsMask)) masked[w[2]] = true;
        }
        else if (op == OpBitcastOp && len == 4 && f32 && w[1] == f32 && masked.count(w[3])) absolute[w[2]] = true;
        else if (op == OpExtInstOp && len == 6 && w[3] == glsl && w[4] == GlslFAbs) absolute[w[2]] = true;
        else if (op == OpExtInstOp && len == 8 && w[3] == glsl && w[4] == GlslFma && absolute.count(w[5]) && is_f(w[6], kTwenty) &&
                 is_f(w[7], kOne))
            sums[w[2]] = i;
        else if (op == OpFDivOp && len == 5 && is_f(w[3], kOne) && sums.count(w[4])) { hit = sums[w[4]]; ++divisions; }
        i += len;
    }
    if (!fragment || divisions != 1 || !first_function_at || !f32) return false;
    const uint32_t id = in[3];
    uint32_t bits;
    std::memcpy(&bits, &frames, sizeof bits);
    out = in;
    out[hit + 7] = id;  // the addend 1.0 becomes `frames`
    out[3] = id + 1;
    out.insert(out.begin() + static_cast<std::ptrdiff_t>(first_function_at), {(4u << 16) | OpConstantOp, f32, id, bits});
    return true;
}

}  // namespace mkwvk::spirv_blur_history
