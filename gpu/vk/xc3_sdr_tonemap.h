// (longshot) ACES fitted SDR shoulder for an HDR scene written into an 8-bit output.
#pragma once

#include <algorithm>

inline float xc3_sdr_aces(float x) {
    x = std::max(x, 0.0f);
    const float numerator = x * (2.51f * x + 0.03f);
    const float denominator = x * (2.43f * x + 0.59f) + 0.14f;
    return denominator > 0.0f ? std::clamp(numerator / denominator, 0.0f, 1.0f) : 0.0f;
}
