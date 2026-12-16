// Bounded diagnostic history only. It never participates in descriptor resolution.
#pragma once
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include "../render/rx_nvn.h"

namespace mkwvk::pool_trace {
struct Entry {
    nvn_pool_trace pool{};
    uint64_t fingerprint = 0, serial = 0, gpu = 0;
    uint32_t width = 0, height = 0, format = 0, target = 0;
    bool known = false;
};
inline uint64_t hash_words(const uint64_t* words, size_t count) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < count; ++i) {
        uint64_t word = words[i];
        for (int byte = 0; byte < 8; ++byte, word >>= 8) hash = (hash ^ (word & 255)) * 0x100000001b3ull;
    }
    return hash;
}
inline Entry texture(const nvn_pool_trace* pool, const nvn_tex& t, const nvn_view* v) {
    Entry out{};
    if (!pool || !pool->cookie) return out;
    out.pool = *pool;
    out.known = true;
    out.serial = t.serial, out.gpu = t.gpu;
    out.width = t.d.width, out.height = t.d.height, out.format = t.d.format, out.target = t.d.target;
    // Canonicalize the effective view, not how its overrides were expressed. In particular a null
    // view, an unset NVN view, and explicit identity overrides select the same subresources.
    const uint32_t levels = std::max(1u, t.d.levels);
    const uint32_t level = std::min(v && v->set_levels ? (uint32_t)v->base_level : 0u, levels - 1);
    const uint32_t nlevels = std::clamp(v && v->set_levels && v->nlevels ? (uint32_t)v->nlevels : levels - level,
                                      1u, levels - level);
    const uint32_t layers = t.d.target == NVN_TEXTURE_TARGET_3D ? 1u : std::max(1u, t.L.layers);
    const uint32_t layer = std::min(v && v->set_layers ? (uint32_t)v->min_layer : 0u, layers - 1);
    const uint32_t nlayers = std::clamp(v && v->set_layers && v->nlayers ? (uint32_t)v->nlayers : layers - layer,
                                      1u, layers - layer);
    const uint64_t words[] = {
        t.gpu, (uint32_t)t.d.flags, (uint32_t)t.d.target, (uint32_t)t.d.format, (uint32_t)t.d.samples,
        t.d.width, t.d.height, t.d.depth, t.d.levels, t.d.stride, (uint8_t)t.d.pkg_block_h,
        t.L.tileH, t.L.tileD, level, nlevels, layer, nlayers,
        v && v->set_format ? (uint32_t)v->format : (uint32_t)t.d.format,
        v && v->set_target ? (uint32_t)v->target : (uint32_t)t.d.target,
        v && v->set_swizzle ? (uint32_t)v->swz[0] : (uint32_t)t.d.swizzle_r,
        v && v->set_swizzle ? (uint32_t)v->swz[1] : (uint32_t)t.d.swizzle_g,
        v && v->set_swizzle ? (uint32_t)v->swz[2] : (uint32_t)t.d.swizzle_b,
        v && v->set_swizzle ? (uint32_t)v->swz[3] : (uint32_t)t.d.swizzle_a,
    };
    out.fingerprint = hash_words(words, sizeof words / sizeof *words);
    return out;
}
inline Entry sampler(const nvn_pool_trace* pool, const nvn_samp_par& p) {
    Entry out{};
    if (!pool || !pool->cookie) return out;
    out.pool = *pool;
    out.known = true;
    const auto bits = [](float value) { return (uint64_t)std::bit_cast<uint32_t>(value); };
    const uint64_t words[] = {p.minf, p.magf, p.ws, p.wt, p.wr, p.cmp_mode, p.cmp_func, p.reduction,
        bits(p.lod_min), bits(p.lod_max), bits(p.lod_bias), bits(p.aniso), bits(p.border[0]), bits(p.border[1]),
        bits(p.border[2]), bits(p.border[3]), bits(p.lod_snap)};
    out.fingerprint = hash_words(words, sizeof words / sizeof *words);
    return out;
}
class Ledger {
    struct Key {
        uint64_t cookie;
        uint32_t slot;
        bool operator==(const Key&) const = default;
    };
    struct Hash { size_t operator()(Key key) const { return (size_t)(key.cookie * 0x9e3779b97f4a7c15ull ^ key.slot); } };
    std::unordered_map<Key, Entry, Hash> entries;
    size_t limit;
public:
    uint64_t dropped = 0;
    explicit Ledger(size_t cap = 65536) : limit(cap) {}
    bool note(uint32_t slot, const Entry& entry) {
        if (!entry.known || !entry.pool.cookie || entry.pool.size <= 0 || slot >= (uint32_t)entry.pool.size) return false;
        const Key key{entry.pool.cookie, slot};
        auto it = entries.find(key);
        if (it != entries.end()) { it->second = entry; return true; }
        if (entries.size() >= limit) { ++dropped; return false; }
        entries.emplace(key, entry);
        return true;
    }
    Entry get(const nvn_pool_trace& pool, uint32_t slot) const {
        if (!pool.cookie || pool.size <= 0 || slot >= (uint32_t)pool.size) return {};
        const auto it = entries.find({pool.cookie, slot});
        return it == entries.end() ? Entry{} : it->second;
    }
};
inline bool disagrees(const Entry& expected, const Entry& winner) {
    return expected.known && winner.known && expected.pool.cookie != winner.pool.cookie &&
           expected.fingerprint != winner.fingerprint;
}
} // namespace mkwvk::pool_trace
