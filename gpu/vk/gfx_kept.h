// (longshot) Graphics storage ranges kept in the pool mirror (RX_VK_GFX_STORAGE_WB=0).
//
// A graphics program's written storage binding is served from the pool's device-local mirror and left out of the
// end-of-submission write-back (gfx_storage_wb.h), so guest memory never receives its bytes. The replay stamps the
// page (memory_stamp_gpu) for its mirror syncs and captures, and any later CPU write elsewhere on the same 4 KiB page
// (NOP_REPORT_COUNTER's report slots share page 0x7206940000 with 492a799e's 64 B exposure output at +0x400/+0x500)
// makes mirror_sync copy the CPU's whole page over the mirror: the GPU's bytes there were lost (RX_VK_MEM_CHECK:
// "a storage buffer the program writes492a799ed396c3bb x249: 12 words of page 0x7206940000 at +0x500, mirror
// 3c90d0c4 copy 00000000"). This table records those GPU-written ranges with the recording value that wrote them;
// mirror_sync leaves the range out of its page copy while the GPU write is the newest writer: in the recording that
// wrote it (value >= current recording), or while the page's capture was taken at or before the write (the GPU's
// bytes are newer than that CPU page).
//
// (round74) A capture taken at a later submission has only guest memory's bytes, which never received the GPU's
// write (the write-back is left out), so its bytes in a kept range are stale whenever the CPU did not write that
// range again: the 492a799e/0ed908fb output at +0x400/+0x500 was replaced by the capture's zeros every frame
// (4000+ replaced-word reports a run) and the shaders reading it saw 0 exposure. A later capture's bytes are now
// compared with the bytes the previous capture had in the range: equal means the CPU did not write the range
// (guest memory still holds what it held then) and the GPU's bytes stay in the mirror; different means the CPU
// wrote it again (XC3's particle buffers the game also writes each frame) and the range is copied as before. A
// live (uncaptured) page sync keeps the range only while it was written in the recording being made: an earlier
// write's live page is the CPU's to overwrite as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gfx_kept {

constexpr uint64_t kPage = 4096;
// (the most guest bytes one note cuts into page entries: a binding range beyond is not a kept storage range)
constexpr uint64_t kMaxNote = 64ull << 20;
constexpr uint64_t kPageWindow = 600;   // (recordings a range is kept in the table without being written again)

/// A 64-bit hash of the CPU bytes of a kept range (the exact bytes of every range would take MBs: `last` is held for every
/// range in the window). Equal hashes mean the CPU left the range as the previous capture had it.
inline uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;   // (FNV-1a)
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

struct Range {
    uint64_t lo, hi;   // (guest offsets within the page, [lo, hi))
    uint64_t value;    // (recording value of the newest GPU write of it)
    uint64_t last_hash = 0;   // (hash of the CPU bytes of [lo, hi) at the last capture sync that had them)
    uint32_t last_len = 0;    // (0: none yet)
};
struct Table {
    std::unordered_map<uint32_t, std::vector<Range>> pages;   // (page index -> sorted, disjoint ranges in the page)
};

/// Remember the CPU bytes of `r` from `src` (len: r's size).
inline void set_last(Range& r, const uint8_t* src, size_t len) {
    r.last_hash = len ? hash_bytes(src, len) : 0;
    r.last_len = (uint32_t)len;
}

/// The GPU wrote [lo, hi) in the recording with `value`: keep it in the mirror over CPU page syncs until a later CPU
/// capture that writes the range again or the page window passes. Ranges of a page merge (the newest value wins; the
/// remembered CPU bytes are kept only when the range is exactly the one already kept).
inline void note(Table& t, uint64_t lo, uint64_t hi, uint64_t value) {
    if (hi <= lo || hi - lo > kMaxNote) return;
    const uint64_t p0 = lo / kPage, p1 = (hi - 1) / kPage;
    for (uint64_t p = p0; p <= p1; ++p) {
        const uint64_t rlo = std::max(lo, p * kPage), rhi = std::min(hi, (p + 1) * kPage);
        if (rhi <= rlo) continue;
        std::vector<Range>& v = t.pages[(uint32_t)p];
        std::vector<Range> out;
        out.reserve(v.size() + 1);
        size_t i = 0;
        for (; i < v.size() && v[i].hi < rlo; ++i) out.push_back(std::move(v[i]));
        if (i < v.size() && v[i].lo == rlo && v[i].hi == rhi) {   // (the same binding again: its CPU bytes still apply)
            Range r = std::move(v[i]);
            r.value = std::max(r.value, value);
            out.push_back(std::move(r));
            for (++i; i < v.size(); ++i) out.push_back(std::move(v[i]));
            v.swap(out);
            continue;
        }
        uint64_t mlo = rlo, mhi = rhi, mval = value;
        for (; i < v.size() && v[i].lo <= rhi; ++i) {
            mlo = std::min(mlo, v[i].lo);
            mhi = std::max(mhi, v[i].hi);
            mval = std::max(mval, v[i].value);
        }
        out.push_back({mlo, mhi, mval, 0, 0});
        for (; i < v.size(); ++i) out.push_back(std::move(v[i]));
        if (out.size() > 64) {   // (a page with more distinct kept ranges than a storage page should have: keep recent)
            uint64_t cut = value > kPageWindow ? value - kPageWindow : 0;
            out.erase(std::remove_if(out.begin(), out.end(), [cut](const Range& r) { return r.value < cut; }), out.end());
            if (out.size() > 64) out.assign(1, {rlo, rhi, value, 0, 0});
        }
        v.swap(out);
    }
}

/// Drop ranges no GPU write kept in the last `window` recordings (and the pages left empty).
inline void prune(Table& t, uint64_t now, uint64_t window = kPageWindow) {
    const uint64_t cut = now > window ? now - window : 0;
    for (auto it = t.pages.begin(); it != t.pages.end();) {
        std::vector<Range>& v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(), [cut](const Range& r) { return r.value <= cut; }), v.end());
        if (v.empty()) it = t.pages.erase(it);
        else ++it;
    }
}

/// The sub-ranges of [ga, gb) (guest addresses inside `page_guest`) a mirror sync must still copy from the CPU page:
/// the complement of the kept ranges protected for this sync. from_capture: the page comes from the capture taken at
/// `cap_value`; cur_value: the recording being made. A kept range is protected when it was written in this recording
/// (or a later part of the same submission), when the capture was taken at or before the write (the capture's CPU
/// bytes there predate the GPU write), or (round74) when the capture's bytes in the range equal the CPU bytes the
/// previous capture sync had there (the CPU did not write the range since; the capture has only stale guest memory).
/// src: the capture's 4 KiB page (the range offsets are relative to page_guest), or null (no comparison: the earlier
/// rules alone). A live page sync protects the range only when written in this recording.
inline void copy_pieces(Table& t, uint64_t page_guest, uint64_t ga, uint64_t gb, bool from_capture,
                        uint64_t cap_value, uint64_t cur_value, std::vector<std::pair<uint64_t, uint64_t>>& out,
                        const uint8_t* src = nullptr) {
    out.clear();
    if (gb <= ga) return;
    uint64_t at = ga;
    const auto it = t.pages.find((uint32_t)(page_guest / kPage));
    if (it != t.pages.end()) {
        for (Range& r : it->second) {
            bool keep = r.value >= cur_value || (from_capture && r.value >= cap_value);
            if (from_capture && src && r.hi > r.lo && r.lo >= page_guest && r.hi <= page_guest + kPage) {
                const size_t len = (size_t)(r.hi - r.lo);
                const uint8_t* const cpu = src + (r.lo - page_guest);
                if (keep) {
                    set_last(r, cpu, len);   // (the capture's bytes now, to tell a later CPU write)
                } else if (r.last_len == len && r.last_hash == hash_bytes(cpu, len)) {
                    keep = true;   // (the CPU left the range as it last captured it: the GPU's bytes stay)
                } else {
                    set_last(r, cpu, len);   // (the CPU wrote the range: copied and remembered)
                }
            }
            if (!keep) continue;
            const uint64_t lo = std::max(r.lo, ga), hi = std::min(r.hi, gb);
            if (hi <= lo || hi <= at) continue;
            if (lo > at) out.push_back({at, lo});
            at = std::max(at, hi);
        }
    }
    if (at < gb) out.push_back({at, gb});
}

}   // namespace gfx_kept
