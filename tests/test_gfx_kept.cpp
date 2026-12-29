// The graphics storage kept-range table (gpu/vk/gfx_kept.h) and its use in mirror_sync: tests/test_gfx_kept.py compiles
// and runs this.
#include "../gpu/vk/gfx_kept.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using Pieces = std::vector<std::pair<uint64_t, uint64_t>>;

int main() {
    using namespace gfx_kept;
    const uint64_t base = 0x7206940000ull;
    // (the observed page: 492a799e writes its 64 B output at +0x500 in recording 1805; NOP_REPORT_COUNTER's CPU report
    // slots are at +0x600.. of the same 4 KiB page)
    {
        Table t;
        note(t, base + 0x500, base + 0x540, 1805);
        Pieces p;
        // (a live sync, or a capture taken at or before the write: the kept 64 B stays, the CPU's report slots copy)
        copy_pieces(t, base, base, base + 4096, false, 0, 1805, p);
        CHECK(p.size() == 2);
        CHECK(p[0].first == base && p[0].second == base + 0x500);
        CHECK(p[1].first == base + 0x540 && p[1].second == base + 4096);
        // (a live sync in the recording that wrote it or a later part of the same submission: kept)
        copy_pieces(t, base, base, base + 4096, false, 0, 1805, p);
        CHECK(p.size() == 2);
        // (a live sync of a later recording: the CPU's page is copied as before (particle buffers written by the CPU))
        copy_pieces(t, base, base, base + 4096, false, 0, 1806, p);
        CHECK(p.size() == 1 && p[0].first == base && p[0].second == base + 4096);
        // (capture at the write's own submission: the capture's bytes there predate the GPU write: kept)
        copy_pieces(t, base, base, base + 4096, true, 1805, 1806, p);
        CHECK(p.size() == 2);
        CHECK(p[0].second == base + 0x500 && p[1].first == base + 0x540);
        // (capture taken earlier than the write: kept)
        copy_pieces(t, base, base, base + 4096, true, 1804, 1806, p);
        CHECK(p.size() == 2);
        // (the recording that wrote it, even if a later capture is already there: kept)
        copy_pieces(t, base, base, base + 4096, true, 1806, 1805, p);
        CHECK(p.size() == 2);
        // (a capture taken at a later submission: the CPU wrote the page again (particle buffers): all copied)
        copy_pieces(t, base, base, base + 4096, true, 1806, 1807, p);
        CHECK(p.size() == 1 && p[0].first == base && p[0].second == base + 4096);
    }
    // (round74: a later capture's bytes in the kept range equal to the previous capture's: the CPU did not write the
    // range, the GPU's bytes stay. Different bytes: the CPU wrote the range (particle buffers), copied as before.)
    {
        Table t;
        note(t, base + 0x500, base + 0x540, 1805);
        Pieces p;
        std::vector<uint8_t> cap(4096, 0);   // (guest memory: report slots at +0x600, the GPU output's bytes still 0)
        std::memset(cap.data() + 0x600, 0x5a, 16);
        // (the first later capture: nothing remembered yet, copied and remembered)
        copy_pieces(t, base, base, base + 4096, true, 1806, 1807, p, cap.data());
        CHECK(p.size() == 1 && p[0].first == base && p[0].second == base + 4096);
        // (the next recording's note of the same binding keeps the remembered CPU bytes; the next capture has the
        // same bytes in the range: the GPU's 64 B stays in the mirror, the rest of the page is still copied)
        note(t, base + 0x500, base + 0x540, 1808);
        copy_pieces(t, base, base, base + 4096, true, 1809, 1810, p, cap.data());
        CHECK(p.size() == 2);
        CHECK(p[0].first == base && p[0].second == base + 0x500);
        CHECK(p[1].first == base + 0x540 && p[1].second == base + 4096);
        // (the CPU wrote the range: the capture's new bytes are copied whole, and remembered)
        cap[0x500] = 0x77;
        copy_pieces(t, base, base, base + 4096, true, 1811, 1812, p, cap.data());
        CHECK(p.size() == 1 && p[0].first == base && p[0].second == base + 4096);
        // (then unchanged again: kept)
        copy_pieces(t, base, base, base + 4096, true, 1813, 1814, p, cap.data());
        CHECK(p.size() == 2 && p[0].second == base + 0x500 && p[1].first == base + 0x540);
        // (a capture taken at or before the write still protects and now remembers the capture's bytes)
        Table t2;
        note(t2, base + 0x500, base + 0x540, 20);
        std::vector<uint8_t> c2(4096, 0);
        copy_pieces(t2, base, base, base + 4096, true, 19, 20, p, c2.data());
        CHECK(p.size() == 2);
        {
            const auto& v = t2.pages[(uint32_t)(base / kPage)];
            CHECK(v.size() == 1 && v[0].last_len == 0x40 && v[0].last_hash == hash_bytes(c2.data() + 0x500, 0x40));
        }
        c2[0x520] = 0x11;
        copy_pieces(t2, base, base, base + 4096, true, 21, 22, p, c2.data());   // (CPU wrote it: copied)
        CHECK(p.size() == 1);
        copy_pieces(t2, base, base, base + 4096, true, 23, 24, p, c2.data());   // (unchanged: kept)
        CHECK(p.size() == 2);
        // (a wider note that merges ranges drops the remembered bytes: the next capture copies once again)
        note(t2, base + 0x400, base + 0x540, 25);
        CHECK(t2.pages[(uint32_t)(base / kPage)][0].last_len == 0);
        copy_pieces(t2, base, base, base + 4096, true, 26, 27, p, c2.data());
        CHECK(p.size() == 1);
    }
    // (ranges split across pages; a partial page clip leaves the part outside the kept range copied)
    {
        Table t;
        note(t, base + 0xff0, base + 0x1020, 10);
        Pieces p;
        copy_pieces(t, base, base + 0xf00, base + 0x1000, false, 0, 10, p);
        CHECK(p.size() == 1 && p[0].first == base + 0xf00 && p[0].second == base + 0xff0);
        copy_pieces(t, base + 0x1000, base + 0x1000, base + 0x2000, false, 0, 10, p);
        CHECK(p.size() == 1 && p[0].first == base + 0x1020 && p[0].second == base + 0x2000);
    }
    // (a write crossing the pool's page window: sorted, disjoint, newest value kept on overlap)
    {
        Table t;
        note(t, base + 0x100, base + 0x180, 5);
        note(t, base + 0x140, base + 0x1c0, 7);
        const auto& v = t.pages[(uint32_t)(base / kPage)];
        CHECK(v.size() == 1 && v[0].lo == base + 0x100 && v[0].hi == base + 0x1c0 && v[0].value == 7);
        note(t, base + 0x800, base + 0x840, 9);
        const auto& v2 = t.pages[(uint32_t)(base / kPage)];
        CHECK(v2.size() == 2 && v2[0].hi == base + 0x1c0 && v2[1].lo == base + 0x800);
    }
    // (pruned once its window passes; the page entry goes with its last range)
    {
        Table t;
        note(t, base + 0x500, base + 0x540, 10);
        prune(t, 10 + kPageWindow - 1);
        CHECK(!t.pages.empty());
        prune(t, 10 + kPageWindow);
        CHECK(t.pages.empty());
        Pieces p;
        copy_pieces(t, base, base, base + 4096, false, 0, 100000, p);
        CHECK(p.size() == 1 && p[0].first == base && p[0].second == base + 4096);
    }
    // (an oversized range is not kept; nothing on other pages changes)
    {
        Table t;
        note(t, base, base + kMaxNote + 1, 3);
        CHECK(t.pages.empty());
        note(t, base + 0x500, base + 0x540, 3);
        Pieces p;
        copy_pieces(t, base + 0x1000, base + 0x1000, base + 0x2000, false, 0, 3, p);
        CHECK(p.size() == 1 && p[0].first == base + 0x1000 && p[0].second == base + 0x2000);
    }
    return 0;
}
