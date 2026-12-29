"""XC3 fixed render percentage must keep the game's render-resolution fields in step.

The patch used to write only the resolution ladders and dynamic-resolution object, leaving the game's
ratio at the old upscaler value (0.333 in quality mode 1).  sub_7100FCC850 uses that ratio for modes 1/2,
sub_7100FEB640 derives the s50/s52 view scales from it, and sub_71012345A0 copies it into a post-process
UBO, so screen-space effects and half-res coordinates stayed sized for the old render target.  The
upscaler's own mode table (read by sub_7100FBB4B0 through the platform object) also fed the lighting
target sizes and Gfx+0x1914/0x1918, so it has to carry the fixed percentage too.

Cuts the resolution helpers out of host/nvn_native.c with a fake guest memory, and checks that with a
2560x1440 output and XC3's 3840x2160 BaseResolution a fixed 100% run patches Gfx+6440, computes the
mode-1 scale as 2/3 (2560x1440, the output size), patches the upscaler mode ratio to 2/3, checks 50%
maps to 1/3 (1280x720) without overwriting the saved original, and restores the old values afterwards.
Run with:
  python -I tests/test_xc3_render_resolution_scale.py --cxx <clang>
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block, between  # noqa: E402

HARNESS = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static unsigned char guest[0x20000];
static const char hos_main_build_id[] = "test";
#define XC3_BUILD_PREFIX "test"
#define XC3_RES_GLOBAL_PTR 0x1000ULL
#define XC3_RES_DYN_OFF 2896u
#define XC3_RES_LADDER1_VA 0x8000ULL
#define XC3_RES_LADDER2_VA 0x8004ULL
#define XC3_RES_MODE3_VA 0x8008ULL
#define XC3_RES_PLATFORM_PTR_VA 0x9000ULL
#define XC3_RES_PLATFORM_MODES_OFF 24184u
#define XC3_RES_MODE_STRIDE 528u
#define XC3_RES_MODE_NUM_OFF 1332u
#define XC3_RES_MODE_DEN_OFF 1333u
static int setting_row = 1;
#define HOS_SETTING(name, index) setting_row
static uint32_t out_w = 2560, out_h = 1440;
uint32_t hos_output_size(int height) { return height ? out_h : out_w; }
static int in_guest(uint64_t a, uint64_t n) { return a <= sizeof guest && n <= sizeof guest - a; }
static int hos_mem_region(uint64_t a, uint64_t n) { return in_guest(a, n); }
static int xc3_rd(uint64_t va, void *out, size_t n) {
    if (!in_guest(va, n)) return 0;
    memcpy(out, guest + va, n);
    return 1;
}
static int xc3_wr(uint64_t va, const void *in, size_t n) {
    if (!in_guest(va, n)) return 0;
    memcpy(guest + va, in, n);
    return 1;
}
static int xc3_rd_u8(uint64_t va, uint8_t *v) { return xc3_rd(va, v, 1); }
static int xc3_rd_i32(uint64_t va, int32_t *v) { return xc3_rd(va, v, 4); }
static int xc3_rd_u32(uint64_t va, uint32_t *v) { return xc3_rd(va, v, 4); }
static int xc3_rd_u64(uint64_t va, uint64_t *v) { return xc3_rd(va, v, 8); }
static int xc3_rd_f32(uint64_t va, float *v) { return xc3_rd(va, v, 4); }
static void xc3_wr_u8(uint64_t va, uint8_t v) { xc3_wr(va, &v, 1); }
static void xc3_wr_i32(uint64_t va, int32_t v) { xc3_wr(va, &v, 4); }
static void xc3_wr_u32(uint64_t va, uint32_t v) { xc3_wr(va, &v, 4); }
static void xc3_wr_f32(uint64_t va, float v) { xc3_wr(va, &v, 4); }
static int xc3_res_percent(int row) {
    static const int p[] = {0, 100, 75, 67, 50, 58, 33, 42, 83, 92};
    return row > 0 && row < (int)(sizeof p / sizeof p[0]) ? p[row] : 0;
}
static float xc3_mode3_solve(float want, int v16) { (void)want; (void)v16; return 0.0f; }
static void xc3_res_restore(void);
static void xc3_res_state_log(uint64_t g, uint64_t d, int percent, int quality, int upscale, int mode, float v5) {
    (void)g; (void)d; (void)percent; (void)quality; (void)upscale; (void)mode; (void)v5;
}
static void hos_log(const char *fmt, ...) { (void)fmt; }

TYPEDEF_BLOCK
static xc3_res_patch xc3_res;

TRACK_BLOCK

RESTORE_BLOCK

TICK_BLOCK

static void put_u8(uint64_t a, uint8_t v) { memcpy(guest + a, &v, 1); }
static uint8_t get_u8(uint64_t a) { uint8_t v = 0; memcpy(&v, guest + a, 1); return v; }
static void put_u32(uint64_t a, uint32_t v) { memcpy(guest + a, &v, 4); }
static void put_u64(uint64_t a, uint64_t v) { memcpy(guest + a, &v, 8); }
static uint32_t get_u32(uint64_t a) { uint32_t v = 0; memcpy(&v, guest + a, 4); return v; }
static void put_f32(uint64_t a, float v) { memcpy(guest + a, &v, 4); }
static float get_f32(uint64_t a) { float v = 0.0f; memcpy(&v, guest + a, 4); return v; }

int main(void) {
    const uint64_t g = 0x2000, gfx = 0x3000, d = 0x5000, up = 0x7000;
    const uint64_t robj = 0xA000, cfg = 0xC000;
    const uint64_t plat = 0xD000, modes = 0xD800, table = 0xE000;
    const uint64_t rec = table + XC3_RES_MODE_STRIDE * 7;
    put_u64(XC3_RES_GLOBAL_PTR, g);
    put_u64(g + XC3_RES_DYN_OFF, d);
    put_u64(g + 120, gfx);
    put_u8(g + 117860, 1);              /* quality 1 (upscaler quality tables) */
    put_u32(g + 117872, 14);
    put_u8(g + 19276, 1);               /* G+0x4B4C upscale enabled */
    put_u64(g + 2880, cfg);
    put_u32(cfg + 40, 3840);            /* BaseResolution: 1.5x the 2560x1440 output in quality mode */
    put_u32(cfg + 44, 2160);
    put_u64(g + 424, robj);
    put_f32(d + 0x1C, 0.94f);
    put_f32(d + 0x24, 0.6f);
    put_u32(d + 0x4C, 7);               /* D+76: upscaler mode 7 */
    put_f32(XC3_RES_LADDER1_VA, 4.0f / 3.0f);
    put_f32(XC3_RES_LADDER2_VA, 2.0f / 3.0f);
    put_u32(gfx + 6412, 1);             /* mode 1 */
    put_f32(gfx + 6440, 1.0f / 3.0f);   /* quality render-scale ratio 0.333 */
    put_u64(gfx + 6288, up);
    put_u8(up + 632, 1);                /* sub_710108C3A0 active */
    put_u64(XC3_RES_PLATFORM_PTR_VA, plat);
    put_u64(plat + XC3_RES_PLATFORM_MODES_OFF, modes);
    put_u64(modes, table);
    put_u32(modes + 16, 8);             /* 8 mode records */
    put_u8(rec + XC3_RES_MODE_NUM_OFF, 1);
    put_u8(rec + XC3_RES_MODE_DEN_OFF, 2);  /* mode 7 was half-resolution */

    xc3_render_resolution_tick();
    const float v5 = get_f32(gfx + 6440);
    const float l1 = get_f32(XC3_RES_LADDER1_VA);
    const float l2 = get_f32(XC3_RES_LADDER2_VA);
    const float maxs = get_f32(d + 0x1C), mins = get_f32(d + 0x24);
    const float scale = (v5 * 0.75f) * l1;   /* sub_7100FCC850 mode 1 result */
    const float want = 2560.0f / 3840.0f;    /* 100% of the output_res (2560x1440), not of the 4K base */
    int ok = 1;
    if (v5 < want - 0.0001f || v5 > want + 0.0001f) { printf("FAIL: Gfx+6440 is %.6f, want %.6f\n", v5, want); ok = 0; }
    if (scale < want - 0.0001f || scale > want + 0.0001f) { printf("FAIL: mode1 result %.6f, want %.6f\n", scale, want); ok = 0; }
    if (l2 < want - 0.0001f || l2 > want + 0.0001f) { printf("FAIL: ladder2[0] %.6f, want %.6f\n", l2, want); ok = 0; }
    if (maxs < want - 0.0001f || maxs > want + 0.0001f || mins < want - 0.0001f || mins > want + 0.0001f) {
        printf("FAIL: D max/min %.6f %.6f, want %.6f\n", maxs, mins, want); ok = 0;
    }
    if (xc3_res.orig_v5 < 0.3330f || xc3_res.orig_v5 > 0.3335f) {
        printf("FAIL: saved original v5 %.6f, want 0.3333\n", xc3_res.orig_v5); ok = 0;
    }
    if (get_u8(rec + XC3_RES_MODE_NUM_OFF) != 2 || get_u8(rec + XC3_RES_MODE_DEN_OFF) != 3) {
        printf("FAIL: upscaler mode 7 ratio %u/%u, want 2/3\n",
               get_u8(rec + XC3_RES_MODE_NUM_OFF), get_u8(rec + XC3_RES_MODE_DEN_OFF)); ok = 0;
    }

    /* A second present must keep the first saved original, not overwrite it with our own 1.0. */
    xc3_render_resolution_tick();
    if (xc3_res.orig_v5 < 0.3330f || xc3_res.orig_v5 > 0.3335f) {
        printf("FAIL: second present changed saved v5 to %.6f\n", xc3_res.orig_v5); ok = 0;
    }

    /* Gfx+6432 (sub_7101074950) only copies Gfx+6420/6424 into its +56/+60 and resizes its RT (sub_710100FAAB00)
       when its +48/+52 copy of cfg+24/28 changes.  At 50% of 3840x2160 the game's render dims (1920x1080) equal the
       start-up dims, so the check never fires and the object stays at its initial 8x8: DLSS output and the effect
       targets sized from it are 8x8 and 3D is black.  The tick must move +48 aside while stale. */
    const uint64_t qobj = 0x10000;
    put_u64(gfx + 6432, qobj);
    put_u32(cfg + 24, 1920);
    put_u32(cfg + 28, 1080);
    put_u32(gfx + 6420, 1920);
    put_u32(gfx + 6424, 1080);
    put_u32(qobj + 28, 1);              /* a1[7] in 1..3: Gfx+6420/6424 are the object's size */
    put_u32(qobj + 48, 1920);           /* +48/+52 cache of cfg dims: equal, so the game skips the refresh */
    put_u32(qobj + 52, 1080);
    put_u32(qobj + 56, 8);              /* stale 8x8 size */
    put_u32(qobj + 60, 8);
    xc3_render_resolution_tick();
    if (get_u32(qobj + 48) == 1920u) {
        printf("FAIL: stale Gfx+6432 (+56/+60 8x8, want 1920x1080) was not nudged\n"); ok = 0;
    }
    /* Once the game has refreshed +56/+60, the tick leaves +48 alone. */
    put_u32(qobj + 48, 1920);
    put_u32(qobj + 52, 1080);
    put_u32(qobj + 56, 1920);
    put_u32(qobj + 60, 1080);
    xc3_render_resolution_tick();
    if (get_u32(qobj + 48) != 1920u || get_u32(qobj + 52) != 1080u) {
        printf("FAIL: fresh Gfx+6432 was nudged again (+48 %u +52 %u)\n",
               get_u32(qobj + 48), get_u32(qobj + 52)); ok = 0;
    }
    /* The other branch of sub_7101074950 ignores Gfx+6420/6424 and sets 8x8 itself: do not nudge there. */
    put_u32(qobj + 28, 0);
    put_u32(qobj + 48, 1920);
    put_u32(qobj + 56, 8);
    put_u32(qobj + 60, 8);
    xc3_render_resolution_tick();
    if (get_u32(qobj + 48) != 1920u) {
        printf("FAIL: Gfx+6432 outside the 1..3 size branch was nudged\n"); ok = 0;
    }
    put_u32(qobj + 28, 1);

    /* 50%: half of the output (1280x720) = 1/3 of the 4K base; the original v5 stays the saved original. */
    setting_row = 4;
    put_u32(cfg + 24, 1280);
    put_u32(cfg + 28, 720);
    put_u32(gfx + 6420, 1280);
    put_u32(gfx + 6424, 720);
    put_u32(qobj + 48, 1280);
    put_u32(qobj + 52, 720);
    put_u32(qobj + 56, 1280);
    put_u32(qobj + 60, 720);
    xc3_render_resolution_tick();
    {
        const float h5 = get_f32(gfx + 6440);
        const float hl2 = get_f32(XC3_RES_LADDER2_VA);
        const float hmax = get_f32(d + 0x1C);
        if (h5 < 0.3332f || h5 > 0.3335f || hl2 < 0.3332f || hl2 > 0.3335f || hmax < 0.3332f || hmax > 0.3335f) {
            printf("FAIL: 50%% fixed v5 %.6f ladder2 %.6f max %.6f, want 1/3\n", h5, hl2, hmax); ok = 0;
        }
        if (get_u8(rec + XC3_RES_MODE_NUM_OFF) != 1 || get_u8(rec + XC3_RES_MODE_DEN_OFF) != 3) {
            printf("FAIL: 50%% upscaler mode 7 ratio %u/%u, want 1/3\n",
                   get_u8(rec + XC3_RES_MODE_NUM_OFF), get_u8(rec + XC3_RES_MODE_DEN_OFF)); ok = 0;
        }
        if (xc3_res.orig_v5 < 0.3330f || xc3_res.orig_v5 > 0.3335f) {
            printf("FAIL: changing the row overwrote saved v5 with %.6f\n", xc3_res.orig_v5); ok = 0;
        }
    }
    setting_row = 1;

    xc3_res_restore();
    const float rv5 = get_f32(gfx + 6440);
    const float rl1 = get_f32(XC3_RES_LADDER1_VA);
    const float rmax = get_f32(d + 0x1C);
    if (rv5 < 0.3330f || rv5 > 0.3335f || rl1 < 1.3330f || rl1 > 1.3340f || rmax < 0.939f || rmax > 0.941f) {
        printf("FAIL: restore v5 %.6f l1 %.6f max %.6f\n", rv5, rl1, rmax); ok = 0;
    }
    if (get_u8(rec + XC3_RES_MODE_NUM_OFF) != 1 || get_u8(rec + XC3_RES_MODE_DEN_OFF) != 2) {
        printf("FAIL: restore upscaler mode 7 ratio %u/%u, want 1/2\n",
               get_u8(rec + XC3_RES_MODE_NUM_OFF), get_u8(rec + XC3_RES_MODE_DEN_OFF)); ok = 0;
    }
    if (!ok) return 1;
    puts("PASS: fixed resolution patches Gfx+0x1928 and the upscaler mode ratio, then restores them");
    return 0;
}
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cxx", default="clang")
    args = ap.parse_args()
    cxx = shutil.which(args.cxx) or (args.cxx if Path(args.cxx).is_file() else None)
    if not cxx:
        raise SystemExit("C compiler not found: " + args.cxx)
    src = (ROOT / "host/nvn_native.c").read_text(encoding="utf-8")
    typedef = between(src, "typedef struct {\n    int saved;", "} xc3_res_patch;") + "} xc3_res_patch;"
    track = between(src, "static void xc3_res_track_robj(uint64_t p) {", "static void xc3_res_restore(void) {")
    restore = block(src, "static void xc3_res_restore(void) {")
    tick = block(src, "static void xc3_render_resolution_tick(void) {")
    cpp = (HARNESS.replace("TYPEDEF_BLOCK", typedef)
                   .replace("TRACK_BLOCK", track)
                   .replace("RESTORE_BLOCK", restore)
                   .replace("TICK_BLOCK", tick))
    with tempfile.TemporaryDirectory(prefix="xc3-res-scale-") as td:
        path = Path(td) / "test.c"
        exe = Path(td) / "test.exe"
        path.write_text(cpp, encoding="utf-8")
        r = subprocess.run([cxx, "-std=c11", "-Wall", "-Wextra", str(path), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
        if r.returncode:
            print(r.stdout + r.stderr)
            raise SystemExit("fixture compile failed")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        print(r.stdout + r.stderr, end="")
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
