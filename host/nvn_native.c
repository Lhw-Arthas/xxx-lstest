/* The native NVN layer's API (HOS_NVN_NATIVE=1): TOTK's NVN calls are answered here instead of by the lifted NVN
   driver over an emulated Switch GPU (hos/gpu.c). See gpu/render/rx_nvn.h for the design; the replay of what is
   recorded here is the Vulkan back end's (gpu/vk/vk_replay.cpp).

   - Objects with semantics (device, memory pools, buffers, textures, samplers, descriptor pools, queue, window, sync,
     events, command buffer memory) are implemented as NVN defines them, in place in the game's object memory.
   - Calls that only change GPU state or do GPU work (state objects bound, draws, clears, copies...) are recorded as
     commands in host memory; a submit replays them (rx_nvn_submit) at the submit call, which is when the console reads
     what they point at: TOTK fills deferred texture tables and constant pools for a frame just before its submit and
     rewrites them just after.
   - A function TOTK has not been seen calling stops the game with its name when called (no silent wrong result).

   Calls come from lifted code: arguments are in the guest registers (x0-x7, floats in v0-v7), pointers are guest
   addresses. Adapted from the MIT-licensed NVN layer of d2r-mobile / MacNativeGames (jhaizhou), which runs TOTK on
   Metal: its semantics, TOTK findings and command records; simplified here where noted.

   mkw-recomp: TOTKPort's hos/nvn_native.c (e88744a) for Mario Kart World's NVN2 (API 231.39): the Switch 2 driver's
   device limits, GPU addresses over the 64-bit guest window (identity below 1 TB, virtual pools above), and NVN2's
   own procs (program builders, native images, sparse tile layouts, recording modes). The SDK's exports reach the
   same functions as the proc table (nvn2_dispatch, from gen/nvn2_exports.c). */
#include "hos.h"
#include "shadow_slot.h"   /* (the storage a character's shadow map reserves) */
#include "scene_format.h"   /* (the scene's light in RGBA16F with PsychoV35) */
#include "../gpu/render/rx_nvn.h"
#include "../gpu/vk/vk_api.h"
#include "../game/game.h"   /* (game_prompts_pool, game_prompts_pool_gone: the Button prompts system mod's events) */
#include "game_settings.h"   /* (HOS_SETTING_START: system/host-settings' nvn_rec_shift, shadow_bucket) */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#ifdef TRACY_ENABLE
#define HT_WRAP_LOCKS   /* (LONGSHOT_TRACY: this file's locks that have to wait are zones) */
#include "hos_tracy.h"
#endif
#ifndef LONGSHOT_ENV_H   /* (env_on: the switches' one rule) */
#include "../gpu/vk/compat/longshot_env.h"
#endif
uint64_t hos_hostcall(const char *name, void (*fn)(Ctx *, void *), void *user);   /* hos_hostcall.c */
void hos_audio_device_poke(Ctx *c);   /* (nn_audio.c: the game's output-device check the host drives, from the frame limiter's site) */
void hos_gpu_track(uint64_t guest, uint64_t size, int on);                          /* nvdrv.c */

/* ---- calling convention: arguments from the guest registers ---- */
#define NV(name) static void n_##name(Ctx *c, void *u_)
static void die(const char *fmt, ...);
/* (longshot) guest memory this layer reads or writes for the game: the n bytes at a, which must lie in the guest window
   (die otherwise). Objects and arrays are guest memory, so their addresses and sizes are checked before use. An
   object argument of no known size (P) is checked for its start (NVN_OBJ_MIN bytes): the window's top region ends at
   the window's end, so an object there may end there too; arrays and objects of known size are checked whole. */
#define NVN_OBJ_MIN 1u
static void *gw(uint64_t a, uint64_t n) {
    void *p = hos_guest_range(a, n);
    if (!p) die("guest memory %#llx + %#llx is outside the guest window", (unsigned long long)a, (unsigned long long)n);
    return p;
}
/* (longshot) a host pointer read from guest memory (a pool or texture an object names): it must point into the window */
static const void *in_window(const void *p, size_t n) {
    if (!p) return NULL;
    const uintptr_t q = (uintptr_t)p, base = (uintptr_t)A64_MEM;
    if (q < base || !hos_guest_range(q - base, n)) die("object pointer %p is outside the guest window", p);
    return p;
}
#define POOL(p) ((const nvn_pool *)in_window((p), sizeof(nvn_pool)))
#define P(i) ((void *)(c->x[i] ? gw(c->x[i], NVN_OBJ_MIN) : NULL))   /* host pointer of a guest pointer argument */
#define PN(i, n) ((void *)(c->x[i] ? gw(c->x[i], (n)) : NULL))     /* the same for an array of n bytes */
#define I(i) ((int)c->x[i])
#define U32(i) ((uint32_t)c->x[i])
#define U64(i) (c->x[i])
#define BOOL(i) ((int)(c->x[i] & 0xff))               /* NVNboolean: callers do not extend it */
static float fl(const Ctx *c, int i) { float f; memcpy(&f, &c->vreg[i][0], 4); return f; }
#define F(i) fl(c, i)                                  /* the i-th float argument (v0-v7) */
static void retf(Ctx *c, float f) { memset(c->vreg[0], 0, 16); memcpy(&c->vreg[0][0], &f, 4); }
static uint64_t h2g(const void *p) { return p ? (uint64_t)((const uint8_t *)p - A64_MEM) : 0; }
static void *g2h(uint64_t a) { return a ? gw(a, NVN_OBJ_MIN) : NULL; }
#define RETP(p) RET(h2g(p))

static int nvn_log_on(void) { static int v = -1; if (v < 0) v = env_on("HOS_NVN_LOG_OBJECTS"); return v; }
#define OLOG(...) do { if (nvn_log_on()) hos_log("nvn: " __VA_ARGS__); } while (0)
static void die(const char *fmt, ...) {
    char b[512];
    va_list a;
    va_start(a, fmt);
    vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
    hos_fatal(NULL, "native NVN: %s", b);
}

/* ---- serials, GPU addresses, virtual pools ---- */
static volatile LONG64 serials;
static uint64_t new_serial(void) { return (uint64_t)InterlockedIncrement64(&serials); }

#define VPAGE 0x10000ull                     /* NVN virtual mapping granularity (64 KiB) */
#define VBASE 0x10000000000ull               /* virtual pools' GPU addresses start at 1 TB: past the 512 GB guest window */
/* page[i]: guest address, 0 unmapped; run[i]: how many pages from i on are contiguous in guest memory (0 unmapped).
   A finalized pool's map stays allocated (dead), so lookups can use a map without the lock: the renderer asks
   tens of thousands of times a frame (render targets live in virtual pools; nvn_gpu_contiguous walked up to 1 GB
   page by page, each page a locked list walk: 8% of the replay thread) */
struct nvn_vmap { uint64_t gpu, size; uint64_t *page; uint32_t *run; struct nvn_vmap *next; };
static struct nvn_vmap *vmaps, *dead_vmaps;
static SRWLOCK vmap_lock = SRWLOCK_INIT;
static volatile LONG vmap_gen = 1;           /* bumped when a map is added or removed */
static volatile LONG vpage_gen = 1;          /* bumped by every virtual page (re)mapping too (the renderer's caches) */
uint32_t nvn_vmap_generation(void) { return (uint32_t)vpage_gen + (uint32_t)vmap_gen; }
static uint64_t next_vbase = VBASE;

static struct nvn_vmap *vmap_find(uint64_t gpu) {
    static _Thread_local struct nvn_vmap *last;
    static _Thread_local LONG last_gen;
    struct nvn_vmap *m = last;
    if (m && last_gen == vmap_gen && gpu >= m->gpu && gpu < m->gpu + m->size) return m;
    AcquireSRWLockShared(&vmap_lock);
    for (m = vmaps; m; m = m->next)
        if (gpu >= m->gpu && gpu < m->gpu + m->size) break;
    last_gen = vmap_gen;
    ReleaseSRWLockShared(&vmap_lock);
    last = m;
    return m;
}
static void vmap_runs(struct nvn_vmap *m) {   /* (vmap_lock held exclusively) */
    const uint64_t n = m->size / VPAGE;
    for (uint64_t i = n; i-- > 0;)
        m->run[i] = !m->page[i] ? 0
                  : i + 1 < n && m->page[i + 1] && m->page[i + 1] == m->page[i] + VPAGE ? m->run[i + 1] + 1 : 1;
}

/* (longshot) a virtual pool's page table, from the host's list by the pool's GPU address (the pool object is guest memory) */
static struct nvn_vmap *pool_vmap(const nvn_pool *o) {
    if (!(o->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) || o->gpu < VBASE) return NULL;
    struct nvn_vmap *m = vmap_find(o->gpu);
    return m && m->gpu == o->gpu ? m : NULL;
}
uint64_t nvn_gpu_guest(uint64_t gpu) {
    /* (mkw-recomp: nothing is mapped below the system region at 16 MB: a small address is an unbound buffer, which
       TOTK's fully committed 4 GB window read as zeros and MKW's sparse window faults on) */
    if (gpu < VBASE) return gpu >= HOS_SYSTEM_BASE && gpu < HOS_SPACE_END ? gpu : 0;
    const struct nvn_vmap *m = vmap_find(gpu);
    if (!m) return 0;
    const uint64_t p = m->page[(gpu - m->gpu) / VPAGE];
    return p ? p + (gpu - m->gpu) % VPAGE : 0;
}
uint8_t *nvn_gpu_host(uint64_t gpu) {
    const uint64_t g = nvn_gpu_guest(gpu);
    return g ? (uint8_t *)GP(g) : NULL;
}
uint64_t nvn_gpu_contiguous(uint64_t gpu, uint64_t n) {
    if (gpu < VBASE) {   /* (longshot: up to the guest window's end, not past it) */
        if (gpu < HOS_SYSTEM_BASE || gpu >= HOS_SPACE_END) return 0;
        return n < HOS_SPACE_END - gpu ? n : HOS_SPACE_END - gpu;
    }
    const struct nvn_vmap *m = vmap_find(gpu);
    if (!m) return 0;
    const uint64_t i = (gpu - m->gpu) / VPAGE;
    if (!m->page[i]) return 0;
    const uint64_t have = (uint64_t)m->run[i] * VPAGE - (gpu - m->gpu) % VPAGE;
    return have < n ? have : n;
}
int nvn_gpu_read(uint64_t gpu, void *dst, uint64_t n) {
    uint8_t *d = (uint8_t *)dst;
    while (n) {
        const uint64_t k = nvn_gpu_contiguous(gpu, n);
        const uint8_t *s = k ? nvn_gpu_host(gpu) : NULL;
        if (!s) return 0;
        memcpy(d, s, k);
        d += k, gpu += k, n -= k;
    }
    return 1;
}
int nvn_gpu_write(uint64_t gpu, const void *src, uint64_t n) {
    const uint8_t *s = (const uint8_t *)src;
    while (n) {
        const uint64_t k = nvn_gpu_contiguous(gpu, n);
        uint8_t *d = k ? nvn_gpu_host(gpu) : NULL;
        if (!d) return 0;
        memcpy(d, s, k);
        HOS_WRITTEN(d, (size_t)k);
        s += k, gpu += k, n -= k;
    }
    return 1;
}

/* ---- device ---- */
static volatile LONG depth_minus_w = 1;   /* (the game's mode from the start: the shaders prepared before the game made its device were
                                            translated without the depth conversion, and the menu's text and logo fell outside the depth range
                                            on a first start. d3zessete, Longshot PR 54) */
int nvn_depth_minus_w(void) { return depth_minus_w != 0; }
uint64_t nvn_native_proc(const char *name);

NV(nvnDeviceBuilderSetDefaults) { memset(P(0), 0, sizeof(nvn_dev_builder)); }
NV(nvnDeviceBuilderSetFlags) { ((nvn_dev_builder *)P(0))->flags = U32(1); }
void hos_watch_guest_writes(const uint8_t *data, uint64_t size);
/* (round102) RX_NVN_WATCH_RANGE=<guest lo>:<hi>[,...] (hex, debugging): a CPU page watch over up to 8 guest ranges
   (1 MB each at most) through hos_watch_guest_writes; the next CPU write into one is logged by wts_handler with the
   host pc and the guest lr (longshot-game.map names the lifted function). Off unless the variable is set */
static void nvn_watch_ranges_init(void) {
    static int done;
    if (done) return;
    done = 1;
    const char *e = getenv("RX_NVN_WATCH_RANGE");
    while (e && *e) {
        unsigned long long lo = 0, hi = 0;
        int used = 0;
        if (sscanf(e, "%llx:%llx%n", &lo, &hi, &used) == 2 && used > 0 && hi > lo && hi - lo <= (1u << 20) &&
            lo >= HOS_SYSTEM_BASE && hi <= HOS_SPACE_END) {
            hos_log("nvn: watching CPU writes to guest %#llx..%#llx (RX_NVN_WATCH_RANGE)", lo, hi);
            hos_watch_guest_writes((const uint8_t *)GP((uint64_t)lo), (uint64_t)(hi - lo));
        } else {
            hos_log("nvn: RX_NVN_WATCH_RANGE: ignored a range at '%s'", e);
        }
        e += used;
        while (*e == ',' || *e == ' ' || *e == ';') e++;
        if (!used) break;
    }
}
NV(nvnDeviceInitialize) {
    nvn_dev *o = (nvn_dev *)P(0);
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('D', 'E', 'V', 0);
    o->flags = ((const nvn_dev_builder *)P(1))->flags;
    hos_log("nvn: native NVN device (flags %#x): no Switch GPU emulation", o->flags);
    nvn_watch_ranges_init();
    RET(1);
}
NV(nvnDeviceFinalize) { ((nvn_dev *)P(0))->magic = 0; }
/* (longshot) A proc name the game passes: read only inside guest memory and up to 255 characters, copied into out ("" when it
   is not a string there). It was read in place to its end, which a pointer near the window's end (or no end) took past the
   guest's memory into the host's */
static const char *guest_name(uint64_t a, char *out, size_t cap) {
    out[0] = 0;
    const uint64_t room = a && a < (uint64_t)HOS_SPACE_END ? (uint64_t)HOS_SPACE_END - a : 0;
    const size_t lim = room < cap ? (size_t)room : cap;
    const char *s = lim ? (const char *)hos_guest_range(a, lim) : NULL;
    const char *end = s ? (const char *)memchr(s, 0, lim) : NULL;
    if (end) memcpy(out, s, (size_t)(end - s) + 1);
    return out;
}
NV(nvnDeviceGetProcAddress) {
    char name[256];
    RET(U64(1) ? nvn_native_proc(guest_name(U64(1), name, sizeof name)) : 0);
}
/* (longshot) API version 231.40: the game (SDK 22.2.8) skips its graphics setup unless the minor is >= 40 (main
   0x8348c11c); MKW's driver said 39, which MKW accepts too. */
/* The Switch 2 NVN2 driver's device limits: its nvnDeviceGetInteger (sdk+0x65b680) run for every id under
   Unicorn with a zeroed device. The few it reads from device state (0 there) keep NVN1's value (TOTKPort). */
static const int devinfo[] = {
    [0x00] = 231, [0x01] = 40, [0x02] = 14, [0x03] = 65536, [0x04] = 256, [0x05] = 8, [0x06] = 32, [0x07] = 4,
    [0x08] = 16, [0x09] = 32, [0x0A] = 16, [0x0B] = 4, [0x0C] = 4, [0x0D] = 4, [0x0E] = 32, [0x0F] = 32,
    [0x10] = 32, [0x11] = 256, [0x12] = 256, [0x13] = 4, [0x14] = 8, [0x15] = 512, [0x16] = 256, [0x17] = 2,
    [0x18] = 256, [0x19] = 4096, [0x1A] = 16384, [0x1B] = 16, [0x1C] = 1024, [0x1D] = 1024, [0x1E] = 64,
    [0x1F] = 1024, [0x20] = 2147483647, [0x21] = 65535, [0x22] = 65535, [0x23] = 8, [0x24] = 1048576,
    [0x25] = 4096, [0x26] = 16, [0x27] = 4096, [0x28] = 1, [0x29] = 1, [0x2A] = 1, [0x2B] = 262144, [0x2C] = 16,
    [0x2D] = 2048, [0x2E] = 201, [0x2F] = 201, [0x30] = 20, [0x31] = 5, [0x32] = 1, [0x33] = 8, [0x34] = 8,
    [0x35] = 4, [0x36] = 32, [0x37] = 128, [0x38] = 32, [0x39] = 128, [0x3A] = 65536, [0x3B] = 1, [0x3C] = 4,
    [0x3D] = 16384, [0x3E] = 134217728, [0x3F] = 2048, [0x40] = 16384, [0x41] = 16384, [0x42] = 1, [0x43] = 1,
    [0x44] = 1, [0x45] = 1, [0x46] = 5, [0x47] = 1, [0x48] = 1, [0x49] = 1, [0x4A] = 1, [0x4B] = 1, [0x4C] = 1,
    [0x4D] = 16, [0x4E] = 2048, [0x4F] = 32, [0x50] = 4096, [0x51] = 65536, [0x52] = 65536, [0x53] = 256,
    [0x54] = 16384, [0x55] = 262144, [0x56] = 4096, [0x57] = 1, [0x58] = 4, [0x59] = 2, [0x5A] = 0, [0x5B] = 4096,
    [0x5C] = 16384, [0x5D] = 4096, [0x5E] = 128, [0x5F] = 32, [0x60] = 65535, [0x61] = 1, [0x62] = 0, [0x63] = 256,
    [0x64] = 16, [0x65] = 65535, [0x66] = 65535, [0x67] = 256, [0x68] = 1, [0x69] = 16, [0x6A] = 16, [0x6B] = 16,
    [0x6C] = 1, [0x6D] = 1, [0x6E] = 1, [0x6F] = 256, [0x70] = 0, [0x71] = 16, [0x72] = 8, [0x73] = 16,
    [0x74] = 32, [0x75] = 31, [0x76] = 536870912, [0x77] = 16777216, [0x78] = 16777216, [0x79] = 1073741824,
    [0x7A] = 32, [0x7B] = 1, [0x7C] = 64, [0x7D] = 0, [0x7E] = 1, [0x7F] = 2147483647, [0x80] = 32, [0x81] = 32,
    [0x82] = 4194303, [0x83] = 512, [0x84] = 256, [0x85] = 32, [0x86] = 16383, [0x87] = 0, [0x88] = 8, [0x89] = 0,
    [0x8A] = 0, [0x8B] = 4, [0x8C] = 256, [0x8D] = 16, [0x8E] = 0, [0x8F] = 1, [0x90] = 31, [0x91] = 0,
    [0x92] = 64, [0x93] = 1, [0x94] = 58368, [0x95] = 24576, [0x96] = 0, [0x97] = 256, [0x98] = 262144, [0x99] = 0,
    [0x9A] = 0, [0x9B] = 0, [0x9C] = 201, [0x9D] = 14, [0x9E] = 201, [0x9F] = 20, [0xA0] = 163840, [0xA1] = 8,
    [0xA2] = 4, [0xA3] = 256, [0xA4] = 256, [0xA5] = 4, [0xA6] = 65536, [0xA7] = 201, [0xA8] = 5, [0xA9] = 1,
    [0xAA] = 0, [0xAB] = 63, [0xAC] = 1, [0xAD] = 0, [0xAE] = 1, [0xAF] = 0, [0xB0] = 4096, [0xB1] = 32768,
    [0xB2] = 0, [0xB3] = 0, [0xB4] = 0, [0xB5] = 0, [0xB6] = 0, [0xB7] = 0, [0xB8] = 0, [0xB9] = 0, [0xBA] = 0,
    [0xBB] = 0, [0xBC] = 0, [0xBD] = 0, [0xBE] = 0, [0xBF] = 0,
};
NV(nvnDeviceGetInteger) {
    const unsigned w = U32(1);
    if (w >= sizeof devinfo / sizeof *devinfo) die("device property %#x", w);
    static int devinfo_log = -1;
    if (devinfo_log < 0) devinfo_log = env_on("HOS_NVN_DEVINFO_LOG");
    if (devinfo_log) hos_log("nvn: nvnDeviceGetInteger(%u) -> %d", w, devinfo[w]);
    *(int *)P(2) = devinfo[w];
}
NV(nvnDeviceRegisterFastClearColor) { RET(0); }   /* "not registered": the game keeps its normal clears */
NV(nvnDeviceRegisterFastClearColori) { RET(0); }
NV(nvnDeviceRegisterFastClearColorui) { RET(0); }
NV(nvnDeviceRegisterFastClearDepth) { RET(0); }
NV(nvnDeviceGetImageHandle) { RET((uint64_t)I(1)); }
/* combined handle = texture id (20 bits) | sampler id << 20: the Maxwell layout, which the shaders' handle reads expect */
NV(nvnDeviceGetTextureHandle) {
    const int t = I(1), s = I(2);
    /* The SDK sign-extends both ids before combining them, and texture 0 always means no handle.
       A missing texture can have id -1 (Castle Town's guard house): it stays the all-ones sentinel,
       rather than stopping the game here. Keep the signed ids, including their upper bits. */
    RET(t ? (uint64_t)t | (uint64_t)s << 20 : 0);
}
NV(nvnDeviceGetTexelFetchHandle) { RET((uint64_t)I(1)); }
NV(nvnDeviceGetSeparateTextureHandle) { RET((uint64_t)I(1)); }
NV(nvnDeviceGetSeparateSamplerHandle) { RET((uint64_t)I(1) << 20); }
NV(nvnDeviceInstallDebugCallback) {}
NV(nvnDeviceSetWindowOriginMode) {
    ((nvn_dev *)P(0))->origin = U32(1);
    hos_log("nvn: window origin %s", U32(1) ? "upper left" : "lower left");
}
/* (longshot) what the game set (NVN's default, 0, before it sets one), as the driver answers. Without them a caller got
   the "not implemented" stub's 0: lower left to a game that set upper left, so code that lays its own drawing over the
   game's picture by the answer (a mod's overlay) drew it upside down */
NV(nvnDeviceGetWindowOriginMode) { RET(((const nvn_dev *)P(0))->origin); }
NV(nvnDeviceGetDepthMode) { RET(((const nvn_dev *)P(0))->depth_mode); }
NV(nvnDeviceSetDepthMode) {
    ((nvn_dev *)P(0))->depth_mode = U32(1);
    const LONG was = InterlockedExchange(&depth_minus_w, U32(1) == NVN_DEPTH_MODE_NEAR_IS_MINUS_W);
    hos_log("nvn: depth mode %s", U32(1) == NVN_DEPTH_MODE_NEAR_IS_MINUS_W ? "near = -w (GL)" : "near = 0");
    if (was != (LONG)(depth_minus_w != 0))
        hos_log("nvn: the depth mode is not the one the prepared shaders were made for: their vertex stages draw wrong");
}
NV(nvnDeviceFinalizeCommandHandle) {}
/* (mkw-recomp) GPU time on the CPU's tick clock (31.25 MHz: 32 ns a tick), as on the console: MKW's frame pacer
   (0x806bced0) takes a timestamp report, ConvertToTick's it and subtracts its own GetSystemTick of the frame's start.
   From hos_now_ns (since boot, where the ticks count from the start) that came to the PC's uptime: always late, the
   game stayed at 30 fps */
NV(nvnDeviceGetCurrentTimestampInNanoseconds) { RET(hos_ticks() * (1000000000ull / HOS_TICK_HZ)); }
/* counters hold Tegra GPU ticks (19.2 MHz): ns = ticks * 625 / 12 */
NV(nvnDeviceGetTimestampInNanoseconds) {
    const uint64_t t = ((const NVNcounterData *)P(1))->timestamp;
    RET(t / 12 * 625 + t % 12 * 625 / 12);
}
NV(nvnDeviceSetDebugLabel) {}
NV(nvnDeviceIsExternalDebuggerAttached) { RET(0); }
NV(nvnDeviceSetIntermediateShaderCache) {}

/* ---- memory pools ---- */
NV(nvnMemoryPoolBuilderSetDefaults) { memset(P(0), 0, sizeof(nvn_pool_builder)); }
NV(nvnMemoryPoolBuilderSetDevice) { ((nvn_pool_builder *)P(0))->dev = P(1); }
NV(nvnMemoryPoolBuilderSetStorage) { ((nvn_pool_builder *)P(0))->mem = U64(1); ((nvn_pool_builder *)P(0))->size = U64(2); }
NV(nvnMemoryPoolBuilderSetFlags) { ((nvn_pool_builder *)P(0))->flags = U32(1); }
/* Prepare output descriptors before their pool or textures are registered with replay. */
static char detached_descriptor_only;
NV(nvnMemoryPoolInitialize) {
    const nvn_pool_builder *b = (const nvn_pool_builder *)P(1);
    nvn_pool *o = (nvn_pool *)P(0);
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('P', 'O', 'O', 'L');
    o->flags = b->flags;
    o->size = b->size;
    if (o->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) {
        if (b->mem || !o->size || o->size % VPAGE) die("virtual pool storage %#llx size %#llx", (unsigned long long)b->mem,
                                                       (unsigned long long)o->size);
        struct nvn_vmap *m = (struct nvn_vmap *)calloc(1, sizeof *m);
        m->page = (uint64_t *)calloc(o->size / VPAGE, sizeof(uint64_t));
        m->run = (uint32_t *)calloc(o->size / VPAGE, sizeof(uint32_t));
        if (!m->page || !m->run || o->size >= VBASE) die("virtual pool of %#llx bytes", (unsigned long long)o->size);
        AcquireSRWLockExclusive(&vmap_lock);
        m->gpu = next_vbase;
        m->size = o->size;
        next_vbase += (o->size + VPAGE - 1) & ~(VPAGE - 1);
        m->next = vmaps;
        vmaps = m;
        InterlockedIncrement(&vmap_gen);
        ReleaseSRWLockExclusive(&vmap_lock);
        o->gpu = m->gpu;
        OLOG("virtual pool %#llx bytes at GPU %#llx", (unsigned long long)o->size, (unsigned long long)o->gpu);
        if (getenv("HOS_NVN_LOG_VMAP"))
            hos_log("nvn: virtual pool %#llx bytes at GPU %#llx (flags %#x, lr %#llx)", (unsigned long long)o->size,
                    (unsigned long long)o->gpu, o->flags, (unsigned long long)c->x[30]);
        RET(1);
        return;
    }
    if (!b->mem) die("memory pool without storage (flags %#x size %#llx)", o->flags, (unsigned long long)o->size);
    gw(b->mem, o->size);   /* (longshot: the storage lies in guest memory) */
    o->mem = b->mem;
    o->gpu = b->mem;
    if (u_ == &detached_descriptor_only) { RET(1); return; }
    hos_gpu_track(o->gpu, o->size, 1);   /* (the CPU's writes to it reach the renderer through write watch) */
    rx_nvn_pool_created(o->gpu, o->size);
    game_prompts_pool(o->mem, o->size);   /* (longshot: the button prompts' textures, changed in place: system/prompts) */
    OLOG("pool %#llx size %#llx flags %#x", (unsigned long long)o->gpu, (unsigned long long)o->size, o->flags);
    RET(1);
}
/* (longshot) A memory-pool call made with no pool: the game passed 0 while the banc changed (thread
   OptimizeChangeBanc, Kakariko's day/night transition), and flags at +4 of it crashed. 0 then, and who asked, once.
   P(0) returns NULL for a 0 argument, but dereferencing that NULL is undefined behaviour: the compiler folds the
   check away and reads A64_MEM + offset instead, so the guard has to come before the dereference. */
static int no_pool(Ctx *c, const char *what) {
    if (c->x[0]) return 0;
    static int told;
    if (told++ < 4) hos_log("nvn: %s of no memory pool (lr %#llx): 0", what, (unsigned long long)c->x[30]);
    return 1;
}
NV(nvnMemoryPoolFinalize) {
    if (no_pool(c, "finalize")) return;
    nvn_pool *o = (nvn_pool *)P(0);
    /* (longshot) a pool object finalized already: the host counts pools by range (nvdrv.c), so untracking it again
       would take another live pool of the same range out of the renderer's pool table */
    if (o->magic != NVN_MAGIC('P', 'O', 'O', 'L')) {
        static volatile LONG told;
        if (InterlockedIncrement(&told) <= 4)
            hos_log("nvn: finalize of a memory pool not live (lr %#llx): ignored", (unsigned long long)c->x[30]);
        return;
    }
    struct nvn_vmap *vm = pool_vmap(o);
    if (vm) {   /* (its GPU range is not reused) */
        int mapped = 0;   /* (pages still mapped: what the GPU drew there goes into their memory first) */
        for (uint64_t k = 0; k < vm->size / VPAGE && !mapped; k++) mapped = vm->page[k] != 0;
        if (mapped) rx_nvn_vmap_changing(vm->gpu, vm->size);
        AcquireSRWLockExclusive(&vmap_lock);
        int found = 0;
        for (struct nvn_vmap **p = &vmaps; *p; p = &(*p)->next)
            if (*p == vm) {
                *p = vm->next;
                found = 1;
                break;
            }
        if (found) {   /* (kept: a lookup may still hold it) */
            vm->next = dead_vmaps;
            dead_vmaps = vm;
        }
        InterlockedIncrement(&vmap_gen);
        ReleaseSRWLockExclusive(&vmap_lock);
    } else if (o->mem) {
        hos_gpu_track(o->gpu, o->size, 0);
        game_prompts_pool_gone(o->mem);   /* (longshot: the prompts' textures no longer written there: system/prompts) */
    }
    o->magic = 0;
}
NV(nvnMemoryPoolGetFlags) {
    if (no_pool(c, "flags")) { RET(0); return; }
    RET(((const nvn_pool *)P(0))->flags);
}
NV(nvnMemoryPoolGetSize) {
    if (no_pool(c, "size")) { RET(0); return; }
    RET(((const nvn_pool *)P(0))->size);
}
NV(nvnMemoryPoolMap) {
    if (no_pool(c, "map")) { RET(0); return; }
    const nvn_pool *o = (const nvn_pool *)P(0);
    if (o->magic != NVN_MAGIC('P', 'O', 'O', 'L') || (o->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS)) { RET(0); return; }
    if (!o->mem) die("CPU mapping of a virtual pool");
    RET(o->mem);
}
NV(nvnMemoryPoolGetBufferAddress) {
    if (no_pool(c, "buffer address")) { RET(0); return; }
    RET(((const nvn_pool *)P(0))->gpu);
}
NV(nvnMemoryPoolFlushMappedRange) {}   /* CPU writes are seen through write watch */
/* (round97) RX_VK_LOG_INV_RANGE=<lo>:<hi> (guest hex, [lo,hi)): the ranges the game's CPU invalidates to read back
   (nvnMemoryPoolInvalidateMappedRange / nvnBufferInvalidateMappedRange): each distinct range once, with the caller and
   the first 16 bytes before and after rx_nvn_invalidate (16 bytes a wait's write-back brought in show changed), then a
   hit count every 1000. A diagnostic only. */
static struct { uint64_t lo, hi; } inv_watch;
static volatile LONG inv_watch_state;
static volatile LONG inv_seen_n;
static volatile LONG64 inv_hits;
static void inv_watch_range(uint64_t *lo, uint64_t *hi) {
    if (InterlockedCompareExchange(&inv_watch_state, 2, 2) != 2) {
        if (InterlockedCompareExchange(&inv_watch_state, 1, 0) == 0) {
            unsigned long long l = 0, h = 0;
            const char *e = getenv("RX_VK_LOG_INV_RANGE");
            if (e) sscanf(e, "%llx:%llx", &l, &h);
            inv_watch.lo = l, inv_watch.hi = h;
            InterlockedExchange(&inv_watch_state, 2);
        } else {
            while (InterlockedCompareExchange(&inv_watch_state, 2, 2) != 2) Sleep(0);
        }
    }
    *lo = inv_watch.lo, *hi = inv_watch.hi;
}
static int inv_watch_begin(uint64_t gpu, uint64_t size, uint64_t lr, uint32_t before[4]) {
    uint64_t lo = 0, hi = 0;
    inv_watch_range(&lo, &hi);
    if (!hi || !size || gpu >= hi || gpu + size <= lo || gpu + size < gpu) return 0;
    const LONG64 hit = InterlockedIncrement64(&inv_hits);
    if (InterlockedIncrement(&inv_seen_n) <= 256) {
        memset(before, 0, 16);
        nvn_gpu_read(gpu, before, size < 16 ? (uint32_t)size : 16);
        hos_log("nvn: invalidate watch %#llx +%#llx (lr %#llx, hit #%lld): before %08x %08x %08x %08x",
                (unsigned long long)gpu, (unsigned long long)size, (unsigned long long)lr, (long long)hit,
                before[0], before[1], before[2], before[3]);
        return 1;
    }
    if (hit % 1000 == 0)
        hos_log("nvn: invalidate watch: %lld invalidates of watched ranges so far (last %#llx +%#llx, lr %#llx)",
                (long long)hit, (unsigned long long)gpu, (unsigned long long)size, (unsigned long long)lr);
    return 0;
}
static void inv_watch_end(uint64_t gpu, uint64_t size, const uint32_t before[4]) {
    uint32_t after[4] = {0, 0, 0, 0};
    nvn_gpu_read(gpu, after, size < 16 ? (uint32_t)size : 16);
    hos_log("nvn: invalidate watch %#llx +%#llx: after %08x %08x %08x %08x%s", (unsigned long long)gpu,
            (unsigned long long)size, after[0], after[1], after[2], after[3],
            memcmp(before, after, 16) != 0 ? " (changed by the wait)" : " (unchanged)");
}
NV(nvnMemoryPoolInvalidateMappedRange) {   /* the CPU is about to read what the GPU wrote */
    if (no_pool(c, "invalidate mapped range")) return;
#ifdef TRACY_ENABLE
    HT_ZONE(tz, "nvnMemoryPoolInvalidateMappedRange");   /* (a readback: may wait for the GPU) */
    HT_ZONE_TEXTF(tz, "%llu bytes, lr %#llx", (unsigned long long)U64(2), (unsigned long long)c->x[30]);
#endif
    const nvn_pool *o = (const nvn_pool *)P(0);
    if (U64(2) && (int64_t)U64(1) >= 0 && !(o->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) && o->mem) {
        const uint64_t gpu = o->gpu + U64(1);
        uint32_t before[4];
        const int w = inv_watch_begin(gpu, U64(2), c->x[30], before);
        rx_nvn_invalidate(gpu, U64(2));
        if (w) inv_watch_end(gpu, U64(2), before);
    }
}
NV(nvnMemoryPoolSetDebugLabel) {}
/* NVNmappingRequest (0x28 bytes): physical pool (guest pointer), physical offset, virtual offset, size, storage class */
NV(nvnMemoryPoolMapVirtual) {
    if (no_pool(c, "map virtual")) return;
    nvn_pool *v = (nvn_pool *)P(0);
    const int n = I(1);
    struct nvn_vmap *vm = pool_vmap(v);
    if (!vm || n < 0) die("MapVirtual on a pool that is not virtual");
    const uint8_t *r = (const uint8_t *)PN(2, 0x28ull * (uint64_t)n);
    for (int i = 0; i < n; i++) {
        uint64_t pool, size;
        int64_t poff, voff;
        memcpy(&pool, r + 0x28 * i, 8);
        memcpy(&poff, r + 0x28 * i + 8, 8);
        memcpy(&voff, r + 0x28 * i + 16, 8);
        memcpy(&size, r + 0x28 * i + 24, 8);
        if (voff < 0 || poff < 0 || !size || size > vm->size || (uint64_t)voff > vm->size - size ||
            ((uint64_t)voff | (uint64_t)poff | size) % VPAGE)
            die("MapVirtual request %d: virtual %#llx physical %#llx size %#llx", i, (unsigned long long)voff,
                (unsigned long long)poff, (unsigned long long)size);
        const nvn_pool *p = pool ? (const nvn_pool *)gw(pool, sizeof(nvn_pool)) : NULL;
        /* (longshot: the physical pages must lie in guest memory; the pool object is guest memory) */
        if (p && (!p->mem || p->gpu != p->mem || size > p->size || (uint64_t)poff > p->size - size ||
                  !hos_guest_range(p->gpu + (uint64_t)poff, size)))
            die("MapVirtual request %d: physical pool", i);
        {   /* (pages mapped now that change: what the GPU drew into textures there goes into their memory first, while
               the old mapping holds: MK World draws its course maps' tiles in small pools and moves their pages) */
            int mapped = 0;
            for (uint64_t k = 0; k < size / VPAGE && !mapped; k++) mapped = vm->page[(uint64_t)voff / VPAGE + k] != 0;
            if (mapped) rx_nvn_vmap_changing(v->gpu + (uint64_t)voff, size);
        }
        {   /* (HOS_NVN_LOG_VMAP=<lowest pool GPU address, hex>: the requests into pools from there, 3000 lines; how many
               in all every 2000) */
            static int log_vmap = -1;
            static uint64_t vmap_from;
            static volatile LONG logged, total;
            if (log_vmap < 0) {
                const char *e = getenv("HOS_NVN_LOG_VMAP");
                log_vmap = e != NULL;
                vmap_from = e ? strtoull(e, NULL, 16) : 0;
                if (vmap_from == 1) vmap_from = 0;
            }
            const LONG t = InterlockedIncrement(&total);
            if (log_vmap && ((v->gpu >= vmap_from && InterlockedIncrement(&logged) <= 3000) || t % 2000 == 0)) {
                uint64_t nz = 0;   /* (what the physical pages hold as they are mapped) */
                if (p && p->mem)
                    for (uint64_t k = 0; k < size; k++) nz += ((const uint8_t *)GP(p->mem))[(uint64_t)poff + k] != 0;
                hos_log("nvn: MapVirtual #%ld: pool %#llx (%#llx bytes) +%#llx..+%#llx -> %s %#llx+%#llx (flags %#x), %llu bytes "
                        "not zero there (lr %#llx)", (long)t, (unsigned long long)v->gpu, (unsigned long long)v->size,
                        (unsigned long long)voff, (unsigned long long)((uint64_t)voff + size), p ? "pool" : "unmapped",
                        (unsigned long long)(p ? p->gpu : 0), (unsigned long long)poff, p ? p->flags : 0,
                        (unsigned long long)nz, (unsigned long long)c->x[30]);
            }
        }
        AcquireSRWLockExclusive(&vmap_lock);
        for (uint64_t k = 0; k < size / VPAGE; k++)
            vm->page[(uint64_t)voff / VPAGE + k] = p ? p->gpu + (uint64_t)poff + k * VPAGE : 0;
        vmap_runs(vm);
        InterlockedIncrement(&vpage_gen);
        ReleaseSRWLockExclusive(&vmap_lock);
    }
    RET(1);
}

/* ---- buffers (a range of a pool) ---- */
NV(nvnBufferBuilderSetDevice) { ((nvn_buffer_builder *)P(0))->dev = P(1); }
NV(nvnBufferBuilderSetDefaults) {
    nvn_buffer_builder *b = (nvn_buffer_builder *)P(0);
    void *d = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = d;
}
NV(nvnBufferBuilderSetStorage) {
    nvn_buffer_builder *b = (nvn_buffer_builder *)P(0);
    b->pool = (nvn_pool *)P(1);
    b->off = (int64_t)U64(2);
    b->size = U64(3);
}
NV(nvnBufferInitialize) {
    const nvn_buffer_builder *b = (const nvn_buffer_builder *)P(1);
    const nvn_pool *bp = POOL(b->pool);
    if (!bp || bp->magic != NVN_MAGIC('P', 'O', 'O', 'L') || b->off < 0 || (uint64_t)b->off > bp->size ||
        b->size > bp->size - (uint64_t)b->off) { RET(0); return; }
    nvn_buffer *o = (nvn_buffer *)P(0);
    o->magic = NVN_MAGIC('B', 'U', 'F', 0);
    o->pool = b->pool;
    o->off = b->off;
    o->size = b->size;
    RET(1);
}
NV(nvnBufferFinalize) { memset(P(0), 0, sizeof(nvn_buffer)); }
/* (longshot) A buffer with no memory pool, mapped: the game fills 0x3d0 bytes at what it gets back, and 0 crashes it on a
   scene change (thread OptimizeChangeBanc, right after "flags of no memory pool"). Zeroed scratch memory in the game's address space instead, as large as the biggest asked for
   (never freed: it comes rarely), and who asked, once. */
static uint64_t scratch_map(uint64_t size, uint64_t lr) {
    static SRWLOCK lock = SRWLOCK_INIT;
    static uint64_t at, have;
    static int told;
    AcquireSRWLockExclusive(&lock);
    if (size > have) {
        have = (size + 0xffff) & ~0xffffull;
        at = hos_sys_alloc(have, 0x1000);
    }
    const uint64_t r = at;
    if (told++ < 4) hos_log("nvn: a buffer of no memory pool mapped (lr %#llx): %#llx bytes of scratch", (unsigned long long)lr,
                            (unsigned long long)size);
    ReleaseSRWLockExclusive(&lock);
    return r;
}
/* (longshot) nvnBufferMap answering 0: the game may write at it unchecked (thread PlacementMgr crashed writing at guest
   0xa0, Kakariko and Castle Town). Which 0 it was (no buffer, or a pool with no storage: virtual, finalized or
   reused), and who asked, the first 4 times: a warning, so it stands out above a crash that follows. */
static void map_null(const Ctx *c, const char *why, const nvn_buffer *o, const nvn_pool *pool) {
    static volatile LONG told;
    if (InterlockedIncrement(&told) > 4) return;
    hos_log_at(HOS_LOG_WARN,
               "nvn: nvnBufferMap of %s (lr %#llx, buffer %#llx magic %#x, pool %#llx magic %#x flags %#x size %#llx): 0",
               why, (unsigned long long)c->x[30], (unsigned long long)c->x[0], o ? o->magic : 0u,
               (unsigned long long)h2g(pool), pool ? pool->magic : 0u, pool ? pool->flags : 0u,
               (unsigned long long)(pool ? pool->size : 0));
}
NV(nvnBufferMap) {
    if (!c->x[0]) { map_null(c, "no buffer", NULL, NULL); RET(0); return; }   /* (before P(0): see no_pool) */
    const nvn_buffer *o = (const nvn_buffer *)P(0);
    if (!o->pool) { RET(scratch_map(o->size ? o->size : 0x1000, c->x[30])); return; }
    const nvn_pool *pool = POOL(o->pool);
    if (!pool->mem) { map_null(c, "a pool with no storage", o, pool); RET(0); return; }
    RET(pool->mem + (uint64_t)o->off);
}
NV(nvnBufferGetAddress) {
    const nvn_buffer *o = (const nvn_buffer *)P(0);
    RET(o->pool ? POOL(o->pool)->gpu + (uint64_t)o->off : 0);
}
NV(nvnBufferGetMemoryPool) { RETP(((const nvn_buffer *)P(0))->pool); }
NV(nvnBufferGetMemoryOffset) { RET((uint64_t)((const nvn_buffer *)P(0))->off); }
NV(nvnBufferGetSize) { RET(((const nvn_buffer *)P(0))->size); }
NV(nvnBufferFlushMappedRange) {}
NV(nvnBufferInvalidateMappedRange) {
#ifdef TRACY_ENABLE
    HT_ZONE(tz, "nvnBufferInvalidateMappedRange");   /* (a readback: may wait for the GPU) */
    HT_ZONE_TEXTF(tz, "%llu bytes, lr %#llx", (unsigned long long)U64(2), (unsigned long long)c->x[30]);
#endif
    const nvn_buffer *o = (const nvn_buffer *)P(0);
    if (o->pool && U64(2) && (int64_t)U64(1) >= 0) {
        const nvn_pool *p = POOL(o->pool);
        if (!(p->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) && p->mem) {
            const uint64_t gpu = p->gpu + (uint64_t)o->off + U64(1);
            uint32_t before[4];
            const int w = inv_watch_begin(gpu, U64(2), c->x[30], before);
            rx_nvn_invalidate(gpu, U64(2));
            if (w) inv_watch_end(gpu, U64(2), before);
        }
    }
}
NV(nvnBufferSetDebugLabel) {}

/* Immutable descriptor-pool identities are renderer state, not optional diagnostics. */
typedef struct { const nvn_dpool *object; nvn_pool_trace trace; } PoolTracePool;
static PoolTracePool *pool_trace_pools;
static size_t pool_trace_count, pool_trace_capacity;
static SRWLOCK pool_trace_lock = SRWLOCK_INIT;
static volatile LONG64 pool_trace_next_cookie;
static volatile LONG pool_trace_enabled = -1;
static int pool_trace_on(void) {
    LONG on = InterlockedCompareExchange(&pool_trace_enabled, -1, -1);
    if (on < 0) {
        const LONG candidate = env_on("RX_VK_POOL_TRACE");
        const LONG previous = InterlockedCompareExchange(&pool_trace_enabled, candidate, -1);
        on = previous < 0 ? candidate : previous;
    }
    return on != 0;
}
static void pool_trace_init(const nvn_dpool *pool, int kind) {
    if (!pool) return;
    nvn_pool_trace trace = {0};
    trace.object = h2g(pool), trace.size = pool->n, trace.kind = kind;
    const nvn_pool *storage = POOL(pool->pool);
    if (storage && pool->off >= 0) trace.gpu = storage->gpu + (uint64_t)pool->off;
    int at = -1;
    nvn_pool_trace retired = {0};
    AcquireSRWLockExclusive(&pool_trace_lock);
    trace.cookie = (uint64_t)InterlockedIncrement64(&pool_trace_next_cookie);
    for (size_t i = 0; i < pool_trace_count; ++i)
        if (pool_trace_pools[i].object == pool && pool_trace_pools[i].trace.kind == kind) {
            at = (int)i;
            retired = pool_trace_pools[i].trace;
            break;
        }
    if (at < 0) {
        if (pool_trace_count == pool_trace_capacity) {
            const size_t cap = pool_trace_capacity ? pool_trace_capacity * 2 : 64;
            pool_trace_pools = (PoolTracePool *)hos_xrealloc(pool_trace_pools, cap * sizeof *pool_trace_pools,
                                                              "native NVN: descriptor pool identities");
            memset(pool_trace_pools + pool_trace_capacity, 0, (cap - pool_trace_capacity) * sizeof *pool_trace_pools);
            pool_trace_capacity = cap;
        }
        at = (int)pool_trace_count++;
    }
    pool_trace_pools[at] = (PoolTracePool){pool, trace};
    ReleaseSRWLockExclusive(&pool_trace_lock);
    if (retired.cookie) rx_nvn_descriptor_pool_released(&retired);
    if (pool_trace_on())
        hos_log("nvn: pool-trace init %s object %llx cookie %llu gpu %llx size %d tracked 1",
                kind ? "sampler" : "texture", (unsigned long long)trace.object, (unsigned long long)trace.cookie,
                (unsigned long long)trace.gpu, trace.size);
}
static nvn_pool_trace pool_trace_snapshot(const nvn_dpool *pool, int kind) {
    nvn_pool_trace trace = {0};
    if (!pool) return trace;
    AcquireSRWLockShared(&pool_trace_lock);
    for (size_t i = 0; i < pool_trace_count; ++i)
        if (pool_trace_pools[i].object == pool && pool_trace_pools[i].trace.kind == kind) {
            trace = pool_trace_pools[i].trace;
            break;
        }
    ReleaseSRWLockShared(&pool_trace_lock);
    return trace;
}
static void pool_trace_finalize(const nvn_dpool *pool, int kind) {
    if (!pool) return;
    nvn_pool_trace trace = {0};
    AcquireSRWLockExclusive(&pool_trace_lock);
    for (size_t i = 0; i < pool_trace_count; ++i)
        if (pool_trace_pools[i].object == pool && pool_trace_pools[i].trace.kind == kind) {
            trace = pool_trace_pools[i].trace;
            pool_trace_pools[i] = pool_trace_pools[--pool_trace_count];
            pool_trace_pools[pool_trace_count] = (PoolTracePool){0};
            break;
        }
    ReleaseSRWLockExclusive(&pool_trace_lock);
    if (trace.cookie) rx_nvn_descriptor_pool_released(&trace);
}
static void pool_trace_register_texture(Ctx *c) {
    const nvn_tex *tex = (const nvn_tex *)P(2);
    const nvn_view *view = (const nvn_view *)P(3);
    const nvn_pool_trace trace = pool_trace_snapshot((const nvn_dpool *)P(0), 0);
    if (trace.cookie) rx_nvn_register_texture_trace(I(1), tex, view, &trace);
    else rx_nvn_register_texture(I(1), tex, view);
}
/* ---- descriptor pools ---- */
NV(nvnTexturePoolInitialize) {
    nvn_dpool *o = (nvn_dpool *)P(0);
    o->pool = (const nvn_pool *)P(1);
    o->off = (int64_t)U64(2);
    o->n = I(3);
    pool_trace_init(o, 0);
    rx_nvn_set_texture_pool_size(o->n);
    hos_log("nvn: texture pool of %d descriptors", o->n);
    RET(1);
}
NV(nvnTexturePoolFinalize) { pool_trace_finalize((const nvn_dpool *)P(0), 0); }
NV(nvnTexturePoolSetDebugLabel) {}
NV(nvnTexturePoolRegisterTexture) { pool_trace_register_texture(c); }
NV(nvnSamplerPoolInitialize) {
    nvn_dpool *o = (nvn_dpool *)P(0);
    o->pool = (const nvn_pool *)P(1);
    o->off = (int64_t)U64(2);
    o->n = I(3);
    pool_trace_init(o, 1);
    RET(1);
}
NV(nvnSamplerPoolFinalize) { pool_trace_finalize((const nvn_dpool *)P(0), 1); }
NV(nvnSamplerPoolSetDebugLabel) {}
NV(nvnSamplerPoolRegisterSampler) {
    const nvn_samp_par *par = &((const nvn_samp *)P(2))->p;
    const nvn_pool_trace trace = pool_trace_snapshot((const nvn_dpool *)P(0), 1);
    if (trace.cookie) rx_nvn_register_sampler_trace(I(1), par, &trace);
    else rx_nvn_register_sampler(I(1), par);
}

/* ---- textures ---- */
/* (longshot) A texture builder of no address: a scratch one instead, said once. The game passed 0 after a long freeze (the
   ocarina note sheet's first build, combat in Hyrule Field) and nvnTextureBuilderSetSwizzle read A64_MEM + 0x5c;
   a builder set up wrongly is a missing texture, not a crash. As for memory pools. */
static nvn_tex_builder *tb_or_scratch(void *p, uint64_t lr) {
    static nvn_tex_builder scratch;
    if (p) return (nvn_tex_builder *)p;
    static volatile LONG told;
    if (InterlockedIncrement(&told) <= 4) hos_log("nvn: a texture builder of no address (lr %#llx): a scratch one", (unsigned long long)lr);
    memset(&scratch, 0, sizeof scratch);
    return &scratch;
}
#define TB(p) tb_or_scratch((p), c->x[30])
#define CTB(p) ((const nvn_tex_builder *)tb_or_scratch((p), c->x[30]))
#define TX(p) ((nvn_tex *)(p))
#define CTX(p) ((const nvn_tex *)(p))
NV(nvnTextureBuilderSetDefaults) {
    nvn_tex_builder *b = TB(P(0));
    void *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->d.swizzle_r = 2, b->d.swizzle_g = 3, b->d.swizzle_b = 4, b->d.swizzle_a = 5;
    b->d.target = NVN_TEXTURE_TARGET_2D;
    b->d.width = b->d.height = b->d.depth = b->d.levels = 1;
}
NV(nvnTextureBuilderSetDevice) { TB(P(0))->dev = P(1); }
NV(nvnTextureBuilderSetFlags) { TB(P(0))->d.flags = I(1); }
NV(nvnTextureBuilderSetTarget) { TB(P(0))->d.target = I(1); }
NV(nvnTextureBuilderSetWidth) { TB(P(0))->d.width = U32(1); }
NV(nvnTextureBuilderSetHeight) { TB(P(0))->d.height = U32(1); }
NV(nvnTextureBuilderSetDepth) { TB(P(0))->d.depth = U32(1); }
NV(nvnTextureBuilderSetSize1D) { nvn_tex_builder *b = TB(P(0)); b->d.width = U32(1); b->d.height = b->d.depth = 1; }
NV(nvnTextureBuilderSetSize2D) {
    nvn_tex_builder *b = TB(P(0));
    b->d.width = U32(1), b->d.height = U32(2), b->d.depth = 1;
    {   /* (longshot) HOS_SIZE_TRACE=1: who asks for the picture's sizes (the output and the scene: for wider screens) */
        static int on = -1;
        static volatile LONG left = 24;
        if (on < 0) on = env_on("HOS_SIZE_TRACE");
        const uint32_t w = U32(1);
        if (on && (w == 2560 || w == 2048 || w == 1536 || w == 3840 || w == 1920) && InterlockedDecrement(&left) >= 0) {
            void hos_backtrace(void);
            hos_log("nvn: texture size %ux%u (lr %#llx)", w, U32(2), (unsigned long long)c->x[30]);
            hos_backtrace();
        }
    }
}
NV(nvnTextureBuilderSetSize3D) { nvn_tex_builder *b = TB(P(0)); b->d.width = U32(1); b->d.height = U32(2); b->d.depth = U32(3); }
NV(nvnTextureBuilderSetLevels) { TB(P(0))->d.levels = U32(1); }
NV(nvnTextureBuilderSetFormat) { TB(P(0))->d.format = I(1); }
NV(nvnTextureBuilderSetDepthStencilMode) {
    nvn_tex_builder *b = TB(P(0));
    const int mode = I(1) == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL ? 1 : 0;
    b->depth_stencil_mode = (uint8_t)mode;
    if (mode != NVN_TEXTURE_DEPTH_STENCIL_MODE_DEPTH) {
        static int once;
        if (!once++) hos_log("nvn: stencil-plane texture sampling requested (mode %d, lr %#llx): recorded", mode, (unsigned long long)c->x[30]);
    }
}
NV(nvnTextureBuilderSetSwizzle) {
    nvn_tex_builder *b = TB(P(0));
    for (int i = 1; i <= 4; i++) if (U32(i) > 5) die("texture swizzle %u", U32(i));
    b->d.swizzle_r = U32(1), b->d.swizzle_g = U32(2), b->d.swizzle_b = U32(3), b->d.swizzle_a = U32(4);
}
NV(nvnTextureBuilderSetSamples) { TB(P(0))->d.samples = I(1); }
NV(nvnTextureBuilderSetStride) { TB(P(0))->d.stride = (uint32_t)U64(1); }
NV(nvnTextureBuilderSetStorage) { TB(P(0))->pool = (nvn_pool *)P(1); TB(P(0))->off = (int64_t)U64(2); }
NV(nvnTextureBuilderSetPackagedTextureLayout) {
    nvn_tex_builder *b = TB(P(0));
    const NVNpackagedTextureLayout *l = (const NVNpackagedTextureLayout *)P(1);
    b->has_layout = l != NULL;
    if (l) memcpy(b->layout, l->layout, 8);
    b->d.pkg_block_h = l ? l->layout[0] + 1 : 0;
}
NV(nvnTextureBuilderSetPackagedTextureData) { TB(P(0))->pkg_data = U64(1); }
NV(nvnTextureBuilderGetPackagedTextureData) { RET(CTB(P(0))->pkg_data); }
/* storage classes are opaque identifiers here: 0 buffer textures, 1 the rest (not a Tegra memory kind) */
static int storage_class(const nvn_texdesc *d) { return d->target == NVN_TEXTURE_TARGET_BUFFER ? 0 : 1; }
/* (longshot) A builder's description as its texture is made: the scene's light in RGBX16F with PsychoV35 (scene_format.h).
   The answer is kept in the builder for its description, from the first size, alignment or offset asked to the texture made
   (which forgets it): the tone mapper can change between the game's questions and its Initialize (hos_scene_rgba16f is the
   presentation thread's), and a texture made larger than the storage set aside for it would run into the next target */
extern volatile int hos_scene_rgba16f;   /* (nn_vi.c: HDR Native with the PsychoV35 tone mapper) */
static uint32_t desc_key(const nvn_texdesc *d) {
    uint32_t h = 2166136261u;
    const uint8_t *p = (const uint8_t *)d;
    for (size_t i = 0; i < sizeof *d; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}
static nvn_texdesc made_desc(nvn_tex_builder *b) {
    static int on = -1;   /* (HOS_SCENE_RGBA16F=0: R11G11B10F, as before; read once, by any thread: the same answer) */
    if (on < 0) on = env_on_or("HOS_SCENE_RGBA16F", 1);
    nvn_texdesc d = b->d;
    const uint32_t key = desc_key(&d);
    if (!b->scene_set || b->scene_key != key)
        b->scene_set = 1, b->scene_key = key, b->scene_on = on && hos_scene_rgba16f;
    d.format = hos_scene_format(b->scene_on, d.format, d.target, d.flags, d.samples, d.levels, d.depth,
                                b->has_layout || b->pkg_data);
    return d;
}
NV(nvnTextureBuilderGetStorageClass) { RET(storage_class(&CTB(P(0))->d)); }
NV(nvnTextureBuilderGetFlags) { RET((uint32_t)CTB(P(0))->d.flags); }
/* (longshot) A size or alignment asked of no builder: the game passes 0 here while a scene loaded (thread
   OptimizeChangeBanc, entering Castle Town), and the format read at +4 of it would crash the game. Size 0 then, and who asked, once */
static int no_builder(Ctx *c, const char *what) {
    if (c->x[0]) return 0;
    static int told;
    if (told++ < 4) hos_log("nvn: %s of no texture builder (lr %#llx): 0", what, (unsigned long long)c->x[30]);
    return 1;
}
/* (longshot) a character's shadow map reserves the storage of the next step of sides up (shadow_slot.h), so the render targets
   the game makes after it keep their addresses while its side changes from frame to frame. HOS_SHADOW_BUCKET=<step>: the step
   (384); 0: every texture its own size, as before. The layout of the side it reserves, or 0 when it reserves its own */
static int shadow_slot_layout(const nvn_texdesc *d, nvn_texlayout *out) {
    static int step = -1;
    if (step < 0) {
        const int set = HOS_SETTING_START(shadow_bucket, 0);   /* (system/host-settings, HOS_SHADOW_BUCKET's: 0 Auto, n + 1 n) */
        step = set > 0 ? set - 1 : HOS_SHADOW_SLOT_STEP;
    }
    const uint32_t side = hos_shadow_slot_side(d->target == NVN_TEXTURE_TARGET_2D, d->format, d->levels, d->depth, d->width,
                                               d->height, (uint32_t)step);
    if (!side || side == d->width) return 0;
    nvn_texdesc slot = *d;
    slot.width = slot.height = side;
    nvn_tex_layout(&slot, out);
    return 1;
}
NV(nvnTextureBuilderGetStorageSize) {
    if (no_builder(c, "storage size")) { RET(0); return; }
    nvn_texlayout L, slot;
    const nvn_texdesc made = made_desc(TB(P(0)));
    nvn_tex_layout(&made, &L);
    if (!L.bpb) hos_log("nvn: texture format %#x unknown: storage size 0", CTB(P(0))->d.format);
    if (L.bpb && shadow_slot_layout(&made, &slot) && slot.size > L.size) L.size = slot.size;
    RET(L.size);
}
NV(nvnTextureBuilderGetStorageAlignment) {
    if (no_builder(c, "storage alignment")) { RET(512); return; }
    nvn_texlayout L, slot;
    const nvn_texdesc made = made_desc(TB(P(0)));
    nvn_tex_layout(&made, &L);
    /* (the slot's alignment where it is the larger: one alignment for every side within a step, and the texture's own still met) */
    if (L.bpb && shadow_slot_layout(&made, &slot) && slot.align > L.align) L.align = slot.align;
    RET(L.align);
}
NV(nvnTextureBuilderGetZCullStorageSize) { RET(0); }   /* no ZCull: nothing to store */
NV(nvnTextureBuilderGetTarget) { RET((uint32_t)CTB(P(0))->d.target); }
NV(nvnTextureBuilderGetWidth) { RET(CTB(P(0))->d.width); }
NV(nvnTextureBuilderGetHeight) { RET(CTB(P(0))->d.height); }
NV(nvnTextureBuilderGetDepth) { RET(CTB(P(0))->d.depth); }
NV(nvnTextureBuilderGetLevels) { RET(CTB(P(0))->d.levels); }
NV(nvnTextureBuilderGetFormat) { RET((uint32_t)CTB(P(0))->d.format); }
NV(nvnTextureBuilderGetSamples) { RET((uint32_t)CTB(P(0))->d.samples); }
NV(nvnTextureBuilderGetStride) { RET(CTB(P(0))->d.stride); }
NV(nvnTextureBuilderGetMemoryOffset) { RET((uint64_t)CTB(P(0))->off); }
NV(nvnTextureBuilderGetViewOffset) {
    if (no_builder(c, "view offset")) { RET(0); return; }
    const nvn_tex_builder *b = CTB(P(0));
    const nvn_view *w = (const nvn_view *)P(1);
    if (!w) { RET(0); return; }
    nvn_texlayout L;
    nvn_tex_layout(&b->d, &L);
    uint64_t off = w->set_levels ? nvn_tex_level_offset(&b->d, w->base_level) : 0;
    if (w->set_layers) off += (uint64_t)w->min_layer * L.layer_size;
    RET(off);
}

/* the texture currently initialised at each storage address (nvn_tex_live_at) */
#define LIVE_SLOTS 65536
static struct { uint64_t gpu; nvn_tex t; } live[LIVE_SLOTS];
static SRWLOCK live_lock = SRWLOCK_INIT;
static unsigned live_slot(uint64_t gpu) { return (unsigned)((gpu >> 9) * 0x9E3779B97F4A7C15ull >> 48) & (LIVE_SLOTS - 1); }
static void live_put(const nvn_tex *t) {
    if (!t->gpu) return;
    AcquireSRWLockExclusive(&live_lock);
    unsigned s = live_slot(t->gpu), k;
    for (k = 0; k < 64; k++) {   /* (open addressing over a short run: a stale entry there is simply replaced) */
        const unsigned j = (s + k) & (LIVE_SLOTS - 1);
        if (live[j].gpu == t->gpu || !live[j].gpu) {
            live[j].gpu = t->gpu;
            live[j].t = *t;
            break;
        }
    }
    if (k == 64) {
        live[s].gpu = t->gpu;
        live[s].t = *t;
    }
    ReleaseSRWLockExclusive(&live_lock);
}
static void live_del(const nvn_tex *t) {
    if (!t->gpu) return;
    AcquireSRWLockExclusive(&live_lock);
    const unsigned s = live_slot(t->gpu);
    for (unsigned k = 0; k < 64; k++) {
        const unsigned j = (s + k) & (LIVE_SLOTS - 1);
        if (live[j].gpu == t->gpu) {
            if (live[j].t.serial == t->serial) live[j].gpu = 0, live[j].t.serial = 0;
            break;
        }
    }
    ReleaseSRWLockExclusive(&live_lock);
}
int nvn_tex_live_at(uint64_t gpu, nvn_tex *out) {
    int found = 0;
    AcquireSRWLockShared(&live_lock);
    const unsigned s = live_slot(gpu);
    for (unsigned k = 0; k < 64; k++) {
        const unsigned j = (s + k) & (LIVE_SLOTS - 1);
        if (live[j].gpu == gpu) {
            *out = live[j].t;
            found = 1;
            break;
        }
    }
    ReleaseSRWLockShared(&live_lock);
    return found;
}

void hos_watch_guest_writes(const uint8_t *data, uint64_t size);   /* (below) */
NV(nvnTextureInitialize) {
    nvn_tex_builder *b = TB(P(1));
    nvn_tex *o = TX(P(0));
    if (o->magic == NVN_MAGIC('T', 'E', 'X', 0) && o->serial) {   /* initialised again without Finalize */
        live_del(o);
        rx_nvn_texture_released(o);
    }
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('T', 'E', 'X', 0);
    o->d = made_desc(b);
    o->depth_stencil_mode = b->depth_stencil_mode;
    b->scene_set = 0;   /* (this texture made: the next one built from it is answered again) */
    o->pool = b->pool;
    o->off = b->off;
    o->has_layout = b->has_layout;
    memcpy(o->layout, b->layout, 8);
    nvn_tex_layout(&o->d, &o->L);
    o->gpu = b->pool ? POOL(b->pool)->gpu + (uint64_t)b->off : 0;
    if (b->pkg_data) {   /* packaged data: copied into the storage (a CPU write the dirty tracking sees) */
        if (!o->gpu || !nvn_gpu_write(o->gpu, gw(b->pkg_data, o->L.size), o->L.size)) die("packaged texture data without storage");
    }
    o->serial = new_serial();
    if (u_ == &detached_descriptor_only) { RET(1); return; }
    live_put(o);
    rx_nvn_texture_created(o);
    {   /* RX_NVN_WATCH_TEX=<w>x<h> (debugging): who writes the storage of textures that size (a page watch, with call
           stacks: hos_watch_guest_writes), for writes the dirty tracking misses */
        static int on = -1;
        static unsigned ww, wh;
        if (on < 0) on = getenv("RX_NVN_WATCH_TEX") && sscanf(getenv("RX_NVN_WATCH_TEX"), "%ux%u", &ww, &wh) == 2;
        if (on && o->d.width == ww && o->d.height == wh && o->gpu && o->gpu < VBASE)
            hos_watch_guest_writes(GP(o->gpu), o->L.size);
    }
    OLOG("texture %ux%ux%u levels %u format %#x target %d flags %#x at %#llx size %#llx", o->d.width, o->d.height,
         o->d.depth, o->d.levels, o->d.format, o->d.target, o->d.flags, (unsigned long long)o->gpu,
         (unsigned long long)o->L.size);
    RET(1);
}
NV(nvnTextureFinalize) {
    nvn_tex *o = TX(P(0));
    live_del(o);
    rx_nvn_texture_released(o);
    o->magic = 0;
}
NV(nvnTextureGetStorageClass) { RET(storage_class(&CTX(P(0))->d)); }
NV(nvnTextureGetFlags) { RET((uint32_t)CTX(P(0))->d.flags); }
NV(nvnTextureGetWidth) { RET(CTX(P(0))->d.width); }
NV(nvnTextureGetHeight) { RET(CTX(P(0))->d.height); }
NV(nvnTextureGetDepth) { RET(CTX(P(0))->d.depth); }
NV(nvnTextureGetLevels) { RET(CTX(P(0))->d.levels); }
NV(nvnTextureGetFormat) { RET((uint32_t)CTX(P(0))->d.format); }
NV(nvnTextureGetSamples) { RET((uint32_t)CTX(P(0))->d.samples); }
NV(nvnTextureGetTarget) { RET((uint32_t)CTX(P(0))->d.target); }
NV(nvnTextureGetStride) { RET(CTX(P(0))->d.stride); }
NV(nvnTextureGetStorageSize) { RET(CTX(P(0))->L.size); }
NV(nvnTextureGetZCullStorageSize) { RET(0); }
NV(nvnTextureGetTextureAddress) { RET(CTX(P(0))->gpu); }
NV(nvnTextureGetMemoryOffset) { RET((uint64_t)CTX(P(0))->off); }
NV(nvnTextureGetDebugID) { RET(CTX(P(0))->serial); }
NV(nvnTextureSetDebugLabel) {}
NV(nvnTextureGetSwizzle) {
    const nvn_texdesc *d = &CTX(P(0))->d;
    *(int *)P(1) = d->swizzle_r, *(int *)P(2) = d->swizzle_g, *(int *)P(3) = d->swizzle_b, *(int *)P(4) = d->swizzle_a;
}
NV(nvnTextureCompare) {
    const nvn_tex *x = CTX(P(0)), *y = CTX(P(1));
    RET(!memcmp(&x->d, &y->d, sizeof x->d) && x->gpu == y->gpu);
}
NV(nvnTextureGetRawStorageClass) { RET(1); }   /* (no prototype; callers compare it with 1) */
#define VW(p) ((nvn_view *)(p))
#define CVW(p) ((const nvn_view *)(p))
NV(nvnTextureViewSetDefaults) { memset(P(0), 0, sizeof(nvn_view)); }
NV(nvnTextureViewSetLevels) {
    if (U32(1) > 255 || U32(2) > 255) die("texture view levels %u/%u", U32(1), U32(2));
    nvn_view *v = VW(P(0));
    v->set_levels = 1, v->base_level = (uint8_t)U32(1), v->nlevels = (uint8_t)U32(2);
}
NV(nvnTextureViewSetLayers) {
    if (U32(1) > 65535 || U32(2) > 65535) die("texture view layers %u/%u", U32(1), U32(2));
    nvn_view *v = VW(P(0));
    v->set_layers = 1, v->min_layer = (uint16_t)U32(1), v->nlayers = (uint16_t)U32(2);
}
NV(nvnTextureViewSetFormat) { VW(P(0))->set_format = 1; VW(P(0))->format = (uint16_t)U32(1); }
NV(nvnTextureViewSetTarget) { VW(P(0))->set_target = 1; VW(P(0))->target = (uint8_t)U32(1); }
NV(nvnTextureViewSetSwizzle) {
    nvn_view *v = VW(P(0));
    for (int i = 1; i <= 4; i++) if (U32(i) > 5) die("texture view swizzle %u", U32(i));
    v->set_swizzle = 1;
    for (int i = 0; i < 4; i++) v->swz[i] = (uint8_t)U32(i + 1);
}
NV(nvnTextureViewSetDepthStencilMode) {
    nvn_view *v = VW(P(0));
    v->set_depth_stencil = 1;
    v->ds_mode = (uint8_t)(I(1) == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL ? 1 : 0);
    if (v->ds_mode != NVN_TEXTURE_DEPTH_STENCIL_MODE_DEPTH) {
        static int once;
        if (!once++) hos_log("nvn: stencil-plane texture view sampling requested (mode %d, lr %#llx): recorded", v->ds_mode, (unsigned long long)c->x[30]);
    }
}
NV(nvnTextureViewGetLevels) { const nvn_view *v = CVW(P(0)); *(int *)P(1) = v->base_level; *(int *)P(2) = v->nlevels; RET(v->set_levels); }
NV(nvnTextureViewGetLayers) { const nvn_view *v = CVW(P(0)); *(int *)P(1) = v->min_layer; *(int *)P(2) = v->nlayers; RET(v->set_layers); }
NV(nvnTextureViewGetFormat) { const nvn_view *v = CVW(P(0)); *(int *)P(1) = v->format; RET(v->set_format); }
NV(nvnTextureViewGetTarget) { const nvn_view *v = CVW(P(0)); *(int *)P(1) = v->target; RET(v->set_target); }
NV(nvnTextureGetViewOffset) {
    const nvn_tex *t = CTX(P(0));
    const nvn_view *w = CVW(P(1));
    if (!w) { RET(0); return; }
    uint64_t off = w->set_levels ? nvn_tex_level_offset(&t->d, w->base_level) : 0;
    if (w->set_layers) off += (uint64_t)w->min_layer * t->L.layer_size;
    RET(off);
}
/* RX_NVN_WATCH_TEXELS_SRC=<w>x<h> (debugging): after each WriteTexels into a texture that size its source buffer's pages are made read-only, and the
   next write to them is logged with the writer's call stack (f_XXXXXXXX frames are guest code), then allowed */
static uintptr_t wts_lo[16], wts_hi[16];
static int wts_n;
static volatile LONG wts_reports;
/* RX_NVN_WATCH_MAX=<n>: how many watched writes are reported (default 12) */
static LONG wts_max_reports(void) {
    static LONG max = -1;
    if (max < 0) {
        const char *e = getenv("RX_NVN_WATCH_MAX");
        max = e ? (LONG)atoi(e) : 12;
        if (max <= 0) max = 12;
    }
    return max;
}
void hos_backtrace(void);
static LONG CALLBACK wts_handler(EXCEPTION_POINTERS *e) {
    if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || e->ExceptionRecord->ExceptionInformation[0] != 1)
        return EXCEPTION_CONTINUE_SEARCH;
    const uintptr_t a = (uintptr_t)e->ExceptionRecord->ExceptionInformation[1];
    for (int i = 0; i < wts_n; i++)
        if (a >= wts_lo[i] && a < wts_hi[i]) {
            HosThread *th = hos_self();
            const char *tn = th ? hos_thread_name(th) : "?";
            static ULONGLONG after = ~0ull;   /* RX_NVN_WATCH_AFTER=<seconds>: only writes after that are reported */
            if (after == ~0ull) after = GetTickCount64() + (getenv("RX_NVN_WATCH_AFTER") ? (ULONGLONG)atoi(getenv("RX_NVN_WATCH_AFTER")) * 1000 : 0);
            static int all_threads = -1;   /* RX_NVN_WATCH_ALL=1: the Resource Memory thread's writes too */
            if (all_threads < 0) all_threads = env_on("RX_NVN_WATCH_ALL");
            if ((all_threads || strcmp(tn, "Resource Memory")) && GetTickCount64() >= after &&
                InterlockedIncrement(&wts_reports) <= wts_max_reports()) {   /* (not the allocation's zero fill) */
                Ctx *gc = hos_ctx();
                HMODULE exe = GetModuleHandleA(NULL);
                const uintptr_t rip = (uintptr_t)e->ExceptionRecord->ExceptionAddress;
                HMODULE pm = NULL;
                char mp[MAX_PATH] = "?";
                if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       (LPCSTR)rip, &pm))
                    GetModuleFileNameA(pm, mp, MAX_PATH);
                const char *mb = strrchr(mp, '\\');
                hos_log("nvn: write to a watched guest range at guest %#llx by %s (%s+%#llx, rip %#llx, guest lr %#llx)",
                        (unsigned long long)(a - (uintptr_t)GP(0)), tn, mb ? mb + 1 : mp,
                        (unsigned long long)(rip - (uintptr_t)(pm ? pm : exe)), (unsigned long long)rip,
                        (unsigned long long)(gc ? gc->x[30] : 0));
                {   /* (round103) a write inside a DLL (memcpy) hides the lifted caller: scan the faulting stack's
                       words that point into the exe, as exe+offsets (longshot-game.map names the lifted function) */
                    const uintptr_t sp = (uintptr_t)e->ContextRecord->Rsp;
                    const uintptr_t lo = (uintptr_t)exe, hi = lo + 0x30000000;
                    char sb[640];
                    int n = 0;
                    for (int k = 0; k < 96 && sp && n < (int)sizeof sb - 24; k++) {
                        MEMORY_BASIC_INFORMATION mi;
                        if (VirtualQuery((void *)(sp + k * 8), &mi, sizeof mi) != sizeof mi || mi.State != MEM_COMMIT ||
                            (mi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
                            break;
                        const uintptr_t v = *(const uintptr_t *)(sp + k * 8);
                        if (v >= lo && v < hi) n += snprintf(sb + n, sizeof sb - n, " exe+%#llx", (unsigned long long)(v - lo));
                    }
                    if (n) hos_log("nvn: watched write host stack:%s", sb);
                }
                {   /* (round104) the faulting context's registers and, where readable, the bytes at rdx/rsi (a memcpy's
                       source buffer: the record the game copies into the watched page) */
                    const CONTEXT *hc = e->ContextRecord;
                    hos_log("nvn: watched write regs: rax %#llx rbx %#llx rcx %#llx rdx %#llx rsi %#llx rdi %#llx rbp %#llx r8 %#llx r9 %#llx r10 %#llx r11 %#llx",
                            (unsigned long long)hc->Rax, (unsigned long long)hc->Rbx, (unsigned long long)hc->Rcx,
                            (unsigned long long)hc->Rdx, (unsigned long long)hc->Rsi, (unsigned long long)hc->Rdi,
                            (unsigned long long)hc->Rbp, (unsigned long long)hc->R8, (unsigned long long)hc->R9,
                            (unsigned long long)hc->R10, (unsigned long long)hc->R11);
                    if (gc)
                        hos_log("nvn: watched write guest ctx: x0 %#llx x1 %#llx x2 %#llx x3 %#llx x19 %#llx x20 %#llx x21 %#llx x22 %#llx",
                                (unsigned long long)gc->x[0], (unsigned long long)gc->x[1], (unsigned long long)gc->x[2],
                                (unsigned long long)gc->x[3], (unsigned long long)gc->x[19], (unsigned long long)gc->x[20],
                                (unsigned long long)gc->x[21], (unsigned long long)gc->x[22]);
                    const uintptr_t cands[2] = {(uintptr_t)hc->Rdx & ~(uintptr_t)15, (uintptr_t)hc->Rsi & ~(uintptr_t)15};
                    for (int ci = 0; ci < 2; ci++) {
                        const uintptr_t p = cands[ci];
                        if (p < 0x10000) continue;
                        MEMORY_BASIC_INFORMATION mi;
                        if (VirtualQuery((void *)p, &mi, sizeof mi) != sizeof mi || mi.State != MEM_COMMIT ||
                            (mi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) || !(mi.Protect & 0xEE))
                            continue;
                        const size_t room = (uintptr_t)mi.BaseAddress + mi.RegionSize - p;
                        if (room < 64) continue;
                        char hb[600];
                        int hn = 0;
                        for (int off = 0; off < 0x100 && off < (int)room && hn < (int)sizeof hb - 40; off += 16) {
                            const uint8_t *q = (const uint8_t *)(p + off);
                            hn += snprintf(hb + hn, sizeof hb - hn,
                                           "%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x",
                                           q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10], q[11],
                                           q[12], q[13], q[14], q[15]);
                        }
                        hos_log("nvn: watched write %s %#llx: %s", ci ? "rsi bytes" : "rdx bytes", (unsigned long long)p, hb);
                        {   /* (round104) memcpy's source buffer (a host pointer in guest memory): watch its page too, so
                               the same run shows who fills the record the game copies into the watched VB page */
                            const uint64_t guest = (uint64_t)p - (uint64_t)(uintptr_t)GP(0);
                            if (guest >= 0x10000 && guest < (1ull << 39) && wts_n < 16) {
                                int seen = 0;
                                for (int k = 0; k < wts_n; k++) seen |= wts_lo[k] == (p & ~(uintptr_t)4095);
                                if (!seen) {
                                    hos_log("nvn: watching the memcpy source page at guest %#llx (from the watched write)",
                                            (unsigned long long)(guest & ~0xfffull));
                                    hos_watch_guest_writes((const uint8_t *)p, 16);
                                }
                            }
                        }
                    }
                }
                hos_backtrace();
            }
            DWORD old;
            VirtualProtect((void *)(a & ~(uintptr_t)4095), 4096, PAGE_READWRITE, &old);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    return EXCEPTION_CONTINUE_SEARCH;
}
static DWORD WINAPI wts_rearm(void *p) {   /* (every 2 ms: the pages a write made writable are watched again) */
    (void)p;
    for (int k = 0; k < 300000 && wts_reports < wts_max_reports(); k++) {
        Sleep(2);
        for (int i = 0; i < wts_n; i++) {
            DWORD old;
            VirtualProtect((void *)wts_lo[i], wts_hi[i] - wts_lo[i], PAGE_READONLY, &old);
        }
    }
    return 0;
}
/* (also for other debugging hooks: nn_image_debug.c) the pages of [data, data + size) watched as above */
void hos_watch_guest_writes(const uint8_t *data, uint64_t size) {
    const uintptr_t lo = (uintptr_t)data & ~(uintptr_t)4095, hi = ((uintptr_t)data + size + 4095) & ~(uintptr_t)4095;
    for (int i = 0; i < wts_n; i++) if (wts_lo[i] == lo) return;
    if (wts_n >= 16) return;
    static int handler;
    if (!handler++) {
        AddVectoredExceptionHandler(1, wts_handler);
        CreateThread(NULL, 0, wts_rearm, NULL, 0, NULL);
    }
    wts_lo[wts_n] = lo, wts_hi[wts_n] = hi, wts_n++;
    DWORD old;
    VirtualProtect((void *)lo, hi - lo, PAGE_READONLY, &old);
    hos_log("nvn: watching writes to guest %#llx..%#llx", (unsigned long long)(lo - (uintptr_t)GP(0)),
            (unsigned long long)(hi - (uintptr_t)GP(0)));
}
static void watch_texels_source(const nvn_tex *t, const uint8_t *data, uint64_t size) {
    static int on = -1;
    static unsigned want_w, want_h;   /* RX_NVN_WATCH_TEXELS_SRC=<width>x<height>: only uploads into textures that size */
    if (on < 0) on = getenv("RX_NVN_WATCH_TEXELS_SRC") && sscanf(getenv("RX_NVN_WATCH_TEXELS_SRC"), "%ux%u", &want_w, &want_h) == 2;
    if (!on || t->d.width != want_w || t->d.height != want_h || size < 4096 || wts_n >= 16) return;
    const uintptr_t lo = ((uintptr_t)data + 4095) & ~(uintptr_t)4095, hi = ((uintptr_t)data + size) & ~(uintptr_t)4095;
    if (hi <= lo) return;
    for (int i = 0; i < wts_n; i++) if (wts_lo[i] == lo) return;
    static int handler;
    if (!handler++) {
        AddVectoredExceptionHandler(1, wts_handler);
        CreateThread(NULL, 0, wts_rearm, NULL, 0, NULL);
    }
    wts_lo[wts_n] = lo, wts_hi[wts_n] = hi, wts_n++;
    DWORD old;
    VirtualProtect((void *)lo, hi - lo, PAGE_READONLY, &old);
    hos_log("nvn: watching WriteTexels source guest %#llx..%#llx", (unsigned long long)(lo - (uintptr_t)GP(0)),
            (unsigned long long)(hi - (uintptr_t)GP(0)));
}
/* (longshot) the bytes of the game's buffer that ReadTexels / WriteTexels touch at row and image strides (as
   texture_read_texels walks it: depth images of height rows of wb bytes); 0 when that overflows */
static uint64_t texels_extent(uint64_t wb, uint64_t hb, uint64_t depth, uint64_t row, uint64_t img) {
    uint64_t a = 0, b = 0, n = 0;
    if (!wb || !hb) return 1;
    if (__builtin_mul_overflow(depth - 1, img, &a) || __builtin_mul_overflow(hb - 1, row, &b) ||
        __builtin_add_overflow(a, b, &n) || __builtin_add_overflow(n, wb, &n))
        return 0;
    return n;
}
static void texels(Ctx *c, int write, int strided) {
    const nvn_tex *t = CTX(PN(0, sizeof(nvn_tex)));
    const nvn_view *v = CVW(PN(1, sizeof(nvn_view)));
    const NVNcopyRegion *r = (const NVNcopyRegion *)PN(2, sizeof(NVNcopyRegion));
    int bw, bh;
    const int bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    const uint64_t wb = (uint64_t)((r->width > 0 ? r->width : 0) + bw - 1) / bw * (uint64_t)(bpb > 0 ? bpb : 0);
    const uint64_t hb = (uint64_t)((r->height > 0 ? r->height : 0) + bh - 1) / bh;
    uint64_t row = strided ? U64(4) : 0, img = strided ? U64(5) : 0;
    if (!row) row = wb;
    if (!img) img = row * hb;
    /* (longshot) the strides are the game's 64-bit values: the whole span they reach must lie in guest memory, not only
       the buffer's first byte (the renderer reads or writes texels at data + k * img + y * row) */
    const uint64_t extent = texels_extent(wb, hb, r->depth > 1 ? (uint64_t)r->depth : 1, row, img);
    if (!extent) die("%sTexels of %#llx rows of %#llx, %#llx apart", write ? "Write" : "Read", (unsigned long long)hb,
                     (unsigned long long)wb, (unsigned long long)row);
    uint8_t *data = (uint8_t *)PN(3, extent);
    const unsigned level = v && v->set_levels ? v->base_level : 0, layer0 = v && v->set_layers ? v->min_layer : 0;
    if (v && v->set_format && v->format != t->d.format) die("%sTexels through a format view", write ? "Write" : "Read");
    static int texels_log = -1;
    if (texels_log < 0) texels_log = env_on("RX_NVN_TEXELS_LOG");
    if (texels_log) {   /* (debugging: who, from where, and how much of the data is not zero) */
        size_t nz = 0;
        for (uint64_t i = 0; data && i < extent && i < (64u << 20); i++) nz += data[i] != 0;
        uint64_t chain[6] = {c->x[30]}, fp = c->x[29];
        for (int k = 1; k < 6 && fp && fp < 0x8000000000ull && !(fp & 7); k++) chain[k] = G64(fp + 8), fp = G64(fp);
        hos_log("nvn: %sTexels data %#llx (%zu nonzero) from %llx < %llx < %llx < %llx < %llx < %llx",
                write ? "Write" : "Read", (unsigned long long)(P(3) ? (uint8_t *)P(3) - (uint8_t *)GP(0) : 0), nz,
                (unsigned long long)chain[0], (unsigned long long)chain[1], (unsigned long long)chain[2],
                (unsigned long long)chain[3], (unsigned long long)chain[4], (unsigned long long)chain[5]);
    }
#ifdef TRACY_ENABLE
    HT_ZONE(tz, "nvn texels");
    HT_ZONE_TEXTF(tz, "%s", write ? "write" : "read");
#endif
    if (write) rx_nvn_write_texels(t, level, layer0, r, data, row, img), watch_texels_source(t, data, img);
    else {
        /* (the texels land in a buffer of the game's choosing, which may be memory the GPU reads later, a pool it
           uploads from: marked written after the copy, as any host write of guest memory the renderer may hold) */
        rx_nvn_read_texels(t, level, layer0, r, data, row, img);
        if (data) HOS_WRITTEN(data, (size_t)extent);
    }
}
NV(nvnTextureReadTexels) { texels(c, 0, 0); }
NV(nvnTextureReadTexelsStrided) { texels(c, 0, 1); }
NV(nvnTextureWriteTexels) { texels(c, 1, 0); }
NV(nvnTextureWriteTexelsStrided) { texels(c, 1, 1); }
NV(nvnTextureFlushTexels) {}
NV(nvnTextureInvalidateTexels) {}

/* ---- samplers ---- */
#define SB(x) (&((nvn_samp_builder *)(x))->p)
#define CSB(x) (&((const nvn_samp_builder *)(x))->p)
#define CSP(x) (&((const nvn_samp *)(x))->p)
NV(nvnSamplerBuilderSetDefaults) {
    nvn_samp_builder *b = (nvn_samp_builder *)P(0);
    void *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->p.minf = NVN_MIN_FILTER_NEAREST_MIPMAP_LINEAR;
    b->p.magf = NVN_MAG_FILTER_LINEAR;
    b->p.ws = b->p.wt = b->p.wr = NVN_WRAP_MODE_REPEAT;
    b->p.cmp_func = NVN_COMPARE_FUNC_LESS;
    b->p.lod_min = -1000.f, b->p.lod_max = 1000.f, b->p.aniso = 1.f;
}
NV(nvnSamplerBuilderSetDevice) { ((nvn_samp_builder *)P(0))->dev = P(1); }
NV(nvnSamplerBuilderSetMinMagFilter) { SB(P(0))->minf = (uint8_t)U32(1); SB(P(0))->magf = (uint8_t)U32(2); }
NV(nvnSamplerBuilderSetWrapMode) { nvn_samp_par *p = SB(P(0)); p->ws = (uint8_t)U32(1), p->wt = (uint8_t)U32(2), p->wr = (uint8_t)U32(3); }
NV(nvnSamplerBuilderSetLodClamp) { SB(P(0))->lod_min = F(0); SB(P(0))->lod_max = F(1); }
NV(nvnSamplerBuilderSetLodBias) { SB(P(0))->lod_bias = F(0); }
NV(nvnSamplerBuilderSetCompare) { SB(P(0))->cmp_mode = (uint8_t)U32(1); SB(P(0))->cmp_func = (uint8_t)U32(2); }
NV(nvnSamplerBuilderSetBorderColor) { memcpy(SB(P(0))->border, PN(1, 16), 16); }
NV(nvnSamplerBuilderSetBorderColori) { const int32_t *v = (const int32_t *)P(1); for (int i = 0; i < 4; i++) SB(P(0))->border[i] = (float)v[i]; }
NV(nvnSamplerBuilderSetBorderColorui) { const uint32_t *v = (const uint32_t *)P(1); for (int i = 0; i < 4; i++) SB(P(0))->border[i] = (float)v[i]; }
NV(nvnSamplerBuilderSetMaxAnisotropy) { SB(P(0))->aniso = F(0); }
NV(nvnSamplerBuilderSetLodSnap) { SB(P(0))->lod_snap = F(0); }
NV(nvnSamplerBuilderSetReductionFilter) {
    if (U32(1) > 2) die("sampler reduction %u", U32(1));
    SB(P(0))->reduction = (uint8_t)U32(1);
}
NV(nvnSamplerBuilderGetMinMagFilter) { *(int *)P(1) = CSB(P(0))->minf; *(int *)P(2) = CSB(P(0))->magf; }
NV(nvnSamplerBuilderGetWrapMode) { const nvn_samp_par *p = CSB(P(0)); *(int *)P(1) = p->ws; *(int *)P(2) = p->wt; *(int *)P(3) = p->wr; }
NV(nvnSamplerBuilderGetReductionFilter) { RET(CSB(P(0))->reduction); }
NV(nvnSamplerInitialize) {
    nvn_samp *o = (nvn_samp *)P(0);
    o->magic = NVN_MAGIC('S', 'M', 'P', 0);
    o->p = *CSB(P(1));
    RET(1);
}
NV(nvnSamplerFinalize) { ((nvn_samp *)P(0))->magic = 0; }
NV(nvnSamplerSetDebugLabel) {}
NV(nvnSamplerGetMinMagFilter) { *(int *)P(1) = CSP(P(0))->minf; *(int *)P(2) = CSP(P(0))->magf; }
NV(nvnSamplerGetWrapMode) { const nvn_samp_par *p = CSP(P(0)); *(int *)P(1) = p->ws; *(int *)P(2) = p->wt; *(int *)P(3) = p->wr; }
NV(nvnSamplerGetLodClamp) { *(float *)P(1) = CSP(P(0))->lod_min; *(float *)P(2) = CSP(P(0))->lod_max; }
NV(nvnSamplerGetLodBias) { retf(c, CSP(P(0))->lod_bias); }
NV(nvnSamplerGetCompare) { *(int *)P(1) = CSP(P(0))->cmp_mode; *(int *)P(2) = CSP(P(0))->cmp_func; }
NV(nvnSamplerGetBorderColor) { memcpy(PN(1, 16), CSP(P(0))->border, 16); }
NV(nvnSamplerGetMaxAnisotropy) { retf(c, CSP(P(0))->aniso); }
NV(nvnSamplerGetReductionFilter) { RET(CSP(P(0))->reduction); }
NV(nvnSamplerGetDebugID) { RET(U64(0)); }

/* ---- programs: the stages' code addresses and control sections (translated by the replay) ---- */
NV(nvnProgramInitialize) {
    memset(P(0), 0, sizeof(nvn_prog));
    ((nvn_prog *)P(0))->magic = NVN_MAGIC('P', 'R', 'O', 'G');
    RET(1);
}
NV(nvnProgramFinalize) {
    rx_nvn_program_released((const nvn_prog *)P(0));
    ((nvn_prog *)P(0))->magic = 0;
}
/* HOS_SHADER_DUMP=<dir> (mkw-recomp, debugging): each stage's code (from its GPU address, up to 64 KiB while mapped)
   and control section (0x800 bytes) as <code address>.code / .ctl, for offline inspection */
static void dump_stage(uint64_t code, uint64_t ctl) {
    static const char *dir = (const char *)-1;
    if (dir == (const char *)-1) dir = getenv("HOS_SHADER_DUMP");
    if (!dir || !code || !ctl) return;
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s/%010llx.code", dir, (unsigned long long)code);
    if (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) return;
    CreateDirectoryA(dir, NULL);
    uint64_t n = 0;
    MEMORY_BASIC_INFORMATION mbi;
    while (n < 0x10000 && VirtualQuery(GP(code + n), &mbi, sizeof mbi) && mbi.State == MEM_COMMIT) n += 0x1000;
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(GP(code), 1, (size_t)n, f); fclose(f); }
    snprintf(path, sizeof path, "%s/%010llx.ctl", dir, (unsigned long long)code);
    f = fopen(path, "wb");
    if (f) { fwrite(GP(ctl), 1, 0x800, f); fclose(f); }
}
static int set_shaders(nvn_prog *o, int n, const uint8_t *sd, int stride) {
    if (n < 0 || n > 6) return 0;
    rx_nvn_program_released(o);
    o->nstage = (uint32_t)n;
    for (int i = 0; i < n; i++) {   /* {data (GPU address), control (guest pointer)[, reserved]} */
        memcpy(&o->sd[i].data, sd + stride * i, 8);
        memcpy(&o->sd[i].control, sd + stride * i + 8, 8);
        dump_stage(o->sd[i].data, o->sd[i].control);
        if (stride == 0x18) {
            uint64_t reserved;
            memcpy(&reserved, sd + stride * i + 16, 8);
            if (reserved) hos_log("nvn: ProgramSetShadersExt: stage %d field %#llx", i, (unsigned long long)reserved);
        }
    }
    o->serial = new_serial();
    rx_nvn_program_created(o);   /* (the stages are in memory now: the back end loads what it kept ready for them) */
    return 1;
}
NV(nvnProgramSetShaders) { RET(set_shaders((nvn_prog *)P(0), I(1), (const uint8_t *)P(2), 16)); }
/* NVNshaderDataExt: {data, control, reserved}, 0x18 bytes (seen in TOTK's calls; reserved 0) */
NV(nvnProgramSetShadersExt) { RET(set_shaders((nvn_prog *)P(0), I(1), (const uint8_t *)P(2), 0x18)); }
NV(nvnProgramSetDebugLabel) {}

/* ---- sync, events ---- */
NV(nvnSyncInitialize) { nvn_sync *s = (nvn_sync *)P(0); s->magic = NVN_MAGIC('S', 'Y', 'N', 'C'); s->fenced = 0; s->fence = 0; RET(1); }
NV(nvnSyncFinalize) { ((nvn_sync *)P(0))->magic = 0; }
NV(nvnSyncSetDebugLabel) {}
/* a fence: everything submitted to the queue so far is done */
/* HOS_NVN_SYNC_LOG=1 or the live "!synclog" (debugging): fences, sync waits and event reads, with the caller */
volatile int hos_nvn_sync_log_on;   /* (also the live input file's "!synclog": nn_hid.c) */
static int sync_log(void) {   /* (the first 30000 calls; HOS_NVN_SYNC_LOG=<n>: from the n-th present on, 400 calls) */
    static int v = -1;
    static long long from;
    static volatile LONG n;
    extern volatile LONG64 hos_present_count;   /* display.c */
    if (v < 0) v = getenv("HOS_NVN_SYNC_LOG") != NULL, from = v ? atoll(getenv("HOS_NVN_SYNC_LOG")) : 0;
    if (v && from > 1) return hos_present_count >= from && InterlockedIncrement(&n) <= 400;
    return (v || hos_nvn_sync_log_on) && InterlockedIncrement(&n) <= 30000;
}
/* Submitted command buffers are held until the queue is flushed (nvnQueueFlush, a present, a finish or a wait on a
   fence): NVN starts a submission's work only then, and the game writes what it reads in between. Handed to the replay
   at the submit, a frame's draws read some of their constants before the game had written them: MKW's terrain tiles
   flashed as walls for a frame, we thought; measured, holding made them far more frequent (61 vs 0-9 in a 60 s drive):
   MKW writes some of a frame's data in place right after its submit, as the console's GPU has read it by then. Off by
   default; HOS_NVN_HOLD=1: held. */
typedef struct { int n; uint64_t h[64]; } held_submit;
static held_submit held[256];
static volatile LONG nheld;
static CRITICAL_SECTION held_cs;
static int held_ready, hold_on = -1;
static void held_init(void) {
    if (!held_ready) { InitializeCriticalSection(&held_cs); held_ready = 1; }
    if (hold_on < 0) hold_on = env_on("HOS_NVN_HOLD");   /* (off: see below) */
}
static void held_flush(void) {
    held_init();
    if (!nheld) return;
#ifdef TRACY_ENABLE
    HT_SCOPE("nvn held_flush");
#endif
    EnterCriticalSection(&held_cs);
    for (LONG i = 0; i < nheld; i++) rx_nvn_submit(held[i].h, held[i].n);
    nheld = 0;
    LeaveCriticalSection(&held_cs);
}
static uint64_t held_count(void) { return (uint64_t)nheld; }

NV(nvnQueueFenceSync) {
    held_init();
    nvn_sync *s = (nvn_sync *)P(1); s->fenced = 1;
    /* (longshot) the queue's own work: with nothing held, its last submission (a wait for it no longer waits for another
       queue's work stopped at an event wait) */
    s->fence = held_count() ? rx_nvn_fence() + held_count() : rx_nvn_fence_q((uint64_t)(uintptr_t)P(0));
    if (sync_log()) hos_log("nvn: FenceSync %p -> %llu (lr %#llx)", (void *)s, (unsigned long long)s->fence, (unsigned long long)c->x[30]);
}
/* (the GPU waits the game makes: count and time by kind, logged every 5 s) */
static volatile LONG64 wait_ns[3], wait_n[3];   /* sync waits that blocked, sync polls that timed out, queue finishes */
static void wait_note(int kind, int64_t t0) {
    InterlockedAdd64(&wait_ns[kind], hos_now_ns() - t0);
    InterlockedIncrement64(&wait_n[kind]);
    static volatile LONG64 last;
    const int64_t now = hos_now_ns(), l = last;
    if (now - l >= 5000000000LL && InterlockedCompareExchange64(&last, now, l) == l && l) {
        hos_log("nvn: GPU waits in 5 s: %lld sync waits (%.0f ms), %lld polls timed out (%.0f ms), %lld queue finishes (%.0f ms)",
                (long long)InterlockedExchange64(&wait_n[0], 0), InterlockedExchange64(&wait_ns[0], 0) / 1e6,
                (long long)InterlockedExchange64(&wait_n[1], 0), InterlockedExchange64(&wait_ns[1], 0) / 1e6,
                (long long)InterlockedExchange64(&wait_n[2], 0), InterlockedExchange64(&wait_ns[2], 0) / 1e6);
    } else if (!l) {
        InterlockedCompareExchange64(&last, now, 0);
    }
}
/* never fenced: times out, as on the console; fenced: released once the GPU reached the fence */
NV(nvnSyncWait) {
    const nvn_sync *s = (const nvn_sync *)P(0);
    if (sync_log()) hos_log("nvn: SyncWait %p fence %llu timeout %llu (lr %#llx); latest %llu, done %llu", (void *)s,
                            (unsigned long long)s->fence, (unsigned long long)U64(1), (unsigned long long)c->x[30],
                            (unsigned long long)rx_nvn_fence(), (unsigned long long)rx_nvn_replayed());
    if (!s->fenced) { RET(NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED); return; }
    if (s->fenced == 1 && s->fence > rx_nvn_fence()) held_flush();   /* (a wait flushes what it waits for) */
    if (rx_nvn_wait(s->fence, 0)) { RET(NVN_SYNC_WAIT_RESULT_ALREADY_SIGNALED); return; }
    static int block = -1;   /* HOS_NVN_SYNC_BLOCK=1 (experiment): a poll waits for the GPU */
    if (block < 0) block = env_on("HOS_NVN_SYNC_BLOCK");
#ifdef TRACY_ENABLE
    HT_WAIT(tz, "nvnSyncWait");
    HT_ZONE_TEXTF(tz, "fence %llu, timeout %.3f ms, lr %#llx", (unsigned long long)s->fence, U64(1) / 1e6,
                  (unsigned long long)c->x[30]);
#endif
    const int away = hos_vcore_away();
    const int64_t t0 = hos_now_ns();
    const int ok = rx_nvn_wait(s->fence, block ? ~0ull >> 1 : U64(1));
    wait_note(ok ? 0 : 1, t0);
    if (away) hos_vcore_back();
    RET(ok ? NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED : NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED);
}
NV(nvnEventBuilderSetDefaults) { memset(P(0), 0, sizeof(nvn_event_builder)); }
NV(nvnEventBuilderSetStorage) { nvn_event_builder *b = (nvn_event_builder *)P(0); b->pool = (const nvn_pool *)P(1); b->off = (int64_t)U64(2); }
NV(nvnEventInitialize) {
    const nvn_event_builder *b = (const nvn_event_builder *)P(1);
    if (!b->pool) { RET(0); return; }
    nvn_event *e = (nvn_event *)P(0);
    e->magic = NVN_MAGIC('E', 'V', 'N', 'T');
    e->gpu = POOL(b->pool)->gpu + (uint64_t)b->off;
    RET(1);
}
NV(nvnEventFinalize) { ((nvn_event *)P(0))->magic = 0; }
/* (longshot) the game's present reads its frame's event here (present.eventPoll, present.eventPollLoop: the sites' handler
   below), every other caller as the GPU wrote it */
NV(nvnEventGetValue) {
    uint32_t v = 0; nvn_gpu_read(((const nvn_event *)P(0))->gpu, &v, 4); RET(v);
    if (sync_log()) hos_log("nvn: EventGetValue %p = %u (lr %#llx)", P(0), v, (unsigned long long)c->x[30]);
}
/* (longshot) Whether the game's present poll is answered 1 at once (1), read from the GPU (0), or not known yet (-1): the
   switch HOS_PRESENT_NOWAIT when set (env, any value but an off one), else the renderer's answer for its render thread
   (option: LsRendererStatus.render_thread, -1 while no renderer has answered). */
int nvn_present_nowait(const char *env, int option) {
    if (env) return !env_value_off(env);
    return option < 0 ? -1 : option != 0;
}
/* (longshot) present.eventPoll and present.eventPollLoop (replace of the game's present's two `blr x8` to nvnEventGetValue,
   x0 the frame's event): with the render thread, the poll sees its frame's event signalled at once (HOS_PRESENT_NOWAIT=1
   too). The event is signalled by the GPU at the end of the frame's work, so the poll held the game until the replay it
   had just handed over was recorded and run (20 of a 37 ms frame asleep here). Answered at once, the presenting thread
   goes on to its present, where the render thread holds it while the present before is not replayed
   (RX_VK_PRESENTS_AHEAD), and holds the present itself until the main thread's signal for the frame (rx_release_due);
   the replay reads memory as submitted. Whether the render thread runs is the renderer's to say, once
   (LsRendererStatus.render_thread: vk_replay.cpp async_on), so the Insert menu's Threaded rendering turns it on as RX_VK_ASYNC=1
   does. Kept once the renderer has answered; HOS_PRESENT_NOWAIT=0 with the render thread (a test): polled. Otherwise
   the call is made as the game made it. */
int hos_site_present_event_poll(Ctx *A64_NOESC c) {
    static int nowait = -1;
    int now = nowait;
    if (now < 0) {
        const char *e = getenv("HOS_PRESENT_NOWAIT");
        const LsRendererStatus *rx_status(void);   /* (rx_backend.c: the renderer's status, NULL with none) */
        const LsRendererStatus *st = e ? NULL : rx_status();
        now = nvn_present_nowait(e, e ? 0 : st ? (st->render_thread & 1) : -1);
        if (now >= 0) nowait = now;
    }
    if (now > 0) {
        RET(1);
        return 0;
    }
    hos_game_icall(c, c->x[8]);
    return 0;
}
/* (longshot) frame.limiterWait (replace of the game's frame limiter's `blr x8` to nvnSyncWait, once a frame, x0 the frame before's
   sync): with the Skip Upscaler Wait row on (HOS_FRAME_SKIP_TAIL) that frame counts as done once the GPU has finished it up
   to its gameplay upscale; the renderer says where that does not hold, the row off included (gpu/vk/vk_replay.cpp
   skip_tail_wait: -1), and then the call is made as the game made it. */
int hos_site_frame_limiter_wait(Ctx *A64_NOESC c) {
    hos_audio_device_poke(c);   /* (longshot: the game's own output-device check, once a second, see nn_audio.c) */
    const nvn_sync *s = c->x[0] ? (const nvn_sync *)P(0) : NULL;
    if (s && s->fenced) {
        if (s->fenced == 1 && s->fence > rx_nvn_fence()) held_flush();   /* (as nvnSyncWait: a wait flushes what it waits for) */
        if (!rx_nvn_wait(s->fence, 0)) {
            const int r0 = rx_nvn_skip_tail_wait(s->fence, 0);
            if (r0 == 1) { RET(NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED); return 0; }
            if (r0 == 0) {
                const int away = hos_vcore_away();
                const int64_t t0 = hos_now_ns();
                const int r = rx_nvn_skip_tail_wait(s->fence, U64(1));
                if (away) hos_vcore_back();
                if (r >= 0) {
                    wait_note(r ? 0 : 1, t0);
                    RET(r ? NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED : NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED);
                    return 0;
                }
                /* (the wait as before after a part of it spent: the game's call gets what is left of its timeout, an
                   endless one, as the frame limiter's, stays endless) */
                const uint64_t t = U64(1), spent = (uint64_t)(hos_now_ns() - t0);
                if (t != UINT64_MAX) c->x[1] = t > spent ? t - spent : 0;
            }
        }
    }
    hos_game_icall(c, c->x[8]);
    return 0;
}
NV(nvnEventSignal) {
    const nvn_event *e = (const nvn_event *)P(0);
    {   /* (the CPU's signals, 40 then every 5000: what the GPU's waits above wait for) */
        static volatile LONG n;
        const LONG k = InterlockedIncrement(&n);
        if (k <= 40 || k % 5000 == 0)
            hos_log("nvn: EventSignal (CPU) #%ld: event %#llx mode %u value %u (lr %#llx)", (long)k,
                    (unsigned long long)(e ? e->gpu : 0), U32(1), U32(2), (unsigned long long)c->x[30]);
    }
    uint32_t v = 0;
    if (U32(1) == NVN_EVENT_SIGNAL_MODE_ADD) nvn_gpu_read(e->gpu, &v, 4);
    v = U32(1) == NVN_EVENT_SIGNAL_MODE_ADD ? v + U32(2) : U32(2);
    nvn_gpu_write(e->gpu, &v, 4);
    rx_nvn_event_signal(e->gpu, v);
}

/* ---- queue ---- */
#define QB(p) ((nvn_queue_builder *)(p))
NV(nvnQueueBuilderSetDefaults) {
    nvn_queue_builder *b = QB(P(0));
    void *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->cmd_sz = 65536, b->comp_sz = 262144, b->ctl_sz = 16384, b->flush = 4096;   /* the device's defaults */
}
NV(nvnQueueBuilderSetDevice) { QB(P(0))->dev = P(1); }
NV(nvnQueueBuilderSetFlags) { QB(P(0))->flags = U32(1); }
NV(nvnQueueBuilderSetCommandMemorySize) { QB(P(0))->cmd_sz = U64(1); }
NV(nvnQueueBuilderSetComputeMemorySize) { QB(P(0))->comp_sz = U64(1); }
NV(nvnQueueBuilderSetControlMemorySize) { QB(P(0))->ctl_sz = U64(1); }
NV(nvnQueueBuilderSetCommandFlushThreshold) { QB(P(0))->flush = U64(1); }
/* the game allocates this much (we do not use it): the three blocks, rounded to 4 KiB */
NV(nvnQueueBuilderGetQueueMemorySize) { const nvn_queue_builder *b = QB(P(0)); RET((b->cmd_sz + b->comp_sz + b->ctl_sz + 4095) & ~4095ull); }
NV(nvnQueueBuilderSetQueueMemory) { QB(P(0))->mem = U64(1); QB(P(0))->mem_sz = U64(2); }
NV(nvnQueueInitialize) { nvn_queue *q = (nvn_queue *)P(0); q->magic = NVN_MAGIC('Q', 'U', 'E', 'U'); q->submits = 0; RET(1); }
NV(nvnQueueFinalize) { ((nvn_queue *)P(0))->magic = 0; }
NV(nvnQueueGetError) { if (P(1)) memset(P(1), 0, sizeof(NVNqueueErrorInfo)); RET(NVN_QUEUE_GET_ERROR_RESULT_GPU_NO_ERROR); }
NV(nvnQueueFlush) { held_flush(); }
NV(nvnQueueFinish) {
#ifdef TRACY_ENABLE
    HT_WAIT(tz, "nvnQueueFinish");
    HT_ZONE_TEXTF(tz, "lr %#llx", (unsigned long long)c->x[30]);
#endif
    held_flush();
    const int away = hos_vcore_away();
    const int64_t t0 = hos_now_ns();
    rx_nvn_finish();
    wait_note(2, t0);
    if (away) hos_vcore_back();
}
NV(nvnQueueSetDebugLabel) {}

/* ---- command buffers ---- */
#define CB(p) ((nvn_cmd *)(p))
#define OP_RESERVE 24

/* Recording copies and command buffer segments come from power-of-two free lists and go back to them. Through the
   process heap (~13k copies a frame, segments freed at Finalize and made again), the frees decommitted pages that the
   next allocations faulted in again: NtFreeVirtualMemory ~0.6% of the recording thread (ModuleSystemWorker1), more in
   page faults. A class keeps at most POOL_KEEP bytes; the rest goes back to the heap. NVN_NO_POOL=1: the heap. */
#define POOL_MIN 6       /* 64 bytes */
#define POOL_MAX 26      /* 64 MiB: bigger blocks use the heap */
#define POOL_KEEP (64ull << 20)
static SRWLOCK pool_lock = SRWLOCK_INIT;
static void *pool_head[POOL_MAX + 1];
static uint64_t pool_bytes[POOL_MAX + 1];
static int pool_off(void) {
    static int off = -1;
    if (off < 0) off = env_on("NVN_NO_POOL");
    return off;
}
static unsigned pool_class(size_t n) {
    unsigned c = POOL_MIN;
    while (c <= POOL_MAX && ((size_t)1 << c) < n) c++;
    return c;
}
/* a block of at least n bytes; *cls its class (POOL_MAX + 1: from the heap, n bytes) */
static void *pool_get(size_t n, unsigned *cls, const char *what) {   /* (never NULL: hos_xmalloc) */
    const unsigned c = pool_off() ? POOL_MAX + 1 : pool_class(n);
    *cls = c;
    if (c > POOL_MAX) return hos_xmalloc(n, what);
    AcquireSRWLockExclusive(&pool_lock);
    void *b = pool_head[c];
    if (b) {
        pool_head[c] = *(void **)b;
        pool_bytes[c] -= (uint64_t)1 << c;
    }
    ReleaseSRWLockExclusive(&pool_lock);
    return b ? b : hos_xmalloc((size_t)1 << c, what);
}
static void pool_put(void *b, unsigned cls) {
    if (!b) return;
    if (cls > POOL_MAX) {
        free(b);
        return;
    }
    AcquireSRWLockExclusive(&pool_lock);
    const int keep = pool_bytes[cls] + ((uint64_t)1 << cls) <= POOL_KEEP;
    if (keep) {
        *(void **)b = pool_head[cls];
        pool_head[cls] = b;
        pool_bytes[cls] += (uint64_t)1 << cls;
    }
    ReleaseSRWLockExclusive(&pool_lock);
    if (!keep) free(b);
}

/* (longshot) A command buffer's recording buffer lives in host memory, and its pointers in this table, not in the
   object (guest memory). The object holds its slot's number; a slot names the object it belongs to, so a slot number
   that is not the object's own is not used: the object gets a new slot, as an object never initialized does. Slots are
   in chunks that are never freed, so a lookup needs no lock (a command buffer records on one thread at a time). */
typedef struct { uint64_t owner; uint8_t *seg, *cur, *end; } cmd_rec;
#define CMD_CHUNK_BITS 10
#define CMD_CHUNKS 4096u                     /* (4M command buffers at once) */
static cmd_rec *volatile cmd_chunks[CMD_CHUNKS];
static SRWLOCK cmd_lock = SRWLOCK_INIT;
static uint32_t cmd_next = 1, *cmd_free;     /* (slot 0: none) */
static size_t ncmd_free, cap_cmd_free;
static cmd_rec *cmd_slot(uint32_t s) {
    if (!s || (s >> CMD_CHUNK_BITS) >= CMD_CHUNKS) return NULL;
    cmd_rec *k = cmd_chunks[s >> CMD_CHUNK_BITS];
    return k ? &k[s & ((1u << CMD_CHUNK_BITS) - 1)] : NULL;
}
static cmd_rec *cmd_adopt(nvn_cmd *o) {
    const uint64_t me = h2g(o);
    AcquireSRWLockExclusive(&cmd_lock);
    const uint32_t s = ncmd_free ? cmd_free[--ncmd_free] : cmd_next++;
    if ((s >> CMD_CHUNK_BITS) >= CMD_CHUNKS) die("too many command buffers");
    if (!cmd_chunks[s >> CMD_CHUNK_BITS]) {
        cmd_rec *k = (cmd_rec *)hos_xcalloc((size_t)1 << CMD_CHUNK_BITS, sizeof *k, "native NVN: command buffer table");
        cmd_chunks[s >> CMD_CHUNK_BITS] = k;
    }
    cmd_rec *r = cmd_slot(s);
    memset(r, 0, sizeof *r);
    r->owner = me;
    ReleaseSRWLockExclusive(&cmd_lock);
    o->slot = s;
    return r;
}
static cmd_rec *cmd_host(nvn_cmd *o) {
    cmd_rec *r = cmd_slot(o->slot);
    if (r && r->owner == h2g(o)) return r;
    static volatile LONG told;
    if (o->slot && InterlockedIncrement(&told) <= 4)
        hos_log("nvn: command buffer %#llx names slot %u, which is not its own: a new one", (unsigned long long)h2g(o), o->slot);
    return cmd_adopt(o);
}
static volatile LONG64 seg_bytes, seg_count;   /* (the command buffers' segments, for the recordings' log line) */
static void cmd_release(nvn_cmd *o) {   /* the object's slot and recording buffer back */
    cmd_rec *r = cmd_slot(o->slot);
    if (!r || r->owner != h2g(o)) {
        o->slot = 0;
        return;
    }
    if (r->seg) {
        InterlockedAdd64(&seg_bytes, -(LONG64)(r->end - r->seg));
        InterlockedDecrement64(&seg_count);
        pool_put(r->seg, pool_off() ? POOL_MAX + 1 : pool_class((size_t)(r->end - r->seg)));
    }
    AcquireSRWLockExclusive(&cmd_lock);
    memset(r, 0, sizeof *r);
    if (ncmd_free == cap_cmd_free) {
        cap_cmd_free = cap_cmd_free ? cap_cmd_free * 2 : 256;
        cmd_free = (uint32_t *)hos_xrealloc(cmd_free, cap_cmd_free * sizeof *cmd_free, "native NVN: command buffer table");
    }
    cmd_free[ncmd_free++] = o->slot;
    ReleaseSRWLockExclusive(&cmd_lock);
    o->slot = 0;
}
NV(nvnCommandBufferInitialize) {
    nvn_cmd *o = CB(P(0));
    cmd_release(o);   /* (initialized again without Finalize: its recording buffer back) */
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('C', 'M', 'D', 'B');
    o->inline_cur = ~0ull;
    o->inline_end = 0;
    cmd_adopt(o);
    RET(1);
}
NV(nvnCommandBufferFinalize) {
    nvn_cmd *o = CB(P(0));
    cmd_release(o);
    o->magic = 0;
}
NV(nvnCommandBufferSetMemoryCallback) { CB(P(0))->cb = U64(1); }
NV(nvnCommandBufferSetMemoryCallbackData) { CB(P(0))->cb_data = U64(1); }
NV(nvnCommandBufferGetMemoryCallback) { RET(CB(P(0))->cb); }
NV(nvnCommandBufferGetMemoryCallbackData) { RET(CB(P(0))->cb_data); }
NV(nvnCommandBufferSetCommandMemoryCallbackEnabled) {}
NV(nvnCommandBufferSetControlMemoryCallbackEnabled) {}
NV(nvnCommandBufferSetDebugLabel) {}

static void put_hdr(uint8_t *p, uint32_t op, uint32_t size) { nvn_op_hdr h = {op, size}; memcpy(p, &h, sizeof h); }
static void cmd_reserve_rec(cmd_rec *o, size_t need) {
    if (o->seg && need + OP_RESERVE <= (size_t)(o->end - o->cur)) return;
    const size_t used = o->seg ? (size_t)(o->cur - o->seg) : 0;
    size_t cap = o->seg ? (size_t)(o->end - o->seg) : 0;
    if (!cap) cap = 64 << 10;
    while (used + need + OP_RESERVE > cap) cap *= 2;
    unsigned cls;
    uint8_t *b = (uint8_t *)pool_get(cap, &cls, "native NVN: recording buffer");
    if (o->seg) {
        memcpy(b, o->seg, used);
        InterlockedAdd64(&seg_bytes, -(LONG64)(o->end - o->seg));
        pool_put(o->seg, pool_off() ? POOL_MAX + 1 : pool_class((size_t)(o->end - o->seg)));
    } else {
        InterlockedIncrement64(&seg_count);
    }
    InterlockedAdd64(&seg_bytes, (LONG64)cap);
    o->seg = b, o->cur = b + used, o->end = b + cap;
}
static uint8_t *cmd_alloc(nvn_cmd *o, uint32_t size) {
    size = (size + 7) & ~7u;
    cmd_rec *r = cmd_host(o);
    cmd_reserve_rec(r, size);
    uint8_t *p = r->cur;
    r->cur += size;
    o->cmd_used += size;
    o->hw_used += size;
    o->last_rec = size;
    put_hdr(p, 0, size);
    return p;
}
/* the game sums GetCommandMemoryUsed over recordings to size its resource heaps: report the real encoding's size where
   it is known (Maxwell methods of a real recording, from the reference) instead of our record's */
static void hw_fix(nvn_cmd *o, uint64_t bytes) { o->hw_used += bytes; o->hw_used -= o->last_rec; o->last_rec = bytes; }

NV(nvnCommandBufferAddCommandMemory) {
    nvn_cmd *o = CB(P(0));
    o->game_size = U64(3);
    o->cmd_used = o->hw_used = 0;
}

/* Recordings: a handle is a host copy of the finished recording. Games reuse command memory for later recordings while
   still calling earlier handles, so the copy lives until the control memory it was made in is added again (the console
   driver's handle is a descriptor in that control memory). (The reference also drops copies whose control memory was
   reused for other data or unmapped, by a mark written there; not done here yet: long sessions can keep more copies.) */
/* live copies by the 64 KiB block of their control memory position: AddControlMemory releases a range's copies without
   looking at the others (a scan of every copy at each call was ~4% of TOTK's frame threads: ~22000 live copies). By
   4 KiB page a 2 MiB range walked ~500 buckets under the exclusive lock the recording threads also take
   (totk-pc-recomp dc69797: 1.4.3 field walk 72-77 -> 78-80 fps with 64 KiB blocks). HOS_NVN_REC_SHIFT=12 (system/host-settings:nvn_rec_shift): by page. */
typedef struct rec_node { uint64_t ctl; uint8_t *copy; struct rec_node *next; int marked; } rec_node;
#define REC_BUCKETS 65536u
static rec_node **rec_buckets;
static size_t ncopies;
static size_t npins;   /* (tex_copy: the texture copies, logged with the recordings) */
static unsigned rec_shift = 16;   /* (set when the buckets are made) */
static unsigned rec_bucket(uint64_t ctl) { return (unsigned)(((ctl >> rec_shift) * 0x9E3779B97F4A7C15ull) >> 48) & (REC_BUCKETS - 1); }
static SRWLOCK copy_lock = SRWLOCK_INIT;
static volatile LONG64 copy_bytes;
#define COPY_MAGIC 0x59504f43444d43ull   /* "CMDCOPY" */
typedef struct { uint64_t magic, bytes, cls; } copy_prefix;   /* (cls: its pool class) */
/* released copies wait until the replay passed every submit made before their release (the replay runs behind) */
typedef struct { copy_prefix *p; uint64_t after; } dead_copy;
static dead_copy *dead;
static size_t ndead, cap_dead;
/* (longshot) The live handles, a host set (open addressing, copy_lock held): a handle the game passes back is a host
   address, so it is used only when it is in the set, never on what the memory at that address holds. */
static uint64_t *live_handles;
static size_t live_cap, nlive;
/* (longshot) The set as check_handle reads it without copy_lock (live_handle_seen): the table and its size, published together
   at each growth. A table is never freed, since a reader may still be in an older one; growth doubles it, so the old ones take
   at most as much again. The slots are written with atomic stores, so a reader sees each slot whole */
typedef struct { uint64_t *slots; size_t cap; } live_table;
static live_table *live_pub;
static size_t live_at(uint64_t h, size_t cap) { return (size_t)((h * 0x9E3779B97F4A7C15ull) >> 24) & (cap - 1); }
static void live_handle_add(uint64_t h) {   /* (copy_lock held exclusively) */
    if ((nlive + 1) * 2 > live_cap) {
        const size_t cap = live_cap ? live_cap * 2 : 65536;
        uint64_t *t = (uint64_t *)hos_xcalloc(cap, sizeof *t, "native NVN: recording handle set");
        live_table *pub = (live_table *)hos_xmalloc(sizeof *pub, "native NVN: recording handle set");
        for (size_t i = 0; i < live_cap; i++) {
            if (!live_handles[i]) continue;
            size_t k = live_at(live_handles[i], cap);
            while (t[k]) k = (k + 1) & (cap - 1);
            t[k] = live_handles[i];
        }
        live_handles = t, live_cap = cap;   /* (the old table stays: live_pub) */
        pub->slots = t, pub->cap = cap;
        __atomic_store_n(&live_pub, pub, __ATOMIC_RELEASE);
    }
    size_t k = live_at(h, live_cap);
    while (live_handles[k] && live_handles[k] != h) k = (k + 1) & (live_cap - 1);
    if (!live_handles[k]) __atomic_store_n(&live_handles[k], h, __ATOMIC_RELEASE), nlive++;
}
/* Whether h is in the set, without copy_lock: a hit is a handle EndRecording added (the game got it from that call, so its
   store is seen), a miss is not final. A removal running beside the probe can move an entry back past it (live_handle_remove's
   backward shift), so check_handle asks a miss again under the lock. The probe ends at an empty slot or after the whole table */
static int live_handle_seen(uint64_t h) {
    const live_table *t = __atomic_load_n(&live_pub, __ATOMIC_ACQUIRE);
    if (!h || !t) return 0;
    for (size_t k = live_at(h, t->cap), n = 0; n < t->cap; k = (k + 1) & (t->cap - 1), n++) {
        const uint64_t v = __atomic_load_n(&t->slots[k], __ATOMIC_ACQUIRE);
        if (v == h) return 1;
        if (!v) return 0;
    }
    return 0;
}
static int live_handle_has(uint64_t h) {   /* (copy_lock held) */
    if (!h || !live_cap) return 0;
    for (size_t k = live_at(h, live_cap); live_handles[k]; k = (k + 1) & (live_cap - 1))
        if (live_handles[k] == h) return 1;
    return 0;
}
static void live_handle_remove(uint64_t h) {   /* (copy_lock held exclusively; backward shift, no tombstones) */
    if (!h || !live_cap) return;
    size_t k = live_at(h, live_cap);
    while (live_handles[k] && live_handles[k] != h) k = (k + 1) & (live_cap - 1);
    if (!live_handles[k]) return;
    __atomic_store_n(&live_handles[k], 0, __ATOMIC_RELEASE), nlive--;
    for (size_t j = (k + 1) & (live_cap - 1); live_handles[j]; j = (j + 1) & (live_cap - 1)) {
        const size_t want = live_at(live_handles[j], live_cap);
        /* (move it into the hole when its probe run starts at or before the hole: into the hole first, then out of its slot, so a
           reader without the lock sees it twice for a moment rather than not at all where it stops) */
        if (((j - want) & (live_cap - 1)) >= ((j - k) & (live_cap - 1))) {
            __atomic_store_n(&live_handles[k], live_handles[j], __ATOMIC_RELEASE);
            __atomic_store_n(&live_handles[j], 0, __ATOMIC_RELEASE);
            k = j;
        }
    }
}
/* (longshot) The least `after` of the dead copies (UINT64_MAX: none): every AddControlMemory went through all of them under the
   exclusive lock, though none could go before the replay passed that one */
static uint64_t dead_first = UINT64_MAX;
static void free_dead_copies(void) {   /* (copy_lock held) */
    const uint64_t done = rx_nvn_replayed();
    if (done < dead_first) return;
    uint64_t first = UINT64_MAX;
    for (size_t i = 0; i < ndead;) {
        if (dead[i].after <= done) {
            InterlockedAdd64(&copy_bytes, -(LONG64)dead[i].p->bytes);
            pool_put(dead[i].p, (unsigned)dead[i].p->cls);
            dead[i] = dead[--ndead];
        } else {
            if (dead[i].after < first) first = dead[i].after;
            i++;
        }
    }
    dead_first = first;
}
static void dead_copy_add(copy_prefix *p, uint64_t after) {   /* (copy_lock held) */
    if (ndead == cap_dead) {
        cap_dead = cap_dead ? cap_dead * 2 : 1024;
        dead = (dead_copy *)hos_xrealloc(dead, cap_dead * sizeof *dead, "native NVN: recording copies let go");
    }
    dead[ndead].p = p;
    dead[ndead].after = after;
    ndead++;
    if (after < dead_first) dead_first = after;
}
static void release_copies(uint64_t lo, uint64_t hi) {
    if (hi <= lo || !rec_buckets) return;
    const uint64_t after = rx_nvn_pushed() + held_count();   /* (held submits name them too) */
    AcquireSRWLockExclusive(&copy_lock);
    free_dead_copies();
    /* (a range over 4 GiB: every bucket once instead of every block) */
    const uint64_t pages = ((hi - 1) >> rec_shift) - (lo >> rec_shift) + 1;
    const uint64_t steps = pages > REC_BUCKETS ? REC_BUCKETS : pages;
    for (uint64_t k = 0; k < steps; k++) {
        const unsigned b = pages > REC_BUCKETS ? (unsigned)k : rec_bucket(((lo >> rec_shift) + k) << rec_shift);
        for (rec_node **pn = &rec_buckets[b]; *pn;) {
            rec_node *n = *pn;
            if (n->ctl < lo || n->ctl >= hi) {
                pn = &n->next;
                continue;
            }
            copy_prefix *p = (copy_prefix *)n->copy - 1;
            p->magic = 0;   /* (no submit names it any more) */
            live_handle_remove((uint64_t)(uintptr_t)n->copy);
            dead_copy_add(p, after);
            *pn = n->next;
            free(n);
            ncopies--;
        }
    }
    ReleaseSRWLockExclusive(&copy_lock);
}
/* Copies whose control memory the game reused for other data: the console driver's handle is a descriptor written in
   the 64 bytes of control memory a recording takes; a mark written there in its place (the copy's address, and a magic)
   that the game has overwritten means it reused that memory, and the handle is dead on the console too. Copies whose
   control memory was never added again (MKW frees and reallocates its control memory) were kept for good otherwise:
   ~40 per 1000 recordings, ~100,000 after 20 minutes. Swept every 25,000 recordings. HOS_NVN_NO_SWEEP=1: not. */
#define COPY_MARK 0x4b52414d59504f43ull   /* "COPYMARK" */
/* (longshot) A slice of the buckets at a time: SWEEP_SLICE of them every SWEEP_EVERY recordings, every bucket once in
   REC_BUCKETS / SWEEP_SLICE * SWEEP_EVERY (~25,000) recordings, as the whole sweep every 25,000 was. That one read every live
   copy's mark (~68,000 in the Market, scattered in guest memory) with copy_lock held exclusively, and every thread recording
   or calling a recording waited behind it */
#define SWEEP_EVERY 1024u
#define SWEEP_SLICE 2688u   /* (65536 / 2688 * 1024: every bucket once in ~25,000 recordings) */
static size_t sweep_overwritten_copies(void) {   /* (copy_lock held) */
    static int off = -1;
    if (off < 0) off = env_on("HOS_NVN_NO_SWEEP");
    if (off || !rec_buckets) return 0;
    free_dead_copies();
    const uint64_t after = rx_nvn_pushed() + held_count();
    size_t swept = 0;
    static unsigned next_slice;   /* (the next slice's first bucket) */
    const unsigned from = next_slice;
    next_slice = (next_slice + SWEEP_SLICE) % REC_BUCKETS;
    for (unsigned s = 0; s < SWEEP_SLICE; s++) {
        const unsigned b = (from + s) % REC_BUCKETS;
        for (rec_node **pn = &rec_buckets[b]; *pn;) {
            rec_node *n = *pn;
            uint64_t mark[2];
            if (!n->marked) {
                pn = &n->next;
                continue;
            }
            void *at = hos_guest_range(n->ctl, sizeof mark);
            if (!at) {
                pn = &n->next;
                continue;
            }
            memcpy(mark, at, sizeof mark);
            if (mark[0] == COPY_MARK && mark[1] == (uint64_t)(uintptr_t)n->copy) {
                pn = &n->next;
                continue;
            }
            copy_prefix *pre = (copy_prefix *)n->copy - 1;
            pre->magic = 0;
            live_handle_remove((uint64_t)(uintptr_t)n->copy);
            dead_copy_add(pre, after);
            *pn = n->next;
            free(n);
            ncopies--;
            swept++;
        }
    }
    static int logged;
    if (!swept || logged == 12) return 0;
    logged++;
    return swept;
}
NV(nvnCommandBufferAddControlMemory) {
    nvn_cmd *o = CB(P(0));
    release_copies(U64(1), U64(1) + U64(2));
    o->ctl = U64(1);
    o->ctl_size = U64(2);
    o->ctl_used = 0;
}
NV(nvnCommandBufferGetControlMemorySize) { RET(CB(P(0))->ctl_size); }
NV(nvnCommandBufferGetControlMemoryUsed) { const nvn_cmd *o = CB(P(0)); RET(o->ctl_used < o->ctl_size ? o->ctl_used : o->ctl_size); }
NV(nvnCommandBufferGetControlMemoryFree) { const nvn_cmd *o = CB(P(0)); RET(o->ctl_size - (o->ctl_used < o->ctl_size ? o->ctl_used : o->ctl_size)); }
NV(nvnCommandBufferGetCommandMemorySize) { RET(CB(P(0))->game_size); }
NV(nvnCommandBufferGetCommandMemoryUsed) { const nvn_cmd *o = CB(P(0)); RET(o->hw_used < o->game_size ? o->hw_used : o->game_size); }
NV(nvnCommandBufferGetCommandMemoryFree) { const nvn_cmd *o = CB(P(0)); RET(o->game_size - (o->hw_used < o->game_size ? o->hw_used : o->game_size)); }

NV(nvnCommandBufferBeginRecording) {
    nvn_cmd *o = CB(P(0));
    if (o->recording) hos_log("nvn: BeginRecording while recording");
    o->recording = 1;
    cmd_rec *r = cmd_host(o);
    r->cur = r->seg;
    o->rec_start = o->cmd_used;
    uint8_t *p = cmd_alloc(o, 8);
    put_hdr(p, NOP_BEGIN, 8);
    o->hw_used -= 8;   /* BEGIN / END have no hardware equivalent */
    o->hw_start = o->hw_used;
}
/* the recording, BEGIN to END, is contiguous in the command buffer's segment: one copy of it */
static uint8_t *flatten(const uint8_t *p, size_t n) {
    unsigned cls;
    uint8_t *out = (uint8_t *)pool_get(sizeof(copy_prefix) + n, &cls, "native NVN: recording copy");
    memcpy(out + sizeof(copy_prefix), p, n);
    copy_prefix *pre = (copy_prefix *)out;
    pre->cls = cls;
    pre->magic = COPY_MAGIC;
    pre->bytes = sizeof(copy_prefix) + n;
    InterlockedAdd64(&copy_bytes, (LONG64)pre->bytes);
    return out + sizeof(copy_prefix);
}
/* (the watches below) the guest's call chain, by frame pointers: "lr < caller < ..." */
static void guest_chain(Ctx *c, char *b, size_t cap) {
    uint64_t lr = c->x[30], fp = c->x[29];
    int n = snprintf(b, cap, "%llx", (unsigned long long)lr);
    for (int k = 1; k < 12 && fp && fp < 0x8000000000ull && !(fp & 7) && n < (int)cap; k++)
        n += snprintf(b + n, cap - n, " < %llx", (unsigned long long)G64(fp + 8)), fp = G64(fp);
}
/* (HOS_NVN_WATCH_DRAW: watch_draw below) */
static void *watch_draw_cmd;
static uint64_t watch_handles[16];
static int nwatch_handles;
static void watch_handle_called(Ctx *c, uint64_t h, const char *how) {
    static volatile LONG logged;
    for (int i = 0; i < nwatch_handles; i++) {
        if (watch_handles[i] != h || InterlockedIncrement(&logged) > 60) continue;
        char b[400];
        guest_chain(c, b, sizeof b);
        hos_log("nvn: watched recording %llx %s at %.3f s from %s", (unsigned long long)h, how, hos_now_ns() * 1e-9, b);
    }
}
NV(nvnCommandBufferEndRecording) {
#ifdef TRACY_ENABLE
    HT_ZONE(tz, "nvnCommandBufferEndRecording");   /* (the recorded commands' copy) */
    HT_ZONE_TEXTF(tz, "lr %#llx", (unsigned long long)c->x[30]);
#endif
    nvn_cmd *o = CB(P(0));
    uint8_t *p = cmd_alloc(o, 8);
    put_hdr(p, NOP_END, 8);
    o->hw_used -= 8;
    o->recording = 0;
    const cmd_rec *r = cmd_host(o);
    uint8_t *copy = flatten(r->seg, (size_t)(r->cur - r->seg));
    /* the copy is tied to the control memory position the console driver's descriptor would take */
    const uint64_t at = o->ctl + (o->ctl_used < o->ctl_size ? o->ctl_used : 0);
    o->ctl_used += 64;
    rec_node *n = (rec_node *)malloc(sizeof *n);
    n->ctl = o->ctl ? at : ~0ull;
    n->copy = copy;
    n->marked = 0;
    if (o->ctl && o->ctl_used <= o->ctl_size) {   /* (the mark in the descriptor's place: see sweep_overwritten_copies) */
        const uint64_t mark[2] = {COPY_MARK, (uint64_t)(uintptr_t)copy};
        memcpy(gw(at, sizeof mark), mark, sizeof mark);
        n->marked = 1;
    }
    AcquireSRWLockExclusive(&copy_lock);
    if (!rec_buckets) {
        const int shift = HOS_SETTING_START(nvn_rec_shift, 0);   /* (system/host-settings, HOS_NVN_REC_SHIFT's; 0 Auto: 16) */
        if (shift >= 12 && shift <= 24) rec_shift = (unsigned)shift;
        rec_buckets = (rec_node **)calloc(REC_BUCKETS, sizeof *rec_buckets);
    }
    const unsigned b = rec_bucket(n->ctl);
    n->next = rec_buckets[b];
    rec_buckets[b] = n;
    ncopies++;
    live_handle_add((uint64_t)(uintptr_t)copy);
    static uint64_t made;
    const uint64_t recording = ++made;
    const size_t swept = recording % SWEEP_EVERY == 0 ? sweep_overwritten_copies() : 0;
    const int report = recording % 50000 == 0;
    const size_t live_copies = (report || swept) ? ncopies : 0;
    ReleaseSRWLockExclusive(&copy_lock);
    if (report || swept) {
        /* stderr can block for hundreds of milliseconds. Other recorders and guests pinned to
           this thread's virtual core must be able to run while the line is being written. */
        const int away = hos_vcore_away();
        if (swept)
            hos_log_at(HOS_LOG_DEBUG, "nvn: %zu copies of recordings whose control memory was reused let go (%zu live)", swept, live_copies);
        if (report)
            hos_log("nvn: %llu recordings made, %zu live copies (%.1f MB), %zu texture copies; %lld command buffers' segments "
                    "(%.1f MB)", (unsigned long long)recording, live_copies, __atomic_load_n(&copy_bytes, __ATOMIC_RELAXED) / 1048576.0,
                    __atomic_load_n(&npins, __ATOMIC_RELAXED), (long long)__atomic_load_n(&seg_count, __ATOMIC_RELAXED),
                    __atomic_load_n(&seg_bytes, __ATOMIC_RELAXED) / 1048576.0);
        if (away) hos_vcore_back();
    }
    if (watch_draw_cmd && watch_draw_cmd == (void *)o && nwatch_handles < 16) {
        watch_handles[nwatch_handles++] = (uint64_t)(uintptr_t)copy;
        watch_draw_cmd = NULL;
        hos_log("nvn: watched draw's recording is %llx", (unsigned long long)(uintptr_t)copy);
    }
    RET((uint64_t)(uintptr_t)copy);
}
NV(nvnCommandBufferIsRecording) { RET(CB(P(0))->recording != 0); }
/* (longshot) Without copy_lock first: every CallCommands handle took it shared, and while a recording thread held it or waited
   for it (EndRecording, AddControlMemory) the callers slept on it, about 5% of the time of the job workers on the frame's path in
   the Market (RTX 3090, 7900X, Linux: the SRW lock is a pthread rwlock). A miss is asked again under the lock, as before. A hit
   beside a removal of the same handle (the game calling a recording whose control memory it is adding again) reads the copy's
   magic, which the removal cleared first; the copy itself is freed only once the replay passes the submits made before it */
static void check_handle(uint64_t h) {
    int live = live_handle_seen(h);
    if (!live) {
        AcquireSRWLockShared(&copy_lock);
        live = live_handle_has(h);
        ReleaseSRWLockShared(&copy_lock);
    }
    if (!live || ((const copy_prefix *)(uintptr_t)h - 1)->magic != COPY_MAGIC)
        die("command handle %#llx is not a live recording", (unsigned long long)h);
}
/* a called recording is copied into the caller at the call (it is complete now; the game may retire it before the
   caller is submitted) */
static void inline_recording(nvn_cmd *o, uint64_t h) {
    check_handle(h);
    const copy_prefix *pre = (const copy_prefix *)(uintptr_t)h - 1;
    const size_t total = (size_t)pre->bytes - sizeof *pre;   /* BEGIN, the records, END: the records in one copy */
    if (total <= 16) return;
    const size_t n = total - 16;
    cmd_rec *r = cmd_host(o);
    cmd_reserve_rec(r, n);
    memcpy(r->cur, (const uint8_t *)(uintptr_t)h + 8, n);
    r->cur += n;
    o->cmd_used += n;
    o->hw_used += n;
    o->last_rec = 0;
}
NV(nvnCommandBufferCallCommands) {
    const uint64_t *h = (const uint64_t *)PN(2, 8ull * (uint32_t)I(1));
    for (int i = 0; i < I(1); i++) {
        if (nwatch_handles) watch_handle_called(c, h[i], "called");
        inline_recording(CB(P(0)), h[i]);
    }
}
NV(nvnCommandBufferCopyCommands) {
    const uint64_t *h = (const uint64_t *)PN(2, 8ull * (uint32_t)I(1));
    for (int i = 0; i < I(1); i++) {
        if (nwatch_handles) watch_handle_called(c, h[i], "copied");
        inline_recording(CB(P(0)), h[i]);
    }
}

/* records: payload after the header, zeroed */
static void *rec(nvn_cmd *o, uint32_t op, size_t payload) {
    const uint32_t sz = (uint32_t)((8 + payload + 7) & ~(size_t)7);
    uint8_t *p = cmd_alloc(o, sz);
    put_hdr(p, op, sz);
    memset(p + 8, 0, sz - 8);
    return p + 8;
}
#define REC(o, OP, T) ((T *)rec((o), (OP), sizeof(T)))
#define RECN(o, OP, T, ARR, N) ((T *)rec((o), (OP), offsetof(T, ARR) + sizeof(((T *)0)->ARR[0]) * (size_t)(N)))

NV(nvnCommandBufferSignalEvent) {
    {   /* (the GPU's signals as recorded, 40 then every 5000) */
        static volatile LONG n;
        const LONG k = InterlockedIncrement(&n);
        if (k <= 40 || k % 5000 == 0)
            hos_log("nvn: CommandBufferSignalEvent #%ld: event %#llx mode %u value %u (lr %#llx)", (long)k,
                    (unsigned long long)((const nvn_event *)P(1))->gpu, U32(2), U32(5), (unsigned long long)c->x[30]);
    }
    nvn_p_signal *s = REC(CB(P(0)), NOP_SIGNAL_EVENT, nvn_p_signal);
    s->gpu = ((const nvn_event *)P(1))->gpu;
    s->mode = U32(2);
    s->value = U32(5);
}
/* recorded: the Vulkan back end replays the game's queues on one, and a command buffer that waits for another queue's
   event goes on once that queue's work has signalled it (vk_replay.cpp, submit_job). MK World's worker queue and its
   presentation queue pass stages back and forth this way several times a frame. (Logged, 40 calls then every 5000) */
NV(nvnCommandBufferWaitEvent) {
    static volatile LONG n;
    const LONG k = InterlockedIncrement(&n);
    const nvn_event *e = (const nvn_event *)P(1);
    if (k <= 40 || k % 5000 == 0) {
        uint32_t now = 0;
        if (e) nvn_gpu_read(e->gpu, &now, 4);
        hos_log("nvn: CommandBufferWaitEvent #%ld: event %#llx mode %u value %u (now %u) (lr %#llx)", (long)k,
                (unsigned long long)(e ? e->gpu : 0), U32(2), U32(3), now, (unsigned long long)c->x[30]);
    }
    if (!e) return;
    nvn_p_wait_event *w = REC(CB(P(0)), NOP_WAIT_EVENT, nvn_p_wait_event);
    w->gpu = e->gpu, w->mode = U32(2), w->value = U32(3);
}
NV(nvnCommandBufferWaitSync) {
    static volatile LONG n;
    const LONG k = InterlockedIncrement(&n);
    if (k <= 40 || k % 5000 == 0) hos_log("nvn: CommandBufferWaitSync #%ld (lr %#llx)", (long)k, (unsigned long long)c->x[30]);
}
/* (longshot) nvnCommandBufferPushComputeConstants(cmdbuf, int ?, offset, size, const void* data): compute push
   constants, which NVN2 compute programs read from their driver bank (c0) after the workgroup counts. The game pushes a
   colour matrix (0x40 bytes) for the shader that turns its movie's NV12 planes into RGBA. Copied at record time, as
   UpdateUniformBuffer; the replay keeps them in the compute state (vk_bank.cpp serves them). */
NV(nvnCommandBufferPushComputeConstants) {
    const uint64_t off = U64(2), n = U32(3);
    if (!P(4) || !n || n > 0x400 || off > 0x400) return;
    nvn_cmd *o = CB(P(0));
    const uint32_t sz = (uint32_t)(8 + sizeof(nvn_p_push_const) + n);
    uint8_t *p = cmd_alloc(o, sz);
    put_hdr(p, NOP_PUSH_CONST, (sz + 7) & ~7u);
    nvn_p_push_const u = {(uint32_t)off, (uint32_t)n};
    memcpy(p + 8, &u, sizeof u);
    memcpy(p + 8 + sizeof u, PN(4, n), n);
}
/* (longshot) nvnQueueWaitSync(queue, sync): the queue's later work waits on the GPU for the sync's fence. Every
   NVN queue replays in one stream in submit order, so a fence submitted before this already came first; a sync not
   fenced yet (a wait on a fence another queue submits later) cannot be honored that way and is logged. */
NV(nvnQueueWaitSync) {
    const nvn_sync *s = (const nvn_sync *)P(1);
    static volatile LONG n;
    if (s && !s->fenced && InterlockedIncrement(&n) <= 8)
        hos_log("nvn: QueueWaitSync on a sync not fenced yet (%p, lr %#llx): not waited for", (void *)s,
                (unsigned long long)c->x[30]);
}
NV(nvnCommandBufferResetCounter) { REC(CB(P(0)), NOP_RESET_COUNTER, nvn_p_counter)->type = U32(1); }
/* HOS_COND_RECORD (a test, default 0: conditions read at replay). 1: words seen holding 1 read at record, 2: every condition, 3 and 4:
   and reports written at record. All of them gave a wrong picture here: most conditions read reports earlier in the same stream
   and gate single lights, so an early read leaves the scene white or throws white blobs over it. */
#define COND_FLAGS 4096
static uint64_t cond_flags[COND_FLAGS];
static int cond_on_cpu_timeline(void) {
    static int on = -1;
    if (on < 0) on = getenv("HOS_COND_RECORD") ? atoi(getenv("HOS_COND_RECORD")) : 0;   /* (2: every condition, 3: and every report at one, 4: every condition and the flags' reports) */
    return on;
}
NV(nvnCommandBufferReportCounter) {
    nvn_p_counter *r = REC(CB(P(0)), NOP_REPORT_COUNTER, nvn_p_counter);
    r->type = U32(1);
    {   /* (which counters the game reads: the first report of each type, with its caller) */
        static volatile LONG seen[64];
        if (U32(1) < 64 && !InterlockedExchange(&seen[U32(1)], 1))
            hos_log("nvn: the game reports counter type %u (lr %#llx)", U32(1), (unsigned long long)c->x[30]);
    }
    r->addr = U64(2);
    if (cond_on_cpu_timeline() && cond_on_cpu_timeline() != 2 && __atomic_load_n(&cond_flags[(r->addr >> 4) & (COND_FLAGS - 1)], __ATOMIC_RELAXED) == r->addr) {
        const uint64_t zero = 0;   /* (a clear flag: reset now; the replay leaves this word alone) */
        nvn_gpu_write(r->addr, &zero, 8);
        r->type |= NVN_COUNTER_WRITTEN;
    }
}
/* (longshot) nvnCommandBufferClearBuffer(cmdbuf, BufferAddress dst, size_t size, uint32_t value): the game's gameplay
   clears small GPU buffers (counters, 8 bytes) with it */
NV(nvnCommandBufferClearBuffer) {
    nvn_p_clear_buf *r = REC(CB(P(0)), NOP_CLEAR_BUF, nvn_p_clear_buf);
    r->dst = U64(1), r->size = U64(2), r->value = U32(3), r->pad = 0;
}
NV(nvnCommandBufferCopyBufferToBuffer) {
    nvn_p_copy_bb *r = REC(CB(P(0)), NOP_COPY_B2B, nvn_p_copy_bb);
    r->src = U64(1), r->dst = U64(2), r->size = U64(3);
}
/* the data is copied at record time (the caller may change it afterwards); written in GPU order at replay */
NV(nvnCommandBufferUpdateUniformBuffer) {
    const uint64_t n = U64(4);
    /* (longshot) NVN's limit is 64 KiB an update; a larger size is not recorded (its record size is 32-bit) */
    if (n > 0x10000) die("UpdateUniformBuffer of %#llx bytes", (unsigned long long)n);
    nvn_cmd *o = CB(P(0));
    const uint32_t sz = (uint32_t)(8 + sizeof(nvn_p_update_ub) + n);
    uint8_t *p = cmd_alloc(o, sz);
    put_hdr(p, NOP_UPDATE_UB, (sz + 7) & ~7u);
    nvn_p_update_ub u = {U64(1) + U64(3), n};
    memcpy(p + 8, &u, sizeof u);
    memcpy(p + 8 + sizeof u, PN(5, n), n);
}

static void set_view(nvn_view *dst, uint8_t *has, uint64_t v) {
    *has = v != 0;
    if (v) memcpy(dst, gw(v, sizeof *dst), sizeof *dst);
}
static void tex_copy(const nvn_tex **dst, uint64_t t);
/* HOS_NVN_WATCH_RT=<guest hex> (debugging): who sets that render target, as guest call chains (each new one once),
   with the texture's description and view */
static void watch_rt(Ctx *c, const uint64_t *ct, const uint64_t *cv, int n) {
    static uint64_t want = ~0ull;
    if (want == ~0ull) want = getenv("HOS_NVN_WATCH_RT") ? strtoull(getenv("HOS_NVN_WATCH_RT"), NULL, 16) : 0;
    if (!want || !ct) return;
    for (int i = 0; i < n; i++) {
        if (!ct[i] || nvn_gpu_guest(((const nvn_tex *)GP(ct[i]))->gpu) != want) continue;
        char b[400];
        guest_chain(c, b, sizeof b);
        static uint64_t seen[64];
        static int nseen;
        uint64_t key = 0;
        for (const char *q = b; *q; q++) key = key * 0x100000001B3ull ^ (uint8_t)*q;
        for (int k = 0; k < nseen; k++) if (seen[k] == key) return;
        if (nseen < 64) seen[nseen++] = key;
        const nvn_tex *t = (const nvn_tex *)GP(ct[i]);
        const nvn_view *v = cv && cv[i] ? (const nvn_view *)GP(cv[i]) : NULL;
        hos_log("nvn: render target %llx (target %d format %#x %ux%ux%u levels %u; view format %d:%#x layers %d:%u+%u) "
                "set from %s", (unsigned long long)want, t->d.target, t->d.format, t->d.width, t->d.height, t->d.depth,
                t->d.levels, v ? v->set_format : -1, v ? v->format : 0, v ? v->set_layers : -1, v ? v->min_layer : 0,
                v ? v->nlayers : 0, b);
        return;
    }
}
NV(nvnCommandBufferSetRenderTargets) {
    nvn_cmd *o = CB(P(0));
    int n = I(1);
    if (n < 0 || n > 8) die("SetRenderTargets with %d targets", n);
    const uint64_t *ct = (const uint64_t *)PN(2, 8 * (size_t)n), *cv = (const uint64_t *)PN(3, 8 * (size_t)n);
    watch_rt(c, ct, cv, n);
    nvn_p_set_rt *r = REC(o, NOP_SET_RT, nvn_p_set_rt);
    r->n = n;
    for (int i = 0; i < n; i++) {
        tex_copy(&r->color[i], ct ? ct[i] : 0);
        set_view(&r->cview[i], &r->has_cview[i], cv ? cv[i] : 0);
    }
    tex_copy(&r->depth, U64(4));
    set_view(&r->dview, &r->has_dview, U64(5));
}
NV(nvnCommandBufferClearColor) {
    nvn_p_clear_color *r = REC(CB(P(0)), NOP_CLEAR_COLOR, nvn_p_clear_color);
    r->index = I(1);
    memcpy(r->rgba, PN(2, 16), 16);
    r->mask = I(3);
}
NV(nvnCommandBufferClearColori) {
    nvn_p_clear_color *r = REC(CB(P(0)), NOP_CLEAR_COLOR, nvn_p_clear_color);
    r->index = I(1);
    memcpy(r->rgba, PN(2, 16), 16);
    r->mask = I(3);
}
NV(nvnCommandBufferClearDepthStencil) {
    nvn_p_clear_ds *r = REC(CB(P(0)), NOP_CLEAR_DS, nvn_p_clear_ds);
    r->depth = F(0);
    r->depth_mask = BOOL(1);
    r->stencil = I(2);
    r->stencil_mask = I(3);
}
NV(nvnCommandBufferSetViewports) {
    const int first = I(1), n = I(2);
    if (n < 0 || first < 0 || first + n > 16) die("SetViewports %d+%d", first, n);
    nvn_p_viewports *r = REC(CB(P(0)), NOP_VIEWPORTS, nvn_p_viewports);
    r->first = first, r->n = n;
    memcpy(r->v, PN(3, 16 * (size_t)n), 16 * (size_t)n);
}
NV(nvnCommandBufferSetViewport) {
    nvn_p_viewports *r = REC(CB(P(0)), NOP_VIEWPORTS, nvn_p_viewports);
    r->first = 0, r->n = 1;
    r->v[0][0] = (float)I(1), r->v[0][1] = (float)I(2), r->v[0][2] = (float)I(3), r->v[0][3] = (float)I(4);
}
NV(nvnCommandBufferSetScissor) {
    nvn_p_scissor *r = REC(CB(P(0)), NOP_SCISSOR, nvn_p_scissor);
    r->x = I(1), r->y = I(2), r->w = I(3), r->h = I(4);
}
/* one scissor and depth range are replayed (index 0); differing others are reported */
NV(nvnCommandBufferSetScissors) {
    const int first = I(1), n = I(2);
    const int *v = (const int *)P(3);
    for (int i = 1; i < n; i++)
        if (memcmp(v + 4 * i, v, 16)) { static int once; if (!once++) hos_log("nvn: SetScissors: scissor %d differs (index 0 used)", first + i); }
    if (first == 0 && n > 0) {
        nvn_p_scissor *r = REC(CB(P(0)), NOP_SCISSOR, nvn_p_scissor);
        r->x = v[0], r->y = v[1], r->w = v[2], r->h = v[3];
    }
}
NV(nvnCommandBufferSetDepthRange) {
    nvn_p_depth_range *r = REC(CB(P(0)), NOP_DEPTH_RANGE, nvn_p_depth_range);
    r->n = F(0), r->f = F(1);
}
NV(nvnCommandBufferSetDepthRanges) {
    const int first = I(1), n = I(2);
    const float *v = (const float *)P(3);
    if (first == 0 && n > 0) {
        nvn_p_depth_range *r = REC(CB(P(0)), NOP_DEPTH_RANGE, nvn_p_depth_range);
        r->n = v[0], r->f = v[1];
    }
}
NV(nvnCommandBufferSetDepthClamp) { REC(CB(P(0)), NOP_DEPTH_CLAMP, nvn_p_flag)->value = BOOL(1) != 0; }
NV(nvnCommandBufferSetRenderEnable) { REC(CB(P(0)), NOP_RENDER_ENABLE, nvn_p_flag)->value = BOOL(1) != 0; }
/* rendering on when the two NVNcounterData.counter values at addr, addr + 16 are equal (mode 0) / differ (1). TOTK gates
   clears with it: the CPU writes counter = 1 to ask for a clear and the TIMESTAMP_TOP report after it resets it */
NV(nvnCommandBufferSetRenderEnableConditional) {
    if (I(1) != 0 && I(1) != 1) die("SetRenderEnableConditional mode %d", I(1));
    nvn_p_render_cond *r = REC(CB(P(0)), NOP_RENDER_COND, nvn_p_render_cond);
    r->mode = I(1);
    r->addr = U64(2);
    r->snapped = 0;
    r->x = r->y = 0;
    if (cond_on_cpu_timeline()) {
        uint64_t *flag = &cond_flags[(r->addr >> 4) & (COND_FLAGS - 1)];
        nvn_gpu_read(r->addr, &r->x, 8);
        nvn_gpu_read(r->addr + 16, &r->y, 8);
        if ((r->x == 1 && r->y == 0) || cond_on_cpu_timeline() == 3) __atomic_store_n(flag, r->addr, __ATOMIC_RELAXED);
        r->snapped = cond_on_cpu_timeline() >= 2 || __atomic_load_n(flag, __ATOMIC_RELAXED) == r->addr;
    }
}
NV(nvnCommandBufferSetRasterizerDiscard) { REC(CB(P(0)), NOP_RASTER_DISCARD, nvn_p_flag)->value = BOOL(1) != 0; }
NV(nvnCommandBufferBindProgram) {
    nvn_p_bind_program *r = REC(CB(P(0)), NOP_BIND_PROGRAM, nvn_p_bind_program);
    r->prog = (const nvn_prog *)P(1);
    r->stages = I(2);
}
static void bind_state(Ctx *c, int kind, size_t n) {
    nvn_p_bind_state *r = REC(CB(P(0)), NOP_BIND_STATE, nvn_p_bind_state);
    r->kind = kind;
    memcpy(r->bytes, PN(1, n), n);
}
NV(nvnCommandBufferBindBlendState) { bind_state(c, 0, sizeof(nvn_blend_st)); }
NV(nvnCommandBufferBindColorState) { bind_state(c, 1, sizeof(nvn_color_st)); }
NV(nvnCommandBufferBindChannelMaskState) { bind_state(c, 2, sizeof(nvn_chmask_st)); }
NV(nvnCommandBufferBindMultisampleState) { bind_state(c, 3, sizeof(nvn_ms_st)); }
NV(nvnCommandBufferBindPolygonState) { bind_state(c, 4, sizeof(nvn_poly_st)); }
NV(nvnCommandBufferBindDepthStencilState) { bind_state(c, 5, sizeof(nvn_ds_st)); }
NV(nvnCommandBufferBindVertexAttribState) {
    const int n = I(1);
    if (n < 0 || n > 16) die("BindVertexAttribState %d", n);
    nvn_cmd *o = CB(P(0));
    nvn_p_bind_vattr *r = RECN(o, NOP_BIND_VATTR, nvn_p_bind_vattr, st, n);
    r->first = 0, r->n = n;
    memcpy(r->st, PN(2, 4 * (size_t)n), 4 * (size_t)n);
    hw_fix(o, 68);   /* the driver writes all 16 attribute formats: 17 words */
}
NV(nvnCommandBufferBindVertexStreamState) {
    const int n = I(1);
    if (n < 0 || n > 16) die("BindVertexStreamState %d", n);
    nvn_cmd *o = CB(P(0));
    nvn_p_bind_vstream *r = RECN(o, NOP_BIND_VSTREAM, nvn_p_bind_vstream, st, n);
    r->first = 0, r->n = n;
    memcpy(r->st, PN(2, 8 * (size_t)n), 8 * (size_t)n);
    hw_fix(o, 4 * (16 + (uint64_t)n));
}
/* (longshot) a Bind*s call's guest array, n elements of elem bytes at x[i], its count checked already: all of it in the
   guest window, and guest address 0 only with no element (PN gives NULL for 0, which the watch or the record's copy
   would read). P checks an array's first byte only: one running off the window's end was read past it */
static const void *bind_span(Ctx *c, int i, int n, size_t elem) {
    if (n && !c->x[i]) die("bind of %d array elements at guest address 0", n);
    return PN(i, elem * (uint64_t)n);
}
/* (longshot) BindVertexBuffer(s)' first and count, before anything is read or recorded: first 0 to 16, the count 0 to
   16 - first, each compared alone (first + n, a sum of two of the game's ints, can overflow) */
static void vbufs_check(int first, int n) {
    if (first < 0 || first > 16 || n < 0 || n > 16 - first) die("BindVertexBuffers %d+%d", first, n);
}
static void bind_vbufs(nvn_cmd *o, int first, int n, const NVNbufferRange *rg) {
    vbufs_check(first, n);
    nvn_p_bind_vbuf *r = RECN(o, NOP_BIND_VBUF, nvn_p_bind_vbuf, r, n);
    r->first = first, r->n = n;
    if (n) memcpy(r->r, rg, sizeof *rg * (size_t)n);   /* (no range: rg may be NULL) */
    hw_fix(o, 24 * (uint64_t)n);
}
NV(nvnCommandBufferBindVertexBuffers) {   /* (first and the count, then the whole array, before a read) */
    const int first = I(1), n = I(2);
    vbufs_check(first, n);
    bind_vbufs(CB(P(0)), first, n, (const NVNbufferRange *)bind_span(c, 3, n, sizeof(NVNbufferRange)));
}
NV(nvnCommandBufferBindVertexBuffer) { NVNbufferRange r = {U64(2), U64(3)}; bind_vbufs(CB(P(0)), I(1), 1, &r); }
static void bind_buf(nvn_cmd *o, uint32_t op, int stage, int index, uint64_t addr, uint64_t size) {
    nvn_p_bind_buf *r = REC(o, op, nvn_p_bind_buf);
    r->stage = stage, r->index = index, r->addr = addr, r->size = size;
    hw_fix(o, 20);
}
NV(nvnCommandBufferBindUniformBuffer) { bind_buf(CB(P(0)), NOP_BIND_UBO, I(1), I(2), U64(3), U64(4)); }
NV(nvnCommandBufferBindStorageBuffer) { bind_buf(CB(P(0)), NOP_BIND_SSBO, I(1), I(2), U64(3), U64(4)); }
static void bind_bufs(Ctx *c, uint32_t op) {
    const NVNbufferRange *r = (const NVNbufferRange *)PN(4, I(3) > 0 ? sizeof *r * (uint64_t)I(3) : 0);
    for (int i = 0; i < I(3); i++) bind_buf(CB(P(0)), op, I(1), I(2) + i, r[i].address, r[i].size);
}
NV(nvnCommandBufferBindUniformBuffers) { bind_bufs(c, NOP_BIND_UBO); }
NV(nvnCommandBufferBindStorageBuffers) { bind_bufs(c, NOP_BIND_SSBO); }
/* deferred: the ranges are read from the game's array at submit (TOTK fills it for the frame just before) */
static void bind_bufs_deferred(Ctx *c, int ssbo) {
    const int n = I(3);
    if (n < 0 || n > 16) die("deferred bind of %d buffers", n);
    nvn_p_bind_bufs *r = RECN(CB(P(0)), NOP_BIND_BUFS, nvn_p_bind_bufs, r, n);
    r->ssbo = ssbo, r->stage = I(1), r->first = I(2), r->n = n, r->src = U64(4);
    memcpy(r->r, PN(4, sizeof(NVNbufferRange) * (size_t)n), sizeof(NVNbufferRange) * (size_t)n);
    hw_fix(CB(P(0)), 16 + 16 * (uint64_t)n);
}
NV(nvnCommandBufferBindUniformBuffersDeferred) { bind_bufs_deferred(c, 0); }
NV(nvnCommandBufferBindStorageBuffersDeferred) { bind_bufs_deferred(c, 1); }
static void bind_handles(nvn_cmd *o, uint32_t op, int stage, int first, int n, const uint64_t *h, uint64_t src,
                         uint64_t hw) {
    if (n < 0 || n > 32) die("bind of %d handles", n);
    nvn_p_bind_handles *r = RECN(o, op, nvn_p_bind_handles, h, n);
    r->stage = stage, r->first = first, r->n = n, r->src = src;
    memcpy(r->h, h, 8 * (size_t)n);
    hw_fix(o, hw ? hw : 16 + 4 * (uint64_t)n);
}
/* HOS_NVN_WATCH_TEX=<handle hex> (debugging): who binds that texture handle, as guest call chains (frame pointers),
   each new chain logged once (64 of them, then one line says new ones no longer are). Every texture bind tests
   watch_tex_want inline: ~0 until the first bind reads the switch, then the handle, or 0 when it is off (or wider than
   the 32 bits compared). The walk reads only whole frames inside the guest stack the bind's context runs on
   (hos_ctx_stack: an nn::os fiber's own, else the recording thread's, as svcQueryMemory bounds it) that are also
   mapped: a link into the heap, the image or another stack ends it. Threads recording at once: the switch is read once
   and the chains seen are looked up and added under watch_tex_lock; the lines are logged outside it */
static uint64_t watch_tex_want = ~0ull;
static SRWLOCK watch_tex_lock = SRWLOCK_INIT;
static __attribute__((noinline, cold)) void watch_tex_chains(Ctx *c, const uint64_t *h, int n);
static inline void watch_tex(Ctx *c, const uint64_t *h, int n) {
    if (__builtin_expect(__atomic_load_n(&watch_tex_want, __ATOMIC_RELAXED) != 0, 0)) watch_tex_chains(c, h, n);
}
static void watch_tex_chains(Ctx *c, const uint64_t *h, int n) {
    uint64_t want = __atomic_load_n(&watch_tex_want, __ATOMIC_RELAXED);
    if (want == ~0ull) {
        AcquireSRWLockExclusive(&watch_tex_lock);
        want = __atomic_load_n(&watch_tex_want, __ATOMIC_RELAXED);
        if (want == ~0ull) {
            const char *s = getenv("HOS_NVN_WATCH_TEX");
            want = s ? strtoull(s, NULL, 16) : 0;
            if (want > 0xFFFFFFFFull) want = 0;
            __atomic_store_n(&watch_tex_want, want, __ATOMIC_RELAXED);
        }
        ReleaseSRWLockExclusive(&watch_tex_lock);
    }
    if (!want || n < 0 || n > 32) return;   /* (a count out of range: bind_handles stops the game next) */
    for (int i = 0; i < n; i++) {
        if ((h[i] & 0xFFFFFFFFull) != want) continue;
        uint64_t chain[8] = {c->x[30]}, fp = c->x[29], stk = 0, stk_n = 0;
        hos_ctx_stack(c, &stk, &stk_n);   /* (none, with no guest thread: no frame is walked) */
        for (int k = 1; k < 8 && fp && !(fp & 7) && stk_n >= 16 && fp >= stk && fp - stk <= stk_n - 16 &&
                        hos_mem_region(fp, 16); k++) {   /* (the whole frame in the stack c runs on, and mapped) */
            const uint64_t next = G64(fp);
            chain[k] = G64(fp + 8);
            if (next <= fp) break;   /* (a caller's frame lies above: any other link ends the walk) */
            fp = next;
        }
        static uint64_t seen[64];
        static int nseen, full;
        uint64_t key = 0;
        for (int k = 0; k < 8; k++) key = key * 0x9E3779B97F4A7C15ull + chain[k];
        int say = 1;   /* (1 a new chain, 2 the first new one once the table is full, 0 nothing) */
        AcquireSRWLockExclusive(&watch_tex_lock);
        for (int k = 0; k < nseen && say; k++) if (seen[k] == key) say = 0;
        if (say && nseen < 64) seen[nseen++] = key;
        else if (say) say = full ? 0 : 2, full = 1;
        ReleaseSRWLockExclusive(&watch_tex_lock);
        if (say == 2)
            hos_log("nvn: HOS_NVN_WATCH_TEX: 64 call chains logged, new ones no longer are");
        else if (say)
            hos_log("nvn: texture %llx bound from %llx < %llx < %llx < %llx < %llx < %llx < %llx < %llx",
                    (unsigned long long)want, (unsigned long long)chain[0], (unsigned long long)chain[1],
                    (unsigned long long)chain[2], (unsigned long long)chain[3], (unsigned long long)chain[4],
                    (unsigned long long)chain[5], (unsigned long long)chain[6], (unsigned long long)chain[7]);
        return;
    }
}
/* (longshot) a Bind*s call's handle array (x3 handles at x4): the count checked first (0 to 32, what bind_handles
   records), then the array (bind_span), before the watch or the record reads a handle. A count of 0 at guest address 0
   (PN's NULL) gives none, an empty array that is not NULL: bind_handles' copy of 0 handles is never given NULL */
static const uint64_t *bind_array(Ctx *c) {
    static const uint64_t none[1];
    const int n = I(3);
    if (n < 0 || n > 32) die("bind of %d handles", n);
    const uint64_t *h = (const uint64_t *)bind_span(c, 4, n, 8);
    return h ? h : none;
}
NV(nvnCommandBufferBindTexture) { const uint64_t h = U64(3); watch_tex(c, &h, 1); bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), 1, &h, 0, 0); }
NV(nvnCommandBufferBindTextures) { const uint64_t *h = bind_array(c); watch_tex(c, h, I(3)); bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), I(3), h, 0, 0); }
NV(nvnCommandBufferBindImage) { const uint64_t h = U64(3); bind_handles(CB(P(0)), NOP_BIND_IMG, I(1), I(2), 1, &h, 0, 24); }
NV(nvnCommandBufferBindImages) { bind_handles(CB(P(0)), NOP_BIND_IMG, I(1), I(2), I(3), bind_array(c), 0, 16 + 8 * (uint64_t)I(3)); }
NV(nvnCommandBufferBindSeparateTexture) { const uint64_t h = U64(3); bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), 1, &h, 0, 24); }
NV(nvnCommandBufferBindSeparateTextures) { bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), I(3), bind_array(c), 0, 16 + 8 * (uint64_t)I(3)); }
NV(nvnCommandBufferBindSeparateSampler) { const uint64_t h = U64(3); bind_handles(CB(P(0)), NOP_BIND_SAMP, I(1), I(2), 1, &h, 0, 24); }
NV(nvnCommandBufferBindSeparateSamplers) { bind_handles(CB(P(0)), NOP_BIND_SAMP, I(1), I(2), I(3), bind_array(c), 0, 16 + 8 * (uint64_t)I(3)); }
/* NVN 55 *Deferred binds (what the inline fast paths call: always, see nvn_cmd.inline_cur): the console driver only
   records the game's handle array and reads it at submit; the game fills material tables after recording */
NV(nvnCommandBufferBindTexturesDeferred) { const uint64_t *h = bind_array(c); watch_tex(c, h, I(3)); bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), I(3), h, U64(4), 0); }
NV(nvnCommandBufferBindImagesDeferred) { bind_handles(CB(P(0)), NOP_BIND_IMG, I(1), I(2), I(3), bind_array(c), U64(4), 16 + 8 * (uint64_t)I(3)); }
NV(nvnCommandBufferBindSeparateTexturesDeferred) { bind_handles(CB(P(0)), NOP_BIND_TEX, I(1), I(2), I(3), bind_array(c), U64(4), 16 + 8 * (uint64_t)I(3)); }
NV(nvnCommandBufferBindSeparateSamplersDeferred) { bind_handles(CB(P(0)), NOP_BIND_SAMP, I(1), I(2), I(3), bind_array(c), U64(4), 16 + 8 * (uint64_t)I(3)); }
static void stencil(Ctx *c, int which) {
    nvn_p_stencil *r = REC(CB(P(0)), NOP_STENCIL, nvn_p_stencil);
    r->face = I(1), r->which = which;
    if (which == 0) r->value_mask = I(2);
    else if (which == 1) r->mask = I(2);
    else r->ref = I(2);
}
NV(nvnCommandBufferSetStencilValueMask) { stencil(c, 0); }
NV(nvnCommandBufferSetStencilMask) { stencil(c, 1); }
NV(nvnCommandBufferSetStencilRef) { stencil(c, 2); }
NV(nvnCommandBufferSetPolygonOffsetClamp) {
    nvn_p_poly_offset *r = REC(CB(P(0)), NOP_POLY_OFFSET, nvn_p_poly_offset);
    r->factor = F(0), r->units = F(1), r->clamp = F(2);
}
NV(nvnCommandBufferSetPrimitiveRestart) {
    nvn_p_restart *r = REC(CB(P(0)), NOP_PRIMITIVE_RESTART, nvn_p_restart);
    r->enable = BOOL(1), r->index = I(2);
}
NV(nvnCommandBufferDrawArrays) {
    nvn_p_draw *r = REC(CB(P(0)), NOP_DRAW, nvn_p_draw);
    r->prim = I(1), r->first = I(2), r->count = I(3), r->instances = 1;
}
NV(nvnCommandBufferDrawArraysInstanced) {
    if (I(5) <= 0) return;   /* no instances: nothing */
    nvn_p_draw *r = REC(CB(P(0)), NOP_DRAW, nvn_p_draw);
    r->prim = I(1), r->first = I(2), r->count = I(3), r->base_instance = I(4), r->instances = I(5);
}
/* HOS_NVN_WATCH_DRAW=<index count> (debugging): who records indexed draws of that size (the first 60, call chains);
   the recording that holds one is followed: each call of it is logged (the first 60) */
static void watch_draw(Ctx *c, int count) {
    static int want = -1;
    static int64_t after;
    static volatile LONG logged;
    if (want < 0) {   /* (<count>,<after s>: from that much time on) */
        const char *e = getenv("HOS_NVN_WATCH_DRAW");
        want = e ? atoi(e) : 0;
        after = hos_now_ns() + (e && strchr(e, ',') ? (int64_t)(atof(strchr(e, ',') + 1) * 1e9) : 0);
    }
    if (!want || count != want || hos_now_ns() < after) return;
    const char *only = getenv("HOS_NVN_WATCH_DRAW_THREAD");   /* (only draws recorded on threads of that name) */
    if (only && (!hos_self() || !strstr(hos_thread_name(hos_self()), only))) return;
    if (InterlockedIncrement(&logged) > 60) return;
    watch_draw_cmd = P(0);
    char b[400];
    guest_chain(c, b, sizeof b);
    hos_log("nvn: draw of %d indices recorded from %s", count, b);
}
static void draw_idx(Ctx *c, int base_vertex, int base_instance, int instances, uint64_t hw) {
    nvn_cmd *o = CB(P(0));
    watch_draw(c, I(3));
    nvn_p_draw_idx *r = REC(o, NOP_DRAW_IDX, nvn_p_draw_idx);
    r->prim = I(1), r->itype = I(2), r->count = I(3), r->ibuf = U64(4);
    r->base_vertex = base_vertex, r->base_instance = base_instance, r->instances = instances;
    hw_fix(o, hw);
}
NV(nvnCommandBufferDrawElements) { draw_idx(c, 0, 0, 1, 48); }
NV(nvnCommandBufferDrawElementsBaseVertex) { draw_idx(c, I(5), 0, 1, 44); }
NV(nvnCommandBufferDrawElementsInstanced) { if (I(7) > 0) draw_idx(c, I(5), I(6), I(7), 44); }
NV(nvnCommandBufferDispatchCompute) {
    nvn_p_dispatch *r = REC(CB(P(0)), NOP_DISPATCH, nvn_p_dispatch);
    r->x = I(1), r->y = I(2), r->z = I(3);
}
NV(nvnCommandBufferBarrier) { *(int32_t *)rec(CB(P(0)), NOP_BARRIER, 8) = I(1); }
static void set_descriptor_pool(Ctx *c, int kind) {
    nvn_p_set_pool *r = REC(CB(P(0)), kind ? NOP_SET_SAMP_POOL : NOP_SET_TEX_POOL, nvn_p_set_pool);
    r->pool = (const nvn_dpool *)P(1);
    r->trace = pool_trace_snapshot(r->pool, kind);
}
NV(nvnCommandBufferSetTexturePool) { set_descriptor_pool(c, 0); }
NV(nvnCommandBufferSetSamplerPool) { set_descriptor_pool(c, 1); }
NV(nvnCommandBufferSetShaderScratchMemory) {}

/* Records keep textures by pointer to an immutable copy: the game may finalize or reuse a texture object after
   recording, before the submit. One copy per distinct content (the object with its serial left out): TOTK initializes
   its transient targets again every frame, the same texture under a new serial, and one copy per serial filled the
   table in a long session ("texture copies table full", 2026-10-20). The replay reads the copies' contents only.
   Copies live for the session (~100 bytes each); the table doubles when half full. */
static nvn_tex **pins;
static size_t pin_slots;
static SRWLOCK pin_lock = SRWLOCK_INIT;
static uint64_t pin_hash(const nvn_tex *o) {   /* (FNV-1a over the object, its serial as 0) */
    nvn_tex k = *o;
    k.serial = 0;
    const uint8_t *p = (const uint8_t *)&k;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof k; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}
static int pin_same(const nvn_tex *a, const nvn_tex *b) {
    nvn_tex x = *a, y = *b;
    x.serial = y.serial = 0;
    return !memcmp(&x, &y, sizeof x);
}
static void pins_grow(void) {
    const size_t n = pin_slots ? pin_slots * 2 : (1u << 16);
    nvn_tex **t = (nvn_tex **)hos_xcalloc(n, sizeof *t, "native NVN: texture copies table");
    for (size_t i = 0; i < pin_slots; i++)
        if (pins[i]) {
            size_t s = (size_t)(pin_hash(pins[i]) >> 20) & (n - 1);
            while (t[s]) s = (s + 1) & (n - 1);
            t[s] = pins[i];
        }
    free(pins);
    pins = t, pin_slots = n;
}
static void tex_copy(const nvn_tex **dst, uint64_t t) {
    if (!t) { *dst = NULL; return; }
    const nvn_tex *o = (const nvn_tex *)gw(t, sizeof(nvn_tex));
    if (!o->serial) die("recording refers to an uninitialized texture object %#llx", (unsigned long long)t);
    const uint64_t h = pin_hash(o);
    AcquireSRWLockExclusive(&pin_lock);
    if (__atomic_load_n(&npins, __ATOMIC_RELAXED) * 2 >= pin_slots) pins_grow();
    size_t s = (size_t)(h >> 20) & (pin_slots - 1);
    while (pins[s] && !pin_same(pins[s], o)) s = (s + 1) & (pin_slots - 1);
    if (!pins[s]) {
        pins[s] = (nvn_tex *)malloc(sizeof(nvn_tex));
        *pins[s] = *o;
        __atomic_fetch_add(&npins, 1, __ATOMIC_RELAXED);
    }
    *dst = pins[s];
    ReleaseSRWLockExclusive(&pin_lock);
}
NV(nvnCommandBufferCopyBufferToTexture) {
    nvn_p_copy_bt *r = REC(CB(P(0)), NOP_COPY_B2T, nvn_p_copy_bt);
    r->buf = U64(1);
    tex_copy(&r->tex, U64(2));
    set_view(&r->view, &r->has_view, U64(3));
    r->r = *(const NVNcopyRegion *)P(4);
    r->flags = I(5);
    {   /* (longshot, RX_VK_LOG_B2T=1) who records the big copies: the caller's chain, each new source once */
        static int on = -1;
        if (on < 0) on = env_on("RX_VK_LOG_B2T");
        static uint64_t seen[16];
        static volatile LONG nseen;
        int k;
        for (k = 0; k < nseen && seen[k] != r->buf; k++) {}
        if (on && r->r.width >= 960 && k == nseen && nseen < 16) {
            seen[InterlockedIncrement(&nseen) - 1] = r->buf;
            char b[400];
            guest_chain(c, b, sizeof b);
            hos_log("nvn: CopyBufferToTexture from %#llx (%dx%d): %s", (unsigned long long)r->buf, r->r.width, r->r.height, b);
        }
    }
}
NV(nvnCommandBufferCopyTextureToBuffer) {
    nvn_p_copy_bt *r = REC(CB(P(0)), NOP_COPY_T2B, nvn_p_copy_bt);
    tex_copy(&r->tex, U64(1));
    set_view(&r->view, &r->has_view, U64(2));
    r->r = *(const NVNcopyRegion *)P(3);
    r->buf = U64(4);
    r->flags = I(5);
}
NV(nvnCommandBufferCopyTextureToTexture) {
    nvn_p_copy_tt *r = REC(CB(P(0)), NOP_COPY_T2T, nvn_p_copy_tt);
    tex_copy(&r->src, U64(1));
    set_view(&r->sv, &r->has_sv, U64(2));
    r->sr = *(const NVNcopyRegion *)P(3);
    tex_copy(&r->dst, U64(4));
    set_view(&r->dv, &r->has_dv, U64(5));
    r->dr = *(const NVNcopyRegion *)P(6);
    r->flags = I(7);
}
static void clear_tex(Ctx *c, int is_uint) {
    nvn_p_clear_tex *r = REC(CB(P(0)), NOP_CLEAR_TEX, nvn_p_clear_tex);
    tex_copy(&r->tex, U64(1));
    set_view(&r->view, &r->has_view, U64(2));
    r->r = *(const NVNcopyRegion *)P(3);
    memcpy(r->c.f, PN(4, 16), 16);
    r->mask = I(5);
    r->is_uint = (uint8_t)is_uint;
}
NV(nvnCommandBufferClearTexture) { clear_tex(c, 0); }
NV(nvnCommandBufferClearTextureui) { clear_tex(c, 1); }
NV(nvnCommandBufferSetCopyRowStride) { REC(CB(P(0)), NOP_COPY_STRIDE, nvn_p_copy_stride)->stride = (int64_t)U64(1); }
/* (longshot) the buffer stride between layers of a 3D / array copy; the game sets 0 (tightly packed, the default the
   replay assumes). A real stride is logged: the replay would need it. */
NV(nvnCommandBufferSetCopyImageStride) {
    static int once;
    if (U64(1) && !once++) hos_log("nvn: SetCopyImageStride(%lld): not replayed (layers copied tightly packed)", (long long)U64(1));
}
NV(nvnCommandBufferSetBlendColor) { memcpy(REC(CB(P(0)), NOP_BLEND_COLOR, nvn_p_blend_color)->rgba, PN(1, 16), 16); }

/* hints and state with no effect on the picture here: lines and points come out of the shaders, ZCull and the tiled
   cache are Tegra hardware; non-default values are reported once */
NV(nvnCommandBufferSetLineWidth) { if (F(0) != 1.0f) { static int once; if (!once++) hos_log("nvn: SetLineWidth %g: lines are one pixel", F(0)); } }
NV(nvnCommandBufferSetPointSize) {}
NV(nvnCommandBufferSetDepthBounds) {
    if (BOOL(1) && (F(0) > 0.0f || F(1) < 1.0f)) { static int once; if (!once++) hos_log("nvn: SetDepthBounds [%g, %g]: no depth bounds test", F(0), F(1)); }
}
NV(nvnCommandBufferSetTiledCacheAction) {}
NV(nvnCommandBufferSetTiledCacheTileSize) {}
NV(nvnCommandBufferSetSubpixelPrecisionBias) {}
NV(nvnCommandBufferDiscardColor) {}
NV(nvnCommandBufferDiscardDepthStencil) {}
NV(nvnCommandBufferSaveZCullData) {}
NV(nvnCommandBufferRestoreZCullData) {}
NV(nvnCommandBufferSetAlphaRef) {}
NV(nvnCommandBufferSetSampleMask) {}
NV(nvnCommandBufferSetConservativeRasterEnable) {}
NV(nvnCommandBufferSetConservativeRasterDilate) {}
NV(nvnCommandBufferSetPatchSize) {}
NV(nvnCommandBufferPushDebugGroupStatic) {}
NV(nvnCommandBufferPushDebugGroupDynamic) {}
NV(nvnCommandBufferPushDebugGroup) {}
NV(nvnCommandBufferPopDebugGroup) {}
NV(nvnCommandBufferPopDebugGroupId) {}
NV(nvnCommandBufferInsertDebugMarkerStatic) {}
NV(nvnCommandBufferInsertDebugMarkerDynamic) {}
NV(nvnCommandBufferInsertDebugMarker) {}

/* ---- state objects: packed in place ---- */
#define ST(T, p) ((T *)(p))
NV(nvnBlendStateSetDefaults) {
    nvn_blend_st *b = ST(nvn_blend_st, P(0));
    memset(b, 0, sizeof *b);
    b->src_rgb = NVN_BLEND_FUNC_ONE, b->dst_rgb = NVN_BLEND_FUNC_ZERO, b->src_a = NVN_BLEND_FUNC_ONE, b->dst_a = NVN_BLEND_FUNC_ZERO;
    b->eq_rgb = NVN_BLEND_EQUATION_ADD, b->eq_a = NVN_BLEND_EQUATION_ADD;
}
NV(nvnBlendStateSetBlendTarget) { ST(nvn_blend_st, P(0))->target = U32(1); }
NV(nvnBlendStateSetBlendFunc) {
    nvn_blend_st *b = ST(nvn_blend_st, P(0));
    b->src_rgb = U32(1), b->dst_rgb = U32(2), b->src_a = U32(3), b->dst_a = U32(4);
}
NV(nvnBlendStateSetBlendEquation) { ST(nvn_blend_st, P(0))->eq_rgb = U32(1); ST(nvn_blend_st, P(0))->eq_a = U32(2); }
NV(nvnBlendStateSetAdvancedMode) { if (I(1)) die("advanced blend mode %d", I(1)); }
NV(nvnBlendStateSetAdvancedOverlap) {}
NV(nvnBlendStateSetAdvancedPremultipliedSrc) {}
NV(nvnBlendStateSetAdvancedNormalizedDst) {}
NV(nvnBlendStateGetBlendTarget) { RET((uint32_t)ST(const nvn_blend_st, P(0))->target); }
/* (round92) The advanced blend setters above store nothing (SetAdvancedMode only accepts 0), so the getters answer the defaults. */
NV(nvnBlendStateGetAdvancedMode) { RET(0u); }
NV(nvnBlendStateGetAdvancedOverlap) { RET(0u); }
NV(nvnBlendStateGetAdvancedPremultipliedSrc) { RET(0u); }
NV(nvnBlendStateGetAdvancedNormalizedDst) { RET(0u); }
NV(nvnColorStateSetDefaults) {
    nvn_color_st *s = ST(nvn_color_st, P(0));
    memset(s, 0, sizeof *s);
    s->logic_op = NVN_LOGIC_OP_COPY;
    s->alpha_func = NVN_ALPHA_FUNC_ALWAYS;
}
NV(nvnColorStateSetBlendEnable) {
    nvn_color_st *s = ST(nvn_color_st, P(0));
    const int i = I(1);
    if (i < 0 || i > 7) return;
    s->blend_en = BOOL(2) ? (s->blend_en | 1u << i) : (s->blend_en & ~(1u << i));
}
NV(nvnColorStateSetLogicOp) { ST(nvn_color_st, P(0))->logic_op = U32(1); }
NV(nvnColorStateSetAlphaTest) { ST(nvn_color_st, P(0))->alpha_func = U32(1); }
/* (round92) The game reads the colour state back (nvnColorStateGetBlendEnable was logged as unimplemented and answered 0,
   so the engine's state machine saw blending off: HDR particles added without attenuation). Read the same bit-fields the
   setters write (nvn_color_st, gpu/render/rx_nvn.h). */
NV(nvnColorStateGetBlendEnable) {
    const nvn_color_st *s = ST(const nvn_color_st, P(0));
    const int i = I(1);
    RET((i >= 0 && i <= 7) ? ((s->blend_en >> i) & 1u) : 0u);
}
NV(nvnColorStateGetLogicOp) { RET(ST(const nvn_color_st, P(0))->logic_op); }
NV(nvnColorStateGetAlphaTest) { RET(ST(const nvn_color_st, P(0))->alpha_func); }
NV(nvnChannelMaskStateSetDefaults) { ST(nvn_chmask_st, P(0))->mask = 0xffffffffu; }
NV(nvnChannelMaskStateSetChannelMask) {
    static int chmask_log = -1;   /* (asked once: getenv on every call was 15% of the render thread) */
    if (chmask_log < 0) chmask_log = env_on("HOS_NVN_CHMASK_LOG");
    if (chmask_log) {   /* (debugging: NVN2's arguments) */
        static volatile LONG n;
        if (InterlockedIncrement(&n) <= 40)
            hos_log("nvn: SetChannelMask(%#llx, %#llx, %#llx, %#llx, %#llx, %#llx) lr %#llx", (unsigned long long)c->x[0],
                    (unsigned long long)c->x[1], (unsigned long long)c->x[2], (unsigned long long)c->x[3],
                    (unsigned long long)c->x[4], (unsigned long long)c->x[5], (unsigned long long)c->x[30]);
    }
    const int i = I(1);
    if (i < 0 || i > 7) return;
    const uint32_t m = (BOOL(2) ? 1 : 0) | (BOOL(3) ? 2 : 0) | (BOOL(4) ? 4 : 0) | (BOOL(5) ? 8 : 0);
    nvn_chmask_st *s = ST(nvn_chmask_st, P(0));
    s->mask = (s->mask & ~(0xfu << (4 * i))) | m << (4 * i);
}
NV(nvnMultisampleStateSetDefaults) { memset(P(0), 0, sizeof(nvn_ms_st)); ST(nvn_ms_st, P(0))->enable = 1; }
NV(nvnMultisampleStateSetMultisampleEnable) { ST(nvn_ms_st, P(0))->enable = BOOL(1) != 0; }
NV(nvnMultisampleStateSetSamples) { ST(nvn_ms_st, P(0))->samples = (uint8_t)I(1); }
NV(nvnMultisampleStateSetAlphaToCoverageEnable) { ST(nvn_ms_st, P(0))->a2c = BOOL(1) != 0; }
NV(nvnMultisampleStateSetAlphaToCoverageDither) { ST(nvn_ms_st, P(0))->a2c_dither = BOOL(1) != 0; }
NV(nvnMultisampleStateSetRasterSamples) { ST(nvn_ms_st, P(0))->raster_samples = (uint8_t)I(1); }
NV(nvnMultisampleStateSetSampleLocationsEnable) { ST(nvn_ms_st, P(0))->sl_en = BOOL(1) != 0; }
NV(nvnMultisampleStateSetSampleLocations) {}
NV(nvnPolygonStateSetDefaults) {
    nvn_poly_st *s = ST(nvn_poly_st, P(0));
    memset(s, 0, sizeof *s);
    s->cull = NVN_FACE_NONE, s->front = NVN_FRONT_FACE_CCW, s->mode = NVN_POLYGON_MODE_FILL;
}
NV(nvnPolygonStateSetCullFace) { ST(nvn_poly_st, P(0))->cull = U32(1); }
NV(nvnPolygonStateSetFrontFace) { ST(nvn_poly_st, P(0))->front = U32(1); }
NV(nvnPolygonStateSetPolygonMode) { ST(nvn_poly_st, P(0))->mode = U32(1); }
NV(nvnPolygonStateSetPolygonOffsetEnables) { ST(nvn_poly_st, P(0))->offset_en = U32(1); }
NV(nvnDepthStencilStateSetDefaults) {
    nvn_ds_st *s = ST(nvn_ds_st, P(0));
    memset(s, 0, sizeof *s);
    s->dw = 1, s->df = NVN_DEPTH_FUNC_LESS, s->sf_f = s->sf_b = NVN_STENCIL_FUNC_ALWAYS;
    s->fail_f = s->zfail_f = s->zpass_f = s->fail_b = s->zfail_b = s->zpass_b = NVN_STENCIL_OP_KEEP;
}
NV(nvnDepthStencilStateSetDepthTestEnable) { ST(nvn_ds_st, P(0))->dt = BOOL(1) != 0; }
NV(nvnDepthStencilStateSetDepthWriteEnable) { ST(nvn_ds_st, P(0))->dw = BOOL(1) != 0; }
NV(nvnDepthStencilStateSetDepthFunc) { ST(nvn_ds_st, P(0))->df = U32(1); }
NV(nvnDepthStencilStateSetStencilTestEnable) { ST(nvn_ds_st, P(0))->st = BOOL(1) != 0; }
NV(nvnDepthStencilStateSetStencilFunc) {
    nvn_ds_st *s = ST(nvn_ds_st, P(0));
    if (U32(1) & NVN_FACE_FRONT) s->sf_f = U32(2);
    if (U32(1) & NVN_FACE_BACK) s->sf_b = U32(2);
}
NV(nvnDepthStencilStateSetStencilOp) {
    nvn_ds_st *s = ST(nvn_ds_st, P(0));
    if (U32(1) & NVN_FACE_FRONT) s->fail_f = U32(2), s->zfail_f = U32(3), s->zpass_f = U32(4);
    if (U32(1) & NVN_FACE_BACK) s->fail_b = U32(2), s->zfail_b = U32(3), s->zpass_b = U32(4);
}
NV(nvnVertexAttribStateSetDefaults) { memset(P(0), 0, sizeof(nvn_va_st)); }
NV(nvnVertexAttribStateSetFormat) {
    if (U64(2) >= (1u << 19)) hos_log("nvn: vertex attribute offset %#llx too large", (unsigned long long)U64(2));
    ST(nvn_va_st, P(0))->fmt = U32(1);
    ST(nvn_va_st, P(0))->offset = (uint32_t)U64(2);
}
NV(nvnVertexAttribStateSetStreamIndex) { ST(nvn_va_st, P(0))->stream = U32(1); }
NV(nvnVertexStreamStateSetDefaults) { memset(P(0), 0, sizeof(nvn_vs_st)); }
NV(nvnVertexStreamStateSetStride) { ST(nvn_vs_st, P(0))->stride = (uint32_t)U64(1); }
NV(nvnVertexStreamStateSetDivisor) { ST(nvn_vs_st, P(0))->divisor = U32(1); }

/* ---- submit ---- */
/* deferred binds read the game's handle arrays now (it fills them for the next frame as soon as the submit returns) */
static void resolve_deferred(uint8_t *p) {
    for (;;) {
        nvn_op_hdr h;
        memcpy(&h, p, sizeof h);
        if (h.size < 8 || (h.size & 7) || h.op >= NOP_COUNT_) die("corrupt recording at submit (op %u size %u)", h.op, h.size);
        if (h.op == NOP_END) return;
        if (h.op == NOP_BIND_TEX || h.op == NOP_BIND_IMG || h.op == NOP_BIND_SAMP) {
            nvn_p_bind_handles *b = (nvn_p_bind_handles *)(p + 8);
            if (b->src && b->n > 0 && b->n <= 32) memcpy(b->h, gw(b->src, 8 * (size_t)b->n), 8 * (size_t)b->n);
        }
        if (h.op == NOP_BIND_BUFS) {
            nvn_p_bind_bufs *b = (nvn_p_bind_bufs *)(p + 8);
            if (b->src && b->n > 0 && b->n <= 16) memcpy(b->r, gw(b->src, sizeof(NVNbufferRange) * (size_t)b->n), sizeof(NVNbufferRange) * (size_t)b->n);
        }
        p += h.size;
    }
}
NV(nvnQueueSubmitCommands) {
    { void hos_renderer_wait(void); static volatile LONG up; if (!up) { hos_renderer_wait(); up = 1; } }   /* (display.c) */
    nvn_queue *q = (nvn_queue *)P(0);
    const int n = I(1);
#ifdef TRACY_ENABLE
    HT_ZONE(tz, "nvnQueueSubmitCommands");
    HT_ZONE_TEXTF(tz, "queue %p, %d handles, lr %#llx", (void *)q, n, (unsigned long long)c->x[30]);
#endif
    uint64_t h[64];
    if (n < 0 || n > 64) die("submit of %d handles", n);
    memcpy(h, PN(2, 8 * (size_t)n), 8 * (size_t)n);
    q->submits++;
    {   /* (which queues submit, 60 lines then every 20000: the game's queues are replayed on one, in arrival order) */
        static volatile LONG k;
        const LONG i = InterlockedIncrement(&k);
        if (i <= 60 || i % 20000 == 0)
            hos_log("nvn: QueueSubmitCommands #%ld: queue %p (its #%llu), %d handles (lr %#llx)", (long)i, (void *)q,
                    (unsigned long long)q->submits, n, (unsigned long long)c->x[30]);
    }
    for (int i = 0; i < n; i++) {
        check_handle(h[i]);
        resolve_deferred((uint8_t *)(uintptr_t)h[i]);
    }
    held_init();
    if (!hold_on) {
        /* (the replay runs here, on this thread, for ~9 ms a frame (vk_replay.cpp submit_q, RX_VK_ASYNC off): the virtual
           core is given up for it, as Present and AcquireTexture do, so the game's other threads run on it meanwhile.
           Nothing in the replay runs guest code or needs the core) */
        const int away = hos_vcore_away();
        rx_nvn_submit_q(h, n, (uint64_t)(uintptr_t)q);
        if (away) hos_vcore_back();
        return;
    }
    EnterCriticalSection(&held_cs);
    if (nheld == (LONG)(sizeof held / sizeof *held)) {   /* (full: what is held goes now) */
        for (LONG i = 0; i < nheld; i++) rx_nvn_submit(held[i].h, held[i].n);
        nheld = 0;
    }
    held[nheld].n = n;
    memcpy(held[nheld].h, h, 8 * (size_t)n);
    nheld++;
    LeaveCriticalSection(&held_cs);
}

/* ---- window ---- */
#define WB(p) ((nvn_win_builder *)(p))
/* (longshot) a window texture: a guest address, checked at each use (the window object is guest memory) */
static const nvn_tex *win_tex(const nvn_win *o, int i) {
    if (i < 0 || i >= 4 || !o->tex[i]) die("window texture %d", i);
    return (const nvn_tex *)gw(o->tex[i], sizeof(nvn_tex));
}
void hos_vi_native_acquire(int active);
int hos_vi_present_trace_enabled(void);
void hos_vi_native_presented(const int64_t phases[4]);
NV(nvnWindowBuilderSetDefaults) {
    nvn_win_builder *b = WB(P(0));
    void *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->interval = 1;
}
NV(nvnWindowBuilderSetDevice) { WB(P(0))->dev = P(1); }
NV(nvnWindowBuilderSetNativeWindow) { WB(P(0))->native = U64(1); }
NV(nvnWindowBuilderSetTextures) {
    nvn_win_builder *b = WB(P(0));
    int n = I(1);
    if (n < 0 || n > 4) die("window with %d textures", n);
    b->ntex = n;
    memcpy(b->tex, PN(2, 8 * (size_t)n), 8 * (size_t)n);
}
NV(nvnWindowBuilderSetNumActiveTextures) { if (I(1) < 2 || I(1) > 4) die("%d active window textures", I(1)); WB(P(0))->active = I(1); }
NV(nvnWindowBuilderSetPresentInterval) { WB(P(0))->interval = I(1); }
NV(nvnWindowBuilderGetNativeWindow) { RET(WB(P(0))->native); }
NV(nvnWindowBuilderGetPresentInterval) { RET((uint32_t)WB(P(0))->interval); }
NV(nvnWindowInitialize) {
    const nvn_win_builder *b = WB(P(1));
    nvn_win *o = (nvn_win *)P(0);
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('W', 'I', 'N', 'D');
    o->ntex = b->ntex;
    o->interval = b->interval;
    o->active = b->active ? b->active : b->ntex;
    if (o->ntex < 2 || o->ntex > 4 || o->active < 2 || o->active > o->ntex) { RET(0); return; }
    for (int i = 0; i < o->ntex; i++) o->tex[i] = b->tex[i];
    const nvn_tex *t0 = win_tex(o, 0);
    hos_log("nvn: window of %d textures (%d active), %dx%d format %#x", o->ntex, o->active, (int)t0->d.width,
            (int)t0->d.height, t0->d.format);
    RET(1);
}
NV(nvnWindowFinalize) {}
NV(nvnWindowSetDebugLabel) {}
NV(nvnWindowSetNumActiveTextures) { nvn_win *o = (nvn_win *)P(0); if (I(1) < 2 || I(1) > o->ntex) die("%d active window textures", I(1)); o->active = I(1); }
NV(nvnWindowGetNumActiveTextures) { const nvn_win *o = (const nvn_win *)P(0); RET((uint32_t)(o->active ? o->active : o->ntex)); }
NV(nvnWindowGetPresentInterval) { RET((uint32_t)((const nvn_win *)P(0))->interval); }
/* the game picks its interval from its frame time; in real-time mode (nn_vi.c) frames are paced by our limiter */
NV(nvnWindowSetPresentInterval) {
    nvn_win *o = (nvn_win *)P(0);
    {   /* (the game changes it several times a second: logged with a backtrace only the first times, it was a syscall-heavy cost) */
        static int told;
        if (o->interval != I(1) && told++ < 6) hos_log("nvn: the game sets present interval %d -> %d", o->interval, I(1)), hos_backtrace();
    }
    extern volatile uint64_t hos_mkw_pacer;   /* (nn_vi.c: its frame pacer, which calls this from 0x806bce24) */
    if (hos_game_is_mkw() && c->x[30] == 0x806bce28) hos_mkw_pacer = c->x[19];
    int hos_vi_native_interval(Ctx *c, int requested);
    o->interval = hos_vi_native_interval(c, I(1));
}
NV(nvnWindowSetCrop) {
    nvn_win *o = (nvn_win *)P(0);
    const int v[4] = {I(1), I(2), I(3), I(4)};
    if (memcmp(o->crop, v, sizeof v)) hos_log("nvn: window crop %d,%d %dx%d", v[0], v[1], v[2], v[3]);
    memcpy(o->crop, v, sizeof v);
}
NV(nvnWindowGetCrop) {
    const nvn_win *o = (const nvn_win *)P(0);
    NVNrectangle *r = (NVNrectangle *)P(1);
    if (!o->crop[2] && !o->crop[3] && o->ntex) {
        const nvn_tex *t0 = win_tex(o, 0);
        r->x = r->y = 0, r->width = (int)t0->d.width, r->height = (int)t0->d.height;
        return;
    }
    r->x = o->crop[0], r->y = o->crop[1], r->width = o->crop[2], r->height = o->crop[3];
}
/* frames are paced here (the console blocks here when every window texture waits for display), not in the present:
   the game presents with locks held */
NV(nvnWindowAcquireTexture) {
    nvn_win *o = (nvn_win *)P(0);
    nvn_sync *s = (nvn_sync *)P(1);
    *(int *)P(2) = o->active ? o->next++ % o->active : 0;
    {
#ifdef TRACY_ENABLE
        HT_WAIT(tz, "nvnWindowAcquireTexture");   /* (the frame's pacing: host/nn_vi.c) */
#endif
        const int away = hos_vcore_away();
        hos_vi_native_acquire(o->active ? o->active : o->ntex);
        if (away) hos_vcore_back();
    }
    /* the acquire sync: this texture is no longer read by the display path (presents copy it in GPU order) */
    if (s) s->fenced = 3, s->fence = 0;
    RET(NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS);
}
/* An alternate native window and three output textures in the host-reserved guest range. */
typedef struct {
    nvn_pool pool;
    nvn_win window;
    nvn_tex textures[3];
    nvn_pool_builder pool_builder;
    nvn_tex_builder tex_builder;
    nvn_win_builder win_builder;
} detached_window;

_Static_assert(sizeof(detached_window) <= 4096, "NVN objects precede the page-aligned pool storage");

extern int hos_mem_mapped(uint64_t, uint64_t);
extern const char *const *hos_locations_resolved(const uint64_t **at);   /* (game_host.h: the named locations) */
static uint64_t detached_owner, detached_original;
static DWORD detached_boot_thread;
static uint64_t detached_boot_addr, detached_boot_bytes;
extern uint64_t hos_output_boot_reserve(int force_refusal, uint64_t *bytes);
extern int rx_output_preview_stage(const nvn_tex *textures);
extern int rx_output_preview_retired(uint64_t last_serial);
extern int rx_output_trial_phase(uint64_t serial, int cancel);
extern int rx_output_trial_publish(uint64_t serial, void (*apply)(void *, uint64_t), void *state);
extern void rx_nvn_present_trial(const nvn_tex *t, const int crop[4], uint64_t generation);
static uint64_t detached_published_generation;
enum { OUTPUT_UNAVAILABLE, OUTPUT_IDLE, OUTPUT_REQUESTED };
static int detached_ui_state;
static int detached_rebuild_pending;
static detached_window *detached_candidate, *detached_retired;
static uint64_t detached_retired_serial;
static uint64_t detached_old_window, detached_graphics;
static uint64_t detached_old_textures[3];
static int detached_published;
static int64_t detached_activate_until;
static int64_t detached_rollback_since;   /* (when a published preview first needed its way back; 0: none pending) */
static volatile LONG detached_capture_claim;

/* The presentation queue owns its length. The marker exists only until its receiver wakes and may dequeue. */
static SRWLOCK detached_idle_lock = SRWLOCK_INIT;
static const int *detached_idle_queue_length;
static SRWLOCK *detached_idle_queue_lock;
static const unsigned *detached_idle_queue_life;
static unsigned detached_idle_queue_instance;
static uint64_t detached_idle_window, detached_idle_generation;
static SRWLOCK *detached_trial_queue_lock;
static unsigned detached_trial_queue_instance;
static _Thread_local SRWLOCK *detached_received_queue, *detached_last_present_queue;
static _Thread_local unsigned detached_received_instance, detached_last_present_instance;
static _Thread_local uint64_t detached_last_present_window, detached_last_present_generation;
static int detached_idle_enabled;

/* present.queueWait (before f_834a3060's bl ReceiveLightMessageQueue): the presentation thread's wait on its queue is
   watched (its receive, which this thread makes next, takes the mark: nvn_detached_take_present_wait) */
static _Thread_local int detached_queue_wait_next;
int hos_site_present_queue_wait(Ctx *A64_NOESC c) {
    (void)c;
    HosThread *thread;
    detached_queue_wait_next = __atomic_load_n(&detached_idle_enabled, __ATOMIC_ACQUIRE) && (thread = hos_self()) &&
                               !strcmp(hos_thread_name(thread), "Presentation Thread");
    return 0;
}
/* (nn_os_sync.c's ReceiveLightMessageQueue) whether this receive is the presentation thread's watched wait: the mark
   present.queueWait left for it, taken */
int nvn_detached_take_present_wait(void) {
    const int watched = detached_queue_wait_next;
    detached_queue_wait_next = 0;
    return watched;
}

void nvn_detached_present_received(SRWLOCK *queue_lock, unsigned instance) {
    detached_received_queue = queue_lock;
    detached_received_instance = instance;
}

void nvn_detached_present_wait(const int *length, SRWLOCK *queue_lock, const unsigned *life) {
    AcquireSRWLockExclusive(&detached_idle_lock);
    detached_idle_queue_length = length;
    detached_idle_queue_lock = queue_lock;
    detached_idle_queue_life = life;
    detached_idle_queue_instance = life ? __atomic_load_n(life, __ATOMIC_RELAXED) : 0;
    const int same_source_queue = queue_lock && queue_lock == detached_last_present_queue &&
                                  detached_idle_queue_instance == detached_last_present_instance;
    detached_idle_window = same_source_queue ? detached_last_present_window : 0;
    detached_idle_generation = same_source_queue ? detached_last_present_generation : 0;
    ReleaseSRWLockExclusive(&detached_idle_lock);
}

/* Called while the native presentation thread is still inside its empty-queue wait. Both sets of
   descriptors remain allocated so already captured work can finish through the normal replay timeline. */
typedef struct {
    Ctx *context;
    const nvn_win *original;
    uint64_t graphics;
} DetachedPublication;

static void detached_publish(void *state, uint64_t generation) {
    const DetachedPublication *publication = state;
    Ctx *c = publication->context;
    const nvn_win *original = publication->original;
    detached_candidate->window.interval = original->interval;
    detached_candidate->window.next = original->next;
    recomp_store64(c, detached_owner + 0x70, h2g(&detached_candidate->window));
    for (int i = 0; i < 3; ++i) recomp_store64(c, detached_owner + 0x88 + i * 8, detached_candidate->window.tex[i]);
    recomp_store8(c, publication->graphics + 0x549, 1);
    detached_graphics = publication->graphics;
    detached_trial_queue_lock = detached_idle_queue_lock;
    detached_trial_queue_instance = detached_idle_queue_instance;
    detached_published = 1;
    detached_rollback_since = 0;
    __atomic_store_n(&detached_published_generation, generation, __ATOMIC_RELEASE);
}

int hos_defer_native_output_rebuild(Ctx *c) {
    if (!__atomic_load_n(&detached_published_generation, __ATOMIC_ACQUIRE) ||
        c->x[0] != detached_owner || !hos_mem_mapped(detached_owner, 0xc9) ||
        !recomp_load8(c, detached_owner + 0xc8)) return 0;
    __atomic_store_n(&detached_rebuild_pending, 1, __ATOMIC_RELEASE);
    return 1;
}

/* The game's framework object (its graphics at +0xd8), from its slot, the named location present.framework (0 in a build
   that names none, and the swap then does nothing) */
static uint64_t detached_framework(Ctx *c) {
    static uint64_t slot = 1;   /* (1: not looked up yet) */
    if (slot == 1) {
        const uint64_t *at = NULL;
        const char *const *names = hos_locations_resolved(&at);
        uint64_t found = 0;
        for (size_t i = 0; names && at && names[i]; ++i)
            if (!strcmp(names[i], "present.framework")) found = at[i];
        slot = found;
    }
    return slot && hos_mem_mapped(slot, 8) ? recomp_load64(c, slot) : 0;
}

static void detached_publish_at_acquire(Ctx *c, int may_restore) {
    const uint64_t candidate_window = h2g(&detached_candidate->window);
    const uint64_t serial = detached_candidate->textures[0].serial;
    const uint64_t current = recomp_load64(c, detached_owner + 0x70);
    const int native_rebuild = __atomic_load_n(&detached_rebuild_pending, __ATOMIC_ACQUIRE) ||
                               recomp_load8(c, detached_owner + 0xc8) || current != candidate_window;
    const int phase = rx_output_trial_phase(serial, detached_published && native_rebuild);
    if (detached_published) {
        if (phase != OUTPUT_TRIAL_EXPIRED) return;
        const int owns_window = current == candidate_window || current == detached_old_window;
        if (owns_window && !may_restore) return;
        for (int i = 0; i < 3; ++i) {
            const uint64_t alias = recomp_load64(c, detached_owner + 0x88 + i * 8);
            if (owns_window) {
                if (alias != detached_candidate->window.tex[i] && alias != detached_old_textures[i]) return;
            } else {
                for (int j = 0; j < 3; ++j)
                    if (alias == detached_candidate->window.tex[j]) return;
            }
        }
        if (owns_window) {
            recomp_store64(c, detached_owner + 0x70, detached_old_window);
            for (int i = 0; i < 3; ++i) recomp_store64(c, detached_owner + 0x88 + i * 8, detached_old_textures[i]);
            const uint64_t framework = detached_framework(c);
            if (framework && hos_mem_mapped(framework, 0xe0) && recomp_load64(c, framework + 0xd8) == detached_graphics &&
                hos_mem_mapped(detached_graphics, 0x54a) && recomp_load8(c, detached_graphics + 0x549) == 1)
                recomp_store8(c, detached_graphics + 0x549, 0);
        }
        __atomic_store_n(&detached_published_generation, 0, __ATOMIC_RELEASE);
        detached_published = 0;
        __atomic_store_n(&detached_rebuild_pending, 0, __ATOMIC_RELEASE);
        detached_retired = detached_candidate;
        detached_candidate = NULL;
        hos_log(owns_window ? "detached activation: restored 1280x720 at native acquisition" :
                              "detached activation: retired after the stock window was replaced");
        return;
    }
    if (phase == OUTPUT_TRIAL_EXPIRED || hos_now_ns() >= detached_activate_until) {
        detached_retired = detached_candidate;
        detached_candidate = NULL;
        hos_log("detached activation: refused before publication");
        return;
    }
    if (phase != OUTPUT_TRIAL_READY || current != detached_old_window ||
        recomp_load8(c, detached_owner + 0xc8) || recomp_load8(c, detached_owner + 0xaa) != 3) return;
    const nvn_win *original = hos_guest_range(current, sizeof *original);
    if (!original || !hos_mem_mapped(current, sizeof *original) || original->ntex != 3 || original->active != 3) return;
    for (int i = 0; i < 3; ++i) {
        detached_old_textures[i] = recomp_load64(c, detached_owner + 0x88 + i * 8);
        if (!detached_old_textures[i] || detached_old_textures[i] != original->tex[i]) return;
    }
    const uint64_t framework = detached_framework(c);
    if (!framework || !hos_mem_mapped(framework, 0xe0)) return;
    const uint64_t graphics = recomp_load64(c, framework + 0xd8);
    if (!graphics || !hos_mem_mapped(graphics, 0x54a) || recomp_load8(c, graphics + 0x549) != 0) return;
    DetachedPublication publication = {c, original, graphics};
    if (rx_output_trial_publish(serial, detached_publish, &publication))
        hos_log("detached activation: published 1024x576 at native acquisition");
}

/* A way back the native swap could not make within a second still ends the trial: its presents stop carrying the
   generation (the renderer drops a tagged present once its trial is gone) and the game's own rebuild is no longer held.
   The candidate stays allocated, and the rollback above keeps being tried without waiting, until the owner names none
   of its textures. */
static void detached_rollback_overdue(void) {
    if (!detached_published) {
        detached_rollback_since = 0;
        return;
    }
    const int64_t now = hos_now_ns();
    if (!detached_rollback_since) detached_rollback_since = now;
    if (now - detached_rollback_since < 1000000000LL || !__atomic_load_n(&detached_published_generation, __ATOMIC_ACQUIRE))
        return;
    rx_output_trial_phase(detached_candidate->textures[0].serial, 1);
    __atomic_store_n(&detached_published_generation, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&detached_rebuild_pending, 0, __ATOMIC_RELEASE);
    hos_log("detached activation: native rollback did not land; presenting the preview window untagged");
}

/* present.preAcquire (before the instruction after f_81207a50's bl WaitEvent, x19 the receiver): the preview window is
   published at an idle acquisition, or swapped back (the rollback's guest writes above) */
void nvn_detached_pre_acquire(Ctx *c) {
    if (!__atomic_load_n(&detached_idle_enabled, __ATOMIC_ACQUIRE) || GetCurrentThreadId() != detached_boot_thread ||
        !detached_candidate) return;
    const uint64_t receiver = c->x[19];
    const int same_owner = receiver && hos_mem_mapped(receiver, 0x188) &&
                           recomp_load64(c, receiver + 0x180) == detached_owner;
    if (!same_owner && !detached_published) return;
    const int rollback = detached_published &&
        (__atomic_load_n(&detached_rebuild_pending, __ATOMIC_ACQUIRE) ||
         (hos_mem_mapped(detached_owner, 0xc9) &&
          recomp_load64(c, detached_owner + 0x70) != h2g(&detached_candidate->window)) ||
         rx_output_trial_phase(detached_candidate->textures[0].serial, 0) == OUTPUT_TRIAL_EXPIRED);
    if (detached_published && !rollback) return;
    const int64_t wait_until =
        rollback && __atomic_load_n(&detached_published_generation, __ATOMIC_ACQUIRE) ? hos_now_ns() + 50000000 : 0;
    for (;;) {
        AcquireSRWLockExclusive(&detached_idle_lock);
        if (detached_idle_queue_lock && TryAcquireSRWLockExclusive(detached_idle_queue_lock)) {
            const int same_life = __atomic_load_n(detached_idle_queue_life, __ATOMIC_ACQUIRE) == detached_idle_queue_instance;
            if (same_life && !*detached_idle_queue_length && hos_mem_mapped(detached_owner, 0xc9)) {
                const int same_queue = detached_idle_queue_lock == detached_trial_queue_lock &&
                                       detached_idle_queue_instance == detached_trial_queue_instance;
                const uint64_t generation = __atomic_load_n(&detached_published_generation, __ATOMIC_RELAXED);
                const int saw_candidate = generation && detached_idle_generation == generation &&
                                          detached_idle_window == h2g(&detached_candidate->window);
                if (detached_published) {
                    // The original queue incarnation can retire an already replaced window. A different
                    // receiver can restore the old owner only when this parked presenter just used its candidate.
                    if (same_queue || saw_candidate) detached_publish_at_acquire(c, same_owner || saw_candidate);
                } else if (same_owner && detached_idle_window == detached_original && !detached_idle_generation) {
                    detached_publish_at_acquire(c, 1);
                }
            }
            ReleaseSRWLockExclusive(detached_idle_queue_lock);
        }
        ReleaseSRWLockExclusive(&detached_idle_lock);
        if (!rollback || !detached_published || hos_now_ns() >= wait_until) break;
        // The main thread stops producing new work while the previous presentation finishes.
        const int away = hos_vcore_away();
        hos_sleep_ns(1000000);
        if (away) hos_vcore_back();
    }
    if (rollback) detached_rollback_overdue();
}

static void detached_probe_capture(Ctx *c, uint64_t owner, const nvn_win *win) {
    if (win->ntex != 3) return;
    const nvn_tex *t = win_tex(win, 0);
    if (!owner || !hos_mem_mapped(owner, 0xc9) || !t->pool || t->d.width != 1280 || t->d.height != 720 ||
        recomp_load64(c, owner + 0x70) != h2g(win) || recomp_load64(c, owner + 0xc0) != h2g(t->pool)) return;
    if (InterlockedCompareExchange(&detached_capture_claim, 1, 0)) return;
    detached_owner = owner;
    const char *test = getenv("RX_VK_OUTPUT_PREVIEW_TEST");
    detached_boot_addr = hos_output_boot_reserve(test && !strcmp(test, "reservation"), &detached_boot_bytes);
    if (!detached_boot_addr) {
        hos_log("detached window: boot reservation unavailable, continuing with stock output");
        return;
    }
    hos_log("detached window: boot reserved %llu guest bytes", (unsigned long long)detached_boot_bytes);
    detached_boot_thread = GetCurrentThreadId();
    detached_original = h2g(win);
    __atomic_store_n(&detached_idle_enabled, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&detached_ui_state, OUTPUT_IDLE, __ATOMIC_RELEASE);
}

/* (longshot) present.preAcquire: the preview's publication and its way back, above */
int hos_site_present_pre_acquire(Ctx *A64_NOESC c) {
    nvn_detached_pre_acquire(c);
    return 0;
}

/* (longshot) present.windowMade (replace of f_8114e4f0's `blr x8` to nvnWindowInitialize, x0 the window, x19 its owner):
   the call made, then a window made of three 1280x720 textures records its owner, for the preview's swap */
int hos_site_present_window_made(Ctx *A64_NOESC c) {
    const uint64_t window = c->x[0], owner = c->x[19];
    hos_game_icall(c, c->x[8]);
    const nvn_win *win = window ? hos_guest_range(window, sizeof *win) : NULL;
    if ((uint32_t)c->x[0] == 1 && win && win->magic == NVN_MAGIC('W', 'I', 'N', 'D')) detached_probe_capture(c, owner, win);
    return 0;
}

static int detached_probe_stage(Ctx *c, const nvn_win *source) {
    if (source->ntex != 3 || source->active != 3) return 0;
    const nvn_pool *old_pool = win_tex(source, 0)->pool;
    if (!old_pool || old_pool->magic != NVN_MAGIC('P', 'O', 'O', 'L') || old_pool->mem != old_pool->gpu ||
        old_pool->flags != 0x21 || old_pool->size != 11796480) return 0;
    nvn_texdesc desc[3];
    uint64_t offsets[3], bytes = 0;
    for (int i = 0; i < 3; ++i) {
        const nvn_tex *t = win_tex(source, i);
        if (t->pool != old_pool || t->d.width != 1280 || t->d.height != 720 || t->d.format != NVN_FORMAT_RGBA8 ||
            t->d.target != NVN_TEXTURE_TARGET_2D || t->d.depth != 1 || t->d.levels != 1 || t->d.flags != 1 ||
            t->d.samples > 1 || t->d.pkg_block_h || !t->serial) return 0;
        desc[i] = t->d;
        desc[i].width = 1024;
        desc[i].height = 576;
        nvn_texlayout layout;
        nvn_tex_layout(&desc[i], &layout);
        bytes = (bytes + layout.align - 1) & ~((uint64_t)layout.align - 1);
        offsets[i] = bytes;
        bytes += layout.size;
    }
    bytes = (bytes + 4095) & ~4095ULL;
    const uint64_t addr = detached_boot_addr, total = bytes + 4096;
    if (total > detached_boot_bytes || !hos_mem_mapped(addr, total) ||
        (addr < old_pool->mem + old_pool->size && old_pool->mem < addr + total)) return 0;
    detached_window *trial = hos_guest_range(addr, total);
    if (!trial) return 0;

    const Ctx saved = *c;
    hos_guest_fill(addr, 0, sizeof *trial);
    trial->pool_builder.mem = addr + 4096;
    trial->pool_builder.size = bytes;
    trial->pool_builder.flags = old_pool->flags;
    c->x[0] = h2g(&trial->pool);
    c->x[1] = h2g(&trial->pool_builder);
    n_nvnMemoryPoolInitialize(c, &detached_descriptor_only);
    if (!c->x[0]) goto refused;
    for (int i = 0; i < 3; ++i) {
        trial->tex_builder.d = desc[i];
        trial->tex_builder.pool = &trial->pool;
        trial->tex_builder.off = offsets[i];
        trial->win_builder.tex[i] = h2g(&trial->textures[i]);
        c->x[0] = trial->win_builder.tex[i];
        c->x[1] = h2g(&trial->tex_builder);
        n_nvnTextureInitialize(c, &detached_descriptor_only);
        if (!c->x[0]) goto refused;
        trial->textures[i].output_preview = (uint8_t)(i + 1);
    }
    trial->win_builder.ntex = 3;
    trial->win_builder.interval = source->interval;
    c->x[0] = h2g(&trial->window);
    c->x[1] = h2g(&trial->win_builder);
    n_nvnWindowInitialize(c, NULL);
    if (!c->x[0]) goto refused;
    c->x[0] = h2g(&trial->window);
    c->x[1] = c->x[2] = 0;
    c->x[3] = 1024;
    c->x[4] = 576;
    n_nvnWindowSetCrop(c, NULL);
    if (!rx_output_preview_stage(trial->textures)) goto refused;

    hos_gpu_track(trial->pool.gpu, trial->pool.size, 1);
    for (int i = 0; i < 3; ++i) {
        live_put(&trial->textures[i]);
        rx_nvn_texture_created(&trial->textures[i]);
    }
    detached_old_window = h2g(source);
    detached_candidate = trial;
    detached_activate_until = hos_now_ns() + 2000000000LL;
    *c = saved;
    hos_log("detached activation: queued serial %llu", (unsigned long long)trial->textures[0].serial);
    return 1;

refused:
    *c = saved;
    return 0;  /* The reserved descriptors were never registered. */
}

int nvn_output_preview_request(uint32_t width, uint32_t height) {
    if (width != 1024 || height != 576) return 0;
    int idle = OUTPUT_IDLE;
    return __atomic_compare_exchange_n(&detached_ui_state, &idle, OUTPUT_REQUESTED, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

/* The guest's applet poll runs on the allocating thread even with a separate Presentation Thread. */
void nvn_output_preview_poll(Ctx *c) {
    if (!__atomic_load_n(&detached_idle_enabled, __ATOMIC_ACQUIRE) || GetCurrentThreadId() != detached_boot_thread) return;
    if (detached_candidate && !detached_published &&
        (hos_now_ns() >= detached_activate_until ||
         rx_output_trial_phase(detached_candidate->textures[0].serial, 0) == OUTPUT_TRIAL_EXPIRED)) {
        detached_retired = detached_candidate;
        detached_candidate = NULL;
        hos_log("detached activation: refused before publication");
    }
    if (detached_retired) {
        const Ctx saved = *c;
        if (!detached_retired_serial) {
            detached_retired_serial = detached_retired->textures[2].serial;
            for (int i = 0; i < 3; ++i) {
                c->x[0] = h2g(&detached_retired->textures[i]);
                n_nvnTextureFinalize(c, NULL);
            }
            *c = saved;
            return;
        }
        if (!rx_output_preview_retired(detached_retired_serial)) return;
        c->x[0] = h2g(&detached_retired->pool);
        n_nvnMemoryPoolFinalize(c, NULL);
        *c = saved;
        detached_retired = NULL;
        detached_retired_serial = 0;
        if (hos_mem_mapped(detached_owner, 0xc9) && recomp_load64(c, detached_owner + 0x70) == detached_original &&
            !recomp_load8(c, detached_owner + 0xc8))
            __atomic_store_n(&detached_ui_state, OUTPUT_IDLE, __ATOMIC_RELEASE);
        hos_log("detached activation: released trial storage");
    }
    int requested = OUTPUT_REQUESTED;
    if (!__atomic_compare_exchange_n(&detached_ui_state, &requested, OUTPUT_UNAVAILABLE, 0,
                                     __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    const nvn_win *win = hos_guest_range(detached_original, sizeof *win);
    if (!win || !hos_mem_mapped(detached_original, sizeof *win) || win->magic != NVN_MAGIC('W', 'I', 'N', 'D') ||
        !hos_mem_mapped(detached_owner, 0xc9) || recomp_load64(c, detached_owner + 0x70) != detached_original ||
        recomp_load8(c, detached_owner + 0xc8)) return;  /* The stock window was rebuilt. */
    if (!detached_probe_stage(c, win)) {
        __atomic_store_n(&detached_ui_state, OUTPUT_IDLE, __ATOMIC_RELEASE);
        hos_log("detached window: requested stage did not qualify");
    }
}

/* ---- XC3 render resolution / dynamic resolution ----------------------------
   XC3 3.0.0's own 3D resolution is picked by sub_80FECAA0/sub_80FEC8A0 (the dynamic-resolution controller and its
   scale table), and sub_810992B0 applies the resulting scale to the view's render targets.  Longshot's Graphics rows
   are read from the settings snapshot (game_settings) and applied to the live XC3 controller at the present boundary:
     - Render resolution Auto (resolution == 0): the game's own dynamic-resolution controller runs as shipped.
     - A fixed percentage (1..9): the controller is frozen at level 0 and the scale source it reads is set to the
       chosen share of the base 3D size (the ladder table / object maximum / mode-3 table).
   The original values are saved once and put back when Auto is selected again. Only build d93b70bc (XC3 3.0.0) and a
   validated object/table layout are touched. */
#define XC3_BUILD_PREFIX "d93b70bc"
#define XC3_RES_GLOBAL_PTR 0x81B608C0ULL  /* qword pointer to XC3's global graphics/render manager (qword_81B608C0) */
#define XC3_RES_DYN_OFF 2896u             /* G->+2896: the dynamic-resolution object (sub_80FECAA0's a1) */
#define XC3_RES_LADDER1_VA 0x8150D08CULL  /* mode 1/2 ladder: 1.3333, 1.2667, 1.1667, 1.0667, 1.0, 1.0 */
#define XC3_RES_LADDER2_VA 0x8150D0A4ULL  /* other-mode ladder: 0.6667, 0.6333, 0.5833, 0.5333, 0.5, 0.5 */
#define XC3_RES_MODE3_VA 0x814FAB40ULL    /* mode 3 heights: 900, 864, 786, 720, 648, 630, 590, 540 */
#define XC3_RES_PLATFORM_PTR_VA 0x81B2CA28ULL /* *off_7101ACAC98: graphics platform manager */
#define XC3_RES_PLATFORM_MODES_OFF 24184u     /* platform->upscaler mode table holder */
#define XC3_RES_MODE_STRIDE 528u              /* one upscaler mode record */
#define XC3_RES_MODE_NUM_OFF 1332u            /* numerator byte read by sub_71011BE300 */
#define XC3_RES_MODE_DEN_OFF 1333u            /* denominator byte */

typedef struct {
    int saved;            /* the dynamic-resolution object's fields below were saved from d */
    int tables_saved;     /* ladder1[0], ladder2[0] and mode3 table originals were saved */
    int applied;          /* 0 none/auto, else the applied percent */
    uint64_t d;           /* the dynamic-resolution object the originals came from */
    float orig_max;       /* D+0x1C: the scale maximum/base of sub_80FEC8A0 */
    float orig_min;       /* D+0x24: the scale minimum (the step is (max-min)/5 at D+0x34) */
    float orig_l1;        /* ladder1[0] */
    float orig_l2;        /* ladder2[0] */
    uint8_t orig_active;  /* D+0: the controller's active byte */
    int orig_freeze;      /* byte D+0x50 */
    int orig_level, orig_hold; /* D+0x40, D+0x44 */
    int robj_n;           /* render objects (G+424[]) whose scale-path fields were overridden */
    uint64_t robj_addr[8];
    uint8_t robj_orig_aa[8];      /* render_obj+0xAAE: use the resolution object's scale */
    float robj_orig_fb4[8];       /* render_obj+0xAB4 */
    float robj_orig_fb8[8];       /* render_obj+0xAB8 */
    int cfg_n;            /* render config objects (G+2880) whose flags were overridden */
    uint64_t cfg_addr[8];
    uint32_t cfg_orig_flags[8];   /* config+0x50 flags */
    int mode3_saved;
    uint64_t mode3_va;
    float orig_mode3;
    int v5_saved;         /* Gfx+6440: the quality render-scale ratio (0.333..1.0) */
    uint64_t v5_gfx;
    float orig_v5;
    float v5_written;     /* the value our last tick wrote (a game write differs when cur is neither this nor orig) */
    int v5_written_valid;
    int mode_n;           /* platform upscaler mode records whose ratio was overridden */
    uint64_t mode_addr[8];
    uint8_t mode_orig_num[8];
    uint8_t mode_orig_den[8];
    uint8_t mode_wr_num[8];       /* the ratio our last tick wrote to each record */
    uint8_t mode_wr_den[8];
    uint8_t mode_wr_valid[8];
} xc3_res_patch;
static xc3_res_patch xc3_res;

/* Both helpers check the address lies in mapped guest memory (hos_mem_region), not just inside the 39-bit window:
   a null pointer plus a field offset (e.g. 0 + 0xB50) is inside the window but its page is not committed. */
static int xc3_rd(uint64_t va, void *out, size_t n) {
    if (!hos_mem_region(va, n)) return 0;
    memcpy(out, GP(va), n);
    return 1;
}
static int xc3_wr(uint64_t va, const void *in, size_t n) {
    if (!hos_mem_region(va, n)) return 0;
    void *p = GP(va);
    memcpy(p, in, n);
    HOS_WRITTEN(p, n);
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
    static const int kPercent[] = {0, 100, 75, 67, 50, 58, 33, 42, 83, 92};
    return row > 0 && row < (int)(sizeof kPercent / sizeof kPercent[0]) ? kPercent[row] : 0;
}
/* sub_80FEC8A0's mode 3 formula, reduced to level 0 (the frozen level) */
static float xc3_mode3_result(float v13, int v16) {
    float v14 = v13 * 0.5f;
    int v15 = (int)(v13 - v13 * 0.5f);
    int q = v15 / (v16 + 5);
    int a = ((-q) & 3) + q;
    return ((float)(a * 4) + 4.0f + v14) / 1080.0f;
}
static float xc3_mode3_solve(float want, int v16) {
    float lo = 0.0f, hi = 4096.0f;
    for (int i = 0; i < 40; i++) {
        float mid = (lo + hi) * 0.5f;
        if (xc3_mode3_result(mid, v16) < want) lo = mid; else hi = mid;
    }
    return (lo + hi) * 0.5f;
}
static void xc3_res_track_robj(uint64_t p) {
    for (int i = 0; i < xc3_res.robj_n; i++) if (xc3_res.robj_addr[i] == p) return;
    if (xc3_res.robj_n >= 8 || !hos_mem_region(p, 0xAC4)) return;
    const int i = xc3_res.robj_n;
    if (!xc3_rd_u8(p + 0xAAE, &xc3_res.robj_orig_aa[i]) ||
        !xc3_rd_f32(p + 0xAB4, &xc3_res.robj_orig_fb4[i]) ||
        !xc3_rd_f32(p + 0xAB8, &xc3_res.robj_orig_fb8[i])) return;
    xc3_res.robj_addr[i] = p;
    xc3_res.robj_n++;
}
static void xc3_res_track_cfg(uint64_t p) {
    for (int i = 0; i < xc3_res.cfg_n; i++) if (xc3_res.cfg_addr[i] == p) return;
    if (xc3_res.cfg_n >= 8 || !hos_mem_region(p, 0x58)) return;
    const int i = xc3_res.cfg_n;
    if (!xc3_rd_u32(p + 80, &xc3_res.cfg_orig_flags[i])) return;
    xc3_res.cfg_addr[i] = p;
    xc3_res.cfg_n++;
}
static void xc3_res_restore(void) {
    if (xc3_res.saved && hos_mem_region(xc3_res.d, 0x54)) {
        xc3_wr_f32(xc3_res.d + 0x1C, xc3_res.orig_max);
        xc3_wr_f32(xc3_res.d + 0x24, xc3_res.orig_min);
        xc3_wr_u8(xc3_res.d, xc3_res.orig_active);
        xc3_wr_u8(xc3_res.d + 0x50, (uint8_t)xc3_res.orig_freeze);
        xc3_wr_i32(xc3_res.d + 0x40, xc3_res.orig_level);
        xc3_wr_i32(xc3_res.d + 0x44, xc3_res.orig_hold);
    }
    for (int i = 0; i < xc3_res.robj_n; i++) {
        const uint64_t p = xc3_res.robj_addr[i];
        if (!hos_mem_region(p, 0xAC4)) continue;
        xc3_wr_u8(p + 0xAAE, xc3_res.robj_orig_aa[i]);
        xc3_wr_f32(p + 0xAB4, xc3_res.robj_orig_fb4[i]);
        xc3_wr_f32(p + 0xAB8, xc3_res.robj_orig_fb8[i]);
    }
    for (int i = 0; i < xc3_res.cfg_n; i++)
        if (hos_mem_region(xc3_res.cfg_addr[i], 0x58)) xc3_wr_u32(xc3_res.cfg_addr[i] + 80, xc3_res.cfg_orig_flags[i]);
    if (xc3_res.tables_saved) {
        xc3_wr_f32(XC3_RES_LADDER1_VA, xc3_res.orig_l1);
        xc3_wr_f32(XC3_RES_LADDER2_VA, xc3_res.orig_l2);
        if (xc3_res.mode3_saved) xc3_wr_f32(xc3_res.mode3_va, xc3_res.orig_mode3);
    }
    if (xc3_res.v5_saved && hos_mem_region(xc3_res.v5_gfx, 6444))
        xc3_wr_f32(xc3_res.v5_gfx + 6440, xc3_res.orig_v5);
    xc3_res.v5_written_valid = 0;
    for (int i = 0; i < xc3_res.mode_n; i++) {
        if (!hos_mem_region(xc3_res.mode_addr[i], 2)) continue;
        xc3_wr_u8(xc3_res.mode_addr[i], xc3_res.mode_orig_num[i]);
        xc3_wr_u8(xc3_res.mode_addr[i] + 1, xc3_res.mode_orig_den[i]);
    }
    memset(xc3_res.mode_wr_valid, 0, sizeof xc3_res.mode_wr_valid);
    xc3_res.mode_n = 0;
    xc3_res.saved = 0;
    xc3_res.tables_saved = 0;
    xc3_res.mode3_saved = 0;
    xc3_res.v5_saved = 0;
    xc3_res.robj_n = 0;
    xc3_res.cfg_n = 0;
}
static void xc3_res_state_log(uint64_t g, uint64_t d, int percent, int quality, int upscale, int mode, float v5) {
    uint8_t act = 0, freeze = 0;
    int32_t lvl = -1, hold = -1, mode_res = -1;
    float mx = 0, mn = 0, outx = 0, outy = 0;
    xc3_rd_u8(d, &act);
    xc3_rd_u8(d + 0x50, &freeze);
    xc3_rd_i32(d + 0x40, &lvl);
    xc3_rd_i32(d + 0x44, &hold);
    xc3_rd_i32(d + 0x4C, &mode_res);
    xc3_rd_f32(d + 0x1C, &mx);
    xc3_rd_f32(d + 0x24, &mn);
    xc3_rd_f32(d + 0x2C, &outx);
    xc3_rd_f32(d + 0x30, &outy);
    uint64_t cfg = 0;
    xc3_rd_u64(g + 2880, &cfg);
    uint32_t cflags = 0;
    int cw = 0, ch = 0, cbw = 0, cbh = 0, csw = 0, csh = 0, c2w = 0, c2h = 0;
    if (cfg && hos_mem_region(cfg, 0x58)) {
        xc3_rd_u32(cfg + 80, &cflags);
        xc3_rd_i32(cfg + 24, &cw); xc3_rd_i32(cfg + 28, &ch);
        xc3_rd_i32(cfg + 40, &cbw); xc3_rd_i32(cfg + 44, &cbh);
        xc3_rd_i32(cfg + 52, &csw); xc3_rd_i32(cfg + 56, &csh);
        xc3_rd_i32(cfg + 60, &c2w); xc3_rd_i32(cfg + 64, &c2h);
    }
    int32_t v32 = -1;
    float s50 = 0, s51 = 0, s52 = 0, s53 = 0;
    xc3_rd_i32(g + 19056, &v32);
    xc3_rd_f32(g + 19256, &s50); xc3_rd_f32(g + 19260, &s51);
    xc3_rd_f32(g + 19264, &s52); xc3_rd_f32(g + 19268, &s53);
    uint64_t r0 = 0, r1 = 0;
    xc3_rd_u64(g + 424, &r0);
    xc3_rd_u64(g + 432, &r1);
    uint8_t aa0 = 0, aa1 = 0;
    float fb40 = 0, fb80 = 0, sc0x = 0, sc0y = 0, fb41 = 0, fb81 = 0, sc1x = 0, sc1y = 0;
    int32_t st0 = -1, st1 = -1;
    if (r0 && hos_mem_region(r0, 0xB00)) {
        xc3_rd_u8(r0 + 0xAAE, &aa0);
        xc3_rd_f32(r0 + 0xAB4, &fb40); xc3_rd_f32(r0 + 0xAB8, &fb80);
        xc3_rd_f32(r0 + 0xABC, &sc0x); xc3_rd_f32(r0 + 0xAC0, &sc0y);
        xc3_rd_i32(r0 + 0xAF8, &st0);
    }
    if (r1 && hos_mem_region(r1, 0xB00)) {
        xc3_rd_u8(r1 + 0xAAE, &aa1);
        xc3_rd_f32(r1 + 0xAB4, &fb41); xc3_rd_f32(r1 + 0xAB8, &fb81);
        xc3_rd_f32(r1 + 0xABC, &sc1x); xc3_rd_f32(r1 + 0xAC0, &sc1y);
        xc3_rd_i32(r1 + 0xAF8, &st1);
    }
    hos_log("nvn: XC3 res state: %d%% quality %d upscale %d mode %d v5 %.3f; D act %u max %.4f min %.4f out %.4f %.4f lvl %d hold %d freeze %u mres %d; G mode %d s50 %.3f %.3f s52 %.3f %.3f; cfg 0x%llx flags 0x%x dims %dx%d base %dx%d src %dx%d dst %dx%d; r0 0x%llx aa %u fb %.3f %.3f sc %.4f %.4f st %d; r1 0x%llx aa %u fb %.3f %.3f sc %.4f %.4f st %d",
            percent, quality, upscale, mode, (double)v5, act, (double)mx, (double)mn, (double)outx, (double)outy,
            lvl, hold, freeze, mode_res, v32, (double)s50, (double)s51, (double)s52, (double)s53,
            (unsigned long long)cfg, cflags, cw, ch, cbw, cbh, csw, csh, c2w, c2h,
            (unsigned long long)r0, aa0, (double)fb40, (double)fb80, (double)sc0x, (double)sc0y, st0,
            (unsigned long long)r1, aa1, (double)fb41, (double)fb81, (double)sc1x, (double)sc1y, st1);
    int c3aw = 0, c3ah = 0;
    if (cfg && hos_mem_region(cfg, 0x58)) {
        xc3_rd_i32(cfg + 32, &c3aw); xc3_rd_i32(cfg + 36, &c3ah);
    }
    uint8_t u117876 = 0, u117878 = 0;
    xc3_rd_u8(g + 117876, &u117876);
    xc3_rd_u8(g + 117878, &u117878);
    uint64_t gfx = 0, qobj = 0;
    int g6400 = -1, g6416 = -1, g6420 = 0, g6424 = 0;
    int q24 = 0, q28 = 0, q32 = 0, q48 = 0, q52 = 0, q56 = 0, q60 = 0;
    xc3_rd_u64(g + 120, &gfx);
    if (gfx && hos_mem_region(gfx, 6444)) {
        xc3_rd_i32(gfx + 6400, &g6400);
        xc3_rd_i32(gfx + 6416, &g6416);
        xc3_rd_i32(gfx + 6420, &g6420);
        xc3_rd_i32(gfx + 6424, &g6424);
        xc3_rd_u64(gfx + 6432, &qobj);
        if (qobj && hos_mem_region(qobj, 68)) {
            xc3_rd_i32(qobj + 24, &q24); xc3_rd_i32(qobj + 28, &q28);
            xc3_rd_i32(qobj + 32, &q32); xc3_rd_i32(qobj + 48, &q48);
            xc3_rd_i32(qobj + 52, &q52); xc3_rd_i32(qobj + 56, &q56);
            xc3_rd_i32(qobj + 60, &q60);
        }
    }
    float rsharp = 0, rin0 = 0, rin1 = 0, rcp0 = 0, rcp1 = 0;
    int32_t rstage0 = -1;
    if (r0 && hos_mem_region(r0, 0xB10)) {
        xc3_rd_f32(r0 + 2776, &rsharp);
        xc3_rd_f32(r0 + 2792, &rin0); xc3_rd_f32(r0 + 2796, &rin1);
        xc3_rd_f32(r0 + 2800, &rcp0); xc3_rd_f32(r0 + 2804, &rcp1);
        xc3_rd_i32(r0 + 2808, &rstage0);
    }
    float ga0 = 0, ga4 = 0, ga8 = 0, gac0 = 0, gac1 = 0, ge8 = 0, gec = 0, gf0 = 0, gf4 = 0;
    const uint64_t gb = g + 0x4000;
    if (hos_mem_region(gb + 0xAB0, 0x044) && hos_mem_region(gb + 0xAE8, 0x010)) {
        xc3_rd_f32(gb + 0xAB0, &ga0);
        xc3_rd_f32(gb + 0xAB4, &ga4);
        xc3_rd_f32(gb + 0xAB8, &ga8);
        xc3_rd_f32(gb + 0xABC, &gac0);
        xc3_rd_f32(gb + 0xAC0, &gac1);
        xc3_rd_f32(gb + 0xAE8, &ge8);
        xc3_rd_f32(gb + 0xAEC, &gec);
        xc3_rd_f32(gb + 0xAF0, &gf0);
        xc3_rd_f32(gb + 0xAF4, &gf4);
    }
    uint64_t plat = 0, modes = 0, mtable = 0;
    int32_t mode_count = 0;
    uint8_t mnum = 0, mden = 0;
    if (xc3_rd_u64(XC3_RES_PLATFORM_PTR_VA, &plat) && plat &&
        xc3_rd_u64(plat + XC3_RES_PLATFORM_MODES_OFF, &modes) && modes &&
        xc3_rd_u64(modes, &mtable) && mtable) {
        xc3_rd_i32(modes + 16, &mode_count);
        if (mode_res >= 0 && mode_res <= 32) {
            const uint64_t a = mtable + (uint64_t)mode_res * XC3_RES_MODE_STRIDE + XC3_RES_MODE_NUM_OFF;
            xc3_rd_u8(a, &mnum); xc3_rd_u8(a + 1, &mden);
        }
    }
    float g1928 = 0.0f;
    int g18b0 = 0, g18b4 = 0, g1eb8 = 0, g2808 = 0;
    xc3_rd_f32(g + 6440, &g1928);
    xc3_rd_i32(g + 6320, &g18b0); xc3_rd_i32(g + 6324, &g18b4);
    xc3_rd_i32(g + 7864, &g1eb8);
    xc3_rd_i32(g + 10248, &g2808);
    uint64_t gsub = 0, gstate = 0, groot = 0;
    float q1928 = 0.0f, r1928 = 0.0f;
    int q18b0 = 0, q18b4 = 0, q1eb8 = 0, q2808 = 0;
    int r18b0 = 0, r18b4 = 0, r1eb8 = 0, r2808 = 0;
    if (xc3_rd_u64(g + 0xF0, &gsub) && gsub && xc3_rd_u64(gsub + 0x2978, &gstate) && gstate &&
        hos_mem_region(gstate, 0x2810)) {
        xc3_rd_f32(gstate + 0x1928, &q1928);
        xc3_rd_i32(gstate + 0x18B0, &q18b0); xc3_rd_i32(gstate + 0x18B4, &q18b4);
        xc3_rd_i32(gstate + 0x1EB8, &q1eb8);
        xc3_rd_i32(gstate + 0x2808, &q2808);
    }
    if (xc3_rd_u64(g + 0x70, &groot) && groot && hos_mem_region(groot, 0x2810)) {
        xc3_rd_f32(groot + 0x1928, &r1928);
        xc3_rd_i32(groot + 0x18B0, &r18b0); xc3_rd_i32(groot + 0x18B4, &r18b4);
        xc3_rd_i32(groot + 0x1EB8, &r1eb8);
        xc3_rd_i32(groot + 0x2808, &r2808);
    }
    hos_log("nvn: XC3 res detail: cfg out %dx%d; G117876 %u G117878 %u; gfx6400 %d g6416 %d g6420 %dx%d q 0x%llx q24/28/32 %d/%d/%d dims %dx%d/%dx%d; G+1928 %.4f G+18b0/b4 %d/%d G+1eb8 %d G+2808 %d; gsub 0x%llx gstate 0x%llx q+1928 %.4f q+18b0/b4 %d/%d q+1eb8 %d q+2808 %d; root 0x%llx root+1928 %.4f root+18b0/b4 %d/%d root+1eb8 %d root+2808 %d; r0 sharp %.3f scaleIn %.3f %.3f copy %.3f %.3f st %d; g4000 %.3f/%.3f/%.3f/%.3f/%.3f sec %.3f/%.3f/%.3f/%.3f; r0sec %.3f/%.3f/%.3f/%.3f; mode %d %u/%u n %d",
            c3aw, c3ah, u117876, u117878, g6400, g6416, g6420, g6424,
            (unsigned long long)qobj, q24, q28, q32, q48, q52, q56, q60,
            (double)g1928, g18b0, g18b4, g1eb8, g2808,
            (unsigned long long)gsub, (unsigned long long)gstate, (double)q1928, q18b0, q18b4, q1eb8, q2808,
            (unsigned long long)groot, (double)r1928, r18b0, r18b4, r1eb8, r2808,
            (double)rsharp, (double)rin0, (double)rin1, (double)rcp0, (double)rcp1, rstage0,
            (double)ga0, (double)ga4, (double)ga8, (double)gac0, (double)gac1,
            (double)ge8, (double)gec, (double)gf0, (double)gf4,
            (double)rin0, (double)rin1, (double)rcp0, (double)rcp1,
            mode_res, mnum, mden, mode_count);
}
static void xc3_render_resolution_tick(void) {
    extern uint32_t hos_output_size(int height);
    if (strncmp(hos_main_build_id, XC3_BUILD_PREFIX, sizeof XC3_BUILD_PREFIX - 1)) return;
    const int row = HOS_SETTING(resolution, 0);
    const int percent = xc3_res_percent(row);
    if (percent == 0) {
        if (xc3_res.applied != 0) {
            xc3_res_restore();
            xc3_res.applied = 0;
            hos_log("nvn: XC3 render resolution: dynamic (game-controlled, Render resolution Auto)");
        }
        return;
    }
    uint64_t g = 0, d = 0;
    /* The global pointer at 0x81B608C0 is set by XC3's graphics init, after the first present: a null (or not yet
       mapped) manager object means the game has not built it yet, so leave the state alone until it has. */
    if (!xc3_rd_u64(XC3_RES_GLOBAL_PTR, &g) || !g || !hos_mem_region(g, XC3_RES_DYN_OFF + 8)) return;
    if (!xc3_rd_u64(g + XC3_RES_DYN_OFF, &d) || !d || !hos_mem_region(d, 0x54)) return;
    float l1 = 0, l2 = 0;
    if (!xc3_res.tables_saved) {
        if (!xc3_rd_f32(XC3_RES_LADDER1_VA, &l1) || !xc3_rd_f32(XC3_RES_LADDER2_VA, &l2)) return;
        /* only the XC3 3.0.0 tables: a foreign game at the same address is left alone */
        if (l1 < 1.2f || l1 > 1.5f || l2 < 0.6f || l2 > 0.72f) return;
        xc3_res.orig_l1 = l1;
        xc3_res.orig_l2 = l2;
        xc3_res.tables_saved = 1;
    }
    if (xc3_res.saved && xc3_res.d != d) xc3_res.saved = 0;   /* a replaced object: do not write a stale one */
    if (!xc3_res.saved) {
        uint8_t freeze = 0, active = 0;
        if (!xc3_rd_f32(d + 0x1C, &xc3_res.orig_max) || !xc3_rd_f32(d + 0x24, &xc3_res.orig_min) ||
            !xc3_rd_u8(d, &active) || !xc3_rd_u8(d + 0x50, &freeze) ||
            !xc3_rd_i32(d + 0x40, &xc3_res.orig_level) || !xc3_rd_i32(d + 0x44, &xc3_res.orig_hold)) return;
        xc3_res.orig_active = active;
        xc3_res.orig_freeze = freeze;
        xc3_res.d = d;
        xc3_res.saved = 1;
    }
    const float pct_want = (float)percent / 100.0f;
    float want = pct_want;
    uint8_t rnum = (uint8_t)percent, rden = 100;
    uint64_t gfx = 0;
    if (!xc3_rd_u64(g + 120, &gfx) || !gfx || !hos_mem_region(gfx, 6444)) gfx = 0;
    uint8_t quality = 0;
    xc3_rd_u8(g + 117860, &quality);
    int mode = 0;
    float v5 = 0.5f;
    if (quality == 1 && gfx) {
        xc3_rd_i32(gfx + 6412, &mode);
        float q = 0.5f;
        if (xc3_rd_f32(gfx + 6440, &q)) v5 = q;
    }
    /* sub_7100FF0000(G): whether the renderer takes its upscaling path (G+19276 == 1 and Gfx->6288->632 bit 0). */
    int upscale = 0;
    uint8_t u16 = 0;
    uint64_t up = 0;
    uint8_t upb = 0;
    if (gfx && xc3_rd_u8(g + 19276, &u16) && u16 == 1 && xc3_rd_u64(gfx + 6288, &up) && up &&
        hos_mem_region(up, 633) && xc3_rd_u8(up + 632, &upb) && (upb & 1)) upscale = 1;

    /* The fixed percentage is of the output_res size (the window's output resolution), not of XC3's
       BaseResolution: in quality mode the 3D base (cfg+40/44) is 1.5x the output (3840x2160 at a
       2560x1440 output), so a 100% scale of 1.0 rendered 3840x2160 instead of 2560x1440. Scale relative
       to the base so 100% is the output size (2560x1440: want 2560/3840 = 2/3) and every lower
       percentage keeps that proportion. */
    if (quality == 1) {
        uint64_t rcfg = 0;
        int base_w = 0, base_h = 0;
        if (xc3_rd_u64(g + 2880, &rcfg) && rcfg && hos_mem_region(rcfg, 0x48) &&
            xc3_rd_i32(rcfg + 40, &base_w) && xc3_rd_i32(rcfg + 44, &base_h) && base_w > 0 && base_h > 0) {
            const uint32_t out_w = hos_output_size(0), out_h = hos_output_size(1);
            if (out_w && out_h) {
                const float rx = (float)out_w / (float)base_w;
                const float ry = (float)out_h / (float)base_h;
                const float fit = rx < ry ? rx : ry;
                if (fit > 0.0f) want = pct_want * fit;
            }
        }
        /* The upscaler mode record's num/den bytes: the smallest fraction close to want. */
        float best_err = 1e9f;
        int bn = 0, bd = 0;
        for (int d2 = 1; d2 <= 200; d2++) {
            const int n2 = (int)(want * (float)d2 + 0.5f);
            if (n2 < 1 || n2 > 255) continue;
            const float v = (float)n2 / (float)d2;
            const float e = v > want ? v - want : want - v;
            if (e < best_err - 1e-7f) { best_err = e; bn = n2; bd = d2; }
        }
        if (bn && bd) { rnum = (uint8_t)bn; rden = (uint8_t)bd; }
    }

    /* Gfx+0x1928 is the quality render-scale ratio (0.333 in quality mode 1 here). sub_7100FCC850 uses it for
       modes 1/2, sub_7100FEB640 derives its s50/s52 view scales from it, and sub_71012345A0 copies it into a
       post-process UBO. Patching only the ladders/D moves the render targets; leaving this ratio at the old
       upscaler size keeps half-res effect coordinates and screen-space effects sized for the old target. */
    if (gfx) {
        float cur = 0;
        if (xc3_rd_f32(gfx + 6440, &cur)) {
            if (!xc3_res.v5_saved || xc3_res.v5_gfx != gfx) {
                xc3_res.v5_gfx = gfx;
                xc3_res.orig_v5 = cur;
                xc3_res.v5_saved = 1;
            } else if (cur != want && !(xc3_res.v5_written_valid && cur == xc3_res.v5_written) &&
                       cur != xc3_res.orig_v5) {
                xc3_res.orig_v5 = cur;   /* the game changed quality mode while fixed */
            }
            if (cur != want) xc3_wr_f32(gfx + 6440, want);
            xc3_res.v5_written = want;
            xc3_res.v5_written_valid = 1;
            v5 = want;
        }
    }

    /* sub_7100FCCD30 (Gfx+6420/6424 and the Gfx+6432 object's render size) and sub_7101080D00's target set
       read the upscaler's mode ratio through sub_7100FBB4B0 (sub_71011BE300's byte pair at +1332/+1333).  That
       ratio stayed at the upscaler's old 1/2 while the rest of the 3D set followed the fixed percentage, so
       the lighting/effect targets (slots 75..78) and the Gfx+6432 object kept the old size.  Keep the active
       mode record (and mode 7, which sub_7101080D00 selects from the frozen level table) at the chosen share. */
    uint64_t plat = 0, modes = 0, mode_table = 0;
    if (xc3_rd_u64(XC3_RES_PLATFORM_PTR_VA, &plat) && plat &&
        xc3_rd_u64(plat + XC3_RES_PLATFORM_MODES_OFF, &modes) && modes &&
        xc3_rd_u64(modes, &mode_table) && mode_table) {
        int32_t mode_count = 0, cur_mode = 7;
        xc3_rd_i32(modes + 16, &mode_count);
        if (!xc3_rd_i32(d + 0x4C, &cur_mode)) cur_mode = 7;
        const int wanted[2] = { cur_mode, 7 };
        for (int k = 0; k < 2; k++) {
            if (k == 1 && wanted[0] == 7) continue;
            const int m = wanted[k];
            if (m < 0 || m > 32 || (mode_count > 0 && m >= mode_count)) continue;
            const uint64_t addr = mode_table + (uint64_t)m * XC3_RES_MODE_STRIDE + XC3_RES_MODE_NUM_OFF;
            uint8_t num = 0, den = 0;
            if (!xc3_rd_u8(addr, &num) || !xc3_rd_u8(addr + 1, &den) || den == 0) continue;
            int idx = -1;
            for (int i = 0; i < xc3_res.mode_n; i++) if (xc3_res.mode_addr[i] == addr) { idx = i; break; }
            if (idx < 0) {
                if (xc3_res.mode_n >= 8) continue;
                idx = xc3_res.mode_n++;
                xc3_res.mode_addr[idx] = addr;
                xc3_res.mode_orig_num[idx] = num;
                xc3_res.mode_orig_den[idx] = den;
                xc3_res.mode_wr_valid[idx] = 0;
            } else if ((num != rnum || den != rden) &&
                       !(xc3_res.mode_wr_valid[idx] && num == xc3_res.mode_wr_num[idx] && den == xc3_res.mode_wr_den[idx]) &&
                       (num != xc3_res.mode_orig_num[idx] || den != xc3_res.mode_orig_den[idx])) {
                xc3_res.mode_orig_num[idx] = num;   /* the game changed modes while fixed */
                xc3_res.mode_orig_den[idx] = den;
            }
            if (num != rnum) xc3_wr_u8(addr, rnum);
            if (den != rden) xc3_wr_u8(addr + 1, rden);
            xc3_res.mode_wr_num[idx] = rnum;
            xc3_res.mode_wr_den[idx] = rden;
            xc3_res.mode_wr_valid[idx] = 1;
        }
    }

    static long long ticks;
    const int loud = xc3_res.applied != percent || (++ticks % 300) == 0;
    if (loud) xc3_res_state_log(g, d, percent, quality, upscale, mode, v5);

    /* sub_80FEC8A0 uses one of three scale sources depending on XC3's quality mode; patch all three so no mode
       keeps the old fixed size. Level 0 is frozen below so only entry 0 matters. */
    xc3_wr_f32(XC3_RES_LADDER2_VA, want);
    float factor = 1.0f;
    if (quality == 1 && gfx) {
        if (mode == 1 || mode == 2) {
            factor = v5 * 0.75f;
            xc3_wr_f32(XC3_RES_LADDER1_VA, factor > 1e-6f ? want / factor : want);
        } else if (mode == 3) {
            int v16 = 0;
            xc3_rd_i32(g + 117872, &v16);
            uint64_t qobj = 0;
            int idx = 0;
            if (xc3_rd_u64(gfx + 6432, &qobj) && qobj && xc3_rd_i32(qobj + 32, &idx) && idx >= 0 && idx < 8) {
                uint64_t va = XC3_RES_MODE3_VA + (uint64_t)idx * 4;
                if (!xc3_res.mode3_saved || xc3_res.mode3_va != va) {
                    float old = 0;
                    if (xc3_res.mode3_saved) xc3_wr_f32(xc3_res.mode3_va, xc3_res.orig_mode3);
                    if (xc3_rd_f32(va, &old)) {
                        xc3_res.mode3_va = va;
                        xc3_res.orig_mode3 = old;
                        xc3_res.mode3_saved = 1;
                    }
                }
                if (xc3_res.mode3_saved) xc3_wr_f32(va, xc3_mode3_solve(want, v16));
            }
        }
    } else {
        /* Without the quality rate tables sub_80FEC8A0 multiplies (max - step*level) by 0.5 when the upscaler is
           active, or leaves it alone; with level 0 frozen the result is factor * D+0x1C. */
        factor = upscale ? 0.5f : 1.0f;
    }
    if (factor < 0.05f) factor = 0.05f;
    /* With quality 1 sub_7100FCC850 either takes its mode table (already solved to want) or, when upscaling is
       off, uses D+0x1C directly; only the quality-0 path multiplies the stored maximum by 0.5. */
    const float max_want = (quality == 1) ? want : want / factor;
    xc3_wr_f32(d + 0x1C, max_want);
    xc3_wr_f32(d + 0x24, max_want);
    xc3_wr_u8(d, 1);
    xc3_wr_i32(d + 0x40, 0);
    xc3_wr_i32(d + 0x44, 0);
    uint8_t freeze = 0;
    if (!xc3_rd_u8(d + 0x50, &freeze)) return;
    xc3_wr_u8(d + 0x50, (uint8_t)(freeze | 1));

    /* sub_810992B0 only takes the resolution object's scale when render_obj+0xAAE is 1 and the view config asks
       for it (cfg+0x50 bit 0x100); otherwise it hardcodes 1.0 or 0.5 (dynamic resolution off in the game menu).
       Keep the object's path selected and make the fallback pair carry the chosen scale too. */
    uint64_t cfg = 0;
    if (xc3_rd_u64(g + 2880, &cfg) && cfg && hos_mem_region(cfg, 0x58)) {
        xc3_res_track_cfg(cfg);
        uint32_t flags = 0;
        if (xc3_rd_u32(cfg + 80, &flags)) xc3_wr_u32(cfg + 80, (flags & ~0x4u) | 0x100u);
    }
    for (int i = 0; i < 8; i++) {
        uint64_t p = 0;
        if (!xc3_rd_u64(g + 424 + (uint64_t)i * 8, &p) || !p || !hos_mem_region(p, 0xB00)) continue;
        xc3_res_track_robj(p);
        xc3_wr_u8(p + 0xAAE, 1);
        xc3_wr_f32(p + 0xAB4, want);
        xc3_wr_f32(p + 0xAB8, want);
    }
    /* sub_7101074950 copies Gfx+6420/6424 into the Gfx+6432 object's +56/+60 and resizes that object's RT
       (sub_710100FAAB00) only when its +48/+52 cache of cfg+24/28 changes.  When fixed rendering makes cfg's dims
       equal the ones the game had at start-up (50% of 3840x2160 is 1920x1080, also the start-up size), that check
       never fires: +56/+60 and the DLSS output / effect targets sized from them stay at their initial 8x8 and the
       3D picture is black.  Move +48 aside so the game refreshes them on its next frame. */
    if (quality == 1 && gfx) {
        uint64_t qobj = 0, cfgd = 0;
        int q28 = 0, q56 = 0, q60 = 0, gw = 0, gh = 0, cdw = 0;
        if (xc3_rd_u64(gfx + 6432, &qobj) && qobj && hos_mem_region(qobj, 68) &&
            xc3_rd_i32(qobj + 28, &q28) && q28 >= 1 && q28 <= 3 &&
            xc3_rd_i32(qobj + 56, &q56) && xc3_rd_i32(qobj + 60, &q60) &&
            xc3_rd_i32(gfx + 6420, &gw) && xc3_rd_i32(gfx + 6424, &gh) && gw > 8 && gh > 8 &&
            (q56 != gw || q60 != gh) &&
            xc3_rd_u64(g + 2880, &cfgd) && cfgd && hos_mem_region(cfgd, 0x58) &&
            xc3_rd_i32(cfgd + 24, &cdw) && cdw > 0) {
            xc3_wr_i32(qobj + 48, cdw + 1);
            static int logged_stale;
            if (logged_stale++ < 3)
                hos_log("nvn: XC3 res: Gfx+6432 size %dx%d is stale (want %dx%d), moved its cache to %d to refresh",
                        q56, q60, gw, gh, cdw + 1);
        }
    }
    if (xc3_res.applied != percent) {
        xc3_res.applied = percent;
        hos_log("nvn: XC3 render resolution: fixed %d%% (scale %.4f, max %.4f, factor %.3f, mode %d, upscale %d, dynamic level 0)",
                percent, (double)want, (double)max_want, (double)factor, mode, upscale);
    }
}

NV(nvnQueuePresentTexture) {
    /* (The engine's frame.limiterWait site is not present in this run's log; nvnQueuePresentTexture is an observed,
       once-per-present host entry and is the reliable fallback for driving the device check.) */
    xc3_render_resolution_tick();
    hos_audio_device_poke(c);
    nvn_win *o = (nvn_win *)P(1);
    const int i = I(2);
    if (i < 0 || i >= o->ntex) die("present of window texture %d", i);
    HOS_CHAIN(HOS_CHAIN_PRESENT, (uint64_t)i);
#ifdef TRACY_ENABLE
    HT_FRAME();   /* (LONGSHOT_TRACY: a frame ends where the game presents) */
    HT_ZONE(tz, "nvnQueuePresentTexture");
#endif
    const int trace = hos_vi_present_trace_enabled();
    int64_t phases[4] = {0};
    if (trace) phases[0] = hos_now_ns();
    held_flush();   /* (a present flushes the queue) */
    {
        const int away = hos_vcore_away();
        if (trace) phases[1] = hos_now_ns();
        uint64_t preview = 0;
        if (__atomic_load_n(&detached_idle_enabled, __ATOMIC_ACQUIRE)) {
            preview = __atomic_load_n(&detached_published_generation, __ATOMIC_ACQUIRE);
            if (o != &((const detached_window *)GP(detached_boot_addr))->window) preview = 0;
            detached_last_present_window = h2g(o);
            detached_last_present_generation = preview;
            detached_last_present_queue = detached_received_queue;
            detached_last_present_instance = detached_received_instance;
        }
        if (preview)
            rx_nvn_present_trial(win_tex(o, i), o->crop, preview);
        else
            rx_nvn_present(win_tex(o, i), o->crop);
        if (trace) phases[2] = hos_now_ns();
        if (away) hos_vcore_back();
        if (trace) phases[3] = hos_now_ns();
    }
    o->presents++;
    extern volatile LONG64 hos_present_count;   /* display.c */
    InterlockedIncrement64(&hos_present_count);
    hos_vi_native_presented(phases);
}

/* ---- NVN2 (mkw-recomp): what the Switch 2's NVN adds, as MKW uses it ---- */

/* program builders: {device, stage count, NVNshaderData* (16-byte entries)}; the program takes the stages at
   InitializeFromBuilder */
typedef struct { void *dev; int32_t n, pad; uint64_t data; } nvn_prog_builder;
NV(nvnProgramBuilderSetDefaults) { memset(P(0), 0, sizeof(nvn_prog_builder)); }
NV(nvnProgramBuilderSetDevice) { ((nvn_prog_builder *)P(0))->dev = P(1); }
NV(nvnProgramBuilderSetShaders) { ((nvn_prog_builder *)P(0))->n = I(1); ((nvn_prog_builder *)P(0))->data = U64(2); }
NV(nvnProgramInitializeFromBuilder) {
    const nvn_prog_builder *b = (const nvn_prog_builder *)P(1);
    nvn_prog *o = (nvn_prog *)P(0);
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('P', 'R', 'O', 'G');
    RET(b->data ? set_shaders(o, b->n, (const uint8_t *)gw(b->data, b->n > 0 && b->n <= 6 ? 16ull * (uint32_t)b->n : 0), 16) : 1);
}

/* command buffer modes the replay has no use for */
NV(nvnCommandBufferSetRecordingMode) {}
NV(nvnCommandBufferSetComputeOverlapMode) {}

/* Native images: the graphics system's display buffers (nn::gs), which the game's window textures are made from.
   The graphics system is not emulated (nn_gs.c: no handles), so a native image is a linear texture of the display's
   size in memory of its own, NVN_WINDOW_W x NVN_WINDOW_H; the replay presents it like any window texture. Builder:
   {device, format, permission, handle}. */
#define NVN_WINDOW_W 1920
#define NVN_WINDOW_H 1080
typedef struct { void *dev; int32_t format, permission; uint64_t handle; } nvn_native_image_builder;
typedef struct { uint32_t magic; int32_t format, width, height; uint64_t storage, size; } nvn_native_image;
NV(nvnNativeImageBuilderSetDefaults) {
    nvn_native_image_builder *b = (nvn_native_image_builder *)P(0);
    void *dev = b->dev;
    memset(b, 0, sizeof *b);
    b->dev = dev;
    b->format = NVN_FORMAT_RGBA8;
}
NV(nvnNativeImageBuilderSetDevice) { ((nvn_native_image_builder *)P(0))->dev = P(1); }
NV(nvnNativeImageBuilderSetFormat) { ((nvn_native_image_builder *)P(0))->format = I(1); }
NV(nvnNativeImageBuilderSetMemoryPermission) { ((nvn_native_image_builder *)P(0))->permission = I(1); }
NV(nvnNativeImageBuilderSetNativeImageHandle) { ((nvn_native_image_builder *)P(0))->handle = U64(1); }
NV(nvnNativeImageBuilderGetDevice) { RETP(((const nvn_native_image_builder *)P(0))->dev); }
NV(nvnNativeImageBuilderGetFormat) { RET((uint32_t)((const nvn_native_image_builder *)P(0))->format); }
NV(nvnNativeImageBuilderGetMemoryPermission) { RET((uint32_t)((const nvn_native_image_builder *)P(0))->permission); }
NV(nvnNativeImageBuilderGetNativeImageHandle) { RET(((const nvn_native_image_builder *)P(0))->handle); }
NV(nvnNativeImageInitialize) {
    const nvn_native_image_builder *b = (const nvn_native_image_builder *)P(1);
    nvn_native_image *o = (nvn_native_image *)P(0);
    uint64_t hos_region_alloc(uint64_t size, uint64_t align);   /* hos_mem.c */
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('N', 'I', 'M', 'G');
    o->format = b->format, o->width = NVN_WINDOW_W, o->height = NVN_WINDOW_H;
    o->size = (uint64_t)NVN_WINDOW_W * NVN_WINDOW_H * 4;
    o->storage = hos_region_alloc(o->size, 0x10000);
    if (o->storage) hos_gpu_track(o->storage, o->size, 1);
    hos_log("nvn: native image %dx%d format %#x (handle %#llx) at %#llx", o->width, o->height, o->format,
            (unsigned long long)b->handle, (unsigned long long)o->storage);
    RET(o->storage != 0);
}
NV(nvnNativeImageFinalize) { ((nvn_native_image *)P(0))->magic = 0; }
/* nvnTextureInitializeFromNativeImage(NVNtexture*, NVNnativeImage*): a pitch-linear 2D render target over it */
NV(nvnTextureInitializeFromNativeImage) {
    const nvn_native_image *img = (const nvn_native_image *)P(1);
    nvn_tex *o = TX(P(0));
    if (o->magic == NVN_MAGIC('T', 'E', 'X', 0) && o->serial) {
        live_del(o);
        rx_nvn_texture_released(o);
    }
    memset(o, 0, sizeof *o);
    o->magic = NVN_MAGIC('T', 'E', 'X', 0);
    o->d.target = NVN_TEXTURE_TARGET_2D;
    o->d.format = img->format;
    o->d.flags = NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET;
    o->d.width = (uint32_t)img->width, o->d.height = (uint32_t)img->height, o->d.depth = o->d.levels = 1;
    o->d.stride = (uint32_t)img->width * 4;
    o->d.swizzle_r = 2, o->d.swizzle_g = 3, o->d.swizzle_b = 4, o->d.swizzle_a = 5;
    nvn_tex_layout(&o->d, &o->L);
    o->gpu = img->storage;
    o->serial = new_serial();
    live_put(o);
    rx_nvn_texture_created(o);
    RET(img->magic == NVN_MAGIC('N', 'I', 'M', 'G'));
}
/* nvnSyncInitializeFromNativeSyncHandle(NVNsync*, NVNdevice*, nn::gs::NativeSyncHandle): signaled */
NV(nvnSyncInitializeFromNativeSyncHandle) {
    nvn_sync *s = (nvn_sync *)P(0);
    s->magic = NVN_MAGIC('S', 'Y', 'N', 'C'), s->fenced = 3, s->fence = 0;
    RET(1);
}

/* nvnTextureGetSparseTileLayout(NVNtexture const*, NVNtextureSparseTileLayout* {int numTiledLevels, tileWidth,
   tileHeight, tileDepth, reserved[4]}): 64 KiB tiles, shaped by the format's bytes per block (128 x 128 texels at
   4 bytes); the levels at least one tile in size are tiled, the rest live in the mip tail. With nothing written the
   game sized its tile table 0 and read through a null table. */
NV(nvnTextureGetSparseTileLayout) {
    const nvn_tex *t = CTX(P(0));
    int bw = 1, bh = 1;
    const int bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    int tw = 128, th = 128;   /* (in blocks: 64 KiB / bpb, as square as a power of two allows) */
    switch (bpb) {
    case 1: tw = 256, th = 256; break;
    case 2: tw = 256, th = 128; break;
    case 8: tw = 128, th = 64; break;
    case 16: tw = 64, th = 64; break;
    }
    tw *= bw, th *= bh;
    int levels = 0;
    for (uint32_t l = 0, w = t->d.width, h = t->d.height; l < t->d.levels; l++, w = w > 1 ? w / 2 : 1, h = h > 1 ? h / 2 : 1)
        if (w >= (uint32_t)tw && h >= (uint32_t)th) levels++;
    int32_t *out = (int32_t *)P(1);
    memset(out, 0, 32);
    out[0] = levels, out[1] = tw, out[2] = th, out[3] = 1;
}


/* queue and command buffer settings and debug annotations with no effect on the replay */
NV(nvnQueueBuilderSetPrimaryQueue) {}
NV(nvnQueueBuilderSetQueuePriority) {}
NV(nvnCommandBufferSetGraphicsWorkloadPriority) {}
NV(nvnCommandBufferSetComputeWorkloadPriority) {}
NV(nvnCommandBufferInsertDebugMarkerGraphics) {}
NV(nvnCommandBufferInsertDebugMarkerCompute) {}
NV(nvnCommandBufferPushDebugGroupGraphics) {}
NV(nvnCommandBufferPushDebugGroupCompute) {}
NV(nvnCommandBufferPopDebugGroupGraphics) {}
NV(nvnCommandBufferPopDebugGroupCompute) {}


NV(nvnTextureGetMemoryPool) { RETP(CTX(P(0))->pool); }
NV(nvnTextureBuilderGetMemoryPool) { RETP(CTB(P(0))->pool); }
NV(nvnBufferBuilderGetMemoryPool) { RETP(((const nvn_buffer_builder *)P(0))->pool); }
NV(nvnBufferBuilderGetMemoryOffset) { RET((uint64_t)((const nvn_buffer_builder *)P(0))->off); }
NV(nvnBufferBuilderGetSize) { RET(((const nvn_buffer_builder *)P(0))->size); }
NV(nvnTexturePoolGetMemoryPool) { RETP(((const nvn_dpool *)P(0))->pool); }
NV(nvnTexturePoolGetMemoryOffset) { RET((uint64_t)((const nvn_dpool *)P(0))->off); }
NV(nvnTexturePoolGetSize) { RET((uint32_t)((const nvn_dpool *)P(0))->n); }
NV(nvnSamplerPoolGetMemoryPool) { RETP(((const nvn_dpool *)P(0))->pool); }
NV(nvnSamplerPoolGetMemoryOffset) { RET((uint64_t)((const nvn_dpool *)P(0))->off); }
NV(nvnSamplerPoolGetSize) { RET((uint32_t)((const nvn_dpool *)P(0))->n); }
NV(nvnWindowGetNumTextures) { RET((uint32_t)((const nvn_win *)P(0))->ntex); }


/* GPU-driven draws (NVN2): the arguments are read at replay (rx_nvn.cpp), after the GPU's writes reached memory */
static void draw_indirect(Ctx *c, int indexed, int prim, int itype, uint64_t ibuf, uint64_t indirect, uint64_t count_addr,
                          int max, int stride) {
    nvn_p_draw_indirect *r = REC(CB(P(0)), NOP_DRAW_INDIRECT, nvn_p_draw_indirect);
    r->indexed = indexed, r->prim = prim, r->itype = itype, r->max = max, r->stride = stride;
    r->ibuf = ibuf, r->indirect = indirect, r->count_addr = count_addr;
}
/* DrawArraysIndirect(cmd, prim, indirect); DrawElementsIndirect(cmd, prim, index type, index buffer, indirect) */
NV(nvnCommandBufferDrawArraysIndirect) { draw_indirect(c, 0, I(1), 0, 0, U64(2), 0, 1, 16); }
NV(nvnCommandBufferDrawElementsIndirect) { draw_indirect(c, 1, I(1), I(2), U64(3), U64(4), 0, 1, 20); }
/* MultiDraw*IndirectCount(cmd, prim, [index type, index buffer,] indirect, count address, max draws, stride) */
NV(nvnCommandBufferMultiDrawArraysIndirectCount) { draw_indirect(c, 0, I(1), 0, 0, U64(2), U64(3), I(4), I(5)); }
NV(nvnCommandBufferMultiDrawElementsIndirectCount) { draw_indirect(c, 1, I(1), I(2), U64(3), U64(4), U64(5), I(6), I(7)); }
NV(nvnCommandBufferDispatchComputeIndirect) { REC(CB(P(0)), NOP_DISPATCH_INDIRECT, nvn_p_dispatch_indirect)->addr = U64(1); }
/* mesh shading: recorded for the Vulkan replay (VK_EXT_mesh_shader); the WebGPU one has none and leaves it out */
static void draw_mesh(Ctx *c, int kind) {
    nvn_p_draw_mesh *r = REC(CB(P(0)), NOP_DRAW_MESH, nvn_p_draw_mesh);
    memset(r, 0, sizeof *r);
    r->kind = kind;
    if (kind == 0) r->x = I(1), r->y = I(2), r->z = I(3);
    else if (kind == 1) r->indirect = U64(1), r->max = 1;
    else r->indirect = U64(1), r->count_addr = U64(2), r->max = I(3), r->stride = I(4);
    static volatile LONG64 n;
    const LONG64 k = InterlockedIncrement64(&n);
    if (k <= 3 || k % 20000 == 0)
        hos_log("nvn: DrawMeshTasks%s: %lld so far (x1 %#llx x2 %#llx x3 %#llx x4 %#llx)",
                kind == 0 ? "" : kind == 1 ? "Indirect" : " (multi, indirect count)", (long long)k,
                (unsigned long long)c->x[1], (unsigned long long)c->x[2], (unsigned long long)c->x[3],
                (unsigned long long)c->x[4]);
}
NV(nvnCommandBufferDrawMeshTasks) { draw_mesh(c, 0); }
NV(nvnCommandBufferDrawMeshTasksIndirect) { draw_mesh(c, 1); }
NV(nvnCommandBufferMultiDrawMeshTasksIndirectCount) { draw_mesh(c, 2); }
/* state the replay does without: variable rate shading, the geometry pipeline's mode, stencil culling */
NV(nvnCommandBufferBindShadingRateImage) {}
NV(nvnCommandBufferShadingRateImagePalette) {}
NV(nvnCommandBufferSetGeometryProcessingMode) {}
NV(nvnCommandBufferSetStencilCullCriteria) {}


/* images share the texture pool's ids: the replay finds an image's texture as it finds a texture's */
NV(nvnTexturePoolRegisterImage) { pool_trace_register_texture(c); }

/* ---- NVN2 DLSS: the builder and parameter objects in the game's memory, evaluation recorded for the host TAAU ----
   Builder and parameter layouts are the NVN 231.40 driver's (0xC0 bytes each; the game's builder ids end at 0xB8), and
   GetOptimalSettings answers what NGX computes for the method (optimal 0.58x / 1/3x / 1x, range 0.5x..1x). Before
   this, the builder and parameter setters were no-ops and the optimal range was the output size alone: the game's
   1280x720 scene was outside it, so XC3 never called EvaluateDlss and Longshot's own XC3 blit showed the raw noisy
   lighting. Evaluation now records NOP_EVAL_DLSS (gpu/render/rx_nvn.h), replayed by vk_draw.cpp's eval_dlss. */
typedef struct {
    uint64_t device;          /* 0x00 */
    uint64_t texture_pool;    /* 0x08 */
    uint64_t memory;          /* 0x10 */
    uint64_t memory_size;     /* 0x18 */
    int32_t flags;            /* 0x20 */
    int32_t method;           /* 0x24: 0 up to 2x, 1 3x, 2 1x */
    int32_t preset;           /* 0x28 */
    int32_t out_w, out_h;     /* 0x2C */
    int32_t max_entries;      /* 0x34 */
    int32_t ids[32];          /* 0x38 */
    uint64_t ext;             /* 0xB8 */
} dlss_builder;
typedef struct {
    uint64_t color, color_view;             /* 0x00 */
    uint64_t output, output_view;           /* 0x10 */
    uint64_t motion, motion_view;           /* 0x20 */
    uint64_t depth, depth_view;             /* 0x30 */
    uint64_t mask, mask_view;               /* 0x40 */
    float jitter[2];                        /* 0x50 */
    float mv_scale[2];                      /* 0x58 */
    float pre_exposure;                     /* 0x60 */
    uint32_t pad64;                         /* 0x64 */
    uint64_t exposure, exposure_view;       /* 0x68 */
    uint8_t reset;                          /* 0x78 */
    uint8_t pad79[3];
    int32_t eval_index;                     /* 0x7C */
    int32_t in_size[2];                     /* 0x80 */
    int32_t color_base[2];                  /* 0x88 */
    int32_t depth_base[2];                  /* 0x90 */
    int32_t mv_base[2];                     /* 0x98 */
    int32_t mask_base[2];                   /* 0xA0 */
    int32_t out_base[2];                    /* 0xA8 */
    int32_t overlay[4];                     /* 0xB0 */
} dlss_params;
typedef struct { uint64_t host; uint32_t magic, id; } dlss_net_header;
#define DLSS_NET_MAGIC 0x53534C44u
typedef struct {
    int valid;
    uint32_t id;
    int32_t flags, method, preset, max_entries, out_w, out_h, max_w, max_h;
    uint64_t pool;
    int32_t ids[32];
} dlss_net_state;
NVN_STATIC_ASSERT(sizeof(dlss_builder) == 0xC0, "NVNdlssNetworkBuilder is 0xC0 bytes");
NVN_STATIC_ASSERT(sizeof(dlss_params) == 0xC0, "NVNdlssParameters is 0xC0 bytes");
NVN_STATIC_ASSERT(sizeof(dlss_net_header) == 16, "NVNdlssNetwork's header is 16 bytes");
static dlss_net_state dlss_nets[16];
static SRWLOCK dlss_lock = SRWLOCK_INIT;
static uint32_t dlss_next_net_id = 1;
static uint32_t dlss_out_w = 2560, dlss_out_h = 1440;   /* fallback when the builder has no size yet */

static dlss_builder *dlss_b_of(uint64_t p) { return p ? (dlss_builder *)gw(p, sizeof(dlss_builder)) : NULL; }
static dlss_params *dlss_p_of(uint64_t p) { return p ? (dlss_params *)gw(p, sizeof(dlss_params)) : NULL; }
static void dlss_wr_i32(uint64_t a, int32_t v) {
    if (a >= 0x10000) *(int32_t *)gw(a, 4) = v;
}
static void dlss_wr_f32(uint64_t a, float v) {
    if (a >= 0x10000) *(float *)gw(a, 4) = v;
}

/* The network's guest object carries a 16-byte header naming the host state (id); the rest of the object is opaque to
   the game. */
static dlss_net_state *dlss_net_lock(uint64_t net, int add, dlss_net_header *hout) {
    if (!net) return NULL;
    dlss_net_header *h = (dlss_net_header *)gw(net, sizeof *h);
    if (h->magic == DLSS_NET_MAGIC) {
        for (int i = 0; i < 16; i++)
            if (dlss_nets[i].valid && dlss_nets[i].id == h->id) {
                if (hout) *hout = *h;
                return &dlss_nets[i];
            }
    }
    if (!add) return NULL;
    int free_i = -1;
    for (int i = 0; i < 16; i++) {
        if (!dlss_nets[i].valid) { free_i = i; break; }
    }
    if (free_i < 0) return NULL;
    memset(&dlss_nets[free_i], 0, sizeof dlss_nets[free_i]);
    dlss_nets[free_i].valid = 1;
    dlss_nets[free_i].id = dlss_next_net_id++;
    h->host = 0, h->magic = DLSS_NET_MAGIC, h->id = dlss_nets[free_i].id;
    if (hout) *hout = *h;
    return &dlss_nets[free_i];
}

static void dlss_optimal(int out_w, int out_h, int method, int *opt_w, int *opt_h, int *min_w, int *min_h, int *max_w, int *max_h) {
    const float scale = method == 1 ? (1.0f / 3.0f) : method == 2 ? 1.0f : 0.58f;
    const float w = (float)(uint32_t)(out_w > 0 ? out_w : 1920);
    const float h = (float)(uint32_t)(out_h > 0 ? out_h : 1080);
    const int out_of_range = scale < 0.5f || scale > 1.0f;
    float lo = out_of_range ? scale : 0.5f, hi = out_of_range ? scale : 1.0f;
    if (scale == 1.0f) { hi = 1.0f; lo = 0.99f; }
    const int ow = (int)(scale * w + 0.5f), oh = (int)(scale * h + 0.5f);
    const int xw = (int)(hi * w + 0.5f), xh = (int)(hi * h + 0.5f);
    const int nw = (int)(lo * w + 0.5f), nh = (int)(lo * h + 0.5f);
    if (opt_w) *opt_w = ow;
    if (opt_h) *opt_h = oh;
    if (min_w) *min_w = nw;
    if (min_h) *min_h = nh;
    if (max_w) *max_w = xw;
    if (max_h) *max_h = xh;
}

NV(nvnDlssNetworkBuilderSetDefaults) {
    dlss_builder *b = dlss_b_of(U64(0));
    if (!b) return;
    const uint64_t dev = b->device;   /* the driver keeps the device */
    memset(b, 0, sizeof *b);
    b->device = dev;
    b->max_entries = 1;
}
NV(nvnDlssNetworkBuilderSetDevice) { dlss_builder *b = dlss_b_of(U64(0)); if (b) b->device = U64(1); }
NV(nvnDlssNetworkBuilderGetDevice) { dlss_builder *b = dlss_b_of(U64(0)); RET(b ? b->device : 0); }
NV(nvnDlssNetworkBuilderSetFlags) { dlss_builder *b = dlss_b_of(U64(0)); if (b) b->flags = I(1); }
NV(nvnDlssNetworkBuilderGetFlags) { dlss_builder *b = dlss_b_of(U64(0)); RET((uint64_t)(uint32_t)(b ? b->flags : 0)); }
NV(nvnDlssNetworkBuilderSetMethod) { dlss_builder *b = dlss_b_of(U64(0)); if (b) b->method = I(1); }
NV(nvnDlssNetworkBuilderGetMethod) { dlss_builder *b = dlss_b_of(U64(0)); RET((uint64_t)(uint32_t)(b ? b->method : 0)); }
NV(nvnDlssNetworkBuilderSetPreset) { dlss_builder *b = dlss_b_of(U64(0)); if (b) b->preset = I(1); }
NV(nvnDlssNetworkBuilderGetPreset) { dlss_builder *b = dlss_b_of(U64(0)); RET((uint64_t)(uint32_t)(b ? b->preset : 0)); }
NV(nvnDlssNetworkBuilderSetOutputResolution) {
    dlss_builder *b = dlss_b_of(U64(0));
    const int w = I(1), h = I(2);
    if (b) b->out_w = w, b->out_h = h;
    if (w > 0) dlss_out_w = (uint32_t)w;
    if (h > 0) dlss_out_h = (uint32_t)h;
}
NV(nvnDlssNetworkBuilderGetOutputResolution) {
    dlss_builder *b = dlss_b_of(U64(0));
    dlss_wr_i32(U64(1), b ? b->out_w : (int32_t)dlss_out_w);
    dlss_wr_i32(U64(2), b ? b->out_h : (int32_t)dlss_out_h);
}
NV(nvnDlssNetworkBuilderSetMaxEvaluationEntries) {
    dlss_builder *b = dlss_b_of(U64(0));
    if (b) b->max_entries = I(1);
}
NV(nvnDlssNetworkBuilderGetMaxEvaluationEntries) {
    dlss_builder *b = dlss_b_of(U64(0));
    RET((uint64_t)(uint32_t)(b ? b->max_entries : 1));
}
NV(nvnDlssNetworkBuilderSetStorage) {
    dlss_builder *b = dlss_b_of(U64(0));
    if (b) b->memory = U64(1), b->memory_size = U64(2);
}
NV(nvnDlssNetworkBuilderGetMemory) { dlss_builder *b = dlss_b_of(U64(0)); RET(b ? b->memory : 0); }
NV(nvnDlssNetworkBuilderGetMemorySize) { dlss_builder *b = dlss_b_of(U64(0)); RET(b ? b->memory_size : 0); }
NV(nvnDlssNetworkBuilderSetTextureIDs) {
    dlss_builder *b = dlss_b_of(U64(0));
    if (!b) return;
    b->texture_pool = U64(1);
    const int count = I(3);
    const int n = !U64(2) ? 0 : (count >= 1 && count < 32) ? count : 32;
    memset(b->ids, 0, sizeof b->ids);
    if (n) memcpy(b->ids, gw(U64(2), (uint64_t)n * sizeof(int32_t)), (size_t)n * sizeof(int32_t));
}
NV(nvnDlssNetworkBuilderGetTextureIDs) {
    dlss_builder *b = dlss_b_of(U64(0));
    if (b && U64(1) >= 0x10000) memcpy(gw(U64(1), 32 * sizeof(int32_t)), b->ids, 32 * sizeof(int32_t));
}
NV(nvnDlssNetworkBuilderGetTexturePool) { dlss_builder *b = dlss_b_of(U64(0)); RET(b ? b->texture_pool : 0); }
NV(nvnDlssNetworkBuilderGetStorageSize) { RET(0x10000); }

NV(nvnDlssNetworkBuilderGetOptimalSettings) {
    dlss_builder *b = dlss_b_of(U64(0));
    const int out_w = b && b->out_w > 0 ? b->out_w : (int)dlss_out_w;
    const int out_h = b && b->out_h > 0 ? b->out_h : (int)dlss_out_h;
    const int method = b ? b->method : 0;
    int ow = 0, oh = 0, nw = 0, nh = 0, xw = 0, xh = 0;
    dlss_optimal(out_w, out_h, method, &ow, &oh, &nw, &nh, &xw, &xh);
    dlss_wr_i32(U64(1), ow);
    dlss_wr_i32(U64(2), oh);
    dlss_wr_i32(U64(3), nw);
    dlss_wr_i32(U64(4), nh);
    dlss_wr_i32(U64(5), xw);
    dlss_wr_i32(U64(6), xh);
    static int logged;
    if (logged++ < 4)
        hos_log("nvn: DlssNetworkBuilderGetOptimalSettings(out=%dx%d method=%d) -> opt %dx%d, range %dx%d..%dx%d",
                out_w, out_h, method, ow, oh, nw, nh, xw, xh);
    RET(1);
}

NV(nvnDlssNetworkInitialize) {
    static int native_res = -1;
    if (native_res < 0) native_res = env_on("HOS_NO_DLSS");
    if (native_res) {
        hos_log("nvn: nvnDlssNetworkInitialize -> 0 (HOS_NO_DLSS=1: forcing native high-res rendering)");
        RET(0);
        return;
    }
    const uint64_t net = U64(0);
    dlss_builder *b = dlss_b_of(U64(1));
    if (!net || !b || b->out_w <= 0 || b->out_h <= 0 || b->out_w > 16384 || b->out_h > 16384) {
        hos_log("nvn: nvnDlssNetworkInitialize -> 0 (net=%#llx builder=%#llx out=%dx%d)", (unsigned long long)net,
                (unsigned long long)U64(1), b ? b->out_w : 0, b ? b->out_h : 0);
        RET(0);
        return;
    }
    AcquireSRWLockExclusive(&dlss_lock);
    dlss_net_state *n = dlss_net_lock(net, 1, NULL);
    if (n) {
        n->flags = b->flags;
        n->method = b->method;
        n->preset = b->preset;
        n->max_entries = b->max_entries < 1 ? 1 : b->max_entries > 16 ? 16 : b->max_entries;
        n->out_w = n->max_w = b->out_w;
        n->out_h = n->max_h = b->out_h;
        n->pool = b->texture_pool;
        memcpy(n->ids, b->ids, sizeof n->ids);
    }
    const uint32_t id = n ? n->id : 0;
    ReleaseSRWLockExclusive(&dlss_lock);
    static int logged;
    if (logged++ < 4)
        hos_log("nvn: nvnDlssNetworkInitialize(net=%#llx) -> %d: out %dx%d method %d flags %#x preset %d entries %d id %u",
                (unsigned long long)net, n ? 1 : 0, b->out_w, b->out_h, b->method, (unsigned)b->flags, b->preset,
                b->max_entries, id);
    RET(n ? 1 : 0);
}
NV(nvnDlssNetworkFinalize) {
    AcquireSRWLockExclusive(&dlss_lock);
    const uint64_t net = U64(0);
    if (net) {
        dlss_net_header *h = (dlss_net_header *)gw(net, sizeof *h);
        if (h->magic == DLSS_NET_MAGIC) {
            for (int i = 0; i < 16; i++)
                if (dlss_nets[i].valid && dlss_nets[i].id == h->id) dlss_nets[i].valid = 0;
            h->magic = 0, h->id = 0;
        }
    }
    ReleaseSRWLockExclusive(&dlss_lock);
}
NV(nvnDlssNetworkResize) {
    const uint64_t net = U64(0);
    const int w = I(1), h = I(2);
    int ok = 0;
    AcquireSRWLockExclusive(&dlss_lock);
    dlss_net_state *n = dlss_net_lock(net, 0, NULL);
    if (n && w > 0 && h > 0 && w <= n->max_w && h <= n->max_h) n->out_w = w, n->out_h = h, ok = 1;
    ReleaseSRWLockExclusive(&dlss_lock);
    RET(ok);
}

NV(nvnDlssParametersSetDefaults) {
    dlss_params *p = dlss_p_of(U64(0));
    if (!p) return;
    memset(p, 0, sizeof *p);
    p->mv_scale[0] = p->mv_scale[1] = 1.0f;
    p->pre_exposure = 1.0f;
    for (int i = 0; i < 4; i++) p->overlay[i] = -1;
}
NV(nvnDlssParametersSetInputColor) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->color = U64(1), p->color_view = U64(2); }
NV(nvnDlssParametersSetOutputColor) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->output = U64(1), p->output_view = U64(2); }
NV(nvnDlssParametersSetMotionVectors) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->motion = U64(1), p->motion_view = U64(2); }
NV(nvnDlssParametersSetDepth) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->depth = U64(1), p->depth_view = U64(2); }
NV(nvnDlssParametersSetBiasCurrentColorMask) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->mask = U64(1), p->mask_view = U64(2); }
NV(nvnDlssParametersSetExposureTexture) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->exposure = U64(1), p->exposure_view = U64(2); }
NV(nvnDlssParametersSetJitterOffset) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->jitter[0] = F(0), p->jitter[1] = F(1); }
NV(nvnDlssParametersGetJitterOffset) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_f32(U64(1), p->jitter[0]), dlss_wr_f32(U64(2), p->jitter[1]);
}
NV(nvnDlssParametersSetMotionVectorScale) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->mv_scale[0] = F(0), p->mv_scale[1] = F(1); }
NV(nvnDlssParametersGetMotionVectorScale) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_f32(U64(1), p->mv_scale[0]), dlss_wr_f32(U64(2), p->mv_scale[1]);
}
NV(nvnDlssParametersSetPreExposure) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->pre_exposure = F(0); }
NV(nvnDlssParametersGetPreExposure) { dlss_params *p = dlss_p_of(U64(0)); retf(c, p ? p->pre_exposure : 0.0f); }
NV(nvnDlssParametersSetHistoryReset) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->reset = BOOL(1) ? 1 : 0; }
NV(nvnDlssParametersGetHistoryReset) { dlss_params *p = dlss_p_of(U64(0)); RET(p ? (p->reset ? 1 : 0) : 0); }
NV(nvnDlssParametersSetEvaluationIndex) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->eval_index = I(1); }
NV(nvnDlssParametersGetEvaluationIndex) { dlss_params *p = dlss_p_of(U64(0)); RET((uint64_t)(uint32_t)(p ? p->eval_index : 0)); }
NV(nvnDlssParametersSetInputSubrectangleSize) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->in_size[0] = I(1), p->in_size[1] = I(2); }
NV(nvnDlssParametersGetInputSubrectangleSize) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->in_size[0]), dlss_wr_i32(U64(2), p->in_size[1]);
}
NV(nvnDlssParametersSetInputColorSubrectangleBase) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->color_base[0] = I(1), p->color_base[1] = I(2); }
NV(nvnDlssParametersGetInputColorSubrectangleBase) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->color_base[0]), dlss_wr_i32(U64(2), p->color_base[1]);
}
NV(nvnDlssParametersSetDepthSubrectangleBase) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->depth_base[0] = I(1), p->depth_base[1] = I(2); }
NV(nvnDlssParametersGetDepthSubrectangleBase) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->depth_base[0]), dlss_wr_i32(U64(2), p->depth_base[1]);
}
NV(nvnDlssParametersSetMotionVectorSubrectangleBase) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->mv_base[0] = I(1), p->mv_base[1] = I(2); }
NV(nvnDlssParametersGetMotionVectorSubrectangleBase) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->mv_base[0]), dlss_wr_i32(U64(2), p->mv_base[1]);
}
NV(nvnDlssParametersSetBiasCurrentColorSubrectangleBase) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->mask_base[0] = I(1), p->mask_base[1] = I(2); }
NV(nvnDlssParametersGetBiasCurrentColorSubrectangleBase) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->mask_base[0]), dlss_wr_i32(U64(2), p->mask_base[1]);
}
NV(nvnDlssParametersSetOutputSubrectangleBase) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->out_base[0] = I(1), p->out_base[1] = I(2); }
NV(nvnDlssParametersGetOutputSubrectangleBase) {
    dlss_params *p = dlss_p_of(U64(0));
    if (p) dlss_wr_i32(U64(1), p->out_base[0]), dlss_wr_i32(U64(2), p->out_base[1]);
}
NV(nvnDlssParametersSetOverlayDebugLayer) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->overlay[0] = I(1); }
NV(nvnDlssParametersSetOverlayFullScreen) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->overlay[1] = I(1); }
NV(nvnDlssParametersSetOverlayShowNans) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->overlay[2] = I(1); }
NV(nvnDlssParametersSetOverlayJitterDebug) { dlss_params *p = dlss_p_of(U64(0)); if (p) p->overlay[3] = I(1); }

NV(nvnCommandBufferEvaluateDlss) {
    const uint64_t cmd = U64(0), net = U64(1), p_addr = U64(2);
    dlss_params *pp = dlss_p_of(p_addr);
    if (!pp) return;
    if (!pp->color || !pp->output) {
        static int told;
        if (!told++) hos_log("nvn: EvaluateDlss without input or output colour (net=%#llx) -> skipped", (unsigned long long)net);
        return;
    }
    int32_t flags = 0, net_id = 0, net_out_w = 0, net_out_h = 0;
    AcquireSRWLockShared(&dlss_lock);
    dlss_net_state *ns = dlss_net_lock(net, 0, NULL);
    const int net_ok = ns != NULL;
    if (ns) flags = ns->flags, net_id = (int32_t)ns->id, net_out_w = ns->out_w, net_out_h = ns->out_h;
    ReleaseSRWLockShared(&dlss_lock);
    if (!net_ok) {
        static int told;
        if (!told++) hos_log("nvn: EvaluateDlss on an uninitialized network (net=%#llx): skipped", (unsigned long long)net);
        return;
    }

    nvn_p_eval_dlss *r = REC(CB(P(0)), NOP_EVAL_DLSS, nvn_p_eval_dlss);
    memset(r, 0, sizeof *r);
    tex_copy(&r->color, pp->color);
    set_view(&r->cv, &r->has_cv, pp->color_view);
    tex_copy(&r->output, pp->output);
    set_view(&r->ov, &r->has_ov, pp->output_view);
    if (pp->motion) tex_copy(&r->motion, pp->motion);
    set_view(&r->mv, &r->has_mv, pp->motion_view);
    if (pp->depth) tex_copy(&r->depth, pp->depth);
    set_view(&r->dv, &r->has_dv, pp->depth_view);
    if (pp->mask) tex_copy(&r->mask, pp->mask);
    set_view(&r->kv, &r->has_kv, pp->mask_view);
    r->flags = flags;
    r->reset = pp->reset ? 1 : 0;
    r->eval_index = pp->eval_index;
    r->net_id = net_id;
    r->out_w = net_out_w > 0 ? net_out_w : (r->output ? r->output->d.width : 0);
    r->out_h = net_out_h > 0 ? net_out_h : (r->output ? r->output->d.height : 0);
    r->jitter[0] = pp->jitter[0], r->jitter[1] = pp->jitter[1];
    r->mv_scale[0] = pp->mv_scale[0], r->mv_scale[1] = pp->mv_scale[1];
    r->pre_exposure = pp->pre_exposure;
    r->in_size[0] = pp->in_size[0], r->in_size[1] = pp->in_size[1];
    r->color_base[0] = pp->color_base[0], r->color_base[1] = pp->color_base[1];
    r->depth_base[0] = pp->depth_base[0], r->depth_base[1] = pp->depth_base[1];
    r->mv_base[0] = pp->mv_base[0], r->mv_base[1] = pp->mv_base[1];
    r->mask_base[0] = pp->mask_base[0], r->mask_base[1] = pp->mask_base[1];
    r->out_base[0] = pp->out_base[0], r->out_base[1] = pp->out_base[1];

    static int logged;
    if (logged++ < 5) {
        const nvn_tex *ct = r->color, *ot = r->output, *mt = r->motion, *dt = r->depth, *kt = r->mask;
        hos_log("nvn: EvaluateDlss(cmd=%#llx net=%#llx flags=%#x reset=%d idx=%d) colour %ux%u f%#x -> out %ux%u f%#x; "
                "motion %ux%u f%#x depth %ux%u f%#x mask %ux%u f%#x; jitter %.4f %.4f mv_scale %.3f %.3f in_size %dx%d",
                (unsigned long long)cmd, (unsigned long long)net, (unsigned)flags, pp->reset, pp->eval_index,
                ct ? ct->d.width : 0, ct ? ct->d.height : 0, ct ? (unsigned)ct->d.format : 0,
                ot ? ot->d.width : 0, ot ? ot->d.height : 0, ot ? (unsigned)ot->d.format : 0,
                mt ? mt->d.width : 0, mt ? mt->d.height : 0, mt ? (unsigned)mt->d.format : 0,
                dt ? dt->d.width : 0, dt ? dt->d.height : 0, dt ? (unsigned)dt->d.format : 0,
                kt ? kt->d.width : 0, kt ? kt->d.height : 0, kt ? (unsigned)kt->d.format : 0,
                (double)pp->jitter[0], (double)pp->jitter[1], (double)pp->mv_scale[0], (double)pp->mv_scale[1],
                pp->in_size[0], pp->in_size[1]);
    }
}

/* ---- Transform Feedback (3D Skinned Vertex Output) ---- */
NV(nvnCommandBufferBindTransformFeedbackBuffer) {
    const int idx = I(1);
    if (idx < 0 || idx >= 4) return;
    nvn_p_bind_xfb *r = REC(CB(P(0)), NOP_BIND_XFB, nvn_p_bind_xfb);
    r->index = (uint32_t)idx;
    r->addr = U64(2);
    r->size = U64(3);
}

NV(nvnCommandBufferBindTransformFeedbackBuffers) {
    const int first = I(1), n = I(2);
    if (first < 0 || first > 4 || n < 0 || n > 4 - first) return;
    const NVNbufferRange *rg = (const NVNbufferRange *)bind_span(c, 3, n, sizeof(NVNbufferRange));
    for (int i = 0; i < n; i++) {
        nvn_p_bind_xfb *r = REC(CB(P(0)), NOP_BIND_XFB, nvn_p_bind_xfb);
        r->index = (uint32_t)(first + i);
        r->addr = rg[i].address;
        r->size = rg[i].size;
    }
}

NV(nvnCommandBufferBeginTransformFeedback) {
    nvn_p_xfb *r = REC(CB(P(0)), NOP_BEGIN_XFB, nvn_p_xfb);
    r->counter_addr = U64(1);
    r->mode = 0;
}

NV(nvnCommandBufferEndTransformFeedback) {
    nvn_p_xfb *r = REC(CB(P(0)), NOP_END_XFB, nvn_p_xfb);
    r->counter_addr = U64(1);
    r->mode = 0;
}

NV(nvnCommandBufferPauseTransformFeedback) {
    nvn_p_xfb *r = REC(CB(P(0)), NOP_PAUSE_XFB, nvn_p_xfb);
    r->counter_addr = U64(1);
    r->mode = 0;
}

NV(nvnCommandBufferResumeTransformFeedback) {
    nvn_p_xfb *r = REC(CB(P(0)), NOP_RESUME_XFB, nvn_p_xfb);
    r->counter_addr = U64(1);
    r->mode = 0;
}

NV(nvnCommandBufferDrawTransformFeedback) {
    nvn_p_xfb *r = REC(CB(P(0)), NOP_DRAW_XFB, nvn_p_xfb);
    r->mode = I(1);
    r->counter_addr = U64(2);
}

/* ---- the procs ---- */
typedef struct { const char *name; void (*fn)(Ctx *, void *); } nvn_impl;
static const nvn_impl impls[] = {
/* table: every NV() above (regenerated from the NV() lines of this file) */
    {"nvnDeviceBuilderSetDefaults", n_nvnDeviceBuilderSetDefaults},
    {"nvnDeviceBuilderSetFlags", n_nvnDeviceBuilderSetFlags},
    {"nvnDeviceInitialize", n_nvnDeviceInitialize},
    {"nvnDeviceFinalize", n_nvnDeviceFinalize},
    {"nvnDeviceGetProcAddress", n_nvnDeviceGetProcAddress},
    {"nvnDeviceGetInteger", n_nvnDeviceGetInteger},
    {"nvnDeviceRegisterFastClearColor", n_nvnDeviceRegisterFastClearColor},
    {"nvnDeviceRegisterFastClearColori", n_nvnDeviceRegisterFastClearColori},
    {"nvnDeviceRegisterFastClearColorui", n_nvnDeviceRegisterFastClearColorui},
    {"nvnDeviceRegisterFastClearDepth", n_nvnDeviceRegisterFastClearDepth},
    {"nvnDeviceGetImageHandle", n_nvnDeviceGetImageHandle},
    {"nvnDeviceGetTextureHandle", n_nvnDeviceGetTextureHandle},
    {"nvnDeviceGetTexelFetchHandle", n_nvnDeviceGetTexelFetchHandle},
    {"nvnDeviceGetSeparateTextureHandle", n_nvnDeviceGetSeparateTextureHandle},
    {"nvnDeviceGetSeparateSamplerHandle", n_nvnDeviceGetSeparateSamplerHandle},
    {"nvnDeviceInstallDebugCallback", n_nvnDeviceInstallDebugCallback},
    {"nvnDeviceSetWindowOriginMode", n_nvnDeviceSetWindowOriginMode},
    {"nvnDeviceSetDepthMode", n_nvnDeviceSetDepthMode},
    {"nvnDeviceGetWindowOriginMode", n_nvnDeviceGetWindowOriginMode},
    {"nvnDeviceGetDepthMode", n_nvnDeviceGetDepthMode},
    {"nvnDeviceFinalizeCommandHandle", n_nvnDeviceFinalizeCommandHandle},
    {"nvnDeviceGetCurrentTimestampInNanoseconds", n_nvnDeviceGetCurrentTimestampInNanoseconds},
    {"nvnDeviceGetTimestampInNanoseconds", n_nvnDeviceGetTimestampInNanoseconds},
    {"nvnDeviceSetDebugLabel", n_nvnDeviceSetDebugLabel},
    {"nvnDeviceIsExternalDebuggerAttached", n_nvnDeviceIsExternalDebuggerAttached},
    {"nvnDeviceSetIntermediateShaderCache", n_nvnDeviceSetIntermediateShaderCache},
    {"nvnMemoryPoolBuilderSetDefaults", n_nvnMemoryPoolBuilderSetDefaults},
    {"nvnMemoryPoolBuilderSetDevice", n_nvnMemoryPoolBuilderSetDevice},
    {"nvnMemoryPoolBuilderSetStorage", n_nvnMemoryPoolBuilderSetStorage},
    {"nvnMemoryPoolBuilderSetFlags", n_nvnMemoryPoolBuilderSetFlags},
    {"nvnMemoryPoolInitialize", n_nvnMemoryPoolInitialize},
    {"nvnMemoryPoolFinalize", n_nvnMemoryPoolFinalize},
    {"nvnMemoryPoolGetFlags", n_nvnMemoryPoolGetFlags},
    {"nvnMemoryPoolGetSize", n_nvnMemoryPoolGetSize},
    {"nvnMemoryPoolMap", n_nvnMemoryPoolMap},
    {"nvnMemoryPoolGetBufferAddress", n_nvnMemoryPoolGetBufferAddress},
    {"nvnMemoryPoolFlushMappedRange", n_nvnMemoryPoolFlushMappedRange},
    {"nvnMemoryPoolInvalidateMappedRange", n_nvnMemoryPoolInvalidateMappedRange},
    {"nvnMemoryPoolSetDebugLabel", n_nvnMemoryPoolSetDebugLabel},
    {"nvnMemoryPoolMapVirtual", n_nvnMemoryPoolMapVirtual},
    {"nvnBufferBuilderSetDevice", n_nvnBufferBuilderSetDevice},
    {"nvnBufferBuilderSetDefaults", n_nvnBufferBuilderSetDefaults},
    {"nvnBufferBuilderSetStorage", n_nvnBufferBuilderSetStorage},
    {"nvnBufferInitialize", n_nvnBufferInitialize},
    {"nvnBufferFinalize", n_nvnBufferFinalize},
    {"nvnBufferMap", n_nvnBufferMap},
    {"nvnBufferGetAddress", n_nvnBufferGetAddress},
    {"nvnBufferGetMemoryPool", n_nvnBufferGetMemoryPool},
    {"nvnBufferGetMemoryOffset", n_nvnBufferGetMemoryOffset},
    {"nvnBufferGetSize", n_nvnBufferGetSize},
    {"nvnBufferFlushMappedRange", n_nvnBufferFlushMappedRange},
    {"nvnBufferInvalidateMappedRange", n_nvnBufferInvalidateMappedRange},
    {"nvnBufferSetDebugLabel", n_nvnBufferSetDebugLabel},
    {"nvnTexturePoolInitialize", n_nvnTexturePoolInitialize},
    {"nvnTexturePoolFinalize", n_nvnTexturePoolFinalize},
    {"nvnTexturePoolSetDebugLabel", n_nvnTexturePoolSetDebugLabel},
    {"nvnTexturePoolRegisterTexture", n_nvnTexturePoolRegisterTexture},
    {"nvnSamplerPoolInitialize", n_nvnSamplerPoolInitialize},
    {"nvnSamplerPoolFinalize", n_nvnSamplerPoolFinalize},
    {"nvnSamplerPoolSetDebugLabel", n_nvnSamplerPoolSetDebugLabel},
    {"nvnSamplerPoolRegisterSampler", n_nvnSamplerPoolRegisterSampler},
    {"nvnTextureBuilderSetDefaults", n_nvnTextureBuilderSetDefaults},
    {"nvnTextureBuilderSetDevice", n_nvnTextureBuilderSetDevice},
    {"nvnTextureBuilderSetFlags", n_nvnTextureBuilderSetFlags},
    {"nvnTextureBuilderSetTarget", n_nvnTextureBuilderSetTarget},
    {"nvnTextureBuilderSetWidth", n_nvnTextureBuilderSetWidth},
    {"nvnTextureBuilderSetHeight", n_nvnTextureBuilderSetHeight},
    {"nvnTextureBuilderSetDepth", n_nvnTextureBuilderSetDepth},
    {"nvnTextureBuilderSetSize1D", n_nvnTextureBuilderSetSize1D},
    {"nvnTextureBuilderSetSize2D", n_nvnTextureBuilderSetSize2D},
    {"nvnTextureBuilderSetSize3D", n_nvnTextureBuilderSetSize3D},
    {"nvnTextureBuilderSetLevels", n_nvnTextureBuilderSetLevels},
    {"nvnTextureBuilderSetFormat", n_nvnTextureBuilderSetFormat},
    {"nvnTextureBuilderSetDepthStencilMode", n_nvnTextureBuilderSetDepthStencilMode},
    {"nvnTextureBuilderSetSwizzle", n_nvnTextureBuilderSetSwizzle},
    {"nvnTextureBuilderSetSamples", n_nvnTextureBuilderSetSamples},
    {"nvnTextureBuilderSetStride", n_nvnTextureBuilderSetStride},
    {"nvnTextureBuilderSetStorage", n_nvnTextureBuilderSetStorage},
    {"nvnTextureBuilderSetPackagedTextureLayout", n_nvnTextureBuilderSetPackagedTextureLayout},
    {"nvnTextureBuilderSetPackagedTextureData", n_nvnTextureBuilderSetPackagedTextureData},
    {"nvnTextureBuilderGetPackagedTextureData", n_nvnTextureBuilderGetPackagedTextureData},
    {"nvnTextureBuilderGetStorageClass", n_nvnTextureBuilderGetStorageClass},
    {"nvnTextureBuilderGetFlags", n_nvnTextureBuilderGetFlags},
    {"nvnTextureBuilderGetStorageSize", n_nvnTextureBuilderGetStorageSize},
    {"nvnTextureBuilderGetStorageAlignment", n_nvnTextureBuilderGetStorageAlignment},
    {"nvnTextureBuilderGetZCullStorageSize", n_nvnTextureBuilderGetZCullStorageSize},
    {"nvnTextureBuilderGetTarget", n_nvnTextureBuilderGetTarget},
    {"nvnTextureBuilderGetWidth", n_nvnTextureBuilderGetWidth},
    {"nvnTextureBuilderGetHeight", n_nvnTextureBuilderGetHeight},
    {"nvnTextureBuilderGetDepth", n_nvnTextureBuilderGetDepth},
    {"nvnTextureBuilderGetLevels", n_nvnTextureBuilderGetLevels},
    {"nvnTextureBuilderGetFormat", n_nvnTextureBuilderGetFormat},
    {"nvnTextureBuilderGetSamples", n_nvnTextureBuilderGetSamples},
    {"nvnTextureBuilderGetStride", n_nvnTextureBuilderGetStride},
    {"nvnTextureBuilderGetMemoryOffset", n_nvnTextureBuilderGetMemoryOffset},
    {"nvnTextureBuilderGetViewOffset", n_nvnTextureBuilderGetViewOffset},
    {"nvnTextureInitialize", n_nvnTextureInitialize},
    {"nvnTextureFinalize", n_nvnTextureFinalize},
    {"nvnTextureGetStorageClass", n_nvnTextureGetStorageClass},
    {"nvnTextureGetFlags", n_nvnTextureGetFlags},
    {"nvnTextureGetWidth", n_nvnTextureGetWidth},
    {"nvnTextureGetHeight", n_nvnTextureGetHeight},
    {"nvnTextureGetDepth", n_nvnTextureGetDepth},
    {"nvnTextureGetLevels", n_nvnTextureGetLevels},
    {"nvnTextureGetFormat", n_nvnTextureGetFormat},
    {"nvnTextureGetSamples", n_nvnTextureGetSamples},
    {"nvnTextureGetTarget", n_nvnTextureGetTarget},
    {"nvnTextureGetStride", n_nvnTextureGetStride},
    {"nvnTextureGetStorageSize", n_nvnTextureGetStorageSize},
    {"nvnTextureGetZCullStorageSize", n_nvnTextureGetZCullStorageSize},
    {"nvnTextureGetTextureAddress", n_nvnTextureGetTextureAddress},
    {"nvnTextureGetMemoryOffset", n_nvnTextureGetMemoryOffset},
    {"nvnTextureGetDebugID", n_nvnTextureGetDebugID},
    {"nvnTextureSetDebugLabel", n_nvnTextureSetDebugLabel},
    {"nvnTextureGetSwizzle", n_nvnTextureGetSwizzle},
    {"nvnTextureCompare", n_nvnTextureCompare},
    {"nvnTextureGetRawStorageClass", n_nvnTextureGetRawStorageClass},
    {"nvnTextureViewSetDefaults", n_nvnTextureViewSetDefaults},
    {"nvnTextureViewSetLevels", n_nvnTextureViewSetLevels},
    {"nvnTextureViewSetLayers", n_nvnTextureViewSetLayers},
    {"nvnTextureViewSetFormat", n_nvnTextureViewSetFormat},
    {"nvnTextureViewSetTarget", n_nvnTextureViewSetTarget},
    {"nvnTextureViewSetSwizzle", n_nvnTextureViewSetSwizzle},
    {"nvnTextureViewSetDepthStencilMode", n_nvnTextureViewSetDepthStencilMode},
    {"nvnTextureViewGetLevels", n_nvnTextureViewGetLevels},
    {"nvnTextureViewGetLayers", n_nvnTextureViewGetLayers},
    {"nvnTextureViewGetFormat", n_nvnTextureViewGetFormat},
    {"nvnTextureViewGetTarget", n_nvnTextureViewGetTarget},
    {"nvnTextureGetViewOffset", n_nvnTextureGetViewOffset},
    {"nvnTextureReadTexels", n_nvnTextureReadTexels},
    {"nvnTextureReadTexelsStrided", n_nvnTextureReadTexelsStrided},
    {"nvnTextureWriteTexels", n_nvnTextureWriteTexels},
    {"nvnTextureWriteTexelsStrided", n_nvnTextureWriteTexelsStrided},
    {"nvnTextureFlushTexels", n_nvnTextureFlushTexels},
    {"nvnTextureInvalidateTexels", n_nvnTextureInvalidateTexels},
    {"nvnSamplerBuilderSetDefaults", n_nvnSamplerBuilderSetDefaults},
    {"nvnSamplerBuilderSetDevice", n_nvnSamplerBuilderSetDevice},
    {"nvnSamplerBuilderSetMinMagFilter", n_nvnSamplerBuilderSetMinMagFilter},
    {"nvnSamplerBuilderSetWrapMode", n_nvnSamplerBuilderSetWrapMode},
    {"nvnSamplerBuilderSetLodClamp", n_nvnSamplerBuilderSetLodClamp},
    {"nvnSamplerBuilderSetLodBias", n_nvnSamplerBuilderSetLodBias},
    {"nvnSamplerBuilderSetCompare", n_nvnSamplerBuilderSetCompare},
    {"nvnSamplerBuilderSetBorderColor", n_nvnSamplerBuilderSetBorderColor},
    {"nvnSamplerBuilderSetBorderColori", n_nvnSamplerBuilderSetBorderColori},
    {"nvnSamplerBuilderSetBorderColorui", n_nvnSamplerBuilderSetBorderColorui},
    {"nvnSamplerBuilderSetMaxAnisotropy", n_nvnSamplerBuilderSetMaxAnisotropy},
    {"nvnSamplerBuilderSetLodSnap", n_nvnSamplerBuilderSetLodSnap},
    {"nvnSamplerBuilderSetReductionFilter", n_nvnSamplerBuilderSetReductionFilter},
    {"nvnSamplerBuilderGetMinMagFilter", n_nvnSamplerBuilderGetMinMagFilter},
    {"nvnSamplerBuilderGetWrapMode", n_nvnSamplerBuilderGetWrapMode},
    {"nvnSamplerBuilderGetReductionFilter", n_nvnSamplerBuilderGetReductionFilter},
    {"nvnSamplerInitialize", n_nvnSamplerInitialize},
    {"nvnSamplerFinalize", n_nvnSamplerFinalize},
    {"nvnSamplerSetDebugLabel", n_nvnSamplerSetDebugLabel},
    {"nvnSamplerGetMinMagFilter", n_nvnSamplerGetMinMagFilter},
    {"nvnSamplerGetWrapMode", n_nvnSamplerGetWrapMode},
    {"nvnSamplerGetLodClamp", n_nvnSamplerGetLodClamp},
    {"nvnSamplerGetLodBias", n_nvnSamplerGetLodBias},
    {"nvnSamplerGetCompare", n_nvnSamplerGetCompare},
    {"nvnSamplerGetBorderColor", n_nvnSamplerGetBorderColor},
    {"nvnSamplerGetMaxAnisotropy", n_nvnSamplerGetMaxAnisotropy},
    {"nvnSamplerGetReductionFilter", n_nvnSamplerGetReductionFilter},
    {"nvnSamplerGetDebugID", n_nvnSamplerGetDebugID},
    {"nvnProgramInitialize", n_nvnProgramInitialize},
    {"nvnProgramFinalize", n_nvnProgramFinalize},
    {"nvnProgramSetShaders", n_nvnProgramSetShaders},
    {"nvnProgramSetShadersExt", n_nvnProgramSetShadersExt},
    {"nvnProgramSetDebugLabel", n_nvnProgramSetDebugLabel},
    {"nvnSyncInitialize", n_nvnSyncInitialize},
    {"nvnSyncFinalize", n_nvnSyncFinalize},
    {"nvnSyncSetDebugLabel", n_nvnSyncSetDebugLabel},
    {"nvnQueueFenceSync", n_nvnQueueFenceSync},
    {"nvnSyncWait", n_nvnSyncWait},
    {"nvnEventBuilderSetDefaults", n_nvnEventBuilderSetDefaults},
    {"nvnEventBuilderSetStorage", n_nvnEventBuilderSetStorage},
    {"nvnEventInitialize", n_nvnEventInitialize},
    {"nvnEventFinalize", n_nvnEventFinalize},
    {"nvnEventGetValue", n_nvnEventGetValue},
    {"nvnEventSignal", n_nvnEventSignal},
    {"nvnQueueBuilderSetDefaults", n_nvnQueueBuilderSetDefaults},
    {"nvnQueueBuilderSetDevice", n_nvnQueueBuilderSetDevice},
    {"nvnQueueBuilderSetFlags", n_nvnQueueBuilderSetFlags},
    {"nvnQueueBuilderSetCommandMemorySize", n_nvnQueueBuilderSetCommandMemorySize},
    {"nvnQueueBuilderSetComputeMemorySize", n_nvnQueueBuilderSetComputeMemorySize},
    {"nvnQueueBuilderSetControlMemorySize", n_nvnQueueBuilderSetControlMemorySize},
    {"nvnQueueBuilderSetCommandFlushThreshold", n_nvnQueueBuilderSetCommandFlushThreshold},
    {"nvnQueueBuilderGetQueueMemorySize", n_nvnQueueBuilderGetQueueMemorySize},
    {"nvnQueueBuilderSetQueueMemory", n_nvnQueueBuilderSetQueueMemory},
    {"nvnQueueInitialize", n_nvnQueueInitialize},
    {"nvnQueueFinalize", n_nvnQueueFinalize},
    {"nvnQueueGetError", n_nvnQueueGetError},
    {"nvnQueueFlush", n_nvnQueueFlush},
    {"nvnQueueFinish", n_nvnQueueFinish},
    {"nvnQueueSetDebugLabel", n_nvnQueueSetDebugLabel},
    {"nvnCommandBufferInitialize", n_nvnCommandBufferInitialize},
    {"nvnCommandBufferFinalize", n_nvnCommandBufferFinalize},
    {"nvnCommandBufferSetMemoryCallback", n_nvnCommandBufferSetMemoryCallback},
    {"nvnCommandBufferSetMemoryCallbackData", n_nvnCommandBufferSetMemoryCallbackData},
    {"nvnCommandBufferGetMemoryCallback", n_nvnCommandBufferGetMemoryCallback},
    {"nvnCommandBufferGetMemoryCallbackData", n_nvnCommandBufferGetMemoryCallbackData},
    {"nvnCommandBufferSetCommandMemoryCallbackEnabled", n_nvnCommandBufferSetCommandMemoryCallbackEnabled},
    {"nvnCommandBufferSetControlMemoryCallbackEnabled", n_nvnCommandBufferSetControlMemoryCallbackEnabled},
    {"nvnCommandBufferSetDebugLabel", n_nvnCommandBufferSetDebugLabel},
    {"nvnCommandBufferAddCommandMemory", n_nvnCommandBufferAddCommandMemory},
    {"nvnCommandBufferAddControlMemory", n_nvnCommandBufferAddControlMemory},
    {"nvnCommandBufferGetControlMemorySize", n_nvnCommandBufferGetControlMemorySize},
    {"nvnCommandBufferGetControlMemoryUsed", n_nvnCommandBufferGetControlMemoryUsed},
    {"nvnCommandBufferGetControlMemoryFree", n_nvnCommandBufferGetControlMemoryFree},
    {"nvnCommandBufferGetCommandMemorySize", n_nvnCommandBufferGetCommandMemorySize},
    {"nvnCommandBufferGetCommandMemoryUsed", n_nvnCommandBufferGetCommandMemoryUsed},
    {"nvnCommandBufferGetCommandMemoryFree", n_nvnCommandBufferGetCommandMemoryFree},
    {"nvnCommandBufferBeginRecording", n_nvnCommandBufferBeginRecording},
    {"nvnCommandBufferEndRecording", n_nvnCommandBufferEndRecording},
    {"nvnCommandBufferIsRecording", n_nvnCommandBufferIsRecording},
    {"nvnCommandBufferCallCommands", n_nvnCommandBufferCallCommands},
    {"nvnCommandBufferCopyCommands", n_nvnCommandBufferCopyCommands},
    {"nvnCommandBufferSignalEvent", n_nvnCommandBufferSignalEvent},
    {"nvnCommandBufferWaitEvent", n_nvnCommandBufferWaitEvent},
    {"nvnCommandBufferWaitSync", n_nvnCommandBufferWaitSync},
    {"nvnQueueWaitSync", n_nvnQueueWaitSync},
    {"nvnCommandBufferPushComputeConstants", n_nvnCommandBufferPushComputeConstants},
    {"nvnCommandBufferResetCounter", n_nvnCommandBufferResetCounter},
    {"nvnCommandBufferReportCounter", n_nvnCommandBufferReportCounter},
    {"nvnCommandBufferCopyBufferToBuffer", n_nvnCommandBufferCopyBufferToBuffer},
    {"nvnCommandBufferClearBuffer", n_nvnCommandBufferClearBuffer},
    {"nvnCommandBufferUpdateUniformBuffer", n_nvnCommandBufferUpdateUniformBuffer},
    {"nvnCommandBufferSetRenderTargets", n_nvnCommandBufferSetRenderTargets},
    {"nvnCommandBufferClearColor", n_nvnCommandBufferClearColor},
    {"nvnCommandBufferClearColori", n_nvnCommandBufferClearColori},
    {"nvnCommandBufferClearDepthStencil", n_nvnCommandBufferClearDepthStencil},
    {"nvnCommandBufferSetViewports", n_nvnCommandBufferSetViewports},
    {"nvnCommandBufferSetViewport", n_nvnCommandBufferSetViewport},
    {"nvnCommandBufferSetScissor", n_nvnCommandBufferSetScissor},
    {"nvnCommandBufferSetScissors", n_nvnCommandBufferSetScissors},
    {"nvnCommandBufferSetDepthRange", n_nvnCommandBufferSetDepthRange},
    {"nvnCommandBufferSetDepthRanges", n_nvnCommandBufferSetDepthRanges},
    {"nvnCommandBufferSetDepthClamp", n_nvnCommandBufferSetDepthClamp},
    {"nvnCommandBufferSetRenderEnable", n_nvnCommandBufferSetRenderEnable},
    {"nvnCommandBufferSetRenderEnableConditional", n_nvnCommandBufferSetRenderEnableConditional},
    {"nvnCommandBufferSetRasterizerDiscard", n_nvnCommandBufferSetRasterizerDiscard},
    {"nvnCommandBufferBindProgram", n_nvnCommandBufferBindProgram},
    {"nvnCommandBufferBindBlendState", n_nvnCommandBufferBindBlendState},
    {"nvnCommandBufferBindColorState", n_nvnCommandBufferBindColorState},
    {"nvnCommandBufferBindChannelMaskState", n_nvnCommandBufferBindChannelMaskState},
    {"nvnCommandBufferBindMultisampleState", n_nvnCommandBufferBindMultisampleState},
    {"nvnCommandBufferBindPolygonState", n_nvnCommandBufferBindPolygonState},
    {"nvnCommandBufferBindDepthStencilState", n_nvnCommandBufferBindDepthStencilState},
    {"nvnCommandBufferBindVertexAttribState", n_nvnCommandBufferBindVertexAttribState},
    {"nvnCommandBufferBindVertexStreamState", n_nvnCommandBufferBindVertexStreamState},
    {"nvnCommandBufferBindVertexBuffers", n_nvnCommandBufferBindVertexBuffers},
    {"nvnCommandBufferBindVertexBuffer", n_nvnCommandBufferBindVertexBuffer},
    {"nvnCommandBufferBindUniformBuffer", n_nvnCommandBufferBindUniformBuffer},
    {"nvnCommandBufferBindStorageBuffer", n_nvnCommandBufferBindStorageBuffer},
    {"nvnCommandBufferBindUniformBuffers", n_nvnCommandBufferBindUniformBuffers},
    {"nvnCommandBufferBindStorageBuffers", n_nvnCommandBufferBindStorageBuffers},
    {"nvnCommandBufferBindUniformBuffersDeferred", n_nvnCommandBufferBindUniformBuffersDeferred},
    {"nvnCommandBufferBindStorageBuffersDeferred", n_nvnCommandBufferBindStorageBuffersDeferred},
    {"nvnCommandBufferBindTexture", n_nvnCommandBufferBindTexture},
    {"nvnCommandBufferBindTextures", n_nvnCommandBufferBindTextures},
    {"nvnCommandBufferBindImage", n_nvnCommandBufferBindImage},
    {"nvnCommandBufferBindImages", n_nvnCommandBufferBindImages},
    {"nvnCommandBufferBindSeparateTexture", n_nvnCommandBufferBindSeparateTexture},
    {"nvnCommandBufferBindSeparateTextures", n_nvnCommandBufferBindSeparateTextures},
    {"nvnCommandBufferBindSeparateSampler", n_nvnCommandBufferBindSeparateSampler},
    {"nvnCommandBufferBindSeparateSamplers", n_nvnCommandBufferBindSeparateSamplers},
    {"nvnCommandBufferBindTexturesDeferred", n_nvnCommandBufferBindTexturesDeferred},
    {"nvnCommandBufferBindImagesDeferred", n_nvnCommandBufferBindImagesDeferred},
    {"nvnCommandBufferBindSeparateTexturesDeferred", n_nvnCommandBufferBindSeparateTexturesDeferred},
    {"nvnCommandBufferBindSeparateSamplersDeferred", n_nvnCommandBufferBindSeparateSamplersDeferred},
    {"nvnCommandBufferSetStencilValueMask", n_nvnCommandBufferSetStencilValueMask},
    {"nvnCommandBufferSetStencilMask", n_nvnCommandBufferSetStencilMask},
    {"nvnCommandBufferSetStencilRef", n_nvnCommandBufferSetStencilRef},
    {"nvnCommandBufferSetPolygonOffsetClamp", n_nvnCommandBufferSetPolygonOffsetClamp},
    {"nvnCommandBufferSetPrimitiveRestart", n_nvnCommandBufferSetPrimitiveRestart},
    {"nvnCommandBufferDrawArrays", n_nvnCommandBufferDrawArrays},
    {"nvnCommandBufferDrawArraysInstanced", n_nvnCommandBufferDrawArraysInstanced},
    {"nvnCommandBufferDrawElements", n_nvnCommandBufferDrawElements},
    {"nvnCommandBufferDrawElementsBaseVertex", n_nvnCommandBufferDrawElementsBaseVertex},
    {"nvnCommandBufferDrawElementsInstanced", n_nvnCommandBufferDrawElementsInstanced},
    {"nvnCommandBufferDispatchCompute", n_nvnCommandBufferDispatchCompute},
    {"nvnCommandBufferBarrier", n_nvnCommandBufferBarrier},
    {"nvnCommandBufferSetTexturePool", n_nvnCommandBufferSetTexturePool},
    {"nvnCommandBufferSetSamplerPool", n_nvnCommandBufferSetSamplerPool},
    {"nvnCommandBufferSetShaderScratchMemory", n_nvnCommandBufferSetShaderScratchMemory},
    {"nvnCommandBufferCopyBufferToTexture", n_nvnCommandBufferCopyBufferToTexture},
    {"nvnCommandBufferCopyTextureToBuffer", n_nvnCommandBufferCopyTextureToBuffer},
    {"nvnCommandBufferCopyTextureToTexture", n_nvnCommandBufferCopyTextureToTexture},
    {"nvnCommandBufferClearTexture", n_nvnCommandBufferClearTexture},
    {"nvnCommandBufferClearTextureui", n_nvnCommandBufferClearTextureui},
    {"nvnCommandBufferSetCopyRowStride", n_nvnCommandBufferSetCopyRowStride},
    {"nvnCommandBufferSetCopyImageStride", n_nvnCommandBufferSetCopyImageStride},
    {"nvnCommandBufferSetBlendColor", n_nvnCommandBufferSetBlendColor},
    {"nvnCommandBufferSetLineWidth", n_nvnCommandBufferSetLineWidth},
    {"nvnCommandBufferSetPointSize", n_nvnCommandBufferSetPointSize},
    {"nvnCommandBufferSetDepthBounds", n_nvnCommandBufferSetDepthBounds},
    {"nvnCommandBufferSetTiledCacheAction", n_nvnCommandBufferSetTiledCacheAction},
    {"nvnCommandBufferSetTiledCacheTileSize", n_nvnCommandBufferSetTiledCacheTileSize},
    {"nvnCommandBufferSetSubpixelPrecisionBias", n_nvnCommandBufferSetSubpixelPrecisionBias},
    {"nvnCommandBufferDiscardColor", n_nvnCommandBufferDiscardColor},
    {"nvnCommandBufferDiscardDepthStencil", n_nvnCommandBufferDiscardDepthStencil},
    {"nvnCommandBufferSaveZCullData", n_nvnCommandBufferSaveZCullData},
    {"nvnCommandBufferRestoreZCullData", n_nvnCommandBufferRestoreZCullData},
    {"nvnCommandBufferSetAlphaRef", n_nvnCommandBufferSetAlphaRef},
    {"nvnCommandBufferSetSampleMask", n_nvnCommandBufferSetSampleMask},
    {"nvnCommandBufferSetConservativeRasterEnable", n_nvnCommandBufferSetConservativeRasterEnable},
    {"nvnCommandBufferSetConservativeRasterDilate", n_nvnCommandBufferSetConservativeRasterDilate},
    {"nvnCommandBufferSetPatchSize", n_nvnCommandBufferSetPatchSize},
    {"nvnCommandBufferPushDebugGroupStatic", n_nvnCommandBufferPushDebugGroupStatic},
    {"nvnCommandBufferPushDebugGroupDynamic", n_nvnCommandBufferPushDebugGroupDynamic},
    {"nvnCommandBufferPushDebugGroup", n_nvnCommandBufferPushDebugGroup},
    {"nvnCommandBufferPopDebugGroup", n_nvnCommandBufferPopDebugGroup},
    {"nvnCommandBufferPopDebugGroupId", n_nvnCommandBufferPopDebugGroupId},
    {"nvnCommandBufferInsertDebugMarkerStatic", n_nvnCommandBufferInsertDebugMarkerStatic},
    {"nvnCommandBufferInsertDebugMarkerDynamic", n_nvnCommandBufferInsertDebugMarkerDynamic},
    {"nvnCommandBufferInsertDebugMarker", n_nvnCommandBufferInsertDebugMarker},
    {"nvnBlendStateSetDefaults", n_nvnBlendStateSetDefaults},
    {"nvnBlendStateSetBlendTarget", n_nvnBlendStateSetBlendTarget},
    {"nvnBlendStateSetBlendFunc", n_nvnBlendStateSetBlendFunc},
    {"nvnBlendStateSetBlendEquation", n_nvnBlendStateSetBlendEquation},
    {"nvnBlendStateSetAdvancedMode", n_nvnBlendStateSetAdvancedMode},
    {"nvnBlendStateSetAdvancedOverlap", n_nvnBlendStateSetAdvancedOverlap},
    {"nvnBlendStateSetAdvancedPremultipliedSrc", n_nvnBlendStateSetAdvancedPremultipliedSrc},
    {"nvnBlendStateSetAdvancedNormalizedDst", n_nvnBlendStateSetAdvancedNormalizedDst},
    {"nvnBlendStateGetBlendTarget", n_nvnBlendStateGetBlendTarget},
    {"nvnBlendStateGetAdvancedMode", n_nvnBlendStateGetAdvancedMode},
    {"nvnBlendStateGetAdvancedOverlap", n_nvnBlendStateGetAdvancedOverlap},
    {"nvnBlendStateGetAdvancedPremultipliedSrc", n_nvnBlendStateGetAdvancedPremultipliedSrc},
    {"nvnBlendStateGetAdvancedNormalizedDst", n_nvnBlendStateGetAdvancedNormalizedDst},
    {"nvnColorStateSetDefaults", n_nvnColorStateSetDefaults},
    {"nvnColorStateSetBlendEnable", n_nvnColorStateSetBlendEnable},
    {"nvnColorStateSetLogicOp", n_nvnColorStateSetLogicOp},
    {"nvnColorStateSetAlphaTest", n_nvnColorStateSetAlphaTest},
    {"nvnColorStateGetBlendEnable", n_nvnColorStateGetBlendEnable},
    {"nvnColorStateGetLogicOp", n_nvnColorStateGetLogicOp},
    {"nvnColorStateGetAlphaTest", n_nvnColorStateGetAlphaTest},
    {"nvnChannelMaskStateSetDefaults", n_nvnChannelMaskStateSetDefaults},
    {"nvnChannelMaskStateSetChannelMask", n_nvnChannelMaskStateSetChannelMask},
    {"nvnMultisampleStateSetDefaults", n_nvnMultisampleStateSetDefaults},
    {"nvnMultisampleStateSetMultisampleEnable", n_nvnMultisampleStateSetMultisampleEnable},
    {"nvnMultisampleStateSetSamples", n_nvnMultisampleStateSetSamples},
    {"nvnMultisampleStateSetAlphaToCoverageEnable", n_nvnMultisampleStateSetAlphaToCoverageEnable},
    {"nvnMultisampleStateSetAlphaToCoverageDither", n_nvnMultisampleStateSetAlphaToCoverageDither},
    {"nvnMultisampleStateSetRasterSamples", n_nvnMultisampleStateSetRasterSamples},
    {"nvnMultisampleStateSetSampleLocationsEnable", n_nvnMultisampleStateSetSampleLocationsEnable},
    {"nvnMultisampleStateSetSampleLocations", n_nvnMultisampleStateSetSampleLocations},
    {"nvnPolygonStateSetDefaults", n_nvnPolygonStateSetDefaults},
    {"nvnPolygonStateSetCullFace", n_nvnPolygonStateSetCullFace},
    {"nvnPolygonStateSetFrontFace", n_nvnPolygonStateSetFrontFace},
    {"nvnPolygonStateSetPolygonMode", n_nvnPolygonStateSetPolygonMode},
    {"nvnPolygonStateSetPolygonOffsetEnables", n_nvnPolygonStateSetPolygonOffsetEnables},
    {"nvnDepthStencilStateSetDefaults", n_nvnDepthStencilStateSetDefaults},
    {"nvnDepthStencilStateSetDepthTestEnable", n_nvnDepthStencilStateSetDepthTestEnable},
    {"nvnDepthStencilStateSetDepthWriteEnable", n_nvnDepthStencilStateSetDepthWriteEnable},
    {"nvnDepthStencilStateSetDepthFunc", n_nvnDepthStencilStateSetDepthFunc},
    {"nvnDepthStencilStateSetStencilTestEnable", n_nvnDepthStencilStateSetStencilTestEnable},
    {"nvnDepthStencilStateSetStencilFunc", n_nvnDepthStencilStateSetStencilFunc},
    {"nvnDepthStencilStateSetStencilOp", n_nvnDepthStencilStateSetStencilOp},
    {"nvnVertexAttribStateSetDefaults", n_nvnVertexAttribStateSetDefaults},
    {"nvnVertexAttribStateSetFormat", n_nvnVertexAttribStateSetFormat},
    {"nvnVertexAttribStateSetStreamIndex", n_nvnVertexAttribStateSetStreamIndex},
    {"nvnVertexStreamStateSetDefaults", n_nvnVertexStreamStateSetDefaults},
    {"nvnVertexStreamStateSetStride", n_nvnVertexStreamStateSetStride},
    {"nvnVertexStreamStateSetDivisor", n_nvnVertexStreamStateSetDivisor},
    {"nvnQueueSubmitCommands", n_nvnQueueSubmitCommands},
    {"nvnWindowBuilderSetDefaults", n_nvnWindowBuilderSetDefaults},
    {"nvnWindowBuilderSetDevice", n_nvnWindowBuilderSetDevice},
    {"nvnWindowBuilderSetNativeWindow", n_nvnWindowBuilderSetNativeWindow},
    {"nvnWindowBuilderSetTextures", n_nvnWindowBuilderSetTextures},
    {"nvnWindowBuilderSetNumActiveTextures", n_nvnWindowBuilderSetNumActiveTextures},
    {"nvnWindowBuilderSetPresentInterval", n_nvnWindowBuilderSetPresentInterval},
    {"nvnWindowBuilderGetNativeWindow", n_nvnWindowBuilderGetNativeWindow},
    {"nvnWindowBuilderGetPresentInterval", n_nvnWindowBuilderGetPresentInterval},
    {"nvnWindowInitialize", n_nvnWindowInitialize},
    {"nvnWindowFinalize", n_nvnWindowFinalize},
    {"nvnWindowSetDebugLabel", n_nvnWindowSetDebugLabel},
    {"nvnWindowSetNumActiveTextures", n_nvnWindowSetNumActiveTextures},
    {"nvnWindowGetNumActiveTextures", n_nvnWindowGetNumActiveTextures},
    {"nvnWindowGetPresentInterval", n_nvnWindowGetPresentInterval},
    {"nvnWindowSetPresentInterval", n_nvnWindowSetPresentInterval},
    {"nvnWindowSetCrop", n_nvnWindowSetCrop},
    {"nvnWindowGetCrop", n_nvnWindowGetCrop},
    {"nvnWindowAcquireTexture", n_nvnWindowAcquireTexture},
    {"nvnQueuePresentTexture", n_nvnQueuePresentTexture},
    {"nvnProgramBuilderSetDefaults", n_nvnProgramBuilderSetDefaults},
    {"nvnProgramBuilderSetDevice", n_nvnProgramBuilderSetDevice},
    {"nvnProgramBuilderSetShaders", n_nvnProgramBuilderSetShaders},
    {"nvnProgramInitializeFromBuilder", n_nvnProgramInitializeFromBuilder},
    {"nvnCommandBufferSetRecordingMode", n_nvnCommandBufferSetRecordingMode},
    {"nvnCommandBufferSetComputeOverlapMode", n_nvnCommandBufferSetComputeOverlapMode},
    {"nvnNativeImageBuilderSetDefaults", n_nvnNativeImageBuilderSetDefaults},
    {"nvnNativeImageBuilderSetDevice", n_nvnNativeImageBuilderSetDevice},
    {"nvnNativeImageBuilderSetFormat", n_nvnNativeImageBuilderSetFormat},
    {"nvnNativeImageBuilderSetMemoryPermission", n_nvnNativeImageBuilderSetMemoryPermission},
    {"nvnNativeImageBuilderSetNativeImageHandle", n_nvnNativeImageBuilderSetNativeImageHandle},
    {"nvnNativeImageBuilderGetDevice", n_nvnNativeImageBuilderGetDevice},
    {"nvnNativeImageBuilderGetFormat", n_nvnNativeImageBuilderGetFormat},
    {"nvnNativeImageBuilderGetMemoryPermission", n_nvnNativeImageBuilderGetMemoryPermission},
    {"nvnNativeImageBuilderGetNativeImageHandle", n_nvnNativeImageBuilderGetNativeImageHandle},
    {"nvnNativeImageInitialize", n_nvnNativeImageInitialize},
    {"nvnNativeImageFinalize", n_nvnNativeImageFinalize},
    {"nvnTextureInitializeFromNativeImage", n_nvnTextureInitializeFromNativeImage},
    {"nvnSyncInitializeFromNativeSyncHandle", n_nvnSyncInitializeFromNativeSyncHandle},
    {"nvnTextureGetSparseTileLayout", n_nvnTextureGetSparseTileLayout},
    {"nvnQueueBuilderSetPrimaryQueue", n_nvnQueueBuilderSetPrimaryQueue},
    {"nvnQueueBuilderSetQueuePriority", n_nvnQueueBuilderSetQueuePriority},
    {"nvnCommandBufferSetGraphicsWorkloadPriority", n_nvnCommandBufferSetGraphicsWorkloadPriority},
    {"nvnCommandBufferSetComputeWorkloadPriority", n_nvnCommandBufferSetComputeWorkloadPriority},
    {"nvnCommandBufferInsertDebugMarkerGraphics", n_nvnCommandBufferInsertDebugMarkerGraphics},
    {"nvnCommandBufferInsertDebugMarkerCompute", n_nvnCommandBufferInsertDebugMarkerCompute},
    {"nvnCommandBufferPushDebugGroupGraphics", n_nvnCommandBufferPushDebugGroupGraphics},
    {"nvnCommandBufferPushDebugGroupCompute", n_nvnCommandBufferPushDebugGroupCompute},
    {"nvnCommandBufferPopDebugGroupGraphics", n_nvnCommandBufferPopDebugGroupGraphics},
    {"nvnCommandBufferPopDebugGroupCompute", n_nvnCommandBufferPopDebugGroupCompute},
    {"nvnTextureGetMemoryPool", n_nvnTextureGetMemoryPool},
    {"nvnTextureBuilderGetMemoryPool", n_nvnTextureBuilderGetMemoryPool},
    {"nvnBufferBuilderGetMemoryPool", n_nvnBufferBuilderGetMemoryPool},
    {"nvnBufferBuilderGetMemoryOffset", n_nvnBufferBuilderGetMemoryOffset},
    {"nvnBufferBuilderGetSize", n_nvnBufferBuilderGetSize},
    {"nvnTexturePoolGetMemoryPool", n_nvnTexturePoolGetMemoryPool},
    {"nvnTexturePoolGetMemoryOffset", n_nvnTexturePoolGetMemoryOffset},
    {"nvnTexturePoolGetSize", n_nvnTexturePoolGetSize},
    {"nvnSamplerPoolGetMemoryPool", n_nvnSamplerPoolGetMemoryPool},
    {"nvnSamplerPoolGetMemoryOffset", n_nvnSamplerPoolGetMemoryOffset},
    {"nvnSamplerPoolGetSize", n_nvnSamplerPoolGetSize},
    {"nvnWindowGetNumTextures", n_nvnWindowGetNumTextures},
    {"nvnCommandBufferDrawArraysIndirect", n_nvnCommandBufferDrawArraysIndirect},
    {"nvnCommandBufferDrawElementsIndirect", n_nvnCommandBufferDrawElementsIndirect},
    {"nvnCommandBufferMultiDrawArraysIndirectCount", n_nvnCommandBufferMultiDrawArraysIndirectCount},
    {"nvnCommandBufferMultiDrawElementsIndirectCount", n_nvnCommandBufferMultiDrawElementsIndirectCount},
    {"nvnCommandBufferDispatchComputeIndirect", n_nvnCommandBufferDispatchComputeIndirect},
    {"nvnCommandBufferDrawMeshTasks", n_nvnCommandBufferDrawMeshTasks},
    {"nvnCommandBufferDrawMeshTasksIndirect", n_nvnCommandBufferDrawMeshTasksIndirect},
    {"nvnCommandBufferMultiDrawMeshTasksIndirectCount", n_nvnCommandBufferMultiDrawMeshTasksIndirectCount},
    {"nvnCommandBufferBindShadingRateImage", n_nvnCommandBufferBindShadingRateImage},
    {"nvnCommandBufferShadingRateImagePalette", n_nvnCommandBufferShadingRateImagePalette},
    {"nvnCommandBufferSetGeometryProcessingMode", n_nvnCommandBufferSetGeometryProcessingMode},
    {"nvnCommandBufferSetStencilCullCriteria", n_nvnCommandBufferSetStencilCullCriteria},
    {"nvnTexturePoolRegisterImage", n_nvnTexturePoolRegisterImage},
    {"nvnDlssNetworkBuilderSetDefaults", n_nvnDlssNetworkBuilderSetDefaults},
    {"nvnDlssNetworkBuilderSetDevice", n_nvnDlssNetworkBuilderSetDevice},
    {"nvnDlssNetworkBuilderGetDevice", n_nvnDlssNetworkBuilderGetDevice},
    {"nvnDlssNetworkBuilderSetFlags", n_nvnDlssNetworkBuilderSetFlags},
    {"nvnDlssNetworkBuilderGetFlags", n_nvnDlssNetworkBuilderGetFlags},
    {"nvnDlssNetworkBuilderSetMethod", n_nvnDlssNetworkBuilderSetMethod},
    {"nvnDlssNetworkBuilderGetMethod", n_nvnDlssNetworkBuilderGetMethod},
    {"nvnDlssNetworkBuilderSetPreset", n_nvnDlssNetworkBuilderSetPreset},
    {"nvnDlssNetworkBuilderGetPreset", n_nvnDlssNetworkBuilderGetPreset},
    {"nvnDlssNetworkBuilderSetOutputResolution", n_nvnDlssNetworkBuilderSetOutputResolution},
    {"nvnDlssNetworkBuilderGetOutputResolution", n_nvnDlssNetworkBuilderGetOutputResolution},
    {"nvnDlssNetworkBuilderSetMaxEvaluationEntries", n_nvnDlssNetworkBuilderSetMaxEvaluationEntries},
    {"nvnDlssNetworkBuilderGetMaxEvaluationEntries", n_nvnDlssNetworkBuilderGetMaxEvaluationEntries},
    {"nvnDlssNetworkBuilderSetStorage", n_nvnDlssNetworkBuilderSetStorage},
    {"nvnDlssNetworkBuilderGetMemory", n_nvnDlssNetworkBuilderGetMemory},
    {"nvnDlssNetworkBuilderGetMemorySize", n_nvnDlssNetworkBuilderGetMemorySize},
    {"nvnDlssNetworkBuilderSetTextureIDs", n_nvnDlssNetworkBuilderSetTextureIDs},
    {"nvnDlssNetworkBuilderGetTextureIDs", n_nvnDlssNetworkBuilderGetTextureIDs},
    {"nvnDlssNetworkBuilderGetTexturePool", n_nvnDlssNetworkBuilderGetTexturePool},
    {"nvnDlssNetworkBuilderGetOptimalSettings", n_nvnDlssNetworkBuilderGetOptimalSettings},
    {"nvnDlssNetworkBuilderGetStorageSize", n_nvnDlssNetworkBuilderGetStorageSize},
    {"nvnDlssNetworkInitialize", n_nvnDlssNetworkInitialize},
    {"nvnDlssNetworkFinalize", n_nvnDlssNetworkFinalize},
    {"nvnDlssNetworkResize", n_nvnDlssNetworkResize},
    {"nvnDlssParametersSetDefaults", n_nvnDlssParametersSetDefaults},
    {"nvnDlssParametersSetInputColor", n_nvnDlssParametersSetInputColor},
    {"nvnDlssParametersSetOutputColor", n_nvnDlssParametersSetOutputColor},
    {"nvnDlssParametersSetMotionVectors", n_nvnDlssParametersSetMotionVectors},
    {"nvnDlssParametersSetDepth", n_nvnDlssParametersSetDepth},
    {"nvnDlssParametersSetBiasCurrentColorMask", n_nvnDlssParametersSetBiasCurrentColorMask},
    {"nvnDlssParametersSetExposureTexture", n_nvnDlssParametersSetExposureTexture},
    {"nvnDlssParametersSetJitterOffset", n_nvnDlssParametersSetJitterOffset},
    {"nvnDlssParametersGetJitterOffset", n_nvnDlssParametersGetJitterOffset},
    {"nvnDlssParametersSetMotionVectorScale", n_nvnDlssParametersSetMotionVectorScale},
    {"nvnDlssParametersGetMotionVectorScale", n_nvnDlssParametersGetMotionVectorScale},
    {"nvnDlssParametersSetPreExposure", n_nvnDlssParametersSetPreExposure},
    {"nvnDlssParametersGetPreExposure", n_nvnDlssParametersGetPreExposure},
    {"nvnDlssParametersSetHistoryReset", n_nvnDlssParametersSetHistoryReset},
    {"nvnDlssParametersGetHistoryReset", n_nvnDlssParametersGetHistoryReset},
    {"nvnDlssParametersSetEvaluationIndex", n_nvnDlssParametersSetEvaluationIndex},
    {"nvnDlssParametersGetEvaluationIndex", n_nvnDlssParametersGetEvaluationIndex},
    {"nvnDlssParametersSetInputSubrectangleSize", n_nvnDlssParametersSetInputSubrectangleSize},
    {"nvnDlssParametersGetInputSubrectangleSize", n_nvnDlssParametersGetInputSubrectangleSize},
    {"nvnDlssParametersSetInputColorSubrectangleBase", n_nvnDlssParametersSetInputColorSubrectangleBase},
    {"nvnDlssParametersGetInputColorSubrectangleBase", n_nvnDlssParametersGetInputColorSubrectangleBase},
    {"nvnDlssParametersSetDepthSubrectangleBase", n_nvnDlssParametersSetDepthSubrectangleBase},
    {"nvnDlssParametersGetDepthSubrectangleBase", n_nvnDlssParametersGetDepthSubrectangleBase},
    {"nvnDlssParametersSetMotionVectorSubrectangleBase", n_nvnDlssParametersSetMotionVectorSubrectangleBase},
    {"nvnDlssParametersGetMotionVectorSubrectangleBase", n_nvnDlssParametersGetMotionVectorSubrectangleBase},
    {"nvnDlssParametersSetBiasCurrentColorSubrectangleBase", n_nvnDlssParametersSetBiasCurrentColorSubrectangleBase},
    {"nvnDlssParametersGetBiasCurrentColorSubrectangleBase", n_nvnDlssParametersGetBiasCurrentColorSubrectangleBase},
    {"nvnDlssParametersSetOutputSubrectangleBase", n_nvnDlssParametersSetOutputSubrectangleBase},
    {"nvnDlssParametersGetOutputSubrectangleBase", n_nvnDlssParametersGetOutputSubrectangleBase},
    {"nvnDlssParametersSetOverlayDebugLayer", n_nvnDlssParametersSetOverlayDebugLayer},
    {"nvnDlssParametersSetOverlayFullScreen", n_nvnDlssParametersSetOverlayFullScreen},
    {"nvnDlssParametersSetOverlayShowNans", n_nvnDlssParametersSetOverlayShowNans},
    {"nvnDlssParametersSetOverlayJitterDebug", n_nvnDlssParametersSetOverlayJitterDebug},
    {"nvnCommandBufferEvaluateDlss", n_nvnCommandBufferEvaluateDlss},
    {"nvnCommandBufferBindTransformFeedbackBuffer", n_nvnCommandBufferBindTransformFeedbackBuffer},
    {"nvnCommandBufferBindTransformFeedbackBuffers", n_nvnCommandBufferBindTransformFeedbackBuffers},
    {"nvnCommandBufferBeginTransformFeedback", n_nvnCommandBufferBeginTransformFeedback},
    {"nvnCommandBufferEndTransformFeedback", n_nvnCommandBufferEndTransformFeedback},
    {"nvnCommandBufferPauseTransformFeedback", n_nvnCommandBufferPauseTransformFeedback},
    {"nvnCommandBufferResumeTransformFeedback", n_nvnCommandBufferResumeTransformFeedback},
    {"nvnCommandBufferDrawTransformFeedback", n_nvnCommandBufferDrawTransformFeedback},
/* end of table */
};

/* (mkw-recomp) A proc not implemented here: logged at its first call and answered 0 (initializers: 1, success),
   so the game goes on and the log lists what is left. HOS_NVN_STRICT=1: it stops the game, as in TOTKPort. */
static void unimplemented(Ctx *c, void *name) {
    static int strict = -1;
    if (strict < 0) strict = env_on("HOS_NVN_STRICT");
    if (strict)
        die("NVN %s is not implemented (x0 %#llx x1 %#llx x2 %#llx)", (const char *)name, (unsigned long long)c->x[0],
            (unsigned long long)c->x[1], (unsigned long long)c->x[2]);
    static struct { const char *name; } seen[512];
    static volatile LONG nseen;
    static SRWLOCK lock = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&lock);
    LONG i;
    for (i = 0; i < nseen && seen[i].name != name; i++) {}
    if (i == nseen && nseen < 512) {
        seen[nseen++].name = (const char *)name;
        hos_log("nvn: %s is not implemented: answered %d (x0 %#llx x1 %#llx x2 %#llx, lr %#llx)", (const char *)name,
                strstr((const char *)name, "Initialize") ? 1 : 0, (unsigned long long)c->x[0],
                (unsigned long long)c->x[1], (unsigned long long)c->x[2], (unsigned long long)c->x[30]);
    }
    ReleaseSRWLockExclusive(&lock);
    RET(strstr((const char *)name, "Initialize") ? 1 : 0);
}
static int cmp_impl(const void *a, const void *b) { return strcmp(((const nvn_impl *)a)->name, ((const nvn_impl *)b)->name); }
uint64_t nvn_native_proc(const char *name) {
    static nvn_impl *sorted;
    static uint64_t *addr;
    static SRWLOCK lock = SRWLOCK_INIT;
    enum { N = sizeof impls / sizeof *impls };
    AcquireSRWLockExclusive(&lock);
    if (!sorted) {
        sorted = (nvn_impl *)malloc(sizeof impls);
        memcpy(sorted, impls, sizeof impls);
        qsort(sorted, N, sizeof *sorted, cmp_impl);
        addr = (uint64_t *)calloc(N, sizeof *addr);
        hos_log("nvn: native NVN layer: %d procs", (int)N);
    }
    const nvn_impl key = {name, NULL};
    const nvn_impl *f = (const nvn_impl *)bsearch(&key, sorted, N, sizeof *sorted, cmp_impl);
    uint64_t a;
    if (f) {
        const size_t i = (size_t)(f - sorted);
        if (!addr[i]) addr[i] = hos_hostcall(f->name, f->fn, NULL);
        a = addr[i];
    } else {   /* asked for, maybe never called: it stops the game only when called */
        static struct { char *name; uint64_t a; } *un;
        static size_t nun;
        size_t k;
        for (k = 0; k < nun && strcmp(un[k].name, name); k++) {}
        if (k == nun) {
            un = realloc(un, (nun + 1) * sizeof *un);
            un[nun].name = _strdup(name);
            un[nun].a = hos_hostcall(un[nun].name, unimplemented, un[nun].name);
            nun++;
        }
        a = un[k].a;
    }
    ReleaseSRWLockExclusive(&lock);
    return a;
}
/* The native NVN layer is the default on PC since 2026-10-20 (faster than the emulated GPU: castle 70.6 vs 60.4 fps;
   checked on the title, loading screens, prologue, sky island cave, rain open world, castle) and on the web since
   2026-10-23 (castle, shown fps: 39.3/40.4 against the emulated GPU's ~33; threaded build 43.9/44.6; rain 52, sky island
   cave 59; it drew the castle black there until NVN programs shared samplers past the browser's 16 a stage).
   HOS_NVN_NATIVE=0: the lifted NVN driver over the emulated Maxwell GPU (hos/gpu.c). */
int nvn_native_on(void) { return 1; }   /* (mkw-recomp: there is no emulated GPU to fall back to) */

/* An NVN function the SDK exports, called directly (gen/nvn2_exports.c: lift.py --standalone hooks every one, so
   the console driver in the SDK never runs): the same function the proc table hands out */
static void nvn2_counted(Ctx *c, void *addr) {   /* (HOS_HLE_STATS: through a64_call_miss, which counts host calls) */
    int a64_call_miss(Ctx *c, uint64_t target);
    a64_call_miss(c, (uint64_t)(uintptr_t)addr);
}
void nvn2_dispatch(Ctx *c, const char *name, void **cache) {
    if (!cache[0]) {
        uint64_t a = nvn_native_proc(name);
        uint64_t hos_hostcall_target(uint64_t addr, void (**fn)(Ctx *, void *), void **user);   /* hos_hostcall.c */
        void (*fn)(Ctx *, void *) = NULL;
        void *user = NULL;
        if (hos_hostcall_target(a, &fn, &user) && hos_hle_stats) fn = nvn2_counted, user = (void *)(uintptr_t)a;
        cache[1] = user;
        __atomic_store_n(&cache[0], (void *)fn, __ATOMIC_RELEASE);
    }
    ((void (*)(Ctx *, void *))cache[0])(c, cache[1]);
}

/* nvnBootstrapLoader(char const* name) -> the proc */
HLE(nvnBootstrapLoader) {
    char name[256];
    RET(nvn_native_proc(guest_name(ARG(0), name, sizeof name)));
}
