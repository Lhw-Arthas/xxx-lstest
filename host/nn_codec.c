/* nn::codec: the hardware Opus decoder, on libopus (third_party/opus).

   Input packets come as on the hardware decoder: an 8-byte header {u32 big-endian payload size, u32 big-endian
   final range} then the Opus packet. DecodeOpusInterleavedWithHardware decodes one packet into interleaved
   16-bit PCM and says how many bytes it consumed (header + payload) and how many samples (per channel) it made.
   Each HardwareOpusDecoderType gets our handle in its first 8 bytes. */
#include "hos.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <opus.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

void hos_system_event_init(uint64_t key, int autoclear);
void hos_system_event_signal(uint64_t key);

#define CODEC_MAGIC 0x4F505553u   /* 'OPUS' */
#define MAX_DECODERS 256
#define MAX_MGRS 8
#define PKT_MAX 0x1800                       /* Nintendo's 8-byte header + the longest Opus packet */
#define PCM_MAX (960 * 2 * 2 * 3)            /* 60 ms, stereo, 16-bit: the most one packet can make */

typedef struct Pkt {
    struct Pkt *next;
    uint32_t n;                              /* the packet's bytes, then the PCM's */
    int samples;
    uint8_t d[PKT_MAX > PCM_MAX ? PKT_MAX : PCM_MAX];
} Pkt;

typedef struct {
    OpusDecoder *dec;
    int rate, channels;
    uint64_t mgr;                            /* the Manager* it was made under, 0 when it has none */
    Pkt *wait, *wait_tail, *done, *done_tail;
    int nwait, ndone;
    opus_int16 *pcm;                         /* where a packet is decoded: never the packet itself */
} Dec;

typedef struct {
    int used;
    uint64_t key;                            /* the Manager* the game passed */
    uint64_t event;                          /* its SystemEvent: signalled when a packet is decoded */
    int io_total, io_used;
} Mgr;

static Dec decs[MAX_DECODERS];
static Mgr mgrs[MAX_MGRS];
static volatile LONG decs_lock;

static void dlock(void) { while (InterlockedExchange(&decs_lock, 1)) hos_sleep_ns(1000); }
static void dunlock(void) { InterlockedExchange(&decs_lock, 0); }

static Dec *dec_of(uint64_t obj) {
    if (!obj) return NULL;
    const uint64_t h = G64(obj);
    if ((uint32_t)(h >> 32) != CODEC_MAGIC) return NULL;
    const uint32_t i = (uint32_t)h;
    return i < MAX_DECODERS && decs[i].dec ? &decs[i] : NULL;
}
static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

/* (the manager: the game makes one, hands it an event, and asks it to decode; the event is what tells the caller that
   a packet came out. Left unsignalled, whatever waits on it waits for ever.) */
static Mgr *mgr_of(uint64_t key) {
    if (!key) return NULL;
    for (int i = 0; i < MAX_MGRS; i++)
        if (mgrs[i].used && mgrs[i].key == key) return &mgrs[i];
    return NULL;
}
static Mgr *mgr_slot(uint64_t key) {   /* (under decs_lock) */
    Mgr *free_one = NULL;
    for (int i = 0; i < MAX_MGRS; i++) {
        if (mgrs[i].used && mgrs[i].key == key) return &mgrs[i];
        if (!mgrs[i].used && !free_one) free_one = &mgrs[i];
    }
    if (!free_one) free_one = &mgrs[0];   /* (the game never makes more than a handful) */
    memset(free_one, 0, sizeof *free_one);
    free_one->used = 1;
    free_one->key = key;
    return free_one;
}
static void q_push(Pkt **head, Pkt **tail, Pkt *p) {
    p->next = NULL;
    if (*tail) (*tail)->next = p; else *head = p;
    *tail = p;
}
static Pkt *q_pop(Pkt **head, Pkt **tail) {
    Pkt *p = *head;
    if (p) { *head = p->next; if (!*head) *tail = NULL; }
    return p;
}
static void q_free(Pkt **head, Pkt **tail) {
    Pkt *p;
    while ((p = q_pop(head, tail)) != NULL) free(p);
}
/* One packet of Nintendo's framing (u32 big-endian payload size, u32 big-endian final range) then the Opus packet.
   Returns the samples made per channel, or -1. */
static int decode_one(Dec *d, const uint8_t *in, size_t in_size, opus_int16 *out, int max_frames) {
    if (!d || !d->dec || !in || in_size < 8 || max_frames <= 0) return -1;
    const uint32_t len = be32(in);
    if (len > in_size - 8) return -1;
    const int n = opus_decode(d->dec, in + 8, (opus_int32)len, out, max_frames, 0);
    return n < 0 ? -1 : n;
}

/* GetHardwareOpusDecoderWorkBufferSize(int sampleRate, int channelCount, ...): the game allocates it; we keep our
   state on the host */
HLE(_ZN2nn5codec36GetHardwareOpusDecoderWorkBufferSizeEiii) { RET(0x1000); }
/* GetHardwareOpusDecoderManagerWorkBufferSize(int, int, nn::TimeSpan, int, int): the same for the decoder manager the
   game's speech path makes (the SDK's own, our decoders keep their state on the host, so any size the game can hand
   back works). */
HLE(_ZN2nn5codec43GetHardwareOpusDecoderManagerWorkBufferSizeEiiNS_8TimeSpanEii) { RET(0x1000); }

/* (the decoder itself: created on the host, its handle in the guest object's first 8 bytes; the shapes below differ
   only in where the arguments sit) */
static uint32_t opus_make_decoder(uint64_t obj, int rate, int channels, uint64_t mgr) {
    if (!obj || rate <= 0 || channels <= 0 || channels > 8) return 0x1F0;
    int err = 0;
    OpusDecoder *d = opus_decoder_create(rate, channels, &err);
    if (!d || err != OPUS_OK) {
        hos_log("codec: Opus decoder %d Hz %d channels not created (%d)", rate, channels, err);
        return 0x1F0;   /* (any failure result) */
    }
    dlock();
    int i = 0;
    while (i < MAX_DECODERS && decs[i].dec) i++;
    if (i == MAX_DECODERS) {
        dunlock();
        opus_decoder_destroy(d);
        return 0x1F0;
    }
    memset(&decs[i], 0, sizeof decs[i]);
    decs[i].pcm = (opus_int16 *)malloc(PCM_MAX);
    if (!decs[i].pcm) {
        opus_decoder_destroy(d);
        dunlock();
        return 0x1F0;
    }
    decs[i].dec = d;
    decs[i].rate = rate;
    decs[i].channels = channels;
    decs[i].mgr = mgr;
    G64(obj) = (uint64_t)CODEC_MAGIC << 32 | (uint32_t)i;
    dunlock();
    static int logged;
    if (logged++ < 8) hos_log_at(HOS_LOG_DEBUG, "codec: Opus decoder %d: %d Hz, %d channels", i, rate, channels);
    return 0;
}

/* InitializeHardwareOpusDecoder(HardwareOpusDecoderType*, int sampleRate, int channelCount, void* workBuffer,
                                 size_t workBufferSize, int option) -> Result */
HLE(_ZN2nn5codec29InitializeHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeEiiPvmi) {
    RET(opus_make_decoder(ARG(0), (int)ARG(1), (int)ARG(2), 0));
}

/* InitializeHardwareOpusDecoder(HardwareOpusDecoderType*, int sampleRate, int channelCount, nn::TimeSpan, Manager*):
   the shape the movie player's audio takes (x0 decoder, x1 rate, x2 channels, x3/x4 TimeSpan, x5 manager). Left to the
   unimplemented path it returned 0 without making a decoder, so the first decode of a film's track had nothing to
   decode with. The manager's own work buffer is the game's; our decoders keep their state on the host. */
HLE(_ZN2nn5codec29InitializeHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeEiiNS_8TimeSpanEPNS0_30HardwareOpusDecoderManagerTypeE) {
    static int logged;
    if (logged++ < 4)
        hos_log("codec: Opus decoder (manager shape): %d Hz, %d channels", (int)ARG(1), (int)ARG(2));
    RET(opus_make_decoder(ARG(0), (int)ARG(1), (int)ARG(2), ARG(4)));
}

/* InitializeHardwareOpusDecoderManager(Manager*, nn::os::SystemEventType*, int, int, nn::TimeSpan, int, int, void*,
                                        size_t) -> Result. The event is the manager's "a decode finished" one on
   hardware; the game waits on it, so create it here (auto-clear, as the manager's is) and leave the rest to the host. */
HLE(_ZN2nn5codec36InitializeHardwareOpusDecoderManagerEPNS0_30HardwareOpusDecoderManagerTypeEPNS_2os15SystemEventTypeEiiNS_8TimeSpanEiiPvm) {
    const uint64_t key = ARG(0), event = ARG(1);
    const int io = (int)ARG(6);
    if (event) hos_system_event_init(event, 1);
    dlock();
    Mgr *m = mgr_slot(key);
    m->event = event;
    m->io_total = io > 0 ? io : 1;
    m->io_used = 0;
    dunlock();
    static int logged;
    if (logged++ < 4)
        hos_log("codec: Opus decoder manager %#llx: %d Hz, %d channels, %d I/O buffers, event %#llx",
                (unsigned long long)key, (int)ARG(2), (int)ARG(3), m ? m->io_total : 0, (unsigned long long)event);
    RET(0);
}
/* FinalizeHardwareOpusDecoderManager(Manager*) */
HLE(_ZN2nn5codec34FinalizeHardwareOpusDecoderManagerEPNS0_30HardwareOpusDecoderManagerTypeE) {
    dlock();
    Mgr *m = mgr_of(ARG(0));
    if (m) { m->used = 0; m->key = 0; m->event = 0; m->io_used = 0; m->io_total = 0; }
    dunlock();
}
/* GetHardwareOpusDecoderManagerFreeIoBufferCount(const Manager*): what the game checks before enqueuing. */
HLE(_ZN2nn5codec46GetHardwareOpusDecoderManagerFreeIoBufferCountEPKNS0_30HardwareOpusDecoderManagerTypeE) {
    dlock();
    Mgr *m = mgr_of(ARG(0));
    int r = m ? m->io_total - m->io_used : 0;
    dunlock();
    RET(r < 0 ? 0 : r);
}
/*
   (the names, for the reader: the manager shape is InitializeHardwareOpusDecoder(decoder, int, int, nn::TimeSpan,
   Manager*) and the manager's own is InitializeHardwareOpusDecoderManager(Manager*, SystemEvent*, int, int, TimeSpan,
   int, int, void*, size_t))
*/
HLE(_ZN2nn5codec27FinalizeHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeE) {
    dlock();
    Dec *d = dec_of(ARG(0));
    if (d) {
        Mgr *m = mgr_of(d->mgr);
        if (m) { m->io_used -= d->nwait + d->ndone; if (m->io_used < 0) m->io_used = 0; }
        q_free(&d->wait, &d->wait_tail);
        q_free(&d->done, &d->done_tail);
        free(d->pcm);
        opus_decoder_destroy(d->dec);
        memset(d, 0, sizeof *d);
        G64(ARG(0)) = 0;
    }
    dunlock();
}
HLE(_ZN2nn5codec24ResetHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeE) {
    dlock();
    Dec *d = dec_of(ARG(0));
    if (d) {
        Mgr *m = mgr_of(d->mgr);
        if (m) { m->io_used -= d->nwait + d->ndone; if (m->io_used < 0) m->io_used = 0; }
        q_free(&d->wait, &d->wait_tail);
        q_free(&d->done, &d->done_tail);
        opus_decoder_ctl(d->dec, OPUS_RESET_STATE);
    }
    dunlock();
    RET(0);
}
HLE(_ZN2nn5codec32GetHardwareOpusDecoderSampleRateEPKNS0_23HardwareOpusDecoderTypeE) {
    Dec *d = dec_of(ARG(0));
    RET(d ? d->rate : 48000);
}
HLE(_ZN2nn5codec34GetHardwareOpusDecoderChannelCountEPKNS0_23HardwareOpusDecoderTypeE) {
    Dec *d = dec_of(ARG(0));
    RET(d ? d->channels : 2);
}

/* GetOpusPacketSize(const uint8* data, size_t size): the size of the packet the header describes, header included */
HLE(_ZN2nn5codec17GetOpusPacketSizeEPKhm) {
    const uint8_t *p = (const uint8_t *)GP(ARG(0));
    const uint64_t size = ARG(1);
    const uint64_t r = size >= 8 ? 8 + (uint64_t)be32(p) : 0;
    static int logged;
    if (logged++ < 6) hos_log_at(HOS_LOG_TRACE, "codec: GetOpusPacketSize(%#llx, %llu): header %08x %08x -> %llu", (unsigned long long)ARG(0),
                              (unsigned long long)size, be32(p), be32(p + 4), (unsigned long long)r);
    RET(r);
}

/* DecodeOpusInterleavedWithHardware(HardwareOpusDecoderType*, size_t* consumed, int* sampleCount, int16* out,
                                     size_t outSize, const void* in, size_t inSize) -> Result */
HLE(_ZN2nn5codec33DecodeOpusInterleavedWithHardwareEPNS0_23HardwareOpusDecoderTypeEPmPiPsmPKvm) {
    Dec *d = dec_of(ARG(0));
    const uint64_t out_size = ARG(4), in_size = ARG(6);
    /* (longshot) both buffers in guest memory, and the frame count an int (a 64-bit size was cut to any int) */
    const uint8_t *in = (const uint8_t *)hos_guest_range(ARG(5), in_size);
    if (!d || in_size < 8 || !in) { RET(0x1F0); return; }
    const uint32_t len = be32(in);
    if (len > in_size - 8) { RET(0x1F0); return; }
    const uint64_t room = out_size / (2 * (uint64_t)d->channels);
    const int frames = room < 5760 ? (int)room : 5760;   /* (Opus' longest packet: 120 ms at 48 kHz) */
    opus_int16 *out = (opus_int16 *)hos_guest_range(ARG(3), (uint64_t)frames * 2 * (uint64_t)d->channels);
    if (!out) { RET(0x1F0); return; }
    const int n = opus_decode(d->dec, in + 8, (opus_int32)len, out, frames, 0);
    static int logged;
    if (logged++ < 6)
        hos_log("codec: decode %u bytes (of %llu) -> %d samples (room for %d)", len, (unsigned long long)in_size, n, frames);
    if (n < 0) { RET(0x1F0); return; }
    if (ARG(1)) G64(ARG(1)) = 8 + (uint64_t)len;
    if (ARG(2)) G32(ARG(2)) = (uint32_t)n;
    RET(0);
}

/* ---- the asynchronous pipeline: Enqueue -> Execute -> Dequeue ------------------------------------------------
   The hardware decoder is not a one-shot call: the game enqueues packets, asks the manager to decode them, then reads
   the PCM back, the manager's SystemEvent telling it a packet is ready. Left to the unimplemented default each of these
   returned 0 and did nothing, so every packet the game queued (XC3's music and cutscene tracks are Opus) was dropped and
   the event it waits on never fired: the sound stayed silent with no stream ever opened. */

/* EnqueueOpusDataToHardwareOpusDecoder(Decoder*, size_t* consumed, const void* in, size_t inSize) -> Result */
HLE(_ZN2nn5codec36EnqueueOpusDataToHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeEPmPKvm) {
    const uint64_t obj = ARG(0), consumed = ARG(1), in = ARG(2), in_size = ARG(3);
    if (consumed) G64(consumed) = 0;
    const uint8_t *src = in_size ? (const uint8_t *)hos_guest_range(in, in_size) : NULL;
    int queued = 0;
    dlock();
    Dec *d = dec_of(obj);
    Mgr *m = d ? mgr_of(d->mgr) : NULL;
    if (d && src && in_size >= 8 && in_size <= PKT_MAX && m && m->io_used < m->io_total) {
        Pkt *pkt = (Pkt *)malloc(sizeof *pkt);
        if (pkt) {
            pkt->n = (uint32_t)in_size;
            pkt->samples = 0;
            memcpy(pkt->d, src, in_size);
            q_push(&d->wait, &d->wait_tail, pkt);
            d->nwait++;
            m->io_used++;
            queued = 1;
        }
    }
    dunlock();
    static int logged;
    if (logged++ < 8)
        hos_log("codec: enqueue %llu bytes -> %s", (unsigned long long)in_size, queued ? "queued" : "refused");
    if (consumed && queued) G64(consumed) = in_size;
    RET(queued ? 0 : 0x3A6F);
}

/* ExecuteHardwareOpusDecoderDecoding(Manager*): decode every waiting packet on the caller's thread, then signal the
   manager's event. */
HLE(_ZN2nn5codec34ExecuteHardwareOpusDecoderDecodingEPNS0_30HardwareOpusDecoderManagerTypeE) {
    const uint64_t key = ARG(0);
    int done = 0;
    uint64_t event = 0;
    dlock();
    Mgr *m = mgr_of(key);
    if (m) {
        event = m->event;
        for (int i = 0; i < MAX_DECODERS; i++) {
            Dec *d = &decs[i];
            if (!d->dec || d->mgr != key) continue;
            const int max_frames = PCM_MAX / (2 * d->channels);
            Pkt *pkt;
            while ((pkt = q_pop(&d->wait, &d->wait_tail)) != NULL) {
                d->nwait--;
                int n = decode_one(d, pkt->d, pkt->n, d->pcm, max_frames);
                if (n <= 0) {   /* (a refused packet still completes, as 20 ms of silence, so the stream stays in step) */
                    static int warned;
                    if (warned++ < 4) hos_log("codec: a %u-byte packet did not decode: silence instead", pkt->n);
                    n = 960;
                    memset(d->pcm, 0, (size_t)n * 2 * (size_t)d->channels);
                }
                pkt->samples = n;
                pkt->n = (uint32_t)((size_t)n * 2 * (size_t)d->channels);
                memcpy(pkt->d, d->pcm, pkt->n);
                q_push(&d->done, &d->done_tail, pkt);
                d->ndone++;
                done++;
            }
        }
    }
    dunlock();
    if (done && event) hos_system_event_signal(event);
    static int logged;
    if (logged++ < 8) hos_log("codec: execute -> %d packet(s) decoded", done);
    RET(m ? 0 : 0x3A6F);
}

/* DequeuePcmInterleavedDataFromHardwareOpusDecoder(Decoder*, int* samples, int16* out, size_t outSize) -> Result */
HLE(_ZN2nn5codec48DequeuePcmInterleavedDataFromHardwareOpusDecoderEPNS0_23HardwareOpusDecoderTypeEPiPsm) {
    const uint64_t obj = ARG(0), samples_p = ARG(1), out = ARG(2), out_size = ARG(3);
    if (samples_p) G32(samples_p) = 0;
    dlock();
    Dec *d = dec_of(obj);
    Pkt *pkt = d ? q_pop(&d->done, &d->done_tail) : NULL;
    if (pkt) {
        Mgr *m = mgr_of(d->mgr);
        d->ndone--;
        if (m) { m->io_used--; if (m->io_used < 0) m->io_used = 0; }
    }
    dunlock();
    if (!pkt) { RET(0x3A6F); return; }
    void *dst = (out && pkt->n <= out_size) ? hos_guest_range(out, pkt->n) : NULL;
    if (dst) {
        memcpy(dst, pkt->d, pkt->n);
        if (samples_p) G32(samples_p) = (uint32_t)pkt->samples;
    }
    free(pkt);
    RET(dst ? 0 : 0x3A6F);
}

HLE(_ZN2nn5codec47GetHardwareOpusDecoderWaitingDecodeRequestCountEPKNS0_23HardwareOpusDecoderTypeE) {
    dlock();
    Dec *d = dec_of(ARG(0));
    const int r = d ? d->nwait : 0;
    dunlock();
    RET(r);
}
HLE(_ZN2nn5codec49GetHardwareOpusDecoderExecutingDecodeRequestCountEPKNS0_23HardwareOpusDecoderTypeE) { RET(0); }
HLE(_ZN2nn5codec49GetHardwareOpusDecoderCompletedDecodeRequestCountEPKNS0_23HardwareOpusDecoderTypeE) {
    dlock();
    Dec *d = dec_of(ARG(0));
    const int r = d ? d->ndone : 0;
    dunlock();
    RET(r);
}
