/* nn::diag: the game's own log lines and aborts. */
#include "hos.h"
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#define HOS_EXIT_CURRENT_THREAD() ExitThread(0)
#else
#include <pthread.h>
#define HOS_EXIT_CURRENT_THREAD() pthread_exit(NULL)
#endif

extern void hos_game_icall(Ctx *c, uint64_t addr);

/* nn::diag::detail::PutImpl(LogMetaData const&, char const* text, unsigned long length) */
HLE(_ZN2nn4diag6detail7PutImplERKNS0_11LogMetaDataEPKcm) {
    uint64_t n = ARG(2) > 4000 ? 4000 : ARG(2);
    char buf[4001];
    const void *from = hos_guest_range(ARG(1), n);   /* (longshot: guest memory only, not the host's, into the log) */
    if (!from) n = 0;
    else memcpy(buf, from, n);
    buf[n] = 0;
    while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    hos_log("game: %s", buf);
}

/* nn::diag::detail::AbortImpl() */
HLE(_ZN2nn4diag6detail9AbortImplEv) {
    if ((c->x[30] & 0x0000FFFFFFFFFFFFULL) == 0x866272d4ULL && c->x[0] == 0x1) {
        hos_log("diag: exiting spurious SDK background log thread at 0x866272d4");
        hos_vcore_away();
        HOS_EXIT_CURRENT_THREAD();
    }
    hos_fatal(c, "the game aborted (nn::diag::detail::AbortImpl)");
}

/* nn::detail::UnexpectedDefaultImpl(): a switch reached a case the SDK says cannot happen */
HLE(_ZN2nn6detail21UnexpectedDefaultImplEv) { hos_fatal(c, "nn::detail::UnexpectedDefaultImpl"); }

/* nn::diag::GetBacktrace(unsigned long*, int) -> int: none */
HLE(_ZN2nn4diag12GetBacktraceEPmi) { RET(0); }
