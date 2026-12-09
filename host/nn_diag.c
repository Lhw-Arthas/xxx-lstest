/* nn::diag: the game's own log lines and aborts. */
#include "hos.h"
#include <stdio.h>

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
    uint64_t sp = c->sp;
    uint64_t saved_lr = (sp && sp + 0x18 < HOS_SPACE_END) ? G64(sp + 0x08) : 0;
    uint64_t saved_x19 = (sp && sp + 0x18 < HOS_SPACE_END) ? G64(sp + 0x10) : 0;
    hos_log("diag: x0(result?)=%#llx saved_x19=%#llx saved_lr=%#llx sp=%#llx",
            (unsigned long long)ARG(0), (unsigned long long)saved_x19,
            (unsigned long long)saved_lr, (unsigned long long)sp);
    hos_fatal(c, "the game aborted (nn::diag::detail::AbortImpl)");
}


/* nn::detail::UnexpectedDefaultImpl(): a switch reached a case the SDK says cannot happen */
HLE(_ZN2nn6detail21UnexpectedDefaultImplEv) { hos_fatal(c, "nn::detail::UnexpectedDefaultImpl"); }

/* nn::diag::GetBacktrace(unsigned long*, int) -> int: none */
HLE(_ZN2nn4diag12GetBacktraceEPmi) { RET(0); }
