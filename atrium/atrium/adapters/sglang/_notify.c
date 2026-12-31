/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * atrium notify groups, native side (atrium.adapters.sglang.notify builds this file with the system C compiler on
 * first use).
 *
 * A group is a set of NIXL transfer handles, each tagged with the layer it fills, and one 32-bit flag word per layer in
 * pinned host memory. One thread here, which never takes the Python interpreter lock and makes no CUDA call, polls the
 * handles (nixlAgent::getXferStatus, resolved from the loaded libnixl) and stores the group's sequence number into a
 * layer's flag once the layer is sealed (no more handles will be added to it) and every handle of it has completed.
 * The forward waits on the GPU for flag >= seq (cuStreamWaitValue32, an_stream_wait below): no scheduler thread ever
 * blocks on a transfer.
 *
 * A group is opened (an_open), given handles (an_add) and sealed layer by layer (an_seal; layer -1 seals every layer
 * and closes the group): a layer's flag does not wait for the transfers of layers posted after it. The caller's
 * calls only queue records; the thread alone touches a group, and frees it once it is closed and quiet. Nothing may
 * be added to a group after it was closed.
 *
 * Status word, low byte (claimed by compare-and-swap from 0): 1 done, 2 a transfer failed, 3 deadline, 4 cancelled,
 * 5 expired (the watchdog below).
 * Bit QUIET (0x100): the group is closed and every handle has reached a final state, so nothing can still write the
 * group's pages: only then may the caller reuse the pages, the flag / status words or release the handles. On 2 / 3 /
 * 4 the thread stores every flag not stored yet at once (no GPU wait is ever left hanging); the pages hold garbage and
 * the caller must not use them (it reads the status before it commits the batch). With an_set_release_at_quiet(1)
 * those flags wait for QUIET instead: a forward past its waits then means nothing writes the pages any more, and the
 * status word, claimed before any flag of a failed group is stored, is final for whoever reads it after the forward.
 * Bit ERRED (0x200), error path only: a handle of a group without per-request bytes ended in error; stored before
 * QUIET, so a reader past a deadline knows at QUIET whether every read of it ended done (EpochReader's scratch).
 * an_set_done_fd(fd): one byte written (never blocking) to fd each time a group is finished (QUIET), so a waiting
 * thread sleeps in read() instead of polling.
 *
 * Per-request failure (an_open with nreq > 0): each handle's layer carries the index of the request it reads for
 * (layer | req << 16), and the nreq bytes after the status word hold one byte per request. A failed transfer marks its
 * request's byte and counts as ended for its layer: the group is not failed, the other requests' pages are right. At
 * the deadline every request with a transfer still in flight is marked (every request while the group is not closed)
 * before the status is claimed. A byte is marked before any flag stored after it, so whoever reads it after a forward
 * past its waits sees it.
 *
 * Post-read checks (a group with nreq > 0): an_add_check gives a group one more handle, prepared by the caller but
 * not posted, that reads an owner's 8-byte words (export word, hold slots) into the caller's registered memory, with
 * the values they must hold. The thread posts it (nixlAgent::postXferReq) once the group is closed and every other
 * handle of its request has ended, all of them successful; then it polls it as any handle, and compares the words
 * read with the expected ones. A mismatch marks the request's byte 2, a failed post or read 3 (a failed data read
 * still marks 1, and its check is never posted). A failed post may have sent some words unless NIXL refused it before
 * its backend ran (NOT_FOUND): a native check then keeps its scratch slot and request for good (an_checks_unquiet), a
 * caller's check stops the process. A native check whose read ends in error keeps them too: nothing proves its words
 * quiet (no stop). The check counts in its layer as a handle does: that layer's flag, and QUIET, wait for it. A
 * check of a group that failed, was cancelled or passed its deadline is never posted.
 *
 * Fault injection (a test arm): an_fail_group(status, seq) names a group, before it is opened, that reports 2 once
 * every handle of it has succeeded, with no flag stored before that (so whoever reads the status after a forward past
 * its waits sees 2). The first call switches the poller to a second compiled copy of its pass that looks for named
 * groups; without a call the pass is the plain one. an_fail_group(NULL, 0) forgets the names and switches back.
 *
 * Watchdog (an_watchdog_start, ATRIUM_SGL_P_LOAD_WATCHDOG): a second thread, which makes no NIXL, CUDA or Python call
 * and takes no lock, so that a load can never stop the forward whatever holds a NIXL agent's mutex (the status call
 * above takes it). Each group opened by generation gets a record; at the group's deadline plus a grace, a group whose
 * status is still 0 with a flag not stored is claimed 5 (every request fails) and all its flags are stored, through
 * the word-generation protocol of an outside writer. The poller claims from 0 only, so it never reports such a group
 * done; it makes it QUIET once its handles end. With the watchdog on a failed group's flags are stored at its claim
 * (never held for QUIET): the caller keeps a failed request's pages out of reuse until QUIET instead. A poller that
 * made no pass for a grace while it has groups is stuck: the native poster stops posting and every group then
 * expires at the next tick, until the poller moves again.
 *
 * Releases (an_release_later, with the watchdog): NIXL's Python binding of releaseXferReq waits for the agent's mutex
 * holding the interpreter lock, so a Python thread releasing while a holder keeps that mutex stopped every Python
 * thread. Handles are queued here instead and this thread releases them after its pass (nixlAgent::releaseXferReq);
 * one that waits for the mutex is a pass that does not end, which the watchdog sees.
 *
 * Tests replace the status call (an_set_status_fn) and the release (an_set_release_fn); no NIC needed.
 *
 * Handoffs take no lock: groups, records, jobs and control requests go into lock-free inboxes (a CAS each) that the
 * consuming thread detaches. A consumer sleeps on a futex only when it is idle; while it has work it can only poll
 * (NIXL completions and the GPU's readiness words wake nobody) it ticks with nanosleep as before, so a producer makes
 * a syscall only to wake an idle consumer: once per batch, never per record, seal, close or grant.
 *
 * The native poster (ap_*, ATRIUM_SGL_P_NATIVE_POST; below) builds and posts a load batch's READs on its own threads
 * through NIXL's C API (libnixl_capi, next to libnixl; tests replace it with ap_set_capi), seals each layer and closes
 * the group itself; the thread above releases the transfers it posted once their group is quiet.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "../../metrics/_granttrace.h"

#define AN_DONE 1u
#define AN_FAILED 2u
#define AN_DEADLINE 3u
#define AN_CANCELLED 4u
#define AN_EXPIRED 5u
#define AN_QUIET 0x100u
#define AN_ERRED 0x200u

typedef int (*status_fn)(const void *agent, void *req);  /* NIXL: 0 success, 1 in progress, < 0 error */
typedef int (*post_fn)(const void *agent, void *req, const void *extra); /* NIXL: 0 / 1 posted, < 0 error */
typedef int (*wait_fn)(void *stream, uint64_t addr, uint32_t value, unsigned int flags);
static int failure_stage = -1;
static uint64_t load_errors = 0;
void an_set_failure_stage(int stage) { __atomic_store_n(&failure_stage, stage, __ATOMIC_RELAXED); }
uint64_t an_load_errors(void) { return __atomic_load_n(&load_errors, __ATOMIC_RELAXED); }

/* A post-read check: n words read into local (the caller's registered memory), and the values they must hold. */
typedef struct chk {
    int n;
    int posted;
    int64_t t_post; /* when it was posted (its request's data reads had all ended) */
    const volatile uint64_t *local;
    struct ap_check_slot *slot; /* native check: registered scratch, returned by the notify thread at QUIET */
    struct chk *next;
    struct rec *record;
    char *peer;
    uint64_t *want, *remote;
} chk;

static void drop_check(chk *c, int quiet);

typedef struct group {
    int n, cap, nlayers;
    void **reqs;
    void **creq;           /* per handle: the C API's request the native poster made (released at quiet), or NULL */
    const void **agent;    /* per handle: the NIXL agent that posted it */
    int *layer;            /* per handle */
    unsigned char *term;   /* per handle: 0 in flight, 1 success, 2 error */
    int *left;             /* per layer: handles not yet successful */
    unsigned char *stored; /* per layer: flag stored */
    unsigned char *sealed; /* per layer: no more handles will come */
    int native_checks;     /* native reservations return before QUIET is published */
    int closed;            /* every layer sealed, nothing more will be queued for the group */
    int broken;            /* a record could not be applied (out of memory): the group fails */
    volatile uint32_t *flags;
    volatile uint32_t *status;
    int64_t *stamps;       /* per layer: when its flag was stored (CLOCK_MONOTONIC ns), or NULL */
    uint32_t seq;
    int64_t deadline_ns;
    int nterm;
    int nreq;              /* per-request failure: requests, their bytes after the status word (0: off) */
    unsigned char *rfail;
    int64_t *grant_box;     /* optional grant mailbox, kept by the caller through QUIET */
    chk **ck;              /* per handle: its check (an_add_check), or NULL for a data read; NULL: no check yet */
    int *rleft;            /* per request: data handles not ended yet (with checks only) */
    unsigned char seen, inject; /* fault injection: looked up (an_fail_group), named */
    struct group *next;
    int64_t **grant_trace;  /* optional fixed diagnostic rows, kept through QUIET */
    int trace_fence;
} group;

/* What a caller queues for a group: handles (n > 0), then a seal (layer >= 0: that layer; -1: all, the group closes;
 * -2: none). */
typedef struct rec {
    struct rec *next;
    group *g;
    const void *agent;
    int n, seal;
    void **reqs, **creqs;
    int *layers;
    chk *ck; /* an_add_check: the one handle's check */
    int inline_one;
    void *one_req, *one_creq;
    int one_layer;
} rec;

static group *incoming = NULL; /* inbox of opened groups (a stack); the notify thread alone detaches it */
static rec *recs_head = NULL;  /* inbox of records (a stack), reversed at detach into publication order */
typedef int (*release_fn)(const void *agent, void *req); /* NIXL releaseXferReq */
typedef struct relrec {
    struct relrec *next;
    int n;
    const void **agents;
    void **reqs;
} relrec;
static relrec *rel_head = NULL; /* inbox of handles to release (a stack; an_release_later) */
static release_fn rel_fn = NULL;
static volatile uint64_t n_released;
#define CTL_FAULT 1u           /* notify_ctl: fault-injection names were published */
static unsigned notify_ctl = 0;
static int notify_idle = 0;    /* the notify thread sleeps on this futex word (1) because it has nothing to poll */
static status_fn get_status = NULL;
/* Chain-only local copy handles. GPU release-writes ready after the layer copy. Descriptor,
 * generation array and ready words stay group-owned through QUIET. */
typedef struct local_read {
    const uint32_t *ready;
    uint32_t seq, n;
    const uint64_t *generation;
    const int64_t *pages;
    const uint64_t *expected;
    uint64_t changed_ranges;
} local_read;
static status_fn remote_status = NULL;
static int local_status(const void *agent, void *req) {
    if (agent) return remote_status(agent, req);
    local_read *r = (local_read *)req;
    if (__atomic_load_n(r->ready, __ATOMIC_ACQUIRE) < r->seq) return 1;
    int before = 0;
    for (uint32_t i = 0; i < r->n; ++i) {
        int bad = __atomic_load_n(&r->generation[r->pages[i]], __ATOMIC_ACQUIRE) != r->expected[i];
        r->changed_ranges += bad && !before;
        before = bad;
    }
    return r->changed_ranges ? -2 : 0;
}
void an_enable_local(void) {
    if (get_status != local_status) { remote_status = get_status; get_status = local_status; }
}
void an_invalidate_pages(uint64_t *generation, const int64_t *pages, int n) {
    for (int i = 0; i < n; ++i)
        __atomic_store_n(&generation[pages[i]],
                         __atomic_load_n(&generation[pages[i]], __ATOMIC_RELAXED) + 1, __ATOMIC_RELEASE);
}

static post_fn post_req = NULL;
static wait_fn stream_wait = NULL;
static pthread_t th;
static volatile int stop_flag = 0, running = 0;
static int64_t poll_ns = 20000;
static volatile int release_at_quiet = 0; /* a failed group's flags are stored once it is QUIET, not at its failure */
static volatile int done_fd = -1;         /* a byte per finished group (O_NONBLOCK write end), or -1 */
static volatile uint64_t n_ok, n_err, n_to, n_cancel, n_polls, n_active, n_groups;
static volatile uint64_t n_passes; /* poller passes (its liveness, for the watchdog) */
static volatile int wd_on = 0;     /* the watchdog runs: a failed group's flags are stored at its claim */
static volatile int wd_isolated = 0; /* the watchdog found the poller stuck: no job posts (gave_up) */
/* checks: posted, matched, a word moved, a hold slot moved, post or read failed, not posted (request failed before),
 * a generation word moved (a host slot's or a gen's page word: address bit 0) */
static volatile uint64_t c_posted, c_ok, c_word, c_hold, c_err, c_skip, c_gen;
static volatile uint64_t c_wait_ns; /* posted -> its read ended, summed: what a checked request adds after its data */
#define AN_NFAIL 256
typedef struct fault_op {
    struct fault_op *next;
    const uint32_t *status;
    uint32_t seq;
} fault_op;
static fault_op *fault_incoming = NULL; /* an_fail_group's names, applied by the notify thread (CTL_FAULT) */
static struct { const volatile uint32_t *st; uint32_t seq; } fails[AN_NFAIL]; /* named groups (notify thread only) */
static unsigned nfails = 0;
static volatile int grants_on = 0; /* pending grants enable the fence-observing copy of the poll pass */
static int64_t grant_deadline(int64_t *box);
static void observe_prepared_fence(int64_t *box);
static int trace_grant_fence(int64_t **trace, int n, int64_t *box);
static volatile int inject_on = 0; /* an_fail_group was called: the poller runs its injecting pass */

static void futex_wait(int *word, int value) { syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, value, NULL, NULL, 0); }
static void futex_wake(int *word) { syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0); }

/* After a publication (a seq_cst CAS or RMW on an inbox): wake the consumer only if it declared itself idle. The
 * seq_cst pair (publish, load idle) against the consumer's (store idle, load inboxes) cannot both miss; while the
 * consumer is ticking the idle word stays 0, unwritten, so this is one load of a shared line and no syscall. */
static inline void consumer_wake(int *idle) {
    if (__atomic_load_n(idle, __ATOMIC_SEQ_CST) && __atomic_exchange_n(idle, 0, __ATOMIC_SEQ_CST)) futex_wake(idle);
}

/* A consumer with nothing to poll: consumer_idle declares it (seq_cst), the caller then rechecks its inboxes and
 * either undoes it (consumer_busy) or sleeps until a producer clears the word (consumer_block; the futex returns at
 * once if that happened after the recheck). */
static inline void consumer_idle(int *idle) { __atomic_store_n(idle, 1, __ATOMIC_SEQ_CST); }
static inline void consumer_busy(int *idle) { __atomic_store_n(idle, 0, __ATOMIC_RELAXED); }
static inline void consumer_block(int *idle) {
    while (__atomic_load_n(idle, __ATOMIC_ACQUIRE)) futex_wait(idle, 1);
}

static inline int notify_pending(void) {
    return __atomic_load_n(&incoming, __ATOMIC_SEQ_CST) || __atomic_load_n(&recs_head, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(&notify_ctl, __ATOMIC_SEQ_CST) || __atomic_load_n(&rel_head, __ATOMIC_SEQ_CST) ||
           __atomic_load_n(&stop_flag, __ATOMIC_SEQ_CST);
}

static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int claim(volatile uint32_t *st, uint32_t to) {
    uint32_t exp = 0;
    return __atomic_compare_exchange_n(st, &exp, to, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

/* Word generations: a hub reuses a group's word range only after the group's QUIET and the range's retirement, and
 * every write of this file's threads precedes QUIET, so they need no check. A writer from outside (a late cancel or
 * request failure) reserves a count in the range's token: generation in the high 32 bits, retiring in bit 31,
 * writers in the low 31 bits. Retirement fails (the hub retries later) while a writer is inside; nothing waits. */
static uint64_t late_writes_dropped;
#define WORD_RETIRING (UINT64_C(1) << 31)
#define WORD_WRITERS (WORD_RETIRING - 1)

uint64_t an_late_writes_dropped(void) { return __atomic_load_n(&late_writes_dropped, __ATOMIC_RELAXED); }

static int word_enter(uint64_t *token, uint64_t generation) {
    uint64_t current = __atomic_load_n(token, __ATOMIC_ACQUIRE);
    for (;;) {
        if (current >> 32 != generation || (current & WORD_RETIRING)) return 0;
        if (__atomic_compare_exchange_n(token, &current, current + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return 1;
    }
}

static int word_writer_enter(uint64_t *token, uint64_t generation) {
    if (word_enter(token, generation)) return 1;
    __atomic_add_fetch(&late_writes_dropped, 1, __ATOMIC_RELAXED);
    return 0;
}

/* 1: the range is retired with no writer inside (the hub may advance and reuse it); 0: not now, or not this one. */
int an_retire_generation(uint64_t *token, uint64_t generation) {
    uint64_t current = __atomic_load_n(token, __ATOMIC_ACQUIRE);
    for (;;) {
        if (current >> 32 != generation) return 0;
        uint64_t retired = current | WORD_RETIRING;
        if (__atomic_compare_exchange_n(token, &current, retired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return (retired & WORD_WRITERS) == 0;
    }
}

/* After a retirement with no writer: every word of the range gets the next generation (atomic stores, since a stale
 * writer may still inspect its token). */
void an_advance_generation(uint64_t *tokens, int count) {
    for (int i = 0; i < count; ++i) {
        uint64_t current = __atomic_load_n(tokens + i, __ATOMIC_ACQUIRE);
        __atomic_store_n(tokens + i, ((current >> 32) + 1) << 32, __ATOMIC_RELEASE);
    }
}

int an_fail_request_generation(unsigned char *failure, uint64_t *token, uint64_t generation) {
    if (!word_writer_enter(token, generation)) return 0;
    __atomic_store_n(failure, 1, __ATOMIC_RELEASE);
    __atomic_sub_fetch(token, 1, __ATOMIC_RELEASE);
    return 1;
}

static void store_flag(group *g, int l) {
    if (!g->stored[l]) {
        if (g->stamps) g->stamps[l] = now_ns();
        __atomic_store_n(&g->flags[l], g->seq, __ATOMIC_RELEASE);
        g->stored[l] = 1;
    }
}

static void free_group(group *g) {
    if (g->ck)
        for (int k = 0; k < g->n; ++k)
            drop_check(g->ck[k], g->closed && g->nterm == g->n && !g->broken);
    free(g->ck);
    free(g->rleft);
    free(g->reqs);
    free(g->creq);
    free(g->agent);
    free(g->layer);
    free(g->term);
    free(g->left);
    free(g->stored);
    free(g->sealed);
    free(g);
}

static void free_rec(rec *r) {
    drop_check(r->ck, 0); /* (NULL once the group took it; an untracked native handle must retain its scratch) */
    if (!r->inline_one) {
        free(r->reqs);
        free(r->creqs);
        free(r->layers);
    }
    if (!r->inline_one) free(r);
}

/* Registered fixed request segments. Only a partition's posting owner allocates; only notify returns published
 * reservations. The return ring is SPSC. Statistics are private to each posting owner and read only for reports. */
typedef struct ap_check_pool ap_check_pool_t;
typedef struct ap_check_partition ap_check_partition;
typedef struct ap_check_slot {
    ap_check_partition *home;
    int index, refs, kept; /* kept: its checks kept for good (keep_slot), one reference each; never comes back */
    chk *checks;
    rec *records;
    uint64_t *local, *want, *remote;
} ap_check_slot;
struct ap_check_partition {
    ap_check_pool_t *pool;
    ap_check_slot *slots;
    int *free_ids, nfree, *returned;
    uint64_t head, tail;
    uint64_t stats[4]; /* scratch empty, checks prepared, check words, unchecked requests */
    int kept; /* kept slots no group refers to (count_kept): they never come back, the partition has that many fewer */
};
struct ap_check_pool {
    ap_check_partition part[2];
    int slots, words, owners, nnames;
    char **names; /* immutable names from READY, shared by every request descriptor */
};

size_t ap_check_segment_bytes(int owners, int words) {
    return (size_t)owners * (sizeof(chk) + sizeof(rec)) + (size_t)words * 3 * sizeof(uint64_t);
}

void *ap_check_pool(void *first, void *second, int slots, int words, int owners, int nnames,
                     const char *const *names) {
    if (!first || !second || slots < 1 || words < 1 || owners < 0 || nnames < 0) return NULL;
    ap_check_pool_t *p = (ap_check_pool_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->slots = slots, p->words = words, p->owners = owners, p->nnames = nnames;
    p->names = (char **)calloc(nnames ? nnames : 1, sizeof(char *));
    if (!p->names) { free(p); return NULL; }
    for (int i = 0; i < nnames; ++i)
        if (!(p->names[i] = strdup(names[i]))) goto bad;
    for (int k = 0; k < 2; ++k) {
        ap_check_partition *a = &p->part[k];
        a->pool = p;
        a->slots = (ap_check_slot *)calloc(slots, sizeof(ap_check_slot));
        a->free_ids = (int *)malloc(sizeof(int) * slots);
        a->returned = (int *)malloc(sizeof(int) * slots);
        if (!a->slots || !a->free_ids || !a->returned) goto bad;
        a->nfree = slots;
        for (int i = 0; i < slots; ++i) {
            a->free_ids[i] = i;
            ap_check_slot *s = &a->slots[i];
            s->home = a, s->index = i;
            char *base = (char *)(k ? second : first) + (size_t)i * ap_check_segment_bytes(owners, words);
            s->checks = (chk *)base;
            s->records = (rec *)(s->checks + owners);
            s->local = (uint64_t *)(s->records + owners);
            s->want = s->local + words, s->remote = s->want + words;
        }
    }
    return p;
bad:
    for (int k = 0; k < 2; ++k)
        free(p->part[k].slots), free(p->part[k].free_ids), free(p->part[k].returned);
    for (int i = 0; i < nnames; ++i) free(p->names[i]);
    free(p->names), free(p);
    return NULL;
}

/* Only after both posting owners stopped. QUIET includes the notify-side return, so no live reservation remains: a
 * slot counts as kept only once no group refers to it (drop_check). -1 while a slot is still out, else the number of
 * slots kept for good it counted (their scratch may still be written: the caller keeps it registered). */
int ap_check_pool_free(void *pool) {
    ap_check_pool_t *p = (ap_check_pool_t *)pool;
    if (!p) return 0;
    int kept = 0;
    for (int k = 0; k < 2; ++k) {
        ap_check_partition *a = &p->part[k];
        uint64_t tail = __atomic_load_n(&a->tail, __ATOMIC_ACQUIRE);
        int n = __atomic_load_n(&a->kept, __ATOMIC_ACQUIRE);
        if ((uint64_t)a->nfree + tail - a->head + (uint64_t)n != (uint64_t)p->slots) return -1;
        kept += n;
    }
    for (int k = 0; k < 2; ++k)
        free(p->part[k].slots), free(p->part[k].free_ids), free(p->part[k].returned);
    for (int i = 0; i < p->nnames; ++i) free(p->names[i]);
    free(p->names), free(p);
    return kept;
}

/* Slots kept for good in both partitions that no group refers to any more (diagnostics; the pool's free counts them). */
int ap_check_pool_kept(void *pool) {
    ap_check_pool_t *p = (ap_check_pool_t *)pool;
    return p ? __atomic_load_n(&p->part[0].kept, __ATOMIC_ACQUIRE) + __atomic_load_n(&p->part[1].kept, __ATOMIC_ACQUIRE)
             : 0;
}

void ap_check_stats(void *pool, uint64_t *out) {
    ap_check_pool_t *p = (ap_check_pool_t *)pool;
    for (int i = 0; i < 4; ++i) out[i] = p->part[0].stats[i] + p->part[1].stats[i];
}

static ap_check_slot *check_take(ap_check_pool_t *p, int partition) {
    ap_check_partition *a = &p->part[partition];
    uint64_t tail = __atomic_load_n(&a->tail, __ATOMIC_ACQUIRE);
    while (a->head != tail) {
        a->free_ids[a->nfree++] = a->returned[a->head % p->slots];
        ++a->head;
    }
    if (!a->nfree) return NULL;
    ap_check_slot *s = &a->slots[a->free_ids[--a->nfree]];
    s->refs = 0;
    return s;
}

static void check_undo(ap_check_slot *s) {
    ap_check_partition *a = s->home;
    a->free_ids[a->nfree++] = s->index;
}

static void count_kept(ap_check_slot *s);

static void drop_check(chk *c, int quiet) {
    if (!c) return;
    ap_check_slot *s = c->slot;
    if (!s) { free(c); return; }
    if (!quiet) return;
    int refs = --s->refs;
    if (!refs) {
        ap_check_partition *a = s->home;
        uint64_t tail = a->tail;
        a->returned[tail % a->pool->slots] = s->index;
        __atomic_store_n(&a->tail, tail + 1, __ATOMIC_RELEASE);
    } else if (refs == s->kept) {
        count_kept(s); /* (error path: only the keeps' references are left, no group refers to the slot) */
    }
}

static inline __attribute__((always_inline)) void undo_checks(chk *head) {
    while (head) {
        chk *c = head;
        head = c->next;
        if (!--c->slot->refs) check_undo(c->slot);
    }
}

/* PLAN payload: owner count, then (READY name index, word count, remote/wanted pairs) for each owner. Source
 * payloads are immutable and prepared when PLAN arrives. A checked data row carries its pointer as word 10. A remote
 * address with bit 0 set is a host slot's generation (nativechecks.gen_words), read at the address without it. */
static chk *make_checks(ap_check_pool_t *p, int partition, int q, int nparts, const int64_t *parts, int *bad, int fields) {
    *bad = 0;
    int found = 0;
    for (int i = 0; i < nparts; ++i)
        if (parts[fields * i + 9] == q && parts[fields * i + 10]) { found = 1; break; }
    if (!found) return NULL;
    ap_check_partition *a = &p->part[partition];
    ap_check_slot *s = check_take(p, partition);
    if (!s) { ++a->stats[0]; ++a->stats[3]; *bad = 1; return NULL; }
    memset(s->checks, 0, sizeof(chk) * p->owners);
    memset(s->records, 0, sizeof(rec) * p->owners);
    int count = 0, used = 0;
    chk *head = NULL, **tail = &head;
    for (int name = 0; name < p->nnames && !*bad; ++name) {
        int start = used;
        for (int i = 0; i < nparts && !*bad; ++i) {
            const int64_t *part = parts + fields * i;
            if (part[9] != q || !part[10]) continue;
            int duplicate = 0;
            for (int j = 0; j < i; ++j)
                if (parts[fields * j + 9] == q && parts[fields * j + 10] == part[10]) { duplicate = 1; break; }
            if (duplicate) continue;
            const int64_t *d = (const int64_t *)part[10];
            int64_t n = *d++;
            if (n < 1 || n > p->owners) { *bad = 1; break; }
            for (int64_t owner = 0; owner < n; ++owner) {
                int64_t ni = *d++, nw = *d++;
                if (ni < 0 || ni >= p->nnames || nw < 1 || nw > p->words) { *bad = 1; break; }
                if (ni == name) {
                    for (int64_t w = 0; w < nw; ++w) {
                        uint64_t remote = (uint64_t)d[2 * w], want = (uint64_t)d[2 * w + 1];
                        int at = (remote & 1) ? used : start; /* (a slot generation: never repeated, no scan) */
                        while (at < used && s->remote[at] != remote) ++at;
                        if (at < used) {
                            if (s->want[at] != want) *bad = 1;
                        } else if (used == p->words) { ++a->stats[0]; *bad = 1; }
                        else s->remote[used] = remote, s->want[used++] = want;
                        if (*bad) break;
                    }
                }
                d += 2 * nw;
                if (*bad) break;
            }
        }
        if (used == start || *bad) continue;
        if (count == p->owners) { ++a->stats[0]; *bad = 1; break; }
        chk *c = &s->checks[count];
        rec *r = &s->records[count++];
        c->n = used - start, c->slot = s, c->local = s->local + start, c->record = r;
        c->want = s->want + start, c->remote = s->remote + start, c->peer = p->names[name];
        r->inline_one = 1, r->reqs = &r->one_req, r->creqs = &r->one_creq, r->layers = &r->one_layer;
        r->one_layer = q << 16, r->n = 1, r->seal = -2, r->ck = c;
        ++s->refs;
        *tail = c, tail = &c->next;
    }
    if (*bad || !count) {
        check_undo(s);
        ++a->stats[3];
        *bad = 1;
        return NULL;
    }
    a->stats[1] += count, a->stats[2] += used;
    return head;
}

/* NIXL's C API, as the native poster and the release below use it (wrapper.h of the NIXL Rust binding): its agent
 * is a pointer to the nixlAgent*, its request a pointer to the nixlXferReqH*. */
typedef int (*dl_new_fn)(int mem, void **dl);
typedef int (*dl_add_fn)(void *dl, uintptr_t addr, size_t len, uint64_t dev);
typedef int (*dl_del_fn)(void *dl);
typedef int (*req_new_fn)(void *agent, int op, void *local, void *remote, const char *peer, void **req, void *opt);
typedef int (*req_post_fn)(void *agent, void *req, void *opt);
typedef int (*req_rel_fn)(void *agent, void *req);
typedef int (*req_del_fn)(void *req);
static struct {
    dl_new_fn dl_new;
    dl_add_fn dl_add;
    dl_del_fn dl_del;
    req_new_fn req_new;
    req_post_fn post;
    req_rel_fn rel;
    req_del_fn req_del;
} capi;
static volatile uint64_t n_ap_batches, n_ap_xfers, n_rel_err, n_rel, n_ap_given_up;
static volatile uint64_t c_unquiet; /* checks whose failed post or read may still land: scratch and request kept */

uint64_t an_checks_unquiet(void) { return __atomic_load_n(&c_unquiet, __ATOMIC_RELAXED); }
/* Error path: a check whose words may still land keeps its slot for good (its scratch is never reused): one more
 * reference per kept check, so the slot never comes back (drop_check counts it once no group refers to it). */
static void keep_slot(chk *c) {
    ++c->slot->refs, ++c->slot->kept;
    __atomic_add_fetch(&c_unquiet, 1, __ATOMIC_RELAXED);
}

/* A kept slot no group refers to any more: counted in its partition, the last access to the pool (the pool's free may
 * run once it is). The pool is fixed, so one warning when a partition's kept slots reach 1/8 of it and one at 1/2;
 * with none free, a checked request fails its check (cause 3) and recomputes. */
static void count_kept(ap_check_slot *s) {
    ap_check_partition *a = s->home;
    int all = a->pool->slots, part = (int)(a - a->pool->part);
    int n = __atomic_add_fetch(&a->kept, 1, __ATOMIC_ACQ_REL);
    if (n == (all + 7) / 8 || n == (all + 1) / 2)
        fprintf(stderr, "ATRIUM_SGL WARNING: native check partition %d: %d of %d request slots kept for good (reads "
                "that ended in error); with none free, a checked request fails and recomputes (checks_unquiet)\n",
                part, n, all);
}
static volatile uint64_t n_reads_unquiet; /* load data READs whose polled status was negative (read_unquiet) */
uint64_t an_reads_unquiet(void) { return __atomic_load_n(&n_reads_unquiet, __ATOMIC_RELAXED); }

/* A post that returned < 0 once NIXL's backend had it may have sent some of its descriptors (UCX: a later one failed,
 * or the flush after the last one did, ucx_backend.cpp:1219-1252), and NIXL keeps the error without asking the
 * backend again, so nothing proves them quiet. Their pages go back to the engine with the failed request: the process
 * stops before the flag of their layer is stored, its reason in a private file (exit70-<host>-<pid>.txt in the
 * directory an_set_failure_identity names, /tmp by default; O_NONBLOCK keeps a FIFO from holding the stop, but a
 * regular file on a stalled network file system can still wait). NIXL 1.5.2 refuses with NOT_FOUND only before its
 * backend runs (a stale remote section, nixl_agent.cpp:1132-1138): such a post sent nothing and fails its request
 * alone. NOT_FOUND as the C API returns it, and as nixlAgent::postXferReq does: */
#define CAPI_NOT_FOUND (-6)
#define NIXL_NOT_FOUND (-4)
static char failure_dir[PATH_MAX] = "/tmp", failure_rank[256] = "unbound";
static int failure_fd = -1, notfound_quiet = 0;
/* Startup only, before posting starts. No Python callback or environment lookup on the error path. */
void an_set_failure_identity(const char *directory, const char *rank) {
    snprintf(failure_dir, sizeof(failure_dir), "%s", directory && *directory ? directory : "/tmp");
    snprintf(failure_rank, sizeof(failure_rank), "%s", rank ? rank : "unbound");
}
/* The reason file the process opened at startup (atrium.platform.fatal): a stop only writes to it. */
void an_set_failure_fd(int fd) { failure_fd = fd; }
/* Whether NOT_FOUND proves a post sent nothing (the NIXL version it was checked for: nic.notfound_quiet). */
void an_set_notfound_quiet(int on) { notfound_quiet = on; }
static __attribute__((noreturn)) void unquiet_stop(const char *what, int status, int64_t n, uint32_t seq) {
    char path[PATH_MAX], line[768], host[128] = "unknown";
    gethostname(host, sizeof(host) - 1);
    int pn = snprintf(path, sizeof(path), "%s/exit70-%s-%ld.txt", failure_dir, host, (long)getpid());
    int ln = snprintf(line, sizeof(line), "reason=unquiet_%s_post rank=%s stage=%d pid=%ld group=%u "
                      "status=%d rows=%lld; nothing can prove them quiet before reuse\n",
                      what, failure_rank, __atomic_load_n(&failure_stage, __ATOMIC_RELAXED),
                      (long)getpid(), seq, status, (long long)n);
    if (ln > 0 && ln < (int)sizeof(line)) {
        int own = failure_fd < 0;
        int fd = !own ? failure_fd
                      : pn > 0 && pn < (int)sizeof(path) ? open(path, O_WRONLY | O_CREAT | O_APPEND | O_NONBLOCK
                                                                         | O_NOFOLLOW, 0600) : -1;
        if (fd >= 0) {
            struct stat st;
            if (!own || (!fstat(fd, &st) && S_ISREG(st.st_mode))) {  /* (the startup file was checked then) */
                ssize_t wrote = write(fd, line, (size_t)ln);
                (void)wrote;
            }
            if (own) close(fd);
        }
    }
    _Exit(70); /* never block on a shared logging pipe, change its flags, or release uncertain ownership */
}

/* The transfers the native poster made for a quiet group go back (the notify thread, before it frees the group). */
static void release_posted(group *g) {
    for (int k = 0; g->creq && k < g->n; ++k) {
        if (!g->creq[k]) continue;
        const void *inner = g->agent[k];
        int a = capi.rel((void *)&inner, g->creq[k]), b = capi.req_del(g->creq[k]);
        if (a || b)
            __atomic_add_fetch(&n_rel_err, 1, __ATOMIC_RELAXED);
        else
            __atomic_add_fetch(&n_rel, 1, __ATOMIC_RELAXED);
    }
}

/* A queued record applied to its group (the thread only). */
static void apply(rec *r) {
    group *g = r->g;
    if (r->n > 0) {
        if (g->n + r->n > g->cap) {
            int cap = g->cap ? g->cap : 16;
            while (cap < g->n + r->n) cap *= 2;
            void **q = (void **)realloc(g->reqs, sizeof(void *) * cap);
            if (q) g->reqs = q;
            void **c = (void **)realloc(g->creq, sizeof(void *) * cap);
            if (c) g->creq = c;
            const void **a = (const void **)realloc(g->agent, sizeof(void *) * cap);
            if (a) g->agent = a;
            int *l = (int *)realloc(g->layer, sizeof(int) * cap);
            if (l) g->layer = l;
            unsigned char *t = (unsigned char *)realloc(g->term, cap);
            if (t) g->term = t;
            chk **checks = NULL;
            if (g->ck) {
                checks = (chk **)realloc(g->ck, sizeof(chk *) * cap);
                if (checks) {
                    memset(checks + g->cap, 0, sizeof(chk *) * (cap - g->cap));
                    g->ck = checks;
                }
            }
            if (q && c && a && l && t && (!g->ck || checks)) g->cap = cap;
        }
        if (r->ck && !g->ck && g->n + r->n <= g->cap) { /* the group's first check */
            g->ck = (chk **)calloc(g->cap, sizeof(chk *));
            if (!g->ck) g->broken = 1;
        }
        if (r->ck && !g->rleft && g->nreq) {
            g->rleft = (int *)calloc(g->nreq, sizeof(int));
            if (!g->rleft) g->broken = 1;
            else
                for (int k = 0; k < g->n; ++k)
                    if (!g->ck || !g->ck[k]) g->rleft[g->layer[k] >> 16] += !g->term[k];
        }
        if (g->n + r->n > g->cap || g->broken) {
            g->broken = 1; /* its handles are not tracked: the group must not report done, nor quiet */
        } else {
            memcpy(g->reqs + g->n, r->reqs, sizeof(void *) * r->n);
            if (r->creqs) memcpy(g->creq + g->n, r->creqs, sizeof(void *) * r->n);
            else memset(g->creq + g->n, 0, sizeof(void *) * r->n);
            memcpy(g->layer + g->n, r->layers, sizeof(int) * r->n);
            memset(g->term + g->n, 0, r->n);
            for (int k = 0; k < r->n; ++k) {
                g->left[r->layers[k] & 0xffff]++;
                g->agent[g->n + k] = r->agent;
                if (g->ck) g->ck[g->n + k] = NULL;
                if (g->rleft && !r->ck) g->rleft[r->layers[k] >> 16]++;
            }
            if (r->ck) {
                g->ck[g->n] = r->ck;
                if (r->ck->slot) g->native_checks = 1;
                r->ck = NULL;
            }
            g->n += r->n;
        }
    }
    if (r->seal >= 0) {
        g->sealed[r->seal] = 1;
    } else if (r->seal == -1) {
        memset(g->sealed, 1, g->nlayers);
        g->closed = 1;
    }
}

void ap_sweep(void);

/* First cause only: data read, moved words, check failure, expired grant, short grant, failed post. Reporting
 * stays native even on failure: a scheduler holding the interpreter lock behind a GPU wait cannot delay its flags. */
static int mark_at(group *g, int rq, unsigned char why, int64_t fence, int64_t deadline) {
    unsigned char empty = 0;
    if (__atomic_compare_exchange_n(&g->rfail[rq], &empty, why, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
        static const char *cause[] = {"", "load_errors", "read_moved", "load_errors", "grant_expired",
                                      "pick_short_late", "load_errors"};
        if (why == 1 || why == 3 || why == 6) __atomic_add_fetch(&load_errors, 1, __ATOMIC_RELAXED);
        char tail[96] = "", f[32] = "-", d[32] = "-";
        if (why == 4) { /* (an expiry: now, its batch fence and deadline in epoch ms, CLOCK_REALTIME; "-": not known) */
            struct timespec r;
            clock_gettime(CLOCK_REALTIME, &r);
            int64_t mono = now_ns(), off = (int64_t)r.tv_sec * 1000000000LL + r.tv_nsec - mono;
            if (fence) snprintf(f, sizeof f, "%.3f", (double)(fence + off) / 1e6);
            if (deadline) snprintf(d, sizeof d, "%.3f", (double)(deadline + off) / 1e6);
            snprintf(tail, sizeof tail, " t_ms=%.3f fence_ms=%s deadline_ms=%s", (double)(mono + off) / 1e6, f, d);
        }
        fprintf(stderr, "ATRIUM_SGL P stage %d: load seq %u request_index %d failed cause=%s%s\n",
                __atomic_load_n(&failure_stage, __ATOMIC_RELAXED), g->seq, rq, cause[why], tail);
        return 1;
    }
    return 0;
}

static inline int mark(group *g, int rq, unsigned char why) { return mark_at(g, rq, why, 0, 0); }

/* A load's data READ (handle k) whose polled status is negative: nothing proves it quiet, and its request's pages go
 * back to the engine at the batch's result (no engine call keeps them). Every one is
 * counted; the line, once per request (the READ that failed it first: one failed peer fails many READs). */
static void read_unquiet(group *g, int k, int st) {
    __atomic_add_fetch(&n_reads_unquiet, 1, __ATOMIC_RELAXED);
    if (!mark(g, g->layer[k] >> 16, 1)) return; /* (before its layer's flag: a release store) */
    fprintf(stderr, "ATRIUM_SGL P stage %d: load seq %u request_index %d layer %d: READ ended with status %d; its "
            "request computes, its pages go back to the engine (load_reads_unquiet)\n",
            __atomic_load_n(&failure_stage, __ATOMIC_RELAXED), g->seq, g->layer[k] >> 16, g->layer[k] & 0xffff, st);
}

/* Deadline of a per-request group: the requests whose reads did not all end (all of them while it is open). */
static void late(group *g) {
    if (!g->closed) {
        for (int k = 0; k < g->nreq; ++k) mark(g, k, 1);
        return;
    }
    for (int k = 0; k < g->n; ++k)
        if (!g->term[k]) mark(g, g->layer[k] >> 16, 1);
}

/* Check handle k ends: term 1 (its request failed before: nothing to check), 2 (never posted, or its read failed). */
static inline void end_check(group *g, int k, unsigned char term) {
    g->term[k] = term;
    g->nterm++;
    --g->left[g->layer[k] & 0xffff];
}

/* A check's read completed: 0 every word holds its value, 2 one moved (the first moved word: export, hold or a
 * generation). A moved word is named on one line with what it reads now: a hold slot's last mover is its cause
 * (protocol.HOLD_CAUSES, in that order), a generation word's 0 is a gen's page gone back to its pool; a prefill tier
 * page's SID word (address bit 1, chainchecks.py) names the SID the reader's plan has there (its want - 1). */
static unsigned char verify(const chk *c, const group *g, int rq) {
    static const char *hold_cause[] = {"claim", "make_room", "retract", "partial_end", "degrade", "reset", "drop",
                                       "replaced"};
    for (int i = 0; i < c->n; ++i)
        if (c->local[i] != c->want[i]) {
            uint64_t got = c->local[i], want = c->want[i];
            int gen = c->remote && (c->remote[i] & 1);
            __atomic_add_fetch(gen ? &c_gen : i == 0 ? &c_word : &c_hold, 1, __ATOMIC_RELAXED);
            char mover[64];
            if (gen && (c->remote[i] & 2))
                snprintf(mover, sizeof mover, "%s sid=%llu", got ? "written_again" : "page_freed",
                         (unsigned long long)(want - 1));
            else if (gen) snprintf(mover, sizeof mover, "%s", got ? "written_again" : "page_freed");
            else if (i == 0) snprintf(mover, sizeof mover, "export_word");
            else snprintf(mover, sizeof mover, "%s moves=%llu kept=%llu", hold_cause[got & 7],
                          (unsigned long long)(((got >> 3) - (want >> 3)) & ((1ULL << 37) - 1)),
                          (unsigned long long)(got >> 40));
            fprintf(stderr, "ATRIUM_SGL P stage %d: load seq %u request_index %d check moved: owner %s word %d of %d "
                    "%s want 0x%llx got 0x%llx last_mover=%s\n", __atomic_load_n(&failure_stage, __ATOMIC_RELAXED),
                    g->seq, rq, c->peer ? c->peer : "-", i, c->n, gen ? "generation" : i == 0 ? "export" : "hold",
                    (unsigned long long)want, (unsigned long long)got, mover);
            return 2;
        }
    __atomic_add_fetch(&c_ok, 1, __ATOMIC_RELAXED);
    return 0;
}

/* A check not posted yet (handle k, of request rq): posted once the group is closed and its request's data reads all
 * ended without failure; ended unposted once the group ended (st0) or its request failed. Returns 1 when posted. */
static int post_check(group *g, int k, uint32_t st0, int stopping) {
    int rq = g->layer[k] >> 16;
    if (st0 || stopping) {
        end_check(g, k, 2);
        return 0;
    }
    if (!g->closed || !g->rleft || g->rleft[rq] > 0) return 0; /* (no rleft: a broken group, failed next pass) */
    if (g->rfail[rq]) {
        __atomic_add_fetch(&c_skip, 1, __ATOMIC_RELAXED);
        end_check(g, k, 1);
        return 0;
    }
    const void *inner = g->agent[k];
    int s = g->creq[k] ? capi.post((void *)&inner, g->creq[k], NULL)
                      : post_req ? post_req(inner, g->reqs[k], NULL) : -1;
    if (s < 0) {
        chk *c = g->ck[k];
        if (g->creq[k] ? s != CAPI_NOT_FOUND || !notfound_quiet
                       : post_req && (s != NIXL_NOT_FOUND || !notfound_quiet)) { /* (some words may still land) */
            if (!c->slot) unquiet_stop("check", s, c->n, g->seq);
            keep_slot(c), g->creq[k] = NULL;
        }
        __atomic_add_fetch(&c_err, 1, __ATOMIC_RELAXED);
        mark(g, rq, 3);
        end_check(g, k, 2);
        return 0;
    }
    g->ck[k]->posted = 1;
    g->ck[k]->t_post = now_ns();
    __atomic_add_fetch(&c_posted, 1, __ATOMIC_RELAXED);
    return 1;
}

static int named(const group *g) { /* (the injecting pass only) */
    int hit = 0;
    for (int k = 0; k < AN_NFAIL && !hit; ++k)
        if (fails[k].st == g->status && fails[k].seq == g->seq) {
            fails[k].st = NULL;
            hit = 1;
        }
    return hit;
}

/* The notify thread applies an_fail_group's names in publication order (CTL_FAULT). */
static void apply_faults(void) {
    fault_op *stack = __atomic_exchange_n(&fault_incoming, NULL, __ATOMIC_ACQUIRE), *ops = NULL;
    while (stack) {
        fault_op *next = stack->next;
        stack->next = ops, ops = stack, stack = next;
    }
    while (ops) {
        fault_op *op = ops;
        ops = op->next;
        if (op->status) {
            unsigned k = nfails++ % AN_NFAIL; /* (a name never looked up, its group polled in Python: overwritten) */
            fails[k].st = op->status, fails[k].seq = op->seq;
        } else {
            memset(fails, 0, sizeof fails);
            nfails = 0;
        }
        free(op);
    }
    inject_on = nfails != 0;
}

/* One pass over a group; returns 1 when the group is finished (QUIET stored) and can be dropped. inj is a constant
 * at each call: the plain pass compiles without injection or grant-fence observation. The latter runs before status
 * polling, so a blocked poster cannot delay another batch's grant deadline. */
static inline __attribute__((always_inline)) int step(group *g, int stopping, const int inj, const int grants) {
    if (grants) {
        int64_t *box = __atomic_load_n(&g->grant_box, __ATOMIC_ACQUIRE);
        if (box && !__atomic_load_n(&box[2], __ATOMIC_ACQUIRE)) {
            int64_t end = grant_deadline(box);
            if (g->grant_trace && (end || box[3] < 0) && !g->trace_fence) {
                g->trace_fence = trace_grant_fence(g->grant_trace, g->nreq, box);
            }
        }
    }
    if (inj && !g->seen) {
        g->seen = 1;
        g->inject = (unsigned char)named(g);
    }
    const int hold = inj && g->inject; /* every flag waits for the claim below */
    int anyerr = g->broken;
    chk **ck = g->ck;
    for (int k = 0; k < g->n; ++k) {
        if (g->term[k]) continue;
        chk *c = ck ? ck[k] : NULL;
        if (c && !c->posted) continue; /* (posted after this pass's data reads, below) */
        int st = get_status(g->agent[k], g->reqs[k]);
        __atomic_add_fetch(&n_polls, 1, __ATOMIC_RELAXED);
        if (st == 1) continue;
        g->term[k] = st == 0 ? 1 : 2;
        g->nterm++;
        if (c) { /* (its request's byte before its layer's flag) */
            __atomic_add_fetch(&c_wait_ns, (uint64_t)(now_ns() - c->t_post), __ATOMIC_RELAXED);
            unsigned char why = st == 0 ? verify(c, g, g->layer[k] >> 16) : 3;
            if (st != 0) {
                __atomic_add_fetch(&c_err, 1, __ATOMIC_RELAXED);
                if (c->slot) keep_slot(c), g->creq[k] = NULL; /* (ended in error: nothing proves its words quiet) */
            }
            if (why) mark(g, g->layer[k] >> 16, why);
            --g->left[g->layer[k] & 0xffff];
            continue;
        }
        if (g->rleft) --g->rleft[g->layer[k] >> 16];
        if (st != 0) {
            if (!g->rfail) {
                anyerr = 1;
                continue;
            }
            if (g->agent[k]) read_unquiet(g, k, st);
            else mark(g, g->layer[k] >> 16, 2); /* a local copy whose pages changed: release before the layer flag */
        }
        --g->left[g->layer[k] & 0xffff];
    }
    if (ck) { /* a request whose last data read ended in this pass is checked in it */
        uint32_t st0 = __atomic_load_n(g->status, __ATOMIC_ACQUIRE) & 0xff;
        for (int k = 0; k < g->n; ++k)
            if (!g->term[k] && ck[k] && !ck[k]->posted) post_check(g, k, st0, stopping);
    }
    uint32_t cur = __atomic_load_n(g->status, __ATOMIC_ACQUIRE) & 0xff;
    int allterm = g->closed && g->nterm == g->n && !g->broken;
    if (cur == 0) {
        if (anyerr) {
            if (claim(g->status, AN_FAILED)) __atomic_add_fetch(&n_err, 1, __ATOMIC_RELAXED);
        } else {
            int ok = allterm;
            for (int l = 0; l < g->nlayers; ++l) { /* a sealed layer whose transfers all landed: its flag, now */
                if (g->left[l] > 0) ok = 0;
                else if (g->sealed[l] && !hold) store_flag(g, l);
            }
            if (ok) {
                if (claim(g->status, hold ? AN_FAILED : AN_DONE))
                    __atomic_add_fetch(hold ? &n_err : &n_ok, 1, __ATOMIC_RELAXED);
            } else if (stopping || now_ns() >= g->deadline_ns) { /* (the time after the status calls above) */
                if (g->rfail) late(g);
                if (claim(g->status, AN_DEADLINE)) __atomic_add_fetch(&n_to, 1, __ATOMIC_RELAXED);
                ap_sweep(); /* (a native poster's job of it not started yet closes it now) */
            }
        }
        cur = __atomic_load_n(g->status, __ATOMIC_ACQUIRE) & 0xff;
    }
    if (anyerr && cur != 0) __atomic_or_fetch(g->status, AN_ERRED, __ATOMIC_RELAXED); /* (before QUIET, below) */
    if (cur != 0 && cur != AN_DONE && (!release_at_quiet || allterm || stopping || wd_on))
        for (int l = 0; l < g->nlayers; ++l) store_flag(g, l); /* release every GPU wait at the first final state */
    if (cur == AN_CANCELLED && allterm) __atomic_add_fetch(&n_cancel, 1, __ATOMIC_RELAXED);
    if (cur != 0 && (allterm || stopping)) {
        /* stopping: handles still in flight are the caller's to drain; QUIET only when they are all final */
        if (allterm && !g->native_checks) __atomic_or_fetch(g->status, AN_QUIET, __ATOMIC_ACQ_REL);
        return allterm || stopping;
    }
    return 0;
}

/* One pass over the active groups (inj: a constant, as for step); returns the list left. */
static inline __attribute__((always_inline)) group *walk(group *act, int stopping, const int inj, const int grants) {
    group **pp = &act;
    while (*pp) {
        group *g = *pp;
        if (step(g, stopping, inj, grants)) {
            *pp = g->next;
            __atomic_sub_fetch(&n_active, 1, __ATOMIC_RELAXED);
            if (g->closed && g->nterm == g->n && !g->broken) release_posted(g); /* (quiet: nothing writes) */
            if (g->native_checks && g->closed && g->nterm == g->n && !g->broken) {
                for (int k = 0; k < g->n; ++k) { drop_check(g->ck[k], 1); g->ck[k] = NULL; }
                /* No later access to a segment: owners may now free the pool after observing QUIET. */
                __atomic_or_fetch(g->status, AN_QUIET, __ATOMIC_RELEASE);
            }
            free_group(g);
            int fd = done_fd;
            if (fd >= 0) {
                char b = 1;
                ssize_t w = write(fd, &b, 1); /* (a full pipe already holds a wake-up) */
                (void)w;
            }
        } else {
            pp = &g->next;
        }
    }
    return act;
}

static void *loop(void *arg) {
    (void)arg;
    group *act = NULL;
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0); /* 1 us: the default 50 us slack makes a 20 us poll a 70 us one */
    for (;;) {
        int stopping = __atomic_load_n(&stop_flag, __ATOMIC_ACQUIRE);
        /* An empty inbox costs a load, never an RMW; an item published after the load waits for the next pass. */
        group *opened = __atomic_load_n(&incoming, __ATOMIC_RELAXED)
                            ? __atomic_exchange_n(&incoming, NULL, __ATOMIC_ACQUIRE) : NULL;
        while (opened) { /* take new groups, keeping submission order roughly (no producer touches them now) */
            group *g = opened;
            opened = g->next;
            g->next = act;
            act = g;
        }
        rec *stack = __atomic_load_n(&recs_head, __ATOMIC_RELAXED)
                         ? __atomic_exchange_n(&recs_head, NULL, __ATOMIC_ACQUIRE) : NULL, *r = NULL;
        while (stack) {
            rec *next = stack->next;
            stack->next = r, r = stack, stack = next;
        }
        unsigned ctl = __atomic_load_n(&notify_ctl, __ATOMIC_RELAXED)
                           ? __atomic_exchange_n(&notify_ctl, 0, __ATOMIC_ACQUIRE) : 0;
        while (r) { /* in the order they were queued (a group's records always follow its an_open) */
            rec *nx = r->next;
            apply(r);
            free_rec(r);
            r = nx;
        }
        if (ctl & CTL_FAULT) apply_faults();
        if (__atomic_load_n(&grants_on, __ATOMIC_RELAXED))
            act = inject_on ? walk(act, stopping, 1, 1) : walk(act, stopping, 0, 1);
        else
            act = inject_on ? walk(act, stopping, 1, 0) : walk(act, stopping, 0, 0);
        relrec *rl = __atomic_load_n(&rel_head, __ATOMIC_RELAXED)
                         ? __atomic_exchange_n(&rel_head, NULL, __ATOMIC_ACQUIRE) : NULL;
        while (rl) { /* (after the pass: a release waiting for the agent's mutex delays this pass's count) */
            relrec *nx = rl->next;
            for (int k = 0; k < rl->n; ++k) rel_fn(rl->agents[k], rl->reqs[k]);
            __atomic_add_fetch(&n_released, (uint64_t)rl->n, __ATOMIC_RELAXED);
            free(rl->agents);
            free(rl->reqs);
            free(rl);
            rl = nx;
        }
        if (stopping) break;
        __atomic_store_n(&n_passes, n_passes + 1, __ATOMIC_RELAXED);
        if (act) { /* (NIXL completions wake nobody: polled, as before; producers never wake a ticking thread) */
            struct timespec s = {0, poll_ns};
            nanosleep(&s, NULL);
        } else {
            consumer_idle(&notify_idle);
            if (notify_pending()) consumer_busy(&notify_idle);
            else consumer_block(&notify_idle);
        }
    }
    __atomic_store_n(&running, 0, __ATOMIC_RELEASE);
    return NULL;
}

/* libnixl: path of the loaded libnixl.so (NULL: no NIXL poller; tests set one with an_set_status_fn).
 * Returns 0 ok, -1 libnixl not loadable, -2 symbol missing, -3 thread. */
int an_start(const char *libnixl) {
    if (__atomic_load_n(&running, __ATOMIC_ACQUIRE)) return 0;
    if (libnixl && libnixl[0]) {
        void *h = dlopen(libnixl, RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen(libnixl, RTLD_NOW);
        if (!h) return -1;
        status_fn f = (status_fn)dlsym(h, "_ZNK9nixlAgent13getXferStatusEP12nixlXferReqH");
        if (!f) return -2;
        if (get_status == local_status) remote_status = f; else get_status = f;
        /* (optional: without it no check is ever posted, an_can_post says so) */
        post_req = (post_fn)dlsym(h, "_ZNK9nixlAgent11postXferReqEP12nixlXferReqHPK21nixlAgentOptionalArgs");
        /* (optional: without it nothing is queued for release, an_release_ready says so) */
        rel_fn = (release_fn)dlsym(h, "_ZNK9nixlAgent14releaseXferReqEP12nixlXferReqH");
    }
    if (!get_status) return -2;
    stop_flag = 0;
    running = 1;
    if (pthread_create(&th, NULL, loop, NULL) != 0) {
        running = 0;
        return -3;
    }
    return 0;
}

void an_stop(void) {
    if (!__atomic_load_n(&running, __ATOMIC_ACQUIRE)) return;
    __atomic_store_n(&stop_flag, 1, __ATOMIC_SEQ_CST);
    consumer_wake(&notify_idle);
    pthread_join(th, NULL);
}

void an_set_status_fn(status_fn f) {
    if (get_status == local_status) remote_status = f; else get_status = f;
}
void an_set_post_fn(post_fn f) { post_req = f; }
void an_set_release_fn(release_fn f) { rel_fn = f; }
int an_release_ready(void) { return rel_fn != NULL; }
uint64_t an_released(void) { return n_released; }

/* n handles (reqs[k] of agents[k]) that reached a final state or are given up, released by the notify thread
 * (header). Returns 0, -1 no release call or no thread (nothing queued), -2 out of memory (nothing queued). */
int an_release_later(int n, const void *const *agents, void *const *reqs) {
    if (!rel_fn || !__atomic_load_n(&running, __ATOMIC_ACQUIRE)) return -1;
    if (n <= 0) return 0;
    relrec *r = (relrec *)malloc(sizeof *r);
    const void **a = (const void **)malloc(sizeof(void *) * n);
    void **q = (void **)malloc(sizeof(void *) * n);
    if (!r || !a || !q) {
        free(r);
        free(a);
        free(q);
        return -2;
    }
    memcpy(a, agents, sizeof(void *) * n);
    memcpy(q, reqs, sizeof(void *) * n);
    r->n = n, r->agents = a, r->reqs = q;
    relrec *head = __atomic_load_n(&rel_head, __ATOMIC_RELAXED);
    do { r->next = head; }
    while (!__atomic_compare_exchange_n(&rel_head, &head, r, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    consumer_wake(&notify_idle);
    return 0;
}
int an_can_post(void) { return post_req != NULL; }
int an_post_of(const void *agent, void *req) { return post_req ? post_req(agent, req, NULL) : -99; }
void an_set_poll_us(int64_t us) { poll_ns = us * 1000; }
void an_set_release_at_quiet(int on) { release_at_quiet = on; }
void an_set_done_fd(int fd) { done_fd = fd; }

/* Fault injection (header): the named group fails once its handles all succeed; status NULL forgets every name and
 * turns the injecting pass off. Applied by the notify thread before its next pass. Returns 0, -4 out of memory. */
int an_fail_group(const uint32_t *status, uint32_t seq) {
    fault_op *op = (fault_op *)malloc(sizeof *op);
    if (!op) return -4;
    op->status = status, op->seq = seq;
    fault_op *head = __atomic_load_n(&fault_incoming, __ATOMIC_RELAXED);
    do { op->next = head; }
    while (!__atomic_compare_exchange_n(&fault_incoming, &head, op, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
    __atomic_or_fetch(&notify_ctl, CTL_FAULT, __ATOMIC_SEQ_CST);
    consumer_wake(&notify_idle);
    return 0;
}
int an_running(void) { return __atomic_load_n(&running, __ATOMIC_ACQUIRE); }
int an_status_of(const void *agent, void *req) { return get_status ? get_status(agent, req) : -99; }

/* A new group: flag words flags[0..nlayers), a status word that must read 0, the deadline from now; stamps (or NULL):
 * nlayers words that get the time each flag is stored; nreq > 0: per-request failure, nreq bytes after the status word
 * that must read 0 (header). Returns the group (for an_add, until it is closed), or NULL: thread not running, bad
 * arguments, status word not 0, out of memory. */
void *an_open(int nlayers, uint32_t *flags, uint32_t *status, uint32_t seq, int64_t timeout_ns, int64_t *stamps,
              int nreq) {
    if (!__atomic_load_n(&running, __ATOMIC_ACQUIRE)) return NULL;
    if (nlayers < 1 || nlayers > 0xffff || nreq < 0 || nreq > 0x7fff || !flags || !status) return NULL;
    if (__atomic_load_n(status, __ATOMIC_ACQUIRE) != 0) return NULL;
    group *g = (group *)calloc(1, sizeof(group));
    if (!g) return NULL;
    g->left = (int *)calloc(nlayers, sizeof(int));
    g->stored = (unsigned char *)calloc(nlayers, 1);
    g->sealed = (unsigned char *)calloc(nlayers, 1);
    if (!g->left || !g->stored || !g->sealed) {
        free_group(g);
        return NULL;
    }
    g->nlayers = nlayers;
    g->flags = flags;
    g->status = status;
    g->stamps = stamps;
    g->seq = seq;
    g->nreq = nreq;
    g->rfail = nreq ? (unsigned char *)(status + 1) : NULL;
    g->deadline_ns = now_ns() + timeout_ns;
    __atomic_add_fetch(&n_active, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&n_groups, 1, __ATOMIC_RELAXED);
    group *head = __atomic_load_n(&incoming, __ATOMIC_RELAXED);
    do { g->next = head; } /* (from here on the notify thread owns g and its link) */
    while (!__atomic_compare_exchange_n(&incoming, &head, g, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    consumer_wake(&notify_idle);
    return g;
}

/* an_open for a hub that hands its word ranges out by generation (word_generation, generation: the range's token).
 * This file's writes need no check (header of the generation calls above); the token serves the external writers. */
static void wd_push(uint32_t *flags, uint32_t *status, int nlayers, uint32_t seq, int64_t timeout_ns,
                    uint64_t *token, uint64_t generation);

void *an_open_generation(int nlayers, uint32_t *flags, uint32_t *status, uint32_t seq, int64_t timeout_ns,
                         int64_t *stamps, int nreq, const uint64_t *word_generation, uint64_t generation) {
    void *g = an_open(nlayers, flags, status, seq, timeout_ns, stamps, nreq);
    if (g && __atomic_load_n(&wd_on, __ATOMIC_ACQUIRE))
        wd_push(flags, status, nlayers, seq, timeout_ns, (uint64_t *)word_generation, generation);
    return g;
}

/* ---- watchdog (header) ---- */
typedef struct wd_rec {
    struct wd_rec *next;
    volatile uint32_t *flags, *status;
    uint64_t *token;
    uint64_t generation;
    int64_t fire_ns;
    uint32_t seq;
    int nlayers;
} wd_rec;
static wd_rec *wd_incoming = NULL;
static int64_t wd_grace_ns = 1000000000LL, wd_tick_ns = 100000000LL;
static volatile int wd_stop = 0;
static pthread_t wd_th;
static volatile uint64_t w_expired, w_dropped, w_isolations, w_nomem;

static void wd_push(uint32_t *flags, uint32_t *status, int nlayers, uint32_t seq, int64_t timeout_ns,
                    uint64_t *token, uint64_t generation) {
    wd_rec *r = (wd_rec *)malloc(sizeof *r);
    if (!r) { /* (that group has no watchdog: counted) */
        __atomic_add_fetch(&w_nomem, 1, __ATOMIC_RELAXED);
        return;
    }
    r->flags = flags, r->status = status, r->token = token, r->generation = generation;
    r->fire_ns = now_ns() + timeout_ns + wd_grace_ns, r->seq = seq, r->nlayers = nlayers;
    wd_rec *head = __atomic_load_n(&wd_incoming, __ATOMIC_RELAXED);
    do { r->next = head; }
    while (!__atomic_compare_exchange_n(&wd_incoming, &head, r, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
}

static inline int wd_waiting(const wd_rec *r) { /* a flag the GPU still waits for (cuStreamWaitValue32 GEQ) */
    for (int l = 0; l < r->nlayers; ++l)
        if ((int32_t)(__atomic_load_n(&r->flags[l], __ATOMIC_ACQUIRE) - r->seq) < 0) return 1;
    return 0;
}

/* 1: the record is done with (its group ended, its words moved on, or it expired now). */
static int wd_visit(wd_rec *r, int fire, int stuck) {
    uint64_t t = __atomic_load_n(r->token, __ATOMIC_ACQUIRE);
    if (t >> 32 != r->generation || (__atomic_load_n(r->status, __ATOMIC_ACQUIRE) & 0xff)) {
        __atomic_add_fetch(&w_dropped, 1, __ATOMIC_RELAXED);
        return 1;
    }
    if (!fire) return 0;
    if (!word_enter(r->token, r->generation)) {
        __atomic_add_fetch(&w_dropped, 1, __ATOMIC_RELAXED);
        return 1;
    }
    if (wd_waiting(r) && claim(r->status, AN_EXPIRED)) {
        for (int l = 0; l < r->nlayers; ++l)
            if ((int32_t)(__atomic_load_n(&r->flags[l], __ATOMIC_ACQUIRE) - r->seq) < 0)
                __atomic_store_n(&r->flags[l], r->seq, __ATOMIC_RELEASE);
        __atomic_add_fetch(&w_expired, 1, __ATOMIC_RELAXED);
        fprintf(stderr, "ATRIUM_SGL P stage %d: load seq %u expired (%s): every request of it computes, its pages stay "
                "out of reuse until its reads end (load_watchdog_expired)\n", __atomic_load_n(&failure_stage,
                __ATOMIC_RELAXED), r->seq, stuck ? "the notify thread is stuck in a call" : "deadline plus grace");
        int fd = done_fd;
        if (fd >= 0) {
            char b = 1;
            ssize_t w = write(fd, &b, 1); /* (a full pipe already holds a wake-up) */
            (void)w;
        }
    } else {
        __atomic_add_fetch(&w_dropped, 1, __ATOMIC_RELAXED);
    }
    __atomic_sub_fetch(r->token, 1, __ATOMIC_RELEASE);
    return 1;
}

static void *wd_loop(void *arg) {
    (void)arg;
    wd_rec *list = NULL;
    uint64_t passes = __atomic_load_n(&n_passes, __ATOMIC_RELAXED);
    int64_t moved = now_ns();
    while (!__atomic_load_n(&wd_stop, __ATOMIC_ACQUIRE)) {
        for (wd_rec *in = __atomic_exchange_n(&wd_incoming, NULL, __ATOMIC_ACQUIRE), *nx; in; in = nx) {
            nx = in->next;
            in->next = list;
            list = in;
        }
        int64_t now = now_ns();
        uint64_t p = __atomic_load_n(&n_passes, __ATOMIC_RELAXED);
        if (p != passes || !__atomic_load_n(&n_active, __ATOMIC_RELAXED)) passes = p, moved = now;
        int stuck = now - moved >= wd_grace_ns;
        if (stuck != __atomic_load_n(&wd_isolated, __ATOMIC_RELAXED)) {
            __atomic_store_n(&wd_isolated, stuck, __ATOMIC_RELEASE);
            if (stuck) __atomic_add_fetch(&w_isolations, 1, __ATOMIC_RELAXED);
            fprintf(stderr, "ATRIUM_SGL P stage %d: the notify thread %s; %s (load_watchdog_isolations)\n",
                    __atomic_load_n(&failure_stage, __ATOMIC_RELAXED),
                    stuck ? "made no pass for the grace while it has groups" : "moves again",
                    stuck ? "no load posts, every load group expires" : "loads post again");
        }
        for (wd_rec **pp = &list; *pp;) {
            wd_rec *r = *pp;
            if (wd_visit(r, stuck || now >= r->fire_ns, stuck)) {
                *pp = r->next;
                free(r);
            } else {
                pp = &r->next;
            }
        }
        struct timespec ts = {0, wd_tick_ns};
        nanosleep(&ts, NULL);
    }
    while (list) {
        wd_rec *r = list;
        list = r->next;
        free(r);
    }
    return NULL;
}

/* Starts the watchdog once (header): grace_ns past each group's deadline. 0 ok (also: already running), -3 thread. */
int an_watchdog_start(int64_t grace_ns) {
    if (__atomic_load_n(&wd_on, __ATOMIC_ACQUIRE)) return 0;
    wd_grace_ns = grace_ns < 4 * poll_ns ? 4 * poll_ns : grace_ns;
    wd_tick_ns = wd_grace_ns / 4 < 1000000 ? 1000000 : wd_grace_ns / 4 > 100000000 ? 100000000 : wd_grace_ns / 4;
    wd_stop = 0;
    if (pthread_create(&wd_th, NULL, wd_loop, NULL) != 0) return -3;
    __atomic_store_n(&wd_on, 1, __ATOMIC_RELEASE);
    return 0;
}

/* 1 while the watchdog finds the poller stuck (no job posts; the adapter looks no load up). */
int an_watchdog_stuck(void) { return __atomic_load_n(&wd_isolated, __ATOMIC_ACQUIRE); }

/* Stops it (tests: the watchdog is process-wide); records not yet visited are dropped. */
void an_watchdog_stop(void) {
    if (!__atomic_load_n(&wd_on, __ATOMIC_ACQUIRE)) return;
    __atomic_store_n(&wd_on, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&wd_stop, 1, __ATOMIC_RELEASE);
    pthread_join(wd_th, NULL);
    __atomic_store_n(&wd_isolated, 0, __ATOMIC_RELEASE);
    for (wd_rec *in = __atomic_exchange_n(&wd_incoming, NULL, __ATOMIC_ACQUIRE), *nx; in; in = nx) {
        nx = in->next;
        free(in);
    }
}

/* expired, dropped (ended without it, or its words moved on), isolations, records not made (out of memory), stuck now */
void an_watchdog_stats(uint64_t *out) {
    out[0] = w_expired;
    out[1] = w_dropped;
    out[2] = w_isolations;
    out[3] = w_nomem;
    out[4] = (uint64_t)__atomic_load_n(&wd_isolated, __ATOMIC_ACQUIRE);
}

/* n more handles of an open group, all posted by agent (layers[k]: layer in [0, nlayers) | request index << 16, the
 * index 0 without per-request failure), then a seal: layer >= 0 that layer, -1 every layer (the group is closed: never
 * name it again), -2 none. Returns 0, -2 bad arguments, -4 out of memory (nothing was queued; the caller cancels the
 * group). */
static rec *make_rec(group *g, const void *agent, int n, void *const *reqs, void *const *creqs, const int *layers,
                     int seal, int *err) {
    *err = -2;
    if (!g || n < 0 || seal < -2 || seal >= g->nlayers) return NULL;
    for (int k = 0; k < n; ++k)
        if (layers[k] < 0 || (layers[k] & 0xffff) >= g->nlayers || (layers[k] >> 16) >= (g->nreq ? g->nreq : 1))
            return NULL;
    *err = -4;
    rec *r = (rec *)calloc(1, sizeof(rec));
    if (!r) return NULL;
    if (n) {
        r->reqs = (void **)malloc(sizeof(void *) * n);
        r->layers = (int *)malloc(sizeof(int) * n);
        r->creqs = creqs ? (void **)malloc(sizeof(void *) * n) : NULL;
        if (!r->reqs || !r->layers || (creqs && !r->creqs)) {
            free_rec(r);
            return NULL;
        }
        memcpy(r->reqs, reqs, sizeof(void *) * n);
        memcpy(r->layers, layers, sizeof(int) * n);
        if (creqs) memcpy(r->creqs, creqs, sizeof(void *) * n);
    }
    r->g = g;
    r->agent = agent;
    r->n = n;
    r->seal = seal;
    *err = 0;
    return r;
}

/* A chain first..last (linked by next, last->next NULL) in queue order, with one CAS: the inbox is a stack that the
 * notify thread reverses at detach. No producer touches a published record again. */
static void push_recs(rec *first) {
    rec *top = NULL;
    for (rec *r = first, *nx; r; r = nx) nx = r->next, r->next = top, top = r;
    rec *head = __atomic_load_n(&recs_head, __ATOMIC_RELAXED);
    do { first->next = head; }
    while (!__atomic_compare_exchange_n(&recs_head, &head, top, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    consumer_wake(&notify_idle);
}

static void push_rec(rec *r) {
    r->next = NULL;
    push_recs(r);
}

int an_add(void *group_, const void *agent, int n, void *const *reqs, const int *layers, int seal) {
    int err;
    rec *r = make_rec((group *)group_, agent, n, reqs, NULL, layers, seal, &err);
    if (r) push_rec(r);
    return err;
}

/* 0 -> cancelled; returns the state after the call (4: this call cancelled it, else the state that won). */
uint32_t an_cancel(uint32_t *status) {
    claim(status, AN_CANCELLED);
    ap_sweep();
    return __atomic_load_n(status, __ATOMIC_ACQUIRE);
}

/* an_cancel by a writer from outside: a stale caller never claims a later occupant's status. UINT32_MAX: the write
 * was dropped (the caller must not publish flags or a close for that old generation). */
uint32_t an_cancel_generation(uint32_t *status, uint64_t *token, uint64_t generation) {
    if (!word_writer_enter(token, generation)) return UINT32_MAX;
    claim(status, AN_CANCELLED);
    uint32_t state = __atomic_load_n(status, __ATOMIC_ACQUIRE);
    __atomic_sub_fetch(token, 1, __ATOMIC_RELEASE);
    ap_sweep();
    return state;
}

/* The caller could not open a native group: no native writer or handle exists. The refusal completes in the
 * reserved generation (cancelled, every flag stored, QUIET), so nobody needs to poll or wait for it. */
uint32_t an_refuse_generation(uint32_t *flags, uint32_t *status, int nlayers, uint32_t seq, uint64_t *token,
                              uint64_t generation) {
    if (!word_writer_enter(token, generation)) return UINT32_MAX;
    claim(status, AN_CANCELLED);
    for (int l = 0; l < nlayers; ++l) __atomic_store_n(flags + l, seq, __ATOMIC_RELEASE);
    uint32_t state = __atomic_or_fetch(status, AN_QUIET, __ATOMIC_ACQ_REL);
    __atomic_sub_fetch(token, 1, __ATOMIC_RELEASE);
    return state;
}

/* A check of an open group with nreq > 0 (header): handle req (prepared, not posted) of agent, in layer (| request
 * index << 16), reads n 8-byte words into local, which must then hold want[0..n) (the owner's export word first, then
 * its hold slots: only the statistics tell them apart). Returns 0, -2 bad arguments, -4 out of memory. */
int an_add_check(void *group_, const void *agent, void *req, int layer, const uint64_t *local, const uint64_t *want,
                 int n) {
    group *g = (group *)group_;
    if (!g || !g->nreq || !req || !local || n < 1 || layer < 0 || (layer & 0xffff) >= g->nlayers ||
        (layer >> 16) >= g->nreq)
        return -2;
    rec *r = (rec *)calloc(1, sizeof(rec));
    if (!r) return -4;
    r->reqs = (void **)malloc(sizeof(void *));
    r->layers = (int *)malloc(sizeof(int));
    r->ck = (chk *)calloc(1, sizeof(chk) + sizeof(uint64_t) * n);
    if (!r->reqs || !r->layers || !r->ck) {
        free_rec(r);
        return -4;
    }
    r->reqs[0] = req;
    r->layers[0] = layer;
    r->ck->n = n;
    r->ck->want = (uint64_t *)(r->ck + 1);
    r->ck->local = (const volatile uint64_t *)local;
    memcpy(r->ck->want, want, sizeof(uint64_t) * n);
    r->g = g;
    r->agent = agent;
    r->n = 1;
    r->seal = -2;
    push_rec(r);
    return 0;
}

/* Chain-selected batching: checks and all local/NIC agent records are prepared privately and
 * handed over in one inbox publication (push_recs: one CAS). Ordinary APIs are unchanged. */
typedef struct {
    const void *agent;
    void *req;
    int layer;
    const uint64_t *local, *want;
    int n;
} chain_check;
typedef struct {
    const void *agent;
    int n;
    void *const *reqs;
    const int *layers;
} chain_part;
int an_add_chain(void *group_, int nparts, const chain_part *parts, int nchecks,
                 const chain_check *checks, int seal) {
    group *g = (group *)group_;
    rec *first = NULL, *last = NULL;
    int err = -2;
    for (int k = 0; k < nchecks; ++k) {
        const chain_check *c = &checks[k];
        if (!g || !g->nreq || !c->req || !c->local || c->n < 1 || c->layer < 0 ||
            (c->layer & 0xffff) >= g->nlayers || (c->layer >> 16) >= g->nreq) goto fail;
        rec *r = make_rec(g, c->agent, 1, &c->req, NULL, &c->layer, -2, &err);
        if (!r) goto fail;
        r->ck = (chk *)calloc(1, sizeof(chk) + sizeof(uint64_t) * c->n);
        if (!r->ck) { free_rec(r); err = -4; goto fail; }
        r->ck->n = c->n;
        r->ck->want = (uint64_t *)(r->ck + 1);
        r->ck->local = c->local;
        memcpy(r->ck->want, c->want, sizeof(uint64_t) * c->n);
        if (last) last->next = r; else first = r;
        last = r;
    }
    for (int k = 0; k < (nparts ? nparts : 1); ++k) {
        const chain_part *p = nparts ? &parts[k] : NULL;
        rec *r = make_rec(g, p ? p->agent : NULL, p ? p->n : 0, p ? p->reqs : NULL,
                         NULL, p ? p->layers : NULL, k + 1 >= nparts ? seal : -2, &err);
        if (!r) goto fail;
        if (last) last->next = r; else first = r;
        last = r;
    }
    last->next = NULL;
    push_recs(first);
    return 0;
fail:
    while (first) { rec *next = first->next; free_rec(first); first = next; }
    return err;
}

void an_check_stats(uint64_t *out) {
    out[0] = c_posted;
    out[1] = c_ok;
    out[2] = c_word;
    out[3] = c_hold;
    out[4] = c_err;
    out[5] = c_skip;
    out[6] = c_wait_ns;
    out[7] = c_gen;
}

void an_stats(uint64_t *out) {
    out[0] = n_ok;
    out[1] = n_err;
    out[2] = n_to;
    out[3] = n_cancel;
    out[4] = n_polls;
    out[5] = n_active;
    out[6] = n_groups;
}

/* cuStreamWaitValue32 from libcuda (no CUDA headers at build time). Returns the CUresult, or -1 when not found. */
int an_stream_wait(void *stream, uint64_t addr, uint32_t value, unsigned int flags) {
    if (!stream_wait) {
        void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
        if (!h) return -1;
        stream_wait = (wait_fn)dlsym(h, "cuStreamWaitValue32_v2");
        if (!stream_wait) stream_wait = (wait_fn)dlsym(h, "cuStreamWaitValue32");
        if (!stream_wait) return -1;
    }
    return stream_wait(stream, addr, value, flags);
}

typedef int (*write_fn)(void *stream, uint64_t addr, uint32_t value, unsigned int flags);
static write_fn stream_write = NULL;

/* cuStreamWriteValue32 from libcuda: the native poster's readiness words (below), written behind a batch's page-id
 * copies and, on the forward stream, behind the forwards launched before it. flags 0 keep the write's memory barrier:
 * what the stream wrote before it (the copies) is visible before the word. Returns the CUresult, or -1 when not
 * found. */
int an_stream_write(void *stream, uint64_t addr, uint32_t value, unsigned int flags) {
    if (!stream_write) {
        void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
        if (!h) return -1;
        stream_write = (write_fn)dlsym(h, "cuStreamWriteValue32_v2");
        if (!stream_write) stream_write = (write_fn)dlsym(h, "cuStreamWriteValue32");
        if (!stream_write) return -1;
    }
    return stream_write(stream, addr, value, flags);
}

/* Native-post startup resolves the driver's stream calls before an engine hook can call them; the ready entry points
 * never enter the loader. (an_stream_wait / an_stream_write keep their lazy resolution for other callers.) */
int an_stream_boot(void) {
    if (stream_wait && stream_write) return 0;
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return -1;
    if (!stream_wait) {
        stream_wait = (wait_fn)dlsym(h, "cuStreamWaitValue32_v2");
        if (!stream_wait) stream_wait = (wait_fn)dlsym(h, "cuStreamWaitValue32");
    }
    if (!stream_write) {
        stream_write = (write_fn)dlsym(h, "cuStreamWriteValue32_v2");
        if (!stream_write) stream_write = (write_fn)dlsym(h, "cuStreamWriteValue32");
    }
    return stream_wait && stream_write ? 0 : -1;
}

int an_stream_wait_ready(void *stream, uint64_t addr, uint32_t value, unsigned int flags) {
    return stream_wait ? stream_wait(stream, addr, value, flags) : -1;
}

int an_stream_write_ready(void *stream, uint64_t addr, uint32_t value, unsigned int flags) {
    return stream_write ? stream_write(stream, addr, value, flags) : -1;
}

/* ---- native poster -------------------------------------------------------------------------------------------------
 * A load batch's READs, built and posted on this file's poster thread (and k - 1 helpers) through the C API on the
 * agents the Python binding made, with neither the interpreter lock nor a CUDA call: the scheduler thread hands the
 * batch over at its start (ap_submit), before its forward is launched. The poster waits until the batch's readiness
 * words (pinned host memory, written by cuStreamWriteValue32 behind the batch's page-id copies and, on the forward
 * stream, behind the forwards launched before it) hold the batch's values exactly, then posts every layer in the
 * forward's order, seals each layer once its transfers are out and closes the group after the last one. The load thread
 * only collects the batch's statistics (ap_wait). The threads start once, at boot (ap_boot), each bound there to the
 * process's CUDA context: NIXL or UCX may look for a current context on the thread that posts.
 *
 * With pending grants, the pool thread publishes one request's parts in a caller-owned lock-free mailbox. Each
 * pass posts all currently ready parts; missing grants never hold another request's reads back. Layers seal only
 * after every request was consumed or expired. The notify thread observes fences independently of the poster,
 * and a request still pending at fence + grant_wait fails alone (its rfail byte), each expiry counted once.
 *
 * Rows and transfers are the Python poster's (loads.Loads.rows and _post_layer, nic.NicAgent.post): a part's merged
 * runs (slots.merge_runs); per notify layer its buffers' rows, buffer-major; one transfer per (part, layer), striped by
 * bytes over the k posters (stripe_rows) from min_par rows of the layer on; each cut at the local registration edges,
 * then at the remote ones. A transfer joins its group as it goes out (its record is made before the post).
 *
 * A job is given up (nothing more is posted, its group is closed) once its group has a status (the caller cancelled
 * it, or the notify thread's deadline, which runs from the group's open, passed) or the process's agents are isolated
 * (ap_isolate): a batch whose words never come still ends at its deadline. A job that did not post all of its reads
 * fails its group. */

#define AP_MAXK 16
#define AP_FIELDS 10
#define AP_NREADY 2
#define AP_MAIL_FIELDS 6
enum { AP_NONE, AP_PENDING, AP_WRITING, AP_READY, AP_EXPIRED, AP_CONSUMED, AP_CLOSED, AP_PREPARED, AP_PREPARED_LATE };
/* Mailbox header: nreq, deadline_ns, closed, wait_ns, fence pointer, wanted fence value.
 * Per request: state, nparts, parts pointer, names pointer, pfail pointer, optional native check bundle.
 * Early mode (wait_ns < 0): deadline_ns is a need marker; prepared rows hold state, slot, ids, dev, count, unused.
 * Its extra footer row holds the observed fence time and whether any PLAN was missing at submission.
 * The caller owns this allocation beyond job completion, so a racing or late grant never names a freed job. */

typedef int (*ctx_set_fn)(void *ctx);
typedef int (*ctx_get_fn)(void **ctx);

typedef struct {
    int64_t *v;
    int64_t cap;
} ap_buf;

typedef struct { /* one (request, source run, remote process) of a batch */
    const int64_t *src, *ids, *dsti, *rbase, *rb;
    int64_t n, kind, dev, nrb, req;
    int64_t *dst, *d0, *s0, *len, nruns;
    int64_t *la, *ra, *nb, nrows;     /* its rows of the layer being posted */
    const char *const *names;         /* its remote agent on each poster */
    unsigned char *pfail;             /* its byte per poster: a post failed (NULL: not kept) */
    int64_t sa[AP_MAXK], sb[AP_MAXK]; /* poster i's slice of them */
} ap_part;

typedef struct ap_chunk { /* the parts of a request granted after the submit (ap_grant) */
    struct ap_chunk *next;
    const int64_t *parts;
    const char *const *names;
    unsigned char *pfail;
    int nparts, fields;
} ap_chunk;

typedef struct ap_job {
    struct ap_job *next;
    group *g;
    rec *close; /* the group's close, made at the submit (nothing can fail it later): pushed as the job ends */
    const volatile uint32_t *ready[AP_NREADY];
    uint32_t want[AP_NREADY];
    int nready;
    const int64_t *bufs, *agents, *const *lb, *nlb, *parts;
    const char *const *names;
    unsigned char *pfail; /* per (part, poster): a post of it failed (NULL: not kept) */
    unsigned char *ids_read; /* set once nothing of the job reads its page ids any more (NULL: not kept) */
    int64_t *mailbox;   /* lock-free per-request grants (NULL: no pending grants at submit) */
    int npend, posting; /* grants still to come; a pass owns the job (both guarded by ap_mu) */
    int64_t t_ready;    /* first observed fence while a grant was still to come (0: not yet) */
    ap_chunk *chunks, **ctail; /* only the poster touches the collected parts */
    int fields; /* data row width: 10 normally, 11 when PLAN check pointers are present */
    chk *checks, **check_tail; /* accepted check descriptors, transferred before the final layer seals */
    const int *order;
    int nbuf, k, nparts, norder, li;
    int64_t lkind, ldev, min_par, t_submit, t_start;
    ap_part *P;
    volatile int stop, done;
    pthread_mutex_t emu;
    int64_t err[4], rerr[4], nrfail, out[20];
    int64_t bytes[AP_MAXK], xfers[AP_MAXK], rows[AP_MAXK];
    int64_t **trace;     /* diagnostic rows, or NULL: batch-level dispatch */
    int trace_fence;
} ap_job;

static void take_checks(ap_job *J, chk *head) {
    if (!head) return;
    *J->check_tail = head;
    while (head->next) head = head->next;
    J->check_tail = &head->next;
}

/* Prepare native check requests, then queue their records followed by the already-required seal/close with its
 * one queue acquisition. A cancelled request still hands its scratch to the group, unposted, until QUIET. */
static void checked_seal(ap_job *J, rec *seal) {
    if (!J->checks) {
        push_rec(seal);
        return;
    }
    rec *first = NULL, **tail = &first;
    const void *inner = (const void *)J->agents[0];
    for (chk *c = J->checks, *next; c; c = next) {
        next = c->next;
        rec *r = c->record;
        c->record = NULL;
        r->g = J->g, r->agent = inner;
        int q = r->one_layer >> 16;
        r->one_layer |= J->norder ? J->order[J->norder - 1] : J->g->nlayers - 1;
        if (!__atomic_load_n(&J->g->rfail[q], __ATOMIC_ACQUIRE) &&
            !(__atomic_load_n(J->g->status, __ATOMIC_ACQUIRE) & 0xff)) {
            void *ld = NULL, *rd = NULL, *req = NULL;
            int bad = capi.dl_new(0, &ld) || capi.dl_new(0, &rd);
            for (int i = 0, j; !bad && i < c->n; i = j) {
                /* a run of slot generations (bit 0) at consecutive addresses is one descriptor, cut at 4 KiB pages
                 * (a registration piece starts on one) */
                uint64_t at = c->remote[i] & ~(uint64_t)7;
                for (j = i + 1; j < c->n && (c->remote[i] & 1) && c->remote[j] == (c->remote[j - 1] + 8)
                                && ((c->remote[j] & ~(uint64_t)7) & 4095); ++j)
                    ;
                bad = capi.dl_add(ld, (uintptr_t)(c->local + i), 8 * (size_t)(j - i), 0) ||
                      capi.dl_add(rd, (uintptr_t)at, 8 * (size_t)(j - i), 0);
            }
            if (!bad) bad = capi.req_new((void *)&inner, 0, ld, rd, c->peer, &req, NULL);
            if (ld) capi.dl_del(ld);
            if (rd) capi.dl_del(rd);
            if (bad) {
                mark(J->g, q, 3);
                __atomic_add_fetch(&c_err, 1, __ATOMIC_RELAXED);
            } else {
                r->one_req = *(void **)req;
                r->one_creq = req;
            }
        }
        *tail = r, tail = &r->next;
    }
    *tail = seal;
    seal->next = NULL;
    J->checks = NULL, J->check_tail = &J->checks;
    push_recs(first);
}

typedef struct {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ap_job *J;
    int i, go, done;
} ap_helper;

static pthread_mutex_t ap_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ap_cv; /* a job ended, or a thread started (on CLOCK_MONOTONIC: ap_init) */
static ap_job *ap_head = NULL, *ap_tail = NULL; /* the queue, guarded by ap_mu (poster and sweeps only) */
static ap_job *ap_incoming = NULL;             /* inbox of submitted jobs (a stack); no producer takes ap_mu */
static int ap_idle = 0;                        /* the poster sleeps on this futex word (1): no job queued */
static int ap_ready_k = 0;                     /* posting threads booted and bound (submit's check, no lock) */
static pthread_t ap_th;
static int ap_k = 0, ap_started = 0, ap_boot_err = 0; /* threads made (the poster, then helpers), started, failed */
static void *ap_ctx = NULL;                            /* the CUDA context they are bound to (NULL: none, tests) */
static ap_helper helpers[AP_MAXK];
static ap_buf cut1[AP_MAXK], cut2[AP_MAXK];
static ctx_set_fn ctx_set = NULL;
static volatile int ap_isolated = 0;
static int64_t ap_poll_ns = 20000;
static int64_t ap_grant_wait_ns = 25000000; /* from a job's words to its requests' grants: then they fail */

static void ap_publish(ap_job *J) {
    ap_job *head = __atomic_load_n(&ap_incoming, __ATOMIC_RELAXED);
    do { J->next = head; } /* (from here on the consumer owns J and its link) */
    while (!__atomic_compare_exchange_n(&ap_incoming, &head, J, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    consumer_wake(&ap_idle);
}

/* (ap_mu held) The consumer role (the poster, or a sweep) appends the whole inbox to the queue in submission order. */
static void ap_take_incoming(void) {
    if (!__atomic_load_n(&ap_incoming, __ATOMIC_RELAXED)) return;
    ap_job *stack = __atomic_exchange_n(&ap_incoming, NULL, __ATOMIC_ACQUIRE), *first = NULL, *last = stack;
    if (!stack) return;
    while (stack) {
        ap_job *next = stack->next;
        stack->next = first, first = stack, stack = next;
    }
    if (ap_tail) ap_tail->next = first;
    else ap_head = first;
    ap_tail = last;
}

static const char *const CAPI_NAMES[7] = {
    "nixl_capi_create_xfer_dlist", "nixl_capi_xfer_dlist_add_desc", "nixl_capi_destroy_xfer_dlist",
    "nixl_capi_create_xfer_req", "nixl_capi_post_xfer_req", "nixl_capi_release_xfer_req",
    "nixl_capi_destroy_xfer_req"};

/* libcapi: the libnixl_capi.so next to the loaded libnixl (NULL or empty: the calls ap_set_capi gave, tests). Returns
 * 0, -1 not loadable, -2 a symbol missing (or no calls at all). */
int ap_capi(const char *libcapi) {
    if (libcapi && libcapi[0]) {
        void *h = dlopen(libcapi, RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen(libcapi, RTLD_NOW);
        if (!h) return -1;
        void *f[7];
        for (int i = 0; i < 7; ++i)
            if (!(f[i] = dlsym(h, CAPI_NAMES[i]))) return -2;
        memcpy(&capi, f, sizeof capi);
    }
    return capi.dl_new && capi.post && capi.rel && capi.req_del ? 0 : -2;
}

__attribute__((constructor)) static void ap_init(void) { /* (at load, before any call) */
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&ap_cv, &a);
    pthread_condattr_destroy(&a);
}

void ap_set_capi(void *const *f) { memcpy(&capi, f, sizeof capi); } /* tests: the 7 calls above, in that order */
void ap_set_poll_us(int64_t us) { ap_poll_ns = us * 1000; }
void ap_set_grant_wait_us(int64_t us) { __atomic_store_n(&ap_grant_wait_ns, us * 1000, __ATOMIC_RELAXED); }
/* The process's NIC agents are isolated (a connect that never returned may hold one): no job posts from now on. */
void ap_isolate(int on) {
    __atomic_store_n(&ap_isolated, on, __ATOMIC_RELEASE);
    if (on) ap_sweep();
}

void ap_stats(uint64_t *out) {
    out[0] = n_ap_batches;
    out[1] = n_ap_xfers;
    out[2] = n_rel_err;
    out[3] = n_rel;
    out[4] = n_ap_given_up;
}

static int grow(ap_buf *b, int64_t words) {
    if (b->cap >= words) return 0;
    int64_t *v = (int64_t *)realloc(b->v, sizeof(int64_t) * words);
    if (!v) return -1;
    b->v = v;
    b->cap = words;
    return 0;
}

static int64_t first_above(const int64_t *e, int64_t ne, int64_t x) { /* np.searchsorted(e, x, "right") */
    int64_t lo = 0, hi = ne;
    while (lo < hi) {
        int64_t m = (lo + hi) / 2;
        if (e[m] > x) hi = m;
        else lo = m + 1;
    }
    return lo;
}

/* NicAgent._cut: of the rows (la, ra, n)[0..m), those whose range (its local side, or its remote side) crosses one of
 * the sorted edges e are cut there; into o: the rows that cross none, in order, then the pieces of each one that does.
 * Returns the count, -1 out of memory. */
static int64_t cut(const int64_t *la, const int64_t *ra, const int64_t *n, int64_t m, const int64_t *e, int64_t ne,
                   int on_local, ap_buf *o) {
    int64_t cnt = m, w = 0;
    for (int64_t j = 0; j < m; ++j) {
        int64_t x = on_local ? la[j] : ra[j];
        cnt += first_above(e, ne, x + n[j] - 1) - first_above(e, ne, x);
    }
    if (grow(o, 3 * cnt)) return -1;
    int64_t *ol = o->v, *orr = ol + cnt, *on = orr + cnt;
    for (int pass = 0; pass < 2; ++pass)
        for (int64_t j = 0; j < m; ++j) {
            int64_t x = on_local ? la[j] : ra[j], prev = 0;
            int64_t a = first_above(e, ne, x), b = first_above(e, ne, x + n[j] - 1);
            if ((a == b) != (pass == 0)) continue;
            for (int64_t q = a; q <= b; ++q) {
                int64_t c = q < b ? e[q] - x : n[j];
                ol[w] = la[j] + prev, orr[w] = ra[j] + prev, on[w++] = c - prev;
                prev = c;
            }
        }
    return cnt;
}

/* Why job J stops posting (-7 the agents are isolated, -5 its group has a status), or 0. */
static int64_t gave_up(const ap_job *J) {
    if (__atomic_load_n(&ap_isolated, __ATOMIC_ACQUIRE) || __atomic_load_n(&wd_isolated, __ATOMIC_ACQUIRE)) return -7;
    return (__atomic_load_n(J->g->status, __ATOMIC_ACQUIRE) & 0xff) ? -5 : 0;
}

static void ap_fail(ap_job *J, int64_t code, int64_t p, int64_t i, int64_t st) {
    pthread_mutex_lock(&J->emu);
    if (!J->err[0]) {
        J->err[0] = code;
        J->err[1] = p;
        J->err[2] = i;
        J->err[3] = st;
    }
    pthread_mutex_unlock(&J->emu);
    __atomic_store_n(&J->stop, 1, __ATOMIC_RELEASE);
}

/* A transfer of request q's that could not go out: its byte (before its layer's seal, which follows: the request's
 * result reads it after every flag), so it fails alone and its other parts are not posted; the first error kept. */
static void req_fail(ap_job *J, int64_t q, int64_t code, int64_t p, int64_t i, int64_t st) {
    mark(J->g, (int)q, 6);
    pthread_mutex_lock(&J->emu);
    if (!J->nrfail++) {
        J->rerr[0] = code;
        J->rerr[1] = p;
        J->rerr[2] = i;
        J->rerr[3] = st;
    }
    pthread_mutex_unlock(&J->emu);
}

/* One transfer: rows (la, ra, n)[0..m) of part p, on poster i, into the job's layer. */
static void xfer(ap_job *J, int p, int i, const int64_t *la, const int64_t *ra, const int64_t *n, int64_t m) {
    int64_t why = gave_up(J);
    if (why) {
        ap_fail(J, why, p, i, 0);
        return;
    }
    ap_part *P = &J->P[p];
    int64_t bytes = 0, rows = m, code = 0, st = 0;
    for (int64_t j = 0; j < m; ++j) bytes += n[j];
    if (J->lkind == 1 && J->nlb[i] && (m = cut(la, ra, n, m, J->lb[i], J->nlb[i], 1, &cut1[i])) >= 0)
        la = cut1[i].v, ra = la + m, n = ra + m;
    if (m >= 0 && P->nrb && (m = cut(la, ra, n, m, P->rb, P->nrb, 0, &cut2[i])) >= 0)
        la = cut2[i].v, ra = la + m, n = ra + m;
    int err = 0, lay = J->li | (int)(P->req << 16);
    void *nul = NULL, *ld = NULL, *rd = NULL, *req = NULL;
    const void *inner = (const void *)J->agents[i];
    rec *r = m < 0 ? NULL : make_rec(J->g, inner, 1, &nul, &nul, &lay, -2, &err);
    if (!r) code = -2, st = err;
    else if (capi.dl_new((int)J->lkind, &ld) || capi.dl_new((int)P->kind, &rd)) code = -3;
    for (int64_t j = 0; !code && j < m; ++j)
        if (capi.dl_add(ld, (uintptr_t)la[j], (size_t)n[j], (uint64_t)(J->lkind == 1 ? J->ldev : 0)) ||
            capi.dl_add(rd, (uintptr_t)ra[j], (size_t)n[j], (uint64_t)(P->kind == 1 ? P->dev : 0)))
            code = -3;
    if (!code && (st = capi.req_new((void *)&inner, 0, ld, rd, P->names[i], &req, NULL)) != 0) code = -3;
    if (ld) capi.dl_del(ld);
    if (rd) capi.dl_del(rd);
    if (!code && (st = capi.post((void *)&inner, req, NULL)) < 0) {
        if (st != CAPI_NOT_FOUND || !notfound_quiet) unquiet_stop("data", st, m, J->g->seq);
        capi.rel((void *)&inner, req);
        capi.req_del(req);
        code = -4;
        if (P->pfail) P->pfail[i] = 1; /* (its byte: only poster i writes it) */
    }
    if (code) {
        if (r) free_rec(r);
        if (J->g->rfail && code != -2) /* (a list, request or post of one request's: it alone fails, and computes) */
            req_fail(J, P->req, code, p, i, st);
        else
            ap_fail(J, code, p, i, st);
        return;
    }
    r->reqs[0] = *(void **)req;
    r->creqs[0] = req;
    push_rec(r);
    J->bytes[i] += bytes;
    J->xfers[i] += 1;
    J->rows[i] += rows;
}

static void share(ap_job *J, int i) {
    for (int p = 0; p < J->nparts && !__atomic_load_n(&J->stop, __ATOMIC_ACQUIRE); ++p) {
        ap_part *P = &J->P[p];
        if (P->sb[i] > P->sa[i] && !(J->g->rfail && __atomic_load_n(&J->g->rfail[P->req], __ATOMIC_RELAXED)))
            xfer(J, p, i, P->la + P->sa[i], P->ra + P->sa[i], P->nb + P->sa[i], P->sb[i] - P->sa[i]);
    }
}

/* Each of the poster's threads, once as it starts: its name, and the boot's CUDA context made current (its only CUDA
 * call). */
static void bind_thread(void) {
    prctl(PR_SET_NAME, "atrium-p-post", 0, 0, 0);
    int bad = ap_ctx && (!ctx_set || ctx_set(ap_ctx) != 0);
    pthread_mutex_lock(&ap_mu);
    ap_boot_err |= bad;
    ++ap_started;
    pthread_cond_broadcast(&ap_cv);
    pthread_mutex_unlock(&ap_mu);
}

static void *helper_loop(void *arg) {
    ap_helper *h = (ap_helper *)arg;
    bind_thread();
    pthread_mutex_lock(&h->mu);
    for (;;) {
        while (!h->go) pthread_cond_wait(&h->cv, &h->mu);
        h->go = 0;
        pthread_mutex_unlock(&h->mu);
        share(h->J, h->i);
        pthread_mutex_lock(&h->mu);
        h->done = 1;
        pthread_cond_broadcast(&h->cv);
    }
    return NULL;
}

/* stripe_rows: rows of byte counts n[0..m) in k runs of about equal bytes (fewer when there are fewer rows); poster i
 * gets [sa[i], sb[i]). */
static void stripe(const int64_t *n, int64_t m, int k, int64_t *sa, int64_t *sb) {
    int parts = k < m ? k : (int)m, ne = 1, q = 1;
    int64_t edges[AP_MAXK + 1], total = 0, cum = 0;
    for (int i = 0; i < k; ++i) sa[i] = sb[i] = 0;
    if (parts <= 1) {
        sb[0] = m;
        return;
    }
    for (int64_t j = 0; j < m; ++j) total += n[j];
    edges[0] = 0;
    for (int64_t j = 0; j < m && q < parts; ++j) { /* the first row whose running sum reaches q / parts of the bytes */
        cum += n[j];
        for (; q < parts && (double)cum >= (double)(total * q) / (double)parts; ++q) {
            int64_t c = j + 1 > m - 1 ? m - 1 : j + 1;
            if (c != edges[ne - 1]) edges[ne++] = c;
        }
    }
    edges[ne++] = m;
    for (int i = 0; i + 1 < ne; ++i) sa[i] = edges[i], sb[i] = edges[i + 1];
}

/* merge_runs of a part: runs consecutive on both sides in one direction, each as (lowest destination page, lowest
 * source page, length). */
static void merge(ap_part *P) {
    const int64_t *d = P->dst, *s = P->src;
    int64_t start = 0, pdd = 0;
    int pj = 0;
    for (int64_t i = 0; i < P->n; ++i) {
        int join = 0;
        if (i + 1 < P->n) {
            int64_t dd = d[i + 1] - d[i], ds = s[i + 1] - s[i];
            int j = dd == ds && (dd == 1 || dd == -1);
            join = j && !(pj && dd != pdd); /* (a change of direction starts a new run) */
            pj = j, pdd = dd;
        }
        if (!join) {
            P->d0[P->nruns] = d[start] < d[i] ? d[start] : d[i];
            P->s0[P->nruns] = s[start] < s[i] ? s[start] : s[i];
            P->len[P->nruns++] = i - start + 1;
            start = i + 1;
        }
    }
}

static void ap_close(ap_job *J, int64_t code);

/* Post only this pass's parts. Other grants can arrive while it runs; until a final pass no layer is sealed. */
static int64_t run(ap_job *J, ap_chunk *chunks, int final) {
    int64_t code = 0, maxb = 0, *out = J->out, t0 = now_ns();
    int k = J->k;
    if (!J->t_start) J->t_start = t0, out[8] = t0 - J->t_submit;
    int *per = (int *)calloc(J->g->nlayers, sizeof(int));
    int n0 = J->nparts;
    for (ap_chunk *c = chunks; c; c = c->next) J->nparts += c->nparts;
    J->P = (ap_part *)calloc(J->nparts ? J->nparts : 1, sizeof(ap_part));
    if (!per || !J->P) code = -2;
    if (!code) code = gave_up(J);
    for (int b = 0; !code && b < J->nbuf; ++b)
        if (++per[J->bufs[3 * b + 2]] > maxb) maxb = per[J->bufs[3 * b + 2]];
    ap_chunk c0 = {chunks, J->parts, J->names, J->pfail, n0, J->fields}, *c = &c0; /* (the submit's parts, then the grants') */
    for (int p = 0, jc = 0; !code && p < J->nparts; ++p, ++jc) { /* (the page ids are read only now: words said so) */
        for (; jc == c->nparts; c = c->next) jc = 0;
        ap_part *P = &J->P[p];
        const int64_t *q = c->parts + c->fields * jc;
        P->names = c->names + (int64_t)jc * k, P->pfail = c->pfail ? c->pfail + (int64_t)jc * k : NULL;
        P->src = (const int64_t *)q[0], P->ids = (const int64_t *)q[1], P->dsti = (const int64_t *)q[2];
        P->n = q[3], P->kind = q[4], P->dev = q[5], P->rbase = (const int64_t *)q[6], P->rb = (const int64_t *)q[7];
        P->nrb = q[8], P->req = q[9];
        int64_t nn = P->n ? P->n : 1, nr;
        if (!(P->dst = (int64_t *)malloc(sizeof(int64_t) * 4 * nn))) {
            code = -2;
            break;
        }
        P->d0 = P->dst + nn, P->s0 = P->d0 + nn, P->len = P->s0 + nn;
        if (c->fields == 12) {
            for (int64_t j = 0; j < P->n; ++j)
                if ((P->dst[j] = P->ids[P->dsti[j] + q[11]]) < 0) code = -6;
        } else {
            for (int64_t j = 0; j < P->n; ++j)
                if ((P->dst[j] = P->ids[P->dsti ? P->dsti[j] : j]) < 0) code = -6;
        }
        merge(P);
        nr = P->nruns * maxb > 0 ? P->nruns * maxb : 1;
        if (!(P->la = (int64_t *)malloc(sizeof(int64_t) * 3 * nr))) code = -2;
        else P->ra = P->la + nr, P->nb = P->ra + nr;
    }
    if (final && J->ids_read) __atomic_store_n(J->ids_read, 1, __ATOMIC_RELEASE); /* (no future pass needs ids) */
    for (int o = 0; !code && o < J->norder; ++o) {
        int li = J->order[o], par;
        int64_t total = 0;
        if ((code = gave_up(J))) break;
        for (int p = 0; p < J->nparts; ++p) { /* the layer's rows of every part: its buffers, each over every run */
            ap_part *P = &J->P[p];
            P->nrows = 0;
            for (int b = 0; b < J->nbuf; ++b) {
                if (J->bufs[3 * b + 2] != li || P->rbase[b] < 0) continue;
                int64_t base = J->bufs[3 * b], pb = J->bufs[3 * b + 1], rbase = P->rbase[b];
                for (int64_t r = 0; r < P->nruns; ++r, ++P->nrows) {
                    P->la[P->nrows] = base + P->d0[r] * pb;
                    P->ra[P->nrows] = rbase + P->s0[r] * pb;
                    P->nb[P->nrows] = P->len[r] * pb;
                }
            }
            total += P->nrows;
        }
        J->li = li;
        par = k > 1 && total >= J->min_par;
        for (int p = 0; p < J->nparts; ++p) {
            ap_part *P = &J->P[p];
            if (par) {
                stripe(P->nb, P->nrows, k, P->sa, P->sb);
            } else {
                memset(P->sa, 0, sizeof P->sa);
                memset(P->sb, 0, sizeof P->sb);
                P->sb[0] = P->nrows;
            }
        }
        for (int i = 1; par && i < k; ++i) {
            ap_helper *h = &helpers[i];
            pthread_mutex_lock(&h->mu);
            h->J = J, h->done = 0, h->go = 1;
            pthread_cond_broadcast(&h->cv);
            pthread_mutex_unlock(&h->mu);
        }
        share(J, 0);
        for (int i = 1; par && i < k; ++i) { /* (a layer is sealed only once every helper's share of it is out) */
            ap_helper *h = &helpers[i];
            pthread_mutex_lock(&h->mu);
            while (!h->done) pthread_cond_wait(&h->cv, &h->mu);
            pthread_mutex_unlock(&h->mu);
        }
        if (__atomic_load_n(&J->stop, __ATOMIC_ACQUIRE)) break;
        if (!final) continue; /* (a missing request may still add transfers to this layer) */
        int err;
        rec *r = make_rec(J->g, NULL, 0, NULL, NULL, NULL, li, &err);
        if (!r) {
            code = -2;
            break;
        }
        if (J->checks && o == J->norder - 1) checked_seal(J, r);
        else push_rec(r);
        if (o == 0) out[3] = now_ns() - J->t_start, out[9] = now_ns() - J->t_submit;
    }
    out[0] = out[1] = out[2] = 0; /* (the per-poster counters accumulate across passes) */
    for (int i = 0; i < k; ++i) out[0] += J->bytes[i], out[1] += J->xfers[i], out[2] += J->rows[i];
    out[10] = now_ns() - J->t_start;
    if (J->err[0]) code = J->err[0];
    out[5] = J->err[1], out[6] = J->err[2], out[7] = J->err[3];
    for (int p = 0; J->P && p < J->nparts; ++p) {
        free(J->P[p].dst);
        free(J->P[p].la);
    }
    free(J->P);
    free(per);
    J->P = NULL, J->nparts = 0; /* (the submit's parts were consumed by the first pass) */
    for (ap_chunk *c = chunks, *nx; c; c = nx) {
        nx = c->next;
        free(c);
    }
    return code;
}

/* A request whose grant expired: its line names the batch fence and deadline (early mode: the fence stamp only, its
 * box[1] is a need marker). */
static void mark_expired(ap_job *J, int q) {
    const int64_t *box = J->mailbox;
    int64_t end = __atomic_load_n(&box[1], __ATOMIC_ACQUIRE), early = box[3] < 0;
    int64_t fence = early ? __atomic_load_n(box + AP_MAIL_FIELDS * (box[0] + 1), __ATOMIC_ACQUIRE) : end ? end - box[3] : 0;
    mark_at(J->g, q, 4, fence, early ? 0 : end);
}

/* A job's end, on the poster thread or (given up before it started) on the thread that gave it up: its group fails
 * unless every read of it went out (or failed its own request only), and its close goes. */
static inline __attribute__((always_inline)) void close_job(ap_job *J, int64_t code, const int trace) {
    int64_t *out = J->out;
    out[4] = code, out[11] = J->nrfail;
    if (J->mailbox) {
        __atomic_store_n(&J->mailbox[2], 1, __ATOMIC_RELEASE);
        int64_t end = __atomic_load_n(&J->mailbox[1], __ATOMIC_ACQUIRE);
        int expired = end && now_ns() >= end;
        for (int q = 0; q < (int)J->mailbox[0]; ++q) {
            int64_t *m = J->mailbox + AP_MAIL_FIELDS * (q + 1);
            int64_t state = __atomic_exchange_n(m, AP_CLOSED, __ATOMIC_ACQ_REL);
            if (state == AP_READY) take_checks(J, (chk *)(m[5] & ~INT64_C(1)));
            if (state == AP_EXPIRED || (expired && (state == AP_PENDING || state == AP_WRITING))) {
                if (trace) gt_first(J->trace[q], GT_EXPIRE, now_ns());
                mark_expired(J, q);
                ++out[17]; /* (sweep may close an expired job before the poster can collect its mailbox) */
            }
        }
    }
    if (trace) {
        if (J->mailbox && !J->trace_fence) trace_grant_fence(J->trace, J->g->nreq, J->mailbox);
        for (int q = 0; q < J->g->nreq; ++q) gt_first(J->trace[q], GT_DONE, 1);
    }
    if (J->ids_read) __atomic_store_n(J->ids_read, 1, __ATOMIC_RELEASE); /* (a job given up never read them) */
    memcpy(out + 12, J->rerr, sizeof J->rerr);
    if (code && claim(J->g->status, AN_FAILED)) /* (not every read of it went out: its pages are not all right) */
        __atomic_add_fetch(&n_err, 1, __ATOMIC_RELAXED);
    if (code == -5 || code == -7) __atomic_add_fetch(&n_ap_given_up, 1, __ATOMIC_RELAXED);
    if (J->checks) checked_seal(J, J->close);
    else push_rec(J->close); /* (the last touch of the group: the notify thread may free it from here on) */
    J->close = NULL;
    __atomic_add_fetch(&n_ap_batches, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&n_ap_xfers, (uint64_t)out[1], __ATOMIC_RELAXED);
}

static void ap_close(ap_job *J, int64_t code) {
    if (J->trace) close_job(J, code, 1);
    else close_job(J, code, 0);
}

static int words_ready(const ap_job *J) {
    for (int i = 0; i < J->nready; ++i) /* (exact: a late word of the slot's earlier batch is not this one's) */
        if (__atomic_load_n(J->ready[i], __ATOMIC_ACQUIRE) != J->want[i]) return 0;
    return 1;
}

/* The first observer of the fence publishes the deadline. The last readiness word is the batch fence (before
 * it: the page-id copies), unless the caller put a fence in box[4..5] that is no readiness word (read-ahead); a
 * caller without a fence uses its copy word, or immediate readiness with no words. */
static int64_t grant_deadline(int64_t *box) {
    int64_t end = __atomic_load_n(&box[1], __ATOMIC_ACQUIRE);
    if (box[3] < 0) { observe_prepared_fence(box); return end; } /* need, published by the first existing layer wait */
    if (!end) {
        const uint32_t *fence = (const uint32_t *)box[4];
        if (!fence || __atomic_load_n(fence, __ATOMIC_ACQUIRE) == (uint32_t)box[5]) {
            int64_t unset = 0;
            end = now_ns() + box[3];
            if (!__atomic_compare_exchange_n(&box[1], &unset, end, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                end = unset;
        }
    }
    return end;
}

#include "_earlygrant.h"

/* Poster only, no active pass: take complete publications, or fail each expired request once. A writer never owns
 * anything the poster needs to wait for: an expiry can replace WRITING and its later publication then fails. */
static inline __attribute__((always_inline)) void collect_grants(ap_job *J, const int trace) {
    if (!J->npend) {
        if (trace && J->mailbox && !J->trace_fence) {
            int64_t end = grant_deadline(J->mailbox);
            if (end || J->mailbox[3] < 0)
                J->trace_fence = trace_grant_fence(J->trace, J->g->nreq, J->mailbox);
        }
        return;
    }
    int64_t *box = J->mailbox, end = grant_deadline(box), now = end ? now_ns() : 0;
    if (!J->t_ready) J->t_ready = box[3] < 0 ? __atomic_load_n(box + AP_MAIL_FIELDS * (box[0] + 1), __ATOMIC_ACQUIRE)
                                                   : end ? end - box[3] : 0;
    if (trace && (end || box[3] < 0) && !J->trace_fence) {
        J->trace_fence = trace_grant_fence(J->trace, J->g->nreq, box);
    }
    for (int q = 0; q < J->g->nreq; ++q) {
        int64_t *m = box + AP_MAIL_FIELDS * (q + 1);
        int64_t state = __atomic_load_n(m, __ATOMIC_ACQUIRE);
        if (end && now >= end && (state == AP_PENDING || state == AP_WRITING)) {
            if (__atomic_compare_exchange_n(m, &state, AP_EXPIRED, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                state = AP_EXPIRED;
        }
        if (state == AP_PREPARED || state == AP_PREPARED_LATE) {
            collect_prepared(J, q, m, state == AP_PREPARED_LATE);
            --J->npend;
            continue;
        }
        if (state != AP_READY && state != AP_EXPIRED) continue;
        __atomic_store_n(m, AP_CONSUMED, __ATOMIC_RELEASE); /* (only this thread consumes; the writer is done) */
        --J->npend;
        if (state == AP_EXPIRED) {
            if (trace) gt_first(J->trace[q], GT_EXPIRE, now);
            mark_expired(J, q);
            ++J->out[17];
            continue;
        }
        take_checks(J, (chk *)(m[5] & ~INT64_C(1)));
        int n = (int)m[1];
        ap_chunk *c = n > 0 ? (ap_chunk *)calloc(1, sizeof(ap_chunk)) : NULL;
        if (n < 0 || (n > 0 && !c)) {
            mark(J->g, q, n == -1 ? 5 : n == -3 ? 3 : 6);
            continue;
        }
        if (c) {
            c->parts = (const int64_t *)m[2], c->names = (const char *const *)m[3];
            c->pfail = (unsigned char *)m[4], c->nparts = n, c->fields = AP_FIELDS + (m[5] & 1);
            *J->ctail = c, J->ctail = &c->next;
        }
        unsigned char *pfail = (unsigned char *)m[4];
        if (pfail) pfail[(int64_t)n * J->k] = 1; /* (the caller retains only consumed grants for accounting) */
        ++J->out[16];
    }
    if (!J->npend && J->t_ready) J->out[18] = now_ns() - J->t_ready;
}

/* (ap_mu held) Remove a queued job whose previous job is known. */
static void ap_unlink(ap_job *J, ap_job *prev) {
    if (prev) prev->next = J->next;
    else ap_head = J->next;
    if (ap_tail == J) ap_tail = prev;
}

static void *poster_loop(void *arg) {
    (void)arg;
    bind_thread();
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    pthread_mutex_lock(&ap_mu);
    for (;;) {
        ap_take_incoming();
        if (!ap_head) { /* idle: sleep until a submit publishes a job */
            consumer_idle(&ap_idle);
            if (__atomic_load_n(&ap_incoming, __ATOMIC_SEQ_CST)) {
                consumer_busy(&ap_idle);
                continue;
            }
            pthread_mutex_unlock(&ap_mu);
            consumer_block(&ap_idle);
            pthread_mutex_lock(&ap_mu);
            continue;
        }
        ap_job *J = ap_head, *prev = NULL; /* the oldest job with ready parts, resolved grants, or a failure */
        for (; J; prev = J, J = J->next) {
            if (gave_up(J)) break;
            /* Words before grants: a fence word only moves to this job's generation, so the deadline and trace stamp
             * collect_grants publishes at the fence precede any post or close this pass makes on it. */
            int ready = words_ready(J);
            if (J->trace) collect_grants(J, 1);
            else collect_grants(J, 0);
            if (!ready) continue;
            if (!J->npend || J->nparts || J->chunks) break;
        }
        if (!J) { /* (the words come from the GPU, which wakes nobody: polled) */
            pthread_mutex_unlock(&ap_mu);
            struct timespec s = {0, ap_poll_ns};
            nanosleep(&s, NULL);
            pthread_mutex_lock(&ap_mu);
            continue;
        }
        int final = !J->npend || gave_up(J);
        if (final) ap_unlink(J, prev);
        else J->posting = 1; /* (stay queued for future grants; a sweep must leave this pass to the poster) */
        ap_chunk *chunks = J->chunks;
        J->chunks = NULL, J->ctail = &J->chunks;
        pthread_mutex_unlock(&ap_mu);
        int64_t code = run(J, chunks, final);
        if (!final) {
            pthread_mutex_lock(&ap_mu);
            if (!code) code = gave_up(J);
            if (!code) {
                J->posting = 0;
                continue; /* (available reads went out; take another job instead of waiting for a grant) */
            }
            prev = NULL;
            for (ap_job *p = ap_head; p != J; p = p->next) prev = p;
            ap_unlink(J, prev);
            pthread_mutex_unlock(&ap_mu);
        }
        ap_close(J, code);
        pthread_mutex_lock(&ap_mu);
        __atomic_store_n(&J->done, 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&ap_cv);
    }
    return NULL;
}

/* Jobs with no posting pass active that are given up (a group status, or isolated agents): ended
 * here, by the thread that gave them up (a cancel, the notify thread's deadline, an isolation), since the poster may be
 * inside a call of another job's for as long as that call takes. Earlier passes' transfers stay in their groups. */
void ap_sweep(void) {
    ap_job *gone = NULL, **end = &gone, *prev = NULL;
    pthread_mutex_lock(&ap_mu);
    ap_take_incoming();
    for (ap_job *J = ap_head, *nx; J; J = nx) {
        nx = J->next;
        if (J->posting || !(J->err[0] = gave_up(J))) { /* (an active pass alone closes its job) */
            prev = J;
            continue;
        }
        if (prev) prev->next = nx;
        else ap_head = nx;
        if (ap_tail == J) ap_tail = prev;
        J->next = NULL;
        *end = J, end = &J->next;
    }
    pthread_mutex_unlock(&ap_mu);
    while (gone) {
        ap_job *J = gone;
        gone = J->next;
        J->out[8] = now_ns() - J->t_submit;
        ap_close(J, J->err[0]);
        pthread_mutex_lock(&ap_mu);
        __atomic_store_n(&J->done, 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&ap_cv);
        pthread_mutex_unlock(&ap_mu);
    }
}

/* The poster thread and k - 1 helpers (more on a later call with a larger k), each bound to the calling thread's
 * current CUDA context when bind (one per process). Before any ap_submit, after ap_capi. Returns 0, -2 bad arguments
 * (or no C API, or another context), -3 no current context, a thread not made, or a context not bound. */
int ap_boot(int k, int bind) {
    if (k < 1 || k > AP_MAXK || ap_capi(NULL)) return -2;
    void *ctx = NULL;
    if (bind) {
        void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        ctx_get_fn get = h ? (ctx_get_fn)dlsym(h, "cuCtxGetCurrent") : NULL;
        ctx_set = h ? (ctx_set_fn)dlsym(h, "cuCtxSetCurrent") : NULL;
        if (!get || !ctx_set || get(&ctx) != 0 || !ctx) return -3;
    }
    pthread_mutex_lock(&ap_mu);
    int r = ap_k && ctx != ap_ctx ? -2 : 0;
    if (!r) ap_ctx = ctx;
    while (!r && ap_k < k) {
        ap_helper *h = &helpers[ap_k];
        if (ap_k) {
            h->i = ap_k;
            pthread_mutex_init(&h->mu, NULL);
            pthread_cond_init(&h->cv, NULL);
        }
        if (ap_k ? pthread_create(&h->th, NULL, helper_loop, h) : pthread_create(&ap_th, NULL, poster_loop, NULL))
            r = -3;
        else
            ++ap_k;
    }
    while (ap_started < ap_k) pthread_cond_wait(&ap_cv, &ap_mu);
    if (!r && ap_boot_err) r = -3;
    __atomic_store_n(&ap_ready_k, ap_boot_err ? 0 : ap_k, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&ap_mu);
    return r;
}

/* A load batch's READs into group g (open; the job closes it: nothing else may add to it or seal it from here on),
 * queued for the poster; every array it names stays the caller's until ap_wait returned. ready[0..nready): words the
 * job waits for, each until it holds want[i] exactly; then the page ids are read. bufs: per local buffer (base, page
 * bytes, notify layer); agents: the k posters' nixlAgent*; lb / nlb: poster i's local registration edges; lkind, ldev:
 * the local memory (1 VRAM, 0 DRAM) and device; parts: per part (src, ids, dsti, n, kind, device, rbase, rb, nrb,
 * req): its n source page ids, its destination page ids ids[dsti[j]] (dsti NULL: ids[j]), the remote base of each local
 * buffer (-1: not read), nrb remote registration edges and the request it reads for (in a group of nreq requests);
 * names[p * k + i]: the remote agent of part p on poster i; order: the notify layers in posting order; pfail (or NULL):
 * nparts * k bytes, pfail[p * k + i] set when a post of part p on poster i failed (its peer's connection goes);
 * ids_read (or NULL): a byte set once the job reads no page id any more (it read them, or it ended without).
 * mailbox (or NULL, only with per-request failure): (nreq + 1) rows of AP_MAIL_FIELDS int64s, the header's first
 * field nreq, each pending request's state AP_PENDING, all other fields zero. The caller keeps it beyond ap_wait
 * and any racing ap_grant; that call names the mailbox, never the job. Ready requests post once the words arrive,
 * without waiting for other grants. Layers seal once every grant came, failed, or expired after its fence.
 * NULL: bad arguments, no poster threads, or out of memory (nothing queued: the caller closes the group). */
static inline __attribute__((always_inline)) void *submit(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox,
                ap_check_pool_t *pool, int64_t **trace) {
    group *G = (group *)g;
    if (!G || nready < 0 || nready > AP_NREADY || k < 1 || nbuf < 0 || nparts < 0 || norder < 0 ||
        k > __atomic_load_n(&ap_ready_k, __ATOMIC_ACQUIRE)) /* (no poster threads: nothing queued, no lock) */
        return NULL;
    if (mailbox && (!G->nreq || mailbox[0] != G->nreq)) return NULL;
    if (pool && !G->nreq) return NULL;
    int fields = AP_FIELDS + (pool != NULL);
    for (int b = 0; b < nbuf; ++b)
        if (bufs[3 * b + 1] <= 0 || bufs[3 * b + 2] < 0 || bufs[3 * b + 2] >= G->nlayers) return NULL;
    for (int o = 0; o < norder; ++o)
        if (order[o] < 0 || order[o] >= G->nlayers) return NULL;
    for (int p = 0; p < nparts; ++p) {
        const int64_t *q = parts + fields * p;
        if (q[3] < 0 || (q[3] && (!q[0] || !q[1])) || q[9] < 0 || q[9] >= (G->nreq ? G->nreq : 1)) return NULL;
    }
    ap_job *J = (ap_job *)calloc(1, sizeof(ap_job));
    if (!J) return NULL;
    int err;
    for (int q = 0; mailbox && q < G->nreq; ++q)
        J->npend += mailbox[AP_MAIL_FIELDS * (q + 1)] == AP_PENDING ||
                    mailbox[AP_MAIL_FIELDS * (q + 1)] == AP_PREPARED;
    if (!(J->close = make_rec(G, NULL, 0, NULL, NULL, NULL, -1, &err))) {
        free(J);
        return NULL;
    }
    pthread_mutex_init(&J->emu, NULL);
    J->g = G, J->nready = nready;
    for (int i = 0; i < nready; ++i) J->ready[i] = ready[i], J->want[i] = want[i];
    J->nbuf = nbuf, J->bufs = bufs, J->k = k, J->agents = agents, J->lb = lb, J->nlb = nlb, J->lkind = lkind;
    J->ldev = ldev, J->nparts = nparts, J->parts = parts, J->names = names, J->norder = norder, J->order = order;
    J->min_par = min_par, J->pfail = pfail, J->ids_read = ids_read, J->t_submit = now_ns();
    J->mailbox = mailbox, J->ctail = &J->chunks;
    J->trace = trace;
    G->grant_trace = trace;
    J->fields = fields, J->check_tail = &J->checks;
    if (pool) {
        for (int q = 0; q < G->nreq; ++q) {
            int bad;
            take_checks(J, make_checks(pool, 0, q, nparts, parts, &bad, 11));
            if (bad) mark(G, q, 3);
        }
    }
    if (mailbox) {
        if (mailbox[3] >= 0) mailbox[3] = __atomic_load_n(&ap_grant_wait_ns, __ATOMIC_RELAXED);
        if (nready && !mailbox[4]) mailbox[4] = (int64_t)ready[nready - 1], mailbox[5] = want[nready - 1];
        __atomic_store_n(&G->grant_box, mailbox, __ATOMIC_RELEASE);
        __atomic_store_n(&grants_on, 1, __ATOMIC_RELAXED);
    }
    ap_publish(J);
    return J;
}

/* Keep the original ABI and call behavior for epoch-disabled posters and the startup probe. */
void *ap_submit(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox) {
    return submit(g, nready, ready, want, nbuf, bufs, k, agents, lb, nlb, lkind, ldev, nparts, parts, names, norder,
                  order, min_par, pfail, ids_read, mailbox, NULL, NULL);
}

void *ap_submit_checks(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox,
                void *pool) {
    if (!pool) return NULL;
    return submit(g, nready, ready, want, nbuf, bufs, k, agents, lb, nlb, lkind, ldev, nparts, parts, names, norder,
                  order, min_par, pfail, ids_read, mailbox, (ap_check_pool_t *)pool, NULL);
}

/* Trace selection is at submit, never on the off path's per-request loops. */
void *ap_submit_trace(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox,
                void *pool, int64_t **trace) {
    return submit(g, nready, ready, want, nbuf, bufs, k, agents, lb, nlb, lkind, ldev, nparts, parts, names, norder,
                  order, min_par, pfail, ids_read, mailbox, (ap_check_pool_t *)pool, trace);
}

/* Publish request q's reads in its caller-owned mailbox. No queue lock, job lookup, or wait: reserve PENDING,
 * build optional checks in the posting owner's partition, fill private fields, publish READY. Without checks this
 * allocates nothing. The poster alone marks pfail's last byte when it consumes them.
 * Expiry or closure may win while fields are written; the final compare-and-swap then rejects the publication.
 * Returns 0 published (nparts -1: short grant, -2: read preparation failed), 1 closed/expired/already resolved,
 * -2 bad input (the published failure is a read preparation error). */
static inline __attribute__((always_inline)) int grant(int64_t *box, int q, int nparts, const int64_t *parts, const char *const *names, unsigned char *pfail,
                 ap_check_pool_t *pool) {
    if (!box || q < 0 || q >= box[0]) return -2;
    if (__atomic_load_n(&box[2], __ATOMIC_ACQUIRE)) return 1;
    int64_t *m = box + AP_MAIL_FIELDS * (q + 1), pending = AP_PENDING;
    if (!__atomic_compare_exchange_n(m, &pending, AP_WRITING, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 1;
    int ok = nparts <= 0 || (parts && names), result = 0;
    int fields = AP_FIELDS + (pool != NULL);
    for (int p = 0; ok && p < nparts; ++p) {
        const int64_t *x = parts + fields * p;
        if (x[3] < 0 || (x[3] && (!x[0] || !x[1])) || x[9] != q) ok = 0;
    }
    if (!ok) nparts = -2, result = -2;
    chk *head = NULL;
    if (pool && nparts > 0) {
        int bad;
        head = make_checks(pool, 1, q, nparts, parts, &bad, 11);
        if (bad) nparts = -3;
    }
    m[1] = nparts, m[2] = (int64_t)parts, m[3] = (int64_t)names, m[4] = (int64_t)pfail;
    if (pool) m[5] = (int64_t)head | 1;
    int64_t writing = AP_WRITING, end = grant_deadline(box);
    if (__atomic_load_n(&box[2], __ATOMIC_ACQUIRE)) {
        undo_checks(head);
        return 1; /* (close owns the row and its expiry accounting) */
    }
    int64_t to = end && now_ns() >= end ? AP_EXPIRED : AP_READY;
    if (!__atomic_compare_exchange_n(m, &writing, to, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED) || to != AP_READY) {
        undo_checks(head);
        return 1;
    }
    return result;
}

int ap_grant(int64_t *box, int q, int nparts, const int64_t *parts, const char *const *names, unsigned char *pfail) {
    return grant(box, q, nparts, parts, names, pfail, NULL);
}

int ap_grant_checks(int64_t *box, int q, int nparts, const int64_t *parts, const char *const *names,
                    unsigned char *pfail, void *pool) {
    if (!pool) return -2;
    return grant(box, q, nparts, parts, names, pfail, (ap_check_pool_t *)pool);
}

/* Until the job has ended (then it is freed), or for timeout_ns (>= 0; then 1 is returned and the job is kept). out:
 * bytes, transfers, rows, ns from its start (its words there) to its first layer sealed, then the error (code, part,
 * poster, NIXL status), then ns from the submit to its start and to its first layer sealed, ns from its start to its
 * end, then the requests failed alone and the first of those errors (code, part, poster, NIXL status), then the
 * grants taken after the submit, the requests failed for want of their grant, and ns from the first observed fence
 * to its grants all resolved (0: none was still to come). Returns the
 * code: 0, -2 out of memory, -3 a list or a request failed, -4 a post failed, -5 its group ended first (cancelled,
 * deadline), -6 a page id below 0, -7 the agents are isolated (-3 and -4 fail only their request in a group with
 * per-request failure). What was posted is in the group either way, and the group is closed. */
int ap_wait(void *h, int64_t *out, int64_t timeout_ns) {
    ap_job *J = (ap_job *)h;
    struct timespec until;
    clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += timeout_ns / 1000000000 + (until.tv_nsec + timeout_ns % 1000000000) / 1000000000;
    until.tv_nsec = (until.tv_nsec + timeout_ns % 1000000000) % 1000000000;
    pthread_mutex_lock(&ap_mu);
    while (!__atomic_load_n(&J->done, __ATOMIC_ACQUIRE)) {
        if (timeout_ns < 0) {
            pthread_cond_wait(&ap_cv, &ap_mu);
        } else if (pthread_cond_timedwait(&ap_cv, &ap_mu, &until) == ETIMEDOUT &&
                   !__atomic_load_n(&J->done, __ATOMIC_ACQUIRE)) {
            pthread_mutex_unlock(&ap_mu);
            return 1;
        }
    }
    pthread_mutex_unlock(&ap_mu);
    memcpy(out, J->out, sizeof J->out);
    pthread_mutex_destroy(&J->emu);
    for (ap_chunk *c = J->chunks, *nx; c; c = nx) {
        nx = c->next;
        free(c);
    }
    free(J);
    return (int)out[4];
}

#include "_chainpost.h"
#include "_chainpost_api.h"
