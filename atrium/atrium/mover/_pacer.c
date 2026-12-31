/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * atrium copy pacer, native loop. atrium.mover.pacer builds this file with the system C compiler on first use and
 * calls atrium_paced_copy through ctypes, which releases the Python interpreter lock for the whole call: the slices of
 * a job are issued back to back without the pacer thread ever waiting for the lock between them (with the lock, a busy
 * executor thread held the pacer to one slice per lock hand-off: 35 GB/s instead of 106, measured on one GB300).
 *
 * No CUDA headers or libraries at build time: the driver's entry points are looked up in libcuda.so.1 at init, the
 * few types they take declared here (CUDA 13 driver API: cuMemcpyBatchAsync_v2 without failIdx; when it is missing or
 * refuses a batch, one cuMemcpyAsync per range). The calling thread must have the device's context current (the
 * pacer thread sets the device through the runtime first).
 *
 * It also holds the page gather's copy and its scatter threads (atrium.mover.pagegather, at the end of this file).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUcontext;
typedef struct {
    int type;
    int id;
} CUmemLocation;
typedef struct {
    int srcAccessOrder; /* CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1 */
    CUmemLocation srcLocHint;
    CUmemLocation dstLocHint;
    unsigned int flags;
} CUmemcpyAttributes;

static CUresult (*p_batch)(CUdeviceptr *, CUdeviceptr *, size_t *, size_t, CUmemcpyAttributes *, size_t *, size_t,
                           CUstream);
static CUresult (*p_copy)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
static CUresult (*p_ev_create)(CUevent *, unsigned int);
static CUresult (*p_ev_record)(CUevent, CUstream);
static CUresult (*p_ev_sync)(CUevent);
static CUresult (*p_ev_destroy)(CUevent);
static CUresult (*p_ctx_get)(CUcontext *);
/* the page gather's only (missing: atrium_pacer_gather() says 0, and a stage with a kernel is refused) */
static CUresult (*p_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                            void **, void **);
static CUresult (*p_d2h)(void *, CUdeviceptr, size_t, CUstream);
static CUresult (*p_h2d)(CUdeviceptr, const void *, size_t, CUstream);

/* 0 when the driver entry points were found (the batched copy may be missing: per-range copies then), else -1. */
int atrium_pacer_init(void)
{
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h)
        h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h)
        return -1;
    p_batch = dlsym(h, "cuMemcpyBatchAsync_v2");
    p_copy = dlsym(h, "cuMemcpyAsync");
    p_ev_create = dlsym(h, "cuEventCreate");
    p_ev_record = dlsym(h, "cuEventRecord");
    p_ev_sync = dlsym(h, "cuEventSynchronize");
    p_ev_destroy = dlsym(h, "cuEventDestroy_v2");
    p_ctx_get = dlsym(h, "cuCtxGetCurrent");
    p_launch = dlsym(h, "cuLaunchKernel");
    p_d2h = dlsym(h, "cuMemcpyDtoHAsync_v2");
    p_h2d = dlsym(h, "cuMemcpyHtoDAsync_v2");
    return (p_copy && p_ev_create && p_ev_record && p_ev_sync && p_ev_destroy && p_ctx_get) ? 0 : -1;
}

/* 1 when the batched copy entry point exists. */
int atrium_pacer_batched(void) { return p_batch != 0; }

static long long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* Sleep until the monotonic time t (now_ns). */
static void wait_until(long long t)
{
    long long ahead = t - now_ns();
    if (ahead > 0) {
        struct timespec s = {ahead / 1000000000LL, ahead % 1000000000LL};
        while (nanosleep(&s, &s) != 0 && errno == EINTR)
            ;
    }
}

/* The nanoseconds `bytes` take at bytes_per_s (> 0); at most 4e18 (126 years: no overflow for any rate). */
static long long rate_ns(double bytes, double bytes_per_s)
{
    double t = bytes / bytes_per_s * 1e9;
    return t < 4e18 ? (long long)t : 4000000000000000000LL;
}

/*
 * Copy ranges i (dsts[i] <- srcs[i], sizes[i] bytes) on `stream`, in calls of consecutive ranges of at most
 * slice_bytes together (a range alone may be larger), each call waited for before the next is issued.
 * bytes_per_s > 0: a call of b bytes is issued no earlier than *next_ns (monotonic ns) and sets *next_ns to its issue
 * time + b / bytes_per_s; the caller keeps *next_ns from one call to the next, so its earlier copies hold this one
 * back too (the copy engines are idle in between). 0: at once, *next_ns untouched.
 * ns[0] = nanoseconds spent inside the copy calls and the event record (while this thread is inside the driver, the
 * process's other driver calls may wait for it), ns[1] = nanoseconds waiting for calls to complete.
 * yield_to (NULL: none): two flags; once yield_to[0] is set while yield_to[1] is not, no further call is issued (a
 * job ahead waits: the caller copies the rest later), also after a wait for the rate; the first call is always issued.
 * Returns 0 or the first CUresult that failed (*done = the ranges issued and completed before it, or before the yield).
 */
int atrium_paced_copy(CUdeviceptr *dsts, CUdeviceptr *srcs, size_t *sizes, size_t n, size_t slice_bytes,
                      CUstream stream, double bytes_per_s, long long *next_ns, size_t *done, long long *ns,
                      const volatile int *yield_to)
{
    CUcontext ctx = 0;
    CUevent ev = 0;
    CUmemcpyAttributes attr = {1, {0, 0}, {0, 0}, 0};
    size_t idx = 0, i = 0;
    CUresult r;
    *done = 0;
    ns[0] = ns[1] = 0;
    if ((r = p_ctx_get(&ctx)) != 0)
        return r;
    if (!ctx)
        return 201; /* CUDA_ERROR_INVALID_CONTEXT */
    if ((r = p_ev_create(&ev, 0x1 | 0x2)) != 0) /* blocking sync, no timing */
        return r;
    while (i < n && !(i > 0 && yield_to && yield_to[0] && !yield_to[1])) {
        size_t j = i, b = 0;
        long long t1, t2;
        while (j < n && (j == i || b + sizes[j] <= slice_bytes))
            b += sizes[j++];
        if (bytes_per_s > 0) {
            wait_until(*next_ns);
            if (i > 0 && yield_to && yield_to[0] && !yield_to[1])
                break;
        }
        t1 = now_ns();
        if (bytes_per_s > 0)
            *next_ns = t1 + rate_ns((double)b, bytes_per_s);
        r = p_batch ? p_batch(dsts + i, srcs + i, sizes + i, j - i, &attr, &idx, 1, stream) : 1;
        if (r != 0) {
            size_t k;
            r = 0;
            for (k = i; k < j && r == 0; ++k)
                r = p_copy(dsts[k], srcs[k], sizes[k], stream);
        }
        if (r == 0)
            r = p_ev_record(ev, stream);
        t2 = now_ns();
        if (r == 0)
            r = p_ev_sync(ev);
        ns[0] += t2 - t1;
        ns[1] += now_ns() - t2;
        if (r != 0)
            break;
        i = j;
        *done = i;
    }
    p_ev_destroy(ev);
    return r;
}

/*
 * Page gather (atrium.mover.pagegather). A pool kept as one buffer per layer holds a page as one small range per
 * buffer, and the batched copy above spends driver time per range: while its thread is inside the driver, every other
 * driver call of the process (kernel launches, small copies) waits. Here a batch of pages costs four driver calls
 * whatever its ranges: a kernel gathers the batch into a contiguous staging block on the GPU (page j of the batch at
 * j * rec, buffer p at + poff[p]), one copy brings the block to pinned host staging, an event is recorded and waited
 * for, and threads of this file scatter the block into the arena (page j's buffer p to hbase[p] + pos[j] * step[p])
 * with no driver call and no interpreter lock. Two host staging blocks: the GPU fills one while the other is scattered.
 */
typedef struct {
    void *fn;                        /* CUfunction of the gather kernel; NULL: sbase is host memory (tests) */
    unsigned ctas, block;            /* its grid and block size */
    CUdeviceptr tab;                 /* device: 3 rows of npools u64: sbase, poff, step */
    CUdeviceptr dev_pages;           /* device: room for max_pages page numbers (i64) */
    CUdeviceptr dev_stage;           /* device: batch_pages * rec bytes */
    unsigned char *host_stage[2];    /* pinned: batch_pages * rec bytes each */
    const unsigned long long *sbase; /* per buffer: base of its pool */
    const unsigned long long *hbase; /* per buffer: base of its arena region */
    const unsigned long long *poff;  /* per buffer: offset in a page record */
    const unsigned long long *step;  /* per buffer: bytes per page */
    int npools;
    size_t rec;                      /* bytes of a page record (the sum of step) */
    size_t batch_pages;
    size_t max_pages;                /* of one call */
    int stop;                        /* set by the stage's close(): a running call stops before its next batch */
} atrium_gather_cfg;

/* 1 when the entry points of the page gather exist. */
int atrium_pacer_gather(void) { return p_launch && p_d2h && p_h2d; }

static void scatter_part(const atrium_gather_cfg *g, const unsigned char *src, const long long *pos, size_t lo,
                         size_t hi)
{
    size_t j;
    int p;
    for (j = lo; j < hi; ++j) {
        const unsigned char *rec = src + j * g->rec;
        for (p = 0; p < g->npools; ++p)
            memcpy((void *)(size_t)(g->hbase[p] + (unsigned long long)pos[j] * g->step[p]), rec + g->poff[p],
                   g->step[p]);
    }
}

typedef struct {
    const atrium_gather_cfg *g;
    const unsigned char *src;
    const long long *pos;
    size_t lo, hi;
    int buf;
} scatter_item;

#define SCATTER_MAX_THREADS 16
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t work, idle;
    pthread_t th[SCATTER_MAX_THREADS];
    int n, stop;
    scatter_item q[2 * SCATTER_MAX_THREADS]; /* at most two batches in flight, at most n parts each */
    int head, count;
    int pending[2];    /* parts of the batch on staging block b still to scatter */
    long long busy_ns; /* thread time spent scattering */
} scatter_pool;

static void *scatter_worker(void *arg)
{
    scatter_pool *pl = arg;
    pthread_mutex_lock(&pl->mu);
    for (;;) {
        scatter_item it;
        long long t0;
        while (!pl->count && !pl->stop)
            pthread_cond_wait(&pl->work, &pl->mu);
        if (!pl->count)
            break;
        it = pl->q[pl->head];
        pl->head = (pl->head + 1) % (2 * SCATTER_MAX_THREADS);
        pl->count--;
        pthread_mutex_unlock(&pl->mu);
        t0 = now_ns();
        scatter_part(it.g, it.src, it.pos, it.lo, it.hi);
        t0 = now_ns() - t0;
        pthread_mutex_lock(&pl->mu);
        pl->busy_ns += t0;
        if (--pl->pending[it.buf] == 0)
            pthread_cond_broadcast(&pl->idle);
    }
    pthread_mutex_unlock(&pl->mu);
    return 0;
}

static void scatter_pool_stop(scatter_pool *pl)
{
    int i;
    pthread_mutex_lock(&pl->mu);
    pl->stop = 1;
    pthread_cond_broadcast(&pl->work);
    pthread_mutex_unlock(&pl->mu);
    for (i = 0; i < pl->n; ++i)
        pthread_join(pl->th[i], 0);
    pthread_cond_destroy(&pl->idle);
    pthread_cond_destroy(&pl->work);
    pthread_mutex_destroy(&pl->mu);
    free(pl);
}

/* n scatter threads (1..16), allowed only on the ncpus CPUs of cpus when ncpus > 0 (refused: they run anywhere);
 * NULL when they cannot be made. */
void *atrium_scatter_pool_new(int n, const int *cpus, int ncpus)
{
    scatter_pool *pl;
    cpu_set_t set;
    int i;
    CPU_ZERO(&set);
    for (i = 0; i < ncpus; ++i)
        if (cpus[i] >= 0 && cpus[i] < CPU_SETSIZE)
            CPU_SET(cpus[i], &set);
    if (n < 1 || n > SCATTER_MAX_THREADS || !(pl = calloc(1, sizeof(*pl))))
        return 0;
    pthread_mutex_init(&pl->mu, 0);
    pthread_cond_init(&pl->work, 0);
    pthread_cond_init(&pl->idle, 0);
    for (i = 0; i < n; ++i) {
        if (pthread_create(&pl->th[i], 0, scatter_worker, pl) != 0)
            break;
        if (ncpus > 0)
            pthread_setaffinity_np(pl->th[i], sizeof(set), &set);
        pl->n++;
    }
    if (pl->n == n)
        return pl;
    scatter_pool_stop(pl);
    return 0;
}

void atrium_scatter_pool_free(void *pool)
{
    if (pool)
        scatter_pool_stop(pool);
}

/* Wait until staging block b is scattered; the nanoseconds waited. */
static long long scatter_wait(scatter_pool *pl, int b)
{
    long long t0 = now_ns();
    pthread_mutex_lock(&pl->mu);
    while (pl->pending[b])
        pthread_cond_wait(&pl->idle, &pl->mu);
    pthread_mutex_unlock(&pl->mu);
    return now_ns() - t0;
}

static void scatter_submit(scatter_pool *pl, int b, const atrium_gather_cfg *g, const unsigned char *src,
                           const long long *pos, size_t nb)
{
    size_t parts = (size_t)pl->n < nb ? (size_t)pl->n : nb, k;
    pthread_mutex_lock(&pl->mu);
    pl->pending[b] = (int)parts;
    for (k = 0; k < parts; ++k) {
        scatter_item *it = &pl->q[(pl->head + pl->count) % (2 * SCATTER_MAX_THREADS)];
        it->g = g;
        it->src = src;
        it->pos = pos;
        it->lo = nb * k / parts;
        it->hi = nb * (k + 1) / parts;
        it->buf = b;
        pl->count++;
    }
    pthread_cond_broadcast(&pl->work);
    pthread_mutex_unlock(&pl->mu);
}

/*
 * Copy page pages[i] of the pool to arena slot pos[i], i < n (n <= max_pages), in batches of batch_pages, on
 * `stream`; no faster than bytes_per_s when > 0, a batch held back as a call of atrium_paced_copy is (*next_ns,
 * shared with it). pool: atrium_scatter_pool_new's, or NULL (the calling thread
 * scatters). ns[0] = nanoseconds of scatter thread time, ns[1] = nanoseconds the GPU side waited for a staging block
 * (the scatter is behind). Returns 0 with *done = n, the first CUresult that failed, or -1 when stop was set (the
 * stage is closing), with *done = 0 (the arena may hold part of the pages then: the caller copies them all again its
 * other way). The scatter threads are done with the call when it returns. pages[i] < the pool's pages and pos[i] <
 * the arena's slots: the caller checks them (atrium.mover.pagegather).
 */
int atrium_gather_copy(const atrium_gather_cfg *g, void *pool, const long long *pages, const long long *pos, size_t n,
                       CUstream stream, double bytes_per_s, long long *next_ns, size_t *done, long long *ns)
{
    scatter_pool *pl = pool;
    CUevent ev = 0;
    CUresult r = 0;
    size_t i, b = 0;
    long long wait_ns = 0, busy_ns = 0, busy0 = 0;
    *done = 0;
    ns[0] = ns[1] = 0;
    if (n > g->max_pages)
        return 1; /* CUDA_ERROR_INVALID_VALUE */
    if (pl) {
        pthread_mutex_lock(&pl->mu);
        busy0 = pl->busy_ns;
        pthread_mutex_unlock(&pl->mu);
    }
    if (g->fn) {
        CUcontext ctx = 0;
        if ((r = p_ctx_get(&ctx)) != 0)
            return r;
        if (!ctx)
            return 201; /* CUDA_ERROR_INVALID_CONTEXT */
        if ((r = p_ev_create(&ev, 0x1 | 0x2)) != 0)
            return r;
        r = p_h2d(g->dev_pages, pages, n * sizeof(long long), stream);
    }
    for (i = 0; i < n && r == 0; i += g->batch_pages, ++b) {
        size_t nb = n - i < g->batch_pages ? n - i : g->batch_pages;
        unsigned char *hs = g->host_stage[b & 1];
        if (bytes_per_s > 0)
            wait_until(*next_ns);
        if (__atomic_load_n(&g->stop, __ATOMIC_ACQUIRE)) {
            r = -1;
            break;
        }
        if (pl)
            wait_ns += scatter_wait(pl, (int)(b & 1));
        if (bytes_per_s > 0)
            *next_ns = now_ns() + rate_ns((double)(nb * g->rec), bytes_per_s);
        if (g->fn) {
            unsigned long long tab = g->tab, pg = g->dev_pages + i * sizeof(long long), st = g->dev_stage;
            unsigned long long rec = g->rec;
            int np = g->npools;
            long long npg = (long long)nb;
            void *args[] = {&tab, &pg, &np, &npg, &st, &rec};
            r = p_launch(g->fn, g->ctas, 1, 1, g->block, 1, 1, 0, stream, args, 0);
            if (r == 0)
                r = p_d2h(hs, g->dev_stage, nb * g->rec, stream);
            if (r == 0)
                r = p_ev_record(ev, stream);
            if (r == 0)
                r = p_ev_sync(ev);
            if (r != 0)
                break;
        } else {
            size_t j;
            int p;
            for (j = 0; j < nb; ++j)
                for (p = 0; p < g->npools; ++p)
                    memcpy(hs + j * g->rec + g->poff[p],
                           (const void *)(size_t)(g->sbase[p] + (unsigned long long)pages[i + j] * g->step[p]),
                           g->step[p]);
        }
        if (pl) {
            scatter_submit(pl, (int)(b & 1), g, hs, pos + i, nb);
        } else {
            long long t = now_ns();
            scatter_part(g, hs, pos + i, 0, nb);
            busy_ns += now_ns() - t;
        }
    }
    if (pl) {
        scatter_wait(pl, 0);
        scatter_wait(pl, 1);
        pthread_mutex_lock(&pl->mu);
        busy_ns = pl->busy_ns - busy0;
        pthread_mutex_unlock(&pl->mu);
    }
    if (ev)
        p_ev_destroy(ev);
    ns[0] = busy_ns;
    ns[1] = wait_ns;
    if (r == 0)
        *done = n;
    return r;
}
