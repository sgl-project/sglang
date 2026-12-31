/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Included by the native poster. Prepared slots are caller-owned through job completion. The pool publishes
 * source descriptors with release; the poster acquires them, binds destinations and alone owns check partition 1.
 * No check reservation exists while a prepared PLAN is waiting for its local pick. */

static void observe_prepared_fence(int64_t *box) {
    int64_t *stamp = box + AP_MAIL_FIELDS * (box[0] + 1);
    if (__atomic_load_n(stamp, __ATOMIC_ACQUIRE)) return;
    const uint32_t *fence = (const uint32_t *)box[4];
    if (!fence || __atomic_load_n(fence, __ATOMIC_ACQUIRE) == (uint32_t)box[5]) {
        int64_t unset = 0, now = now_ns();
        __atomic_compare_exchange_n(stamp, &unset, now, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

static int trace_grant_fence(int64_t **trace, int n, int64_t *box) {
    int64_t stamp = box[3] < 0 ? __atomic_load_n(box + AP_MAIL_FIELDS * (box[0] + 1), __ATOMIC_ACQUIRE)
                             : __atomic_load_n(box + 1, __ATOMIC_ACQUIRE);
    if (!stamp) return 0;
    gt_fence(trace, n, stamp, box[3] < 0 ? 0 : box[3]);
    return 1;
}

/* One batch marker at its first layer wait; no scheduler clock or per-request work. The stream wait remains the
 * same CUDA call. A nonzero deadline of 1 is already past on the poster's monotonic clock. */
void ap_need(int64_t *box) {
    __atomic_store_n(box + 1, 1, __ATOMIC_RELEASE);
}

int an_stream_wait_need(void *stream, uint64_t addr, uint32_t value, unsigned int flags, int64_t *box) {
    ap_need(box);
    return an_stream_wait(stream, addr, value, flags);
}

/* Slot: ready, nparts, parts, names, pfail, check pool, resume pages, reserved. Source parts have 12 fields:
 * the ordinary 11 checked fields, then the source interval's origin. The placeholder destination is never read. */
void ap_prepare(int64_t *slot, int nparts, int64_t *parts, const char *const *names, unsigned char *pfail,
                void *pool, int64_t resume) {
    slot[1] = nparts, slot[2] = (int64_t)parts, slot[3] = (int64_t)names, slot[4] = (int64_t)pfail;
    slot[5] = (int64_t)pool, slot[6] = resume;
    __atomic_store_n(slot, 1, __ATOMIC_RELEASE);
}

int ap_grant_prepared(int64_t *box, int q, int64_t *slot, const int64_t *ids, int64_t dev, int64_t n) {
    if (!box || q < 0 || q >= box[0]) return -2;
    if (__atomic_load_n(box + 2, __ATOMIC_ACQUIRE)) return 1;
    int64_t *m = box + AP_MAIL_FIELDS * (q + 1), pending = AP_PENDING;
    if (!__atomic_compare_exchange_n(m, &pending, AP_WRITING, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 1;
    m[1] = (int64_t)slot, m[2] = (int64_t)ids, m[3] = dev, m[4] = n;
    int64_t writing = AP_WRITING, end = grant_deadline(box);
    int64_t to = end && now_ns() >= end ? AP_EXPIRED : AP_PREPARED_LATE;
    if (__atomic_load_n(box + 2, __ATOMIC_ACQUIRE) ||
        !__atomic_compare_exchange_n(m, &writing, to, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return 1;
    return to == AP_PREPARED_LATE ? 0 : 1;
}

/* The poster consumes a publication once. It only clips source metadata here: destination IDs are read after the
 * existing copy/fence words in run(). Host parts' position vectors are sorted, including interleaved arenas. */
static void collect_prepared(ap_job *J, int req, int64_t *m, int late) {
    int64_t *slot = (int64_t *)m[1];
    (void)__atomic_load_n(slot, __ATOMIC_ACQUIRE); /* preparation precedes submission */
    __atomic_store_n(m, AP_CONSUMED, __ATOMIC_RELEASE);
    int n = (int)slot[1];
    if (n < 0 || slot[6] < m[3] + m[4]) {
        mark(J->g, req, n == -2 ? 6 : 5);
        return;
    }
    int64_t *parts = (int64_t *)slot[2], covered = 0;
    for (int i = 0; i < n; ++i) {
        int64_t *p = parts + 12 * i, origin = p[11];
        const int64_t *pos = (const int64_t *)p[2];
        int64_t lo = first_above(pos, p[3], m[3] - origin - 1);
        int64_t hi = first_above(pos, p[3], m[3] + m[4] - origin - 1);
        p[0] += lo * sizeof(int64_t), p[2] += lo * sizeof(int64_t), p[3] = hi - lo;
        p[1] = m[2], p[9] = req, p[11] = origin - m[3];
        if (!p[3]) p[10] = 0;
        covered += p[3];
    }
    if (covered != m[4]) { mark(J->g, req, 6); return; }
    ap_chunk *c = n ? (ap_chunk *)calloc(1, sizeof(ap_chunk)) : NULL;
    if (n && !c) { mark(J->g, req, 6); return; }
    if (slot[5]) {
        int bad;
        take_checks(J, make_checks((ap_check_pool_t *)slot[5], 1, req, n, parts, &bad, 12));
        if (bad) mark(J->g, req, 3);
    }
    if (c) {
        c->parts = parts, c->names = (const char *const *)slot[3];
        c->pfail = (unsigned char *)slot[4], c->nparts = n, c->fields = 12;
        *J->ctail = c, J->ctail = &c->next;
    }
    if (slot[4]) ((unsigned char *)slot[4])[(int64_t)n * J->k] = 1;
    ++J->out[late ? 16 : 19];
}
