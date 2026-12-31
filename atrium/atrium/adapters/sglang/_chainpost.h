/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Chain-only native source provenance. Main's rows retain logical request/origin fields. */


typedef struct { const uint8_t *banks; uint64_t failed; } ap_chain_slot;
typedef struct { ap_job base; int logical; const uint8_t *banks; ap_chain_slot *bank_slots; } ap_chain_job;
typedef struct { ap_chunk base; const uint8_t *banks; } ap_chain_chunk;

static inline __attribute__((always_inline)) ap_check_slot *chain_check_take(ap_check_pool_t *p, int partition) {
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

static inline __attribute__((always_inline)) void chain_merge(ap_part *P) {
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

static inline __attribute__((always_inline)) void chain_stripe(const int64_t *n, int64_t m, int k, int64_t *sa, int64_t *sb) {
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

static chk *make_checks_bank(ap_check_pool_t *p, int partition, int q,
        int nparts, const int64_t *parts, int *bad, int fields, const uint8_t *banks, int bank, int logical) {
    *bad = 0;
    int found = 0;
    for (int i = 0; i < nparts; ++i)
        if (parts[fields * i + 9] == q && parts[fields * i + 10] && (!banks || banks[i] == bank)) { found = 1; break; }
    if (!found) return NULL;
    ap_check_partition *a = &p->part[partition];
    ap_check_slot *s = chain_check_take(p, partition);
    if (!s) { ++a->stats[0]; ++a->stats[3]; *bad = 1; return NULL; }
    memset(s->checks, 0, sizeof(chk) * p->owners);
    memset(s->records, 0, sizeof(rec) * p->owners);
    int count = 0, used = 0;
    chk *head = NULL, **tail = &head;
    for (int name = 0; name < p->nnames && !*bad; ++name) {
        int start = used;
        for (int i = 0; i < nparts && !*bad; ++i) {
            const int64_t *part = parts + fields * i;
            if (part[9] != q || !part[10] || (banks && banks[i] != bank)) continue;
            int duplicate = 0;
            for (int j = 0; j < i; ++j)
                if (parts[fields * j + 9] == q && parts[fields * j + 10] == part[10] &&
                    (!banks || banks[j] == bank)) { duplicate = 1; break; }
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
        r->one_layer = (q + logical * bank) << 16, r->n = 1, r->seal = -2, r->ck = c;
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

static void chain_take_checks(ap_job *J, ap_check_pool_t *pool, int partition, int req, int n,
                              const int64_t *parts, int fields, const uint8_t *banks) {
    for (int bank = 0; bank < 2; ++bank) {
        int bad;
        int logical = ((ap_chain_job *)J)->logical;
        take_checks(J, make_checks_bank(pool, partition, req, n, parts, &bad, fields, banks, bank, logical));
        if (bad) mark(J->g, req + logical * bank, 3);
    }
}

/* Main's eight-word prepared prefix, followed by the immutable per-part bank pointer. Neither destination
 * binding nor the caller's READY publication can overwrite the source provenance. */
static void chain_collect_prepared(ap_job *J, int req, int64_t *m, int late) {
    int64_t *slot = (int64_t *)m[1];
    (void)__atomic_load_n(slot, __ATOMIC_ACQUIRE);
    __atomic_store_n(m, AP_CONSUMED, __ATOMIC_RELEASE);
    int n = (int)slot[1];
    if (n < 0 || slot[6] < m[3] + m[4]) {
        mark(J->g, req, n == -2 ? 6 : 5);
        return;
    }
    int64_t *parts = (int64_t *)slot[2], covered = 0;
    const uint8_t *banks = (const uint8_t *)slot[8];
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
    /* A pick-owned interval already belongs to this request: coverage only, never a payload/check record. */
    const int64_t *owned = (const int64_t *)slot[7];
    for (int64_t i = 0; owned && i < owned[0]; ++i) {
        int64_t lo = owned[1 + 2 * i] > m[3] ? owned[1 + 2 * i] : m[3];
        int64_t hi = owned[2 + 2 * i] < m[3] + m[4] ? owned[2 + 2 * i] : m[3] + m[4];
        if (hi > lo) covered += hi - lo;
    }
    if (covered != m[4]) { mark(J->g, req, 6); return; }
    ap_chain_chunk *c = n ? (ap_chain_chunk *)calloc(1, sizeof(ap_chain_chunk)) : NULL;
    if (n && !c) { mark(J->g, req, 6); return; }
    if (slot[5]) chain_take_checks(J, (ap_check_pool_t *)slot[5], 1, req, n, parts, 12, banks);
    if (c) {
        c->base.parts = parts, c->base.names = (const char *const *)slot[3];
        c->base.pfail = (unsigned char *)slot[4], c->base.nparts = n, c->base.fields = 12;
        c->banks = banks;
        *J->ctail = &c->base, J->ctail = &c->base.next;
    }
    if (slot[4]) ((unsigned char *)slot[4])[(int64_t)n * J->k] = 1;
    ++J->out[late ? 16 : 19];
}

static int64_t chain_run(ap_job *J, ap_chunk *chunks, int final) {
    const int chain = 1;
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
        if (chain) {
            const uint8_t *banks = c == &c0 ? ((ap_chain_job *)J)->banks : ((ap_chain_chunk *)c)->banks;
            P->req += ((ap_chain_job *)J)->logical * banks[jc];
        }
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
        chain_merge(P);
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
                chain_stripe(P->nb, P->nrows, k, P->sa, P->sb);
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

static inline __attribute__((always_inline)) void chain_collect_grants(ap_job *J, const int trace) {
    const int chain = 1;
    if (!J->npend) {
        if (trace && J->mailbox && !J->trace_fence) {
            int64_t end = grant_deadline(J->mailbox);
            if (end || J->mailbox[3] < 0)
                J->trace_fence = trace_grant_fence(J->trace, J->mailbox[0], J->mailbox);
        }
        return;
    }
    int64_t *box = J->mailbox, end = grant_deadline(box), now = end ? now_ns() : 0;
    if (!J->t_ready) J->t_ready = box[3] < 0 ? __atomic_load_n(box + AP_MAIL_FIELDS * (box[0] + 1), __ATOMIC_ACQUIRE)
                                                   : end ? end - box[3] : 0;
    if (trace && (end || box[3] < 0) && !J->trace_fence) {
        J->trace_fence = trace_grant_fence(J->trace, J->mailbox[0], box);
    }
    for (int q = 0; q < (int)box[0]; ++q) {
        int64_t *m = box + AP_MAIL_FIELDS * (q + 1);
        int64_t state = __atomic_load_n(m, __ATOMIC_ACQUIRE);
        if (end && now >= end && (state == AP_PENDING || state == AP_WRITING)) {
            if (__atomic_compare_exchange_n(m, &state, AP_EXPIRED, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                state = AP_EXPIRED;
        }
        if (state == AP_PREPARED || state == AP_PREPARED_LATE) {
            if (chain) chain_collect_prepared(J, q, m, state == AP_PREPARED_LATE);
            else collect_prepared(J, q, m, state == AP_PREPARED_LATE);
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
        if (chain) {
            ap_chain_job *C = (ap_chain_job *)J;
            for (int bank = 0; bank < 2; ++bank)
                if (C->bank_slots[q].failed & (1u << bank)) mark(J->g, q + bank * C->logical, 3);
        }
        int n = (int)m[1];
        ap_chunk *c = n > 0 ? (ap_chunk *)calloc(1, chain ? sizeof(ap_chain_chunk) : sizeof(ap_chunk)) : NULL;
        if (n < 0 || (n > 0 && !c)) {
            mark(J->g, q, n == -1 ? 5 : n == -3 ? 3 : 6);
            continue;
        }
        if (c) {
            c->parts = (const int64_t *)m[2], c->names = (const char *const *)m[3];
            c->pfail = (unsigned char *)m[4], c->nparts = n, c->fields = AP_FIELDS + (m[5] & 1);
            if (chain) ((ap_chain_chunk *)c)->banks = ((ap_chain_job *)J)->bank_slots[q].banks;
            *J->ctail = c, J->ctail = &c->next;
        }
        unsigned char *pfail = (unsigned char *)m[4];
        if (pfail) pfail[(int64_t)n * J->k] = 1; /* (the caller retains only consumed grants for accounting) */
        ++J->out[16];
    }
    if (!J->npend && J->t_ready) J->out[18] = now_ns() - J->t_ready;
}

static void *chain_poster_loop(void *arg) {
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
            /* Words before grants, as poster_loop: the deadline and trace stamp chain_collect_grants publishes at the
             * fence precede any post or close this pass makes on it. */
            int ready = words_ready(J);
            if (J->trace) chain_collect_grants(J, 1);
            else chain_collect_grants(J, 0);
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
        int64_t code = chain_run(J, chunks, final);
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

int ap_boot_chain(int k, int bind) {
    const int chain = 1;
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
        if (ap_k ? pthread_create(&h->th, NULL, helper_loop, h) : pthread_create(&ap_th, NULL, chain ? chain_poster_loop : poster_loop, NULL))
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

static inline __attribute__((always_inline)) void *chain_submit(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox,
                ap_check_pool_t *pool, int64_t **trace, int logical,
                const uint8_t *banks, ap_chain_slot *bank_slots, const uint8_t *failures) {
    const int chain = 1;
    group *G = (group *)g;
    if (!G || nready < 0 || nready > AP_NREADY || k < 1 || nbuf < 0 || nparts < 0 || norder < 0 ||
        k > __atomic_load_n(&ap_ready_k, __ATOMIC_ACQUIRE)) /* (no poster threads: nothing queued, no lock) */
        return NULL;
    int requests = chain ? logical : G->nreq;
    if (chain && (logical < 1 || G->nreq != 2 * logical)) return NULL;
    if (mailbox && (!requests || mailbox[0] != requests)) return NULL;
    if (pool && !G->nreq) return NULL;
    int fields = AP_FIELDS + (pool != NULL);
    for (int b = 0; b < nbuf; ++b)
        if (bufs[3 * b + 1] <= 0 || bufs[3 * b + 2] < 0 || bufs[3 * b + 2] >= G->nlayers) return NULL;
    for (int o = 0; o < norder; ++o)
        if (order[o] < 0 || order[o] >= G->nlayers) return NULL;
    for (int p = 0; p < nparts; ++p) {
        const int64_t *q = parts + fields * p;
        if (q[3] < 0 || (q[3] && (!q[0] || !q[1])) || q[9] < 0 || q[9] >= (requests ? requests : 1)) return NULL;
    }
    ap_job *J = (ap_job *)calloc(1, chain ? sizeof(ap_chain_job) : sizeof(ap_job));
    if (!J) return NULL;
    int err;
    for (int q = 0; mailbox && q < requests; ++q)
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
    if (chain) {
        ap_chain_job *C = (ap_chain_job *)J;
        C->logical = logical, C->banks = banks, C->bank_slots = bank_slots;
    }
    G->grant_trace = trace;
    /* A failed pick-local claim is final before publication. Healthy batches have no mask or failure scan. */
    if (failures) for (int q = 0; q < logical; ++q)
        for (int bank = 0; bank < 2; ++bank)
            if (failures[q] & (1u << bank)) mark(G, q + bank * logical, 3);
    J->fields = fields, J->check_tail = &J->checks;
    if (pool) {
        for (int q = 0; q < requests; ++q) {
            if (chain) chain_take_checks(J, pool, 0, q, nparts, parts, 11, banks);
            else {
                int bad;
                take_checks(J, make_checks(pool, 0, q, nparts, parts, &bad, 11));
                if (bad) mark(G, q, 3);
            }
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

static inline __attribute__((always_inline)) int chain_grant(int64_t *box, int q, int nparts, const int64_t *parts, const char *const *names, unsigned char *pfail,
                 ap_check_pool_t *pool, const uint8_t *banks, ap_chain_slot *bank_slots) {
    const int chain = 1;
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
    uint64_t failed = 0;
    if (pool && nparts > 0) {
        if (chain) {
            chk **tail = &head;
            for (int bank = 0; bank < 2; ++bank) {
                int bad;
                chk *c = make_checks_bank(pool, 1, q, nparts, parts, &bad, 11, banks, bank, box[0]);
                if (bad) failed |= 1u << bank;
                *tail = c;
                while (*tail) tail = &(*tail)->next;
            }
        } else {
            int bad;
            head = make_checks(pool, 1, q, nparts, parts, &bad, 11);
            if (bad) nparts = -3;
        }
    }
    if (chain) bank_slots[q].banks = banks, bank_slots[q].failed = failed;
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
