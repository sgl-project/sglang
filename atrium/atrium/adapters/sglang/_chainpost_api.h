/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * Selected chain entrypoints; normal submit/grant ABI and allocations remain unchanged. */

void *ap_submit_chain_checks(void *g, int nready, const uint32_t *const *ready, const uint32_t *want, int nbuf,
                const int64_t *bufs, int k, const int64_t *agents, const int64_t *const *lb, const int64_t *nlb,
                int64_t lkind, int64_t ldev, int nparts, const int64_t *parts, const char *const *names, int norder,
                const int *order, int64_t min_par, unsigned char *pfail, unsigned char *ids_read, int64_t *mailbox,
                void *pool, int logical, const uint8_t *banks, ap_chain_slot *bank_slots, const uint8_t *failures, int64_t **trace) {
    return chain_submit(g, nready, ready, want, nbuf, bufs, k, agents, lb, nlb, lkind, ldev, nparts, parts, names, norder,
                  order, min_par, pfail, ids_read, mailbox, (ap_check_pool_t *)pool, trace, logical, banks, bank_slots, failures);
}

int ap_grant_chain_checks(int64_t *box, int q, int nparts, const int64_t *parts, const char *const *names,
                          unsigned char *pfail, void *pool, const uint8_t *banks, ap_chain_slot *bank_slots) {
    return chain_grant(box, q, nparts, parts, names, pfail, (ap_check_pool_t *)pool, banks, bank_slots);
}

void ap_prepare_chain(int64_t *slot, int nparts, int64_t *parts, const char *const *names, unsigned char *pfail,
                       void *pool, int64_t resume, const uint8_t *banks, const int64_t *owned) {
    slot[7] = (int64_t)owned;
    slot[8] = (int64_t)banks;
    ap_prepare(slot, nparts, parts, names, pfail, pool, resume);
}

int ap_grant_prepared_chain(int64_t *box, int q, int64_t *slot, const int64_t *ids, int64_t dev, int64_t n) {
    return ap_grant_prepared(box, q, slot, ids, dev, n);
}
