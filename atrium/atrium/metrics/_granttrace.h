/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef ATRIUM_GRANTTRACE_H
#define ATRIUM_GRANTTRACE_H
#include <stdint.h>
enum { GT_ADMIT, GT_PLAN, GT_HAND, GT_LATE, GT_RETURN, GT_FENCE, GT_EXPIRE,
       GT_SERVICE_RX, GT_SERVICE_TX, GT_SENDER_MONO, GT_SENDER_REAL,
       GT_SERVICE_MONO, GT_SERVICE_REAL, GT_FORWARD, GT_NEED, GT_DONE, GT_FIELDS };
static inline void gt_first(int64_t *row, int field, int64_t value) {
    if (row && value) {
        int64_t zero = 0;
        __atomic_compare_exchange_n(row + field, &zero, value, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}
static inline void gt_fence(int64_t **rows, int n, int64_t end, int64_t wait) {
    if (end) for (int q = 0; q < n; ++q) gt_first(rows[q], GT_FENCE, end - wait);
}
#endif
