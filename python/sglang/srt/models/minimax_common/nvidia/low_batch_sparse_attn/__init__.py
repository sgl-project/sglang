# SPDX-License-Identifier: Apache-2.0
"""Low-batch (1-32 rows) sparse decode attention of MiniMax-M3.1 on SM100, for a
rank of 16 query heads (TP4) or 8 (TP8).

After the stock QKV projection and KV store, two PDL-chained CuTe DSL launches
a layer replace the MSA-v1 decode indexer GEMM, its top-k kernel and the Q8KV4
FMHA: ``index_cute.IndexScores`` scores every history page, and
``attend_cute.SparseAttention`` ranks each row's pages inside its own CTAs,
attends them and writes o_proj's MXFP8 input. ``index_cute.PageList`` runs once
a step ahead of them. The kernels read SGLang's NVFP4 page rows in place.

``layer`` binds them to the MSA-v1 sparse backend. Import is deferred to first
use: the kernel modules pull in ``cutlass`` and compile for the current device.
"""
