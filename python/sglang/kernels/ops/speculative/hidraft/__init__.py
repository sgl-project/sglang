"""Triton kernels for HiDraft (hierarchical target-guided sparse draft attention)."""

from sglang.kernels.ops.speculative.hidraft.attn import (
    hidraft_attend,
    rope_shift,
    rope_tables,
    rope_tables_from_module,
)
from sglang.kernels.ops.speculative.hidraft.keep import (
    keep_prefill_queries,
    keep_verify_queries,
)
from sglang.kernels.ops.speculative.hidraft.mtp_rows import build_sparse_indices
from sglang.kernels.ops.speculative.hidraft.pages import (
    GATHER_PROGRAMS,
    PAGE_SIZE,
    PooledPageCache,
    alloc_host_pool,
    pooled_host_write,
    spill_ring_to_host,
    uva_view,
)
from sglang.kernels.ops.speculative.hidraft.scan import (
    ScanWorkspace,
    page_mass,
    select_pages,
)

__all__ = [
    "GATHER_PROGRAMS",
    "PAGE_SIZE",
    "PooledPageCache",
    "ScanWorkspace",
    "alloc_host_pool",
    "build_sparse_indices",
    "hidraft_attend",
    "keep_prefill_queries",
    "keep_verify_queries",
    "page_mass",
    "pooled_host_write",
    "rope_shift",
    "rope_tables",
    "rope_tables_from_module",
    "select_pages",
    "spill_ring_to_host",
    "uva_view",
]
