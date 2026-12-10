"""DSA prefill indexer top-k: candidate filtering by a sampled threshold, then the top-k of the candidates.

The in-repo kernels, and the same contract on the optional HALOps wheel for the shapes they do not take."""

from .fp4_indexer import is_fp4_indexer_supported
from .fp8_indexer import is_fp8_indexer_supported
from .halops_indexer_topk import (
    halops_fp4_indexer_topk,
    halops_fp8_indexer_topk,
    halops_indexer_topk_candidate_capacity,
    halops_indexer_topk_unsupported_reason,
    halops_indexer_topk_workspace_bytes,
    warmup_halops_indexer_topk,
)
from .indexer_topk import fp4_indexer_topk, fp8_indexer_topk

__all__ = [
    "fp4_indexer_topk",
    "fp8_indexer_topk",
    "halops_fp4_indexer_topk",
    "halops_fp8_indexer_topk",
    "halops_indexer_topk_candidate_capacity",
    "halops_indexer_topk_unsupported_reason",
    "halops_indexer_topk_workspace_bytes",
    "is_fp4_indexer_supported",
    "is_fp8_indexer_supported",
    "warmup_halops_indexer_topk",
]
