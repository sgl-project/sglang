"""Expert offload (PagedMoE) for Ascend NPU.

Expert weights stay in pinned host memory and move into a fixed-size device slot table
(resident + staging) per MoE layer through dedicated H2D/D2D streams, with a hierarchical
LRU cache and a pluggable next-layer expert predictor. See
``docs/docs/advanced_features/paged_experts.mdx``.

The NPU method lives in ``npu_method`` and is imported by the MoE layer only when a
model requests paged experts, so the cache/predictor/transfer pieces stay importable
in CPU-only environments.
"""

from sglang.srt.layers.moe.expert_offload.manager import (
    ExpertOffloadManager,
    get_offload_manager,
)

__all__ = [
    "ExpertOffloadManager",
    "get_offload_manager",
]
