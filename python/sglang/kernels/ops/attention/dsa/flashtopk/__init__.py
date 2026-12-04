# SPDX-License-Identifier: Apache-2.0
"""FlashTopK prefill indexer top-k adapters for DSA (`Indexer`) and KPool DSA (`IndexerKPool`).

Wraps the external ``flashtopk`` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0), pinned at commit ``a5c9a277262876f236a3c133dc1f738835c2fa62`` until a PyPI
wheel is published.
"""

from .prefill import (
    FlashTopKPrefillConfig,
    configure_flashtopk_prefill,
    flashtopk_fp8_indexer_topk,
    flashtopk_kpool_indexer_topk,
    is_flashtopk_installed,
    is_flashtopk_supported,
)

__all__ = [
    "FlashTopKPrefillConfig",
    "configure_flashtopk_prefill",
    "flashtopk_fp8_indexer_topk",
    "flashtopk_kpool_indexer_topk",
    "is_flashtopk_installed",
    "is_flashtopk_supported",
]
