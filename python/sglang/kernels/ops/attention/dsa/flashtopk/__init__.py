# SPDX-License-Identifier: Apache-2.0
"""FlashTopK prefill indexer top-k adapters for DSA (`Indexer`) and KPool DSA (`IndexerKPool`).

Wraps the external ``flashtopk`` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0).
"""

from .prefill import (
    FlashTopKPrefillConfig,
    configure_flashtopk_prefill,
    flashtopk_fp8_indexer_topk,
    flashtopk_kpool_indexer_topk,
    is_flashtopk_supported,
)

__all__ = [
    "FlashTopKPrefillConfig",
    "configure_flashtopk_prefill",
    "flashtopk_fp8_indexer_topk",
    "flashtopk_kpool_indexer_topk",
    "is_flashtopk_supported",
]
