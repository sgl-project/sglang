# SPDX-License-Identifier: Apache-2.0
"""FlashTopK prefill indexer top-k adapters for DSA (`Indexer`) and KPool DSA (`IndexerKPool`).

Wraps the external ``flashtopk`` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0), pinned at commit ``a5c9a277262876f236a3c133dc1f738835c2fa62`` until PyPI
wheels are published.
"""

from .prefill import (
    FLASHTOPK_ADAPTIVE_MIN_KEYS,
    FLASHTOPK_ADAPTIVE_MIN_ROWS,
    FLASHTOPK_GIT_COMMIT,
    FLASHTOPK_HEAD_DIM,
    FLASHTOPK_HEADS,
    FLASHTOPK_INSTALL_SPEC,
    FLASHTOPK_MAX_TOPK,
    flashtopk_fp8_indexer_topk,
    flashtopk_kpool_indexer_topk,
    flashtopk_kpool_should_use,
    flashtopk_min_keys,
    flashtopk_prunes,
    flashtopk_should_use,
    is_flashtopk_installed,
    is_flashtopk_supported,
    warmup_flashtopk_prefill,
)

__all__ = [
    "FLASHTOPK_ADAPTIVE_MIN_KEYS",
    "FLASHTOPK_ADAPTIVE_MIN_ROWS",
    "FLASHTOPK_GIT_COMMIT",
    "FLASHTOPK_HEAD_DIM",
    "FLASHTOPK_HEADS",
    "FLASHTOPK_INSTALL_SPEC",
    "FLASHTOPK_MAX_TOPK",
    "flashtopk_fp8_indexer_topk",
    "flashtopk_kpool_indexer_topk",
    "flashtopk_kpool_should_use",
    "flashtopk_min_keys",
    "flashtopk_prunes",
    "flashtopk_should_use",
    "is_flashtopk_installed",
    "is_flashtopk_supported",
    "warmup_flashtopk_prefill",
]
