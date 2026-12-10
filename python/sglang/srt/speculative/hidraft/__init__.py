"""HiDraft: hierarchical target-guided sparse draft attention for SGLang speculators."""

from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE as HIDRAFT_PAGE_SIZE
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_DEFAULT_BUDGET,
    HIDRAFT_MAX_PICKED_PAGES,
    HIDRAFT_NUM_KEPT_QUERIES,
    HIDRAFT_SUPPORTED_ALGORITHMS,
    HiDraftConfig,
    get_hidraft_config,
    parse_hidraft_config,
)
from sglang.srt.speculative.hidraft.controller import HiDraftController

__all__ = [
    "HIDRAFT_DEFAULT_BUDGET",
    "HIDRAFT_MAX_PICKED_PAGES",
    "HIDRAFT_NUM_KEPT_QUERIES",
    "HIDRAFT_PAGE_SIZE",
    "HIDRAFT_SUPPORTED_ALGORITHMS",
    "HiDraftConfig",
    "HiDraftController",
    "get_hidraft_config",
    "parse_hidraft_config",
]
