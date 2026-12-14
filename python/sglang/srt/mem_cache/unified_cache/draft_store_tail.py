"""Draft KV in the external store: only the last window of each prompt.

An all-sliding-window draft reads the last ``window`` positions and nothing
else. For a prompt of ``L`` tokens the draft KV of a page is needed only from
page ``max(0, L - window) // page`` on, so the store keeps a page's draft
object only when some prompt had the page in its tail:

- write: a request's inserted pages get a draft object from its tail on;
- hit:   a store hit needs the draft objects of the tail pages below the hit
         only, and is cut back to the first one that is missing;
- read:  draft objects are read for the tail pages only.

A page read without its draft object sits in the device cache with draft rows
that hold no data. ``missing`` remembers those KV pages until a request inserts
a page it computed into the same slots, and a request whose tail covers one has
its device prefix capped there.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


class DraftStoreTail:
    def __init__(self, window_tokens: int, page_size: int):
        if window_tokens <= 0:
            raise ValueError("draft_tail_tokens must be positive.")
        self.window = int(window_tokens)
        self.page = int(page_size)
        # KV page rows (slot // page) whose draft rows were not read.
        self.missing: set[int] = set()
        self.stats: Counter = Counter()

    def first_page(self, prompt_len: int) -> int:
        """First page whose draft KV a prompt of ``prompt_len`` tokens needs."""
        return max(0, int(prompt_len) - self.window) // self.page

    def tail_from(self, prompt_len: Optional[int], first_token: int, pages: int) -> int:
        """Index, in a span of ``pages`` pages starting at ``first_token``, of
        the first page that needs draft KV. Without a prompt length every page
        does."""
        if prompt_len is None:
            return 0
        return min(
            pages, max(0, self.first_page(prompt_len) - first_token // self.page)
        )

    def mark_loaded(self, kv_pages: Iterable[int], tail_from: int) -> None:
        kv_pages = list(kv_pages)
        self.missing.update(kv_pages[:tail_from])
        self.missing.difference_update(kv_pages[tail_from:])
        self.stats["loaded_pages"] += len(kv_pages)
        self.stats["loaded_draft_pages"] += len(kv_pages) - min(
            tail_from, len(kv_pages)
        )

    def mark_computed(self, kv_pages: Iterable[int]) -> None:
        self.missing.difference_update(kv_pages)

    def first_missing(self, kv_pages: Iterable[int]) -> Optional[int]:
        """Index of the first page of ``kv_pages`` without draft rows."""
        if not self.missing:
            return None
        for index, kv_page in enumerate(kv_pages):
            if kv_page in self.missing:
                return index
        return None


def draft_sliding_window(model_path: Optional[str]) -> Optional[int]:
    """The draft model's sliding window in tokens, when its config says so."""
    if not model_path:
        return None
    try:
        with open(os.path.join(model_path, "config.json")) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    for scope in (config.get("text_config") or {}, config):
        window = scope.get("sliding_window")
        if isinstance(window, int) and window > 0:
            return window
    return None


def check_draft_tail_tokens(draft_tail_tokens: int) -> Optional[int]:
    """Reject a tail shorter than the configured draft model's sliding window,
    which would drop draft KV the draft still reads. Returns the window, or
    None (with a warning) when the draft's config does not give one."""
    from sglang.srt.runtime_context import get_spec

    window = draft_sliding_window(get_spec().speculative_draft_model_path)
    if window is None:
        logger.warning(
            "draft_tail_tokens=%d is not checked against the draft model: no "
            "sliding window found in its config.",
            draft_tail_tokens,
        )
    elif draft_tail_tokens < window:
        raise ValueError(
            f"draft_tail_tokens={draft_tail_tokens} is below the draft "
            f"model's sliding window of {window} tokens."
        )
    return window
