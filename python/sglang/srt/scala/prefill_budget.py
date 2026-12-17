# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefill admission budget over the SCALA allocator's page quarantine.

Radix admission counts evictable pages, but a SCALA eviction only quarantines
physical pages until the preceding immutable transfer consumer retires.  The
budget therefore keeps quarantined pages as logical capacity and adds a
physical gate, ``reserve_pages``, that a prefill pass asks before it commits a
candidate.
"""

from __future__ import annotations

from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.prefill_budget import PrefillBudget


class ScalaPrefillGraph:
    """Check the captured runner before committing a request or a chunk."""

    def __init__(self, runner, *, chunk_size: int | None, disable_radix_cache: bool):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        if not isinstance(runner, PrefillCudaGraphRunner):
            raise ValueError("SCALA requires a captured prefill CUDA graph runner.")
        self.runner = runner
        self.chunk_size = chunk_size
        # Otherwise only admission knows the length left after matching and cutting.
        self.whole_prompt = chunk_size is None and disable_radix_cache

    def validate_request(self, req) -> str | None:
        # These features force eager dispatch regardless of the prefix match.
        if req.input_embeds is not None:
            return "SCALA prefill CUDA graphs do not support input_embeds."
        if req.positional_embed_overrides is not None:
            return (
                "SCALA prefill CUDA graphs do not support positional_embed_overrides."
            )
        if req.token_indices_to_pool is not None:
            return "SCALA prefill CUDA graphs do not support token_indices_to_pool."
        if req.bidir_prefix_len >= 0:
            return "SCALA prefill CUDA graphs do not support bidir_prefix_len."
        if self.whole_prompt and len(req.origin_input_ids) > self.runner.max_num_tokens:
            return (
                f"SCALA cannot prefill {len(req.origin_input_ids)} tokens without "
                f"chunking. The largest graph covers {self.runner.max_num_tokens} tokens."
            )
        return None

    def can_replay(self, req, batch_size: int, num_tokens: int) -> bool:
        return self.runner.can_replay_locally(
            batch_size=batch_size,
            num_tokens=num_tokens,
            input_embeds=req.input_embeds,
            replace_embeds=req.positional_embed_overrides,
            prefix_lens=None,
            is_target_verify=False,
            capture_hidden_mode=req.return_hidden_states_mode,
            return_logprob=req.return_logprob,
            has_bidir_blocks=req.bidir_prefix_len >= 0,
        )


class ScalaPrefillBudget(PrefillBudget):
    # Gate state of one prefill pass (the adder builds one budget per pass).
    reserved_tokens = 0
    reclaim_pending = False

    def _available_and_evictable(self):
        return (
            super()._available_and_evictable() + self.allocator.scala_quarantined_size
        )

    def reserve_pages(self, *, prefix_len: int, seq_len: int) -> bool:
        """Reserve immediately allocatable pages for one prefill candidate.

        The first candidate that needs quarantined pages defers this prefill
        unit (``reclaim_pending``); the retirement boundary publishes them.
        Later candidates stop the current batch rather than over-committing it.
        """
        allocator = self.allocator
        # Round with the allocator's page, not the radix page: under DCP the
        # allocator charges page_size x dcp_size for every page a request opens.
        page_size = allocator.page_size
        pages_before = -(-prefix_len // page_size)
        pages_after = -(-seq_len // page_size)
        candidate_tokens = (pages_after - pages_before) * page_size
        required_tokens = self.reserved_tokens + candidate_tokens
        available_tokens = allocator.available_size()
        if available_tokens >= required_tokens:
            self.reserved_tokens = required_tokens
            return True

        # A non-empty candidate list is already safe to launch. Do not evict
        # for another request and then discard the batch's persistent locks.
        if self.reserved_tokens:
            return False

        quarantined_tokens = allocator.scala_quarantined_size
        if available_tokens + quarantined_tokens < required_tokens:
            evict_from_tree_cache(self.tree_cache, required_tokens)
            available_tokens = allocator.available_size()
            quarantined_tokens = allocator.scala_quarantined_size

        if available_tokens < required_tokens <= available_tokens + quarantined_tokens:
            self.reclaim_pending = True
        return False
