"""Optional device LRU for the final LM-head input of exact, one-token requests."""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


def _eligible(req: Req) -> bool:
    # The fast path runs only the head and greedy argmax. Every request needing
    # other sampling stages or auxiliary outputs stays on the regular path.
    p = req.sampling_params
    return (
        p.max_new_tokens == 1
        and p.top_k == 1
        and p.n == 1
        and not p.min_new_tokens
        and not p.frequency_penalty
        and not p.presence_penalty
        and p.repetition_penalty == 1
        and not p.logit_bias
        and not p.custom_params
        and p.watermark is None
        and not (p.json_schema or p.regex or p.ebnf or p.structural_tag)
        and not req.return_logprob
        and not req.return_hidden_states
        and not req.return_pooled_hidden_states
        and not req.return_routed_experts
        and not req.return_indexer_topk
        and not req.return_sampling_mask
        and not req.return_flat_raw_top_logprobs
        and req.custom_logit_processor is None
        and req.grammar is None
        and req.grammar_key is None
        and req.beam_group is None
        and req.lora_id is None
        and req.session is None
        and req.session_id is None
        and not req.inherits_session_context
        and not req.shares_history
        and not req.defer_output
        and req.kv_hints is None
        and not req.skip_radix_cache_insert
        and req.resumable_by_rebootstrap
        and req.token_type_ids is None
        and req.multi_item_delimiter_indices is None
        and req.token_indices_to_pool is None
        and req.decision_layout is None
        and req.dllm_config is None
        and req.discard_output_reason is None
        and req.to_finish is None
        and not req.finished()
        and not req.output_ids
        and len(req.origin_input_ids) > 0
    )


def _key(req: Req):
    ids = req.origin_input_ids
    if not isinstance(ids, array) or ids.typecode != "q":
        ids = array("q", ids)
    return (req.cache_salt, req.extra_key, len(ids), hashlib.sha256(ids).digest())


class FinalHiddenCache:
    """One scheduler, one device and one weight epoch. No pointers into KV."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Final hidden cache capacity must be positive")
        self.capacity = capacity
        self._rows: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._rows.clear()

    def remember(self, batch: ScheduleBatch, rows: torch.Tensor | None) -> None:
        if rows is None or rows.ndim != 2 or rows.shape[0] != len(batch.reqs):
            return
        for i, req in enumerate(batch.reqs):
            # Preserve the original batch indices even for ineligible siblings.
            if req is batch.chunked_req or not _eligible(req):
                continue
            if req.extend_end != len(req.origin_input_ids):
                continue
            key = _key(req)
            if key in self._rows:
                self._rows.move_to_end(key)
                continue
            if len(self._rows) == self.capacity:
                self._rows.popitem(last=False)
            # Do not retain the batch's storage or alias a reusable graph buffer.
            self._rows[key] = rows[i : i + 1].detach().clone()

    def lookup(self, req: Req) -> torch.Tensor | None:
        if not _eligible(req):
            return None
        key = _key(req)
        row = self._rows.get(key)
        if row is None:
            self.misses += 1
            return None
        self._rows.move_to_end(key)
        self.hits += 1
        return row
