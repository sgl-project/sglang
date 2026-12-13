"""CUDA graphs of the DFLASH selector's sampled accept.

The eager accept scatters the selector's sparse q into a dense buffer, runs
``accept_sampling`` and clears the scatter again: a few dozen small launches a
step. ``SelectorAcceptGraphs`` captures that region at load, one graph per batch
size up to ``SELECTOR_ACCEPT_GRAPH_MAX_BS``, for the one sampling configuration
``--preferred-sampling-params`` implies, and replays it. A replay runs the
kernels the eager call runs, in the same order,
on copies of the same inputs, so it returns the same bits; the two ``torch.rand``
draws come from the default CUDA generator, whose graph-safe philox offsets make
a replay draw what the eager call draws at the same generator state and advance
it by the same amount. Every other batch, and every batch a graph does not
match, takes the eager path.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dspark.dspark_accept import accept_sampling
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    _DFLASH_CHAIN_VERIFY_BUFFERS,
    _get_or_create_chain_verify_buffers,
)

logger = logging.getLogger(__name__)

# The accept step is a latency bottleneck only at small batches, so larger ones
# run eagerly; the static logits input grows linearly with this and takes KV room.
SELECTOR_ACCEPT_GRAPH_MAX_BS = 8


def selector_sampling_accept(
    *,
    draft_probs: torch.Tensor,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info,
    draft_input,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The accept both paths run. draft_probs is all zeros on entry and on exit."""
    block = int(candidates.shape[1])
    try:
        draft_probs.scatter_(-1, candidate_ids, q_rows.float())
        num_correct_drafts, bonus_tokens, cap_trim_lens = accept_sampling(
            candidates=candidates,
            target_logits=next_token_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=block - 1,
            verify_num_draft_tokens=block,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )
    finally:
        # Here, not before the next write: candidate_ids may be a view of a
        # buffer the next draft step overwrites. In finally because the next
        # call scatters different ids and reads q across the whole vocabulary.
        draft_probs.scatter_(-1, candidate_ids, 0.0)
    return (
        num_correct_drafts.to(torch.int32),
        bonus_tokens.to(torch.int64),
        cap_trim_lens,
    )


def resolve_capture_top_k(
    *, preferred_sampling_params: Optional[Any], vocab_size: int
) -> tuple[Optional[int], Optional[str]]:
    """The top_k the graphs are captured for (None: no truncation), or a reason
    to capture none. Only the server's preferred sampling settings are known
    at load; a batch that asks for anything else runs eagerly."""
    params = preferred_sampling_params or {}
    top_k = params.get("top_k")
    top_k = -1 if top_k is None else int(top_k)
    if params.get("temperature") == 0 or top_k == 1:
        return None, "the preferred sampling is greedy"
    if float(params.get("top_p", 1.0)) < 1.0:
        return None, "the preferred sampling truncates with top-p"
    if float(params.get("min_p", 0.0)) > 0.0:
        return None, "the preferred sampling truncates with min-p"
    if params.get("sampling_seed") is not None:
        return None, "the preferred sampling is seeded"
    if top_k == -1 or top_k >= vocab_size:
        return None, None
    if top_k < 1:
        return None, f"unsupported preferred top_k {top_k}"
    return top_k, None


class _Graph:
    __slots__ = ("graph", "outputs")

    def __init__(self, graph, outputs):
        self.graph = graph
        self.outputs = outputs


class SelectorAcceptGraphs:
    """The selector accept graphs for batch sizes 1..max_bs. Static inputs are
    prefixes of one buffer per input, so every graph reads the same addresses;
    graphs share one memory pool and replay one at a time on the caller's stream."""

    def __init__(
        self,
        *,
        top_k: Optional[int],
        max_bs: int,
        block_size: int,
        vocab_size: int,
        selector_top_k: int,
        device: torch.device,
        draft_probs: torch.Tensor,
        logits: torch.Tensor,
        batched_small_copy: bool,
        log_eager_reasons: bool,
    ):
        gamma = block_size - 1
        assert draft_probs.shape[0] >= max_bs and draft_probs.shape[1:] == (
            gamma,
            vocab_size,
        )
        assert logits.shape == (max_bs * block_size, vocab_size)
        assert logits.dtype == torch.float32 and logits.is_contiguous()
        self.top_k = top_k
        self.max_bs = max_bs
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.selector_top_k = selector_top_k
        self._batched_small_copy = batched_small_copy
        self._log_eager_reasons = log_eager_reasons
        self._logged_reasons: set[str] = set()
        # The graph holds addresses, not references: keep the buffers it reads.
        self._draft_probs = draft_probs
        self._logits = logits
        self._candidates = torch.zeros(
            (max_bs, block_size), dtype=torch.int64, device=device
        )
        q_shape = (max_bs, gamma, selector_top_k)
        self._candidate_ids = torch.zeros(q_shape, dtype=torch.int64, device=device)
        self._q_rows = torch.zeros(q_shape, dtype=torch.float32, device=device)
        self._temperatures = torch.ones((max_bs, 1), dtype=torch.float32, device=device)
        self._top_ks = torch.full(
            (max_bs,), top_k or 1, dtype=torch.int32, device=device
        )
        # The chain-verify cache is keyed on the resolved device index; a bare
        # "cuda" device has none, so take it from a tensor.
        self._chain_key = (logits.device.index, block_size)
        self._chain_buffers: Optional[dict] = None
        self._graphs: dict[int, _Graph] = {}

    @property
    def captured_batch_sizes(self) -> list[int]:
        return sorted(self._graphs)

    def capture(self) -> None:
        """Capture every batch size, largest first, on a side stream."""
        _get_or_create_chain_verify_buffers(
            bs=self.max_bs,
            draft_token_num=self.block_size,
            device=self._logits.device,
        )
        self._chain_buffers = _DFLASH_CHAIN_VERIFY_BUFFERS[self._chain_key]
        device = self._logits.device
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        # The warm-up draws must not shift the serving draws.
        rng_state = torch.cuda.get_rng_state(device)
        try:
            for bs in range(self.max_bs, 0, -1):
                stream.wait_stream(current)
                # Warm-up on the capture stream: per-stream scratch and compiles
                # land outside the graph.
                with torch.cuda.stream(stream):
                    self._run(bs)
                current.wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, pool=pool, stream=stream, capture_error_mode="thread_local"
                ):
                    outputs = self._run(bs)
                current.wait_stream(stream)
                accept_token_num = self._chain_buffers["accept_token_num"]
                if outputs[0].data_ptr() != accept_token_num.data_ptr():
                    raise RuntimeError(
                        "the captured accept length is not the chain-verify buffer"
                    )
                self._graphs[bs] = _Graph(graph, outputs)
        finally:
            torch.cuda.set_rng_state(rng_state, device)

    def replay(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        cutoff_verify_lens: Optional[torch.Tensor],
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The accept outputs, or None when the batch must run eagerly."""
        reason = self._eager_reason(
            candidates=candidates,
            next_token_logits=next_token_logits,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            sampling_info=sampling_info,
            draft_input=draft_input,
            cutoff_verify_lens=cutoff_verify_lens,
        )
        if reason is not None:
            if self._log_eager_reasons and reason not in self._logged_reasons:
                self._logged_reasons.add(reason)
                logger.info("DFLASH selector accept runs eagerly: %s", reason)
            return None
        bs = int(candidates.shape[0])
        self._stage(
            bs=bs,
            candidates=candidates,
            next_token_logits=next_token_logits,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            sampling_info=sampling_info,
        )
        entry = self._graphs[bs]
        entry.graph.replay()
        accept_len, bonus_tokens, cap_trim_lens = entry.outputs
        # The pool is shared by every batch size; return copies like the eager call.
        outputs = [torch.empty_like(bonus_tokens), torch.empty_like(cap_trim_lens)]
        self._copy(outputs, [bonus_tokens, cap_trim_lens])
        return accept_len, outputs[0], outputs[1]

    def _eager_reason(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        cutoff_verify_lens: Optional[torch.Tensor],
    ) -> Optional[str]:
        bs = int(candidates.shape[0])
        facts = sampling_info.facts
        if cutoff_verify_lens is not None:
            return "ragged verify"
        if bs > self.max_bs:
            return "batch size above the captured maximum"
        if bs not in self._graphs:
            return "batch size without a captured graph"
        if facts.need_top_p or facts.need_min_p:
            return "top-p or min-p sampling"
        if sampling_info.sampling_seeds is not None:
            return "seeded sampling"
        if facts.need_top_k != (self.top_k is not None):
            return "top-k use differs from the captured sampling"
        if self.top_k is not None and (
            draft_input.max_top_k != self.top_k
            or draft_input.uniform_top_k_value != self.top_k
        ):
            return "top_k differs from the captured sampling"
        q_shape = (bs, self.block_size - 1, self.selector_top_k)
        if (
            candidates.shape != (bs, self.block_size)
            or candidates.dtype != self._candidates.dtype
            or next_token_logits.shape != (bs * self.block_size, self.vocab_size)
            or next_token_logits.dtype != self._logits.dtype
            or candidate_ids.shape != q_shape
            or candidate_ids.dtype != self._candidate_ids.dtype
            or q_rows.shape != q_shape
            or q_rows.dtype != self._q_rows.dtype
            or sampling_info.temperatures.shape != (bs, 1)
            or sampling_info.temperatures.dtype != self._temperatures.dtype
            or (
                self.top_k is not None
                and (
                    sampling_info.top_ks.shape != (bs,)
                    or sampling_info.top_ks.dtype != self._top_ks.dtype
                )
            )
        ):
            return "input shapes or dtypes differ from the captured ones"
        if _DFLASH_CHAIN_VERIFY_BUFFERS.get(self._chain_key) is not self._chain_buffers:
            return "the chain-verify buffers were regrown"
        if candidates.is_cuda and torch.cuda.is_current_stream_capturing():
            return "the stream is capturing"
        return None

    def _run(self, bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self._logits.device
        sampling_info = SamplingBatchInfo(
            vocab_size=self.vocab_size,
            device=device,
            temperatures=self._temperatures[:bs],
            top_ks=self._top_ks[:bs] if self.top_k is not None else None,
            facts=SamplingFacts(need_top_k=self.top_k is not None),
        )
        draft_input = DFlashDraftInputV2.create_idle_input(device)
        if self.top_k is not None:
            draft_input.max_top_k = self.top_k
            draft_input.uniform_top_k_value = self.top_k
        return selector_sampling_accept(
            draft_probs=self._draft_probs[:bs],
            candidates=self._candidates[:bs],
            next_token_logits=self._logits[: bs * self.block_size],
            candidate_ids=self._candidate_ids[:bs],
            q_rows=self._q_rows[:bs],
            sampling_info=sampling_info,
            draft_input=draft_input,
            cutoff_verify_lens=None,
            block_verification=False,
        )

    def _stage(
        self,
        *,
        bs: int,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
    ) -> None:
        dsts = [
            self._candidates[:bs],
            self._candidate_ids[:bs].view(-1, self.selector_top_k),
            self._q_rows[:bs].view(-1, self.selector_top_k),
            self._temperatures[:bs].view(-1),
        ]
        srcs = [
            candidates,
            candidate_ids.reshape(-1, self.selector_top_k),
            q_rows.reshape(-1, self.selector_top_k),
            sampling_info.temperatures.reshape(-1),
        ]
        if self.top_k is not None:
            dsts.append(self._top_ks[:bs])
            srcs.append(sampling_info.top_ks)
        self._copy(dsts, srcs)
        self._logits[: bs * self.block_size].copy_(next_token_logits)

    def _copy(self, dsts: list, srcs: list) -> None:
        if self._batched_small_copy and try_small_copy(dsts, srcs):
            return
        for dst, src in zip(dsts, srcs):
            dst.copy_(src)
