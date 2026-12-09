"""A rank-local window ring for a DFLASH sliding-window MLA draft under DCP.

Under ``--dcp-size > 1`` the draft KV pool keeps the target's layout: each rank
holds the draft KV of the positions it owns (``pos % dcp``). A draft whose every
layer attends a short window attends rank-local instead
(``dflash_draft_attends_rank_local``): every rank attends its own heads over the
whole window, with no query all-gather and no LSE combine. Each rank then needs
every position of each request's window. This ring holds them, next to the
pool, in the draft pool's dtype (FP8 stays FP8, bit for bit):

    local row(req, pos) = 1 + req * rows_per_req + pos % rows_per_req

the ``DFlashDraftKVRing`` layout at DCP 1, with ``rows_per_req`` a window plus a
verify block plus one row. Row 0 is the write sink.

Writers, all into the same rows the attention reads:

- the draft block: each round's draft forward writes its block's rows;
- the context append: a verify's committed rows go to the pool (owner rule, as
  without the ring) and to the ring, at the block's ring locs;
- the fill: a request slot's first decode round copies the window before its
  first draft position out of the pool (each rank gathers the window rows it
  owns, one DCP all-gather, every rank writes all of them). A slot counts as
  new once per allocation (``req_generation``): after a prefill, a PD transfer,
  a prefix-cache hit or a retraction alike. A prefill into a held row (a
  streaming session's later turn) keeps the generation, so it marks the slot
  unfilled itself (``mark_unfilled``).

The sharded pool stays the draft KV's source of truth (radix cache, HiCache, PD
transfer), so the server's KV token capacity is the one without the ring, less
the ring's few rows per request slot (charged to the KV budget,
``draft_window_ring_pool_rows``).
"""

import logging
from typing import Callable, Optional, Sequence

import torch

from sglang.kernels.ops.attention.mla_window_indices import (
    mla_window_sparse_indices,
    mla_window_top_k,
)
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_pool_rows,
    draft_kv_ring_rows_per_req,
)

logger = logging.getLogger(__name__)


def draft_window_ring_rows_per_req(*, window_left: int, block_size: int) -> int:
    """Rows per request: every rank holds the whole window plus a verify block."""
    return draft_kv_ring_rows_per_req(
        window_left=window_left, block_size=block_size, dcp_size=1
    )


def draft_window_ring_pool_rows(
    draft_hf_config, *, block_size: int, req_to_token_rows: int, page_size: int
) -> int:
    """The ring's rows; the target's KV budget charge and the worker's
    allocation both size it here."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
    )

    return draft_kv_ring_pool_rows(
        req_to_token_rows=req_to_token_rows,
        rows_per_req=draft_window_ring_rows_per_req(
            window_left=get_dflash_attention_sliding_window_size(draft_hf_config),
            block_size=block_size,
        ),
        page_size=page_size,
    )


class DFlashDraftWindowRing:
    def __init__(
        self,
        *,
        source_pool,
        req_to_token: torch.Tensor,
        req_to_token_rows: int,
        window_left: int,
        block_size: int,
        page_size: int,
        dcp_size: int,
        dcp_rank: int,
        dcp_group,
        device: torch.device,
    ):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        if dcp_size <= 1:
            raise ValueError("A DFLASH draft window ring serves only DCP > 1.")
        if (
            not isinstance(source_pool, MLATokenToKVPool)
            or source_pool.dsa_kv_cache_store_fp8
            or source_pool.dcp_replicated
        ):
            raise ValueError(
                "A DFLASH draft window ring needs a plain DCP-sharded MLA draft pool."
            )
        rows_per_req = draft_window_ring_rows_per_req(
            window_left=window_left, block_size=block_size
        )
        rows = draft_kv_ring_pool_rows(
            req_to_token_rows=req_to_token_rows,
            rows_per_req=rows_per_req,
            page_size=page_size,
        )
        # Rows at raw locs on every rank, no owner rule; same dtype and row
        # layout as the draft pool, so the attention reads it as it would the pool.
        self.pool = MLATokenToKVPool(
            size=rows,
            page_size=page_size,
            dtype=source_pool.dtype,
            kv_lora_rank=source_pool.kv_lora_rank,
            qk_rope_head_dim=source_pool.qk_rope_head_dim,
            layer_num=source_pool.layer_num,
            device=device,
            enable_memory_saver=False,
            start_layer=source_pool.start_layer,
            end_layer=source_pool.end_layer,
            dcp_replicated=True,
        )
        if (
            self.pool.store_dtype != source_pool.store_dtype
            or self.pool.kv_cache_dim != source_pool.kv_cache_dim
        ):
            raise ValueError(
                "DFLASH draft window ring rows differ from the draft pool's: "
                f"{self.pool.store_dtype}/{self.pool.kv_cache_dim} vs "
                f"{source_pool.store_dtype}/{source_pool.kv_cache_dim}."
            )
        # The layout (locs, block locs, window indices) at DCP 1; min_pos stays 0:
        # a fill brings back every position the pool holds.
        self.ring = DFlashDraftKVRing(
            rows_per_req=rows_per_req,
            dcp_size=1,
            req_to_token_rows=req_to_token_rows,
            device=device,
            window_left=window_left,
            dcp_rank=0,
            pool=self.pool,
        )
        self.source_pool = source_pool
        self.req_to_token = req_to_token
        self.window_left = window_left
        self.rows_per_req = rows_per_req
        self.page_size = page_size
        self.dcp_size = dcp_size
        self.dcp_rank = dcp_rank
        self.dcp_group = dcp_group
        self.device = device
        self.top_k = mla_window_top_k(window_left, dcp_size)
        self.row_bytes = int(source_pool.kv_buffer[0][0].nbytes)
        # The req_generation each slot's window was filled at (-1: never).
        self._filled_generation = torch.full(
            (req_to_token_rows,), -1, dtype=torch.int64
        )
        self.num_fills = 0
        self.num_filled_reqs = 0

    @property
    def rows(self) -> int:
        return self.pool.size

    def nbytes(self) -> int:
        return int(self.pool.get_kv_size_bytes())

    def block_locs(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        return self.ring.block_locs(req_pool_indices, positions, block_size)

    def mark_unfilled(self, reqs: Sequence) -> None:
        """A prefill wrote these requests' new draft KV only to the pool: refill
        their windows on their next decode round."""
        if reqs:
            slots = torch.tensor(
                [req.kv.req_pool_idx for req in reqs], dtype=torch.int64
            )
            self._filled_generation[slots] = -1

    def fill_new_requests(
        self,
        reqs: Sequence,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        req_generation: torch.Tensor,
        before_fill: Optional[Callable[[], None]] = None,
    ) -> int:
        """Fills the window of every request whose slot has not been filled since
        its allocation; ``seq_lens`` are the committed lengths (the draft block
        starts there). Every DCP rank must call this with the same batch.
        Returns how many requests it filled."""
        if len(reqs) != int(req_pool_indices.shape[0]):
            raise ValueError(
                f"DFLASH draft window ring: {len(reqs)} requests, "
                f"{int(req_pool_indices.shape[0])} req_pool_indices."
            )
        slots = torch.tensor([req.kv.req_pool_idx for req in reqs], dtype=torch.int64)
        generation = req_generation[slots]
        fresh = self._filled_generation[slots] != generation
        if not bool(fresh.any()):
            return 0
        rows = fresh.nonzero().flatten()
        self._filled_generation[slots[rows]] = generation[rows]
        if before_fill is not None:
            before_fill()
        if int(rows.numel()) == len(reqs):
            sel_req, sel_lens = req_pool_indices, seq_lens
        else:
            index = rows.to(self.device, non_blocking=True)
            sel_req = req_pool_indices.index_select(0, index)
            sel_lens = seq_lens.index_select(0, index)
        self.fill(sel_req, sel_lens)
        self.num_fills += 1
        self.num_filled_reqs += int(rows.numel())
        return int(rows.numel())

    @torch.no_grad()
    def fill(self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor) -> None:
        """Copies positions ``[seq_len - window_left - 1, seq_len)`` of each request
        from the DCP-sharded pool into the ring."""
        if int(req_pool_indices.shape[0]) == 0:
            return
        req = req_pool_indices.to(torch.int64)
        last = seq_lens.to(torch.int64) - 1
        mine = self.gather_owned(req, last)
        gathered = mine.new_empty((self.dcp_size, *mine.shape))
        self.dcp_group.all_gather_into_tensor(gathered.view(-1), mine.view(-1))
        self.scatter_gathered(gathered, req, last)

    def gather_owned(self, req: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """``[layers, n * top_k, row_bytes]`` uint8: this rank's pool rows of the
        window ``[last - window_left, last]`` of each request, in the order the DCP
        draft attention lists them (position ``first + k * dcp``)."""
        n, top_k, row_bytes = int(req.shape[0]), self.top_k, self.row_bytes
        indices, _ = mla_window_sparse_indices(
            req_to_token=self.req_to_token,
            req_pool_indices=req,
            positions=last,
            window_left=self.window_left,
            dcp_size=self.dcp_size,
            dcp_rank=self.dcp_rank,
            page_size=self.page_size,
        )
        # -1 (past this rank's count) reads row 0; its copy lands on the sink.
        src_rows = indices.view(-1).clamp_min(0).to(torch.int64)
        layers = self.source_pool.layer_num
        mine = torch.empty(
            (layers, n * top_k, row_bytes), dtype=torch.uint8, device=req.device
        )
        for i in range(layers):
            src = self.source_pool.kv_buffer[i].view(torch.uint8).view(-1, row_bytes)
            torch.index_select(src, 0, src_rows, out=mine[i])
        return mine

    def scatter_gathered(
        self, gathered: torch.Tensor, req: torch.Tensor, last: torch.Tensor
    ) -> None:
        """Writes every rank's ``gather_owned`` rows (``[dcp, layers, n * top_k,
        row_bytes]``) to their ring rows; rows past a rank's window to the sink."""
        dcp, top_k, row_bytes = self.dcp_size, self.top_k, self.row_bytes
        device = req.device
        lo = (last - self.window_left).clamp_min(0)
        ranks = torch.arange(dcp, device=device, dtype=torch.int64)[:, None]
        first = lo[None, :] + torch.remainder(ranks - lo[None, :], dcp)
        steps = torch.arange(top_k, device=device, dtype=torch.int64) * dcp
        key_pos = first[:, :, None] + steps[None, None, :]
        valid = key_pos <= last[None, :, None]
        dst_rows = (
            1
            + req[None, :, None] * self.rows_per_req
            + torch.remainder(key_pos, self.rows_per_req)
        )
        dst_rows = torch.where(valid, dst_rows, torch.zeros_like(dst_rows)).view(-1)
        for i in range(self.pool.layer_num):
            dst = self.pool.kv_buffer[i].view(torch.uint8).view(-1, row_bytes)
            dst.index_copy_(0, dst_rows, gathered[:, i].reshape(-1, row_bytes))
