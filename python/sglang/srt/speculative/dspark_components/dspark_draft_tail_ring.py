"""A private draft KV pool for a PD decode server running DSpark with an
all-sliding-window MHA draft (``SGLANG_DSPARK_DRAFT_KV_TAIL_RING=1`` on both
roles).

The draft reads only the last ``window_left + 1`` positions, so the decode
server keeps a paged per-request ring (``DFlashDraftKVRing``) instead of one
draft KV row per target KV slot. Unlike the DFLASH ring, the draft loses no
context: the prefill server keeps its per-token draft pool (so a prefix hit
still brings its draft KV back) and sends each request's last window of draft
rows into the decode ring as a ``DRAFT_RING`` state, in place of the request's
whole draft KV.

Both sides derive the window from the transferred length alone, in whole pages:

    floor(seq_len) = max(0, seq_len - (window_left + 1)) rounded down to a page
    prefill pages  = the request's KV pages from floor on   (draft pool pages)
    decode pages   = the request's ring pages 0, 1, ...     (ring positions are
                                                             relative to floor)

so no floor travels on the wire; the decode side records it when it builds its
pages. The first draft step attends ``[seq_len + block - window, seq_len +
block)``, which the transferred pages cover. A last partial page carries rows
past ``seq_len`` that decode writes before it reads them.
"""

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import torch

from sglang.srt.speculative.dflash_draft_ring import (
    DFLASH_MHA_RING_DRAFT_BACKENDS,
    DFlashDraftKVRing,
)


def draft_tail_floor(
    seq_len: int, window_left: int, page_size: int, context_cap: int = 0
) -> int:
    """First position of the draft pages a transfer of ``seq_len`` tokens
    carries, a page boundary. ``context_cap`` > 0 keeps fewer rows (measurement
    only)."""
    keep = window_left + 1
    if context_cap > 0:
        keep = min(keep, context_cap)
    return max(0, seq_len - keep) // page_size * page_size


def draft_kv_tail_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: Optional[str],
    disaggregation_mode: str,
    disaggregation_enable_kv_checksum: bool,
    disaggregation_transfer_backend: str,
    disaggregation_decode_host_receive_threshold: float,
    enable_unified_memory: bool,
    attn_tp_size: int,
    attn_cp_size: int,
    dcp_size: int,
    pp_size: int,
    draft_window_size: Optional[int],
    is_cuda: bool,
) -> Optional[str]:
    """Why the tail ring cannot serve this launch, or None."""
    if disaggregation_mode not in ("prefill", "decode"):
        return "it needs PD disaggregation (the ring holds no prefix on its own)"
    if disaggregation_enable_kv_checksum:
        return (
            "--disaggregation-enable-kv-checksum does not cover the ring's draft "
            "KV (sent as a DRAFT_RING state)"
        )
    if disaggregation_transfer_backend != "mooncake":
        return (
            f"the {disaggregation_transfer_backend} PD transfer backend does not "
            "send the ring"
        )
    if disaggregation_decode_host_receive_threshold < 1:
        return "decode host KV buffering receives only SWA state"
    if enable_unified_memory:
        return "--enable-unified-memory places the draft KV in the target's pool"
    if not is_cuda:
        return "the paged ring is read only on CUDA"
    if draft_backend != "trtllm_mha":
        return f"draft backend {draft_backend!r} is not trtllm_mha"
    if attn_tp_size != 1 or attn_cp_size != 1 or dcp_size != 1 or pp_size != 1:
        return (
            "it needs attention TP 1 and no context or pipeline parallelism "
            "(the ring rows are sent unsliced)"
        )
    if draft_window_size is not None:
        return "--speculative-draft-window-size keeps its own compact draft table"

    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    draft_hf_config = load_draft_hf_config()
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return f"not every draft layer is sliding_attention ({layer_types})"
    if parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return "the draft is MLA"
    assert draft_backend in DFLASH_MHA_RING_DRAFT_BACKENDS
    return None


class DSparkDraftTailRing(DFlashDraftKVRing):
    """The decode server's ring. Its floor is set locally from the transferred
    length; the rows below the floor are never read."""

    sends_floor = False

    def __init__(self, *, context_cap: int = 0, **kwargs):
        super().__init__(**kwargs)
        if not self.paged:
            raise ValueError("The DSpark draft tail ring is a paged (MHA) ring.")
        self.context_cap = int(context_cap)
        # Per slot (floor, first ring row) in int64: a step's rows are one
        # gather and three small ops, with no kernel launch.
        rows = self.min_pos.shape[0]
        device = self.min_pos.device
        self._floor_base = torch.zeros((rows, 2), dtype=torch.int64, device=device)
        self._floor_base[:, 1] = self.sink_rows + self.rows_per_req * torch.arange(
            rows, dtype=torch.int64, device=device
        )
        # The last step's (positions_2d, rows): the draft block and the commit
        # of one step ask for the same window.
        self._step_rows: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def _set_floor(self, req_pool_idx: int, floor: int) -> None:
        self.min_pos[req_pool_idx].fill_(floor)
        self._floor_base[req_pool_idx, 0].fill_(floor)

    def reset_floor(self, req_pool_idx: int, seq_len: int) -> None:
        self._set_floor(req_pool_idx, seq_len)

    def record_floors(self, reqs, prefix_lens, req_generation: torch.Tensor) -> None:
        super().record_floors(reqs, prefix_lens, req_generation)
        self._floor_base[:, 0].copy_(self.min_pos)

    def window_rows(
        self, req_pool_indices: torch.Tensor, positions_2d: torch.Tensor
    ) -> torch.Tensor:
        """Ring rows (int64 ``[bs, width]``) of a step's verify window; equal to
        ``locs`` on the repeated indices. Do not write to the result."""
        cached = self._step_rows
        if cached is not None and cached[0] is positions_2d:
            return cached[1]
        bs = positions_2d.shape[0]
        floor_base = self._floor_base.index_select(0, req_pool_indices[:bs])
        rows = positions_2d.to(torch.int64) - floor_base[:, :1]
        rows.remainder_(self.rows_per_req).add_(floor_base[:, 1:])
        self._step_rows = (positions_2d, rows)
        return rows

    def transfer_rows(self, req_pool_idx: int, seq_len: int) -> np.ndarray:
        """Ring pages of positions ``[floor, seq_len)`` in position order, and
        records ``floor`` for the slot. Idempotent."""
        page = self.sink_rows
        floor = draft_tail_floor(seq_len, self.window_left, page, self.context_cap)
        self._set_floor(req_pool_idx, floor)
        num_pages = -(-(seq_len - floor) // page)
        first = 1 + req_pool_idx * self.pages_per_req
        return np.arange(first, first + num_pages, dtype=np.int32)

    def ring_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """The draft pool's buffers with one item per ring page."""
        return self.pool.get_contiguous_buf_infos()

    def floor_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        return [], [], []


class DSparkDraftTailSender:
    """The prefill server's side: the per-token draft pool, registered with one
    item per page, and a request's last window of pages."""

    paged = True
    sends_floor = False
    sends_target_rows = True

    def __init__(self, *, pool, window_left: int, context_cap: int = 0):
        self.pool = pool
        self.window_left = int(window_left)
        self.context_cap = int(context_cap)

    def ring_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        return self.pool.get_contiguous_buf_infos()

    def floor_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        return [], [], []

    def target_rows(
        self, req_to_token: torch.Tensor, req_pool_idx: int, seq_len: int
    ) -> torch.Tensor:
        """Draft pool pages of positions ``[floor, seq_len)``: the draft KV of a
        token lives at the target's slot id."""
        page = self.pool.page_size
        floor = draft_tail_floor(seq_len, self.window_left, page, self.context_cap)
        return (req_to_token[req_pool_idx, floor:seq_len:page] // page).to(torch.int32)
