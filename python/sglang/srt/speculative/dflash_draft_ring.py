"""A per-request ring of draft KV rows for an all-sliding-window DFLASH draft.

The draft reads only the last ``window_left + 1`` positions, and a position's
draft KV depends on its own target hidden state alone, so each request keeps
``rows_per_req`` rows per DCP rank, the window plus a verify block:

    local row(req, pos) = 1 + req * rows_per_req + (pos // dcp) % rows_per_req
    loc(req, pos)       = local row * dcp + pos % dcp

``loc % dcp`` stays the owner rank, so the draft pool's sharded writers work
unchanged. Row 0 takes the writes no window reads. ``DFlashDraftKVRing.locs``,
``dflash_ring_block_locs`` and ``mla_window_sparse_indices(ring_rows_per_req=)``
compute this layout and change together.

``min_pos`` floors each request's window at its prefix-cache hit, whose draft
KV the ring never had.

An MHA draft reads its keys through a page table, which has no per-request
start. Its ring is paged instead: ``sink_rows = page_size``, ``rows_per_req`` a
whole number of pages, no DCP, and positions taken relative to ``min_pos``, so
the draft attends ``seq_len - min_pos`` keys from page ``j`` at ring page
``1 + req * pages_per_req + j % pages_per_req``.

Under PD disaggregation prefill sends a request's last window of ring rows
(``transfer_rows``, positionally matched like the SWA_RING state) and its
``min_pos`` row; a decode rank keeps the positions it owns. A paged ring sends
its request's whole row block in ring order instead: decode learns the floor
its rows are relative to only from that transfer.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
from sglang.srt.arg_groups.choices import DFLASH_MLA_ONLY_DRAFT_BACKENDS
from sglang.srt.layers.aux_hidden_states import AuxCaptureSelector
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)
from sglang.srt.utils.device import async_h2d, async_h2d_tensor

DFLASH_MHA_RING_DRAFT_BACKENDS = ("trtllm_mha", "fa3", "fa4")


def dflash_dcp_mla_draft_backend() -> str:
    """The draft backend of a DFLASH MLA draft under DCP; on gfx950, triton's
    rank-local MLA window verify."""
    return "triton" if get_platform().is_gfx95 else "cutedsl_mla"


def dflash_draft_reads_rows_by_position(
    draft_backend: Optional[str], dcp_size: int
) -> bool:
    """Whether an MLA draft on ``draft_backend`` reads its ``req_to_token`` rows by
    absolute position, as the MLA-only backends do."""
    return draft_backend in DFLASH_MLA_ONLY_DRAFT_BACKENDS or (
        dcp_size > 1 and draft_backend == dflash_dcp_mla_draft_backend()
    )


def draft_kv_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: Optional[str],
    disaggregation_mode: str = "null",
    disaggregation_transfer_backend: str = "mooncake",
    disaggregation_decode_host_receive_threshold: float = 1.0,
    enable_unified_memory: bool = False,
    dcp_size: int = 1,
    attn_cp_size: int = 1,
    enable_cp_tp_group_sharing: bool = False,
    enable_dp_attention: bool = False,
    draft_window_size: Optional[int] = None,
    is_cuda: bool = True,
) -> Optional[str]:
    """Why a ring cannot serve this draft, or None. Loads the draft config only
    once the launch flags allow a ring."""
    if disaggregation_mode != "null" and disaggregation_transfer_backend not in (
        "mooncake",
        "nixl",
    ):
        return (
            f"the {disaggregation_transfer_backend} PD transfer backend does not "
            "send the ring"
        )
    if disaggregation_decode_host_receive_threshold < 1:
        return "decode host KV buffering receives only SWA state"
    if enable_unified_memory:
        return "--enable-unified-memory places the draft KV in the target's pool"
    if draft_backend in DFLASH_MHA_RING_DRAFT_BACKENDS:
        return _mha_ring_unsupported_reason(
            load_draft_hf_config,
            draft_backend=draft_backend,
            disaggregation_mode=disaggregation_mode,
            dcp_size=dcp_size,
            attn_cp_size=attn_cp_size,
            enable_cp_tp_group_sharing=enable_cp_tp_group_sharing,
            enable_dp_attention=enable_dp_attention,
            draft_window_size=draft_window_size,
            is_cuda=is_cuda,
        )
    if not dflash_draft_reads_rows_by_position(draft_backend, dcp_size):
        return f"draft backend {draft_backend!r} has no window index path"
    if draft_window_size is not None:
        return "--speculative-draft-window-size keeps the compact draft table"

    from sglang.srt.configs.model_config import mla_attention_dcp_size
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    draft_hf_config = load_draft_hf_config()
    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return "the draft is not MLA"
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return f"not every draft layer is sliding_attention ({layer_types})"
    if dcp_size > 1 and (
        mla_attention_dcp_size(draft_hf_config, dcp_size=dcp_size, is_nextn=True)
        != dcp_size
    ):
        return "the draft does not run DCP, so its rows are not DCP-collapsed"
    return None


def _mha_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: str,
    disaggregation_mode: str,
    dcp_size: int,
    attn_cp_size: int,
    enable_cp_tp_group_sharing: bool,
    enable_dp_attention: bool,
    draft_window_size: Optional[int],
    is_cuda: bool,
) -> Optional[str]:
    if not is_cuda:
        return f"draft backend {draft_backend!r} reads a paged ring only on CUDA"
    if dcp_size > 1:
        return "an MHA draft's ring has no context-parallel layout"
    # Under CP-TP group sharing the draft runs plain TP over the CP group
    # (draft_attn_parallel_group), and a PD prefill pairs CP rank r with decode
    # TP rank r, so its ring rows hold the head shard a TP decode's ring holds.
    if attn_cp_size > 1 and not (
        enable_cp_tp_group_sharing and disaggregation_mode == "prefill"
    ):
        return (
            "an MHA draft's ring has no context-parallel layout outside a "
            "CP-TP group-sharing PD prefill"
        )
    if enable_dp_attention:
        return "an MHA draft's ring is not supported with DP attention"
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
        return f"draft backend {draft_backend!r} does not serve an MLA draft"
    return None


def draft_kv_ring_is_paged(draft_hf_config) -> bool:
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    return not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla


def draft_kv_ring_rows_per_req(
    *, window_left: int, block_size: int, dcp_size: int
) -> int:
    """Rows per request per DCP rank: a window plus one verify block, plus one
    row so the block never lands on a key the window still reads."""
    span = window_left + 1 + block_size
    return -(-span // dcp_size) + 1


def draft_kv_ring_paged_rows_per_req(
    *, window_left: int, block_size: int, page_size: int
) -> int:
    """A spare page keeps a mid-page read from aliasing the verify block."""
    span = window_left + 1 + block_size
    return (-(-span // page_size) + 1) * page_size


def draft_kv_ring_rows_per_req_from_config(draft_hf_config) -> int:
    """For this launch's draft, block size and DCP; the draft pool's size and
    the ring's locs both take it from here."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
    )

    window_left = get_dflash_attention_sliding_window_size(draft_hf_config)
    block_size = int(get_spec().speculative_num_draft_tokens)
    if draft_kv_ring_is_paged(draft_hf_config):
        return draft_kv_ring_paged_rows_per_req(
            window_left=window_left,
            block_size=block_size,
            page_size=int(get_schedule().page_size),
        )
    return draft_kv_ring_rows_per_req(
        window_left=window_left,
        block_size=block_size,
        dcp_size=get_parallel().attn_dcp_size,
    )


def draft_kv_ring_pool_rows(
    *, req_to_token_rows: int, rows_per_req: int, page_size: int
) -> int:
    rows = 1 + req_to_token_rows * rows_per_req
    return -(-rows // page_size) * page_size


def draft_kv_ring_pool_rows_from_config(
    draft_hf_config, *, req_to_token_rows: int, page_size: int
) -> int:
    """The target's budget charge and the draft's allocation both size the
    ring pool here."""
    return draft_kv_ring_pool_rows(
        req_to_token_rows=req_to_token_rows,
        rows_per_req=draft_kv_ring_rows_per_req_from_config(draft_hf_config),
        page_size=page_size,
    )


@dataclass(frozen=True)
class DraftKVRingTailPlan:
    """Surviving token spans of one extend batch for a DFLASH draft KV ring.

    Each entry in ``spans`` is a ``(local_start, local_end)`` half-open token
    range inside the packed extend batch corresponding to ``req_batch_indices``,
    ``pos_starts`` and ``kept_lens``. Tokens outside ``spans`` either land on
    sink row 0 or are overwritten by a later chunk of the same request before
    decode can read them.
    """

    spans: Tuple[Tuple[int, int], ...]
    req_batch_indices: Tuple[int, ...]
    pos_starts: Tuple[int, ...]
    kept_lens: Tuple[int, ...]
    total_extend: int
    total_kept: int

    @property
    def is_empty(self) -> bool:
        return self.total_kept == 0

    @property
    def is_full(self) -> bool:
        return self.total_kept == self.total_extend

    @property
    def is_partial(self) -> bool:
        return 0 < self.total_kept < self.total_extend

    def row_selector(self, device: torch.device) -> Optional[AuxCaptureSelector]:
        """Contiguous ``(start, end)`` slice or 1D int64 index tensor for kept rows."""
        if not self.is_partial:
            return None
        if len(self.spans) == 1:
            return self.spans[0]
        indices = torch.cat(
            [torch.arange(start, end, dtype=torch.int64) for start, end in self.spans]
        )
        return async_h2d_tensor(indices, device)


def plan_draft_kv_ring_tail(
    reqs: Sequence[Any],
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    *,
    span: int,
    decoding_reqs: Optional[Sequence[Any]] = None,
) -> DraftKVRingTailPlan:
    """Identify extend tokens that survive in a draft KV ring of width ``span``."""
    decoding_ids = {id(req) for req in decoding_reqs} if decoding_reqs else ()
    spans: List[Tuple[int, int]] = []
    req_batch_indices: List[int] = []
    pos_starts: List[int] = []
    kept_lens: List[int] = []
    offset = 0
    kept = 0
    for batch_idx, (req, prefix_len, extend_len) in enumerate(
        zip(reqs, prefix_lens, extend_lens, strict=True)
    ):
        p = int(prefix_len)
        e = int(extend_len)
        seq_end = p + e
        if id(req) in decoding_ids:
            final_end = seq_end
        else:
            full_ids = getattr(req, "full_untruncated_fill_ids", None)
            final_end = max(seq_end, len(full_ids)) if full_ids is not None else seq_end
        keep_start_pos = max(p, final_end - span)
        if keep_start_pos < seq_end:
            local_start = offset + (keep_start_pos - p)
            local_end = offset + e
            spans.append((local_start, local_end))
            req_batch_indices.append(batch_idx)
            pos_starts.append(keep_start_pos)
            kept_len = local_end - local_start
            kept_lens.append(kept_len)
            kept += kept_len
        offset += e
    return DraftKVRingTailPlan(
        spans=tuple(spans),
        req_batch_indices=tuple(req_batch_indices),
        pos_starts=tuple(pos_starts),
        kept_lens=tuple(kept_lens),
        total_extend=offset,
        total_kept=kept,
    )


class DFlashDraftKVRing:
    def __init__(
        self,
        *,
        rows_per_req: int,
        dcp_size: int,
        req_to_token_rows: int,
        device: torch.device,
        window_left: int,
        dcp_rank: int,
        pool,
        page_size: Optional[int] = None,
    ):
        self.rows_per_req = rows_per_req
        self.dcp_size = dcp_size
        self.window_left = window_left
        self.dcp_rank = dcp_rank
        self.pool = pool
        self.paged = page_size is not None
        self.sink_rows = page_size if self.paged else 1
        if self.paged:
            if dcp_size != 1 or rows_per_req % page_size != 0:
                raise ValueError(
                    f"A paged DFLASH draft KV ring needs DCP 1 and whole pages, got "
                    f"dcp={dcp_size}, rows_per_req={rows_per_req}, page={page_size}."
                )
            self.pages_per_req = rows_per_req // page_size
        # Positions a ring holds without wrapping onto each other.
        self.span = rows_per_req * dcp_size
        # PD writes min_pos rows remotely; Mooncake's NVLink transport only
        # reaches memory from the KV pools' cuMemCreate pool.
        mem_pool = pool.maybe_get_custom_mem_pool()
        with torch.cuda.use_mem_pool(mem_pool) if mem_pool else nullcontext():
            self.min_pos = torch.zeros(
                req_to_token_rows, dtype=torch.int32, device=device
            )
        # The req_generation each slot's floor was recorded at.
        self._floor_generation = torch.full((req_to_token_rows,), -1, dtype=torch.int64)

    def locs(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Ring locs of ``positions``, ``req_pool_indices`` given per row."""
        positions = positions.to(torch.int64)
        if self.paged:
            positions = positions - self.min_pos[req_pool_indices].to(torch.int64)
        local = (
            self.sink_rows
            + req_pool_indices.to(torch.int64) * self.rows_per_req
            + torch.remainder(positions // self.dcp_size, self.rows_per_req)
        )
        return local * self.dcp_size + torch.remainder(positions, self.dcp_size)

    def block_locs(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        """Ring locs of a draft block: ``block_size`` positions per request, in
        one launch (bitwise equal to ``locs`` on the repeated indices)."""
        if self.paged:
            positions = (
                positions.reshape(-1, block_size)
                - self.min_pos[req_pool_indices].to(positions.dtype)[:, None]
            ).reshape(-1)
        locs = dflash_ring_block_locs(
            req_pool_indices,
            positions,
            block_size=block_size,
            rows_per_req=self.rows_per_req,
            dcp_size=self.dcp_size,
        )
        # The kernel's sink is one row.
        return locs + (self.sink_rows - 1) if self.paged else locs

    def warm_block_locs(self, max_bs: int, block_size: int) -> None:
        device = self.min_pos.device
        req_pool_indices = torch.zeros(max_bs, dtype=torch.int64, device=device)
        positions = torch.zeros(max_bs * block_size, dtype=torch.int64, device=device)
        # Precompile every batch size to avoid first-request JIT stalls.
        for bs in range(1, max_bs + 1):
            self.block_locs(
                req_pool_indices[:bs], positions[: bs * block_size], block_size
            )

    def relative_seq_lens(
        self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
    ) -> torch.Tensor:
        rel = seq_lens - self.min_pos[req_pool_indices].to(seq_lens.dtype)
        # A padded row's slot may carry another request's floor.
        return torch.clamp_min(rel, 0)

    def fill_page_table(
        self,
        req_pool_indices: torch.Tensor,
        page_cols: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # page_cols is arange(out.shape[1]) % pages_per_req in int32.
        base = req_pool_indices.to(torch.int32) * self.pages_per_req + 1
        torch.add(page_cols, base[:, None], out=out)

    def extend_locs(
        self,
        *,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        extend_lens: torch.Tensor,
        seq_ends: torch.Tensor,
    ) -> torch.Tensor:
        """Ring locs for one extend's tokens (request-major); a chunk longer than
        the ring keeps only its last ``span`` positions, the rest go to row 0."""
        num_tokens = int(positions.numel())
        req_of_token = torch.repeat_interleave(
            req_pool_indices.to(torch.int64), extend_lens, output_size=num_tokens
        )
        end_of_token = torch.repeat_interleave(
            seq_ends.to(torch.int64), extend_lens, output_size=num_tokens
        )
        locs = self.locs(req_of_token, positions)
        keep = positions.to(torch.int64) >= end_of_token - self.span
        return torch.where(keep, locs, torch.zeros_like(locs))

    def extend_tail_locs(
        self,
        *,
        req_pool_indices: torch.Tensor,
        plan: DraftKVRingTailPlan,
        positions: torch.Tensor,
        kept_lens_gpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Ring locs for only the surviving tail tokens described by ``plan``."""
        device = positions.device
        req_indices = req_pool_indices.to(device=device, dtype=torch.int64)
        if len(plan.req_batch_indices) != int(req_indices.shape[0]):
            batch_idx = async_h2d(
                plan.req_batch_indices, dtype=torch.int64, device=device
            )
            req_indices = req_indices.index_select(0, batch_idx)
        if kept_lens_gpu is None:
            kept_lens_gpu = async_h2d(plan.kept_lens, dtype=torch.int32, device=device)
        req_of_token = torch.repeat_interleave(
            req_indices, kept_lens_gpu, output_size=plan.total_kept
        )
        return self.locs(req_of_token, positions)

    def record_floors(self, reqs, prefix_lens, req_generation: torch.Tensor) -> None:
        """Sets a slot's floor on the first extend after the slot is allocated;
        ``req_generation`` is the req pool's per-slot allocation count."""
        slots = torch.tensor([req.kv.req_pool_idx for req in reqs], dtype=torch.int64)
        generation = req_generation[slots]
        fresh = self._floor_generation[slots] != generation
        if not bool(fresh.any()):
            return
        slots = slots[fresh]
        self._floor_generation[slots] = generation[fresh]
        floors = torch.tensor([int(p) for p in prefix_lens], dtype=torch.int32)[fresh]
        device = self.min_pos.device
        self.min_pos[slots.to(device, non_blocking=True)] = floors.to(
            device, non_blocking=True
        )

    def transfer_rows(self, req_pool_idx: int, seq_len: int) -> np.ndarray:
        """This rank's ring rows of the last window before ``seq_len``, in
        position order; row 0 (the sink) for a position another rank owns. A
        paged ring sends its whole block because decode learns its floor on
        transfer."""
        if self.paged:
            start = self.sink_rows + req_pool_idx * self.rows_per_req
            return np.arange(start, start + self.rows_per_req, dtype=np.int32)
        positions = torch.arange(
            max(0, seq_len - self.window_left - 1), seq_len, dtype=torch.int64
        )
        rows = self.locs(torch.full_like(positions, req_pool_idx), positions)
        rows = rows // self.dcp_size
        rows[positions % self.dcp_size != self.dcp_rank] = 0
        return rows.to(torch.int32).numpy()

    def reset_floor(self, req_pool_idx: int, seq_len: int) -> None:
        """PD decode, only for a request no transfer sends a floor to: prefill's
        remote write must be the floor's only writer."""
        self.min_pos[req_pool_idx].fill_(seq_len)

    def ring_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """The draft pool's buffers with one item per ring row."""
        ptrs, lens, item_lens = self.pool.get_contiguous_buf_infos()
        return ptrs, lens, [n // self.pool.page_size for n in item_lens]

    def floor_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """``min_pos`` with one item per req pool row."""
        return (
            [self.min_pos.data_ptr()],
            [self.min_pos.nbytes],
            [self.min_pos.element_size()],
        )
