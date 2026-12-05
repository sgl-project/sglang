"""Model-agnostic target page scorer for HiDraft.

Hooks a single target full-attention ``RadixAttention`` module instance
(auto-discovered as the middle full-attention layer unless overridden) and
joins at the target ``LogitsProcessor``. Runs on a dedicated side stream
overlapped with the remaining target layers inside captured verify CUDA graphs.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

from sglang.kernels.ops.speculative.hidraft.keep import (
    keep_prefill_queries,
    keep_verify_queries,
)
from sglang.kernels.ops.speculative.hidraft.scan import (
    ScanWorkspace,
    page_mass,
    scan_programs,
    scan_rows,
    select_pages,
    symm_reduce_mass,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HIDRAFT_NUM_KEPT_QUERIES,
    HIDRAFT_PAGE_SIZE,
    HiDraftConfig,
)

logger = logging.getLogger(__name__)


def discover_pick_attention(
    target_model: torch.nn.Module,
    pick_layer: int,
    token_to_kv_pool=None,
) -> RadixAttention:
    """Find the target full-attention RadixAttention module to score pages from.

    When ``pick_layer < 0``, automatically selects the middle full-attention
    layer (ignoring sliding-window attention layers where
    ``sliding_window_size > 0``). For MLA models (which expose both ``attn_mha``
    and ``attn_mqa`` per layer), matches the module whose ``(tp_k_head_num, head_dim)``
    matches the KV pool buffer (i.e. ``attn_mqa``).
    """
    all_attn: list[RadixAttention] = [
        m for m in target_model.modules() if isinstance(m, RadixAttention)
    ]
    if not all_attn:
        raise RuntimeError(
            "HiDraft: target model has no RadixAttention modules to score from."
        )

    def _matches_kv_pool(m: RadixAttention) -> bool:
        if token_to_kv_pool is None:
            return True
        try:
            kb = token_to_kv_pool.get_key_buffer(m.layer_id)
        except Exception:
            return False
        return (
            kb is not None
            and kb.ndim == 3
            and int(kb.shape[1]) == int(m.tp_k_head_num)
            and int(kb.shape[2]) == int(m.head_dim)
        )

    kv_matched = [m for m in all_attn if _matches_kv_pool(m)]
    pool_attn = kv_matched if kv_matched else all_attn

    if pick_layer >= 0:
        matches = [m for m in pool_attn if m.layer_id == pick_layer]
        if not matches:
            raise RuntimeError(
                f"HiDraft: no target RadixAttention with layer_id={pick_layer}."
            )
        return matches[0]

    # Prefer full-attention layers (sliding_window_size <= 0); fall back to all if none.
    full_attn = [
        m
        for m in pool_attn
        if getattr(m, "sliding_window_size", -1) <= 0
        and not getattr(m, "is_cross_attention", False)
    ]
    cands = full_attn if full_attn else pool_attn
    # Deduplicate by layer_id while preserving order.
    seen: set[int] = set()
    ordered: list[RadixAttention] = []
    for m in cands:
        if m.layer_id not in seen:
            seen.add(m.layer_id)
            ordered.append(m)
    return ordered[len(ordered) // 2]


class TargetPageScorer:
    """Computes target-guided 64-token page selections overlapped with verify."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        target_model_runner,
        verify_width: int,
        budget: int,
        min_pos: Optional[torch.Tensor] = None,
        is_tree: bool = False,
        on_pick_selected: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
        on_slot_reset: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.tmr = target_model_runner
        self.device = target_model_runner.device
        self.B = int(verify_width)
        self.is_tree = bool(is_tree)
        self.budget = int(budget)
        self.recent = int(cfg.recent)
        self.far = self.budget - self.recent
        self.overlap = bool(cfg.overlap)
        self._on_pick_selected = on_pick_selected
        self._on_slot_reset = on_slot_reset

        if not (HIDRAFT_PAGE_SIZE <= self.recent < self.budget):
            raise ValueError(
                f"HiDraft requires {HIDRAFT_PAGE_SIZE} <= recent ({self.recent}) < budget ({self.budget})"
            )
        if self.far > HIDRAFT_PAGE_SIZE * HIDRAFT_MAX_PICKED_PAGES:
            raise ValueError(
                f"HiDraft far budget {self.far} exceeds max {HIDRAFT_PAGE_SIZE * HIDRAFT_MAX_PICKED_PAGES}"
            )

        self.pick_attn = discover_pick_attention(
            target_model_runner.model,
            cfg.pick_layer,
            token_to_kv_pool=target_model_runner.token_to_kv_pool,
        )
        self.pick_layer = int(self.pick_attn.layer_id)
        self.hq_t = int(self.pick_attn.tp_q_head_num)
        self.kvh_t = int(self.pick_attn.tp_k_head_num)
        self.d_t = int(self.pick_attn.head_dim)
        self.scaling = float(self.pick_attn.scaling)
        self.k_cache = target_model_runner.token_to_kv_pool.get_key_buffer(self.pick_layer)
        self.k_scale = None  # resolved lazily after weight loading

        self.req_to_token = target_model_runner.req_to_token_pool.req_to_token
        self.req_generation = target_model_runner.req_to_token_pool.req_generation
        R, ctx = self.req_to_token.shape
        self.R = int(R)
        self.ctx = int(ctx)
        self.pmax = -(-self.ctx // HIDRAFT_PAGE_SIZE)

        dev = self.device
        i32 = dict(dtype=torch.int32, device=dev)
        bf = dict(dtype=torch.bfloat16, device=dev)

        # Kept target queries ring & verify scratch (fixed shapes -> CUDA-graph safe).
        self.tq = torch.zeros((R, HIDRAFT_NUM_KEPT_QUERIES, self.hq_t, self.d_t), **bf)
        self.qpos = torch.full((R, HIDRAFT_NUM_KEPT_QUERIES), -1, **i32)
        self.qprev = torch.zeros((R, self.B, self.hq_t, self.d_t), **bf)
        self.prev_n = torch.full((R,), -1, **i32)
        self.nk = torch.zeros(R, **i32)
        self.cut_b = torch.zeros(R, **i32)
        self.act = torch.zeros(R, dtype=torch.int8, device=dev)
        self.qbuf = torch.zeros((R * self.B, self.hq_t * self.d_t), **bf)

        # Universal per-slot PageSelection outputs read by every draft adapter.
        self.min_pos = min_pos if min_pos is not None else torch.zeros(R, **i32)
        self.far_n = torch.zeros(R, **i32)
        self.far_tok = torch.zeros(R, **i32)
        self.far_page = torch.full((R, HIDRAFT_MAX_PICKED_PAGES), -1, **i32)
        self.far_slot = torch.full((R, HIDRAFT_MAX_PICKED_PAGES), -1, **i32)
        self.far_size = torch.zeros((R, HIDRAFT_MAX_PICKED_PAGES), **i32)
        self.far_start = torch.zeros((R, HIDRAFT_MAX_PICKED_PAGES), **i32)

        # Pre-allocate ScanWorkspace before any CUDA graph capture for every bs in 1..R.
        rg = scan_rows(HIDRAFT_NUM_KEPT_QUERIES, self.hq_t, self.kvh_t)
        max_parts = max(
            b * self.kvh_t * scan_programs(b, self.kvh_t, self.pmax, rg, dev)
            for b in range(1, R + 1)
        )
        self.scan_ws = ScanWorkspace(R, self.kvh_t, rg, self.pmax, max_parts, dev)

        # TP mass reduction: prefer symmetric memory (no NCCL contention with target layers);
        # fall back cleanly to TP process group all_reduce if symm is unavailable.
        par = get_parallel()
        self.tp = int(par.tp_size)
        self.tp_rank = int(par.tp_rank)
        self._tp_group = par.tp_group.device_group if self.tp > 1 else None
        self._use_symm = False
        self.symm = None
        self.peer_mass: list[torch.Tensor] = []
        self.mass_sum: Optional[torch.Tensor] = None

        if self.tp > 1:
            try:
                import torch.distributed._symmetric_memory as symm

                self.mass = symm.empty((R, self.pmax), dtype=torch.float32, device=dev)
                self.mass.zero_()
                self.symm = symm.rendezvous(self.mass, self._tp_group.group_name)
                self.peer_mass = [
                    self.symm.get_buffer(p, (R, self.pmax), torch.float32)
                    for p in range(self.tp)
                    if p != self.tp_rank
                ]
                self._peer_mass_ptrs = torch.tensor(
                    [p.data_ptr() for p in self.peer_mass], dtype=torch.int64, device=dev
                )
                self.mass_sum = torch.zeros((R, self.pmax), dtype=torch.float32, device=dev)
                self._use_symm = True
            except Exception as e:
                logger.warning(
                    "HiDraft: symmetric memory unavailable for TP=%d (%s); "
                    "falling back to TP all_reduce (disabling side-stream overlap for TP safety).",
                    self.tp,
                    e,
                )
                self.mass = torch.zeros((R, self.pmax), dtype=torch.float32, device=dev)
                self.overlap = False
        else:
            self.mass = torch.zeros((R, self.pmax), dtype=torch.float32, device=dev)

        self.side = torch.cuda.Stream(device=dev)
        self.ev_pick = torch.cuda.Event()
        self.ev_done = torch.cuda.Event()
        self.pending = None
        self._target_prefill_fb = None
        self.generation = [-1] * R
        self.counts = torch.zeros(4, dtype=torch.int64, device=dev)

        logger.info(
            "HiDraft TargetPageScorer: pick_layer=%d (%d/%d heads x %d), "
            "budget=%d (far=%d + recent=%d), verify_width=%d, overlap=%s, tp=%d (symm=%s)",
            self.pick_layer,
            self.hq_t,
            self.kvh_t,
            self.d_t,
            self.budget,
            self.far,
            self.recent,
            self.B,
            self.overlap,
            self.tp,
            self._use_symm,
        )

    def _unpack_heads(self, q: torch.Tensor) -> torch.Tensor:
        """Return ``[T, hq_t, d_t]``, unpadding power-of-two GQA head groups (e.g. Inkling2)."""
        t = q.shape[0]
        qh = q.reshape(t, -1, self.d_t)
        h = qh.shape[1]
        if h == self.hq_t:
            return qh
        group = self.hq_t // self.kvh_t
        pg = h // self.kvh_t
        assert h == pg * self.kvh_t and pg >= group, (h, self.hq_t, self.kvh_t)
        return qh.view(t, self.kvh_t, pg, self.d_t)[:, :, :group].reshape(t, self.hq_t, self.d_t)

    def _resolve_k_scale(self) -> None:
        if self.k_scale is None:
            ks = getattr(self.pick_attn, "k_scale", None)
            self.k_scale = ks if ks is not None else 1.0

    def reset_slot(self, r: int) -> None:
        self.far_n[r] = 0
        self.far_tok[r] = 0
        self.qpos[r] = -1
        self.prev_n[r] = -1
        if self._on_slot_reset is not None:
            self._on_slot_reset(r)

    def sync_generations(self, req_pool_indices: list[int]) -> list[int]:
        """Reset any slot whose req_generation changed; returns newly reset slots."""
        reset_slots = []
        for r in req_pool_indices:
            g = int(self.req_generation[r])
            if self.generation[r] != g:
                self.generation[r] = g
                self.reset_slot(r)
                reset_slots.append(r)
        return reset_slots

    def _run_pick(
        self,
        rpi: torch.Tensor,
        n_keys: torch.Tensor,
        cut: torch.Tensor,
        active: torch.Tensor,
        bs: int,
    ) -> None:
        self._resolve_k_scale()
        mass = page_mass(
            self.tq,
            self.qpos,
            rpi,
            n_keys,
            cut,
            self.req_to_token,
            self.k_cache,
            self.scaling,
            self.k_scale,
            out=self.mass[:bs],
            ws=self.scan_ws,
        )
        if self.tp > 1:
            if self._use_symm:
                self.symm.barrier(channel=0)
                mass = symm_reduce_mass(
                    mass, self._peer_mass_ptrs, cut, self.mass_sum[:bs]
                )
                self.symm.barrier(channel=1)
            else:
                torch.distributed.all_reduce(mass, group=self._tp_group)
        select_pages(
            mass,
            cut,
            self.min_pos,
            rpi,
            active,
            self.far_n,
            self.far_tok,
            self.far_page,
            self.far_size,
            self.far_start,
            far=self.far,
        )
        if self._on_pick_selected is not None:
            self._on_pick_selected(rpi, active)

    # ---- target lifecycle hooks ------------------------------------------------------------------

    def on_target_forward_start(self, fb) -> None:
        fm = fb.forward_mode
        if not fm.is_extend() or fm.is_target_verify():
            return
        self._target_prefill_fb = fb
        if not torch.cuda.is_current_stream_capturing():
            self.sync_generations(fb.req_pool_indices.tolist())

    def on_target_attention(self, attn: RadixAttention, q: torch.Tensor, fb) -> None:
        if attn is not self.pick_attn:
            return
        fm = fb.forward_mode
        if fm.is_target_verify():
            self._verify_pick(q, fb)
        elif fm.is_extend():
            self._capture_prefill_queries(q, fb)

    def _capture_prefill_queries(self, q: torch.Tensor, fb) -> None:
        if fb.extend_seq_lens is None or fb.extend_prefix_lens is None or fb.extend_start_loc is None:
            return
        if q.numel() == 0 or q.shape[-1] not in (self.d_t, self.hq_t * self.d_t):
            return
        qv = self._unpack_heads(q)
        keep_prefill_queries(
            qv,
            self.tq,
            self.qpos,
            fb.req_pool_indices,
            fb.extend_start_loc,
            fb.extend_seq_lens,
            fb.extend_prefix_lens,
        )

    def _verify_pick(self, q: torch.Tensor, fb) -> None:
        self._resolve_k_scale()
        cur = torch.cuda.current_stream()
        if not self.overlap:
            self.pending = ("late", q, fb)
            return
        self._launch_verify_pick(self.side, cur, q, fb)

    def _launch_verify_pick(self, stream, cur, q: torch.Tensor, fb) -> None:
        rows = q.shape[0]
        bs = int(fb.batch_size)
        if bs == 0 or rows == 0 or rows % bs != 0:
            return
        B = rows // bs
        if B != self.B:
            # Ragged verify or unexpected verify width: skip overlap safely.
            return
        qv = self._unpack_heads(q)
        pos = fb.positions
        if pos.dim() == 2:
            pos = pos[0]
        rpi = fb.req_pool_indices
        qb = self.qbuf[:rows].view(bs, B, self.hq_t, self.d_t)
        qb.copy_(qv.view(bs, B, self.hq_t, self.d_t))
        if stream is not cur:
            self.ev_pick.record(cur)
            stream.wait_event(self.ev_pick)
        with torch.cuda.stream(stream):
            nk, cut, act = self.nk[:bs], self.cut_b[:bs], self.act[:bs]
            keep_verify_queries(
                qb,
                self.qprev,
                self.tq,
                self.qpos,
                self.prev_n,
                rpi,
                pos,
                nk,
                cut,
                act,
                budget=self.budget,
                recent=self.recent,
                is_tree=self.is_tree,
            )
            self._run_pick(rpi, nk, cut, act, bs)
        if stream is not cur:
            self.ev_done.record(stream)
            self.pending = "join"

    def on_target_forward_end(self, logits_metadata, *, run_prefill_pick: bool = True) -> None:
        fm = logits_metadata.forward_mode
        if fm.is_target_verify():
            p, self.pending = self.pending, None
            cur = torch.cuda.current_stream()
            if p == "join":
                cur.wait_event(self.ev_done)
            elif p is not None and p[0] == "late":
                self._launch_verify_pick(cur, cur, p[1], p[2])
            return
        fb, self._target_prefill_fb = self._target_prefill_fb, None
        if fb is not None and run_prefill_pick:
            self.prefill_pick(fb.req_pool_indices, fb.seq_lens)

    def prefill_pick(self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor) -> None:
        """Run initial page selection after prefill (only active for seq_len > budget)."""
        bs = int(req_pool_indices.shape[0])
        if bs == 0:
            return
        seq = seq_lens.to(torch.int32)
        active = seq > self.budget
        cut = torch.where(active, seq - self.recent, torch.zeros_like(seq))
        self._run_pick(req_pool_indices, seq, cut, active, bs)

    def stats(self) -> dict:
        c = self.counts.tolist()
        return {
            "pick_layer": self.pick_layer,
            "budget": self.budget,
            "recent": self.recent,
            "overlap": self.overlap,
            "picks_active": c[0],
            "pick_rounds": c[1],
        }
