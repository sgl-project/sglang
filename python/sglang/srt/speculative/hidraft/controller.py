"""Unified HiDraft controller binding target scoring, draft page tier, and draft attention.

Works uniformly across SGLang speculative workers without per-model patches:
  - DFlash / DFlash2 (``attach_dflash``): paged ring + dynamic pooled host tier
    (or resident GPU pool when no ring is enabled), non-causal block attention.
  - DSpark (``attach_dspark``): non-causal block attention over resident/tiered
    draft KV.
  - EAGLE / EAGLE3 / MultiLayerEagle / Standalone / QSA MTP (``attach_eagle``):
    - MHA/GQA drafters: causal extend + decode attention via ``hidraft_attend``,
      with prefill last-row re-read.
    - Sparse-index drafters (e.g. Qwen4-Exp QSA MTP): converts target-selected
      pages directly into ``topk_indices`` via ``build_sparse_indices``, leaving
      the native sparse attention kernel untouched.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.speculative.hidraft.attn import (
    hidraft_attend,
    rope_tables_from_module,
)
from sglang.kernels.ops.speculative.hidraft.mtp_rows import build_sparse_indices
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HIDRAFT_PAGE_SIZE,
    HiDraftConfig,
    parse_hidraft_config,
)
from sglang.srt.speculative.hidraft.scorer import TargetPageScorer
from sglang.srt.speculative.hidraft.tier import DraftPageTier

logger = logging.getLogger(__name__)


def _discover_draft_attn_pairs(
    draft_model: torch.nn.Module,
) -> list[tuple[torch.nn.Module, RadixAttention]]:
    """Find ``(parent_attn_module, RadixAttention)`` pairs in layer order."""
    pairs: list[tuple[torch.nn.Module, RadixAttention]] = []
    seen: set[int] = set()
    for mod in draft_model.modules():
        attn = getattr(mod, "attn", None)
        if isinstance(attn, RadixAttention) and id(attn) not in seen:
            seen.add(id(attn))
            pairs.append((mod, attn))
    return pairs


def _bind_target_hooks(target_model_runner, scorer: TargetPageScorer, controller: "HiDraftController") -> None:
    """Attach model-agnostic hooks to target ModelRunner, pick_attn, and LogitsProcessor."""
    target_model_runner.hidraft_controller = controller
    scorer.pick_attn._hidraft_target_hook = controller
    for mod in target_model_runner.model.modules():
        if isinstance(mod, LogitsProcessor):
            mod._hidraft_hook = controller


class HiDraftController:
    """Orchestrates HiDraft across target scoring, optional host tiering, and draft reads."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        mode: str,  # "dflash" | "dspark" | "eagle_mha" | "sparse_index"
        target_model_runner,
        draft_model_runner,
        verify_width: int,
        budget: int,
        window: int,
        compact_rope: bool,
        causal_block: Optional[bool] = None,
        draft_kv_ring=None,
        defer_prefill_pick: bool = False,
        eagle_topk: int = 1,
        eagle_num_steps: int = 1,
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        self.tmr = target_model_runner
        self.dmr = draft_model_runner
        self.device = target_model_runner.device
        self.budget = int(budget)
        self.window = int(window)
        self.recent = int(cfg.recent)
        self.compact_rope = bool(compact_rope)
        self.ring = draft_kv_ring
        self.defer_prefill_pick = bool(defer_prefill_pick)
        self._eagle_topk = int(eagle_topk)
        self._eagle_num_steps = int(eagle_num_steps)
        self._eagle_page_size = max(
            int(getattr(draft_model_runner.token_to_kv_pool, "page_size", 1) or 1), 1
        )

        draft_pairs = _discover_draft_attn_pairs(draft_model_runner.model)
        if not draft_pairs:
            raise RuntimeError("HiDraft: draft model has no RadixAttention layers.")
        self.draft_pairs = draft_pairs
        self.layer_id_to_idx: dict[int, int] = {
            attn.layer_id: i for i, (_, attn) in enumerate(draft_pairs)
        }
        self._layer_causal: list[bool] = [
            bool(causal_block)
            if causal_block is not None
            else (attn.attn_type == AttentionType.DECODER)
            for _, attn in draft_pairs
        ]
        self.causal_block = any(self._layer_causal)
        self.draft_attn_ids: set[int] = {id(attn) for _, attn in draft_pairs}

        self.d_pool = draft_model_runner.token_to_kv_pool
        self.d_r2t = (
            draft_model_runner.req_to_token_pool.req_to_token
            if draft_model_runner.req_to_token_pool is not None
            else None
        )
        self.draft_k = [
            self.d_pool.get_key_buffer(attn.layer_id) for _, attn in draft_pairs
        ]
        self.draft_v = [
            self.d_pool.get_value_buffer(attn.layer_id) for _, attn in draft_pairs
        ]

        R, ctx = target_model_runner.req_to_token_pool.req_to_token.shape

        # RoPE compaction tables (needed only for MHA/GQA modes with compact_rope=True).
        self.cos: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        if mode != "sparse_index" and self.compact_rope:
            parent0, attn0 = draft_pairs[0]
            rot = getattr(parent0, "rotary_emb", None)
            if rot is None or not getattr(rot, "is_neox_style", True):
                raise RuntimeError(
                    "HiDraft compact_rope=True requires NeoX RotaryEmbedding on the draft."
                )
            if int(getattr(rot, "rotary_dim", attn0.head_dim)) != int(attn0.head_dim):
                raise RuntimeError(
                    "HiDraft compact_rope=True requires full-head-dim NeoX RoPE on the draft."
                )
            self.cos, self.sin = rope_tables_from_module(
                rot, int(ctx) + 2 * HIDRAFT_PAGE_SIZE, self.device
            )

        # Optional pooled host + GPU staging tier (when backed by a paged draft KV ring).
        self.tier: Optional[DraftPageTier] = None
        min_pos = None
        if self.ring is not None and getattr(self.ring, "paged", False) and cfg.offload:
            k0 = self.draft_k[0]
            kvh, d = int(k0.shape[1]), int(k0.shape[2])
            min_pos = self.ring.min_pos
            self.tier = DraftPageTier(
                cfg=cfg,
                max_reqs=int(R),
                max_ctx=int(ctx),
                num_layers=len(draft_pairs),
                num_kv_heads=kvh,
                head_dim=d,
                dtype=k0.dtype,
                device=self.device,
                budget=self.budget,
                ring_k=self.draft_k,
                ring_v=self.draft_v,
                rpr=int(self.ring.rows_per_req),
                sink=int(self.ring.sink_rows),
                min_pos=min_pos,
            )
            self.sink = int(self.ring.sink_rows)
            self.rpr = int(self.ring.rows_per_req)
        else:
            self.sink = 0
            self.rpr = 0

        # Target page scorer.
        def _on_pick(rpi: torch.Tensor, active: torch.Tensor) -> None:
            if self.tier is not None:
                self.tier.fetch(
                    rpi,
                    self.scorer.far_n,
                    self.scorer.far_tok,
                    self.scorer.far_page,
                    self.scorer.far_slot,
                    active=active,
                )

        def _on_reset(r: int) -> None:
            if self.tier is not None:
                self.tier.release_slot(r)

        self.scorer = TargetPageScorer(
            cfg=cfg,
            target_model_runner=target_model_runner,
            verify_width=verify_width,
            budget=self.budget,
            min_pos=min_pos,
            is_tree=self._eagle_topk > 1,
            on_pick_selected=_on_pick if self.tier is not None else None,
            on_slot_reset=_on_reset if self.tier is not None else None,
        )

        # Sparse-index MTP helpers.
        self._sparse_width = 0
        self._sparse_cols: Optional[torch.Tensor] = None
        self._sparse_j64: Optional[torch.Tensor] = None
        self._sparse_counts: Optional[torch.Tensor] = None
        if mode == "sparse_index":
            self._sparse_width = int(
                self.d_pool.qsa_token_topk + self.d_pool.qsa_compress_ratio - 1
            )
            self._sparse_cols = torch.arange(
                self._sparse_width, dtype=torch.int64, device=self.device
            )
            self._sparse_j64 = torch.arange(
                HIDRAFT_PAGE_SIZE, dtype=torch.int64, device=self.device
            )
            self._sparse_counts = torch.zeros(2, dtype=torch.int64, device=self.device)

        # Active prefill slot mapping (used during DFlash context KV materialization).
        self._prefill_slot: Optional[torch.Tensor] = None
        self._tier_floor_gen: list[int] = [-1] * int(R)
        self.draft_counts = torch.zeros(2, dtype=torch.int64, device=self.device)

        # Bind target & draft hooks.
        _bind_target_hooks(target_model_runner, self.scorer, self)
        for _, attn in draft_pairs:
            attn._hidraft_draft_hook = self

        logger.info(
            "HiDraftController attached: mode=%s, layers=%d, budget=%d, window=%d, "
            "recent=%d, compact_rope=%s, causal=%s, tier=%s",
            mode,
            len(draft_pairs),
            self.budget,
            self.window,
            self.recent,
            self.compact_rope,
            self.causal_block,
            "pooled_host" if self.tier is not None else "resident_gpu",
        )

    # ---- Factory constructors --------------------------------------------------------------------

    @classmethod
    def maybe_attach_dflash(cls, worker) -> Optional["HiDraftController"]:
        spec = get_spec()
        if not spec.enable_hidraft:
            return None
        if not getattr(worker, "_hosts_draft", True) or worker.draft_model_runner is None:
            return None
        cfg = parse_hidraft_config(spec.hidraft_config)
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_attention_sliding_window_size,
        )

        draft_cfg = worker.draft_model_runner.model_config.hf_config
        native_window = get_dflash_attention_sliding_window_size(draft_cfg)
        has_native_window = native_window is not None and native_window > 0
        if not has_native_window:
            native_window = 2047
        budget = cfg.budget if cfg.budget > 0 else int(native_window)
        window = max(int(native_window), budget)
        max_pos = int(getattr(draft_cfg, "max_position_embeddings", 2048) or 2048)
        compact_rope = (
            (has_native_window or max_pos <= 4096)
            if cfg.compact_rope == "auto"
            else bool(cfg.compact_rope)
        )
        ring = getattr(worker, "draft_kv_ring", None)
        use_ring = ring is not None and getattr(ring, "paged", False) and cfg.offload
        return cls(
            cfg=cfg,
            mode="dflash",
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=worker.draft_model_runner,
            verify_width=int(worker.block_size),
            budget=budget,
            window=window,
            compact_rope=compact_rope,
            causal_block=None,
            draft_kv_ring=ring if use_ring else None,
            defer_prefill_pick=use_ring,
        )

    @classmethod
    def maybe_attach_dspark(cls, worker) -> Optional["HiDraftController"]:
        spec = get_spec()
        if not spec.enable_hidraft:
            return None
        if not getattr(worker, "_hosts_draft", True) or worker.draft_model_runner is None:
            return None
        cfg = parse_hidraft_config(spec.hidraft_config)
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_attention_sliding_window_size,
        )

        draft_cfg = worker.draft_model_runner.model_config.hf_config
        native_window = get_dflash_attention_sliding_window_size(draft_cfg)
        has_native_window = native_window is not None and native_window > 0
        if not has_native_window:
            native_window = 2047
        budget = cfg.budget if cfg.budget > 0 else int(native_window)
        window = max(int(native_window), budget)
        max_pos = int(getattr(draft_cfg, "max_position_embeddings", 2048) or 2048)
        compact_rope = (
            (has_native_window or max_pos <= 4096)
            if cfg.compact_rope == "auto"
            else bool(cfg.compact_rope)
        )
        ring = getattr(worker, "draft_kv_ring", None)
        use_ring = ring is not None and getattr(ring, "paged", False) and cfg.offload
        return cls(
            cfg=cfg,
            mode="dspark",
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=worker.draft_model_runner,
            verify_width=int(worker.verify_num_draft_tokens),
            budget=budget,
            window=window,
            compact_rope=compact_rope,
            causal_block=None,
            draft_kv_ring=ring if use_ring else None,
            defer_prefill_pick=use_ring,
        )

    @classmethod
    def maybe_attach_eagle(cls, worker) -> Optional["HiDraftController"]:
        spec = get_spec()
        if not spec.enable_hidraft:
            return None
        draft_worker = getattr(worker, "_draft_worker", None)
        if draft_worker is None:
            return None
        dmr = getattr(draft_worker, "draft_runner", None) or getattr(
            draft_worker, "model_runner", None
        )
        if dmr is None:
            return None
        cfg = parse_hidraft_config(spec.hidraft_config)
        is_qsa = getattr(dmr.token_to_kv_pool, "qsa_token_topk", None) is not None
        verify_width = int(worker.speculative_num_draft_tokens)
        budget = cfg.budget if cfg.budget > 0 else 2047
        if is_qsa:
            mode = "sparse_index"
            compact_rope = False
            window = budget + 1
        else:
            mode = "eagle_mha"
            algo = (spec.speculative_algorithm or "").upper()
            if cfg.compact_rope == "auto":
                # EAGLE / EAGLE3 checkpoints are typically short-window trained (2K);
                # NEXTN / STANDALONE models are full-context trained unless overridden.
                compact_rope = algo in ("EAGLE", "EAGLE3")
            else:
                compact_rope = bool(cfg.compact_rope)
            window = budget + verify_width
        eagle_topk = int(getattr(worker, "topk", None) or spec.speculative_eagle_topk or 1)
        eagle_num_steps = int(
            getattr(worker, "speculative_num_steps", None)
            or spec.speculative_num_steps
            or 1
        )
        return cls(
            cfg=cfg,
            mode=mode,
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=dmr,
            verify_width=verify_width,
            budget=budget,
            window=window,
            compact_rope=compact_rope,
            causal_block=True,
            draft_kv_ring=None,
            defer_prefill_pick=False,
            eagle_topk=eagle_topk,
            eagle_num_steps=eagle_num_steps,
        )

    # ---- Target hooks (called by ModelRunner, RadixAttention, LogitsProcessor) -------------------

    def on_target_forward_start(self, fb) -> None:
        self.scorer.on_target_forward_start(fb)

    def on_target_attention(self, attn: RadixAttention, q: torch.Tensor, fb) -> None:
        self.scorer.on_target_attention(attn, q, fb)

    def on_target_forward_end(self, logits_metadata) -> None:
        self.scorer.on_target_forward_end(
            logits_metadata, run_prefill_pick=not self.defer_prefill_pick
        )

    # ---- DFlash context KV tiering hooks ---------------------------------------------------------

    def on_dflash_prefill_before(
        self, batch, positions: torch.Tensor, extend_lens: torch.Tensor
    ) -> None:
        if self.tier is None:
            return
        slots = [req.kv.req_pool_idx for req in batch.reqs]
        self.scorer.sync_generations(slots)
        for req, pref in zip(batch.reqs, batch.prefix_lens):
            r = req.kv.req_pool_idx
            g = int(self.scorer.req_generation[r])
            if self._tier_floor_gen[r] != g:
                self._tier_floor_gen[r] = g
                self.tier.set_min_pos(r, int(pref))
        self.tier.ensure_pages_for_prefill(slots, batch.prefix_lens, batch.extend_lens)
        rpi = batch.req_pool_indices.to(torch.int32)
        self._prefill_slot = torch.repeat_interleave(
            rpi, extend_lens.to(rpi.device).long(), output_size=int(positions.numel())
        )

    def on_dflash_prefill_after(self, batch) -> None:
        self._prefill_slot = None
        if self.tier is None:
            return
        self.scorer.prefill_pick(batch.req_pool_indices, batch.seq_lens)

    def on_dflash_decode_before_commit(self, batch, block_size: int) -> None:
        """Ensure host pages exist (and lazily spill short->long transitions) with zero GPU sync."""
        if self.tier is None:
            return
        slots = [req.kv.req_pool_idx for req in batch.reqs]
        # CPU upper bound on sequence length after committing up to block_size tokens.
        upper_lens = [
            len(req.origin_input_ids) + len(req.output_ids) + int(block_size)
            for req in batch.reqs
        ]
        self.tier.ensure_pages_for_decode(slots, upper_lens)

    def on_draft_ctx_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
    ) -> None:
        if self.tier is None:
            return
        if self._prefill_slot is not None:
            slot = self._prefill_slot
        else:
            slot = torch.div(
                cache_loc - self.sink, self.rpr, rounding_mode="floor"
            ).to(torch.int32)
        self.tier.write_ctx_kv(layer_idx, k, v, positions, slot)

    def on_ring_kv_written(
        self,
        locs: torch.Tensor,
        positions: torch.Tensor,
        *,
        commit_lens: Optional[torch.Tensor] = None,
        row_width: int = 0,
    ) -> None:
        if self.tier is None:
            return
        self.tier.copy_from_ring(
            locs,
            positions,
            commit_lens=commit_lens,
            row_width=row_width,
        )

    # ---- Draft attention hooks (called by RadixAttention.forward) --------------------------------

    def on_draft_attention(
        self,
        attn: RadixAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fb,
        save_kv_cache: bool,
        kwargs: dict,
    ) -> Optional[torch.Tensor]:
        if id(attn) not in self.draft_attn_ids:
            return None

        if self.mode == "sparse_index":
            return self._draft_sparse_index(attn, fb, kwargs)

        if self.mode in ("dflash", "dspark"):
            return self._draft_block_attend(attn, q, k, v, fb)

        if self.mode == "eagle_mha":
            return self._draft_eagle_attend(attn, q, k, v, fb, save_kv_cache)

        return None

    def on_draft_attention_after(
        self,
        attn: RadixAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        fb,
    ) -> torch.Tensor:
        """For EAGLE prefill: native attention wrote the prompt KV; re-read each request's last row."""
        if self.mode != "eagle_mha" or id(attn) not in self.draft_attn_ids:
            return out
        fm = fb.forward_mode
        if fm.is_idle() or fm.is_target_verify() or fm.is_draft_extend_v2() or not fm.is_extend():
            return out
        T = int(fb.positions.shape[0])
        if T == 0:
            return out
        bs = int(fb.batch_size)
        lens = fb.extend_seq_lens
        if lens is None:
            lens = torch.full((bs,), T // bs, dtype=torch.long, device=q.device)
        rows = torch.cumsum(lens.long(), 0) - 1
        n = fb.positions[rows].to(torch.int32)
        li = self.layer_id_to_idx[attn.layer_id]
        o = hidraft_attend(
            q[rows],
            k[rows],
            v[rows],
            self.draft_k[li],
            self.draft_v[li],
            fb.req_pool_indices,
            n,
            self.scorer.min_pos,
            self.scorer.far_n,
            self.scorer.far_tok,
            self.scorer.far_page,
            self.scorer.far_size,
            self.scorer.far_start,
            self.cos,
            self.sin,
            scale=float(attn.scaling),
            window=self.window,
            recent=self.recent,
            causal=self.causal_block,
            compact_rope=self.compact_rope,
            req_to_token=self.d_r2t,
        )
        out = out.clone()
        out[rows] = o.view(rows.shape[0], -1).to(out.dtype)
        return out

    # ---- Per-mode draft implementations ----------------------------------------------------------

    def _draft_block_attend(
        self, attn: RadixAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, fb
    ) -> Optional[torch.Tensor]:
        if fb.batch_size == 0 or q.shape[0] == 0:
            return None
        # Short-context eager fast-path when tier has zero active long requests.
        if (
            self.tier is not None
            and not torch.cuda.is_current_stream_capturing()
            and self.tier.active_long_requests == 0
            and fb.batch_size >= 8
        ):
            return None

        li = self.layer_id_to_idx[attn.layer_id]
        causal = self._layer_causal[li]
        if self.tier is not None:
            stage_k, stage_v = self.tier.stage_kv_views(li)
            return hidraft_attend(
                q,
                k,
                v,
                self.draft_k[li],
                self.draft_v[li],
                fb.req_pool_indices,
                fb.seq_lens,
                self.scorer.min_pos,
                self.scorer.far_n,
                self.scorer.far_tok,
                self.scorer.far_page,
                self.scorer.far_size,
                self.scorer.far_start,
                self.cos,
                self.sin,
                scale=float(attn.scaling),
                window=self.window,
                recent=self.recent,
                causal=causal,
                compact_rope=self.compact_rope,
                stage_k=stage_k,
                stage_v=stage_v,
                far_slot=self.scorer.far_slot,
                rpr=self.rpr,
                sink=self.sink,
            )

        return hidraft_attend(
            q,
            k,
            v,
            self.draft_k[li],
            self.draft_v[li],
            fb.req_pool_indices,
            fb.seq_lens,
            self.scorer.min_pos,
            self.scorer.far_n,
            self.scorer.far_tok,
            self.scorer.far_page,
            self.scorer.far_size,
            self.scorer.far_start,
            self.cos,
            self.sin,
            scale=float(attn.scaling),
            window=self.window,
            recent=self.recent,
            causal=causal,
            compact_rope=self.compact_rope,
            req_to_token=self.d_r2t,
        )

    def _draft_eagle_attend(
        self,
        attn: RadixAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fb,
        save_kv_cache: bool,
    ) -> Optional[torch.Tensor]:
        fm = fb.forward_mode
        T = int(fb.positions.shape[0])
        if T == 0 or not (fm.is_decode() or fm.is_draft_extend_v2()):
            return None
        bs = int(fb.batch_size)
        li = self.layer_id_to_idx[attn.layer_id]
        kc = self.draft_k[li]
        vc = self.draft_v[li]
        if save_kv_cache:
            loc = fb.out_cache_loc.long()
            kc[loc] = k.reshape(T, kc.shape[1], kc.shape[2]).to(kc.dtype)
            vc[loc] = v.reshape(T, vc.shape[1], vc.shape[2]).to(vc.dtype)
        pos = fb.positions.to(torch.int32)
        branch_positions = None
        if fm.is_decode():
            assert T % bs == 0, f"HiDraft EAGLE decode expects T % bs == 0 (T={T}, bs={bs})"
            if T == bs:
                n = pos
            else:
                # Tree drafting (topk > 1): shared committed prefix in fb.seq_lens,
                # per-branch prior steps in req_to_token, diagonal self-attention.
                n = fb.seq_lens.to(torch.int32)
                branch_positions = pos.view(bs, T // bs)[:, 0].contiguous()
            causal = False
        else:
            assert T % bs == 0
            n = pos.view(bs, T // bs)[:, 0].contiguous()
            causal = True
        return hidraft_attend(
            q,
            k,
            v,
            kc,
            vc,
            fb.req_pool_indices,
            n,
            self.scorer.min_pos,
            self.scorer.far_n,
            self.scorer.far_tok,
            self.scorer.far_page,
            self.scorer.far_size,
            self.scorer.far_start,
            self.cos,
            self.sin,
            scale=float(attn.scaling),
            window=self.window,
            recent=self.recent,
            causal=causal,
            compact_rope=self.compact_rope,
            req_to_token=self.d_r2t,
            branch_positions=branch_positions,
            branch_page_size=self._eagle_page_size,
            branch_max_steps=self._eagle_num_steps,
        )

    def _draft_sparse_index(
        self, attn: RadixAttention, fb, kwargs: dict
    ) -> Optional[torch.Tensor]:
        topk = kwargs.get("topk_indices")
        if topk is None:
            return None
        from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
        from sglang.srt.model_executor.forward_context import get_attn_backend

        md = get_qsa_indexer_metadata(get_attn_backend(), attn.layer_id, fb)
        fm = fb.forward_mode
        t2b = md.get_token_to_batch_idx().long()
        n = int(t2b.numel())
        far = (
            self.scorer.far_n,
            self.scorer.far_tok,
            self.scorer.far_page,
            self.scorer.far_size,
            self.scorer.far_start,
        )
        if (
            fm.is_decode()
            or fm.is_target_verify()
            or getattr(fm, "is_draft_extend_v2", lambda: False)()
        ):
            lp = md.decode_logical_positions
            if lp is None:
                lp = md.get_seqlens_expanded() - 1
            if md.req_pool_indices is not None:
                kwargs["topk_indices"] = build_sparse_indices(
                    lp,
                    t2b,
                    md.req_pool_indices,
                    int(topk.shape[0]),
                    width=self._sparse_width,
                    window=self.window,
                    recent=self.recent,
                    far=far,
                    counts=self._sparse_counts,
                )
                return None

        # Prefill / extend fallback: causal positions + picked far pages below q - recent.
        lp = fb.positions
        lp = (lp[0] if lp.dim() == 2 else lp).flatten()
        q = lp[:n].long()
        W = self.window
        start = (q - (W - 1)).clamp(min=0)
        sel = start[:, None] + self._sparse_cols[None, :W]
        sel = torch.where(sel <= q[:, None], sel, -1)
        rpi = md.req_pool_indices if md.req_pool_indices is not None else fb.req_pool_indices
        slot = rpi.long().index_select(0, t2b)
        fp = self.scorer.far_page.index_select(0, slot).long()
        fs = self.scorer.far_size.index_select(0, slot)
        far_pos = fp[:, :, None] * HIDRAFT_PAGE_SIZE + self._sparse_j64[None, None, :]
        ok = (
            (self._sparse_j64[None, None, :] < fs[:, :, None])
            & (fp[:, :, None] >= 0)
            & (far_pos <= (q - self.recent)[:, None, None])
        )
        far_flat = torch.where(ok, far_pos, -1).reshape(
            n, HIDRAFT_MAX_PICKED_PAGES * HIDRAFT_PAGE_SIZE
        )
        rec = q[:, None] - (self.recent - 1) + self._sparse_cols[None, : self.recent]
        ds = torch.cat([far_flat, rec], dim=1)
        use = self.scorer.far_n.index_select(0, slot) > 0
        wd = max(W, ds.shape[1])
        if ds.shape[1] < wd:
            ds = torch.nn.functional.pad(ds, (0, wd - ds.shape[1]), value=-1)
        if W < wd:
            sel = torch.nn.functional.pad(sel, (0, wd - W), value=-1)
        ds = torch.where(ds >= 0, ds, -1).sort(dim=1, descending=True).values
        sel = torch.where(use[:, None], ds, sel)
        rows = int(topk.shape[0])
        out = torch.full((rows, self._sparse_width), -1, dtype=torch.int32, device=sel.device)
        out[:n, : sel.shape[1]] = sel.to(torch.int32)
        if rows > n:
            out[n:, 0] = 0
        kwargs["topk_indices"] = out
        return None

    def stats(self) -> dict:
        out = {"mode": self.mode, **self.scorer.stats()}
        if self.tier is not None:
            out["tier"] = self.tier.stats()
        return out
