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
from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE as HIDRAFT_PAGE_SIZE
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import get_memory, get_parallel, get_spec
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_DEFAULT_BUDGET,
    HIDRAFT_MAX_PICKED_PAGES,
    HiDraftConfig,
    get_hidraft_config,
)
from sglang.srt.speculative.hidraft.scorer import TargetPageScorer
from sglang.srt.speculative.hidraft.tier import DraftPageTier

logger = logging.getLogger(__name__)


def _target_cache_tokens(target_model_runner) -> tuple[int, bool]:
    """Target KV tokens the radix cache can keep, and whether HiCache is on.

    That is the GPU KV pool, or with HiCache its host pool, which is built after
    HiDraft and so is derived here from the same --hicache-ratio/--hicache-size.
    """
    tokens = int(target_model_runner.max_total_num_tokens)
    memory = get_memory()
    if not memory.enable_hierarchical_cache:
        return tokens, False
    if memory.hicache_size > 0:
        kv = target_model_runner.token_to_kv_pool.get_kv_size_bytes()
        kv_bytes = sum(kv) if isinstance(kv, (tuple, list)) else int(kv)
        host = int(memory.hicache_size * 1e9 * tokens // kv_bytes) if kv_bytes else 0
    else:
        host = int(tokens * float(memory.hicache_ratio or 1.0))
    return max(tokens, host), True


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


def _is_mtp_draft(target_model_runner, draft_model_runner) -> bool:
    """Whether the draft is a built-in MTP / NextN head rather than an EAGLE drafter.

    ``--speculative-algorithm NEXTN`` is aliased to ``EAGLE`` during argument
    resolution, so the algorithm name cannot tell them apart. MTP heads either
    ship inside the target checkpoint (same model path) or load as an
    ``*MTP`` / ``*NextN`` model class.
    """
    name = type(getattr(draft_model_runner, "model", None)).__name__.lower()
    if "mtp" in name or "nextn" in name:
        return True
    t_cfg = getattr(target_model_runner, "model_config", None)
    d_cfg = getattr(draft_model_runner, "model_config", None)
    t_path = getattr(t_cfg, "model_path", None)
    return t_path is not None and t_path == getattr(d_cfg, "model_path", None)


def _bind_target_hooks(
    target_model_runner, scorer: TargetPageScorer, controller: HiDraftController
) -> None:
    """Attach model-agnostic hooks to target ModelRunner, pick_attn, and LogitsProcessor.

    The verify-pick side stream is joined from ``LogitsProcessor.forward`` because
    the join must be recorded inside the captured target-verify CUDA graph.
    """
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

        draft_pairs = _discover_draft_attn_pairs(draft_model_runner.model)
        if not draft_pairs:
            raise RuntimeError("HiDraft: draft model has no RadixAttention layers.")
        self.draft_pairs = draft_pairs
        self.layer_id_to_idx: dict[int, int] = {
            attn.layer_id: i for i, (_, attn) in enumerate(draft_pairs)
        }
        # Dequant scales of the cached (e.g. FP8) draft KV, per draft layer.
        self._kv_scales: list[tuple[float, float]] = [
            (
                float(attn.k_scale_float) if attn.k_scale_float is not None else 1.0,
                float(attn.v_scale_float) if attn.v_scale_float is not None else 1.0,
            )
            for _, attn in draft_pairs
        ]
        self._layer_causal: list[bool] = [
            bool(causal_block)
            if causal_block is not None
            else (attn.attn_type == AttentionType.DECODER)
            for _, attn in draft_pairs
        ]
        self.causal_block = any(self._layer_causal)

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
            cache_tokens, hicache = _target_cache_tokens(target_model_runner)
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
                target_tokens=cache_tokens,
                tp_size=int(get_parallel().tp_size),
                hicache=hicache,
            )
            self.sink = int(self.ring.sink_rows)
            self.rpr = int(self.ring.rows_per_req)
        else:
            self.sink = 0
            self.rpr = 0

        # Target page scorer.
        def _on_pick(rpi: torch.Tensor, active: torch.Tensor) -> None:
            self.tier.fetch(rpi, self.sel, active=active)

        self.scorer = TargetPageScorer(
            cfg=cfg,
            target_model_runner=target_model_runner,
            verify_width=verify_width,
            budget=self.budget,
            min_pos=min_pos,
            on_pick_selected=_on_pick if self.tier is not None else None,
            on_slot_reset=self._release_slot if self.tier is not None else None,
        )
        self.sel = self.scorer.sel
        # Live (or finished, not yet retired) ring requests by slot.
        self._slot_req: dict[int, object] = {}
        if self.tier is not None:
            self.ring.restore_floors = self._restore_floors

        # Sparse-index MTP helpers.
        self._sparse_width = 0
        self._sparse_cols: Optional[torch.Tensor] = None
        self._sparse_j64: Optional[torch.Tensor] = None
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

        # Active prefill slot mapping (used during DFlash context KV materialization).
        self._prefill_slot: Optional[torch.Tensor] = None

        # Bind target & draft hooks.
        _bind_target_hooks(target_model_runner, self.scorer, self)
        for _, attn in draft_pairs:
            attn._hidraft_draft_hook = self
        self._draft_attention = {
            "dflash": self._draft_block_attend,
            "dspark": self._draft_block_attend,
            "eagle_mha": self._draft_eagle_attend,
            "sparse_index": self._draft_sparse_index,
        }[mode]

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
    def maybe_attach_dflash(cls, worker) -> Optional[HiDraftController]:
        return cls._maybe_attach_block_drafter(worker, "dflash", worker.block_size)

    @classmethod
    def maybe_attach_dspark(cls, worker) -> Optional[HiDraftController]:
        return cls._maybe_attach_block_drafter(
            worker, "dspark", worker.verify_num_draft_tokens
        )

    @classmethod
    def _maybe_attach_block_drafter(
        cls, worker, mode: str, verify_width: int
    ) -> Optional[HiDraftController]:
        """DFlash / DSpark: non-causal block drafters, optionally over a paged ring."""
        spec = get_spec()
        if not spec.enable_hidraft:
            return None
        if (
            not getattr(worker, "_hosts_draft", True)
            or worker.draft_model_runner is None
        ):
            return None
        cfg = get_hidraft_config(spec.hidraft_config)
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_attention_sliding_window_size,
        )

        draft_cfg = worker.draft_model_runner.model_config.hf_config
        native_window = get_dflash_attention_sliding_window_size(draft_cfg) or 0
        has_native_window = native_window > 0
        if not has_native_window:
            native_window = HIDRAFT_DEFAULT_BUDGET
        budget = cfg.budget or native_window
        if cfg.compact_rope == "auto":
            # Short-window / short-trained drafters need far pages re-rotated
            # next to the recent run; long-context-trained ones keep absolute RoPE.
            max_pos = int(getattr(draft_cfg, "max_position_embeddings", 0) or 0)
            compact_rope = has_native_window or max_pos <= 4096
        else:
            compact_rope = bool(cfg.compact_rope)
        ring = getattr(worker, "draft_kv_ring", None)
        use_ring = ring is not None and getattr(ring, "paged", False) and cfg.offload
        return cls(
            cfg=cfg,
            mode=mode,
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=worker.draft_model_runner,
            verify_width=int(verify_width),
            budget=budget,
            window=max(native_window, budget),
            compact_rope=compact_rope,
            draft_kv_ring=ring if use_ring else None,
            defer_prefill_pick=use_ring,
        )

    @classmethod
    def maybe_attach_eagle(cls, worker) -> Optional[HiDraftController]:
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
        cfg = get_hidraft_config(spec.hidraft_config)
        is_qsa = getattr(dmr.token_to_kv_pool, "qsa_token_topk", None) is not None
        verify_width = int(worker.speculative_num_draft_tokens)
        budget = cfg.budget or HIDRAFT_DEFAULT_BUDGET
        if is_qsa:
            mode = "sparse_index"
            compact_rope = False
            window = budget + 1
        else:
            mode = "eagle_mha"
            algo = (spec.speculative_algorithm or "").upper()
            if cfg.compact_rope == "auto":
                # EAGLE / EAGLE3 checkpoints are typically short-window trained (2K);
                # NEXTN / MTP / STANDALONE models are full-context trained unless
                # overridden. NEXTN resolves to EAGLE before we get here, so the
                # bundled MTP head is detected from the draft model itself.
                compact_rope = algo in ("EAGLE", "EAGLE3") and not _is_mtp_draft(
                    worker.target_worker.model_runner, dmr
                )
            else:
                compact_rope = bool(cfg.compact_rope)
            window = budget + verify_width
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
        # CPU upper bound on the sequence length after this commit. Under overlap
        # scheduling req.output_ids lags one step, so allow two blocks.
        upper_lens = [
            len(req.origin_input_ids) + len(req.output_ids) + 2 * int(block_size)
            for req in batch.reqs
        ]
        self.tier.ensure_pages_for_decode(slots, upper_lens)

    # ---- Ring floors and the draft prefix cache -------------------------------------

    def _restore_floors(self, reqs, prefix_lens: list[int]) -> list[int]:
        """``DFlashDraftKVRing.record_floors`` hook for freshly placed requests:
        restore a radix-cached prefix's draft KV from the host prefix cache and
        floor the ring at 0, else at the prefix length."""
        slots = [req.kv.req_pool_idx for req in reqs]
        self.scorer.sync_generations(slots)  # Retires the slots' previous requests.
        free = set(self.tmr.req_to_token_pool.free_slots)
        for r in [r for r in self._slot_req if r in free]:
            self._release_slot(r)
        floors = []
        for req, r, prefix_len in zip(reqs, slots, prefix_lens):
            floor = int(prefix_len)
            if self.cfg.prefix_cache and floor > 0:
                tokens = (req.origin_input_ids + req.output_ids)[:floor]
                floor = self.tier.restore(r, tokens, floor)
            self.tier.set_min_pos(r, floor)
            self._slot_req[r] = req
            floors.append(floor)
        return floors

    def _release_slot(self, r: int) -> None:
        """A slot's request finished (or its slot was reused): cache its draft
        pages, then free its tier resources."""
        req = self._slot_req.pop(r, None)
        if req is not None and self.cfg.prefix_cache:
            # Committed positions have target KV, hence draft KV (written in the
            # same prefill / verify step, earlier on the stream).
            ids = req.origin_input_ids + req.output_ids
            self.tier.retire(r, ids, min(req.kv.kv_committed_len, len(ids)))
        self.tier.release_slot(r)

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
            slot = torch.div(cache_loc - self.sink, self.rpr, rounding_mode="floor").to(
                torch.int32
            )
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
        """Replace one draft attention call; ``None`` falls through to native."""
        return self._draft_attention(attn, q, k, v, fb, save_kv_cache, kwargs)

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
        if self.mode != "eagle_mha":
            return out
        fm = fb.forward_mode
        if (
            fm.is_idle()
            or fm.is_target_verify()
            or fm.is_draft_extend_v2()
            or not fm.is_extend()
        ):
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
        o = self._attend(
            attn,
            q[rows],
            k[rows],
            v[rows],
            fb.req_pool_indices,
            n,
            causal=self.causal_block,
            req_to_token=self.d_r2t,
        )
        out[rows] = o.view(rows.shape[0], -1).to(out.dtype)
        return out

    # ---- Per-mode draft implementations ----------------------------------------------------------

    def _attend(self, attn: RadixAttention, q, k, v, rpi, n, **kwargs) -> torch.Tensor:
        li = self.layer_id_to_idx[attn.layer_id]
        k_scale, v_scale = self._kv_scales[li]
        return hidraft_attend(
            q,
            k,
            v,
            self.draft_k[li],
            self.draft_v[li],
            rpi,
            n,
            self.sel,
            self.cos,
            self.sin,
            scale=float(attn.scaling),
            window=self.window,
            recent=self.recent,
            compact_rope=self.compact_rope,
            k_scale=k_scale,
            v_scale=v_scale,
            **kwargs,
        )

    def _draft_block_attend(
        self, attn: RadixAttention, q, k, v, fb, save_kv_cache, kwargs
    ) -> Optional[torch.Tensor]:
        if fb.batch_size == 0 or q.shape[0] == 0:
            return None
        # Eager (uncaptured) batch with no long request: native attention reads
        # the same window, so skip the HiDraft kernel.
        if (
            self.tier is not None
            and self.tier.active_long_requests == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None
        causal = self._layer_causal[self.layer_id_to_idx[attn.layer_id]]
        if self.tier is not None:
            li = self.layer_id_to_idx[attn.layer_id]
            stage_k, stage_v = self.tier.stage_kv_views(li)
            where = dict(stage_k=stage_k, stage_v=stage_v, rpr=self.rpr, sink=self.sink)
        else:
            where = dict(req_to_token=self.d_r2t)
        return self._attend(
            attn, q, k, v, fb.req_pool_indices, fb.seq_lens, causal=causal, **where
        )

    def _draft_eagle_attend(
        self, attn: RadixAttention, q, k, v, fb, save_kv_cache, kwargs
    ) -> Optional[torch.Tensor]:
        fm = fb.forward_mode
        T = int(fb.positions.shape[0])
        if T == 0 or not (fm.is_decode() or fm.is_draft_extend_v2()):
            return None
        bs = int(fb.batch_size)
        if save_kv_cache:
            self.d_pool.set_kv_buffer(
                attn,
                KVWriteLoc.for_batch(fb),
                k.view(T, attn.tp_k_head_num, attn.qk_head_dim),
                v.view(T, attn.tp_v_head_num, attn.v_head_dim),
                attn.k_scale,
                attn.v_scale,
            )
        pos = fb.positions.to(torch.int32)
        if fm.is_decode():
            # Chain drafting only (--speculative-eagle-topk 1, enforced at launch).
            assert T == bs, (
                f"HiDraft EAGLE decode expects one row per request (T={T}, bs={bs})"
            )
            n = pos
            causal = False
        else:
            assert T % bs == 0
            n = pos.view(bs, T // bs)[:, 0].contiguous()
            causal = True
        return self._attend(
            attn,
            q,
            k,
            v,
            fb.req_pool_indices,
            n,
            causal=causal,
            req_to_token=self.d_r2t,
        )

    def _draft_sparse_index(
        self, attn: RadixAttention, q, k, v, fb, save_kv_cache, kwargs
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
                    sel=self.sel,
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
        rpi = (
            md.req_pool_indices
            if md.req_pool_indices is not None
            else fb.req_pool_indices
        )
        slot = rpi.long().index_select(0, t2b)
        fp = self.sel.far_page.index_select(0, slot).long()
        fs = self.sel.far_size.index_select(0, slot)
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
        use = self.sel.far_n.index_select(0, slot) > 0
        wd = max(W, ds.shape[1])
        if ds.shape[1] < wd:
            ds = torch.nn.functional.pad(ds, (0, wd - ds.shape[1]), value=-1)
        if W < wd:
            sel = torch.nn.functional.pad(sel, (0, wd - W), value=-1)
        ds = torch.where(ds >= 0, ds, -1).sort(dim=1, descending=True).values
        sel = torch.where(use[:, None], ds, sel)
        rows = int(topk.shape[0])
        out = torch.full(
            (rows, self._sparse_width), -1, dtype=torch.int32, device=sel.device
        )
        out[:n, : sel.shape[1]] = sel.to(torch.int32)
        if rows > n:
            out[n:, 0] = 0
        kwargs["topk_indices"] = out
        return None
