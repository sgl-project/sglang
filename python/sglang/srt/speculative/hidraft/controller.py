"""Unified HiDraft controller binding target scoring and draft attention.

Works uniformly across SGLang speculative workers without per-model patches:
  - DFlash / DFlash2 (``attach_dflash``) and DSpark (``attach_dspark``):
    non-causal block attention over the draft KV pool.
  - EAGLE / EAGLE3 / MultiLayerEagle / Standalone / MTP (``attach_eagle``):
    causal extend + decode attention via ``hidraft_attend``, with prefill
    last-row re-read.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.speculative.hidraft.attn import (
    hidraft_attend,
    rope_tables_from_module,
)
from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE as HIDRAFT_PAGE_SIZE
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_DEFAULT_BUDGET,
    HiDraftConfig,
    get_hidraft_config,
)
from sglang.srt.speculative.hidraft.scorer import TargetPageScorer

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
    """Orchestrates HiDraft: target page scoring and the draft attention that reads it."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        mode: str,  # "dflash" | "dspark" | "eagle_mha"
        target_model_runner,
        draft_model_runner,
        verify_width: int,
        budget: int,
        window: int,
        compact_rope: bool,
        causal_block: Optional[bool] = None,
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
        if self.compact_rope:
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

        self.scorer = TargetPageScorer(
            cfg=cfg,
            target_model_runner=target_model_runner,
            verify_width=verify_width,
            budget=self.budget,
        )
        self.sel = self.scorer.sel

        # Bind target & draft hooks.
        _bind_target_hooks(target_model_runner, self.scorer, self)
        for _, attn in draft_pairs:
            attn._hidraft_draft_hook = self
        self._draft_attention = {
            "dflash": self._draft_block_attend,
            "dspark": self._draft_block_attend,
            "eagle_mha": self._draft_eagle_attend,
        }[mode]

        logger.info(
            "HiDraftController attached: mode=%s, layers=%d, budget=%d, window=%d, "
            "recent=%d, compact_rope=%s, causal=%s",
            mode,
            len(draft_pairs),
            self.budget,
            self.window,
            self.recent,
            self.compact_rope,
            self.causal_block,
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
        """DFlash / DSpark: non-causal block drafters."""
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
        return cls(
            cfg=cfg,
            mode=mode,
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=worker.draft_model_runner,
            verify_width=int(verify_width),
            budget=budget,
            window=max(native_window, budget),
            compact_rope=compact_rope,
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
        if getattr(dmr.token_to_kv_pool, "qsa_token_topk", None) is not None:
            raise ValueError(
                "--enable-hidraft does not support sparse-index (QSA/DSA) MTP "
                "drafts yet."
            )
        verify_width = int(worker.speculative_num_draft_tokens)
        budget = cfg.budget or HIDRAFT_DEFAULT_BUDGET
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
        return cls(
            cfg=cfg,
            mode="eagle_mha",
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=dmr,
            verify_width=verify_width,
            budget=budget,
            window=budget + verify_width,
            compact_rope=compact_rope,
            causal_block=True,
        )

    # ---- Target hooks (called by ModelRunner, RadixAttention, LogitsProcessor) -------------------

    def on_target_forward_start(self, fb) -> None:
        self.scorer.on_target_forward_start(fb)

    def on_target_attention(self, attn: RadixAttention, q: torch.Tensor, fb) -> None:
        self.scorer.on_target_attention(attn, q, fb)

    def on_target_forward_end(self, logits_metadata) -> None:
        self.scorer.on_target_forward_end(logits_metadata)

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
        causal = self._layer_causal[self.layer_id_to_idx[attn.layer_id]]
        return self._attend(
            attn,
            q,
            k,
            v,
            fb.req_pool_indices,
            fb.seq_lens,
            causal=causal,
            req_to_token=self.d_r2t,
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
