# SPDX-License-Identifier: Apache-2.0
"""Opt-in Sol attention for MAGI-2 with learned sinks and protected blocks."""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterable

import msgspec
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
    apply_attention_sink_and_pad,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
    _parse_layer_ranges,
    _resolve_kv_splits,
    parse_sol_block_tile,
    resolve_rocm_sol_recipe,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
    request_allows,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    MAGI2_MODALITY_VIDEO,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_SOL_BLOCK_SIZE = 64
_SOL_HEAD_DIM = 128
_SOL_PARAMS_CACHE: frozenset[str] | None = None
_LOGGED_FALLBACKS: set[str] = set()


def _default_dense_backend_name() -> str:
    return "aiter" if current_platform.is_rocm() else "fa"


class Magi2SolRuntimeStats(msgspec.Struct):
    """Observable per-transformer counters for MAGI-2 Sol-Attn dispatch."""

    sparse_calls: int = 0
    dense_calls: int = 0
    fallback_reasons: dict[str, int] = msgspec.field(default_factory=dict)
    last_backend: str = msgspec.field(default_factory=_default_dense_backend_name)

    def reset(self) -> None:
        self.sparse_calls = 0
        self.dense_calls = 0
        self.fallback_reasons.clear()
        self.last_backend = _default_dense_backend_name()

    def record_sparse(self, backend_name: str) -> None:
        self.sparse_calls += 1
        self.last_backend = backend_name

    def record_dense(self, reason: str) -> None:
        self.dense_calls += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        self.last_backend = _default_dense_backend_name()

    def as_dict(self) -> dict:
        return {
            "sparse_calls": self.sparse_calls,
            "dense_calls": self.dense_calls,
            "fallback_reasons": dict(self.fallback_reasons),
            "last_backend": self.last_backend,
        }


def _is_magi2_sol_backend_selected(server_args=None) -> bool:
    if server_args is None:
        try:
            server_args = get_global_server_args()
        except ValueError:
            return False
    comp = server_args.component_attention_backends or {}
    if "transformer" in comp and comp["transformer"] is not None:
        return str(comp["transformer"]).strip().lower() == "sol_attn"
    backend = server_args.attention_backend
    return backend is not None and str(backend).strip().lower() == "sol_attn"


def is_magi2_cuda_sol_selected(server_args=None) -> bool:
    """Return True iff ``sol_attn`` is explicitly selected for MAGI-2 on CUDA."""
    if current_platform.is_rocm():
        return False
    return _is_magi2_sol_backend_selected(server_args)


def is_magi2_rocm_sol_selected(server_args=None) -> bool:
    """Return True iff ``sol_attn`` is explicitly selected for MAGI-2 on ROCm."""
    if not current_platform.is_rocm():
        return False
    return _is_magi2_sol_backend_selected(server_args)


def get_magi2_sol_config(server_args=None) -> dict:
    """Parse MAGI-2 Sol-Attn runtime config from ``attention_backend_config``."""
    if server_args is None:
        server_args = get_global_server_args()
    cfg = server_args.attention_backend_config or {}
    version = int(cfg.get("version", 1))
    if version not in (1, 2):
        raise ValueError("MAGI-2 Sol attention version must be 1 or 2")
    raw_tau = cfg.get("tau", 1.0)
    if isinstance(raw_tau, (list, tuple)):
        tau: float | tuple[float, ...] = tuple(float(x) for x in raw_tau)
    else:
        tau = float(raw_tau)
    return {
        "version": version,
        "beta": float(cfg.get("beta", 1.35)),
        "recipe": str(cfg.get("recipe", "auto")).strip().lower(),
        "block_tile": parse_sol_block_tile(cfg.get("block_tile")),
        "tau": tau,
        "thresh_type": str(cfg.get("thresh_type", "diag")),
        "dense_steps": int(cfg.get("dense_steps", 2)),
        "dense_layers": _parse_layer_ranges(cfg.get("dense_layers", "")),
        "kv_splits": cfg.get("kv_splits", "auto"),
        "protect_nonvideo": bool(cfg.get("protect_nonvideo", True)),
        "protect_anchors": bool(cfg.get("protect_anchors", True)),
        "fallback_on_video_ref": bool(cfg.get("fallback_on_video_ref", True)),
        "max_exact_ratio": float(cfg.get("max_exact_ratio", 0.85)),
        "min_seq_len": int(cfg.get("min_seq_len", 65536)),
        "gqa_head_chunk": cfg.get("gqa_head_chunk", "auto"),
    }


def resolve_magi2_rocm_sol_plan(
    *,
    layer_idx: int,
    valid: int,
    has_video_ref: bool = False,
    stats: Magi2SolRuntimeStats | None = None,
    server_args=None,
) -> tuple[str, float, tuple[int, int] | None, dict] | None:
    """Resolve ROCm ``--attention-backend sol_attn`` execution parameters for MAGI-2.

    Returns ``(recipe, beta, block_tile, cfg)`` when sparse attention should run
    for this step/layer/sequence, or ``None`` to fall back to dense AITER MHA v4.
    """
    if not is_magi2_rocm_sol_selected(server_args):
        return None

    def _fallback(reason: str, detail: str | None = None) -> None:
        if stats is not None:
            stats.record_dense(reason)
        if detail:
            _log_fallback_once(reason, detail)
        return None

    if not request_allows("high"):
        return _fallback("quality_not_high")

    cfg = get_magi2_sol_config(server_args)
    fc = get_forward_context_or_none()
    step = int(fc.current_timestep or 0) if fc is not None else 0
    fb = fc.forward_batch if fc is not None else None
    fb_extra = fb.extra if fb is not None else None
    if not has_video_ref and isinstance(fb_extra, dict):
        has_video_ref = bool(fb_extra.get("_magi2_has_video_ref", False))

    if step < cfg["dense_steps"]:
        return _fallback("dense_step")
    if layer_idx in cfg["dense_layers"]:
        return _fallback("dense_layer")
    if valid < cfg["min_seq_len"]:
        return _fallback(
            "short_seq", f"valid={valid} < min_seq_len={cfg['min_seq_len']}"
        )
    if has_video_ref and cfg["fallback_on_video_ref"]:
        return _fallback(
            "video_ref_fallback",
            "video reference present; keeping dense attention",
        )
    recipe = resolve_rocm_sol_recipe(cfg["recipe"], cfg["version"])
    return recipe, cfg["beta"], cfg["block_tile"], cfg


def resolve_step_tau(tau: float | tuple[float, ...], step: int) -> float:
    if isinstance(tau, tuple):
        if not tau:
            return 1.0
        if len(tau) == 3:
            return tau[0 if step < 4 else (1 if step < 8 else 2)]
        return tau[min(max(step, 0), len(tau) - 1)]
    return float(tau)


def resolve_gqa_head_chunk(
    num_q_heads: int,
    num_kv_heads: int,
    spec: int | str | None = "auto",
) -> int:
    """Choose Q-head chunk size per KV head without defaulting to full 8x expansion."""
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Invalid GQA head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    gqa = num_q_heads // num_kv_heads
    if spec not in (None, "auto"):
        chunk = int(spec)
        if chunk <= 0 or chunk > gqa or gqa % chunk != 0:
            raise ValueError(
                f"gqa_head_chunk={chunk} must divide gqa_ratio={gqa} (1..{gqa})"
            )
        return chunk
    # Expand one KV head at a time, up to twice the local KV head count.
    # For 4-GPU MAGI-2 (16Q/2KV, gqa=8) -> chunk=4 (2x KV temp, 4x less than 8x).
    # For 8-GPU MAGI-2 (8Q/1KV, gqa=8)  -> chunk=2 (2x KV temp, 4x less than 8x).
    cap = min(gqa, max(num_kv_heads * 2, 2))
    while cap > 1 and gqa % cap != 0:
        cap -= 1
    return cap


def build_magi2_sol_exact_block_mask(
    valid: int,
    *,
    modality_valid: torch.Tensor | None = None,
    force_dense_video_ranges: Iterable[tuple[int, int]] = (),
    protect_nonvideo: bool = True,
    protect_anchors: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Build contiguous 1D bool ``exact_block_mask`` of shape ``(ceil(valid/64),)``.

    Takes the union of:
    1. Every 64-token block containing any non-video token (audio/text) when
       ``protect_nonvideo=True``.
    2. Every 64-token block overlapping ``force_dense_video_ranges`` (first-frame
       lock and reference images) when ``protect_anchors=True``.
    """
    if valid <= 0:
        return None
    n_blocks = (valid + _SOL_BLOCK_SIZE - 1) // _SOL_BLOCK_SIZE
    dev = (
        device
        if device is not None
        else (
            modality_valid.device if modality_valid is not None else torch.device("cpu")
        )
    )
    mask: torch.Tensor | None = None
    if protect_nonvideo and modality_valid is not None:
        if modality_valid.ndim != 1 or modality_valid.shape[0] != valid:
            raise ValueError(
                f"modality_valid must have shape ({valid},), got {tuple(modality_valid.shape)}"
            )
        non_video = modality_valid != MAGI2_MODALITY_VIDEO
        pad = n_blocks * _SOL_BLOCK_SIZE - valid
        if pad:
            non_video = torch.nn.functional.pad(non_video, (0, pad), value=False)
        mask = non_video.view(n_blocks, _SOL_BLOCK_SIZE).any(dim=1)
    if protect_anchors and force_dense_video_ranges:
        if mask is None:
            mask = torch.zeros(n_blocks, dtype=torch.bool, device=dev)
        for item in force_dense_video_ranges:
            lo = max(0, min(int(item[0]), valid))
            hi = max(0, min(int(item[1]), valid))
            if hi > lo:
                mask[lo // _SOL_BLOCK_SIZE : (hi - 1) // _SOL_BLOCK_SIZE + 1] = True
    if mask is None:
        return None
    return mask.contiguous()


def _log_fallback_once(reason: str, detail: str) -> None:
    if reason not in _LOGGED_FALLBACKS:
        _LOGGED_FALLBACKS.add(reason)
        logger.warning("MAGI-2 Sol-Attn fallback (%s): %s", reason, detail)


def _sol2_video(q, k, v, beta, chunk_spec="auto"):
    """Preserve native Q/K positions for Sol-Attn2's diagonal routing."""
    from sol_attn2 import attention

    _, length, heads, dim = q.shape
    kv_heads = k.size(2)
    groups = heads // kv_heads
    chunk = resolve_gqa_head_chunk(heads, kv_heads, chunk_spec)
    if chunk > 1:
        k = k.repeat_interleave(chunk, dim=2)
        v = v.repeat_interleave(chunk, dim=2)
    k, v = k.contiguous(), v.contiguous()
    q = q.view(1, length, kv_heads, groups, dim)
    out = torch.empty_like(q)
    lse = torch.empty(
        (1, kv_heads, groups, length), device=q.device, dtype=torch.float32
    )
    for start in range(0, groups, chunk):
        part = slice(start, start + chunk)
        query = q[:, :, :, part].reshape(1, length, -1, dim).contiguous()
        result, state = attention(query, k, v, beta=beta, return_state=True)
        out[:, :, :, part] = result.view(1, length, kv_heads, chunk, dim)
        # Sol-Exp stores a scaled sum, not a FlashAttention LSE. At zero relative
        # score the T16 peak code is 6 with E4M3 scale 0.046875 (grid index 52).
        # Undo that common factor; rounding and subnormal clipping remain lossy.
        log_mass = state.denominator.log() - math.log(6 * 0.046875)
        log_mass.add_(state.basis, alpha=math.log(2))
        lse[:, :, part] = log_mass.view(1, kv_heads, chunk, length)
        del result, state
    return out.view(1, length, heads, dim), lse.view(1, heads, length)


def _sol2_mixed(q, k, v, cfg, exact_mask, cache):
    """Use BF16 FA for both directions involving protected blocks."""
    from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
        FlashAttentionImpl,
    )

    beta, chunk = cfg["beta"], cfg["gqa_head_chunk"]
    if exact_mask is None:
        return _sol2_video(q, k, v, beta, chunk)
    key = ("sol2_indices", exact_mask.data_ptr(), q.size(1))
    if cache is not None and key in cache:
        video, protected = cache[key]
    else:
        mask = exact_mask.repeat_interleave(_SOL_BLOCK_SIZE)[: q.size(1)]
        video = torch.where(~mask)[0]
        protected = torch.where(mask)[0]
        if cache is not None:
            cache[key] = video, protected
    if not protected.numel():
        return _sol2_video(q, k, v, beta, chunk)

    dense = FlashAttentionImpl(
        num_heads=q.size(2),
        num_kv_heads=k.size(2),
        head_size=_SOL_HEAD_DIM,
        causal=False,
        softmax_scale=_SOL_HEAD_DIM**-0.5,
        is_cross_attention=True,
    )
    qv = q.index_select(1, video)
    vv, lv = _sol2_video(
        qv, k.index_select(1, video), v.index_select(1, video), beta, chunk
    )
    vp, lp = dense.forward(
        qv,
        k.index_select(1, protected),
        v.index_select(1, protected),
        return_softmax_lse=True,
    )
    # Merge disjoint KV softmaxes before applying the learned sink once.
    weight = (lp - lv).sigmoid().transpose(1, 2).unsqueeze(-1)
    vv.lerp_(vp, weight.to(vv.dtype))
    out = torch.empty_like(q)
    lse = torch.empty((1, q.size(2), q.size(1)), device=q.device, dtype=torch.float32)
    out.index_copy_(1, video, vv)
    lse.index_copy_(2, video, torch.logaddexp(lv, lp))
    del vv, vp, qv
    full, lf = dense.forward(
        q.index_select(1, protected), k, v, return_softmax_lse=True
    )
    out.index_copy_(1, protected, full)
    lse.index_copy_(2, protected, lf)
    return out, lse


def try_magi2_cuda_sol_attend(
    q_valid: torch.Tensor,
    k_valid: torch.Tensor,
    v_valid: torch.Tensor,
    sink: torch.Tensor,
    total_len: int,
    *,
    layer_idx: int,
    softmax_scale: float,
    sol_modality_valid: torch.Tensor | None = None,
    sol_force_mask_cache: dict | None = None,
    force_dense_video_ranges: tuple[tuple[int, int], ...] = (),
    has_video_ref: bool = False,
    stats: Magi2SolRuntimeStats | None = None,
) -> torch.Tensor | None:
    """Attempt public CUDA Sol-Attn on MAGI-2 ``[1, valid, H_q/H_kv, 128]``.

    Returns the sink-rescaled & padded output tensor ``[1, total_len, H_q, 128]``
    on success, or ``None`` to signal clean fallback to Dense FlashAttention.
    """

    def _fallback(reason: str, detail: str | None = None) -> None:
        if stats is not None:
            stats.record_dense(reason)
        if detail:
            _log_fallback_once(reason, detail)
        return None

    if not request_allows("high"):
        return _fallback("quality_not_high")

    if (
        q_valid.ndim != 4
        or q_valid.shape[0] != 1
        or q_valid.shape[-1] != _SOL_HEAD_DIM
        or q_valid.dtype != torch.bfloat16
        or k_valid.dtype != torch.bfloat16
        or v_valid.dtype != torch.bfloat16
    ):
        return _fallback(
            "unsupported_tensor",
            f"q={tuple(q_valid.shape)} dtype={q_valid.dtype}",
        )

    cfg = get_magi2_sol_config()
    fc = get_forward_context_or_none()
    step = int(fc.current_timestep or 0) if fc is not None else 0
    fb = fc.forward_batch if fc is not None else None
    fb_extra = fb.extra if fb is not None else None
    if not has_video_ref and isinstance(fb_extra, dict):
        has_video_ref = bool(fb_extra.get("_magi2_has_video_ref", False))

    if step < cfg["dense_steps"]:
        return _fallback("dense_step")
    if layer_idx in cfg["dense_layers"]:
        return _fallback("dense_layer")

    valid = int(q_valid.shape[1])
    if valid < cfg["min_seq_len"]:
        return _fallback(
            "short_seq", f"valid={valid} < min_seq_len={cfg['min_seq_len']}"
        )

    if has_video_ref and cfg["fallback_on_video_ref"]:
        return _fallback(
            "video_ref_fallback",
            "video reference present; keeping exact dense FlashAttention",
        )

    # Build/fetch cached 1D exact_block_mask (union of non-video + anchor ranges).
    exact_mask = None
    want_mask = (cfg["protect_nonvideo"] and sol_modality_valid is not None) or (
        cfg["protect_anchors"] and bool(force_dense_video_ranges)
    )
    if want_mask:
        mask_key = (
            "cuda_sol_mask",
            sol_modality_valid.data_ptr() if sol_modality_valid is not None else 0,
            valid,
            cfg["protect_nonvideo"],
            cfg["protect_anchors"],
            force_dense_video_ranges,
        )
        if sol_force_mask_cache is not None and mask_key in sol_force_mask_cache:
            exact_mask, exact_ratio = sol_force_mask_cache[mask_key]
        else:
            exact_mask = build_magi2_sol_exact_block_mask(
                valid,
                modality_valid=sol_modality_valid,
                force_dense_video_ranges=force_dense_video_ranges,
                protect_nonvideo=cfg["protect_nonvideo"],
                protect_anchors=cfg["protect_anchors"],
                device=q_valid.device,
            )
            exact_ratio = (
                float(exact_mask.float().mean().item())
                if exact_mask is not None
                else 0.0
            )
            if sol_force_mask_cache is not None:
                sol_force_mask_cache[mask_key] = (exact_mask, exact_ratio)
        if exact_ratio >= cfg["max_exact_ratio"] or exact_ratio == 1.0:
            return _fallback(
                "high_exact_ratio",
                f"exact_block_ratio={exact_ratio:.3f} >= {cfg['max_exact_ratio']}",
            )

    h_q = int(q_valid.shape[2])
    h_kv = int(k_valid.shape[2])
    if h_kv <= 0 or h_q % h_kv != 0:
        return _fallback("unsupported_gqa", f"h_q={h_q}, h_kv={h_kv}")
    if cfg["version"] == 2:
        arch = torch.cuda.get_device_capability(q_valid.device)
        if arch not in ((10, 3), (12, 0)):
            return _fallback(
                "unsupported_sol2_arch",
                f"Sol-Attn2 requires SM103 or SM120, got {arch}",
            )
        if not math.isclose(softmax_scale, _SOL_HEAD_DIM**-0.5, rel_tol=1e-6):
            return _fallback("unsupported_sol2_scale")
        if cfg["protect_nonvideo"] and sol_modality_valid is None:
            return _fallback("missing_sol2_modality")
        try:
            out, lse = _sol2_mixed(
                q_valid, k_valid, v_valid, cfg, exact_mask, sol_force_mask_cache
            )
        except ImportError as exc:
            return _fallback("sol_attn2_not_installed", str(exc))
        except NotImplementedError as exc:
            return _fallback("unsupported_kernel", str(exc))
        if stats is not None:
            if not stats.sparse_calls:
                logger.info(
                    "MAGI-2 Sol-Attn2 active on SM%d%d, beta=%s", *arch, cfg["beta"]
                )
            stats.record_sparse(f"sol_attn2:sm{arch[0]}{arch[1]}")
        return apply_attention_sink_and_pad(out, lse, sink, total_len)

    try:
        from sol_attn import get_sol_attn_backend, sol_attn
    except ImportError as exc:
        return _fallback("sol_attn_not_installed", str(exc))

    global _SOL_PARAMS_CACHE
    if _SOL_PARAMS_CACHE is None:
        _SOL_PARAMS_CACHE = frozenset(inspect.signature(sol_attn).parameters)

    kv_splits = _resolve_kv_splits(q_valid, cfg["kv_splits"])
    arch = tuple(torch.cuda.get_device_capability(q_valid.device))
    if arch != (9, 0) and kv_splits != 1:
        _log_fallback_once(
            "kv_splits_clamped_non_sm90",
            f"kv_splits={kv_splits} unsupported on SM{arch[0]}{arch[1]}; using kv_splits=1",
        )
        kv_splits = 1
    route_size = _SOL_BLOCK_SIZE**2
    if kv_splits > (valid + route_size - 1) // route_size:
        kv_splits = 1

    if want_mask:
        if "exact_block_mask" not in _SOL_PARAMS_CACHE:
            return _fallback(
                "missing_exact_block_mask",
                "installed sol_attn lacks exact_block_mask; refusing unprotected sparse attention",
            )

    gqa = h_q // h_kv
    chunk = resolve_gqa_head_chunk(h_q, h_kv, cfg["gqa_head_chunk"])
    step_tau = resolve_step_tau(cfg["tau"], step)

    call_kwargs = {
        "scale": softmax_scale,
        "tau": step_tau,
        "thresh_type": cfg["thresh_type"],
        "kv_splits": kv_splits,
    }
    if exact_mask is not None:
        call_kwargs["exact_block_mask"] = exact_mask
    missing = call_kwargs.keys() - _SOL_PARAMS_CACHE
    if missing:
        return _fallback("unsupported_parameters", str(sorted(missing)))

    try:
        if gqa == 1:
            res = sol_attn(
                q_valid.contiguous(),
                k_valid.contiguous(),
                v_valid.contiguous(),
                **call_kwargs,
            )
            if not (isinstance(res, tuple) and len(res) == 2):
                return _fallback(
                    "missing_lse",
                    "sol_attn did not return (out, lse); cannot apply learned sinks",
                )
            out, lse = res
        else:
            out = torch.empty_like(q_valid)
            lse = torch.empty(
                (1, valid, h_q), device=q_valid.device, dtype=torch.float32
            )
            for kv_idx in range(h_kv):
                k_sub = (
                    k_valid[:, :, kv_idx : kv_idx + 1]
                    .expand(1, valid, chunk, _SOL_HEAD_DIM)
                    .contiguous()
                )
                v_sub = (
                    v_valid[:, :, kv_idx : kv_idx + 1]
                    .expand(1, valid, chunk, _SOL_HEAD_DIM)
                    .contiguous()
                )
                for sub in range(0, gqa, chunk):
                    q_lo = kv_idx * gqa + sub
                    q_hi = q_lo + chunk
                    q_sub = q_valid[:, :, q_lo:q_hi].contiguous()
                    res = sol_attn(q_sub, k_sub, v_sub, **call_kwargs)
                    if not (isinstance(res, tuple) and len(res) == 2):
                        return _fallback(
                            "missing_lse",
                            "sol_attn did not return (out, lse); cannot apply learned sinks",
                        )
                    out[:, :, q_lo:q_hi].copy_(res[0])
                    lse[:, :, q_lo:q_hi].copy_(res[1])
                del k_sub, v_sub
    except NotImplementedError as exc:
        return _fallback("unsupported_kernel", str(exc))

    if stats is not None:
        if stats.sparse_calls == 0:
            logger.info(
                "MAGI-2 Sol attention active on %s",
                get_sol_attn_backend(q_valid.device),
            )
        stats.record_sparse(f"sol_attn:{get_sol_attn_backend(q_valid.device)}")

    # Apply MAGI-2 learned sinks using FP32 LSE [1, H_q, valid] (NOT sol_attn sink_tokens!).
    return apply_attention_sink_and_pad(
        out,
        lse.transpose(1, 2).contiguous(),
        sink,
        total_len,
    )
