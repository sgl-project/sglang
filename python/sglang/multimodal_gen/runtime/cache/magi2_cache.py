# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 modality calibration and video KV reuse for Cache-DiT."""

from collections import deque
from typing import TYPE_CHECKING, Any, List, Optional

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from .cache_dit_integration import CacheDitConfig

logger = init_logger(__name__)

_VALID_MODALITY_CALIBRATORS = frozenset(
    {
        None,
        "same",
        "plain",
        "ts_o1",
        "ts_o2",
        "time_o1",
        "foca",
        "hicache",
        "brace",
        "never_skip",
    }
)
_VALID_ASYM_KV_DTYPES = frozenset({"bf16", "fp8"})
_FP8_E4M3_MAX = 448.0

_MODALITY_VIDEO_ID = 0
_MODALITY_AUDIO_ID = 1
_MODALITY_TEXT_ID = 2


def _shifted_flow_timesteps(num_steps: int, shift: float) -> list[float]:
    steps = max(int(num_steps), 1)
    u = [1.0 - i / float(steps) for i in range(steps + 1)]
    return [shift * x / (1.0 + (shift - 1.0) * x) for x in u[:-1]]


class _ModalitySliceCalibrator:
    """Single-modality residual extrapolator (video / audio / text).

    Pure-video slices use exact cache-dit ``TaylorSeerState`` in native dtype
    for zero extra VRAM/FLOPs; tiny non-video slices (audio ~0.2%, text ~0.1%)
    keep state in FP32 to avoid BF16 finite-difference quantization error.
    """

    def __init__(
        self,
        mode: str,
        *,
        order: int = 2,
        alpha1: float = 1.0,
        beta2: float = 1.0,
        fp32_state: bool = False,
        num_steps: int = 16,
        schedule_shift: float = 3.0,
        hicache_sigma: float = 0.5,
        brace_capacity: int = 3,
        brace_gamma: float = 0.7,
    ) -> None:
        self.mode = mode
        self.order = order
        self.alpha1 = alpha1
        self.beta2 = beta2
        self.fp32_state = fp32_state
        self.schedule_shift = schedule_shift
        self.hicache_sigma = hicache_sigma
        self.brace_capacity = brace_capacity
        self.brace_gamma = brace_gamma
        self.reset(num_steps=num_steps)

    def _build_ext_state(self):
        if self.mode == "foca":
            from cache_dit.caching.cache_contexts.calibrators.foca import FoCaState

            return FoCaState()
        if self.mode == "hicache":
            from cache_dit.caching.cache_contexts.calibrators.hicache import (
                HiCacheState,
            )

            return HiCacheState(n_derivatives=self.order, sigma=self.hicache_sigma)
        if self.mode == "brace":
            from cache_dit.caching.cache_contexts.calibrators.brace import BRACEState

            return BRACEState(capacity=self.brace_capacity, gamma=self.brace_gamma)
        return None

    def reset(self, *, num_steps: Optional[int] = None) -> None:
        if num_steps is not None:
            self.tau = _shifted_flow_timesteps(num_steps, self.schedule_shift)
        self._ts_state = None
        self._ext_state = self._build_ext_state()
        self._last_y: Optional[torch.Tensor] = None
        self._snaps: deque[tuple[int, torch.Tensor]] = deque(maxlen=2)

    def mark_step_begin(self) -> None:
        if self._ext_state is not None:
            self._ext_state.mark_step_begin()
        if self._ts_state is not None:
            self._ts_state.mark_step_begin()

    def update(self, y: torch.Tensor, step: int) -> None:
        if y.numel() == 0:
            return
        y_store = y.float() if self.fp32_state else y
        if self.mode == "plain":
            self._last_y = y_store
            return
        if self.mode == "time_o1":
            if self._snaps and self._snaps[-1][1].shape != y_store.shape:
                self._snaps.clear()
            self._snaps.append((step, y_store))
            return
        if self._ext_state is not None:
            self._ext_state.update(y_store)
            return
        if self._ts_state is None:
            from cache_dit.caching.cache_contexts.calibrators.taylorseer import (
                TaylorSeerState,
            )

            self._ts_state = TaylorSeerState(n_derivatives=self.order)
        self._ts_state.update(y_store)

    def approximate(self, out_dtype: Any, step: int) -> torch.Tensor:
        if self.mode == "plain":
            assert self._last_y is not None
            return self._last_y.to(out_dtype)
        if self.mode == "time_o1":
            last, current = self._snaps[-1]
            if len(self._snaps) < 2:
                return current.to(out_dtype)
            prev, previous = self._snaps[0]
            t0, t1, ts = (
                self.tau[min(i, len(self.tau) - 1)] for i in (last, prev, step)
            )
            dt = t0 - t1
            if abs(dt) < 1e-12:
                return current.to(out_dtype)
            a1 = self.alpha1 * (ts - t0) / dt
            return (current * (1.0 + a1) + previous * (-a1)).to(out_dtype)
        if self._ext_state is not None:
            return self._ext_state.approximate().to(out_dtype)
        assert self._ts_state is not None
        if self.alpha1 == 1.0 and self.beta2 == 1.0:
            return self._ts_state.approximate().to(out_dtype)
        elapsed = (
            self._ts_state.current_step - self._ts_state.last_non_approximated_step
        )
        derivs = self._ts_state.state["dY_current"]
        out = derivs[0]
        if len(derivs) > 1 and derivs[1] is not None:
            out = out + derivs[1] * (self.alpha1 * elapsed)
        if len(derivs) > 2 and derivs[2] is not None:
            out = out + derivs[2] * (0.5 * self.beta2 * (elapsed**2))
        return out.to(out_dtype)


class _Magi2ModalitySplitCalibrator:
    """Modality-split residual calibrator for ``Magi2BaseDiT``.

    Reads ``sorted_ids`` from the ``CachedBlocks`` forward pre-hook once per
    request (zero per-step host sync). Ranks holding only video tokens take a
    zero-copy fast path identical to stock ``TaylorSeerCalibrator``; ranks with
    audio/text tokens apply independent modality policies in FP32.
    """

    def __init__(
        self,
        *,
        video_order: int,
        video_mode: Optional[str] = None,
        audio_mode: Optional[str],
        audio_alpha1: float = 1.0,
        audio_beta2: float = 0.5,
        audio_schedule_shift: float = 3.0,
        text_mode: Optional[str] = None,
        num_steps: int = 16,
        hicache_order: int = 2,
        hicache_sigma: float = 0.5,
        brace_capacity: int = 3,
        brace_gamma: float = 0.7,
    ) -> None:
        self.video_order = video_order
        self.video_mode = (
            video_mode if video_mode not in (None, "same", "taylorseer") else "ts"
        )
        self.hicache_order = hicache_order
        self.hicache_sigma = hicache_sigma
        self.brace_capacity = brace_capacity
        self.brace_gamma = brace_gamma
        self.audio_mode = (
            audio_mode if audio_mode not in (None, "same") else self.video_mode
        )
        self.audio_alpha1 = audio_alpha1
        self.audio_beta2 = audio_beta2
        self.audio_schedule_shift = audio_schedule_shift
        self.text_mode = (
            text_mode if text_mode not in (None, "same") else self.audio_mode
        )
        self.num_steps = num_steps
        self.current_step = -1
        self._pending_ids: Optional[torch.Tensor] = None
        self._seq_len: Optional[int] = None
        self._vid_end: Optional[int] = None
        self._aud_end: Optional[int] = None
        self._non_contiguous_masks: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        self._out_dtype: Any = getattr(torch, "bfloat16", None)
        self._trackers: dict[str, tuple[_ModalitySliceCalibrator, ...]] = {}

    def set_pending_modality_ids(self, modality_ids: torch.Tensor) -> None:
        self._pending_ids = modality_ids

    def _make_slice_calibrator(
        self, mode: str, *, is_video: bool, is_audio: bool
    ) -> _ModalitySliceCalibrator:
        mode = self.video_mode if is_video else mode
        order = {
            "plain": 0,
            "time_o1": 1,
            "ts_o1": 1,
            "ts_o2": 2,
            "hicache": self.hicache_order,
        }.get(mode, self.video_order)
        tuned = is_audio and mode in ("time_o1", "ts_o1", "ts_o2")
        eff_mode = (
            mode if mode in ("plain", "time_o1", "foca", "hicache", "brace") else "ts"
        )
        return _ModalitySliceCalibrator(
            eff_mode,
            order=order,
            fp32_state=not is_video,
            num_steps=self.num_steps,
            alpha1=self.audio_alpha1 if tuned else 1.0,
            beta2=0.0
            if mode == "ts_o1"
            else self.audio_beta2
            if tuned and mode == "ts_o2"
            else 1.0,
            schedule_shift=self.audio_schedule_shift if mode == "time_o1" else 3.0,
            hicache_sigma=self.hicache_sigma,
            brace_capacity=self.brace_capacity,
            brace_gamma=self.brace_gamma,
        )

    def _get_trackers(self, name: str):
        if name not in self._trackers:
            trackers = tuple(
                self._make_slice_calibrator(mode, is_video=i == 0, is_audio=i == 1)
                for i, mode in enumerate(
                    (self.video_mode, self.audio_mode, self.text_mode)
                )
            )
            for _ in range(self.current_step + 1):
                for tracker in trackers:
                    tracker.mark_step_begin()
            self._trackers[name] = trackers
        return self._trackers[name]

    def _ensure_layout(self, seq_len: int) -> None:
        if self._seq_len == seq_len and (
            self._vid_end is not None or self._non_contiguous_masks is not None
        ):
            return
        ids = self._pending_ids
        if ids is None or ids.ndim != 1 or ids.shape[0] != seq_len:
            self._seq_len = seq_len
            self._vid_end = seq_len
            self._aud_end = seq_len
            self._non_contiguous_masks = None
            return
        n_v, n_a, unsorted = torch.stack(
            (
                (ids == _MODALITY_VIDEO_ID).sum(),
                (ids == _MODALITY_AUDIO_ID).sum(),
                (ids[1:] < ids[:-1]).any().to(torch.long)
                if seq_len > 1
                else ids.new_zeros(()),
            )
        ).tolist()
        self._seq_len = seq_len
        if unsorted:
            self._vid_end = None
            self._aud_end = None
            self._non_contiguous_masks = (
                ids == _MODALITY_VIDEO_ID,
                ids == _MODALITY_AUDIO_ID,
                ids == _MODALITY_TEXT_ID,
            )
        else:
            self._non_contiguous_masks = None
            self._vid_end = int(n_v)
            self._aud_end = int(n_v + n_a)

    def reset_cache(self, *, num_inference_steps: Optional[int] = None) -> None:
        if num_inference_steps is not None:
            self.num_steps = int(num_inference_steps)
        self.current_step = -1
        self._seq_len = None
        self._vid_end = None
        self._aud_end = None
        self._non_contiguous_masks = None
        for group in self._trackers.values():
            for tracker in group:
                tracker.reset(num_steps=self.num_steps)

    def mark_step_begin(self, *args, **kwargs) -> None:
        self.current_step += 1
        for group in self._trackers.values():
            for tracker in group:
                tracker.mark_step_begin()

    def _active_slices(self, trackers):
        if self._non_contiguous_masks is not None:
            for mask, tracker in zip(self._non_contiguous_masks, trackers):
                if mask.any():
                    yield mask, tracker
        else:
            starts = (0, self._vid_end, self._aud_end)
            ends = (self._vid_end, self._aud_end, self._seq_len)
            for lo, hi, tracker in zip(starts, ends, trackers):
                if lo < hi:
                    yield slice(lo, hi), tracker

    def update(self, Y: torch.Tensor, name: str = "default") -> None:
        self._out_dtype = Y.dtype
        trackers = self._get_trackers(name)
        self._ensure_layout(Y.shape[0])
        if self._vid_end == Y.shape[0]:
            trackers[0].update(Y, self.current_step)
            return
        for rows, tracker in self._active_slices(trackers):
            tracker.update(Y[rows], self.current_step)

    def approximate(self, name: str = "default") -> torch.Tensor:
        trackers = self._get_trackers(name)
        if self._vid_end == self._seq_len:
            return trackers[0].approximate(self._out_dtype, self.current_step)
        parts = []
        out = None
        for rows, tracker in self._active_slices(trackers):
            part = tracker.approximate(self._out_dtype, self.current_step)
            if self._non_contiguous_masks is None:
                parts.append(part)
            else:
                if out is None:
                    out = part.new_empty((self._seq_len, *part.shape[1:]))
                out[rows] = part
        if out is not None:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def __repr__(self) -> str:
        return (
            f"Magi2ModalitySplitCalibrator(video={self.video_mode}({self.video_order}), "
            f"audio={self.audio_mode}(a1={self.audio_alpha1}, b2={self.audio_beta2}), "
            f"text={self.text_mode})"
        )


_MISSING = object()


def _patch_cm_attr(
    transformer: torch.nn.Module, context_manager: Any, name: str, value: Any
) -> None:
    # Snapshot only instance overrides so inherited methods rebind on disable.
    patches = vars(transformer).setdefault("_sglang_magi2_cm_patches", [])
    patches.append((context_manager, name, vars(context_manager).get(name, _MISSING)))
    setattr(context_manager, name, value)


def _attach_modality_split_calibrator(
    transformer: torch.nn.Module,
    context_manager,
    calibrator: _Magi2ModalitySplitCalibrator,
) -> None:
    """Bind a modality-split calibrator to ``context_manager`` and hook ``blocks[0]``."""
    _patch_cm_attr(
        transformer, context_manager, "_sglang_modality_calibrator", calibrator
    )
    orig_get_calibrator = context_manager.get_calibrator

    def _get_calibrator():
        _, encoder_calibrator = orig_get_calibrator()
        return calibrator, encoder_calibrator

    _patch_cm_attr(transformer, context_manager, "get_calibrator", _get_calibrator)

    orig_mark_step_begin = context_manager.mark_step_begin

    def _mark_step_begin():
        orig_mark_step_begin()
        ctx = context_manager.get_context()
        if ctx.get_current_transformer_step() == 0:
            calibrator.reset_cache()
        calibrator.mark_step_begin()

    _patch_cm_attr(transformer, context_manager, "mark_step_begin", _mark_step_begin)

    blocks = getattr(transformer, "blocks", None)
    if blocks is not None and len(blocks) > 0:

        def _capture_modality_ids(_module, args):
            if len(args) >= 2 and isinstance(args[1], torch.Tensor):
                calibrator.set_pending_modality_ids(args[1])

        transformer._sglang_cache_dit_modality_hook = blocks[
            0
        ].register_forward_pre_hook(_capture_modality_ids)


def _parse_optional_gib(env_name: str, raw: str | None) -> Optional[float]:
    if raw is None:
        return None
    token = raw.strip().lower()
    if token in ("", "none", "auto", "off", "false"):
        return None
    try:
        val = float(token)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r (expected float GiB)", env_name, raw)
        return None
    return val if val > 0.0 else None


def _parse_asym_kv_offload_mode() -> str:
    raw = envs.SGLANG_MAGI2_ASYM_KV_OFFLOAD.strip().lower()
    if raw == "always":
        return "always"
    if raw in ("1", "true", "yes", "on", "fallback", "auto"):
        return "fallback"
    return "off"


class _Magi2AsymCacheController:
    """Replay audio/text against cached post-RoPE video KV on skipped steps.

    Capture only the middle blocks needed by the next cached step. All ranks
    agree on GPU, CPU offload or ordinary Cache-DiT before allocating buffers.
    """

    def __init__(
        self,
        *,
        num_steps: int,
        max_warmup_steps: int = 0,
        steps_computation_mask: Optional[List[int]] = None,
        steps_computation_policy: str = "dynamic",
        kv_dtype: str = "bf16",
    ) -> None:
        self._num_steps = int(num_steps)
        self._max_warmup_steps = int(max_warmup_steps)
        self._mask: Optional[list[int]] = (
            list(steps_computation_mask) if steps_computation_mask is not None else None
        )
        self._policy = str(steps_computation_policy or "dynamic")
        self._kv_dtype = str(kv_dtype or "bf16").strip().lower()
        if self._kv_dtype not in _VALID_ASYM_KV_DTYPES:
            raise ValueError(
                f"Unsupported asym_kv_dtype {kv_dtype!r}; "
                f"expected one of {sorted(_VALID_ASYM_KV_DTYPES)}."
            )
        self.current_step: int = -1
        # Stores (k_buf, v_buf) for bf16, or (k_q, v_q, k_scale, v_scale) for fp8.
        self._kv_by_block: dict[int, tuple[torch.Tensor, ...]] = {}
        self._fwd: Optional[dict[str, Any]] = None
        self._kv_mode: Optional[str] = None
        self._kv_budget_v_len: Optional[int] = None

    def clear_kv(self) -> None:
        self._kv_by_block.clear()
        if self._fwd is not None:
            self._fwd.pop("nv_metadata", None)
        self._kv_mode = None
        self._kv_budget_v_len = None

    def reset(
        self,
        *,
        num_inference_steps: Optional[int] = None,
        steps_computation_mask: Optional[List[int]] = None,
        steps_computation_policy: Optional[str] = None,
    ) -> None:
        if num_inference_steps is not None:
            self._num_steps = int(num_inference_steps)
        if steps_computation_mask is not None:
            self._mask = list(steps_computation_mask)
        if steps_computation_policy is not None:
            self._policy = str(steps_computation_policy)
        self.current_step = -1
        self.clear_kv()

    def sync_from_cache_config(self, cache_config: Any) -> None:
        if cache_config is None:
            return
        n_steps = getattr(cache_config, "num_inference_steps", None)
        if n_steps is not None:
            self._num_steps = int(n_steps)
        warmup = getattr(cache_config, "max_warmup_steps", None)
        if warmup is not None:
            self._max_warmup_steps = int(warmup)
        mask = getattr(cache_config, "steps_computation_mask", None)
        if mask is not None:
            self._mask = list(mask)
        policy = getattr(cache_config, "steps_computation_policy", None)
        if policy is not None:
            self._policy = str(policy)

    def on_step_begin(self, step: int, cache_config: Any = None) -> None:
        self.sync_from_cache_config(cache_config)
        self.current_step = int(step)
        if self.current_step == 0:
            self.clear_kv()

    def _static_mask(self) -> Optional[list[int]]:
        if (
            self._policy == "static"
            and self._mask is not None
            and len(self._mask) == self._num_steps
        ):
            return self._mask
        return None

    def should_capture_kv_on_step(self, step: int) -> bool:
        mask = self._static_mask()
        if mask is not None:
            return 0 <= step < len(mask) - 1 and mask[step + 1] == 0
        return step >= max(0, self._max_warmup_steps - 1) and step < self._num_steps - 1

    def is_past_last_cache_step(self, step: int) -> bool:
        mask = self._static_mask()
        if mask is not None:
            return 0 not in mask[max(0, step + 1) :]
        return step >= self._num_steps - 1

    @property
    def is_active(self) -> bool:
        return self._fwd is not None and bool(self._fwd["active"])

    def begin_forward(
        self,
        *,
        coords: torch.Tensor,
        modality: torch.Tensor,
        valid: int,
        video_prefix_len: int,
        count: int,
        start: int,
        perm,
        inv_perm,
        bands: torch.Tensor,
        group,
        size: int,
        rank: int,
        rope_fn,
    ) -> None:
        active = 0 < video_prefix_len < valid
        self._fwd = {
            "active": active,
            "coords": coords,
            "modality": modality,
            "valid": int(valid),
            "video_prefix_len": int(video_prefix_len),
            "count": int(count),
            "start": int(start),
            "perm": perm,
            "inv_perm": inv_perm,
            "bands": bands,
            "group": group,
            "size": int(size),
            "rank": int(rank),
            "rope_fn": rope_fn,
        }

    def end_forward(self) -> None:
        cb = getattr(self, "_clear_capture_callbacks", None)
        if cb is not None:
            cb()
        self._fwd = None

    def resolve_kv_storage_mode(
        self,
        mn_blocks,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ) -> str:
        """Synchronized HBM budget guard returning ``'gpu'``, ``'cpu_offload'``, or ``'disabled'``."""
        assert self._fwd is not None
        f = self._fwd
        v_len = f["video_prefix_len"]
        if not mn_blocks or v_len <= 0:
            return "gpu"
        if self._kv_mode is not None and self._kv_budget_v_len == v_len:
            return self._kv_mode

        dev = device if device is not None else f["coords"].device
        offload_policy = _parse_asym_kv_offload_mode()
        if offload_policy == "always":
            self._kv_mode = "cpu_offload"
            self._kv_budget_v_len = v_len
            return self._kv_mode

        store_dtype = torch.float8_e4m3fn if self._kv_dtype == "fp8" else dtype
        # Drop stale mismatched-shape buffers before measuring available HBM.
        stale = [
            blk_idx
            for blk_idx, entry in self._kv_by_block.items()
            if entry[0].size(1) != v_len or entry[0].dtype != store_dtype
        ]
        for blk_idx in stale:
            del self._kv_by_block[blk_idx]

        elem_size = torch.empty((), dtype=store_dtype).element_size()
        scale_bytes_per_token_head = 4 if self._kv_dtype == "fp8" else 0
        kv_bytes_needed = 0
        additional_bytes = 0
        for blk in mn_blocks:
            attn = blk.attention
            h_kv_local = attn.num_kv_heads // attn.size
            head_dim = attn.dim
            blk_bytes = (
                2
                * v_len
                * h_kv_local
                * (head_dim * elem_size + scale_bytes_per_token_head)
            )
            kv_bytes_needed += blk_bytes
            entry = self._kv_by_block.get(blk.layer_idx)
            target_shape = (1, v_len, h_kv_local, head_dim)
            if (
                entry is None
                or entry[0].shape != target_shape
                or entry[0].dtype != store_dtype
                or entry[0].device != dev
            ):
                additional_bytes += blk_bytes

        local_fits = True
        max_gib = _parse_optional_gib(
            "SGLANG_MAGI2_ASYM_KV_MAX_GIB", envs.SGLANG_MAGI2_ASYM_KV_MAX_GIB
        )
        if max_gib is not None and kv_bytes_needed > int(max_gib * (1024**3)):
            local_fits = False

        avail_bytes: Optional[int] = None
        if local_fits and dev.type == "cuda" and additional_bytes > 0:
            free_driver, _total = torch.cuda.mem_get_info(dev)
            cached_free = max(
                0,
                torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev),
            )
            avail_bytes = int(free_driver + cached_free)
            headroom_gib = _parse_optional_gib(
                "SGLANG_MAGI2_ASYM_KV_HEADROOM_GIB",
                envs.SGLANG_MAGI2_ASYM_KV_HEADROOM_GIB,
            )
            if headroom_gib is not None:
                headroom_bytes = int(headroom_gib * (1024**3))
            elif additional_bytes >= 256 * (1024**2):
                headroom_bytes = min(
                    max(4 * (1024**3), 2 * additional_bytes), 12 * (1024**3)
                )
            else:
                headroom_bytes = additional_bytes // 2
            if additional_bytes + headroom_bytes > avail_bytes:
                local_fits = False

        size = f["size"]
        group = f["group"]
        if size > 1 and dist.is_initialized():
            vote = torch.tensor([1 if local_fits else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
            fits = bool(vote.item())
        else:
            fits = local_fits

        if fits:
            self._kv_mode = "gpu"
        else:
            kv_gib = kv_bytes_needed / float(1024**3)
            avail_str = (
                f"{avail_bytes / float(1024**3):.2f} GiB"
                if avail_bytes is not None
                else "n/a"
            )
            self._kv_mode = (
                "cpu_offload" if offload_policy == "fallback" else "disabled"
            )
            if self._kv_mode == "disabled":
                self._kv_by_block.clear()
            logger.warning(
                "MAGI-2 asymmetric Cache-DiT KV budget (%.2f GiB, v_len=%d) "
                "exceeded HBM guard (avail=%s, max_gib=%s); mode=%s",
                kv_gib,
                v_len,
                avail_str,
                max_gib,
                self._kv_mode,
            )
        self._kv_budget_v_len = v_len
        return self._kv_mode

    def make_capture_fn(self, block_idx: int, h_kv_local: int):
        assert self._fwd is not None
        v_len = self._fwd["video_prefix_len"]
        offload_cpu = self._kv_mode == "cpu_offload"
        captured_slots: set[int] = set()

        def _capture(k: torch.Tensor, v: torch.Tensor, kv0: int, kvc: int) -> None:
            if kv0 in captured_slots or k.size(1) < v_len:
                return
            captured_slots.add(kv0)
            target_shape = (1, v_len, h_kv_local, k.size(-1))
            target_device = torch.device("cpu") if offload_cpu else k.device
            use_fp8 = self._kv_dtype == "fp8"
            store_dtype = torch.float8_e4m3fn if use_fp8 else k.dtype
            entry = self._kv_by_block.get(block_idx)
            if (
                entry is None
                or entry[0].shape != target_shape
                or entry[0].dtype != store_dtype
                or entry[0].device != target_device
            ):
                options = dict(
                    device=target_device, pin_memory=offload_cpu and k.is_cuda
                )
                if use_fp8:
                    scale_shape = (1, v_len, h_kv_local, 1)
                    entry = (
                        torch.empty(target_shape, dtype=torch.float8_e4m3fn, **options),
                        torch.empty(target_shape, dtype=torch.float8_e4m3fn, **options),
                        torch.empty(scale_shape, dtype=torch.float32, **options),
                        torch.empty(scale_shape, dtype=torch.float32, **options),
                    )
                else:
                    entry = (
                        torch.empty(target_shape, dtype=k.dtype, **options),
                        torch.empty(target_shape, dtype=v.dtype, **options),
                    )
                self._kv_by_block[block_idx] = entry
            if use_fp8:
                k_buf, v_buf, k_sc, v_sc = entry
                ks = k[:, :v_len]
                vs = v[:, :v_len]
                ks_amax = ks.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12)
                vs_amax = vs.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12)
                kq = (
                    (ks * (_FP8_E4M3_MAX / ks_amax).to(ks.dtype))
                    .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )
                vq = (
                    (vs * (_FP8_E4M3_MAX / vs_amax).to(vs.dtype))
                    .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )
                k_buf[:, :, kv0 : kv0 + kvc, :].copy_(kq)
                v_buf[:, :, kv0 : kv0 + kvc, :].copy_(vq)
                k_sc[:, :, kv0 : kv0 + kvc, :].copy_(ks_amax / _FP8_E4M3_MAX)
                v_sc[:, :, kv0 : kv0 + kvc, :].copy_(vs_amax / _FP8_E4M3_MAX)
            else:
                k_buf, v_buf = entry
                k_buf[:, :, kv0 : kv0 + kvc, :].copy_(k[:, :v_len])
                v_buf[:, :, kv0 : kv0 + kvc, :].copy_(v[:, :v_len])

        return _capture

    def has_cached_kv_for(self, blocks) -> bool:
        if not self.is_active or self._kv_mode == "disabled":
            return False
        v_len = self._fwd["video_prefix_len"]
        for blk in blocks:
            entry = self._kv_by_block.get(blk.layer_idx)
            if entry is None or entry[0].size(1) != v_len:
                return False
        return True

    def _nv_metadata(self):
        assert self._fwd is not None
        f = self._fwd
        # Tensor storage can be reused across forwards, even at the same shape.
        if "nv_metadata" in f:
            return f["nv_metadata"]
        v_len = f["video_prefix_len"]
        valid = f["valid"]
        coords = f["coords"]
        modality = f["modality"]
        ids_nv = modality[v_len:valid]
        rope_nv = f["rope_fn"](coords[v_len:valid], f["bands"])
        if ids_nv.numel() > 1 and bool((ids_nv[1:] < ids_nv[:-1]).any().item()):
            perm_nv = ids_nv.argsort(stable=True)
            inv_perm_nv = perm_nv.argsort()
        else:
            perm_nv = inv_perm_nv = slice(None)
        ids_nv_sorted = ids_nv[perm_nv]
        f["nv_metadata"] = (ids_nv_sorted, rope_nv, perm_nv, inv_perm_nv)
        return f["nv_metadata"]

    def gather_nonvideo(self, hidden_after_fn: torch.Tensor) -> torch.Tensor:
        """Gather global native-order non-video hidden states ``[N_nv, S, C]`` to all ranks."""
        assert self._fwd is not None
        f = self._fwd
        v_len = f["video_prefix_len"]
        valid = f["valid"]
        count, size, rank = f["count"], f["size"], f["rank"]
        group = f["group"]
        h_native = hidden_after_fn[f["inv_perm"]]
        if size == 1:
            return h_native[v_len:valid].contiguous()

        first, last = v_len // count, (valid - 1) // count
        shape = hidden_after_fn.shape[1:]
        if first == last:
            # Most requests place all non-video rows on one rank.
            if rank == first:
                h_nv = h_native[v_len - f["start"] : valid - f["start"]].contiguous()
            else:
                h_nv = hidden_after_fn.new_empty((valid - v_len, *shape))
            src = first if group is None else dist.get_global_rank(group, first)
            dist.broadcast(h_nv, src=src, group=group)
            return h_nv

        spans = [
            (max(r * count, v_len), min((r + 1) * count, valid)) for r in range(size)
        ]
        max_len = max(hi - lo for lo, hi in spans)
        send = hidden_after_fn.new_zeros((max_len, *shape))
        lo, hi = spans[rank]
        if hi > lo:
            send[: hi - lo].copy_(h_native[lo - f["start"] : hi - f["start"]])
        flat = send.new_empty((size * max_len, *shape))
        dist.all_gather_into_tensor(flat, send, group=group)
        gathered = flat.view(size, max_len, *shape)
        h_nv = send.new_empty((valid - v_len, *shape))
        for r, (lo, hi) in enumerate(spans):
            if hi > lo:
                h_nv[lo - v_len : hi - v_len].copy_(gathered[r, : hi - lo])
        return h_nv

    def run_nonvideo_middle_blocks(
        self, h_nv_native: torch.Tensor, mn_blocks
    ) -> torch.Tensor:
        assert self._fwd is not None
        group = self._fwd["group"]
        ids_nv_sorted, rope_nv, perm_nv, inv_perm_nv = self._nv_metadata()
        h_nv = h_nv_native[perm_nv]
        dev = h_nv.device
        for blk in mn_blocks:
            entry = self._kv_by_block[blk.layer_idx]
            if len(entry) == 4:
                k_q, v_q, k_sc, v_sc = entry
                if k_q.device != dev:
                    k_q = k_q.to(dev, non_blocking=True)
                    v_q = v_q.to(dev, non_blocking=True)
                    k_sc = k_sc.to(dev, non_blocking=True)
                    v_sc = v_sc.to(dev, non_blocking=True)
                k_vid = k_q.to(h_nv.dtype) * k_sc.to(h_nv.dtype)
                v_vid = v_q.to(h_nv.dtype) * v_sc.to(h_nv.dtype)
            else:
                k_vid, v_vid = entry
                if k_vid.device != dev:
                    k_vid = k_vid.to(dev, non_blocking=True)
                    v_vid = v_vid.to(dev, non_blocking=True)
            # Enter the block through nn.Module so layerwise offload loads and
            # releases its weights on cached steps too.
            h_nv = blk(
                h_nv,
                ids_nv_sorted,
                rope_nv,
                valid=None,
                perm=perm_nv,
                inv_perm=inv_perm_nv,
                cached_video_kv=(k_vid, v_vid, group),
            )
        return h_nv[inv_perm_nv]

    def splice_nonvideo(
        self, h_video_extrapolated: torch.Tensor, h_nv_native: torch.Tensor
    ) -> torch.Tensor:
        assert self._fwd is not None
        f = self._fwd
        v_len = f["video_prefix_len"]
        valid = f["valid"]
        count = f["count"]
        start = f["start"]
        nv_g_start = max(start, v_len)
        nv_g_end = min(start + count, valid)
        local_nv_len = max(0, nv_g_end - nv_g_start)
        if local_nv_len == 0:
            return h_video_extrapolated

        l_start = nv_g_start - start
        l_end = nv_g_end - start
        nv_part = h_nv_native[nv_g_start - v_len : nv_g_end - v_len]
        perm = f["perm"]
        if isinstance(perm, slice):
            parts = []
            if l_start > 0:
                parts.append(h_video_extrapolated[:l_start])
            parts.append(nv_part)
            if l_end < count:
                parts.append(h_video_extrapolated[l_end:])
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        h_native = h_video_extrapolated[f["inv_perm"]].clone()
        h_native[l_start:l_end] = nv_part
        return h_native[perm]


def _attach_magi2_asym_cache_controller(
    transformer: torch.nn.Module,
    context_manager,
    asym_ctrl: _Magi2AsymCacheController,
    *,
    fn_blocks: int,
    bn_blocks: int,
) -> None:
    """Attach asymmetric video-skip / audio-compute hooks to a mounted ``Magi2BaseDiT``."""
    blocks = getattr(transformer, "blocks", None)
    if blocks is None or len(blocks) == 0:
        return
    if not (
        hasattr(context_manager, "can_cache")
        and hasattr(context_manager, "apply_cache")
        and hasattr(context_manager, "set_Bn_buffer")
    ):
        return

    all_blocks = tuple(blocks)
    n_total = len(all_blocks)

    def _get_mn_blocks():
        fn = (
            int(context_manager.Fn_compute_blocks())
            if hasattr(context_manager, "Fn_compute_blocks")
            else int(fn_blocks)
        )
        bn = (
            int(context_manager.Bn_compute_blocks())
            if hasattr(context_manager, "Bn_compute_blocks")
            else int(bn_blocks)
        )
        end = max(fn, n_total - bn)
        return all_blocks[fn:end]

    def _clear_capture_callbacks() -> None:
        for blk in all_blocks:
            attn = getattr(blk, "attention", None)
            if attn is not None and getattr(attn, "_asym_kv_capture", None) is not None:
                attn._asym_kv_capture = None

    asym_ctrl._clear_capture_callbacks = _clear_capture_callbacks
    transformer._sglang_asym_cache_controller = asym_ctrl
    _patch_cm_attr(
        transformer, context_manager, "_sglang_asym_cache_controller", asym_ctrl
    )

    orig_mark_step_begin = context_manager.mark_step_begin

    def _asym_mark_step_begin():
        orig_mark_step_begin()
        ctx = context_manager.get_context()
        asym_ctrl.on_step_begin(
            int(ctx.get_current_transformer_step()),
            getattr(ctx, "cache_config", None),
        )

    _patch_cm_attr(
        transformer, context_manager, "mark_step_begin", _asym_mark_step_begin
    )

    orig_can_cache = context_manager.can_cache

    def _asym_can_cache(*args, **kwargs):
        can_use_cache = orig_can_cache(*args, **kwargs)
        _clear_capture_callbacks()
        if not can_use_cache:
            step = asym_ctrl.current_step
            if asym_ctrl.is_active and asym_ctrl.should_capture_kv_on_step(step):
                mn_blocks = _get_mn_blocks()
                mode = asym_ctrl.resolve_kv_storage_mode(mn_blocks)
                if mode != "disabled":
                    for blk in mn_blocks:
                        attn = blk.attention
                        h_kv_local = attn.num_kv_heads // attn.size
                        attn._asym_kv_capture = asym_ctrl.make_capture_fn(
                            blk.layer_idx, h_kv_local
                        )
        return can_use_cache

    _patch_cm_attr(transformer, context_manager, "can_cache", _asym_can_cache)

    orig_set_bn_buffer = context_manager.set_Bn_buffer

    def _asym_set_bn_buffer(*args, **kwargs):
        _clear_capture_callbacks()
        step = asym_ctrl.current_step
        if not asym_ctrl.should_capture_kv_on_step(
            step
        ) and asym_ctrl.is_past_last_cache_step(step):
            asym_ctrl.clear_kv()
        return orig_set_bn_buffer(*args, **kwargs)

    _patch_cm_attr(transformer, context_manager, "set_Bn_buffer", _asym_set_bn_buffer)

    orig_apply_cache = context_manager.apply_cache

    def _asym_apply_cache(hidden_states, *args, **kwargs):
        _clear_capture_callbacks()
        mn_blocks = _get_mn_blocks()
        if not (asym_ctrl.is_active and asym_ctrl.has_cached_kv_for(mn_blocks)):
            return orig_apply_cache(hidden_states, *args, **kwargs)

        # Snapshot and gather exact pre-Mn non-video rows BEFORE orig_apply_cache
        # in case cache-dit updates hidden_states in place.
        h_nv_in = asym_ctrl.gather_nonvideo(hidden_states)
        h_video_extrap, new_enc = orig_apply_cache(hidden_states, *args, **kwargs)
        h_nv_out = asym_ctrl.run_nonvideo_middle_blocks(h_nv_in, mn_blocks)
        h_combined = asym_ctrl.splice_nonvideo(h_video_extrap, h_nv_out)
        if asym_ctrl.is_past_last_cache_step(asym_ctrl.current_step):
            asym_ctrl.clear_kv()
        return h_combined, new_enc

    _patch_cm_attr(transformer, context_manager, "apply_cache", _asym_apply_cache)


def _prefetched_cache_step(block, hidden, ids, *args, **kwargs):
    offload = block.transformer._expert_prefetch.heads > 1
    # Headwise prefetch can also be selected on larger GPUs. Keep their
    # existing cache path and avoid moving residuals over PCIe.
    if offload:
        capacity = torch.cuda.get_device_properties(hidden.device).total_memory
        if capacity > 32 * 1024**3:
            return block(hidden, ids, *args, **kwargs)

    cm = block.context_manager
    cm.set_context(block.cache_context)
    if (
        not cm.is_cache_residual()
        or cm.enable_separate_cfg()
        or not cm.is_steps_computation_mask_enabled()
        or cm.get_steps_computation_policy() != "static"
    ):
        return block(hidden, ids, *args, **kwargs)

    # Static SCM does not compare the front-block residual. Only the middle
    # block input needs a snapshot across in-place mHC updates.
    kwargs["reuse"] = True
    hidden, _ = block.call_Fn_blocks(hidden, ids, *args, **kwargs)
    cm.mark_step_begin()
    prefix = f"{block.cache_prefix}_Bn_residual"
    if cm.can_cache(hidden):
        cm.add_cached_step()
        residual = cm.get_Bn_buffer(prefix)
        if residual.device == hidden.device:
            hidden.add_(residual)
        else:
            for start in range(0, len(hidden), 2048):
                rows = slice(start, start + 2048)
                hidden[rows].add_(residual[rows].to(hidden.device))
        del residual
    else:
        cal = cm._sglang_modality_calibrator
        trackers = cal._get_trackers(prefix)
        # Taylor order one reads only the last residual on a full step.
        for tracker in trackers:
            state = tracker._ts_state
            if state is not None and state.n_derivatives == 1:
                state.state["dY_current"][1] = None

        residual = hidden.to("cpu" if offload else hidden.device, copy=True)
        for layer in block._Mn_blocks():
            hidden = layer(hidden, ids, *args, **kwargs)
        # One BF16 [2048, 4, 6144] transfer is 96 MiB.
        if offload:
            for dst, src in zip(residual.split(2048), hidden.split(2048)):
                dst.copy_(src - dst.to(src.device))
        else:
            torch.sub(hidden, residual, out=residual)
        cal.set_pending_modality_ids(ids.to(residual.device))
        cm.set_Bn_buffer(residual, prefix=prefix)
        for tracker in trackers:
            state = tracker._ts_state
            if state is not None:
                state.state["dY_prev"] = [None] * state.order
    hidden, _ = block.call_Bn_blocks(hidden, ids, *args, **kwargs)
    return hidden


def on_mount(
    transformer: torch.nn.Module,
    context_manager: Any,
    config: "CacheDitConfig",
    model_name: str,
) -> None:
    """Install optional MAGI-2 hooks after Cache-DiT mounts its context."""
    use_audio_never_skip = bool(
        config.audio_never_skip or config.modality_audio_calibrator == "never_skip"
    )
    eff_audio_cal = (
        "ts_o1"
        if config.modality_audio_calibrator == "never_skip"
        else config.modality_audio_calibrator
    )
    video_cal = (config.calibrator_type or "").strip().lower() or None
    has_calibrator = bool(
        (
            config.enable_taylorseer
            or video_cal in ("taylorseer", "foca", "hicache", "brace", "plain")
        )
        and not config.enable_dmd
    )
    wants_modality_split = has_calibrator and (
        eff_audio_cal not in (None, "same")
        or config.modality_text_calibrator not in (None, "same")
    )
    if wants_modality_split and hasattr(context_manager, "get_calibrator"):
        modality_calibrator = _Magi2ModalitySplitCalibrator(
            video_order=config.taylorseer_order,
            video_mode=video_cal,
            audio_mode=eff_audio_cal,
            audio_alpha1=config.modality_audio_alpha1,
            audio_beta2=config.modality_audio_beta2,
            audio_schedule_shift=config.modality_audio_schedule_shift,
            text_mode=config.modality_text_calibrator,
            num_steps=config.num_inference_steps,
            hicache_order=config.hicache_order,
            hicache_sigma=config.hicache_sigma,
            brace_capacity=config.brace_capacity,
            brace_gamma=config.brace_gamma,
        )
        _attach_modality_split_calibrator(
            transformer, context_manager, modality_calibrator
        )
        if (
            not use_audio_never_skip
            and video_cal in (None, "taylorseer")
            and transformer.size == 1
            and transformer._expert_prefetch is not None
            and transformer.config.num_stream == 4
            and config.taylorseer_order == 1
            and config.Fn_compute_blocks == config.Bn_compute_blocks == 2
            and config.steps_computation_policy == "static"
            and config.steps_computation_mask
        ):
            transformer._prefetched_cache_step = _prefetched_cache_step
        logger.info("Attached %s on %s", modality_calibrator, model_name)

    if use_audio_never_skip:
        kv_dtype = config.asym_kv_dtype
        if getattr(transformer, "layerwise_offload_managers", None):
            logger.warning(
                "Magi2AsymCacheController (audio_never_skip=True) is active on a "
                "layerwise-offloaded %s: replaying middle blocks for audio/text "
                "tokens still streams offloaded weights on skipped video steps. "
                "Consider audio_never_skip=False with modality-split FoCa/BRACE "
                "calibration for full offload speedup.",
                model_name,
            )
        asym_ctrl = _Magi2AsymCacheController(
            num_steps=config.num_inference_steps,
            max_warmup_steps=config.max_warmup_steps,
            steps_computation_mask=config.steps_computation_mask,
            steps_computation_policy=config.steps_computation_policy,
            kv_dtype=kv_dtype,
        )
        _attach_magi2_asym_cache_controller(
            transformer,
            context_manager,
            asym_ctrl,
            fn_blocks=config.Fn_compute_blocks,
            bn_blocks=config.Bn_compute_blocks,
        )
        logger.info(
            "Attached Magi2AsymCacheController (audio_never_skip=True, kv_dtype=%s) on %s",
            kv_dtype,
            model_name,
        )


def prepare(transformer: torch.nn.Module, config: "CacheDitConfig", sp_group: Any):
    """Validate the modality options and return the group cache decisions span.

    The DiT owns its Ulysses/EP group; bind it when the caller omits one so SP
    ranks never diverge.
    """
    for name in ("modality_audio_calibrator", "modality_text_calibrator"):
        mode = getattr(config, name)
        if mode not in _VALID_MODALITY_CALIBRATORS:
            choices = sorted(_VALID_MODALITY_CALIBRATORS - {None})
            raise ValueError(f"Unsupported {name} {mode!r}; expected one of {choices}.")
    kv_dtype = str(config.asym_kv_dtype or "bf16").strip().lower()
    if kv_dtype not in _VALID_ASYM_KV_DTYPES:
        raise ValueError(
            f"Unsupported asym_kv_dtype {config.asym_kv_dtype!r}; "
            f"expected one of {sorted(_VALID_ASYM_KV_DTYPES)}."
        )
    if sp_group is None and transformer.size > 1:
        return transformer.group
    return sp_group


def on_refresh(
    transformer: torch.nn.Module,
    context_manager: Any,
    *,
    num_inference_steps: int,
    steps_computation_mask: Optional[List[int]],
    steps_computation_policy: Optional[str],
) -> None:
    modality_cal = getattr(context_manager, "_sglang_modality_calibrator", None)
    if modality_cal is not None:
        modality_cal.reset_cache(num_inference_steps=num_inference_steps)
    asym_ctrl = getattr(transformer, "_sglang_asym_cache_controller", None)
    if asym_ctrl is not None:
        asym_ctrl.reset(
            num_inference_steps=num_inference_steps,
            steps_computation_mask=steps_computation_mask,
            steps_computation_policy=steps_computation_policy,
        )


def release_cache_step_buffers(transformer: torch.nn.Module) -> None:
    """Release per-request Cache-DiT residual, calibrator, and asymmetric KV
    GPU tensors after denoising completes without unmounting Cache-DiT hooks.

    Long-sequence requests (e.g. MAGI-2 multi-ref on 4xMI350X) retain up to
    7 full hidden-state tensors across ``CachedContext.buffers`` (``Fn_buffer``
    / ``Bn_buffer``) and ``TaylorSeerState`` (``dY_prev`` / ``dY_current`` =
    12-17 GiB/GPU). Clearing them in ``finally:`` returns that HBM before
    decoding and the next request's reference/text-encoding stages while
    preserving ``cached_steps`` telemetry and mounted Cache-DiT hooks.
    """
    asym_ctrl = getattr(transformer, "_sglang_asym_cache_controller", None)
    if asym_ctrl is not None:
        asym_ctrl.end_forward()
        asym_ctrl.clear_kv()

    managers: list[Any] = []
    seen_cm: set[int] = set()

    def _add_cm(cm: Any) -> None:
        if cm is not None and id(cm) not in seen_cm:
            seen_cm.add(id(cm))
            managers.append(cm)

    _add_cm(getattr(transformer, "_context_manager", None))
    adapter = getattr(transformer, "_sglang_cache_dit_adapter", None)
    if adapter is not None:
        _add_cm(getattr(getattr(adapter, "pipe", None), "_context_manager", None))
    blocks = getattr(transformer, "blocks", None)
    if blocks is not None:
        _add_cm(getattr(blocks, "_context_manager", None))
        if isinstance(blocks, (list, tuple, torch.nn.ModuleList)):
            for blk in blocks:
                _add_cm(getattr(blk, "_context_manager", None))

    seen_ctx: set[int] = set()
    for cm in managers:
        modality_cal = getattr(cm, "_sglang_modality_calibrator", None)
        if modality_cal is not None and hasattr(modality_cal, "reset_cache"):
            modality_cal.reset_cache()
            modality_cal._pending_ids = None

        contexts: list[Any] = []
        get_ctx = getattr(cm, "get_context", None)
        if callable(get_ctx):
            try:
                ctx = get_ctx()
            except Exception:
                ctx = None
            if ctx is not None:
                contexts.append(ctx)
        cur_ctx = getattr(cm, "current_context", None)
        if cur_ctx is not None:
            contexts.append(cur_ctx)
        for attr in ("persistent_context", "contexts", "_contexts"):
            container = getattr(cm, attr, None)
            if isinstance(container, dict):
                contexts.extend(container.values())
            elif container is not None:
                contexts.append(container)

        for ctx in contexts:
            if ctx is None or id(ctx) in seen_ctx:
                continue
            seen_ctx.add(id(ctx))
            clear_bufs = getattr(ctx, "clear_buffers", None)
            if callable(clear_bufs):
                clear_bufs()
            else:
                bufs = getattr(ctx, "buffers", None)
                if isinstance(bufs, dict):
                    bufs.clear()
            for attr in (
                "calibrator",
                "encoder_calibrator",
                "cfg_calibrator",
                "cfg_encoder_calibrator",
            ):
                cal = getattr(ctx, attr, None)
                if cal is not None and hasattr(cal, "reset_cache"):
                    cal.reset_cache()


def on_disable(transformer: torch.nn.Module) -> None:
    transformer._prefetched_cache_step = None
    release_cache_step_buffers(transformer)
    hook = getattr(transformer, "_sglang_cache_dit_modality_hook", None)
    if hook is not None:
        hook.remove()
        del transformer._sglang_cache_dit_modality_hook
    # The calibrator and asymmetric controller both wrap mark_step_begin.
    patches = vars(transformer).pop("_sglang_magi2_cm_patches", ())
    for manager, name, original in reversed(patches):
        if original is _MISSING:
            vars(manager).pop(name, None)
        else:
            setattr(manager, name, original)
    if hasattr(transformer, "_sglang_asym_cache_controller"):
        del transformer._sglang_asym_cache_controller
