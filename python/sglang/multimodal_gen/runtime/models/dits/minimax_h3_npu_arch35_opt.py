# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 (arch35 / dav-3510) TileLang fused runtime for MiniMax-H3 DiT.

Strictly gated to NPU architecture 35 (``is_npu_arch35()``) with optional
``tilelang`` availability and env kill-switches:
- ``SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG`` (default: True)
- ``SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_ADALN_CACHE`` (default: True)
- ``SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_DEFER_GATE`` (default: True)

On non-arch35 NPUs (Atlas A2/A3 / 910B), CUDA, ROCm, CPU, or when ``tilelang``
is absent, installation is an immediate no-op with zero imports of TileLang.

Every runtime block call validates shape, dtype, TP=1, SP=off, plain MXFP8
linear weights (rejecting active LoRA wrappers), ``AscendFAImpl`` MXFP8 online
rotation mode, and non-offloaded residency, falling back transparently to the
original module ``forward`` whenever any precondition is not satisfied.
"""

from __future__ import annotations

import types
from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
    _packed_boundaries,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Process-wide compiled kernel cache keyed by (kernel_name, *shape_params).
_COMPILED_DIT_KERNELS: dict[tuple[Any, ...], Any] = {}

_H = 5376
_NUM_HEADS = 56
_HEAD_DIM = 128
_INNER_DIM = _NUM_HEADS * _HEAD_DIM  # 7168
_QKV_DIM = _INNER_DIM * 3  # 21504
_FFN_HIDDEN = 14336
_ROPE_DIM = 96


def _is_arch35_npu() -> bool:
    if not current_platform.is_npu():
        return False
    try:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return bool(is_npu_arch35())
    except Exception:
        return False


def is_minimax_h3_arch35_tilelang_enabled() -> bool:
    """Whether the Ascend 950 (arch35) TileLang MiniMax-H3 DiT path is active."""
    if not envs.SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG:
        return False
    if not _is_arch35_npu():
        return False
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
        is_tilelang_ascend_available,
    )

    return is_tilelang_ascend_available()


def _norm_eps(norm: Any) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    return float(eps) if eps is not None else 1e-6


def _is_plain_mxfp8_linear(mod: Any) -> bool:
    """True for un-wrapped LinearBase modules with pre-quantized MXFP8 weights.

    Explicitly rejects ``BaseLayerWithLoRA`` wrappers (not subclasses of
    ``LinearBase``) so active LoRA adapters always follow the native path.
    """
    return (
        isinstance(mod, LinearBase)
        and hasattr(mod, "weight_scale")
        and getattr(getattr(mod, "weight", None), "dtype", None)
        == torch.float8_e4m3fn
    )


def _safe_tp_world_size() -> int:
    try:
        return int(get_tp_world_size())
    except AssertionError:
        return 1


def _tensor_version_tag(tensor: torch.Tensor | None) -> tuple[int, int | None] | None:
    if tensor is None:
        return None
    return (tensor.data_ptr(), None if tensor.is_inference() else tensor._version)


def _get_compiled_kernel(key: tuple[Any, ...], factory) -> Any:
    kernel = _COMPILED_DIT_KERNELS.get(key)
    if kernel is None:
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            compile_ascend_kernel,
        )

        kernel = compile_ascend_kernel(factory())
        _COMPILED_DIT_KERNELS[key] = kernel
    return kernel


class MiniMaxH3Arch35TileLangRuntime:
    """Per-model Ascend 950 (arch35) TileLang DiT runtime state & scratchpads."""

    def __init__(
        self,
        *,
        enable_adaln_cache: bool = True,
        enable_defer_gate: bool = True,
        adaln_cache_max_steps: int = 64,
    ) -> None:
        self.device: torch.device | None = None
        self.enable_adaln_cache = enable_adaln_cache
        self.enable_defer_gate = enable_defer_gate
        self.adaln_cache_max_steps = adaln_cache_max_steps

        self.H_rot: torch.Tensor | None = None
        self.shuf_tabs: torch.Tensor | None = None
        self._workspaces: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}

        # Step-scoped caches (cleared in begin_step and end_step; hold source
        # tensor refs so object ids / data_ptrs cannot alias within a step).
        self._idx_cache: dict[
            tuple[int, int | None], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._rope_cache: dict[
            tuple[int, int | None],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._cur_step_adaln_q: (
            tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | None
        ) = None

        # Runtime AdaLN LRU cache:
        # (timestep_bits, adaln_shape, adaln_dtype) -> {layer_index (or -1): tuple}
        self._adaln_version: tuple[Any, ...] | None = None
        self._adaln_lru: OrderedDict[tuple[Any, ...], dict[int, tuple[Any, ...]]] = (
            OrderedDict()
        )
        self._cur_step_key: tuple[int, ...] | None = None

        # Cross-block defer_gate state (reset at every forward() entry/exit)
        self._pending_gate: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None
        ) = None
        self._materialize_set: set[int] = set()
        self._preserve_set: set[int] = set()
        self._cache_dit_bounds_known: bool = False
        self._offloaded: bool = False
        self._tp_active: bool = False

        # Stats
        self.patched_blocks: int = 0
        self.adaln_cache_hits: int = 0
        self.adaln_cache_misses: int = 0

    def ensure_device(self, device: torch.device) -> None:
        if self.device == device and self.H_rot is not None:
            return
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            build_permuted_hadamard_and_shuf,
        )

        self.device = device
        self._workspaces.clear()
        self._adaln_lru.clear()
        self.H_rot, self.shuf_tabs = build_permuted_hadamard_and_shuf(device)

    def precompile(self, chunk_sizes: tuple[int, ...] = (8, 14)) -> None:
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            make_adaln_unpack_v2,
            make_cv_qk_interleaved_mxfp8_v2,
            make_fa_chunk_to_mxfp8_v2,
            make_final_norm_adaln_f32_v2,
            make_indexed_gate_add_v2,
            make_indexed_gate_rmsnorm_adaln_mxfp8_v2,
            make_rmsnorm_indexed_adaln_mxfp8_v2,
            make_swiglu_mxfp8_v2,
            make_v_chunked_mxfp8_v2,
        )

        _get_compiled_kernel(
            ("k1_v2", _H, 4), lambda: make_rmsnorm_indexed_adaln_mxfp8_v2(_H, BR=4)
        )
        _get_compiled_kernel(
            ("k2_v2", _H, 4),
            lambda: make_indexed_gate_rmsnorm_adaln_mxfp8_v2(_H, BR=4),
        )
        _get_compiled_kernel(
            ("k3_v2", _H, 4), lambda: make_indexed_gate_add_v2(_H, BR=4)
        )
        _get_compiled_kernel(
            ("k_swiglu_v2", _FFN_HIDDEN, 8, 2048),
            lambda: make_swiglu_mxfp8_v2(_FFN_HIDDEN, BR=8, BK=2048),
        )
        _get_compiled_kernel(
            ("k_adaln_unpack_v2", _H), lambda: make_adaln_unpack_v2(_H)
        )
        _get_compiled_kernel(
            ("k_final_norm_v2", _H, 2),
            lambda: make_final_norm_adaln_f32_v2(_H, BR=2),
        )
        for ch in chunk_sizes:
            bt_aic = 32 if ch == 8 else 16
            bt_fa = 32 if ch == 8 else 16
            _get_compiled_kernel(
                ("k_cv_qk_v2", _NUM_HEADS, ch, bt_aic),
                lambda c=ch, b=bt_aic: make_cv_qk_interleaved_mxfp8_v2(
                    _NUM_HEADS, c, BT_AIC=b
                ),
            )
            _get_compiled_kernel(
                ("k_v_v2", _NUM_HEADS, ch),
                lambda c=ch: make_v_chunked_mxfp8_v2(_NUM_HEADS, c),
            )
            _get_compiled_kernel(
                ("k_fa_post_v2", ch, _NUM_HEADS, bt_fa),
                lambda c=ch, b=bt_fa: make_fa_chunk_to_mxfp8_v2(
                    CHUNK_H=c, TOTAL_H=_NUM_HEADS, BT=b
                ),
            )

    def get_indices_i32(self, indices: torch.Tensor) -> torch.Tensor:
        ver = None if indices.is_inference() else indices._version
        key = (id(indices), ver)
        cached = self._idx_cache.get(key)
        if cached is not None and cached[0] is indices:
            return cached[1]
        out = indices.to(torch.int32).contiguous()
        self._idx_cache[key] = (indices, out)
        return out

    def get_rope_pad64(
        self, cos_sin_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ver = None if cos_sin_cache.is_inference() else cos_sin_cache._version
        key = (id(cos_sin_cache), ver)
        cached = self._rope_cache.get(key)
        if cached is not None and cached[0] is cos_sin_cache:
            return cached[1], cached[2]
        half = cos_sin_cache.shape[-1] // 2  # 48
        cos_h, sin_h = cos_sin_cache.split(half, dim=-1)
        cos_p = F.pad(cos_h.float(), (0, 64 - half)).contiguous()
        sin_p = F.pad(sin_h.float(), (0, 64 - half)).contiguous()
        self._rope_cache[key] = (cos_sin_cache, cos_p, sin_p)
        return cos_p, sin_p

    def get_workspace(
        self, T_pad: int, T_real: int, chunk_h: int
    ) -> dict[str, torch.Tensor]:
        assert self.device is not None
        key = (T_pad, T_real, chunk_h)
        ws = self._workspaces.get(key)
        if ws is None:
            self._workspaces.clear()
            num_chunks = _NUM_HEADS // chunk_h
            t_blk64 = (T_real + 63) // 64
            t_pad_v = t_blk64 * 64
            dev = self.device
            ws = {
                "q_5376": torch.empty(T_pad, _H, device=dev, dtype=torch.uint8),
                "s_5376": torch.empty(T_pad, _H // 32, device=dev, dtype=torch.uint8),
                "q_fp8": torch.empty(
                    num_chunks, T_real, chunk_h * _HEAD_DIM, device=dev, dtype=torch.uint8
                ),
                "q_sc": torch.empty(
                    num_chunks, T_real, chunk_h * 4, device=dev, dtype=torch.uint8
                ),
                "k_fp8": torch.empty(
                    num_chunks, T_real, chunk_h * _HEAD_DIM, device=dev, dtype=torch.uint8
                ),
                "k_sc": torch.empty(
                    num_chunks, T_real, chunk_h * 4, device=dev, dtype=torch.uint8
                ),
                "v_fp8": torch.empty(
                    num_chunks, t_pad_v, chunk_h, _HEAD_DIM, device=dev, dtype=torch.uint8
                ),
                "v_sc": torch.empty(
                    num_chunks, t_blk64, chunk_h, _HEAD_DIM, 2, device=dev, dtype=torch.uint8
                ),
                "q_7168": torch.empty(T_pad, _INNER_DIM, device=dev, dtype=torch.uint8),
                "s_7168": torch.empty(
                    T_pad, _INNER_DIM // 32, device=dev, dtype=torch.uint8
                ),
                "q_14336": torch.empty(
                    T_pad, _FFN_HIDDEN, device=dev, dtype=torch.uint8
                ),
                "s_14336": torch.empty(
                    T_pad, _FFN_HIDDEN // 32, device=dev, dtype=torch.uint8
                ),
            }
            if T_real < T_pad:
                ws["q_7168"][T_real:].zero_()
                ws["s_7168"][T_real:].zero_()
            self._workspaces[key] = ws
        return ws

    @staticmethod
    def choose_chunk_h(T_real: int) -> int:
        # Keep K_fp8 + V_fp8 safely under 85 MB (Ascend 950 128 MB L2 sweet spot).
        if 2 * T_real * 14 * _HEAD_DIM <= 85_000_000:
            return 14
        return 8

    @staticmethod
    def compute_cache_dit_sets(
        transformer,
    ) -> tuple[set[int], set[int], bool]:
        """Return ``(materialize_set, preserve_set, bounds_known)`` for defer_gate."""
        blocks_mod = getattr(transformer, "blocks", None)
        if (
            blocks_mod is not None
            and len(blocks_mod) == 1
            and hasattr(blocks_mod[0], "context_manager")
            and hasattr(blocks_mod[0], "transformer_blocks")
        ):
            wrapper = blocks_mod[0]
            n_blk = len(wrapper.transformer_blocks)
            try:
                cm = wrapper.context_manager
                cm.set_context(wrapper.cache_context)
                fn = int(cm.Fn_compute_blocks())
                bn = int(cm.Bn_compute_blocks())
                materialize_set = {
                    idx for idx in (fn - 1, n_blk - bn - 1, n_blk - 1) if 0 <= idx < n_blk
                }
                preserve_set = {
                    idx for idx in (0, fn, n_blk - bn) if 0 <= idx < n_blk
                }
                return materialize_set, preserve_set, True
            except Exception:
                return {max(0, n_blk - 1)}, set(range(n_blk)), False
        if blocks_mod is not None and len(blocks_mod) > 0:
            return {len(blocks_mod) - 1}, set(), True
        return set(), set(), False

    def _compute_adaln_version(self, transformer) -> tuple[Any, ...]:
        tags: list[Any] = [conditioning_weights_epoch()]
        blocks = getattr(transformer, "_arch35_dit_blocks", ())
        for blk in blocks:
            ap = getattr(blk, "adaln_proj", None)
            lin = getattr(ap, "linear", None) if ap is not None else None
            tags.append(_tensor_version_tag(getattr(lin, "weight", None)))
            tags.append(_tensor_version_tag(getattr(lin, "bias", None)))
            tags.append(_tensor_version_tag(getattr(blk.norm1, "weight", None)))
            tags.append(_tensor_version_tag(getattr(blk.norm2, "weight", None)))
        fl = getattr(transformer, "final_layer", None)
        if fl is not None:
            fl_ap = getattr(fl, "adaln_proj", None)
            fl_lin = getattr(fl_ap, "linear", None) if fl_ap is not None else None
            tags.append(_tensor_version_tag(getattr(fl_lin, "weight", None)))
            tags.append(_tensor_version_tag(getattr(fl_lin, "bias", None)))
            tags.append(_tensor_version_tag(getattr(fl.norm, "weight", None)))
        return tuple(tags)

    def begin_step(self, transformer, kwargs: dict[str, Any]) -> None:
        """Prepare step-level caches and Cache-DiT defer_gate boundaries."""
        self._pending_gate = None
        self._cur_step_adaln_q = None
        self._idx_cache.clear()
        self._rope_cache.clear()

        self._offloaded = bool(is_layerwise_offloaded_module(transformer))
        self._tp_active = _safe_tp_world_size() > 1

        (
            self._materialize_set,
            self._preserve_set,
            self._cache_dit_bounds_known,
        ) = self.compute_cache_dit_sets(transformer)

        if not self.enable_adaln_cache or self._offloaded or self._tp_active:
            self._cur_step_key = None
            return

        ts_bits = kwargs.get("adaln_timestep_bits")
        if ts_bits is None:
            ut = kwargs.get("unique_timesteps")
            if torch.is_tensor(ut):
                ts_bits = tuple(
                    ut.detach().reshape(-1).to(torch.float32).view(torch.int32).tolist()
                )
        if ts_bits is None:
            self._cur_step_key = None
            return

        ver = self._compute_adaln_version(transformer)
        if self._adaln_version != ver:
            self._adaln_version = ver
            self._adaln_lru.clear()

        self._cur_step_key = tuple(ts_bits)

    def end_step(self) -> None:
        """Clear all step-scoped references to prevent stale aliasing or leaks."""
        self._pending_gate = None
        self._cur_step_adaln_q = None
        self._idx_cache.clear()
        self._rope_cache.clear()

    def get_step_cache_dict(
        self, adaln_input: torch.Tensor
    ) -> dict[int, tuple[Any, ...]] | None:
        if not self.enable_adaln_cache or self._cur_step_key is None:
            return None
        full_key = (self._cur_step_key, tuple(adaln_input.shape), adaln_input.dtype)
        step_dict = self._adaln_lru.get(full_key)
        if step_dict is None:
            while len(self._adaln_lru) >= self.adaln_cache_max_steps:
                self._adaln_lru.popitem(last=False)
            step_dict = {}
            self._adaln_lru[full_key] = step_dict
        else:
            self._adaln_lru.move_to_end(full_key)
        return step_dict

    def get_quantized_adaln_input(
        self, adaln_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``adaln_input`` once per step on cold steps."""
        if (
            self._cur_step_adaln_q is not None
            and self._cur_step_adaln_q[0] is adaln_input
        ):
            return self._cur_step_adaln_q[1]
        import torch_npu
        from sgl_kernel_npu.operators import quant as npu_quant_ops

        x_2d = adaln_input.reshape(-1, adaln_input.shape[-1])
        qx, sc = npu_quant_ops.dynamic_mx_quant(
            x_2d, dst_type=torch_npu.float8_e4m3fn
        )
        self._cur_step_adaln_q = (adaln_input, (qx, sc))
        return qx, sc

    def flush_pending_gate(
        self, idx_i32: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        pending = self._pending_gate
        if pending is None:
            return None
        self._pending_gate = None
        p_res, p_upd, p_gate, _ = pending
        if idx_i32 is not None:
            from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
                make_indexed_gate_add_v2,
            )

            k3 = _get_compiled_kernel(
                ("k3_v2", _H, 4), lambda: make_indexed_gate_add_v2(_H, BR=4)
            )
            k3(p_res, p_upd, p_gate, idx_i32, p_res, p_res.shape[0])
        return p_res


def _block_runtime_compatible(blk, x: torch.Tensor, rope_cache, ulysses_active: bool, ring_active: bool, sparse_mask, rt: MiniMaxH3Arch35TileLangRuntime) -> bool:
    if (
        blk.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or rt._offloaded
        or rt._tp_active
        or x.ndim != 2
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.shape[1] != _H
        or x.shape[0] == 0
        or x.shape[0] % 64 != 0
        or rope_cache is None
        or len(rope_cache) < 1
        or rope_cache[0].ndim != 2
        or rope_cache[0].shape[-1] != _ROPE_DIM
        or ulysses_active
        or ring_active
        or sparse_mask is not None
        or blk.attn.num_heads != _NUM_HEADS
        or blk.attn.head_dim != _HEAD_DIM
        or blk.attn.hybrid is not None
        or blk.norm1.weight is None
        or blk.norm2.weight is None
        or blk.attn.q_norm.weight is None
        or blk.attn.k_norm.weight is None
        or blk.attn.q_norm.weight.dtype != torch.bfloat16
        or blk.attn.k_norm.weight.dtype != torch.bfloat16
        or not _is_plain_mxfp8_linear(blk.attn.qkv_proj)
        or not _is_plain_mxfp8_linear(blk.attn.out_proj)
        or not _is_plain_mxfp8_linear(blk.mlp.fc1)
        or not _is_plain_mxfp8_linear(blk.mlp.fc2)
        or tuple(blk.attn.qkv_proj.weight.shape) != (_QKV_DIM, _H)
        or tuple(blk.attn.out_proj.weight.shape) != (_H, _INNER_DIM)
        or tuple(blk.mlp.fc1.weight.shape) != (_FFN_HIDDEN * 2, _H)
        or tuple(blk.mlp.fc2.weight.shape) != (_H, _FFN_HIDDEN)
    ):
        return False

    impl = getattr(blk.attn, "_attention_impl", None)
    if (
        getattr(blk.attn, "_attention_backend_enum", None)
        is not AttentionBackendEnum.FA
        or not isinstance(impl, AscendFAImpl)
        or impl._quant_scheme != "MXFP8"
        or impl.use_offline_qk_rotation
    ):
        return False
    meta = impl._resolve_metadata(None)
    if meta is not None and meta.precision is not None:
        return False
    return True


def _get_block_norm12_f32(blk) -> torch.Tensor:
    tag = (
        _tensor_version_tag(blk.norm1.weight),
        _tensor_version_tag(blk.norm2.weight),
        blk.norm1.weight.device,
    )
    cached = getattr(blk, "_arch35_norm12_cache", None)
    if cached is not None and cached[0] == tag:
        return cached[1]
    w12 = torch.stack(
        (blk.norm1.weight.detach().float(), blk.norm2.weight.detach().float()), dim=0
    ).contiguous()
    blk._arch35_norm12_cache = (tag, w12)
    return w12


def _get_bias_f32(lin, attr_name: str = "_arch35_bias_f32_cache") -> torch.Tensor | None:
    bias = getattr(lin, "bias", None)
    if bias is None:
        return None
    tag = (_tensor_version_tag(bias), bias.device)
    cached = getattr(lin, attr_name, None)
    if cached is not None and cached[0] == tag:
        return cached[1]
    b32 = bias.detach().to(torch.float32).contiguous()
    setattr(lin, attr_name, (tag, b32))
    return b32


def maybe_optimize_minimax_h3_dit_npu_arch35(
    transformer,
    *,
    precompile: bool = False,
    enable_adaln_cache: bool | None = None,
    enable_defer_gate: bool | None = None,
) -> MiniMaxH3Arch35TileLangRuntime | None:
    """Install the Ascend 950 (arch35) TileLang DiT fast path when supported.

    Returns the attached :class:`MiniMaxH3Arch35TileLangRuntime`, or ``None``
    when the platform is not Ascend arch35, TileLang is unavailable, the
    kill-switch env var is disabled, or no compatible MXFP8 blocks exist.
    """
    if not is_minimax_h3_arch35_tilelang_enabled():
        return None

    adaln_cache_on = (
        envs.SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_ADALN_CACHE
        if enable_adaln_cache is None
        else enable_adaln_cache
    )
    defer_gate_on = (
        envs.SGLANG_DIFFUSION_MINIMAX_H3_ARCH35_DEFER_GATE
        if enable_defer_gate is None
        else enable_defer_gate
    )

    candidate_blocks = [
        blk
        for blk in transformer.modules()
        if type(blk).__name__ == "MiniMaxH3DiTBlock"
        and _is_plain_mxfp8_linear(blk.attn.qkv_proj)
        and _is_plain_mxfp8_linear(blk.attn.out_proj)
        and _is_plain_mxfp8_linear(blk.mlp.fc1)
        and _is_plain_mxfp8_linear(blk.mlp.fc2)
        and blk.attn.num_heads == _NUM_HEADS
        and blk.attn.head_dim == _HEAD_DIM
        and blk.attn.hybrid is None
    ]
    if not candidate_blocks:
        return None

    rt = getattr(transformer, "_arch35_tilelang_rt", None)
    if rt is None:
        rt = MiniMaxH3Arch35TileLangRuntime(
            enable_adaln_cache=adaln_cache_on,
            enable_defer_gate=defer_gate_on,
        )
        transformer._arch35_tilelang_rt = rt
    else:
        rt.enable_adaln_cache = adaln_cache_on
        rt.enable_defer_gate = defer_gate_on

    transformer._arch35_dit_blocks = tuple(candidate_blocks)
    if precompile:
        rt.precompile((8, 14))

    # 1. Thin step-context hook on MiniMaxH3DiTModel.forward
    if not hasattr(transformer, "_orig_arch35_model_forward"):
        transformer._orig_arch35_model_forward = transformer.forward

        def wrapped_model_forward(self, **kwargs):
            rt.begin_step(self, kwargs)
            try:
                return self._orig_arch35_model_forward(**kwargs)
            finally:
                rt.end_step()

        transformer.forward = types.MethodType(wrapped_model_forward, transformer)

    # 2. Patch compatible MiniMaxH3DiTBlock modules
    patched = 0
    for block in candidate_blocks:
        if hasattr(block, "_orig_arch35_block_forward"):
            patched += 1
            continue
        block._orig_arch35_block_forward = block.forward

        def _make_fused_block_forward(
            blk, runtime: MiniMaxH3Arch35TileLangRuntime
        ):
            norm1_eps = _norm_eps(blk.norm1)
            norm2_eps = _norm_eps(blk.norm2)
            qk_eps = _norm_eps(blk.attn.q_norm)
            softmax_scale = float(blk.attn.softmax_scale)

            def fused_block_forward(
                self,
                x: torch.Tensor,
                *,
                adaln_input: torch.Tensor,
                combined_indices: torch.Tensor,
                rope_cache: tuple[torch.Tensor, torch.Tensor],
                cu_seqlens: torch.Tensor,
                cu_seqlens_host: tuple[int, ...] | None = None,
                max_seqlen: int,
                subblock_sparse_query_block_mask: torch.Tensor | None = None,
                ulysses_active: bool = False,
                ring_active: bool = False,
                adaln_params: tuple[torch.Tensor, ...] | None = None,
                block_adaln_params: tuple[tuple[torch.Tensor, ...], ...] | None = None,
            ) -> torch.Tensor:
                def _fallback(resolved_adaln=adaln_params):
                    if runtime._pending_gate is not None:
                        idx_flush = (
                            runtime.get_indices_i32(combined_indices)
                            if combined_indices.device.type == "npu"
                            else None
                        )
                        runtime.flush_pending_gate(idx_flush)
                    return self._orig_arch35_block_forward(
                        x,
                        adaln_input=adaln_input,
                        combined_indices=combined_indices,
                        rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_active,
                        ring_active=ring_active,
                        adaln_params=resolved_adaln,
                        block_adaln_params=block_adaln_params,
                    )

                if not _block_runtime_compatible(
                    self,
                    x,
                    rope_cache,
                    ulysses_active,
                    ring_active,
                    subblock_sparse_query_block_mask,
                    runtime,
                ):
                    return _fallback()

                T_pad = x.shape[0]
                boundaries = _packed_boundaries(
                    cu_seqlens, cu_seqlens_host, T_pad, "cu_seqlens"
                )
                T_real = trailing_padding_used_len(T_pad, max_seqlen, boundaries)
                if (
                    T_real is None
                    or T_real < 32
                    or T_real > T_pad
                    or rope_cache[0].shape[0] < T_real
                ):
                    return _fallback()

                runtime.ensure_device(x.device)
                idx_i32 = runtime.get_indices_i32(combined_indices)

                import torch_npu
                from sgl_kernel_npu.operators import matmul as npu_matmul_ops
                from sgl_kernel_npu.operators.attention import (
                    fused_infer_attention_score_v2,
                )
                from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
                    compute_safe_tile_schedule,
                    make_adaln_unpack_v2,
                    make_cv_qk_interleaved_mxfp8_v2,
                    make_fa_chunk_to_mxfp8_v2,
                    make_indexed_gate_add_v2,
                    make_indexed_gate_rmsnorm_adaln_mxfp8_v2,
                    make_rmsnorm_indexed_adaln_mxfp8_v2,
                    make_swiglu_mxfp8_v2,
                    make_v_chunked_mxfp8_v2,
                )

                # ---- 0. AdaLN parameters (LRU warm cache or cold MatMul + Unpack) ----
                if adaln_params is None and block_adaln_params is not None:
                    adaln_params = block_adaln_params[self.layer_index]

                norm12_w_f32 = _get_block_norm12_f32(self)

                if adaln_params is None:
                    if (
                        self.adaln_proj is None
                        or self.adaln_proj.expand_ratio != 6
                        or adaln_input.shape[0] == 0
                    ):
                        return _fallback()

                    step_cache = runtime.get_step_cache_dict(adaln_input)
                    cached = (
                        step_cache.get(self.layer_index)
                        if step_cache is not None
                        else None
                    )
                    if cached is not None:
                        (
                            shift_msa,
                            ws_msa,
                            gate_msa,
                            shift_mlp,
                            ws_mlp,
                            gate_mlp,
                        ) = cached
                        runtime.adaln_cache_hits += 1
                    else:
                        runtime.adaln_cache_misses += 1
                        adaln_lin = self.adaln_proj.linear
                        if (
                            _is_plain_mxfp8_linear(adaln_lin)
                            and adaln_input.dtype == torch.bfloat16
                        ):
                            qx_ad, sc_ad = runtime.get_quantized_adaln_input(
                                adaln_input
                            )
                            raw = npu_matmul_ops.quant_matmul(
                                qx_ad,
                                adaln_lin.weight.transpose(0, 1),
                                adaln_lin.weight_scale.transpose(0, 1),
                                scale_dtype=torch_npu.float8_e8m0fnu,
                                pertoken_scale=sc_ad,
                                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                                bias=_get_bias_f32(adaln_lin),
                                output_dtype=torch.bfloat16,
                                group_sizes=[1, 1, 32],
                            )
                        else:
                            raw = self.adaln_proj.project_local(adaln_input)

                        if raw.dtype != torch.bfloat16:
                            return _fallback(
                                resolved_adaln=self.adaln_proj.split_output(raw)
                            )

                        K_tbl = raw.shape[0] * self.adaln_proj.modality_num
                        k_adaln_unpack = _get_compiled_kernel(
                            ("k_adaln_unpack_v2", _H),
                            lambda: make_adaln_unpack_v2(_H),
                        )
                        sg_out = torch.empty(
                            (4, K_tbl, _H), device=raw.device, dtype=torch.bfloat16
                        )
                        ws_out = torch.empty(
                            (2, K_tbl, _H), device=raw.device, dtype=torch.float32
                        )
                        k_adaln_unpack(
                            raw.contiguous().view(K_tbl, 6, _H),
                            norm12_w_f32,
                            sg_out,
                            ws_out,
                            K_tbl,
                        )
                        shift_msa, gate_msa, shift_mlp, gate_mlp = (
                            sg_out[0],
                            sg_out[1],
                            sg_out[2],
                            sg_out[3],
                        )
                        ws_msa, ws_mlp = ws_out[0], ws_out[1]
                        if step_cache is not None:
                            step_cache[self.layer_index] = (
                                shift_msa,
                                ws_msa,
                                gate_msa,
                                shift_mlp,
                                ws_mlp,
                                gate_mlp,
                            )
                else:
                    (
                        shift_msa,
                        scale_msa,
                        gate_msa,
                        shift_mlp,
                        scale_mlp,
                        gate_mlp,
                    ) = adaln_params
                    if shift_msa.dtype != torch.bfloat16:
                        return _fallback()
                    shift_msa = shift_msa.contiguous()
                    gate_msa = gate_msa.contiguous()
                    shift_mlp = shift_mlp.contiguous()
                    gate_mlp = gate_mlp.contiguous()
                    ws_msa = ((1.0 + scale_msa.float()) * norm12_w_f32[0]).contiguous()
                    ws_mlp = ((1.0 + scale_mlp.float()) * norm12_w_f32[1]).contiguous()

                chunk_h = runtime.choose_chunk_h(T_real)
                num_chunks = _NUM_HEADS // chunk_h
                chunk_d = chunk_h * _HEAD_DIM
                chunk_sc = chunk_h * 4
                t_blk64 = (T_real + 63) // 64
                ws = runtime.get_workspace(T_pad, T_real, chunk_h)
                cos_pad64, sin_pad64 = runtime.get_rope_pad64(rope_cache[0])

                need_preserve = (
                    (self.layer_index in runtime._preserve_set)
                    if runtime._cache_dit_bounds_known
                    else self.preserve_input_for_cache_dit
                )

                k1_v2 = _get_compiled_kernel(
                    ("k1_v2", _H, 4),
                    lambda: make_rmsnorm_indexed_adaln_mxfp8_v2(_H, BR=4),
                )
                k2_v2 = _get_compiled_kernel(
                    ("k2_v2", _H, 4),
                    lambda: make_indexed_gate_rmsnorm_adaln_mxfp8_v2(_H, BR=4),
                )
                k3_v2 = _get_compiled_kernel(
                    ("k3_v2", _H, 4),
                    lambda: make_indexed_gate_add_v2(_H, BR=4),
                )
                k_swiglu_v2 = _get_compiled_kernel(
                    ("k_swiglu_v2", _FFN_HIDDEN, 8, 2048),
                    lambda: make_swiglu_mxfp8_v2(_FFN_HIDDEN, BR=8, BK=2048),
                )

                # ---- 1. Cross-Block Defer-Gate + Norm1 + AdaLN + qkv_proj MXFP8 ----
                pending = runtime._pending_gate
                runtime._pending_gate = None
                if (
                    pending is not None
                    and pending[3] == self.layer_index
                    and pending[0] is x
                ):
                    p_res, p_upd, p_gate, _ = pending
                    residual = torch.empty_like(p_res) if need_preserve else p_res
                    k2_v2(
                        p_res,
                        p_upd,
                        p_gate,
                        shift_msa,
                        ws_msa,
                        idx_i32,
                        residual,
                        ws["q_5376"],
                        ws["s_5376"],
                        T_pad,
                        norm1_eps,
                    )
                    res_owned = True
                else:
                    if pending is not None:
                        p_res, p_upd, p_gate, _ = pending
                        k3_v2(p_res, p_upd, p_gate, idx_i32, p_res, p_res.shape[0])
                    residual = x if x.is_contiguous() else x.contiguous()
                    k1_v2(
                        residual,
                        shift_msa,
                        ws_msa,
                        idx_i32,
                        ws["q_5376"],
                        ws["s_5376"],
                        T_pad,
                        norm1_eps,
                    )
                    res_owned = not need_preserve

                qkv, _ = self.attn.qkv_proj(
                    (
                        ws["q_5376"].view(torch.float8_e4m3fn),
                        ws["s_5376"].reshape(T_pad, _H // 64, 2),
                    )
                )

                # ---- 2. Single-Launch Interleaved CV Q+K + Tail-Zeroing V MXFP8 ----
                bt_aic = 32 if chunk_h == 8 else 16
                k_cv_qk = _get_compiled_kernel(
                    ("k_cv_qk_v2", _NUM_HEADS, chunk_h, bt_aic),
                    lambda c=chunk_h, b=bt_aic: make_cv_qk_interleaved_mxfp8_v2(
                        _NUM_HEADS, c, BT_AIC=b
                    ),
                )
                k_v = _get_compiled_kernel(
                    ("k_v_v2", _NUM_HEADS, chunk_h),
                    lambda c=chunk_h: make_v_chunked_mxfp8_v2(_NUM_HEADS, c),
                )
                qkv_2d = qkv.view(T_pad, _QKV_DIM)
                qkv_3d = qkv.view(T_pad, _NUM_HEADS * 3, _HEAD_DIM)
                aics_per_chunk = 28 // num_chunks
                cv_eff, cv_base, cv_rem = compute_safe_tile_schedule(
                    T_real, bt_aic, aics_per_chunk
                )
                k_cv_qk(
                    qkv_2d,
                    self.attn.q_norm.weight,
                    self.attn.k_norm.weight,
                    runtime.H_rot,
                    cos_pad64,
                    sin_pad64,
                    runtime.shuf_tabs,
                    ws["q_fp8"],
                    ws["q_sc"],
                    ws["k_fp8"],
                    ws["k_sc"],
                    T_real,
                    cv_eff,
                    cv_base,
                    cv_rem,
                    qk_eps,
                )
                k_v(qkv_3d, ws["v_fp8"], ws["v_sc"], T_real, t_blk64)

                # ---- 3. Head-Chunked MXFP8 FA + L2-Hot Fused Concat-Pad-MXFP8 ----
                bt_fa = 32 if chunk_h == 8 else 16
                k_fa_post = _get_compiled_kernel(
                    ("k_fa_post_v2", chunk_h, _NUM_HEADS, bt_fa),
                    lambda c=chunk_h, b=bt_fa: make_fa_chunk_to_mxfp8_v2(
                        CHUNK_H=c, TOTAL_H=_NUM_HEADS, BT=b
                    ),
                )
                fa_eff, fa_base, fa_rem = compute_safe_tile_schedule(T_real, bt_fa, 56)
                q_7168 = ws["q_7168"]
                s_7168 = ws["s_7168"]
                for ci in range(num_chunks):
                    out_c = fused_infer_attention_score_v2(
                        ws["q_fp8"][ci]
                        .view(T_real, chunk_h, _HEAD_DIM)
                        .view(torch.float8_e4m3fn),
                        ws["k_fp8"][ci]
                        .view(T_real, chunk_h, _HEAD_DIM)
                        .view(torch.float8_e4m3fn),
                        ws["v_fp8"][ci, :T_real].view(torch.float8_e4m3fn),
                        input_layout="TND",
                        num_query_heads=chunk_h,
                        num_key_value_heads=chunk_h,
                        softmax_scale=softmax_scale,
                        dequant_scale_query=ws["q_sc"][ci].reshape(
                            T_real, chunk_h, 2, 2
                        ),
                        dequant_scale_key=ws["k_sc"][ci].reshape(
                            T_real, chunk_h, 2, 2
                        ),
                        dequant_scale_value=ws["v_sc"][ci],
                        actual_seq_qlen=[T_real],
                        actual_seq_kvlen=[T_real],
                        sparse_mode=0,
                        query_quant_mode=6,
                        key_quant_mode=6,
                        value_quant_mode=8,
                        query_dtype=torch.float8_e4m3fn,
                        key_dtype=torch.float8_e4m3fn,
                        value_dtype=torch.float8_e4m3fn,
                        dequant_scale_query_dtype=torch.float8_e8m0fnu,
                        dequant_scale_key_dtype=torch.float8_e8m0fnu,
                        dequant_scale_value_dtype=torch.float8_e8m0fnu,
                        out_dtype=torch.bfloat16,
                    )[0]
                    k_fa_post(
                        out_c.view(T_real, chunk_d),
                        q_7168,
                        s_7168,
                        ci * chunk_d,
                        ci * chunk_sc,
                        T_real,
                        fa_eff,
                        fa_base,
                        fa_rem,
                    )

                attn_out, _ = self.attn.out_proj(
                    (
                        q_7168.view(torch.float8_e4m3fn),
                        s_7168.reshape(T_pad, _INNER_DIM // 64, 2),
                    )
                )

                # ---- 4. Fused Gate_MSA + Norm2 + AdaLN + fc1 MXFP8 ----
                res_out = residual if res_owned else torch.empty_like(residual)
                k2_v2(
                    residual,
                    attn_out,
                    gate_msa,
                    shift_mlp,
                    ws_mlp,
                    idx_i32,
                    res_out,
                    ws["q_5376"],
                    ws["s_5376"],
                    T_pad,
                    norm2_eps,
                )

                # ---- 5. MLP fc1 -> Fused SwiGLU MXFP8 -> fc2 ----
                hidden, _ = self.mlp.fc1(
                    (
                        ws["q_5376"].view(torch.float8_e4m3fn),
                        ws["s_5376"].reshape(T_pad, _H // 64, 2),
                    )
                )
                k_swiglu_v2(hidden, ws["q_14336"], ws["s_14336"], T_pad)
                mlp_out, _ = self.mlp.fc2(
                    (
                        ws["q_14336"].view(torch.float8_e4m3fn),
                        ws["s_14336"].reshape(T_pad, _FFN_HIDDEN // 64, 2),
                    )
                )

                # ---- 6. Cross-Block Defer-Gate (or materialize at boundary) ----
                if runtime.enable_defer_gate and (
                    self.layer_index not in runtime._materialize_set
                ):
                    runtime._pending_gate = (
                        res_out,
                        mlp_out,
                        gate_mlp,
                        self.layer_index + 1,
                    )
                    return res_out

                k3_v2(res_out, mlp_out, gate_mlp, idx_i32, res_out, T_pad)
                return res_out

            return types.MethodType(fused_block_forward, blk)

        block.forward = _make_fused_block_forward(block, rt)
        patched += 1

    # 3. Patch MiniMaxH3FinalLayer.forward
    final_layer = getattr(transformer, "final_layer", None)
    if (
        final_layer is not None
        and not hasattr(final_layer, "_orig_arch35_final_forward")
    ):
        final_layer._orig_arch35_final_forward = final_layer.forward
        fl_eps = _norm_eps(final_layer.norm)

        def fused_final_forward(
            self,
            x: torch.Tensor,
            *,
            adaln_input: torch.Tensor,
            inverse_indices: torch.Tensor,
            adaln_params: tuple[torch.Tensor, ...] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            def _fallback(resolved_adaln=adaln_params):
                return self._orig_arch35_final_forward(
                    x,
                    adaln_input=adaln_input,
                    inverse_indices=inverse_indices,
                    adaln_params=resolved_adaln,
                )

            if (
                self.training
                or torch.is_grad_enabled()
                or torch.compiler.is_compiling()
                or rt._offloaded
                or rt._tp_active
                or x.ndim != 2
                or x.device.type != "npu"
                or x.dtype != torch.bfloat16
                or x.shape[1] != _H
                or x.shape[0] == 0
                or x.shape[0] % 64 != 0
                or self.norm.weight is None
                or inverse_indices.shape[0] != x.shape[0]
            ):
                return _fallback()

            rt.ensure_device(x.device)

            tag = (_tensor_version_tag(self.norm.weight), self.norm.weight.device)
            fl_w_cached = getattr(self, "_arch35_fl_w_cache", None)
            if fl_w_cached is not None and fl_w_cached[0] == tag:
                fl_w_f32 = fl_w_cached[1]
            else:
                fl_w_f32 = self.norm.weight.detach().float().contiguous()
                self._arch35_fl_w_cache = (tag, fl_w_f32)

            if adaln_params is None:
                if (
                    self.adaln_proj is None
                    or self.adaln_proj.modality_num != 1
                    or self.adaln_proj.expand_ratio != 2
                    or adaln_input.shape[0] == 0
                ):
                    return _fallback()

                step_cache = rt.get_step_cache_dict(adaln_input)
                cached = step_cache.get(-1) if step_cache is not None else None
                if cached is not None:
                    shift_f, ws_f = cached
                else:
                    fl_lin = self.adaln_proj.linear
                    if (
                        _is_plain_mxfp8_linear(fl_lin)
                        and adaln_input.dtype == torch.bfloat16
                    ):
                        import torch_npu
                        from sgl_kernel_npu.operators import matmul as npu_matmul_ops

                        qx_ad, sc_ad = rt.get_quantized_adaln_input(adaln_input)
                        raw = npu_matmul_ops.quant_matmul(
                            qx_ad,
                            fl_lin.weight.transpose(0, 1),
                            fl_lin.weight_scale.transpose(0, 1),
                            scale_dtype=torch_npu.float8_e8m0fnu,
                            pertoken_scale=sc_ad,
                            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                            bias=_get_bias_f32(fl_lin),
                            output_dtype=torch.bfloat16,
                            group_sizes=[1, 1, 32],
                        )
                    else:
                        raw = self.adaln_proj.project_local(adaln_input)
                    if raw.dtype != torch.bfloat16:
                        return _fallback(
                            resolved_adaln=self.adaln_proj.split_output(raw)
                        )
                    shift_f, scale_f = raw.view(raw.shape[0], 2, _H).unbind(dim=1)
                    shift_f = shift_f.contiguous()
                    ws_f = (
                        (1.0 + scale_f.float()) * fl_w_f32.unsqueeze(0)
                    ).contiguous()
                    if step_cache is not None:
                        step_cache[-1] = (shift_f, ws_f)
            else:
                shift_f, scale_f = adaln_params
                if shift_f.dtype != torch.bfloat16:
                    return _fallback()
                shift_f = shift_f.contiguous()
                ws_f = ((1.0 + scale_f.float()) * fl_w_f32.unsqueeze(0)).contiguous()

            from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
                make_final_norm_adaln_f32_v2,
            )

            k_final_norm = _get_compiled_kernel(
                ("k_final_norm_v2", _H, 2),
                lambda: make_final_norm_adaln_f32_v2(_H, BR=2),
            )
            T_pad = x.shape[0]
            inv_i32 = rt.get_indices_i32(inverse_indices)
            x_c = x if x.is_contiguous() else x.contiguous()
            h_f32 = torch.empty((T_pad, _H), device=x.device, dtype=torch.float32)
            k_final_norm(x_c, shift_f, ws_f, inv_i32, h_f32, T_pad, fl_eps)
            return self._project(h_f32)

        final_layer.forward = types.MethodType(fused_final_forward, final_layer)

    rt.patched_blocks = patched
    logger.info(
        "MiniMax-H3 DiT (Ascend arch35): installed TileLang fused MXFP8 fast path "
        "(%d blocks, adaln_cache=%s, defer_gate=%s).",
        patched,
        rt.enable_adaln_cache,
        rt.enable_defer_gate,
    )
    return rt


def uninstall_minimax_h3_dit_npu_arch35(transformer) -> None:
    """Restore original MiniMax-H3 DiT methods (useful for A/B testing)."""
    if hasattr(transformer, "_orig_arch35_model_forward"):
        transformer.forward = transformer._orig_arch35_model_forward
        delattr(transformer, "_orig_arch35_model_forward")
    for block in transformer.modules():
        if hasattr(block, "_orig_arch35_block_forward"):
            block.forward = block._orig_arch35_block_forward
            delattr(block, "_orig_arch35_block_forward")
    final_layer = getattr(transformer, "final_layer", None)
    if final_layer is not None and hasattr(final_layer, "_orig_arch35_final_forward"):
        final_layer.forward = final_layer._orig_arch35_final_forward
        delattr(final_layer, "_orig_arch35_final_forward")
    if hasattr(transformer, "_arch35_tilelang_rt"):
        delattr(transformer, "_arch35_tilelang_rt")
    if hasattr(transformer, "_arch35_dit_blocks"):
        delattr(transformer, "_arch35_dit_blocks")
