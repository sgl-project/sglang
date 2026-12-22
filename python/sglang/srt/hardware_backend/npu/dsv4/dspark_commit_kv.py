"""Three-stage DSpark draft-ring commit through sgl-kernel-npu."""

from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35, is_npu_op_supported

logger = logging.getLogger(__name__)

_STAGES = 3
_NOPE_DIM = 448
_ROPE_DIM = 64
_HEAD_DIM = _NOPE_DIM + _ROPE_DIM
_ROW_BYTES = 608


def _uses_npu_mxfp8(linear: torch.nn.Module) -> bool:
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        npu_w8a8_mxfp8_linear,
    )

    method = linear.quant_method
    return linear.bias is None and (
        isinstance(method, NPUMXFP8LinearMethod)
        or getattr(method, "w8a8_block_fp8_linear", None) is npu_w8a8_mxfp8_linear
        or isinstance(
            getattr(getattr(linear, "scheme", None), "kernel", None),
            NPUMXFP8LinearMethod,
        )
    )


class NPUDSparkCommitKV:
    """Model-owned packed weights for the A5 V4 FP8 draft-ring fast path."""

    # Captured graphs retain the stack, whose storage is independent of the
    # original parameters. Use the model runner's existing weight-update guard.
    weight_update_error = (
        "Online weight updates are not supported with fused NPU DSpark KV "
        "commit. Restart with SGLANG_NPU_DSV41_FUSED_COMMIT_KV=0 before updating."
    )

    def __init__(self, attentions: Sequence[torch.nn.Module], operator: Callable):
        self.attentions = tuple(attentions)
        self.linears = tuple(attn.wkv for attn in attentions)
        self.operator = operator
        self.packed_weights: Optional[tuple[torch.Tensor, ...]] = None

    @classmethod
    def maybe_create(
        cls, attentions: Sequence[torch.nn.Module]
    ) -> Optional[NPUDSparkCommitKV]:
        if not is_npu_arch35() or len(attentions) != _STAGES:
            return None
        if len({attn.layer_id for attn in attentions}) != _STAGES or any(
            attn.head_dim != _HEAD_DIM
            or attn.rope_head_dim != _ROPE_DIM
            or attn.eps <= 0
            or attn.eps != attentions[0].eps
            or not _uses_npu_mxfp8(attn.wkv)
            for attn in attentions
        ):
            return None
        try:
            from sgl_kernel_npu.operators.speculative import dspark_commit_kv
        except ImportError:
            return None
        if (
            not is_npu_op_supported(dspark_commit_kv)
            or NPUDSV4KVLayout.V4_FP8.kv_info(_NOPE_DIM, _ROPE_DIM)[0] != _ROW_BYTES
        ):
            return None
        return cls(attentions, dspark_commit_kv)

    def invalidate_weights(self) -> None:
        self.packed_weights = None

    def _stack_weights(
        self, width: int, device: torch.device
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        weights, scales, gammas = [], [], []
        for attn, linear in zip(self.attentions, self.linears):
            weight = getattr(linear, "weight", None)
            scale = getattr(linear, "weight_scale_inv", None)
            gamma = attn.kv_norm.weight
            if (
                weight is None
                or weight.shape != (width, _HEAD_DIM)
                or weight.dtype != torch.float8_e4m3fn
                or weight.device != device
                or scale is None
                or scale.shape != (width // 64, _HEAD_DIM, 2)
                or scale.dtype
                not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
                or scale.device != device
                or gamma.shape != (_HEAD_DIM,)
                or gamma.dtype != torch.bfloat16
                or gamma.device != device
            ):
                return None
            # Ascend linear weights are K-major transpose views of [out, in].
            # Stack the contiguous source layout expected by dspark_commit_kv.
            w = weight.detach().t()
            s = scale.detach().transpose(0, 1)
            if not w.is_contiguous() or not s.is_contiguous():
                return None
            weights.append(w.view(torch.uint8))
            scales.append(s.view(torch.uint8))
            gammas.append(gamma.detach())

        # Concatenate byte views to preserve FP8/UE8M0 encodings exactly.
        return (
            torch.cat(weights, dim=0).view(torch.float8_e4m3fn),
            torch.cat(scales, dim=0),
            torch.stack(gammas),
        )

    def _ring_views(self, pool, device: torch.device) -> Optional[list[torch.Tensor]]:
        swa_pool = pool.swa_kv_pool
        if (
            pool.swa_req_ring_size is None
            or pool.request_window is not None
            or getattr(pool, "layer_shard_enabled", False)
            or swa_pool is None
            or swa_pool.layout is not NPUDSV4KVLayout.V4_FP8
            or (pool.qk_nope_head_dim, pool.qk_rope_head_dim) != (_NOPE_DIM, _ROPE_DIM)
        ):
            return None
        capacity = swa_pool.size
        if not 0 < capacity < 2**31:
            return None
        caches = []
        for attn in self.attentions:
            buf = pool.get_swa_raw_buffer(attn.layer_id)
            if (
                buf.device != device
                or buf.dtype != torch.float8_e4m3fn
                or buf.shape[-1] != _ROW_BYTES
                or not buf.is_contiguous()
            ):
                return None
            rows = buf.view(torch.uint8).view(-1, _ROW_BYTES)
            if rows.shape[0] <= capacity:
                return None
            # PA_ND allocates an extra page. Expose the logical ring plus its
            # first padding row as the operator's reserved final sink row.
            caches.append(rows[: capacity + 1])
        return caches

    def try_commit(self, main_x, swa_loc, positions, pool) -> bool:
        if (
            not isinstance(main_x, torch.Tensor)
            or main_x.device.type != "npu"
            or main_x.dtype != torch.bfloat16
            or main_x.ndim != 2
            or main_x.shape[1] == 0
            or main_x.shape[1] % 128
        ):
            return False
        rows, width = main_x.shape
        for indices in (swa_loc, positions):
            if (
                indices.shape != (rows,)
                or indices.device != main_x.device
                or indices.dtype not in (torch.int32, torch.int64)
            ):
                return False
        if any(
            attn.wkv is not linear
            for attn, linear in zip(self.attentions, self.linears)
        ):
            return False
        caches = self._ring_views(pool, main_x.device)
        if caches is None:
            return False
        if rows == 0:
            return True
        if any(
            attn.freqs_cis.device != main_x.device
            or attn.freqs_cis.ndim != 2
            or attn.freqs_cis.shape[-1] * 2 != _ROPE_DIM
            for attn in self.attentions
        ):
            return False
        if self.packed_weights is None:
            # Graph warmup builds the static stack. Avoid keeping allocations
            # whose contents have not been initialized outside a capture.
            if torch.npu.is_current_stream_capturing():
                return False
            self.packed_weights = self._stack_weights(width, main_x.device)
            if self.packed_weights is None:
                return False
            logger.info("Using fused NPU DSpark commit for a V4 FP8 draft ring")
        weight, weight_scale, gamma = self.packed_weights
        if weight.shape[1] != width or weight.device != main_x.device:
            return False

        # RoPE coefficients are position-dependent; share gathers within a
        # commit when stages use the same frequency table.
        rope_cache = {}
        cos_list, sin_list = [], []
        for attn in self.attentions:
            freqs = attn.freqs_cis
            key = id(freqs)
            if key not in rope_cache:
                rope_cache[key] = Dsv4NpuRoPE.for_freqs(freqs).get_cos_sin(
                    positions,
                    torch.bfloat16,
                    cache_dtype=torch.float32,
                )
            cos, sin = rope_cache[key]
            cos_list.append(cos)
            sin_list.append(sin)

        self.operator(
            main_x.contiguous(),
            weight,
            weight_scale,
            gamma,
            torch.stack(cos_list),
            torch.stack(sin_list),
            swa_loc.contiguous(),
            caches=caches,
            eps=self.attentions[0].eps,
        )
        return True
