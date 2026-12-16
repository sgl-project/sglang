from itertools import pairwise

import torch
from mindiesd import attention_forward

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

# Laser attention stores unscaled QK scores and V in FP16.
_BF16_LASER_SCALE = 256.0
_LASER_MIN_SEQLEN = 2048


class LaserAttentionBackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.LASER_ATTN

    @staticmethod
    def get_impl_cls() -> type["LaserAttentionImpl"]:
        return LaserAttentionImpl


class LaserAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float | None,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        if causal or extra_impl_args.get("dropout_p", 0.0) != 0:
            raise NotImplementedError(
                "Laser attention requires non-causal attention with zero dropout"
            )
        if torch.npu.get_soc_version() >= 260:
            raise NotImplementedError(
                "Laser attention is not supported on Ascend 910 or Ascend FA"
            )
        self.softmax_scale = (
            head_size**-0.5 if softmax_scale is None else float(softmax_scale)
        )
        self.packed_trailing_padding = extra_impl_args.get(
            "packed_trailing_padding", False
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        return self._forward_dense(query, key, value)

    def _forward_dense(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        preserve_bf16_range: bool = False,
    ) -> torch.Tensor:
        # Preserve dense dispatch for cross-attention. The SDK also routes
        # short sequences to fused attention, which needs no rescaling.
        use_laser = (
            query.shape[1] == key.shape[1]
            and query.shape[1] >= _LASER_MIN_SEQLEN
        )
        scale = self.softmax_scale
        rescale = use_laser and preserve_bf16_range and query.dtype == torch.bfloat16
        if rescale:
            scaled = scale * _BF16_LASER_SCALE**2
            if abs(scaled) > torch.finfo(torch.float16).max:
                use_laser = rescale = False
            else:
                scale = scaled
                query = query / _BF16_LASER_SCALE
                key = key / _BF16_LASER_SCALE
                value = value / _BF16_LASER_SCALE

        output = attention_forward(
            query,
            key,
            value,
            scale=scale,
            head_first=False,
            opt_mode="manual",
            op_type="ascend_laser_attention" if use_laser else "fused_attn_score",
            layout="BNSD",
            use_env_override=False,
        )

        if rescale:
            output = output * _BF16_LASER_SCALE

        return output.contiguous()

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if any(tensor.ndim != 3 for tensor in (query, key, value)):
            raise ValueError("Packed Laser attention requires TND inputs")
        total = query.shape[0]
        if key.shape[0] != total or value.shape[0] != total:
            raise ValueError("Packed Q/K/V must have matching token counts")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1D integer tensor")
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(cu_seqlens.tolist())
        )
        if (
            len(bounds) < 2
            or len(bounds) != cu_seqlens.numel()
            or bounds[0] != 0
            or bounds[-1] != total
            or any(start > stop for start, stop in pairwise(bounds))
        ):
            raise ValueError("cu_seqlens must monotonically cover all packed tokens")

        used = (
            trailing_padding_used_len(total, max_seqlen, bounds)
            if self.packed_trailing_padding
            else None
        )
        if total == 0 or used == 0:
            return torch.zeros_like(query)
        if used is not None:
            output = self._forward_dense(
                query[None, :used],
                key[None, :used],
                value[None, :used],
                preserve_bf16_range=True,
            )[0]
            return torch.cat((output, torch.zeros_like(query[used:])), dim=0)

        if any(stop - start > max_seqlen for start, stop in pairwise(bounds)):
            raise ValueError("Packed sequence length exceeds max_seqlen")
        segments = [
            self._forward_dense(
                query[None, start:stop],
                key[None, start:stop],
                value[None, start:stop],
                preserve_bf16_range=self.packed_trailing_padding,
            )[0]
            for start, stop in pairwise(bounds)
            if start < stop
        ]
        return segments[0] if len(segments) == 1 else torch.cat(segments, dim=0)
