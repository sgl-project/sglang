# SPDX-License-Identifier: Apache-2.0
"""FP8 attention for SM120/SM121 (GeForce RTX 50, RTX PRO Blackwell, GB10).

Opt in with ``--attention-backend fp8_fa_sm120``. Q, K and V are quantized per head to
E4M3 on the fly (two fused Triton passes), attention runs in FP8 with FP32
accumulation, and the output is BF16. Expect about 5% relative RMS against cuDNN BF16
per call on normally distributed inputs.

Scope: dense, non-causal, batch 1, head_dim 128, BF16 inputs on SM120/SM121.
Everything else goes to cuDNN SDPA. Each distinct sequence length compiles once
(about 10 s); later calls with the same shape reuse the compiled kernel. The FP8 and
output buffers are allocated per call and belong to the caller.

Under Ulysses the input exchange carries these E4M3 operands instead of BF16 (half
the bytes, the same output): each rank folds its sequence shard into the per-head
maximums, the group all-reduces them, and each rank quantizes its shard with the
scales the gathered sequence would get.
"""

import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.fp8_fa_sm120 import (
    HEAD_DIM,
    fp8_attention,
    fp8_attention_quantized,
    head_maximums,
    head_scales,
    quantize_heads_destination_major,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    UlyssesQKVFormat,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import CudnnSDPAImpl
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _on_sm120(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))


class _HeadScaledFp8Format(UlyssesQKVFormat):
    """Q/K/V as the kernel's per-head E4M3 operands: 384 bytes per (token, head)."""

    record_bytes = 3 * HEAD_DIM

    def __init__(self, softmax_scale: float, group) -> None:
        self.softmax_scale = softmax_scale
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.scales = None

    def encode(self, q, k, v, out):
        heads = q.shape[2]
        q, k, v = (x[0].permute(1, 0, 2) for x in (q, k, v))
        maximums = torch.zeros((3, heads), dtype=torch.float32, device=q.device)
        head_maximums(q, k, v, maximums)
        dist.all_reduce(maximums, op=dist.ReduceOp.MAX, group=self.group)
        scales = torch.empty_like(maximums)
        head_scales(maximums, scales)
        local_heads = heads // self.world
        start = self.rank * local_heads
        self.scales = scales[:, start : start + local_heads].contiguous()
        quantize_heads_destination_major(
            q, k, v, scales, self.world, out.view(torch.float8_e4m3fn)
        )

    def attend(self, received):
        records = received[0].view(torch.float8_e4m3fn)
        output, _ = fp8_attention_quantized(
            records[..., :HEAD_DIM],
            records[..., HEAD_DIM : 2 * HEAD_DIM],
            records[..., 2 * HEAD_DIM :],
            self.scales,
            softmax_scale=self.softmax_scale,
        )
        return output.unsqueeze(0)


class FP8FlashAttentionSM120Backend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [HEAD_DIM]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.FP8_FA_SM120

    @staticmethod
    def get_impl_cls() -> type["FP8FlashAttentionSM120Impl"]:
        return FP8FlashAttentionSM120Impl


class FP8FlashAttentionSM120Impl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.fallback = CudnnSDPAImpl(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            **extra_impl_args,
        )

    # --- dispatch -------------------------------------------------------------

    def _fallback_reason(self, query, key, value) -> str | None:
        """None when the kernel applies to these [S, H, D] tensors, else why not."""
        reason = self._input_reason(query, key, value)
        if reason is None and not _on_sm120(query.device):
            return "device is not SM120/SM121"
        return reason

    def _input_reason(self, query, key, value) -> str | None:
        """_fallback_reason without the device check."""
        if self.causal:
            return "causal attention"
        if query.shape != key.shape or key.shape != value.shape:
            return "Q/K/V shapes differ"
        if query.ndim != 3 or query.shape[-1] != HEAD_DIM:
            return f"head_dim {query.shape[-1]} (kernel is head_dim {HEAD_DIM})"
        if query.dtype != torch.bfloat16:
            return f"dtype {query.dtype} (kernel takes BF16)"
        if not query.is_cuda:
            return "non-CUDA tensors"
        return None

    def _report_fallback(self, reason: str) -> None:
        logger.warning_once(
            "fp8_fa_sm120 attention: %s; using cuDNN SDPA for these calls.", reason
        )

    # --- kernel path ----------------------------------------------------------

    def _run(self, query, key, value):
        """[S, H, 128] strided BF16 in, a new contiguous [S, H, 128] BF16 out."""
        output, _ = fp8_attention(query, key, value, softmax_scale=self.softmax_scale)
        return output

    # --- AttentionImpl --------------------------------------------------------

    def ulysses_qkv_format(self, query, key, value, group):
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            ulysses_group_agrees,
        )

        # The shard checks see what forward() would see after the exchange and
        # agree across ranks; the device may not, so it is voted on once.
        if (
            query.shape[0] != 1
            or query.shape[2] % dist.get_world_size(group)
            or self._input_reason(query[0], key[0], value[0]) is not None
            or not (query.stride() == key.stride() == value.stride())
            or query.stride(-1) != 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        if not ulysses_group_agrees(
            "fp8_fa_sm120", _on_sm120(query.device), query.device
        ):
            return None
        return _HeadScaledFp8Format(self.softmax_scale, group)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        # [B, S, H, D]; the kernel handles one dense sequence at a time.
        if query.shape[0] != 1:
            self._report_fallback(f"batch {query.shape[0]}")
            return self.fallback.forward(query, key, value, attn_metadata)
        reason = self._fallback_reason(query[0], key[0], value[0])
        if reason is not None:
            self._report_fallback(reason)
            return self.fallback.forward(query, key, value, attn_metadata)
        try:
            output = self._run(query[0], key[0], value[0])
        except ValueError as error:
            self._report_fallback(str(error))
            return self.fallback.forward(query, key, value, attn_metadata)
        return output.unsqueeze(0)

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
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        reason = self._fallback_reason(query, key, value)
        if reason is not None:
            self._report_fallback(reason)
            return self.fallback.forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=bounds,
            )

        # MiniMax-H3 packs one live document as (0, used, total); the tail is
        # 64-aligned padding that downstream masks, so it stays zero.
        used = trailing_padding_used_len(
            total_tokens=query.shape[0],
            max_seqlen=max_seqlen,
            bounds=bounds,
        )
        try:
            if used is not None:
                live_output = self._run(query[:used], key[:used], value[:used])
                output = torch.zeros_like(query)
                output[:used].copy_(live_output)
                return output

            output = torch.empty_like(query)
            for start, stop in zip(bounds[:-1], bounds[1:]):
                if start == stop:
                    continue
                segment_output = self._run(
                    query[start:stop], key[start:stop], value[start:stop]
                )
                output[start:stop].copy_(segment_output)
            return output
        except ValueError as error:
            self._report_fallback(str(error))
            return self.fallback.forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=bounds,
            )
