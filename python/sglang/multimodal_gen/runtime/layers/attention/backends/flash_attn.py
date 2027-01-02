# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
# SPDX-License-Identifier: Apache-2.0
import functools
from dataclasses import dataclass
from numbers import Integral
from typing import Any, List, Optional, Tuple

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.skip_softmax import (
    get_fixed_sequence_metadata,
    get_host_sequence_lengths,
    get_request_skip_softmax_params,
    run_skip_softmax,
)
from sglang.multimodal_gen.runtime.layers.utils import register_custom_op
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
)


def maybe_contiguous(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


@functools.lru_cache(maxsize=64)
def cu_seqlens_on_device(bounds: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # one upload per bounds and device; callers must not mutate the result
    return torch.tensor(bounds, dtype=torch.int32, device=device)


# -----------------------------
# Fake implementations for schema / tracing
# custom op schema requires FIXED return structure.
# We provide TWO ops:
# 1) out-only op: always returns Tensor
# 2) out+lse op: always returns Tuple[Tensor, Tensor]
# -----------------------------
def flash_attn_varlen_func_fake_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    qv: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    window_size: Optional[List[int]] = None,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    return_softmax_lse: bool = False,
    sinks: Optional[torch.Tensor] = None,
    ver: int = 4,
) -> torch.Tensor:
    assert ver == 4, "only support flash attention v4"
    q, k, v = [maybe_contiguous(t) for t in (q, k, v)]
    num_head, head_dim = q.shape[-2:]
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = None
    head_dim_v = v.shape[-1]

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )
        assert cu_seqlens_q.dtype == torch.int32, "cu_seqlens_q must be int32"
        assert cu_seqlens_q.stride(0) == 1, "cu_seqlens_q must be contiguous"

    assert q.dtype in [
        torch.float16,
        torch.bfloat16,
    ], "inputs must be float16 or bfloat16"
    assert q.dtype == k.dtype == v.dtype, "inputs must have the same dtype"
    assert head_dim <= 256, "head_dim must be less than or equal to 256"
    alignment = 16 // q.element_size()
    assert head_dim_v % alignment == 0, f"head_dim_v must be divisible by {alignment}"

    q_batch_seqlen_shape = (
        (batch_size, seqlen_q) if cu_seqlens_q is None else (q.shape[0],)
    )
    out = q.new_empty(*q_batch_seqlen_shape, num_head, head_dim_v)
    return out


def flash_attn_varlen_func_fake_out_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    qv: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    window_size: Optional[List[int]] = None,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    return_softmax_lse: bool = True,
    sinks: Optional[torch.Tensor] = None,
    ver: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert ver == 4, "only support flash attention v4"
    q, k, v = [maybe_contiguous(t) for t in (q, k, v)]
    num_head, head_dim = q.shape[-2:]
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        total_q = batch_size * seqlen_q
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = None
        total_q = q.shape[0]
    head_dim_v = v.shape[-1]

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )
        assert cu_seqlens_q.dtype == torch.int32, "cu_seqlens_q must be int32"
        assert cu_seqlens_q.stride(0) == 1, "cu_seqlens_q must be contiguous"

    assert q.dtype in [
        torch.float16,
        torch.bfloat16,
    ], "inputs must be float16 or bfloat16"
    assert q.dtype == k.dtype == v.dtype, "inputs must have the same dtype"
    assert head_dim <= 256, "head_dim must be less than or equal to 256"
    alignment = 16 // q.element_size()
    assert head_dim_v % alignment == 0, f"head_dim_v must be divisible by {alignment}"

    q_batch_seqlen_shape = (
        (batch_size, seqlen_q) if cu_seqlens_q is None else (total_q,)
    )
    lse_shape = (
        (batch_size, num_head, seqlen_q)
        if cu_seqlens_q is None
        else (num_head, total_q)
    )

    out = q.new_empty(*q_batch_seqlen_shape, num_head, head_dim_v)
    lse = q.new_empty(lse_shape, dtype=torch.float32)
    return out, lse


# -----------------------------
# Registered custom ops
# NOTE: fixed return schemas to avoid:
# "Object of type 'Tensor' is not an instance of 'sequence'"
# -----------------------------
@register_custom_op(fake_impl=flash_attn_varlen_func_fake_out)
def flash_attn_varlen_func_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    qv: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    window_size: Optional[List[int]] = None,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    return_softmax_lse: bool = False,
    sinks: Optional[torch.Tensor] = None,
    ver: int = 4,
) -> torch.Tensor:
    if window_size is None:
        window_size = [-1, -1]
    if return_softmax_lse:
        raise ValueError(
            "flash_attn_varlen_func_op is out-only op; return_softmax_lse must be False. "
            "Use flash_attn_varlen_func_op_lse for (out, lse)."
        )
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        qv=qv,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=tuple(window_size),
        attention_chunk=attention_chunk,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=False,
        sinks=sinks,
        ver=ver,
    )


@register_custom_op(fake_impl=flash_attn_varlen_func_fake_out_lse)
def flash_attn_varlen_func_op_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    qv: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    window_size: Optional[List[int]] = None,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    return_softmax_lse: bool = True,
    sinks: Optional[torch.Tensor] = None,
    ver: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if window_size is None:
        window_size = [-1, -1]
    if not return_softmax_lse:
        raise ValueError(
            "flash_attn_varlen_func_op_lse is out+lse op; return_softmax_lse must be True. "
            "Use flash_attn_varlen_func_op for out-only."
        )
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        qv=qv,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=tuple(window_size),
        attention_chunk=attention_chunk,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
        return_softmax_lse=True,
        sinks=sinks,
        ver=ver,
    )


fa_ver = 3


def set_fa_ver(ver: int) -> None:
    global fa_ver
    fa_ver = ver


@dataclass
class FlashAttentionMetadata:
    # Sequence lengths for the forward batch
    # Maximum sequence length for query
    max_seqlen_q: int = 1
    # Maximum sequence length for key
    max_seqlen_k: int = 0
    # Cumulative sequence lengths for query
    cu_seqlens_q: torch.Tensor = None
    # Cumulative sequence lengths for key
    cu_seqlens_k: torch.Tensor = None


class FlashAttentionMetadataBuilder(AttentionMetadataBuilder):
    def build(  # type: ignore
        self,
        raw_latent_shape=list,
        **kwargs: dict[str, Any],
    ) -> FlashAttentionMetadata:
        # TODO: put empty values here to be set at first-run, since the q_len calculation can be complicated
        return FlashAttentionMetadata(max_seqlen_q=None, max_seqlen_k=None)


class FlashAttentionBackend(AttentionBackend):
    @classmethod
    def supports_ring_rotation(cls) -> bool:
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.FA

    @staticmethod
    def get_impl_cls() -> type["FlashAttentionImpl"]:
        return FlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return FlashAttentionMetadataBuilder


def _skip_softmax_off() -> tuple[bool, None]:
    return False, None


class FlashAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        is_cross_attention: bool = False,
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.is_cross_attention = is_cross_attention
        self.packed_trailing_padding = extra_impl_args.get(
            "packed_trailing_padding", False
        )
        if is_cross_attention:
            # Cross-attention never takes Skip Softmax, so it never reads the request.
            self._request_skip_softmax_threshold = _skip_softmax_off

        # Per-head sink logits (an extra always-attended column in the softmax
        # denominator) and a local attention window, both off by default.
        self.sinks = extra_impl_args.get("sinks")
        self.window_size = extra_impl_args.get("window_size", (-1, -1))

    def supports_graph_capture(self) -> bool:
        from sglang.kernels.arch import current_arch

        return (
            fa_ver == 3
            and current_arch().is_sm(9, 0)
            and self.sinks is None
            and not self._request_skip_softmax_threshold()[0]
        )

    def _request_skip_softmax_threshold(self) -> tuple[bool, float | None]:
        params = get_request_skip_softmax_params()
        if params is None:
            return False, None
        current_step = get_forward_context().current_timestep
        if not isinstance(current_step, Integral):
            raise RuntimeError(
                "Skip Softmax requires the denoising loop to publish an integer "
                f"step index, got {current_step!r}."
            )
        if current_step < params.start_step:
            return True, None
        return True, params.threshold_scale_factor

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata = None,
        *,
        return_softmax_lse: bool = False,
        num_splits: int = 1,
    ):
        use_trtllm, skip_threshold = self._request_skip_softmax_threshold()
        if use_trtllm:
            assert self.sinks is None, "run_skip_softmax does not support sinks"
            if return_softmax_lse:
                raise NotImplementedError(
                    "Skip Softmax does not support the LSE output required by "
                    "Ring Attention."
                )
            batch_size, query_length = query.shape[:2]
            kv_length = key.shape[1]
            metadata = get_fixed_sequence_metadata(
                query.device,
                batch_size,
                query_length,
                kv_length,
            )
            output = run_skip_softmax(
                query.reshape(-1, query.shape[-2], query.shape[-1]),
                key.reshape(-1, key.shape[-2], key.shape[-1]),
                value.reshape(-1, value.shape[-2], value.shape[-1]),
                seq_lens=metadata.seq_lens,
                cu_seqlens_q=metadata.cu_seqlens_q,
                cu_seqlens_kv=metadata.cu_seqlens_kv,
                max_seqlen_q=query_length,
                max_seqlen_kv=kv_length,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                threshold_scale_factor=skip_threshold,
                q_seq_lens_cpu=metadata.q_seq_lens_cpu,
                kv_seq_lens_cpu=metadata.kv_seq_lens_cpu,
            )
            return output.view(batch_size, query_length, *output.shape[1:])

        if attn_metadata is not None:
            if attn_metadata.max_seqlen_q is None:
                attn_metadata.max_seqlen_q = query.shape[1]
            if attn_metadata.max_seqlen_k is None:
                attn_metadata.max_seqlen_k = key.shape[1]
            max_seqlen_q = attn_metadata.max_seqlen_q
            max_seqlen_k = attn_metadata.max_seqlen_k
        else:
            max_seqlen_q = query.shape[1]
            max_seqlen_k = key.shape[1]

        # FA version selection:
        # - fa_ver == 3: call python function (can return Tensor or (Tensor, Tensor) depending on flag)
        # - fa_ver == 4: call custom ops with FIXED return schema
        if fa_ver == 3:
            flash_attn_op = flash_attn_varlen_func
            output = flash_attn_op(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                window_size=tuple(self.window_size),
                num_splits=num_splits,
                sinks=self.sinks,
                return_softmax_lse=return_softmax_lse,
                ver=fa_ver,
            )
            # FA3 appends its split accumulators after the LSE. Callers expect
            # the same (output, lse) pair as FA4.
            return output[:2] if return_softmax_lse else output

        if fa_ver == 4:
            if return_softmax_lse:
                out_tensor, softmax_lse = flash_attn_varlen_func_op_lse(
                    q=query,
                    k=key,
                    v=value,
                    cu_seqlens_q=None,
                    cu_seqlens_k=None,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    softmax_scale=self.softmax_scale,
                    causal=self.causal,
                    window_size=list(self.window_size),
                    num_splits=num_splits,
                    sinks=self.sinks,
                    return_softmax_lse=True,
                    ver=fa_ver,
                )
                return out_tensor, softmax_lse
            out_tensor = flash_attn_varlen_func_op(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                window_size=list(self.window_size),
                num_splits=num_splits,
                sinks=self.sinks,
                return_softmax_lse=False,
                ver=fa_ver,
            )
            return out_tensor

        raise ValueError(f"flash attention version {fa_ver} is not supported.")

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: AttentionMetadata = None,
    ) -> bool:
        # FA4 writes its epilogue through any token stride; same call as forward
        if fa_ver != 4 or self._request_skip_softmax_threshold()[0]:
            return False
        if out is None:
            return True
        if attn_metadata is not None:
            max_seqlen_q = attn_metadata.max_seqlen_q or query.shape[1]
            max_seqlen_k = attn_metadata.max_seqlen_k or key.shape[1]
        else:
            max_seqlen_q, max_seqlen_k = query.shape[1], key.shape[1]
        # self.sinks is impl-wide shape; Ulysses hands a head-shard here and
        # there is no call-site slice, so pass-through would read wrong.
        assert self.sinks is None, (
            "forward_into does not support per-head sinks; pass sinks=None to this impl"
        )
        flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
            window_size=tuple(self.window_size),
            ver=fa_ver,
            out=out,
        )
        return True

    supports_asymmetric_varlen: bool = True

    def forward_padded_single_sequence(
        self, query, key, value, *, cu_seqlens, max_seqlen
    ) -> torch.Tensor:
        """Attend to a live prefix with [0, used, total] offsets on device.

        Only the live output rows are consumed. Keeping Q dense lets FA4 use
        the two-CTA kernel on SM103. The live K/V length still changes on
        every graph replay, without specializing the capture on prompt length.
        """
        if (
            fa_ver == 4
            and self.packed_trailing_padding
            and not self.causal
            and self.sinks is None
            and tuple(self.window_size) == (-1, -1)
            and query.is_cuda
            and query.dtype == torch.bfloat16
            and query.shape == key.shape == value.shape
            and query.shape[1:] == (56, 128)
            and query.shape[0] == max_seqlen
            and 8192 <= max_seqlen <= 32768
            and cu_seqlens.shape == (3,)
            and torch.cuda.get_device_capability(query.device) == (10, 3)
        ):
            output = flash_attn_varlen_func(
                query.unsqueeze(0),
                key.unsqueeze(0),
                value.unsqueeze(0),
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                seqused_k=cu_seqlens[1:2],
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=self.softmax_scale,
                ver=fa_ver,
            )
            if isinstance(output, tuple):
                output = output[0]
            return output.squeeze(0)
        return self.forward_varlen(
            query, key, value, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        cu_seqlens_k_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        is_asymmetric = cu_seqlens_k is not None
        eff_cu_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
        eff_max_k = max_seqlen if max_seqlen_k is None else max_seqlen_k
        eff_cu_k_host = cu_seqlens_host if cu_seqlens_k is None else cu_seqlens_k_host

        use_trtllm, skip_threshold = self._request_skip_softmax_threshold()
        if use_trtllm:
            assert self.sinks is None, "run_skip_softmax does not support sinks"
            bounds = cu_seqlens_host
            used = (
                trailing_padding_used_len(
                    total_tokens=query.shape[0],
                    max_seqlen=max_seqlen,
                    bounds=bounds,
                )
                if not is_asymmetric
                and self.packed_trailing_padding
                and bounds is not None
                else None
            )
            if used is not None:
                live_cu_seqlens = cu_seqlens[:2]
                live_output = run_skip_softmax(
                    query[:used],
                    key[:used],
                    value[:used],
                    seq_lens=live_cu_seqlens[1:] - live_cu_seqlens[:-1],
                    cu_seqlens_q=live_cu_seqlens,
                    cu_seqlens_kv=live_cu_seqlens,
                    max_seqlen_q=used,
                    max_seqlen_kv=used,
                    softmax_scale=self.softmax_scale,
                    causal=self.causal,
                    threshold_scale_factor=skip_threshold,
                    q_seq_lens_cpu=get_host_sequence_lengths(bounds[:2]),
                    kv_seq_lens_cpu=get_host_sequence_lengths(bounds[:2]),
                )
                output = live_output.new_zeros(
                    query.shape[0], query.shape[1], value.shape[2]
                )
                output[:used] = live_output
                return output

            seq_lens = eff_cu_k[1:] - eff_cu_k[:-1]
            q_seq_lens_cpu = (
                get_host_sequence_lengths(cu_seqlens_host)
                if cu_seqlens_host is not None
                else None
            )
            kv_seq_lens_cpu = (
                get_host_sequence_lengths(eff_cu_k_host)
                if eff_cu_k_host is not None
                else None
            )
            return run_skip_softmax(
                query,
                key,
                value,
                seq_lens=seq_lens,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=eff_cu_k,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=eff_max_k,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                threshold_scale_factor=skip_threshold,
                q_seq_lens_cpu=q_seq_lens_cpu,
                kv_seq_lens_cpu=kv_seq_lens_cpu,
            )
        used = None
        if not is_asymmetric and fa_ver == 3 and cu_seqlens_host is not None:
            if tuple(cu_seqlens_host) == (0, query.shape[0]):
                used = query.shape[0]
            elif self.packed_trailing_padding:
                used = trailing_padding_used_len(
                    total_tokens=query.shape[0],
                    max_seqlen=max_seqlen,
                    bounds=cu_seqlens_host,
                )
        if used is not None:
            # One live sequence (plus trailing padding): FA3's batch kernel
            # gives its rows the same bytes without the varlen indexing (4%
            # faster at H3's H200 shapes). Padding rows are zeroed, as the
            # skip-softmax path leaves them; no live row attends to them.
            output = query.new_empty(query.shape[0], query.shape[1], value.shape[2])
            output[used:].zero_()
            live = flash_attn_varlen_func(
                query[None, :used],
                key[None, :used],
                value[None, :used],
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=used,
                max_seqlen_k=used,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                window_size=tuple(self.window_size),
                sinks=self.sinks,
                ver=fa_ver,
                out=output[None, :used],
            )
            # The FA2 fallback (no sgl-kernel FA3, e.g. CUDA < 12.3) ignores
            # `out` and returns a fresh tensor.
            live = live[0] if isinstance(live, tuple) else live
            if live.data_ptr() != output.data_ptr():
                output[:used] = live[0]
            return output
        output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=eff_cu_k,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=eff_max_k,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
            window_size=tuple(self.window_size),
            sinks=self.sinks,
            ver=fa_ver,
        )
        return output[0] if isinstance(output, tuple) else output

    def forward_ring_kv_chunk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one non-causal FlashAttention ring chunk with LSE output."""
        # Ring applies each chunk's softmax independently; a sink or local window
        # would fire once per chunk and be counted ring_ws times total.
        assert self.sinks is None and tuple(self.window_size) == (-1, -1), (
            "ring attention does not support sinks or a local window"
        )
        result = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens_on_device((0, query.shape[0]), query.device),
            cu_seqlens_k=cu_seqlens_on_device((0, key.shape[0]), key.device),
            max_seqlen_q=query.shape[0],
            max_seqlen_k=key.shape[0],
            softmax_scale=self.softmax_scale,
            causal=False,
            ver=fa_ver,
            return_softmax_lse=True,
        )
        if not isinstance(result, tuple):
            raise RuntimeError(
                "FlashAttention did not return the softmax LSE required by ring "
                "attention"
            )
        output, softmax_lse, *_ = result
        return output, softmax_lse
