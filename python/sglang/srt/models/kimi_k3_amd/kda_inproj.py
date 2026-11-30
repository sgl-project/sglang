"""Kimi-K3 KDA input projection for Quark per-channel FP8 on ROCm.

fused_qkvg_proj reserves rows after ``[q,k,v,g]`` that the post-load merge fills
with the ``[f_a | b | pad]`` rows and channel scales, so one FP8 GEMM computes
``[q,k,v,g,f_a,b]`` at every batch size; f_b stays outside the merged GEMM.
A KDA layer has a ``KimiK3KdaInprojFp8Hip`` only when that tail is reserved.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.models.kimi_k3_rocm_quant import (
    _is_processed_quark_channel_fp8,
    _is_quark_channel_fp8,
    _is_quark_channel_fp8_scheme,
    _k3_channel_fp8_checkpoint_weight,
    _k3_channel_fp8_to_bf16,
)
from sglang.srt.utils import is_gfx95_supported

_is_gfx95 = is_gfx95_supported()
if _is_gfx95:
    from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import kda_f_b_gemm_hip


class KimiK3KdaInprojFp8Hip:
    # fused_qkvg_proj owns the merged rows; this holds their split and the f_b cache.
    weight_update_error = (
        "Online weight updates are not supported with the merged Quark FP8 "
        "Kimi-K3 KDA input projection: f_a/b live inside fused_qkvg_proj and "
        "f_b may be cached in BF16. Restart with SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ=0 "
        "before updating weights."
    )

    def __init__(
        self,
        *,
        tail_rows: int,
        head_tp_size: int,
        hidden_size: int,
        head_dim: int,
        local_num_heads: int,
    ) -> None:
        # Per-rank rows fused_qkvg_proj holds after [q,k,v,g] for [f_a | b | pad].
        self.tail_rows = tail_rows
        self.head_tp_size = head_tp_size
        # Shapes the merge checks: f_a is head_dim, b one per head, f_b head_dim per head.
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.local_num_heads = local_num_heads
        # Split of the merged output; None until merge() runs.
        self.sizes: Optional[list[int]] = None
        # BF16 f_b for the tiny GEMM; None runs f_b_proj instead.
        self.f_b_weight: Optional[torch.Tensor] = None

    @classmethod
    def build(
        cls,
        *,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        hidden_size: int,
        head_dim: int,
        local_num_heads: int,
        head_tp_size: int,
    ) -> Optional[KimiK3KdaInprojFp8Hip]:
        # None unless all four in-proj linears resolve to Quark per-channel FP8.
        tail_rows = k3_kda_inproj_fp8_tail_rows(
            quant_config=quant_config,
            prefix=prefix,
            hidden_size=hidden_size,
            head_dim=head_dim,
            local_num_heads=local_num_heads,
            head_tp_size=head_tp_size,
        )
        if not tail_rows:
            return None
        return cls(
            tail_rows=tail_rows,
            head_tp_size=head_tp_size,
            hidden_size=hidden_size,
            head_dim=head_dim,
            local_num_heads=local_num_heads,
        )

    def qkvg_output_sizes(self, *, projection_size: int) -> list[int]:
        # Global sizes, before MergedColumnParallelLinear shards each by head TP.
        return [projection_size] * 4 + [self.tail_rows * self.head_tp_size]

    def merge(
        self,
        *,
        qkvg_proj: nn.Module,
        qkvg_sizes: list[int],
        f_a_proj: nn.Module,
        b_proj: nn.Module,
        f_b_proj: nn.Module,
        activation_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if self.sizes is not None:
            # A re-run after weight processing must not re-read the processed layout.
            return self.f_b_weight
        merged = k3_merge_kda_inproj_fp8(
            qkvg_proj=qkvg_proj,
            qkvg_sizes=qkvg_sizes,
            tail_rows=self.tail_rows,
            hidden_size=self.hidden_size,
            head_dim=self.head_dim,
            local_num_heads=self.local_num_heads,
            f_a_proj=f_a_proj,
            b_proj=b_proj,
            f_b_proj=f_b_proj,
        )
        if merged is None:
            raise RuntimeError(
                "fused_qkvg_proj was built with a [f_a | b] tail but holds no extra "
                "rows. Save and load the state with the same "
                "SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ setting."
            )
        self.sizes, f_b_weight = merged
        # The BF16-only tiny GEMM rejects other activation dtypes (--dtype float16).
        if activation_dtype == torch.bfloat16:
            self.f_b_weight = f_b_weight
        return self.f_b_weight

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        qkvg_proj: nn.Module,
        f_b_proj: nn.Module,
        defer_f_b: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fused_states, _ = qkvg_proj(hidden_states)
        qkv, g_proj_states, f_a, beta, _pad = torch.split(
            fused_states, self.sizes, dim=-1
        )
        # Fused KDA decode consumes f_a and applies f_b itself.
        if defer_f_b:
            forget_gate = f_a
        elif self.f_b_weight is None:
            forget_gate = f_b_proj(f_a.contiguous())[0]
        else:
            forget_gate = _k3_kda_inproj_fp8_f_b(f_a=f_a, f_b_weight=self.f_b_weight)
        return qkv, beta, forget_gate, g_proj_states


def _resolves_to_quark_channel_fp8(
    *,
    layer_cls: type[LinearBase],
    quant_config: Optional[QuantizationConfig],
    prefix: str,
    input_size: int,
    output_size: int,
) -> bool:
    # Resolve a linear's quant method on a weightless probe of its class, before it exists;
    # Quark's layer_type_quant_config matches the class by name.
    probe = layer_cls.__new__(layer_cls)
    LinearBase.__init__(
        probe,
        input_size=input_size,
        output_size=output_size,
        quant_config=quant_config,
        prefix=prefix,
    )
    return _is_quark_channel_fp8_scheme(probe)


def k3_kda_inproj_fp8_tail_rows(
    *,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
    hidden_size: int,
    head_dim: int,
    local_num_heads: int,
    head_tp_size: int,
) -> int:
    # Per-rank rows after [q,k,v,g] for [f_a | b | pad]; 0 keeps the split projection.
    # Other quant configs never get a weightless probe.
    if not (
        envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.get()
        and isinstance(quant_config, QuarkConfig)
    ):
        return 0
    # The pad makes AITER preshuffle the wide weight, which needs K % 32 == 0.
    if hidden_size % 32 != 0:
        return 0
    wide_rows = 4 * head_dim * local_num_heads
    # (class, name, input size, full output size) as KimiK3DeltaAttention builds them.
    linears = (
        (
            MergedColumnParallelLinear,
            "fused_qkvg_proj",
            hidden_size,
            wide_rows * head_tp_size,
        ),
        (ReplicatedLinear, "f_a_proj", hidden_size, head_dim),
        (ColumnParallelLinear, "b_proj", hidden_size, local_num_heads * head_tp_size),
        (
            ColumnParallelLinear,
            "f_b_proj",
            head_dim,
            head_dim * local_num_heads * head_tp_size,
        ),
    )
    if not all(
        _resolves_to_quark_channel_fp8(
            layer_cls=layer_cls,
            quant_config=quant_config,
            prefix=f"{prefix}.{name}",
            input_size=input_size,
            output_size=output_size,
        )
        for layer_cls, name, input_size, output_size in linears
    ):
        return 0
    rows = head_dim + local_num_heads
    # Reserved at init and filled in place: a post-load row-cat strands ~1 GB/GPU at K3 TP8.
    # N % 64 == 0 keeps AITER's preshuffled FP8 GEMM (use_aiter_bpreshuffle_gemm).
    return rows + (-(wide_rows + rows)) % 64


def _k3_kda_inproj_fp8_f_b(
    *, f_a: torch.Tensor, f_b_weight: torch.Tensor
) -> torch.Tensor:
    # f_a is a strided column slice of the merged output; AITER's GEMM reads it in place.
    if _is_gfx95:
        return kda_f_b_gemm_hip(f_a=f_a, f_b_weight=f_b_weight)
    from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

    return kimi_k3_tiny_gemm(x=f_a, w=f_b_weight)


def k3_merge_kda_inproj_fp8(
    *,
    qkvg_proj: nn.Module,
    qkvg_sizes: list[int],
    tail_rows: int,
    hidden_size: int,
    head_dim: int,
    local_num_heads: int,
    f_a_proj: nn.Module,
    b_proj: nn.Module,
    f_b_proj: nn.Module,
) -> Optional[tuple[list[int], torch.Tensor]]:
    # (merged split sizes, BF16 f_b), or None when the loaded weight has no extra rows.
    mods = (qkvg_proj, f_a_proj, b_proj, f_b_proj)
    wide = sum(qkvg_sizes)
    # A processed restore (ShardedStateLoader, RemoteModelLoader) already holds the tail.
    if _is_processed_quark_channel_fp8(qkvg_proj):
        return _kda_inproj_fp8_processed(
            qkvg_proj=qkvg_proj,
            qkvg_sizes=qkvg_sizes,
            tail_rows=tail_rows,
            in_dim=hidden_size,
            n_fa=head_dim,
            n_b=local_num_heads,
            f_a_proj=f_a_proj,
            b_proj=b_proj,
            f_b_proj=f_b_proj,
        )
    # A fresh load is still in the [out, in] checkpoint layout here,
    # before process_weights_after_loading.
    weight = qkvg_proj.weight.data
    tail = weight.shape[0] - wide
    if tail == 0:
        return None
    in_dim, n_fa, n_b = hidden_size, head_dim, local_num_heads
    if not (
        weight.shape == (wide + tail_rows, in_dim)
        and all(_is_quark_channel_fp8(m) for m in mods)
        and f_a_proj.weight.shape == (n_fa, in_dim)
        and b_proj.weight.shape == (n_b, in_dim)
        and f_b_proj.weight.shape == (n_fa * n_b, n_fa)
    ):
        raise RuntimeError(
            "fused_qkvg_proj reserved a [f_a | b] tail but the KDA in-proj "
            "weights are not the Quark per-channel FP8 layout it was sized for."
        )
    scale = qkvg_proj.weight_scale.data
    fa_end, b_end = wide + n_fa, wide + n_fa + n_b
    weight[wide:fa_end].copy_(f_a_proj.weight.data)
    weight[fa_end:b_end].copy_(b_proj.weight.data)
    weight[b_end:].zero_()
    scale[wide:fa_end].copy_(f_a_proj.weight_scale.data.reshape(-1))
    scale[fa_end:b_end].copy_(b_proj.weight_scale.data.reshape(-1))
    scale[b_end:].fill_(1.0)
    sizes = [*qkvg_sizes, n_fa, n_b, tail - n_fa - n_b]
    f_b = _k3_channel_fp8_to_bf16(
        module=f_b_proj, weight=f_b_proj.weight.data
    ).contiguous()
    return sizes, f_b


def _kda_inproj_fp8_processed(
    *,
    qkvg_proj: nn.Module,
    qkvg_sizes: list[int],
    tail_rows: int,
    in_dim: int,
    n_fa: int,
    n_b: int,
    f_a_proj: nn.Module,
    b_proj: nn.Module,
    f_b_proj: nn.Module,
) -> Optional[tuple[list[int], torch.Tensor]]:
    wide = sum(qkvg_sizes)
    tail = qkvg_proj.weight.shape[1] - wide
    if tail == 0:
        return None
    mods = (qkvg_proj, f_a_proj, b_proj, f_b_proj)
    # Quark normalizes all four to one FP8 format (e4m3fnuz on gfx94x).
    fp8_dtype = qkvg_proj.weight.dtype
    if not (
        qkvg_proj.weight.shape == (in_dim, wide + tail_rows)
        and all(_is_processed_layout(m) for m in mods)
        and all(m.weight_scale is None or m.weight.dtype == fp8_dtype for m in mods)
        and f_a_proj.weight.shape == (in_dim, n_fa)
        and b_proj.weight.shape == (in_dim, n_b)
        and f_b_proj.weight.shape == (n_fa, n_fa * n_b)
    ):
        raise RuntimeError(
            "fused_qkvg_proj has a processed [f_a | b] tail but the KDA in-proj "
            "weights are not the processed Quark per-channel FP8 layout it holds."
        )
    # A state saved without the tail fills only its first columns, leaving a stale tail,
    # so the tail must hold f_a_proj/b_proj's own bytes and scales.
    tail_weight = _k3_channel_fp8_checkpoint_weight(qkvg_proj)[wide:]
    tail_scale = qkvg_proj.weight_scale.reshape(-1)[wide:]
    # The pad rows' outputs are split off and dropped, so only f_a and b are compared.
    if not (
        _tail_holds(
            tail_weight=tail_weight[:n_fa],
            tail_scale=tail_scale[:n_fa],
            linear=f_a_proj,
        )
        and _tail_holds(
            tail_weight=tail_weight[n_fa : n_fa + n_b],
            tail_scale=tail_scale[n_fa : n_fa + n_b],
            linear=b_proj,
        )
    ):
        raise RuntimeError(
            "The restored fused_qkvg_proj tail does not hold the merged [f_a | b] "
            "rows or scales of this state's f_a_proj/b_proj. Save and load the state "
            "with the same SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ setting, or save it again "
            "from the original checkpoint."
        )
    # The same BF16 f_b a fresh load caches; e4m3fnuz bytes with 2x scales dequantize equal.
    if f_b_proj.weight_scale is None:
        # QuarkW8A8Fp8 already dequantized this N % 16 != 0 partition.
        f_b = f_b_proj.weight.t().to(torch.bfloat16).contiguous()
    else:
        f_b = _k3_channel_fp8_to_bf16(
            module=f_b_proj, weight=_k3_channel_fp8_checkpoint_weight(f_b_proj)
        ).contiguous()
    return [*qkvg_sizes, n_fa, n_b, tail - n_fa - n_b], f_b


def _is_processed_layout(linear: nn.Module) -> bool:
    # What QuarkW8A8Fp8 leaves on ROCm, as an [in, out] weight:
    # scale-less out_dtype when N % 16 != 0, else FP8 with one scale per output channel.
    if not (
        _is_quark_channel_fp8_scheme(linear) and _is_processed_quark_channel_fp8(linear)
    ):
        return False
    weight, scale = linear.weight, linear.weight_scale
    out_features = weight.shape[1]
    if out_features % 16 != 0:
        return scale is None and weight.dtype == linear.scheme.out_dtype
    return (
        weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and isinstance(scale, torch.Tensor)
        and scale.shape in ((out_features,), (out_features, 1))
    )


def _tail_holds(
    *, tail_weight: torch.Tensor, tail_scale: torch.Tensor, linear: nn.Module
) -> bool:
    # tail_weight is [out, in] in the processed FP8 format.
    # A scale-less linear is QuarkW8A8Fp8's out_dtype dequant (N % 16 != 0); compare after it.
    if linear.weight_scale is None:
        dequant = tail_weight.to(torch.float32) * tail_scale.view(-1, 1)
        return torch.equal(dequant.to(linear.weight.dtype), linear.weight.t())
    return torch.equal(tail_scale, linear.weight_scale.reshape(-1)) and torch.equal(
        tail_weight.view(torch.uint8),
        _k3_channel_fp8_checkpoint_weight(linear).view(torch.uint8),
    )
