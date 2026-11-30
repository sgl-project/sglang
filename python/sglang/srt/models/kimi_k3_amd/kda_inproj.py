"""Kimi-K3 KDA input projection for Quark per-channel FP8 on ROCm.

fused_qkvg_proj reserves rows after ``[q,k,v,g]`` that the post-load merge fills
with the ``[f_a | b | pad]`` rows and channel scales, so one FP8 GEMM covers the
whole in-proj at every batch size. ``KimiK3DeltaAttention`` builds one
``KimiK3KdaInprojFp8Hip`` per layer only when that tail is reserved.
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
    _k3_channel_fp8_to_bf16,
)
from sglang.srt.utils import is_gfx95_supported

_is_gfx95 = is_gfx95_supported()
if _is_gfx95:
    from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import kda_f_b_gemm_hip


class KimiK3KdaInprojFp8Hip:
    """The merged Quark FP8 in-proj of one KDA layer; fused_qkvg_proj owns the rows."""

    weight_update_error = (
        "Online weight updates are not supported with the merged Quark FP8 "
        "Kimi-K3 KDA input projection: f_a/b live inside fused_qkvg_proj and "
        "f_b is cached in BF16. Restart with SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ=0 "
        "before updating weights."
    )

    def __init__(self, *, tail_rows: int) -> None:
        # Per-rank rows fused_qkvg_proj holds after [q,k,v,g] for [f_a | b | pad].
        self.tail_rows = tail_rows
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
        """One per KDA layer whose in-proj resolves to Quark per-channel FP8, else None."""
        tail_rows = k3_kda_inproj_fp8_tail_rows(
            quant_config=quant_config,
            prefix=prefix,
            hidden_size=hidden_size,
            head_dim=head_dim,
            local_num_heads=local_num_heads,
            head_tp_size=head_tp_size,
        )
        return cls(tail_rows=tail_rows) if tail_rows else None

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
        """Fill the reserved tail and return the BF16 f_b (or None); a re-run keeps the merge."""
        if self.sizes is not None:
            # A re-run after weight processing must not re-read the processed layout.
            return self.f_b_weight
        merged = k3_merge_kda_inproj_fp8(
            qkvg_proj=qkvg_proj,
            qkvg_sizes=qkvg_sizes,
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
        """(qkv, beta, forget_gate, g) from one GEMM through qkvg_proj's merged weight."""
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
            forget_gate = k3_kda_inproj_fp8_f_b(f_a=f_a, f_b_weight=self.f_b_weight)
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
    """Rows fused_qkvg_proj reserves per rank after [q,k,v,g] for [f_a | b | pad], or 0.

    Reserving them at init lets k3_merge_kda_inproj_fp8 fill them in place. A
    post-load row-cat would free the wide weight and allocate a slightly larger
    one per layer, which strands caching-allocator segments that empty_cache
    cannot return (~1 GB per GPU at Kimi-K3 TP8).
    """
    # Other quant configs never get a weightless probe.
    if not (
        envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.get()
        and isinstance(quant_config, QuarkConfig)
    ):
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
    # N % 64 == 0 keeps AITER's preshuffled FP8 GEMM (use_aiter_bpreshuffle_gemm).
    return rows + (-(wide_rows + rows)) % 64


def k3_kda_inproj_fp8_f_b(
    *, f_a: torch.Tensor, f_b_weight: torch.Tensor
) -> torch.Tensor:
    """f_b on f_a, a row slice of the merged Quark FP8 in-proj output;
    gfx95x reads it in place with AITER's tuned GEMM, other targets use the tiny GEMM."""
    if _is_gfx95:
        return kda_f_b_gemm_hip(f_a=f_a, f_b_weight=f_b_weight)
    from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

    return kimi_k3_tiny_gemm(x=f_a, w=f_b_weight)


def k3_merge_kda_inproj_fp8(
    *,
    qkvg_proj: nn.Module,
    qkvg_sizes: list[int],
    f_a_proj: nn.Module,
    b_proj: nn.Module,
    f_b_proj: nn.Module,
) -> Optional[tuple[list[int], Optional[torch.Tensor]]]:
    """Write Quark FP8 [f_a | b | pad] rows and channel scales into qkvg_proj.

    Fills the tail reserved by k3_kda_inproj_fp8_tail_rows in place. Returns
    (split sizes of the merged output, BF16 f_b for the tiny GEMM), or None
    when no tail was reserved. Reads the [out, in] checkpoint layout, so it
    normally runs before ``process_weights_after_loading``.

    Loaders that restore a saved, already-processed state (ShardedStateLoader,
    RemoteModelLoader) process first; the tail then already holds the merged
    rows, so only the sizes are returned and f_b is None (f_b_proj runs it).
    """
    mods = (qkvg_proj, f_a_proj, b_proj, f_b_proj)
    wide = sum(qkvg_sizes)
    if _is_processed_quark_channel_fp8(qkvg_proj):
        return _kda_inproj_fp8_processed_sizes(
            qkvg_proj=qkvg_proj,
            qkvg_sizes=qkvg_sizes,
            f_a_proj=f_a_proj,
            b_proj=b_proj,
            f_b_proj=f_b_proj,
        )
    weight = qkvg_proj.weight.data
    tail = weight.shape[0] - wide
    if tail == 0:
        return None
    scale = qkvg_proj.weight_scale.data
    n_fa, n_b = f_a_proj.weight.shape[0], b_proj.weight.shape[0]
    if not (
        all(_is_quark_channel_fp8(m) for m in mods)
        and f_a_proj.weight.shape[1] == b_proj.weight.shape[1] == weight.shape[1]
        and tail >= n_fa + n_b
    ):
        raise RuntimeError(
            "fused_qkvg_proj reserved a [f_a | b] tail but the KDA in-proj "
            "weights are not the Quark per-channel FP8 layout it was sized for."
        )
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


def _kda_inproj_fp8_processed_sizes(
    *,
    qkvg_proj: nn.Module,
    qkvg_sizes: list[int],
    f_a_proj: nn.Module,
    b_proj: nn.Module,
    f_b_proj: nn.Module,
) -> Optional[tuple[list[int], None]]:
    # Split sizes of a qkvg_proj whose merged tail was restored already processed.
    in_dim, rows = qkvg_proj.weight.shape
    wide = sum(qkvg_sizes)
    tail = rows - wide
    if tail == 0:
        return None
    n_fa, n_b = f_a_proj.weight.shape[1], b_proj.weight.shape[1]
    if not (
        all(_is_processed_quark_channel_fp8(m) for m in (f_a_proj, b_proj, f_b_proj))
        and f_a_proj.weight.shape[0] == b_proj.weight.shape[0] == in_dim
        and tail >= n_fa + n_b
    ):
        raise RuntimeError(
            "fused_qkvg_proj has a processed [f_a | b] tail but the KDA in-proj "
            "weights are not the processed Quark per-channel FP8 layout it holds."
        )
    # A state saved without the tail loads into a narrowed view;
    # the weight may be preshuffled, the scales never are.
    scale = qkvg_proj.weight_scale.reshape(-1)
    # The merge writes pad scales of 1.0 that processing may rescale (2x for e4m3fnuz);
    # ask only for one positive value.
    pad_scale = scale[wide + n_fa + n_b :]
    if not (
        torch.equal(scale[wide : wide + n_fa], f_a_proj.weight_scale.reshape(-1))
        and bool((pad_scale > 0).all())
        and bool((pad_scale == pad_scale[:1]).all())
    ):
        raise RuntimeError(
            "The restored fused_qkvg_proj tail does not hold the merged [f_a | b] "
            "rows. Save and load the state with the same "
            "SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ setting."
        )
    return [*qkvg_sizes, n_fa, n_b, tail - n_fa - n_b], None
