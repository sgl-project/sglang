"""Vendored gfx950 and gfx1250 TLX GEMM bridges.

The default ``linear`` path runs ``x @ weight.T`` for an ``[N, K]`` weight and any leading
dims and strides, any M/N/K. Rejected (see ``mm_supported``): other or mixed dtypes,
empty inputs, and BF16 single rows. Bias is not part of the contract, and the caller
gates the architecture. Runtime requirements are in
``sglang/kernels/jit/utils/tlx_runtime.py``.
"""

import torch

_GFX1250_FLUX2_SHAPES = frozenset(
    {
        (4112, 55296, 6144),
        (4112, 6144, 24576),
        (3600, 36864, 6144),
        (3600, 6144, 6144),
        (3600, 6144, 18432),
        (512, 36864, 6144),
        (512, 6144, 18432),
        (512, 6144, 6144),
        (512, 6144, 15360),
        (3600, 128, 6144),
    }
)


def gfx1250_mm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Measured FLUX.2 BF16 coverage; the caller gates gfx1250 and bias.

    Keep other projections on their native route. Canonical layouts avoid
    repacking. The gfx1250 operation validates pointer alignment inside the
    custom operator, outside torch.compile tracing.
    """
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device.type != "cuda"
        or weight.device != x.device
        or x.shape[-1] == 0
        or weight.shape[1] != x.shape[-1]
        or not x.is_contiguous()
        or weight.stride() != (x.shape[-1], 1)
    ):
        return False
    return (
        x.numel() // x.shape[-1],
        weight.shape[0],
        x.shape[-1],
    ) in _GFX1250_FLUX2_SHAPES


def mm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``linear(x, weight)`` handles these operands; host-only, never reads device data."""
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    # mm sends bf16 single rows to a packed GEMV built on tlx.amd_packed_dot2, which uTLX lacks.
    return x.numel() > 0 and not (
        x.dtype == torch.bfloat16 and x.numel() == x.shape[-1]
    )


def linear(
    x: torch.Tensor, weight: torch.Tensor, *, use_gfx1250: bool = False
) -> torch.Tensor:
    """``x @ weight.T``; gfx1250 callers select the vendored uTLX operation."""
    if use_gfx1250:
        try:
            from sglang.kernels.ops.gemm.tlx_mm_gfx1250 import mm
        except ImportError as error:
            raise RuntimeError(
                "gfx1250 TLX GEMM requires compatible Triton and uTLX packages; "
                "install triton and triton-utlx before enabling SGLANG_USE_TLX_GEMM"
            ) from error
    else:
        from sglang.kernels.jit.utils.tlx_runtime import (
            add_missing_hip_options,
            add_missing_triton_knobs,
            inline_intra_wave_pipeline_stages,
        )
        from sglang.kernels.ops.gemm.tlx_mm import mm

        add_missing_triton_knobs()
        add_missing_hip_options()
        inline_intra_wave_pipeline_stages()
    out = mm(x.reshape(-1, x.shape[-1]), weight.t())
    return out.view(*x.shape[:-1], weight.shape[0])


def grouped_image_qkv(
    x: torch.Tensor, weights, *, stream_k: bool = True, split_tail: bool = False
):
    """Experimental installed TLX image-QKV bridge with separate outputs."""
    from sglang.kernels.ops.gemm.tlx_grouped_mm_gfx1250 import grouped_image_qkv

    outputs = grouped_image_qkv(
        x.reshape(-1, x.shape[-1]), weights, stream_k=stream_k, split_tail=split_tail
    )
    return tuple(out.view(*x.shape[:-1], weights[0].shape[0]) for out in outputs)


def grouped_ff_input(image, text, image_weight, text_weight):
    """Experimental vendored uTLX bridge for paired FF-input projections."""
    from sglang.kernels.ops.gemm.tlx_grouped_mm_gfx1250 import grouped_ff_input

    outputs = grouped_ff_input(
        image.reshape(-1, image.shape[-1]),
        text.reshape(-1, text.shape[-1]),
        image_weight,
        text_weight,
    )
    return tuple(
        out.view(*x.shape[:-1], weight.shape[0])
        for out, x, weight in zip(outputs, (image, text), (image_weight, text_weight))
    )


def grouped_output(
    image, text, wi, wt, *, block_m=256, stream_k=True, split_tail=False
):
    """Experimental vendored uTLX bridge for paired output projections."""
    from sglang.kernels.ops.gemm.tlx_grouped_mm_gfx1250 import grouped_output

    outputs = grouped_output(
        image.reshape(-1, image.shape[-1]),
        text.reshape(-1, text.shape[-1]),
        wi,
        wt,
        block_m=block_m,
        stream_k=stream_k,
        split_tail=split_tail,
    )
    return tuple(
        out.view(*x.shape[:-1], 6144) for out, x in zip(outputs, (image, text))
    )
