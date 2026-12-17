"""Opt-in MXFP4 side weights for DeepSeek V4.1 Flash on SM107."""

import torch


def dequantize_rows(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Apply one canonical E8M0 scale per block of 32 E4M3 values."""
    n, k = weight.shape
    if k % 32 or scales.numel() != n * (k // 32) or scales.element_size() != 1:
        raise ValueError("Expected one E8M0 byte per 32 weights")
    exponent = scales.contiguous().view(torch.uint8).reshape(n, k // 32, 1)
    return (
        (weight.reshape(n, k // 32, 32).float() * torch.exp2(exponent.float() - 127))
        .reshape(n, k)
        .bfloat16()
    )


def pack_weight(weight: torch.Tensor, scales: torch.Tensor):
    import flashinfer

    # Bound temporary FP32 storage for the 32K-row query projection.
    bf16 = torch.empty_like(
        weight, dtype=torch.bfloat16, memory_format=torch.contiguous_format
    )
    scales = scales.reshape(weight.shape[0], -1)
    for start in range(0, weight.shape[0], 4096):
        rows = slice(start, start + 4096)
        bf16[rows] = dequantize_rows(weight[rows], scales[rows])
    return flashinfer.mxfp4_quantize(bf16)


def linear_mxfp4(
    x: torch.Tensor, packed: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    import flashinfer

    weight, scales = packed
    values, factors = flashinfer.mxfp4_quantize(x.contiguous())
    return flashinfer.mm_fp4(
        values,
        weight.T,
        factors,
        scales.T,
        block_size=32,
        use_nvfp4=False,
        out_dtype=torch.bfloat16,
        backend="cute-dsl",
    )


def build_side_weight(linear, *, sm: int, batch_invariant: bool):
    """Pack only canonical FlashInfer FP8 weights. Keep originals for fallback."""
    if sm != 107 or batch_invariant or linear is None:
        return None
    method = getattr(linear, "quant_method", None)
    backend = getattr(method, "mxfp8_dense_backend", None)
    if backend is None or not (
        backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl()
    ):
        return None
    weight = linear.weight
    if (
        weight.ndim != 2
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_cuda
        or weight.shape[0] % 128
        or weight.shape[1] % 128
        or linear.bias is not None
    ):
        return None
    if method.use_mxfp8:
        scales = linear.weight_scale_inv
    elif method.block_fp8_as_mxfp8 and not getattr(
        linear, "keep_plain_weight_layout", False
    ):
        # The model post-load hook precedes Fp8LinearMethod's per-layer
        # postprocessing. Validate the checkpoint scales directly here.
        from sglang.srt.layers.quantization.fp8_utils import (
            block_fp8_scale_to_mxfp8_e8m0,
        )

        try:
            scales = block_fp8_scale_to_mxfp8_e8m0(
                linear.weight_scale_inv, weight.shape, method.weight_block_size
            )
        except ValueError:
            return None
    else:
        return None
    return pack_weight(weight.detach(), scales.detach())


def target_projections(layer):
    """Only the five target projections, excluding indexer and routed experts."""
    attn = layer.self_attn
    if not attn.is_dsv41 or attn.hidden_size != 5120 or attn.attn_tp_size != 1:
        return
    yield attn.wq_b
    yield attn.wo_b
    if attn.fuse_wqa_wkv and tuple(attn.wqkv_a.weight.shape) == (1792, 5120):
        yield attn.wqkv_a
    shared = getattr(layer.mlp, "shared_experts", None)
    if shared is not None:
        yield shared.gate_up_proj
        yield shared.down_proj


def refresh_side_weight(linear, *, sm: int, batch_invariant: bool):
    """Preserve the storage addresses captured in CUDA graphs on reload."""
    previous = getattr(linear, "dsv41_mxfp4", None)
    updated = build_side_weight(linear, sm=sm, batch_invariant=batch_invariant)
    if previous is None:
        linear.dsv41_mxfp4 = updated
        return
    if updated is None:
        raise RuntimeError("MXFP4 layout changed during reload. Restart the server.")
    for dest, src in zip(previous, updated, strict=True):
        dest.copy_(src)
