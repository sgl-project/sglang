import torch

# Types dispatched by the CUDA GGUF dequantize kernel (dequantize.cuh). Any
# other value makes ggml_get_to_cuda return nullptr and crashes the host
# process (SIGSEGV), so the wrapper rejects it before the launch.
_GGML_DEQUANT_TYPES = {
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
}

# (block_size, type_size) per supported type, matching gguf GGML_QUANT_SIZES
# with QK_K=256. Used to derive the logical shape the packed weight can
# actually fill; declared sizes beyond it read out of bounds.
_GGML_QUANT_SIZES = {
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
}


def ggml_dequantize(
    weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype
):
    assert M > 0 and N > 0, "GGUF weight Input shape must be of positive dimensions"
    if quant_type not in _GGML_DEQUANT_TYPES:
        raise ValueError(
            f"unsupported GGML quant_type {quant_type}; supported types: "
            f"{sorted(_GGML_DEQUANT_TYPES)}"
        )
    block_size, type_size = _GGML_QUANT_SIZES[quant_type]
    if weight.dim() != 2 or weight.shape[1] % type_size != 0:
        raise ValueError(
            f"packed {quant_type} weight must be 2D with a row size that is a "
            f"multiple of {type_size} bytes, got shape {tuple(weight.shape)}"
        )
    expected = (
        weight.shape[0],
        weight.shape[1] // type_size * block_size,
    )
    if (M, N) != expected:
        raise ValueError(
            f"declared output shape ({M}, {N}) does not match the packed "
            f"{quant_type} weight {tuple(weight.shape)}; expected {expected}"
        )
    return torch.ops.sgl_kernel.ggml_dequantize.default(weight, quant_type, M, N, dtype)


def ggml_mul_mat_vec_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_a8.default(weight, x, quant_type, row)


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_a8.default(weight, x, quant_type, row)


def ggml_moe_a8(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_token_post_padded: torch.Tensor,
    type: int,
    row: int,
    topk: int,
    tokens: int,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_moe_a8.default(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_token_post_padded,
        type,
        row,
        topk,
        tokens,
    )


def ggml_moe_a8_vec(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_moe_a8_vec.default(
        input, weight, topk_ids, top_k, type, row, tokens
    )


def ggml_moe_get_block_size(type: int) -> int:
    return torch.ops.sgl_kernel.ggml_moe_get_block_size.default(type)
