import torch


def ggml_dequantize(
    weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype
):
    assert M > 0 and N > 0, "GGUF weight Input shape must be of positive dimensions"
    return torch.ops.sgl_kernel.ggml_dequantize.default(weight, quant_type, M, N, dtype)


# Types dispatched by each CUDA GGUF matmul kernel; an unlisted quant_type
# silently returns an all-zero output instead of raising (#64149).
_GGML_MMVQ_TYPES = frozenset(
    {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}
)
_GGML_MMQ_TYPES = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14})


def _validate_mul_mat_a8_args(weight, x, quant_type, row, supported, op):
    if quant_type not in supported:
        raise ValueError(
            f"unsupported GGML quant_type {quant_type} for {op}; supported "
            f"types: {sorted(supported)}"
        )
    if x.dim() != 2 or x.shape[1] % 32 != 0:
        raise ValueError(
            f"activation K must be a multiple of the 32-element GGML quant "
            f"block for {op}, got shape {tuple(x.shape)}"
        )
    if row <= 0 or row > weight.shape[0]:
        raise ValueError(
            f"row must be within [1, {weight.shape[0]}] for weight with "
            f"{weight.shape[0]} rows, got {row}"
        )


def ggml_mul_mat_vec_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    _validate_mul_mat_a8_args(
        weight, x, quant_type, row, _GGML_MMVQ_TYPES, "ggml_mul_mat_vec_a8"
    )
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_a8.default(weight, x, quant_type, row)


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    _validate_mul_mat_a8_args(
        weight, x, quant_type, row, _GGML_MMQ_TYPES, "ggml_mul_mat_a8"
    )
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
