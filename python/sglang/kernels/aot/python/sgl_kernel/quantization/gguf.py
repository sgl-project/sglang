import torch


def ggml_dequantize(
    weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype
):
    assert M > 0 and N > 0, "GGUF weight Input shape must be of positive dimensions"
    return torch.ops.sgl_kernel.ggml_dequantize.default(weight, quant_type, M, N, dtype)


def ggml_mul_mat_vec_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_a8.default(weight, x, quant_type, row)


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_a8.default(weight, x, quant_type, row)


def _validate_moe_dispatch(
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_token_post_padded,
    quant_type: int,
    supported,
    op: str,
):
    # An unlisted quant_type silently returns an all-zero output (#64149);
    # the MoE kernels dispatch the same subsets as their matmul siblings.
    if quant_type not in supported:
        raise ValueError(
            f"unsupported GGML quant_type {quant_type} for {op}; supported "
            f"types: {sorted(supported)}"
        )
    if sorted_token_ids.numel() != expert_ids.numel():
        raise ValueError(
            f"sorted_token_ids and expert_ids must have the same length for "
            f"{op}, got {sorted_token_ids.numel()} and {expert_ids.numel()}"
        )
    npp = (
        num_token_post_padded.item()
        if torch.is_tensor(num_token_post_padded)
        else num_token_post_padded
    )
    if not (0 <= npp <= sorted_token_ids.numel()):
        raise ValueError(
            f"num_token_post_padded must be within [0, "
            f"{sorted_token_ids.numel()}] for {op}, got {npp}"
        )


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
    _validate_moe_dispatch(
        sorted_token_ids,
        expert_ids,
        num_token_post_padded,
        type,
        {2, 3, 6, 7, 8, 10, 11, 12, 13, 14},
        "ggml_moe_a8",
    )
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


_GGML_MOE_VEC_TYPES = frozenset(
    {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}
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
    if type not in {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}:
        raise ValueError(
            f"unsupported GGML quant_type {type} for ggml_moe_a8_vec; "
            f"supported types: {sorted(_GGML_MOE_VEC_TYPES)}"
        )
    return torch.ops.sgl_kernel.ggml_moe_a8_vec.default(
        input, weight, topk_ids, top_k, type, row, tokens
    )


def ggml_moe_get_block_size(type: int) -> int:
    return torch.ops.sgl_kernel.ggml_moe_get_block_size.default(type)
