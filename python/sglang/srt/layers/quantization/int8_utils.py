from typing import List, Optional

import torch

from sglang.kernels.ops.gemm.int8_kernel import w8a8_block_int8_matmul
from sglang.kernels.ops.quantization.int8_kernel import (
    per_token_group_quant_int8,
    sglang_per_token_group_quant_int8,
)
from sglang.srt.utils import is_cuda

_is_cuda = is_cuda()
_FAST_GROUP_QUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FAST_GROUP_QUANT_SIZES = (16, 32, 64, 128, 256)


def apply_w8a8_block_int8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert input_scale is None
    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    group_size = block_size[1]

    if (
        _is_cuda
        and input_2d.is_cuda
        and input_2d.is_contiguous()
        and input_2d.numel() > 0
        and input_2d.dtype in _FAST_GROUP_QUANT_DTYPES
        and group_size in _FAST_GROUP_QUANT_SIZES
        and input_2d.shape[-1] % group_size == 0
        and input_2d.data_ptr() % 32 == 0
    ):
        q_input, x_scale = sglang_per_token_group_quant_int8(input_2d, group_size)
    else:
        q_input, x_scale = per_token_group_quant_int8(input_2d, group_size)

    fused_bias = (
        bias
        if (
            bias is not None
            and bias.ndim == 1
            and bias.shape[0] == weight.shape[0]
            and bias.is_contiguous()
        )
        else None
    )
    output = w8a8_block_int8_matmul(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        output_dtype=input.dtype,
        bias=fused_bias,
    )

    if bias is not None and fused_bias is None:
        output = output + bias
    if output.dtype != input.dtype:
        output = output.to(dtype=input.dtype)
    return output.view(*output_shape)


def block_dequant(
    x_q_block: torch.Tensor,
    x_s: torch.Tensor,
    block_size: List[int],
) -> torch.Tensor:
    """This function conducts block-wise dequantization.
    The inputs are block-wise quantization tensor `x_q_block`, block-wise quantization scale
    and the block size.
    The outputs are dequantized tensor.
    """
    block_n, block_k = block_size[0], block_size[1]
    n, k = x_q_block.shape
    n_tiles = (n + block_n - 1) // block_n
    k_tiles = (k + block_k - 1) // block_k
    assert n_tiles == x_s.shape[0]
    assert k_tiles == x_s.shape[1]

    x_dq_block = x_q_block.to(torch.float32)

    for i in range(k_tiles):
        for j in range(n_tiles):
            x_dq_block[
                j * block_n : min((j + 1) * block_n, n),
                i * block_k : min((i + 1) * block_k, k),
            ] *= x_s[j][i]

    return x_dq_block
