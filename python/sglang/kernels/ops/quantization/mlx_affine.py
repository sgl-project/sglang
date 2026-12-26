# SPDX-License-Identifier: Apache-2.0
"""Weight-only MLX affine int4 kernels for Torch MPS tensors."""

from torch import Tensor

from sglang.srt.utils.tensor_bridge import mlx_call


def _matmul(x, weight, scales, biases):
    import mlx.core as mx

    return mx.quantized_matmul(
        x, weight, scales, biases, transpose=True, group_size=64, bits=4, mode="affine"
    )


def _lookup(ids, weight, scales, biases):
    import mlx.core as mx

    return mx.dequantize(
        weight[ids], scales[ids], biases[ids], group_size=64, bits=4, mode="affine"
    )


def affine_int4_linear(
    x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor
) -> Tensor:
    """Multiply by packed [out, in/8] weights with one affine bias per group."""
    return mlx_call(_matmul, x, weight, scales, biases, device=x.device)


def affine_int4_embedding(
    ids: Tensor, weight: Tensor, scales: Tensor, biases: Tensor
) -> Tensor:
    """Dequantize only requested vocabulary rows, including repeated token IDs."""
    rows = mlx_call(_lookup, ids.reshape(-1), weight, scales, biases, device=ids.device)
    return rows.reshape(*ids.shape, weight.shape[1] * 8)
