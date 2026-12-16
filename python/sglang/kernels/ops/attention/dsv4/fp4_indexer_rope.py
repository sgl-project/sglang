"""Fused RoPE and two-stage fp4 packing for low-ratio index keys and queries.

Keys add RMSNorm and a 68-byte cache store and use the group's first position;
queries have neither and use each token's own position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from .fp4_indexer import INDEX_K_SLOT_BYTES
from .utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_index_k_module(
    head_dim: int, rope_dim: int, page_size: int, ratio: int
) -> Module:
    args = make_cpp_args(head_dim, rope_dim, page_size, ratio, is_arch_support_pdl())
    return load_jit(
        make_name("index_k_rope_pack"),
        *args,
        cuda_files=["deepseek_v4/fp4_indexer_rope.cuh"],
        cuda_wrappers=[("index_k", f"IndexKKernel<{args}>::run_index_k")],
    )


@cache_once
def _jit_index_q_module(head_dim: int, rope_dim: int) -> Module:
    args = make_cpp_args(head_dim, rope_dim, is_arch_support_pdl())
    return load_jit(
        make_name("index_q_rope_pack"),
        *args,
        cuda_files=["deepseek_v4/fp4_indexer_rope.cuh"],
        cuda_wrappers=[
            ("index_q_weights", f"IndexQKernel<{args}>::run_index_q_weights"),
        ],
    )


def index_k_norm_rope_pack_store(
    input: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    ratio: int,
) -> None:
    """Normalize, rotate, quantize twice and store one index-K slot per token.

    :param input: ``[num_tokens, index_head_dim]`` bf16 -- ``wk(latent)``,
                  *before* ``k_norm``.
    :param norm_weight: ``[index_head_dim]`` bf16, ``k_norm.weight``.
    :param eps: ``k_norm.eps``.
    :param freqs_cis: ``[max_pos, rope_head_dim]`` fp32, real/imag interleaved --
                      ``torch.view_as_real(freqs).flatten(-2)``. Indexed
                      in-kernel, so pass the whole table rather than a gather.
    :param positions: ``[num_tokens]`` int32 or int64, the token position. The
                      group position is masked out of it in-kernel.
    :param loc: ``[num_tokens]`` int64, the index-K slot. ``0`` is the reserved
                dummy; those rows publish nothing.
    :param cache: the layer's index-K buffer, ``[npages, page_size * 68]`` uint8.
    :param ratio: the layer's compress ratio. A power of two.

    .. note:: Two quantization stages, not one. The fake-quant's amax floor is
       ``6 * 2**-126`` and the packer's is ``1e-4``, applied on opposite sides
       of the divide by 6, so the packer can recover an exponent the fake-quant
       gave away and collapsing them is not equivalent.
    """
    head_dim = input.shape[-1]
    _jit_index_k_module(
        head_dim, freqs_cis.shape[-1], cache.shape[1] // INDEX_K_SLOT_BYTES, ratio
    ).index_k(input, norm_weight, freqs_cis, positions, loc, cache, float(eps))


def index_q_rope_pack_weights(
    input: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    head_weights: torch.Tensor,
    weight_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate, quantize twice and pack one indexer query per (token, head), plus
    the indexer's head weights, one launch.

    Head weights match ``head_weights(x).float()``: multiply in fp32,
    round to nearest-even bf16, then widen to fp32.

    :param input: ``[num_tokens, heads, index_head_dim]`` bf16 with strides
                  ``(S, index_head_dim, 1)``, any ``S >= heads * index_head_dim``:
                  a column slice of a wider GEMM output is read in place.
    :param head_weights: ``[num_tokens, heads]`` bf16, the raw ``weights_proj``
                         output (before the scale).
    :param weight_scale: ``softmax_scale * heads**-0.5``; rounded to fp32 in the
                         kernel exactly as torch rounds a Python scalar for a
                         bf16 tensor multiply.
    :return: ``(payload, scale, weights)`` -- ``[num_tokens * heads, index_head_dim // 2]``
             int8, ``[num_tokens * heads]`` int32 (the four ue8m0 block exponents
             packed little-endian) and ``[num_tokens, heads]`` fp32.
    """
    num_tokens, heads, head_dim = input.shape
    rows = num_tokens * heads
    # Warp kernel loads 4B-aligned bf16x2; SM100 block kernel (>= 8192 rows) loads 32B vectors.
    # Leave overlapping token strides (< heads * head_dim) untouched so RuntimeCheck rejects them.
    use_sm100_block = (
        rows >= 8192
        and input.is_cuda
        and torch.cuda.get_device_capability(input.device)[0] == 10
    )
    align_bytes = 32 if use_sm100_block else 4
    elem_align = align_bytes // 2
    if num_tokens <= 1 or input.stride(0) >= heads * head_dim:
        if input.data_ptr() % align_bytes != 0:
            input = input.clone(memory_format=torch.contiguous_format)
        elif (
            input.stride(1) != head_dim
            or input.stride(2) != 1
            or (num_tokens > 1 and input.stride(0) % elem_align != 0)
        ):
            input = input.contiguous()
    payload = input.new_empty((rows, head_dim // 2), dtype=torch.int8)
    scale = input.new_empty((rows,), dtype=torch.int32)
    weights = input.new_empty((num_tokens, heads), dtype=torch.float32)

    _jit_index_q_module(head_dim, freqs_cis.shape[-1]).index_q_weights(
        input,
        freqs_cis,
        positions,
        payload,
        scale,
        head_weights,
        weights,
        float(weight_scale),
    )
    return payload, scale, weights
