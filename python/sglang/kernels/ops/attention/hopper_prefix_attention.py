"""Gated attention from up to 64 suffix tokens to a dense prefix KV cache plus the suffix (Hopper, BF16).

One launch covers QK norm, partial RoPE, attention and the sigmoid head gate
(csrc/attention/hopper_prefix_attention.cuh). The kernel reads the prefix length
from the device, so a captured graph serves every length.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.occupancy import (
    NoSchedulableClustersError,
    get_max_active_clusters,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 64
HEAD_DIM = 256
ROTARY_DIM = 64
_STAGES = 3


@cache_once
def _cluster_size(heads: int) -> int | None:
    # Most CTAs per query head such that all heads run at once, one CTA per SM.
    cuda = current_arch().cuda
    if cuda is None or cuda.major != 9:
        return None
    for size in range(8, 1, -1):
        try:
            if get_max_active_clusters(size, 1) >= heads:
                return size
        except NoSchedulableClustersError:
            continue
    return None


@cache_once
def _jit_module(heads: int, kv_heads: int, cluster: int) -> Module:
    pdl = is_arch_support_pdl()
    args = make_cpp_args(heads, kv_heads, cluster, _STAGES, pdl)
    return load_jit(
        "hopper_prefix_attention",
        *(str(int(a)) for a in (heads, kv_heads, cluster, _STAGES, pdl)),
        cuda_files=["attention/hopper_prefix_attention.cuh"],
        cuda_wrappers=[("run", f"HopperPrefixAttention<{args}>::run")],
        cuda_arch_policy="specific",
    )


@cache_once
def can_use_hopper_prefix_attention(
    heads: int, kv_heads: int, head_dim: int, rotary: int
) -> bool:
    return (
        head_dim == HEAD_DIM
        and heads % kv_heads == 0
        and rotary == ROTARY_DIM
        and _cluster_size(heads) is not None
    )


@cache_once
def build_hopper_prefix_attention(heads: int, kv_heads: int) -> Module:
    return _jit_module(heads, kv_heads, _cluster_size(heads))


def hopper_prefix_attention(
    qkv: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    prefix_len: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_gain: torch.Tensor,
    k_gain: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Gated attention of q to the prefix and suffix keys as ``[M, heads * D]`` BF16.

    ``qkv`` is the raw projection ``[M, 2 * (heads + kv_heads) * D]``: q and gate per
    head, then k, then v. The prefix caches are ``[kv_heads, capacity, D]`` and hold
    normalized, rotated keys in their first ``prefix_len`` (int32 ``[1]``) slots.
    ``cos`` and ``sin`` are ``[M, 32]``, the QK-norm gains ``[D]``, all FP32.
    """
    kv_heads = prefix_k.shape[0]
    heads = qkv.shape[1] // (2 * HEAD_DIM) - kv_heads
    out = qkv.new_empty((qkv.shape[0], heads * HEAD_DIM))
    module = build_hopper_prefix_attention(heads, kv_heads)
    module.run(qkv, prefix_k, prefix_v, prefix_len, cos, sin, q_gain, k_gain, out, eps)
    return out
