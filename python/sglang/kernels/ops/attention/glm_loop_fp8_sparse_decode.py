"""Fused FP8 sparse MLA decode for GLM LoopLM: the CUDA implementation of the
``glm_loop_sparse_decode.sparse_mla_decode`` contract for an fp8 e4m3 KV cache.

Coverage: SM100 / SM103 / SM107 with a JIT toolchain of CUDA 13.0 or newer (CUDA 13.2+
converts the KV bytes with cvt.rn.bf16x2.e4m3x2, older toolchains through f16x2); KV fp8 e4m3 at unit scale, 576 bytes per key (V = the
first 512 dims); a 512 + 64 dim bf16 query; local heads a multiple of 8; Top-K counts of
each bank a multiple of 16 (the largest cluster splits it evenly). One launch, no
workspace.
The Triton split-K + reduce serves every other case (bf16 KV, other GPUs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import jit_cuda_version

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_D_LATENT = 512


# TODO(yz-wqf): add fused kernels for a bf16 KV cache, which runs the Triton split-K today.
def fp8_sparse_decode_supported(*, kv_dtype: torch.dtype, num_heads: int) -> bool:
    return (
        kv_dtype == torch.float8_e4m3fn
        and num_heads % 8 == 0
        and _toolchain_supported()
    )


@cache_once
def _toolchain_supported() -> bool:
    # CUDA 13.2+ (PTX ISA 9.2) has cvt.rn.bf16x2.e4m3x2; older toolchains widen through f16x2.
    arch = current_arch()
    return (
        arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(10, 7)
    ) and jit_cuda_version() >= (13, 0)


@cache_once
def _jit_fp8_sparse_decode_module(heads_per_group: int, cluster: int) -> Module:
    if not _toolchain_supported():
        raise RuntimeError(
            "glm_loop_fp8_sparse_decode needs SM100 / SM103 / SM107 and a CUDA 13.0+ JIT toolchain"
        )
    if heads_per_group not in (8, 16) or cluster not in (4, 8, 16):
        raise RuntimeError(
            f"heads per group must be 8 or 16 and cluster size 4, 8 or 16, got "
            f"{heads_per_group} and {cluster}"
        )
    args = make_cpp_args(heads_per_group, cluster)
    return load_jit(
        "glm_loop_fp8_sparse_decode",
        *args,
        cuda_files=["attention/glm_loop_fp8_sparse_decode.cuh"],
        cuda_wrappers=[("run", f"GlmLoopFp8SparseDecode<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _clusters_per_wave(cluster: int) -> int:
    from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

    # One CTA per SM: either kernel's shared memory exceeds half an SM.
    return get_max_active_clusters(cluster_size=cluster, occupancy=1)


# Relative GPU time of one full wave per (heads per group, cluster size): fewer CTAs per
# cluster read more key tiles each but fit more clusters in a wave. Measured on B300 over
# a 106-call decode forward at 128k context; re-measure when the kernel changes.
_WAVE_COST = {
    (8, 16): 1.0,
    (16, 16): 1.25,
    (8, 8): 1.5,
    (16, 8): 1.8,
    (8, 4): 2.55,
    (16, 4): 3.05,
}


def _launch_config(*, rows: int, num_heads: int) -> tuple[int, int]:
    """The (heads per group, cluster size) with the least waves x wave cost."""

    def cost(config):
        heads_per_group, cluster = config
        clusters = rows * num_heads // heads_per_group
        waves = -(-clusters // _clusters_per_wave(cluster))
        return waves * _WAVE_COST[config]

    return min((c for c in _WAVE_COST if num_heads % c[0] == 0), key=cost)


def _kv_rows(kv: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    # [slots, 1, 576] -> [slots, 576] as a view; the kernel takes the slot stride, so a
    # strided pool is read in place.
    if kv is None or kv.dim() == 2:
        return kv
    return kv.select(1, 0)


def sparse_mla_decode_fp8(
    *,
    q: torch.Tensor,
    q_rope: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    valid_rows: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, num_heads, 512]`` bf16: one softmax over bank A (and bank B).

    ``q`` is ``[rows, >= num_heads, >= 512]`` bf16 and ``q_rope`` ``[rows, >= num_heads, 64]``
    bf16, the first ``num_heads`` heads read in place; ``kv_*`` ``[slots, (1,) 576]`` fp8
    e4m3; ``idx_*`` ``[rows, topk_*]`` int32 slots, -1 masked; ``valid_rows`` an optional
    ``[rows]`` bool, rows that are False write zeros.
    """
    rows = q.shape[0]
    if out is None:
        out = torch.empty(
            (rows, num_heads, _D_LATENT), dtype=torch.bfloat16, device=q.device
        )
    module = _jit_fp8_sparse_decode_module(
        *_launch_config(rows=rows, num_heads=num_heads)
    )
    module.run(
        q[:, :num_heads, :_D_LATENT],
        q_rope[:, :num_heads],
        _kv_rows(kv_a),
        idx_a,
        _kv_rows(kv_b),
        idx_b,
        None if valid_rows is None else valid_rows.view(torch.uint8),
        out,
        sm_scale,
    )
    return out
