"""GLM LoopLM decode prep for the split-K sparse decode at 16 / 8 heads per rank: MRoPE on
the query's and the key's RoPE parts, the rotated query RoPE part written in bf16, and the
latent KV row stored as e4m3, in one launch.

Kernel source: ``kernels/jit/csrc/attention/glm_loop_decode_prep.cuh``. The rotation is
the Triton MRoPE's bit for bit; the cast is the pool's cast on write.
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
from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(use_pdl: bool) -> Module:
    args = make_cpp_args(use_pdl)
    return load_jit(
        "glm_loop_decode_prep",
        *args,
        cuda_files=["attention/glm_loop_decode_prep.cuh"],
        cuda_wrappers=[("run", f"GlmLoopDecodePrep<{args}>::run")],
    )


def glm_loop_decode_prep(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q_rope: torch.Tensor,
    q_out: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    skip_loc: int = -1,
) -> None:
    """Rotate ``q_rope`` [B, H, 64] into ``q_out`` [B, H, 64] (bf16, any head and token
    strides) and store ``[k_nope | rotate(k_rope)]`` as e4m3 into ``kv_buffer`` [slots,
    >= 576] at ``loc`` [B], skipping rows at ``skip_loc``. ``rotary_emb`` is the layer's
    MRoPE (adjacent pairs) and ``positions`` its [3, B] int32 or int64 positions."""
    rotary_emb._match_cos_sin_cache_dtype(q_rope)
    buf = kv_buffer.view(kv_buffer.shape[0], -1)
    _module(is_arch_support_pdl()).run(
        buf if buf.dtype == torch.uint8 else buf.view(torch.uint8),
        loc,
        k_nope.reshape(k_nope.shape[0], -1),
        k_rope.reshape(k_rope.shape[0], -1),
        q_rope,
        q_out,
        rotary_emb.cos_sin_cache,
        positions,
        _mrope_axis_bits(rotary_emb),
        skip_loc,
    )
