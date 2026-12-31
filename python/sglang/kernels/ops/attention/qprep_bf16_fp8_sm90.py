"""JIT-compiled SM90 (Hopper) kernel for the Q8KV8 born-fp8 q-prep.

Fuses the per-head absorbed-q bmm (q_nope [T, H, K] bf16 x w_kc [H, K, N]
bf16, fp32 accumulate), the nope/rope concat, and the bf16 -> fp8_e4m3 cast
into one hand-written WGMMA kernel.  CUDA replacement for the Triton
``absorbed_bmm_concat_cast_q_fp8`` (attention/mla_qk_prep.py) with the
identical fp32 -> bf16 -> fp8 epilogue rounding chain; the rope half is
bit-exact vs ``concat_and_cast_q_fp8_pad``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def _jit_qprep_bf16_fp8_module() -> Module:
    if not current_arch().is_sm(9, 0):
        raise RuntimeError("qprep_bf16_fp8_sm90 requires an SM90 (Hopper) GPU")
    return load_jit(
        "qprep_bf16_fp8_sm90",
        cuda_files=["qprep_bf16_fp8_sm90/entry.cuh"],
        cuda_wrappers=[("dispatch", "qprep_bf16_fp8_dispatch")],
        # Same minimal flag set as the sparse_mla_q8kv8_prefill_sm90 JIT
        # build (per-flag ablation there showed the rest are no-ops).
        extra_cuda_cflags=[
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "--use_fast_math",
        ],
        extra_dependencies=["cutlass"],
    )


@debug_kernel_api
def q8kv8_qprep_fwd(
    q_fp8_pad: torch.Tensor,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    q_rope: torch.Tensor,
    num_heads: int,
) -> None:
    """Fused absorbed-q bmm + nope/rope concat + bf16->fp8 cast ("born fp8" q).

    Mirrors the contract of ``absorbed_bmm_concat_cast_q_fp8``:

    * ``q_fp8_pad``: [>=num_tokens, >=num_heads, 576] fp8_e4m3 destination;
      only ``[:num_tokens, :num_heads, :]`` is written.
    * ``q_nope``: [num_tokens, num_heads, K] bf16 pre-absorb q (strided views OK).
    * ``w_kc``: [num_heads, K, 512] bf16 absorbed weight with K contiguous
      (``stride(1) == 1``, the production N-major layout).
    * ``q_rope``: [num_tokens, num_heads, 64] bf16 post-rope q (strided views OK).

    K (``qk_nope_head_dim``) must be 128 or 192.  Extra restrictions vs the
    Triton kernel (all satisfied by the production layouts and validated in C++):
    16-byte aligned ``q_nope`` / ``w_kc`` base pointers, ``q_nope`` / ``w_kc``
    non-contiguous strides divisible by 8 elements, and 2-byte aligned
    ``q_fp8_pad`` base pointer and row/head strides.
    """
    _jit_qprep_bf16_fp8_module().dispatch(
        q_nope,
        w_kc,
        q_rope,
        q_fp8_pad,
        num_heads,
    )
