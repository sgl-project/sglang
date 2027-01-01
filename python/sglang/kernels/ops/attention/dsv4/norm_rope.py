from typing import Optional, Tuple, Union

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_cpu, is_hip, is_xpu

from .kv_layout import KVLayout
from .utils import make_name

_is_hip = is_hip()
_is_xpu = is_xpu()
_is_cpu = is_cpu()

if _is_xpu:
    from sgl_kernel import fused_k_norm_rope_flashmla as fused_k_norm_rope_flashmla_xpu
    from sgl_kernel import fused_q_norm_rope as fused_q_norm_rope_xpu


@cache_once
def _jit_fused_rope_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("fused_rope"),
        *args,
        cuda_files=["deepseek_v4/rope.cuh"],
        cuda_wrappers=[("forward", f"FusedQKRopeKernel<{args}>::forward")],
    )


@cache_once
def _jit_fused_norm_rope_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
):
    args = make_cpp_args(dtype, head_dim, rope_dim, is_arch_support_pdl())
    return load_jit(
        make_name("fused_norm_rope"),
        *args,
        cuda_files=["deepseek_v4/fused_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedNormRopeKernel<{args}>::forward"),
        ],
    )


@cache_once
def _jit_main_q_norm_rope_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    apply_norm: bool,
    out_fp8: bool,
):
    """Main MLA path Q kernel: rmsnorm-self + RoPE, warp per (token, head)."""
    args = make_cpp_args(
        dtype, head_dim, rope_dim, apply_norm, is_arch_support_pdl(), out_fp8
    )
    return load_jit(
        make_name("main_q_norm_rope"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedQNormRopeKernel<{args}>::forward"),
        ],
    )


@cache_once
def _jit_main_k_norm_rope_flashmla_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    layout: KVLayout,
):
    """Main MLA path K kernel: rmsnorm + RoPE + write to FlashMLA paged cache."""
    args = make_cpp_args(
        dtype, head_dim, rope_dim, page_size, layout.cpp_name, is_arch_support_pdl()
    )
    return load_jit(
        make_name("main_k_norm_rope_flashmla"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedKNormRopeFlashMLAKernel<{args}>::forward"),
        ],
    )


@cache_once
def _jit_main_k_norm_rope_q_flashmla_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    layout: KVLayout,
):
    """ROCm only: the K kernel above with the in-place query rope in the same launch."""
    args = make_cpp_args(
        dtype, head_dim, rope_dim, page_size, layout.cpp_name, is_arch_support_pdl()
    )
    return load_jit(
        make_name("main_k_norm_rope_q_flashmla"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward_with_q", f"FusedKNormRopeFlashMLAKernel<{args}>::forward_with_q"),
        ],
    )


@cache_once
def _jit_main_k_norm_rope_qnorm_flashmla_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    layout: KVLayout,
):
    """ROCm only: the K kernel with the q_lora RMSNorm + fp8 quantization in extra blocks."""
    args = make_cpp_args(
        dtype, head_dim, rope_dim, page_size, layout.cpp_name, is_arch_support_pdl()
    )
    return load_jit(
        make_name("main_k_norm_rope_qnorm_flashmla"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            (
                "forward_with_q_norm",
                f"FusedKNormRopeFlashMLAKernel<{args}>::forward_with_q_norm",
            )
        ],
    )


@cache_once
def _jit_main_q_indexer_rope_hadamard_quant_module(dtype: torch.dtype):
    """C4 indexer Q kernel: RoPE + 128-pt Hadamard + fp8 act-quant"""
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        make_name("main_q_indexer_rope_hadamard_quant"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedQIndexerRopeHadamardQuantKernel<{args}>::forward"),
        ],
    )


@cache_once
def _jit_main_q_indexer_rope_hadamard_fp4_quant_module(dtype: torch.dtype):
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        make_name("main_q_indexer_rope_hadamard_fp4_quant"),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedQIndexerRopeHadamardFp4QuantKernel<{args}>::forward"),
        ],
    )


def fused_rope_inplace(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    inverse: bool = False,
) -> None:
    """Apply rotary embeddings to both Q and K in a single fused CUDA kernel.

    Args:
        q: [batch_size, num_q_heads, rope_dim] bfloat16
        k: [batch_size, num_k_heads, rope_dim] bfloat16 or None
        freqs_cis: [max_seq_len, rope_dim // 2] complex64 (full table)
        positions: [batch_size] int32 or int64, indices into freqs_cis
        inverse: if True, apply inverse rotation (conjugate freqs)
    """
    if _is_hip or _is_xpu:
        from sglang.kernels.ops.attention.dsv4.rope import (
            apply_rotary_emb_triton,
        )

        apply_rotary_emb_triton(q, freqs_cis, positions=positions, inverse=inverse)
        if k is not None:
            apply_rotary_emb_triton(k, freqs_cis, positions=positions, inverse=inverse)
        return

    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    if _is_cpu:
        torch.ops.sgl_kernel.apply_rotary_emb_cpu(q, k, freqs_real, positions, inverse)
        return
    module = _jit_fused_rope_module()
    module.forward(q, k, freqs_real, positions, inverse)


def fused_norm_rope_inplace(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freq_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    freq_cis = torch.view_as_real(freq_cis).flatten(-2)
    module = _jit_fused_norm_rope_module(kv.dtype, kv.shape[-1], freq_cis.shape[-1])
    module.forward(kv, weight, positions, freq_cis, eps)


def fused_q_norm_rope(
    q_input: torch.Tensor,
    q_output: torch.Tensor,
    eps: Optional[float],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    # An FP8 output keeps the BF16 kernel's rounding before the FP8 conversion.
    # On CUDA the kernel does both at the store; elsewhere it writes a BF16
    # temporary (separate from q_input: callers may reuse the input) and copies.
    out_fp8 = q_output.dtype == torch.float8_e4m3fn
    fp8_output = None
    if out_fp8:
        assert q_input.dtype == torch.bfloat16
        assert q_output.shape == q_input.shape
        assert q_output.device == q_input.device
        if _is_hip or _is_xpu:
            fp8_output = q_output
            q_output = torch.empty_like(q_input)
            out_fp8 = False
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    head_dim = q_input.shape[-1]
    rope_dim = freqs_real.shape[-1]
    if _is_xpu:
        assert eps is not None
        fused_q_norm_rope_xpu(q_input, q_output, freqs_real, positions, eps)
    else:
        module = _jit_main_q_norm_rope_module(
            q_input.dtype, head_dim, rope_dim, eps is not None, out_fp8
        )
        module.forward(q_input, q_output, freqs_real, positions, eps or 0.0)
    if fp8_output is not None:
        fp8_output.copy_(q_output)


def fused_q_indexer_rope_hadamard_quant(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    q_fp8 = torch.empty(q_input.shape, dtype=torch.float8_e4m3fn, device=q_input.device)
    weights_out = torch.empty(
        (*q_input.shape[:-1], 1), dtype=torch.float32, device=q_input.device
    )
    if _is_hip:
        torch.ops.sgl_kernel.dsv4_fused_q_indexer_rope_hadamard_quant(
            q_input,
            q_fp8,
            weight,
            weights_out,
            float(weight_scale),
            freqs_real,
            positions,
        )
    elif _is_xpu:
        from sgl_kernel import fused_q_indexer_rope_hadamard_quant

        fused_q_indexer_rope_hadamard_quant(
            q_input,
            q_fp8,
            weight,
            weights_out,
            float(weight_scale),
            freqs_real,
            positions,
        )
    else:
        module = _jit_main_q_indexer_rope_hadamard_quant_module(q_input.dtype)
        module.forward(
            q_input,
            q_fp8,
            weight,
            weights_out,
            float(weight_scale),
            freqs_real,
            positions,
        )
    return q_fp8, weights_out


def fused_q_indexer_rope_hadamard_fp4_quant(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    if _is_hip:
        raise RuntimeError("DeepSeek V4 FP4 indexer requires the CUDA fused Q path.")
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    q_fp4 = torch.empty(
        (*q_input.shape[:-1], q_input.shape[-1] // 2),
        dtype=torch.int8,
        device=q_input.device,
    )
    q_sf = torch.empty(q_input.shape[:-1], dtype=torch.int32, device=q_input.device)
    weights_out = torch.empty(
        (*q_input.shape[:-1], 1), dtype=torch.float32, device=q_input.device
    )
    module = _jit_main_q_indexer_rope_hadamard_fp4_quant_module(q_input.dtype)
    module.forward(
        q_input,
        q_fp4,
        q_sf,
        weight,
        weights_out,
        float(weight_scale),
        freqs_real,
        positions,
    )
    return (q_fp4, q_sf), weights_out


def fused_k_norm_rope_flashmla(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout: Union[KVLayout, str] = KVLayout.V4,
    q: Optional[torch.Tensor] = None,
) -> None:
    """RMSNorm + RoPE ``kv`` and write it into the ``layout`` paged FlashMLA
    cache at ``out_loc``."""
    layout = KVLayout.parse(layout)
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    head_dim = kv.shape[-1]
    rope_dim = freqs_real.shape[-1]
    if _is_xpu:
        assert layout is KVLayout.V4, "the V4.1 KV layouts are CUDA (sm100) only"
        assert q is None, "the XPU K kernel does not rope q"
        fused_k_norm_rope_flashmla_xpu(
            kv, kv_weight, freqs_real, positions, out_loc, kvcache, eps, page_size
        )
    elif q is not None:
        assert _is_hip, "only the ROCm K launch ropes q"
        module = _jit_main_k_norm_rope_q_flashmla_module(
            kv.dtype, head_dim, rope_dim, page_size, layout
        )
        module.forward_with_q(
            kv, kv_weight, freqs_real, positions, out_loc, kvcache, eps, q
        )
    else:
        module = _jit_main_k_norm_rope_flashmla_module(
            kv.dtype, head_dim, rope_dim, page_size, layout
        )
        module.forward(kv, kv_weight, freqs_real, positions, out_loc, kvcache, eps)


def fused_k_norm_rope_flashmla_q_norm(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout: Union[KVLayout, str],
    q_lora: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fused_k_norm_rope_flashmla plus, in the same launch (ROCm), q_lora's RMSNorm as
    (bf16 norm, fp8 e4m3 codes, ue8m0 exponents per 32): rmsnorm_fake_quant_fp8 with
    emit_fp8 up to the order of the sum of squares."""
    assert _is_hip, "only the ROCm K launch normalizes q_lora"
    layout = KVLayout.parse(layout)
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    m, k = q_lora.shape
    q_norm = torch.empty((m, k), dtype=q_lora.dtype, device=q_lora.device)
    q_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=q_lora.device)
    q_scale = torch.empty((m, k // 32), dtype=torch.uint8, device=q_lora.device)
    if m == 0:
        return q_norm, q_fp8, q_scale
    module = _jit_main_k_norm_rope_qnorm_flashmla_module(
        kv.dtype, kv.shape[-1], freqs_real.shape[-1], page_size, layout
    )
    module.forward_with_q_norm(
        kv,
        kv_weight,
        freqs_real,
        positions,
        out_loc,
        kvcache,
        eps,
        q_lora,
        q_weight,
        q_norm,
        q_fp8.view(torch.uint8),
        q_scale,
        q_eps,
    )
    return q_norm, q_fp8, q_scale
