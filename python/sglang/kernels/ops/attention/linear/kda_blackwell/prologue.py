# SPDX-License-Identifier: Apache-2.0
# Fused Triton prologue for the KDA Blackwell pipeline.
#
# In ONE pass per (chunk, head) it computes the per-chunk cumsum g_cu and the five
# pre-scaled key/query tensors the cutedsl kernels consume, replacing ~30 separate
# PyTorch elementwise ops + copies:
#
#   g_cu      = cumsum_within_chunk(g)            [T, Hv, K]  (fp32, for kernel_h decay)
#   g_last[d] = g_cu at the chunk's last token    (= total sum over the chunk)
#   kL  = k * exp(g_cu - g_last)    (kkt KKT-left)
#   kR  = k * exp(g_last - g_cu)    (kkt KKT-right == kernel_h kg == kernel_o Aqk-K)
#   kgw = k * exp(g_cu)             (kkt W operand)
#   qg  = scale * q * exp(g_cu)             (kernel_o Q@H)
#   qg2 = scale * q * exp(g_cu - g_last)    (kernel_o Aqk-Q)
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@cache_once
def _jit_kda_blackwell_prologue_module():
    args = make_cpp_args(is_arch_support_pdl())
    kernel = f"KdaBlackwellPrologueKernel<{args}>"
    return load_jit(
        "kda_blackwell_prologue",
        *args,
        cuda_files=["attention/kda_blackwell_prologue.cuh"],
        cuda_wrappers=[
            ("run_prologue", f"{kernel}::run_prologue"),
            ("run_pack_m_inj", f"{kernel}::run_pack_m_inj"),
        ],
    )


@triton.jit
def _kda_prologue_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    kL_ptr,
    kR_ptr,
    kgw_ptr,
    qg_ptr,
    qg2_ptr,
    gcu_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    scale,
    Hv: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)

    seq_id = tl.load(chunk_indices_ptr + chunk * 2 + 0)
    chunk_id = tl.load(chunk_indices_ptr + chunk * 2 + 1)
    bos = tl.load(cu_seqlens_ptr + seq_id)
    eos = tl.load(cu_seqlens_ptr + seq_id + 1)
    off_t = bos + chunk_id * BT

    row = off_t + tl.arange(0, BT)
    col = tl.arange(0, K)
    mask_row = row < eos
    offs = row[:, None] * (Hv * K) + head * K + col[None, :]
    mask = mask_row[:, None]

    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    g_cu = tl.cumsum(g, axis=0)  # [BT, K]
    g_last = tl.sum(g, axis=0)  # [K]  (OOB rows contributed 0)
    gml = g_cu - g_last[None, :]  # g_cu - g_last  (>= 0, since g_cu>=g_last)
    e_gcu = tl.exp(g_cu)  # <= 1
    e_gml = tl.exp(gml)  # >= 1 (kL side; huge entries get masked)
    e_lmg = tl.exp(-gml)  # <= 1 (bounded: kR / kg)

    tl.store(gcu_ptr + offs, g_cu, mask=mask)
    tl.store(kL_ptr + offs, (k * e_gml).to(kL_ptr.dtype.element_ty), mask=mask)
    tl.store(kR_ptr + offs, (k * e_lmg).to(kR_ptr.dtype.element_ty), mask=mask)
    tl.store(kgw_ptr + offs, (k * e_gcu).to(kgw_ptr.dtype.element_ty), mask=mask)
    tl.store(qg_ptr + offs, (scale * q * e_gcu).to(qg_ptr.dtype.element_ty), mask=mask)
    tl.store(
        qg2_ptr + offs, (scale * q * e_gml).to(qg2_ptr.dtype.element_ty), mask=mask
    )


def kda_prologue(q, k, g_act, scale, cu_seqlens, chunk_indices, num_chunks):
    """q/k/g_act: [T, Hv, K]. Returns (kL, kR, kgw, qg, qg2) bf16 + g_cu fp32."""
    T, Hv, K = q.shape
    kL = torch.empty_like(q, dtype=torch.bfloat16)
    kR = torch.empty_like(q, dtype=torch.bfloat16)
    kgw = torch.empty_like(q, dtype=torch.bfloat16)
    qg = torch.empty_like(q, dtype=torch.bfloat16)
    qg2 = torch.empty_like(q, dtype=torch.bfloat16)
    g_cu = torch.empty_like(q, dtype=torch.float32)
    grid = (num_chunks, Hv)
    _kda_prologue_kernel[grid](
        q,
        k,
        g_act,
        kL,
        kR,
        kgw,
        qg,
        qg2,
        g_cu,
        cu_seqlens,
        chunk_indices,
        scale,
        Hv=Hv,
        K=K,
        BT=64,
        num_warps=8,
    )
    return kL, kR, kgw, qg, qg2, g_cu


def kda_prologue_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    num_chunks: int,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    out_kR: torch.Tensor | None = None,
    out_kgw: torch.Tensor | None = None,
    out_qg: torch.Tensor | None = None,
    out_gcu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Blackwell CUDA JIT KDA prefill prologue.

    Fuses optional gate activation ``-exp(A_log) * softplus(g + dt_bias)``,
    per-chunk cumsum ``g_cu``, and the three bounded pre-scaled outputs
    ``(kR, kgw, qg)`` into a single launch, omitting the unused ``kL``/``qg2``
    tensors and reusing caller-supplied workspace buffers when provided.
    """
    T, Hv, K = q.shape
    kR = (
        torch.empty((T, Hv, K), dtype=torch.bfloat16, device=q.device)
        if out_kR is None
        else out_kR
    )
    kgw = (
        torch.empty((T, Hv, K), dtype=torch.bfloat16, device=q.device)
        if out_kgw is None
        else out_kgw
    )
    qg = (
        torch.empty((T, Hv, K), dtype=torch.bfloat16, device=q.device)
        if out_qg is None
        else out_qg
    )
    g_cu = (
        torch.empty((T, Hv, K), dtype=torch.float32, device=q.device)
        if out_gcu is None
        else out_gcu
    )

    can_use_jit = (
        K == 128
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and g.dtype in (torch.float32, torch.bfloat16)
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and g.stride(-1) == 1
        and (q.stride(0) % 4 == 0 and q.stride(1) % 4 == 0)
        and (k.stride(0) % 4 == 0 and k.stride(1) % 4 == 0)
        and (g.stride(0) % 4 == 0 and g.stride(1) % 4 == 0)
        and (A_log is None or A_log.dtype in (torch.float32, torch.bfloat16))
        and (dt_bias is None or dt_bias.dtype in (torch.float32, torch.bfloat16))
        and cu_seqlens.dtype in (torch.int32, torch.int64)
        and chunk_indices.dtype == torch.int32
    )
    if can_use_jit:
        a_log_arg = A_log.contiguous() if A_log is not None else None
        dt_bias_arg = (
            dt_bias.contiguous()
            if (A_log is not None and dt_bias is not None)
            else None
        )
        _jit_kda_blackwell_prologue_module().run_prologue(
            q,
            k,
            g,
            a_log_arg,
            dt_bias_arg,
            kR,
            kgw,
            qg,
            g_cu,
            cu_seqlens.contiguous(),
            chunk_indices.contiguous(),
            float(scale),
            int(num_chunks),
        )
        return kR, kgw, qg, g_cu

    # Fallback path for unsupported head_dim / dtypes.
    if A_log is not None:
        x = g.float()
        if dt_bias is not None:
            x = x + dt_bias.float().view(1, Hv, K)
        g_act = -torch.exp(A_log.float()).view(1, Hv, 1) * F.softplus(x)
    else:
        g_act = g.float()
    _, kR_fb, kgw_fb, qg_fb, _, gcu_fb = kda_prologue(
        q, k, g_act, float(scale), cu_seqlens, chunk_indices, num_chunks
    )
    if out_kR is not None:
        kR.copy_(kR_fb)
        kgw.copy_(kgw_fb)
        qg.copy_(qg_fb)
        g_cu.copy_(gcu_fb)
        return kR, kgw, qg, g_cu
    return kR_fb, kgw_fb, qg_fb, gcu_fb


def kda_pack_m_inj(
    m_kk: torch.Tensor,
    m_qk: torch.Tensor,
    kL_inj: torch.Tensor,
    qg2_inj: torch.Tensor,
) -> None:
    """Cast ``m_kk`` and ``m_qk`` ([T, Hv, 64]) to bf16 and pack into ``[:, :, :64]``
    of ``kL_inj`` and ``qg2_inj`` ([T, Hv, 128]) in one kernel launch."""
    if (
        m_kk.is_cuda
        and m_kk.is_contiguous()
        and m_qk.is_contiguous()
        and kL_inj.is_contiguous()
        and qg2_inj.is_contiguous()
        and m_kk.dtype == m_qk.dtype
        and m_kk.dtype in (torch.float32, torch.bfloat16)
        and kL_inj.dtype == torch.bfloat16
        and qg2_inj.dtype == torch.bfloat16
        and m_kk.shape[-1] == 64
        and kL_inj.shape[-1] == 128
    ):
        _jit_kda_blackwell_prologue_module().run_pack_m_inj(m_kk, m_qk, kL_inj, qg2_inj)
        return
    kL_inj[:, :, :64] = m_kk.to(torch.bfloat16)
    qg2_inj[:, :, :64] = m_qk.to(torch.bfloat16)
