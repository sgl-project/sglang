# SPDX-License-Identifier: Apache-2.0
"""One-pass FlowUniPC scheduler step: convert + corrector + predictor in one kernel.

``FlowUniPCMultistepScheduler.step`` (Wan and other flow-matching pipelines)
launches ~100 CUDA kernels per denoising step at Wan-480p latent shape: a
scalar coefficient chain (``log``, ``expm1``, ``pow``, ``stack``, Cramer 2x2)
plus ~25 latent-sized elementwise aten kernels. Every scalar is a function of
``(sigmas, step_index, solver_type)`` only, so it is precomputed once per
schedule in :func:`build_flow_unipc_coefficients` with the same eager fp32
torch ops vectorized over the schedule, and the latent update is replayed by
one Triton pass.

The eager update runs in bf16: a 0-dim fp32 scalar tensor multiplied by (or
added to) a bf16 latent is a wrapped number, so torch casts the scalar to bf16
first, and each elementwise op rounds its fp32 opmath result back to bf16
(RNE, ``cvt.rn.bf16.f32`` which canonicalizes NaN to ``0x7fff``). The kernel
reproduces every rounding boundary in the eager op order with
``_round_bf16_f32``. One exception: the 2x2 Cramer corrector weights stay fp32
because the eager ``einsum`` promotes fp32 x bf16 to fp32, and only the final
``.to(dtype)`` rounds the corrected sample to bf16.

Callers verify the first call per signature with ``BitExactFusionGate`` and
keep the untouched eager chain as the fallback.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import div_rn_f32, mul_rn_f32

_BLOCK = 2048
_MAX_NUMEL = 128 * 1024 * 1024
_SUPPORTED_DTYPES = (torch.bfloat16,)
_SOLVER_TYPES = ("bh1", "bh2")

# Coefficient-table column layout for build_flow_unipc_coefficients.
#
#  0  sigma[k]                                 (convert: sample - sigma * model_output)
#  1  corrector   sigma_t / sigma_s0           (h = lambda_t - lambda_s0 at sigma[k], sigma[k-1])
#  2  corrector   alpha_t * h_phi_1(h)
#  3  corrector   alpha_t * B_h(h)
#  4  corrector   rk = (lambda[k-2] - lambda[k-1]) / h      (order 2 only)
#  5  corrector   rhos_c[0]                                 (order 2 only, fp32)
#  6  corrector   rhos_c[1]                                 (order 2 only, wrapped to bf16)
#  7  predictor   sigma_t / sigma_s0           (h = lambda_t - lambda_s0 at sigma[k+1], sigma[k])
#  8  predictor   alpha_t * h_phi_1(h)
#  9  predictor   alpha_t * B_h(h)
# 10  predictor   rk = (lambda[k-1] - lambda[k]) / h        (order 2 only)
_COEF_STRIDE = 12
_COEF_SIGMA = 0
_COEF_CORR_RC_S = 1
_COEF_CORR_AC_H = 2
_COEF_CORR_A_BH = 3
_COEF_CORR_RK = 4
_COEF_CORR_RHO0 = 5
_COEF_CORR_RHO1 = 6
_COEF_PRED_RC_S = 7
_COEF_PRED_AC_H = 8
_COEF_PRED_A_BH = 9
_COEF_PRED_RK = 10


def build_flow_unipc_coefficients(
    sigmas: torch.Tensor,
    *,
    solver_type: str,
    num_steps: int,
) -> torch.Tensor:
    """Precompute the per-step fp32 scalars of ``FlowUniPCMultistepScheduler``.

    Returns a contiguous fp32 tensor of shape ``(num_steps, 12)`` on
    ``sigmas.device`` computed with the same eager fp32 torch ops as the
    scheduler's scalar chain, vectorized over the schedule. Only the
    ``predict_x0=True`` flow-prediction formulation is covered (``hh = -h``).
    """
    if solver_type not in _SOLVER_TYPES:
        raise ValueError(
            f"unsupported solver_type for flow_unipc_step: {solver_type!r}"
        )
    if (
        not isinstance(sigmas, torch.Tensor)
        or sigmas.dim() != 1
        or sigmas.dtype is not torch.float32
        or num_steps <= 0
        or sigmas.numel() != num_steps + 1
    ):
        raise ValueError(
            "sigmas must be a 1-D fp32 tensor with num_steps + 1 entries, got "
            f"shape={tuple(sigmas.shape)}, dtype={getattr(sigmas, 'dtype', None)}"
        )
    # Same ops as the eager scalar chain (see multistep_uni_{p,c}_bh_update).
    sig = sigmas
    alpha = 1 - sig
    lam = torch.log(alpha) - torch.log(sig)
    s = sig[:num_steps]
    s1 = sig[1 : num_steps + 1]
    a_k = alpha[:num_steps]
    a_k1 = alpha[1 : num_steps + 1]
    lam_k = lam[:num_steps]
    lam_k1 = lam[1 : num_steps + 1]

    table = torch.zeros(num_steps, _COEF_STRIDE, dtype=torch.float32, device=sig.device)
    table[:, _COEF_SIGMA] = s

    # Predictor (multistep_uni_p_bh_update): h = lambda[k+1] - lambda[k].
    hp = lam_k1 - lam_k
    hhp = -hp
    hphi_p = torch.expm1(hhp)
    bhp = torch.expm1(hhp) if solver_type == "bh2" else hhp
    table[:, _COEF_PRED_RC_S] = s1 / s
    table[:, _COEF_PRED_AC_H] = a_k1 * hphi_p
    table[:, _COEF_PRED_A_BH] = a_k1 * bhp
    if num_steps > 1:
        table[1:, _COEF_PRED_RK] = (lam_k[:-1] - lam_k[1:]) / hp[1:]

        # Corrector (multistep_uni_c_bh_update): h = lambda[k] - lambda[k-1].
        hc = lam_k[1:] - lam_k[:-1]
        hhc = -hc
        hphi_c = torch.expm1(hhc)
        bhc = torch.expm1(hhc) if solver_type == "bh2" else hhc
        table[1:, _COEF_CORR_RC_S] = s[1:] / s[:-1]
        table[1:, _COEF_CORR_AC_H] = a_k[1:] * hphi_c
        table[1:, _COEF_CORR_A_BH] = a_k[1:] * bhc
        if num_steps > 2:
            hc2 = hc[1:]
            hhc2 = hhc[1:]
            hphi_c2 = hphi_c[1:]
            bhc2 = bhc[1:]
            rk_c = (lam_k[:-2] - lam_k[1:-1]) / hc2
            # compute_unipc_bh_coefficients(order=2) b series + Cramer 2x2.
            h_phi_k = hphi_c2 / hhc2 - 1
            b0 = h_phi_k * 1 / bhc2
            h_phi_k = h_phi_k / hhc2 - 0.5
            b1 = h_phi_k * 2 / bhc2
            det = 1 - rk_c
            rho0 = (b0 - b1) / det
            rho1 = (b1 - rk_c * b0) / det
            table[2:, _COEF_CORR_RK] = rk_c
            table[2:, _COEF_CORR_RHO0] = rho0
            table[2:, _COEF_CORR_RHO1] = rho1
    return table


@triton.jit
def _round_bf16_f32(value):
    """RNE-round fp32 to bf16 precision, matching torch's CUDA cast.

    ``cvt.rn.bf16.f32`` canonicalizes any NaN to bf16 ``0x7fff`` like the
    eager cast; bitwise integer rounding maps fp32 NaN ``0x7fffffff`` to zero.
    """
    bf = tl.inline_asm_elementwise(
        asm="cvt.rn.bf16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )
    return bf.to(tl.float32)


@triton.jit
def _add_rn_f32(x, y):
    return tl.inline_asm_elementwise(
        asm="add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sub_rn_f32(x, y):
    return tl.inline_asm_elementwise(
        asm="sub.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _flow_unipc_step_kernel(
    sample_ptr,
    model_ptr,
    last_ptr,
    mprev_ptr,
    mprev2_ptr,
    coef_ptr,
    out_prev_ptr,
    out_corr_ptr,
    out_m_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    HAS_CORRECTOR: tl.constexpr,
    CORR_ORDER: tl.constexpr,
    PRED_ORDER: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x_in = tl.load(sample_ptr + offs, mask=mask).to(tl.float32)
    mo = tl.load(model_ptr + offs, mask=mask).to(tl.float32)

    # convert_model_output: sample - sigma_t * model_output.
    sig_k = _round_bf16_f32(tl.load(coef_ptr + 0))
    m_conv = _round_bf16_f32(_sub_rn_f32(x_in, _round_bf16_f32(mul_rn_f32(mo, sig_k))))
    tl.store(out_m_ptr + offs, m_conv.to(tl.bfloat16), mask=mask)

    if HAS_CORRECTOR:
        last = tl.load(last_ptr + offs, mask=mask).to(tl.float32)
        mprev = tl.load(mprev_ptr + offs, mask=mask).to(tl.float32)
        c_rc_s = _round_bf16_f32(tl.load(coef_ptr + 1))
        c_ac_h = _round_bf16_f32(tl.load(coef_ptr + 2))
        c_a_bh_raw = tl.load(coef_ptr + 3)
        x_t = _round_bf16_f32(
            _sub_rn_f32(
                _round_bf16_f32(mul_rn_f32(last, c_rc_s)),
                _round_bf16_f32(mul_rn_f32(mprev, c_ac_h)),
            )
        )
        d1_t = _round_bf16_f32(_sub_rn_f32(m_conv, mprev))
        if CORR_ORDER == 2:
            mprev2 = tl.load(mprev2_ptr + offs, mask=mask).to(tl.float32)
            c_rk = _round_bf16_f32(tl.load(coef_ptr + 4))
            c_rho0 = tl.load(coef_ptr + 5)
            c_rho1 = _round_bf16_f32(tl.load(coef_ptr + 6))
            d1s = _round_bf16_f32(
                div_rn_f32(_round_bf16_f32(_sub_rn_f32(mprev2, mprev)), c_rk)
            )
            corr_res = mul_rn_f32(d1s, c_rho0)
            term = _round_bf16_f32(mul_rn_f32(d1_t, c_rho1))
            corr = _add_rn_f32(corr_res, term)
            corr = mul_rn_f32(corr, c_a_bh_raw)
            x_corr = _round_bf16_f32(_sub_rn_f32(x_t, corr))
        else:
            # order 1: corr_res = 0 (int), rhos_c[-1] = 0.5 (bf16 scalar)
            term = _round_bf16_f32(mul_rn_f32(d1_t, 0.5))
            corr = _round_bf16_f32(_add_rn_f32(term, 0.0))
            c_a_bh = _round_bf16_f32(c_a_bh_raw)
            x_corr = _round_bf16_f32(
                _sub_rn_f32(x_t, _round_bf16_f32(mul_rn_f32(corr, c_a_bh)))
            )
        tl.store(out_corr_ptr + offs, x_corr.to(tl.bfloat16), mask=mask)
        x_pred = x_corr
    else:
        x_pred = x_in

    # Predictor (multistep_uni_p_bh_update with sample = x_pred, m0 = m_conv).
    p_rc_s = _round_bf16_f32(tl.load(coef_ptr + 7))
    p_ac_h = _round_bf16_f32(tl.load(coef_ptr + 8))
    p_a_bh_raw = tl.load(coef_ptr + 9)
    x_t = _round_bf16_f32(
        _sub_rn_f32(
            _round_bf16_f32(mul_rn_f32(x_pred, p_rc_s)),
            _round_bf16_f32(mul_rn_f32(m_conv, p_ac_h)),
        )
    )
    if PRED_ORDER == 2:
        mprev_p = tl.load(mprev_ptr + offs, mask=mask).to(tl.float32)
        p_rk = _round_bf16_f32(tl.load(coef_ptr + 10))
        d1 = _round_bf16_f32(
            div_rn_f32(_round_bf16_f32(_sub_rn_f32(mprev_p, m_conv)), p_rk)
        )
        pred_res = _round_bf16_f32(mul_rn_f32(d1, 0.5))
        prod = _round_bf16_f32(mul_rn_f32(pred_res, _round_bf16_f32(p_a_bh_raw)))
        out = _round_bf16_f32(_sub_rn_f32(x_t, prod))
    else:
        # pred_res = 0 (int): alpha_t * B_h * 0 is a signed fp32 zero, or a
        # NaN when alpha_t * B_h is infinite (bh1 with the zero final sigma).
        prod = mul_rn_f32(p_a_bh_raw, 0.0)
        out = _round_bf16_f32(_sub_rn_f32(x_t, prod))
    tl.store(out_prev_ptr + offs, out.to(tl.bfloat16), mask=mask)


def _is_latent(t: object, like: torch.Tensor) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype is like.dtype
        and t.device == like.device
        and t.shape == like.shape
        and t.is_contiguous()
    )


def can_use_flow_unipc_step(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    coef_row: torch.Tensor,
    *,
    last_sample: torch.Tensor | None = None,
    prev_model_output: torch.Tensor | None = None,
    prev_prev_model_output: torch.Tensor | None = None,
    corrector_order: int = 0,
    predictor_order: int = 1,
) -> bool:
    """True when :func:`flow_unipc_step` reproduces the eager scheduler step."""
    if not (
        isinstance(sample, torch.Tensor)
        and isinstance(model_output, torch.Tensor)
        and isinstance(coef_row, torch.Tensor)
        and sample.is_cuda
        and model_output.is_cuda
        and torch.version.hip is None
        and sample.dtype in _SUPPORTED_DTYPES
        and model_output.dtype is sample.dtype
        and sample.shape == model_output.shape
        and sample.device == model_output.device
        and sample.is_contiguous()
        and model_output.is_contiguous()
        and 0 < model_output.numel() <= _MAX_NUMEL
        and coef_row.dim() == 1
        and coef_row.numel() >= _COEF_STRIDE
        and coef_row.dtype is torch.float32
        and coef_row.device == model_output.device
        and coef_row.is_contiguous()
        and isinstance(corrector_order, int)
        and not isinstance(corrector_order, bool)
        and corrector_order in (0, 1, 2)
        and isinstance(predictor_order, int)
        and not isinstance(predictor_order, bool)
        and predictor_order in (1, 2)
    ):
        return False
    if corrector_order:
        if not _is_latent(last_sample, model_output) or not _is_latent(
            prev_model_output, model_output
        ):
            return False
        if corrector_order == 2 and not _is_latent(
            prev_prev_model_output, model_output
        ):
            return False
    if predictor_order == 2 and not _is_latent(prev_model_output, model_output):
        return False
    return True


def flow_unipc_step(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    coef_row: torch.Tensor,
    *,
    last_sample: torch.Tensor | None = None,
    prev_model_output: torch.Tensor | None = None,
    prev_prev_model_output: torch.Tensor | None = None,
    corrector_order: int = 0,
    predictor_order: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Fused ``FlowUniPCMultistepScheduler.step`` update for one timestep.

    Returns ``(prev_sample, corrected_sample, model_output_convert)``.
    ``corrected_sample`` is None when ``corrector_order == 0``.
    """
    if not can_use_flow_unipc_step(
        sample,
        model_output,
        coef_row,
        last_sample=last_sample,
        prev_model_output=prev_model_output,
        prev_prev_model_output=prev_prev_model_output,
        corrector_order=corrector_order,
        predictor_order=predictor_order,
    ):
        raise ValueError(
            "unsupported input for flow_unipc_step: "
            f"sample {tuple(sample.shape)}/{sample.dtype}, coef_row "
            f"{tuple(coef_row.shape)}/{coef_row.dtype}, corrector_order="
            f"{corrector_order}, predictor_order={predictor_order}"
        )
    has_corrector = corrector_order > 0
    out_prev = torch.empty_like(model_output)
    out_m = torch.empty_like(model_output)
    out_corr = torch.empty_like(model_output) if has_corrector else None
    # Unused operand slots are never read by the compiled specialization; pass
    # a valid tensor to keep the signature uniform.
    last_arg = last_sample if has_corrector else sample
    prev_arg = prev_model_output if (has_corrector or predictor_order == 2) else sample
    prev2_arg = prev_prev_model_output if corrector_order == 2 else sample
    corr_arg = out_corr if has_corrector else out_prev
    n_elements = model_output.numel()
    with torch.get_device_module(model_output.device).device(model_output.device):
        _flow_unipc_step_kernel[(triton.cdiv(n_elements, _BLOCK),)](
            sample,
            model_output,
            last_arg,
            prev_arg,
            prev2_arg,
            coef_row,
            out_prev,
            corr_arg,
            out_m,
            n_elements,
            BLOCK=_BLOCK,
            HAS_CORRECTOR=has_corrector,
            CORR_ORDER=corrector_order,
            PRED_ORDER=predictor_order,
        )
    return out_prev, out_corr, out_m


__all__ = [
    "build_flow_unipc_coefficients",
    "can_use_flow_unipc_step",
    "flow_unipc_step",
]
