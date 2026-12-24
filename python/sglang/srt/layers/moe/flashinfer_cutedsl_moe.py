import inspect
from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.runtime_context import get_platform

if get_platform().has_flashinfer:
    from flashinfer import (
        scaled_fp4_grouped_quantize,
        silu_and_mul_scaled_nvfp4_experts_quantize,
    )
    from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked

    _HAS_MASKED_GEMM_FUSED_SWIGLU_PARAMS = all(
        name in inspect.signature(grouped_gemm_nt_masked).parameters
        for name in (
            "activation_type",
            "a_per_token_scale",
            "out_scale",
            "out_global_scale",
        )
    )
else:
    _HAS_MASKED_GEMM_FUSED_SWIGLU_PARAMS = False


@lru_cache(maxsize=None)
def supports_masked_gemm_fused_swiglu(device: torch.device) -> bool:
    """Whether grouped_gemm_nt_masked can fuse SwiGLU and NVFP4 output on `device`."""
    return _HAS_MASKED_GEMM_FUSED_SWIGLU_PARAMS and torch.cuda.get_device_capability(
        device
    ) in ((10, 0), (10, 3))


def get_cute_dtype(input: torch.Tensor) -> str:
    if input.dtype == torch.bfloat16:
        return "bfloat16"
    elif input.dtype == torch.float16:
        return "float16"
    elif input.dtype == torch.float32:
        return "float32"
    else:
        raise ValueError(f"Unsupported cute dtype {input.dtype}")


def flashinfer_cutedsl_moe_masked(
    hidden_states: tuple[torch.Tensor, Optional[torch.Tensor]],
    input_global_scale: Optional[torch.Tensor],
    w1: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_alpha,
    w2: torch.Tensor,
    a2_global_scale: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_alpha,
    masked_m: torch.Tensor,
    down_sm_count: Optional[int] = None,
    down_signals: Optional[torch.Tensor] = None,
    down_start_event: Optional[torch.cuda.Event] = None,
    activation: str = "silu",
    per_token_scale: Optional[torch.Tensor] = None,
    w1_alpha_up: Optional[torch.Tensor] = None,
    swiglu_params: Optional[tuple[float, float, float]] = None,
):
    """
    Perform masked Mixture-of-Experts computation with FlashInfer's CuteDSL
    kernels.

    Args:
        hidden_states: Either of the following case
            * tuple[torch.Tensor, None]: [num_experts, m, k], bf16, None means no quant
            * tuple[torch.Tensor, torch.Tensor]: [m, k // 2, num_experts] (or
              [num_experts, m, k // 2] when per_token_scale is set), uint8, and
              block scales in float8_e4m3fn
        input_global_scale (torch.Tensor): (l,)
        w1 (torch.Tensor): fp4 weights, [l, 2 * n, k // 2], uint8
        w1_blockscale (torch.Tensor): blockscale factors, e4m3,
        w1_alpha (torch.Tensor): (l,)
        w2 (torch.Tensor): fp4 weights, [l, k, n // 2], uint8
        a2_global_scale (torch.Tensor): (l,)
        w2_blockscale (torch.Tensor): blockscale factors, e4m3,
        w2_alpha (torch.Tensor): (l,)
        masked_m (torch.Tensor): Masked dimension indices
        per_token_scale (torch.Tensor): Optional [l, m] float32 per-row scale
            for pre-quantized per-token NVFP4 dispatch; enables the fused
            SwiGLU + NVFP4 output GEMM1 epilogue.

    Notes:
        - Assumes max(masked_m) == m.
    """

    if not get_platform().has_flashinfer:
        raise RuntimeError("Masked CuTe DSL MoE requires enabled FlashInfer support.")

    # === Assertions on dtypes ===
    assert w1.dtype == torch.uint8, f"w1 must be uint8 (fp4 packed), got {w1.dtype}"
    assert w1_blockscale.dtype == torch.float8_e4m3fn, (
        f"w1_blockscale must be float8_e4m3fn, got {w1_blockscale.dtype}"
    )
    assert w1_alpha.dtype == torch.float32, (
        f"w1_alpha must be float32, got {w1_alpha.dtype}"
    )
    assert w2.dtype == torch.uint8, f"w2 must be uint8 (fp4 packed), got {w2.dtype}"
    assert a2_global_scale.dtype == torch.float32, (
        f"a2_global_scale must be float32, got {a2_global_scale.dtype}"
    )
    assert w2_blockscale.dtype == torch.float8_e4m3fn, (
        f"w2_blockscale must be float8_e4m3fn, got {w2_blockscale.dtype}"
    )
    assert w2_alpha.dtype == torch.float32, (
        f"w2_alpha must be float32, got {w2_alpha.dtype}"
    )
    assert len(hidden_states) == 2, (
        f"hidden_states must be a tuple of length 2, got {len(hidden_states)}"
    )

    # === Assertions on shapes ===
    n = w2.shape[-1] * 2  # intermediate dimension

    if per_token_scale is not None:
        assert hidden_states[1] is not None
        a_q = hidden_states[0].view(torch.uint8)
        a_q_sf = hidden_states[1].view(torch.float8_e4m3fn)
        num_experts, m, k_by_2 = a_q.shape
        k = k_by_2 * 2
        a_q = a_q.permute(1, 2, 0)
    elif hidden_states[1] is not None:
        a_q = hidden_states[0].view(torch.uint8)
        a_q_sf = hidden_states[1].view(torch.float8_e4m3fn)
        m, k_by_2, num_experts = a_q.shape
        k = k_by_2 * 2
    else:
        num_experts, m, k = hidden_states[0].shape

        assert input_global_scale.dtype == torch.float32, (
            f"input_global_scale must be float32, got {input_global_scale.dtype}"
        )
        assert input_global_scale.shape == (num_experts,), (
            f"input_global_scale must be (l,), got {input_global_scale.shape}"
        )

        a_q, a_q_sf = scaled_fp4_grouped_quantize(
            hidden_states[0],
            masked_m,
            input_global_scale,
        )

    if activation == "silu":
        gated = True
    elif activation == "relu2":
        gated = False
    else:
        raise ValueError(
            f"CuteDSL masked MoE supports activation 'silu' (gated) or "
            f"'relu2' (non-gated), got {activation!r}."
        )
    # Gated (silu_and_mul) GEMM1 emits [gate, up] so w1 has 2*n rows; non-gated
    # relu2 emits a single projection of n rows.
    gemm1_out_dim = 2 * n if gated else n
    assert w1.shape[-2] == gemm1_out_dim, (
        f"w1 last-2 dim must be {gemm1_out_dim} (gated={gated}), got {w1.shape}"
    )
    assert w1.shape[-1] * 2 == k, (
        f"w1 last dim * 2 must equal k, got {w1.shape[-1]} vs k={k}"
    )
    assert w2.shape[-2:] == (
        k,
        n // 2,
    ), f"w2 shape mismatch, got {w2.shape[-2:]}, expected {(k, n // 2)}"
    assert w1_alpha.shape == (num_experts,), (
        f"w1_alpha must be (l,), got {w1_alpha.shape}"
    )
    assert a2_global_scale.shape == (num_experts,), (
        f"a2_global_scale must be (l,), got {a2_global_scale.shape}"
    )
    assert w2_alpha.shape == (num_experts,), (
        f"w2_alpha must be (l,), got {w2_alpha.shape}"
    )

    sf_vec_size = 16
    assert a_q_sf.dtype == torch.float8_e4m3fn
    assert a_q.dtype == torch.uint8
    ab_dtype = "float4_e2m1fn"
    sf_dtype = "float8_e4m3fn"
    c_dtype = "bfloat16"

    if per_token_scale is not None:
        from flashinfer import ActivationType

        assert gated and w1_alpha_up is not None and swiglu_params is not None
        swiglu_alpha, swiglu_beta, swiglu_limit = swiglu_params
        diq = torch.empty(
            (num_experts, m, n // 2), dtype=torch.uint8, device=a_q.device
        )
        diq_sf = torch.empty(
            (num_experts, (m + 127) // 128, n // (sf_vec_size * 4), 32, 4, 4),
            dtype=torch.float8_e4m3fn,
            device=a_q.device,
        )
        grouped_gemm_nt_masked(
            (a_q, a_q_sf),
            (w1.permute(1, 2, 0), w1_blockscale),
            diq.permute(1, 2, 0),
            masked_m,
            ab_dtype=ab_dtype,
            sf_dtype=sf_dtype,
            c_dtype="float4_e2m1fn",
            sf_vec_size=sf_vec_size,
            alpha=w1_alpha,
            alpha_dtype=get_cute_dtype(w1_alpha),
            alpha_up=w1_alpha_up,
            a_per_token_scale=per_token_scale,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            out_scale=diq_sf,
            out_global_scale=a2_global_scale,
        )
        diq = diq.permute(1, 2, 0)
        diq_sf = diq_sf.permute(3, 4, 1, 5, 2, 0)
    else:
        # TODO(kaixih@nvidia): dtype should be based on inputs.
        gateup_output = torch.empty(
            (num_experts, m, gemm1_out_dim), dtype=torch.bfloat16, device=a_q.device
        ).permute(1, 2, 0)
        grouped_gemm_nt_masked(
            (a_q, a_q_sf),
            (w1.permute(1, 2, 0), w1_blockscale),
            gateup_output,
            masked_m,
            ab_dtype=ab_dtype,
            sf_dtype=sf_dtype,
            c_dtype=c_dtype,
            sf_vec_size=sf_vec_size,
            alpha=w1_alpha.view(1, 1, num_experts),
            alpha_dtype=get_cute_dtype(w1_alpha),
        )  # in logical [m, n, l]

        # Activation + NVFP4 quantization of the GEMM2 input.
        if gated:
            # Fused silu(gate) * up + quantize; halves 2*n -> n.
            diq, diq_sf = silu_and_mul_scaled_nvfp4_experts_quantize(
                gateup_output.permute(2, 0, 1),
                masked_m,
                a2_global_scale,
            )
        else:
            # Non-gated relu^2: relu(x)^2 elementwise (no halving), then grouped
            # NVFP4 quantize. scaled_fp4_grouped_quantize needs a per-expert (l,)
            # global scale, so broadcast a scalar if one was supplied.
            act = torch.relu(gateup_output.permute(2, 0, 1)).square().contiguous()
            a2_gs = a2_global_scale
            if a2_gs.numel() == 1:
                a2_gs = a2_gs.expand(num_experts).contiguous()
            diq, diq_sf = scaled_fp4_grouped_quantize(act, masked_m, a2_gs)

    if down_start_event is not None:
        down_start_event.record()

    # Gemm2
    out = torch.empty((num_experts, m, k), dtype=torch.bfloat16, device=a_q.device)
    out = out.permute(1, 2, 0)  # requirement of kernel
    grouped_gemm_nt_masked(
        (diq, diq_sf),
        (w2.permute(1, 2, 0), w2_blockscale),
        out,
        masked_m,
        ab_dtype=ab_dtype,
        sf_dtype=sf_dtype,
        c_dtype=c_dtype,
        sf_vec_size=sf_vec_size,
        alpha=w2_alpha.view(1, 1, num_experts),
        alpha_dtype=get_cute_dtype(w2_alpha),
        **(
            dict(
                sm_count=down_sm_count,
                dst_signals=down_signals,
            )
            if down_sm_count is not None or down_signals is not None
            else {}
        ),
    )  # in logical [m, k, l]
    return out.permute(2, 0, 1)
