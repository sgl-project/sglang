"""Ascend 950 KDA decode state-contiguous kernel: correctness regression.

Compares the dedicated ``kda_decode_arch35`` kernel (state tile ``[BV, BK]``,
BV=64 at batch >= 16) against the shared
``fused_sigmoid_gating_delta_rule_update`` default orientation over a
multi-step decode chain: nonzero asymmetric initial state, nonconsecutive
slot IDs, ``-1`` padding slots. Asserts the outputs, the updated state
pool, and that untouched slots keep their exact initial values.
"""

import sys

import pytest
import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")

if not (is_npu() and torch.npu.is_available()):
    pytest.skip("requires Ascend NPU", allow_module_level=True)

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35  # noqa: E402
from sglang.kernels.ops.attention.linear.kda_decode_arch35 import (  # noqa: E402
    kda_decode_arch35,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (  # noqa: E402
    fused_sigmoid_gating_delta_rule_update,
)

if not is_npu_arch35():
    pytest.skip("requires NPU arch35 (Ascend 950)", allow_module_level=True)

H = HV = 8
K = V = 128
SLOTS = 24
DECODE_STEPS = 4
N_ACTIVE = 5
# Nonconsecutive active slots with -1 padding between and after them.
ACTIVE_SLOTS = [3, 7, 11, 18, 22] + [-1] * 3


def _decode_inputs(step: int) -> dict:
    torch.manual_seed(100 + step)
    tokens = N_ACTIVE + 3  # 3 padded rows the kernels must skip
    return dict(
        A_log=torch.randn(HV, device="npu") * 0.1,
        a=torch.randn(1, tokens, HV * K, dtype=torch.bfloat16, device="npu"),
        dt_bias=torch.randn(HV * K, device="npu") * 0.1,
        q=torch.randn(1, tokens, H, K, dtype=torch.bfloat16, device="npu"),
        k=torch.randn(1, tokens, H, K, dtype=torch.bfloat16, device="npu"),
        v=torch.randn(1, tokens, HV, V, dtype=torch.bfloat16, device="npu"),
        b=torch.randn(1, tokens, HV, dtype=torch.bfloat16, device="npu"),
        cu_seqlens=torch.arange(0, tokens + 1, dtype=torch.int32, device="npu"),
    )


def _initial_state() -> torch.Tensor:
    # Nonzero and asymmetric: distinct values per (slot, hv, v, k) so a wrong
    # orientation or a wrong slot read cannot cancel out.
    g = torch.Generator(device="cpu").manual_seed(1234)
    state = torch.randn(SLOTS, HV, V, K, generator=g).abs() * 0.05
    return state.to(torch.float32).to("npu")


def _run(steps: int, *, dedicated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `steps` chained decodes; return (outputs, final state)."""
    state = _initial_state()
    indices = torch.tensor(ACTIVE_SLOTS, dtype=torch.int32, device="npu")
    outs = []
    for step in range(steps):
        inputs = _decode_inputs(step)
        if dedicated:
            # The dedicated kernel's decode contract is [B, T=1, ...]
            # (one token per sequence, B = number of sequences), while the
            # shared kernel takes the varlen [1, total_tokens, ...] layout.
            # The underlying memory is identical, so a plain view adapts.
            out = kda_decode_arch35(
                inputs["q"].view(-1, 1, H, K),
                inputs["k"].view(-1, 1, H, K),
                inputs["v"].view(-1, 1, HV, V),
                inputs["a"].view(-1, 1, HV * K),
                inputs["b"].view(-1, 1, HV),
                A_log=inputs["A_log"],
                dt_bias=inputs["dt_bias"],
                ssm_states=state,
                cache_indices=indices,
                query_start_loc=inputs["cu_seqlens"],
            ).view(1, -1, HV, V)
        else:
            out = fused_sigmoid_gating_delta_rule_update(
                **inputs,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                initial_state_source=state,
                initial_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
                is_kda=True,
            )
        outs.append(out)
    return torch.stack(outs), state


def test_dedicated_kernel_matches_shared_default():
    """The dedicated arch35 decode matches the shared default orientation.

    ~1 ulp fp32 is expected (the K-axis reduction order flips); a wrong
    orientation, slot read, or padding handling would blow far past this.
    """
    dedicated_out, dedicated_state = _run(DECODE_STEPS, dedicated=True)
    shared_out, shared_state = _run(DECODE_STEPS, dedicated=False)

    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        dedicated_state, shared_state, rtol=1e-5, atol=1e-5
    )

    # Untouched slots keep their exact initial values (bit-exact no-op).
    initial = _initial_state()
    touched = torch.tensor(ACTIVE_SLOTS[:N_ACTIVE], device="npu")
    untouched = torch.ones(SLOTS, dtype=torch.bool, device="npu")
    untouched[touched] = False
    assert torch.equal(dedicated_state[untouched], initial[untouched])


def test_dedicated_kernel_safe_gate_matches_shared():
    """The safe gate (lower_bound) path matches the shared kernel too."""
    # Full index list (active + -1 padding) to match the varlen batch:
    # query_start_loc covers all 8 rows, so cache_indices must have one
    # entry per row; a truncated list would make the kernels read past it.
    indices = torch.tensor(ACTIVE_SLOTS, dtype=torch.int32, device="npu")
    inputs = _decode_inputs(0)

    # Both kernels update the state pool in place, so each path gets its
    # own copy of the same initial state; sharing one tensor would make the
    # second run read the first run's updated state.
    dedicated_state = _initial_state()
    shared_state = _initial_state()

    dedicated_out = kda_decode_arch35(
        inputs["q"].view(-1, 1, H, K),
        inputs["k"].view(-1, 1, H, K),
        inputs["v"].view(-1, 1, HV, V),
        inputs["a"].view(-1, 1, HV * K),
        inputs["b"].view(-1, 1, HV),
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        ssm_states=dedicated_state,
        cache_indices=indices,
        query_start_loc=inputs["cu_seqlens"],
        lower_bound=-5.0,
    ).view(1, -1, HV, V)
    shared_out = fused_sigmoid_gating_delta_rule_update(
        **inputs,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        initial_state_source=shared_state,
        initial_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
    )
    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        dedicated_state, shared_state, rtol=1e-5, atol=1e-5
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
