"""Ascend 950 KDA decode state-contiguous orientation: correctness regression.

Guards the ``STATE_CONTIG`` tile orientation of
``fused_sigmoid_gating_delta_rule_update`` on NPU arch35: multi-step decode
with a nonzero asymmetric initial state, nonconsecutive slot IDs, and ``-1``
padding slots must produce the same output and the same updated state as the
default orientation (up to the ~1 ulp fp32 reduction-order difference).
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
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (  # noqa: E402
    _select_recurrent_launch_config,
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


def _decode_inputs(step: int, seed: int) -> dict:
    torch.manual_seed(seed)
    tokens = N_ACTIVE + 3  # 3 padded rows the kernel must skip
    return dict(
        A_log=torch.randn(HV, device="npu") * 0.1,
        a=torch.randn(1, tokens, HV * K, dtype=torch.bfloat16, device="npu"),
        dt_bias=torch.randn(HV * K, device="npu") * 0.1,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=torch.randn(1, tokens, H, K, dtype=torch.bfloat16, device="npu"),
        k=torch.randn(1, tokens, H, K, dtype=torch.bfloat16, device="npu"),
        v=torch.randn(1, tokens, HV, V, dtype=torch.bfloat16, device="npu"),
        b=torch.randn(1, tokens, HV, dtype=torch.bfloat16, device="npu"),
        cu_seqlens=torch.arange(0, tokens + 1, dtype=torch.int32, device="npu"),
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
    )


def _initial_state() -> torch.Tensor:
    # Nonzero and asymmetric: distinct values per (slot, hv, v, k) so a wrong
    # orientation or a wrong slot read cannot cancel out.
    g = torch.Generator(device="cpu").manual_seed(1234)
    state = torch.randn(SLOTS, HV, V, K, generator=g).abs() * 0.05
    return state.to(torch.float32).to("npu")


def _run(steps: int, *, npu_arch35: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `steps` chained decodes; return (outputs, final state)."""
    state = _initial_state()
    indices = torch.tensor(ACTIVE_SLOTS, dtype=torch.int32, device="npu")
    outs = []
    for step in range(steps):
        inputs = _decode_inputs(step, seed=100 + step)
        out = fused_sigmoid_gating_delta_rule_update(
            **inputs,
            initial_state_source=state,
            initial_state_indices=indices,
            npu_arch35=npu_arch35,
        )
        outs.append(out)
        # The kernel writes the updated state back through
        # initial_state_source when state update is enabled (decode path).
    return torch.stack(outs), state


def test_state_contig_matches_default_orientation():
    """STATE_CONTIG decode matches the default tile bit-close, not bit-exact.

    Covers: nonzero asymmetric initial state, nonconsecutive slot IDs, -1
    padding rows, and a multi-step decode chain whose state carries over.
    Both the outputs and the updated state pool are compared; inactive and
    padding slots must be untouched.
    """
    contig_out, contig_state = _run(DECODE_STEPS, npu_arch35=True)
    default_out, default_state = _run(DECODE_STEPS, npu_arch35=False)

    # ~1 ulp fp32: the K-axis reduction order flips. Allow a tight relative
    # tolerance, far below any orientation/slot bug would produce.
    torch.testing.assert_close(contig_out, default_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(contig_state, default_state, rtol=1e-5, atol=1e-5)

    # Untouched slots keep their exact initial values (bit-exact no-op).
    initial = _initial_state()
    touched = torch.tensor(ACTIVE_SLOTS[:N_ACTIVE], device="npu")
    untouched = torch.ones(SLOTS, dtype=torch.bool, device="npu")
    untouched[touched] = False
    assert torch.equal(contig_state[untouched], initial[untouched])


def test_launch_config_still_widens_for_this_shape():
    # The decode above runs at n = 8 (5 active + 3 padded) which is below the
    # BV=64 floor; assert the tile stays the default there and widens for a
    # larger batch, pinning the interaction between the two PR branches.
    assert (
        _select_recurrent_launch_config(
            n=N_ACTIVE, h=H, hv=HV, k=K, v=V, is_kda=True, npu_arch35=True
        )
        == (32, 1)
    )
    assert (
        _select_recurrent_launch_config(
            n=32, h=H, hv=HV, k=K, v=V, is_kda=True, npu_arch35=True
        )
        == (64, 1)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
