"""Ascend 950 KDA decode state-contiguous kernel: correctness regression.

Compares the dedicated ``kda_decode_arch35`` kernel (state tile ``[BV, BK]``,
BV=64 at batch >= 16) against the shared
``fused_sigmoid_gating_delta_rule_update`` default orientation over a
multi-step decode chain: nonzero asymmetric initial state, nonconsecutive
slot IDs, ``-1`` padding slots. Asserts the outputs, the updated state
pool, and that untouched slots keep their exact initial values.

Both state tiles are exercised (n=8 -> BV=32, n=16 -> BV=64), including
through pitch-strided split views of a fused QKV row — the exact layout
the serving path produces and the wrapper's token-stride handling
exists for.
"""

import sys

import pytest
import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="nightly-acc-test-4-npu-a5", nightly=True)

if not (is_npu() and torch.npu.is_available()):
    pytest.skip("requires Ascend NPU", allow_module_level=True)

from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (  # noqa: E402
    _AscendKDADecodeKernel,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (  # noqa: E402
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35  # noqa: E402
from sglang.srt.layers.attention.linear.kda_backend import (  # noqa: E402
    KDAKernelDispatcher,
)

if not is_npu_arch35():
    pytest.skip("requires NPU arch35 (Ascend 950)", allow_module_level=True)

H = HV = 8
K = V = 128
SLOTS = 24
DECODE_STEPS = 4
# Batch sizes covering both state tiles: n=8 keeps the narrow default
# (BV=32, batch < 16), n=16 widens to BV=64.
BATCH_SIZES = [8, 16]


def _active_slots(n: int) -> list:
    """`n` distinct nonconsecutive slot IDs in [0, SLOTS), then -1 padding.

    The (i * 5 + 3) % SLOTS walk never repeats or lands on neighbors for
    the sizes used here, matching real serving's sparse slot reuse.
    """
    return [(i * 5 + 3) % SLOTS for i in range(n)] + [-1] * 3


def _decode_inputs(step: int, *, n: int = 8, active: int | None = None) -> dict:
    """Varlen decode inputs for `n` active rows plus 3 padded rows."""
    tokens = n + 3  # 3 padded rows the kernels must skip
    g = torch.Generator(device="cpu").manual_seed(100 + step)

    def randn(*shape, bf16=True):
        t = torch.randn(*shape, generator=g)
        if bf16:
            t = t.to(torch.bfloat16)
        return t.to("npu")

    if active is None:
        active = tokens
    cu_seqlens = torch.arange(0, tokens + 1, dtype=torch.int32, device="npu")
    cu_seqlens.clamp_max_(active)
    return dict(
        A_log=randn(HV, bf16=False) * 0.1,
        dt_bias=randn(HV * K, bf16=False) * 0.1,
        a=randn(1, tokens, HV * K),
        q=randn(1, tokens, H, K),
        k=randn(1, tokens, H, K),
        v=randn(1, tokens, HV, V),
        b=randn(1, tokens, HV),
        cu_seqlens=cu_seqlens,
    )


def _initial_state() -> torch.Tensor:
    # Nonzero and asymmetric: distinct values per (slot, hv, v, k) so a wrong
    # orientation or a wrong slot read cannot cancel out.
    g = torch.Generator(device="cpu").manual_seed(1234)
    state = torch.randn(SLOTS, HV, V, K, generator=g).abs() * 0.05
    return state.to(torch.float32).to("npu")


def _run(
    steps: int, *, dedicated: bool, n: int, active: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `steps` chained decodes; return (outputs, final state)."""
    state = _initial_state()
    indices = torch.tensor(_active_slots(n), dtype=torch.int32, device="npu")
    outs = []
    for step in range(steps):
        inputs = _decode_inputs(step, n=n, active=active)
        if dedicated:
            dispatcher = KDAKernelDispatcher.__new__(KDAKernelDispatcher)
            dispatcher.decode_kernel = _AscendKDADecodeKernel()
            out = dispatcher.decode(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["a"],
                inputs["b"],
                A_log=inputs["A_log"],
                dt_bias=inputs["dt_bias"],
                ssm_states=state,
                cache_indices=indices,
                query_start_loc=inputs["cu_seqlens"],
            )
        else:
            out = fused_sigmoid_gating_delta_rule_update(
                A_log=inputs["A_log"],
                a=inputs["a"],
                dt_bias=inputs["dt_bias"],
                q=inputs["q"],
                k=inputs["k"],
                v=inputs["v"],
                b=inputs["b"],
                cu_seqlens=inputs["cu_seqlens"],
                softplus_beta=1.0,
                softplus_threshold=20.0,
                initial_state_source=state,
                initial_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
                is_kda=True,
            )
        outs.append(out)
    return torch.stack(outs), state


@pytest.mark.parametrize("n", BATCH_SIZES)
def test_dedicated_kernel_matches_shared_default(n):
    """The dedicated arch35 decode matches the shared default orientation.

    Parameterized over the batch size so both state tiles are covered:
    n=8 exercises the narrow BV=32 default and n=16 the widened BV=64
    tile (see the wrapper's batch >= 16 floor).

    ~1 ulp fp32 is expected (the K-axis reduction order flips); a wrong
    orientation, slot read, or padding handling would blow far past this.
    """
    dedicated_out, dedicated_state = _run(DECODE_STEPS, dedicated=True, n=n)
    shared_out, shared_state = _run(DECODE_STEPS, dedicated=False, n=n)

    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dedicated_state, shared_state, rtol=1e-5, atol=1e-5)

    # Untouched slots keep their exact initial values (bit-exact no-op).
    initial = _initial_state()
    touched = torch.tensor(_active_slots(n)[:n], device="npu")
    untouched = torch.ones(SLOTS, dtype=torch.bool, device="npu")
    untouched[touched] = False
    assert torch.equal(dedicated_state[untouched], initial[untouched])


def test_dedicated_kernel_safe_gate_matches_shared():
    """The safe gate (lower_bound) path matches the shared kernel too."""
    # Full index list (active + -1 padding) to match the varlen batch:
    # query_start_loc covers all rows, so cache_indices must have one
    # entry per row; a truncated list would make the kernels read past it.
    n = 8
    indices = torch.tensor(_active_slots(n), dtype=torch.int32, device="npu")
    inputs = _decode_inputs(0, n=n)

    # Both kernels update the state pool in place, so each path gets its
    # own copy of the same initial state; sharing one tensor would make the
    # second run read the first run's updated state.
    dedicated_state = _initial_state()
    shared_state = _initial_state()

    dispatcher = KDAKernelDispatcher.__new__(KDAKernelDispatcher)
    dispatcher.decode_kernel = _AscendKDADecodeKernel()
    dedicated_out = dispatcher.decode(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["a"],
        inputs["b"],
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        ssm_states=dedicated_state,
        cache_indices=indices,
        query_start_loc=inputs["cu_seqlens"],
        lower_bound=-5.0,
    )
    shared_out = fused_sigmoid_gating_delta_rule_update(
        A_log=inputs["A_log"],
        a=inputs["a"],
        dt_bias=inputs["dt_bias"],
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        b=inputs["b"],
        cu_seqlens=inputs["cu_seqlens"],
        softplus_beta=1.0,
        softplus_threshold=20.0,
        initial_state_source=shared_state,
        initial_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=-5.0,
    )
    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dedicated_state, shared_state, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n", BATCH_SIZES)
def test_split_qkv_views_match_contiguous(n):
    """Pitch-strided split views of a fused QKV row drive the decode path.

    The serving path carves q/k/v out of the fused projection output
    ``[1, total, q_dim + k_dim + v_dim]`` and hands the resulting varlen
    split views through ``KDAKernelDispatcher.decode()``; PyTorch
    keeps that a view, so the token stride stays the full qkv pitch while
    the size-1 dim gets a contiguous-like stride. This is the layout the
    wrapper's token-stride handling exists for — using the size-1 stride would
    silently read wrong rows for every sequence but the first.

    The dedicated kernel on these views (through the real decode entry) must
    match the shared kernel on logically identical contiguous copies, for
    both state tiles (n=8 keeps BV=32, n=16 widens to BV=64).
    """
    tokens = n + 3
    q_dim = k_dim = H * K
    v_dim = HV * V
    pitch = q_dim + k_dim + v_dim
    gate_pitch = HV * K + HV + 16
    g = torch.Generator(device="cpu").manual_seed(321)

    def randn(*shape, bf16=True):
        t = torch.randn(*shape, generator=g)
        if bf16:
            t = t.to(torch.bfloat16)
        return t.to("npu")

    fused_gate = randn(1, tokens, gate_pitch)
    a = fused_gate[..., : HV * K].view(1, tokens, HV * K)
    b = fused_gate[..., HV * K : HV * K + HV].view(1, tokens, HV)
    fused = randn(1, tokens, pitch)

    # Split views exactly as the serving path produces them: varlen
    # [1, total_tokens, H, K], token stride = full qkv pitch.
    q = fused[..., :q_dim].view(1, tokens, H, K)
    k = fused[..., q_dim : q_dim + k_dim].view(1, tokens, H, K)
    v = fused[..., q_dim + k_dim :].view(1, tokens, HV, V)

    # Layout contract: a contiguous copy (or a refactor that copied
    # instead of viewing) would collapse the token stride to the slice
    # width and this test would stop exercising the pitch path it
    # exists for.
    assert not q.is_contiguous() and q.stride(1) == pitch
    assert not k.is_contiguous() and k.stride(1) == pitch
    assert not v.is_contiguous() and v.stride(1) == pitch
    assert a.stride(1) == gate_pitch
    assert b.stride(1) == gate_pitch

    indices = torch.tensor(_active_slots(n), dtype=torch.int32, device="npu")
    cu_seqlens = torch.arange(0, tokens + 1, dtype=torch.int32, device="npu")
    A_log = randn(HV, bf16=False) * 0.1
    dt_bias = randn(HV * K, bf16=False) * 0.1

    # Each path gets its own state copy: both kernels update in place.
    dedicated_state = _initial_state()
    shared_state = _initial_state()

    # Go through the real dispatcher entry with the varlen views.
    dispatcher = KDAKernelDispatcher.__new__(KDAKernelDispatcher)
    dispatcher.decode_kernel = _AscendKDADecodeKernel()
    dedicated_out = dispatcher.decode(
        q,
        k,
        v,
        a,
        b,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_states=dedicated_state,
        cache_indices=indices,
        query_start_loc=cu_seqlens,
    )
    shared_out = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        q=q.contiguous().view(1, tokens, H, K),
        k=k.contiguous().view(1, tokens, H, K),
        v=v.contiguous().view(1, tokens, HV, V),
        b=b,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        cu_seqlens=cu_seqlens,
        initial_state_source=shared_state,
        initial_state_indices=indices,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
    )
    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dedicated_state, shared_state, rtol=1e-5, atol=1e-5)


def test_graph_padding_zero_tokens_are_zero_and_state_is_untouched():
    """Graph-capture padding skips output rows and persistent state slots."""
    n = 8
    active = n
    dedicated_out, dedicated_state = _run(1, dedicated=True, n=n, active=active)
    shared_out, shared_state = _run(1, dedicated=False, n=n, active=active)

    torch.testing.assert_close(dedicated_out, shared_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dedicated_state, shared_state, rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(dedicated_out[:, active:]) == 0

    initial = _initial_state()
    touched = torch.tensor(_active_slots(n)[:n], device="npu")
    untouched = torch.ones(SLOTS, dtype=torch.bool, device="npu")
    untouched[touched] = False
    assert torch.equal(dedicated_state[untouched], initial[untouched])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
