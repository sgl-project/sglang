"""Tests for fused sigmoid gating delta rule MTP kernel (GDN target_verify).

Compares the fused kernel `fused_sigmoid_gating_delta_rule_update` against
the reference two-step implementation:
    1. g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
    2. o = fused_recurrent_gated_delta_rule_update(q, k, v, g, beta, ...)
"""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.srt.utils import get_device_sm, is_gfx95_supported, is_sm90_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

try:
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_update,
    )
    from sglang.kernels.ops.attention.linear import (
        fused_sigmoid_gating_recurrent as recurrent_module,
    )
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        _select_recurrent_launch_config,
        fused_sigmoid_gating_delta_rule_update,
    )

    KERNELS_AVAILABLE = True
except ImportError:
    KERNELS_AVAILABLE = False

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")
# backend-specific: the gfx95 TP4 launch config only applies on MI35x.
register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)


def _make_tensors(N, T, H, HV, K, V, device="cuda", seed=2025):
    """Create input tensors for GDN target_verify."""
    torch.manual_seed(seed)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device)
    a = torch.randn(1, N * T, HV, dtype=torch.bfloat16, device=device)
    b = torch.randn(1, N * T, HV, dtype=torch.bfloat16, device=device)
    q = torch.randn(1, N * T, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, N * T, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, N * T, HV, V, dtype=torch.bfloat16, device=device)
    indices = torch.arange(N, dtype=torch.int32, device=device)
    initial_state = torch.randn(N, HV, K, V, dtype=torch.float, device=device)
    cu_seqlens = torch.arange(0, N * T + 1, T, dtype=torch.int32, device=device)
    return (A_log, dt_bias, q, k, v, a, b), initial_state, indices, cu_seqlens


def run_reference(
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    cu_seqlens,
    disable_state_update=True,
    intermediate_states_buffer=None,
    intermediate_state_indices=None,
    cache_steps=None,
    retrieve_parent_token=None,
):
    """Reference: fused_gdn_gating + fused_recurrent_gated_delta_rule_update."""
    # fused_gdn_gating expects 2D [seq_len, HV]
    a_2d = a.view(-1, a.shape[-1])
    b_2d = b.view(-1, b.shape[-1])
    g, beta = fused_gdn_gating(A_log, a_2d, b_2d, dt_bias)
    # fused_recurrent expects 3D [B, T, HV]
    g = g.view(a.shape)
    beta = beta.view(b.shape)

    # fused_recurrent requires intermediate_state_indices when cu_seqlens is used
    if cu_seqlens is not None and intermediate_state_indices is None:
        N = len(cu_seqlens) - 1
        intermediate_state_indices = torch.arange(N, dtype=torch.int32, device=q.device)

    return fused_recurrent_gated_delta_rule_update(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
    )


def run_fused_mtp(
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    initial_state_source,
    initial_state_indices,
    cu_seqlens,
    disable_state_update=True,
    intermediate_states_buffer=None,
    intermediate_state_indices=None,
    cache_steps=None,
    retrieve_parent_token=None,
    u_states_buffer=None,
    k_states_buffer=None,
    g_states_buffer=None,
):
    """Fused: fused_sigmoid_gating_delta_rule_update."""
    return fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=False,
        disable_state_update=disable_state_update,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        u_states_buffer=u_states_buffer,
        k_states_buffer=k_states_buffer,
        g_states_buffer=g_states_buffer,
    )


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
@pytest.mark.parametrize("N", [1, 8, 16])
@pytest.mark.parametrize("T", [1, 4, 8])
def test_fused_gdn_mtp_precision(N: int, T: int):
    """Compare fused MTP output against reference."""
    H, HV, K, V = 16, 32, 128, 128

    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)

    state_ref = state.clone()
    state_fused = state.clone()

    out_ref = run_reference(
        *inputs, state_ref, indices, cu_seqlens, disable_state_update=True
    )
    out_fused = run_fused_mtp(
        *inputs, state_fused, indices, cu_seqlens, disable_state_update=True
    )

    torch.testing.assert_close(out_ref, out_fused, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
@pytest.mark.parametrize("N", [1, 3, 16])
def test_qwen35_tp4_fused_gdn_mtp_precision(N: int):
    """Exercise the gfx950 TP4 launch shape against the reference path."""
    T, H, HV, K, V = 4, 4, 16, 128, 128
    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)

    out_ref = run_reference(
        *inputs, state.clone(), indices, cu_seqlens, disable_state_update=True
    )
    out_fused = run_fused_mtp(
        *inputs, state.clone(), indices, cu_seqlens, disable_state_update=True
    )

    torch.testing.assert_close(out_ref, out_fused, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not (torch.version.hip and is_gfx95_supported()), reason="requires AMD gfx95"
)
def test_qwen35_tp4_launch_config_is_narrow():
    assert _select_recurrent_launch_config(1, 4, 16, 128, 128, False) == (8, 4)
    assert _select_recurrent_launch_config(3, 4, 16, 128, 128, False) == (16, 2)
    assert _select_recurrent_launch_config(32, 4, 16, 128, 128, False) == (16, 2)
    assert _select_recurrent_launch_config(33, 4, 16, 128, 128, False) == (32, 1)
    assert _select_recurrent_launch_config(3, 8, 32, 128, 128, False) == (32, 1)
    assert _select_recurrent_launch_config(3, 4, 16, 128, 128, True) == (32, 1)


_requires_sm90 = pytest.mark.skipif(
    torch.version.hip is not None or not is_sm90_supported(), reason="requires SM90"
)


@_requires_sm90
def test_sm90_verify_launch_config_is_narrow(monkeypatch):
    monkeypatch.setattr(recurrent_module, "_is_h20", lambda: False)
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, False, True) == (4, 1)
    assert _select_recurrent_launch_config(
        64, 4, 8, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (4, 1)
    assert _select_recurrent_launch_config(
        64, 4, 8, 128, 128, False, True, state_dtype=torch.float32
    ) == (4, 1)
    assert _select_recurrent_launch_config(65, 16, 32, 128, 128, False, True) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, False, False) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, True, True) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 64, 64, False, True) == (32, 1)


def test_h20_verify_launch_config(monkeypatch):
    # SKU boundary: match H20 / H20-3e, never H200 / H100.
    assert recurrent_module._H20_NAME.search("NVIDIA H20")
    assert recurrent_module._H20_NAME.search("NVIDIA H20-3e")
    assert not recurrent_module._H20_NAME.search("NVIDIA H200")
    assert not recurrent_module._H20_NAME.search("NVIDIA H200 NVL")
    assert not recurrent_module._H20_NAME.search("NVIDIA H100 80GB HBM3")

    for flag in ("_is_hip", "_is_gfx95", "_is_sm103", "_is_sm107", "_is_sm120"):
        monkeypatch.setattr(recurrent_module, flag, False)
    monkeypatch.setattr(recurrent_module, "_is_sm90", True)
    monkeypatch.setattr(recurrent_module, "_is_h20", lambda: True)

    # BF16 state: BV=4 below N*HV=64, BV=16 from N*HV=64 through N=64.
    assert _select_recurrent_launch_config(
        1, 16, 32, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (4, 1)
    assert _select_recurrent_launch_config(
        2, 16, 32, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (16, 1)
    assert _select_recurrent_launch_config(
        16, 16, 32, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (16, 1)
    assert _select_recurrent_launch_config(
        4, 8, 16, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (16, 1)
    assert _select_recurrent_launch_config(
        65, 16, 32, 128, 128, False, True, state_dtype=torch.bfloat16
    ) == (32, 1)
    # FP32 state: BV=4 below N*HV=128, BV=8 from N*HV=128 through N=64.
    assert _select_recurrent_launch_config(
        2, 16, 32, 128, 128, False, True, state_dtype=torch.float32
    ) == (4, 1)
    assert _select_recurrent_launch_config(
        4, 16, 32, 128, 128, False, True, state_dtype=torch.float32
    ) == (8, 1)
    assert _select_recurrent_launch_config(
        64, 4, 8, 128, 128, False, True, state_dtype=torch.float32
    ) == (8, 1)
    # Untuned / missing state dtypes (e.g. FP16, None) keep the existing BV=4 launch.
    assert _select_recurrent_launch_config(
        16, 16, 32, 128, 128, False, True, state_dtype=torch.float16
    ) == (4, 1)
    assert _select_recurrent_launch_config(
        64, 16, 32, 128, 128, False, True, state_dtype=torch.float16
    ) == (4, 1)
    assert _select_recurrent_launch_config(
        16, 16, 32, 128, 128, False, True, state_dtype=None
    ) == (4, 1)
    # Non-verify and KDA paths remain unchanged.
    assert _select_recurrent_launch_config(
        16, 16, 32, 128, 128, False, False, state_dtype=torch.bfloat16
    ) == (32, 1)
    assert _select_recurrent_launch_config(
        16, 16, 32, 128, 128, True, True, state_dtype=torch.bfloat16
    ) == (32, 1)


class _KernelLaunchSpy:
    """Wrap the Triton kernel to record the actual (BV, num_warps) launched."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.launches: list[tuple[int, int]] = []

    def __getitem__(self, grid):
        launcher = self._kernel[grid]

        def _wrapped(*args, **kwargs):
            self.launches.append((kwargs["BV"], kwargs["num_warps"]))
            return launcher(*args, **kwargs)

        return _wrapped


@_requires_sm90
@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
@pytest.mark.parametrize("N", [1, 3, 16, 64])
@pytest.mark.parametrize("T", [4, 16])
@pytest.mark.parametrize("H,HV", [(16, 32), (4, 16)])
@pytest.mark.parametrize("tree", [False, True])
def test_sm90_verify_launch_is_bit_exact(
    N: int, T: int, H: int, HV: int, tree: bool, monkeypatch
):
    """The tuned SM90 verify launch matches BV=4 and BV=32 bit for bit."""
    K = V = 128
    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)
    retrieve_parent_token = None
    if tree:
        # Random draft tree: token i > 0 reads the cached state of an earlier token.
        steps = torch.arange(T, device="cuda")
        retrieve_parent_token = (torch.rand(N, T, device="cuda") * steps).long()
        retrieve_parent_token[:, 0] = -1

    orig_kernel = recurrent_module.fused_sigmoid_gating_delta_rule_update_kernel

    def run(launch_config):
        spy = _KernelLaunchSpy(orig_kernel)
        monkeypatch.setattr(
            recurrent_module, "fused_sigmoid_gating_delta_rule_update_kernel", spy
        )
        monkeypatch.setattr(
            recurrent_module, "_select_recurrent_launch_config", launch_config
        )
        buffer = torch.zeros(N, T, HV, V, K, dtype=torch.float32, device="cuda")
        out = run_fused_mtp(
            *inputs,
            state.clone(),
            indices,
            cu_seqlens,
            disable_state_update=True,
            intermediate_states_buffer=buffer,
            intermediate_state_indices=indices,
            cache_steps=T,
            retrieve_parent_token=retrieve_parent_token,
        )
        return out, buffer, spy.launches

    out_tuned, states_tuned, tuned_launches = run(_select_recurrent_launch_config)
    out_bv4, states_bv4, _ = run(lambda *args, **kwargs: (4, 1))
    out_default, states_default, _ = run(lambda *args, **kwargs: (32, 1))

    expected_launch = (
        (8, 1) if (recurrent_module._is_h20() and N * HV >= 128) else (4, 1)
    )
    assert tuned_launches == [expected_launch]
    assert torch.equal(out_tuned, out_bv4)
    assert torch.equal(states_tuned, states_bv4)
    assert torch.equal(out_tuned, out_default)
    assert torch.equal(states_tuned, states_default)


@_requires_sm90
@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
@pytest.mark.parametrize("N", [1, 2, 4, 16, 64])
@pytest.mark.parametrize("H,HV", [(16, 32), (8, 16)])
@pytest.mark.parametrize("tree", [False, True])
def test_h20_bf16_verify_launch_is_bit_exact(
    N: int, H: int, HV: int, tree: bool, monkeypatch
):
    """The H20 BF16-state verify tile (BV=16) matches BV=4 and BV=32 bit for bit."""
    T = 4
    K = V = 128
    (A_log, dt_bias, q, k, v, a, b), state_fp32, indices, cu_seqlens = _make_tensors(
        N, T, H, HV, K, V
    )
    state_bf16 = state_fp32.to(torch.bfloat16)
    retrieve_parent_token = None
    if tree:
        steps = torch.arange(T, device="cuda")
        retrieve_parent_token = (torch.rand(N, T, device="cuda") * steps).long()
        retrieve_parent_token[:, 0] = -1

    orig_kernel = recurrent_module.fused_sigmoid_gating_delta_rule_update_kernel

    def run(launch_config):
        spy = _KernelLaunchSpy(orig_kernel)
        monkeypatch.setattr(
            recurrent_module, "fused_sigmoid_gating_delta_rule_update_kernel", spy
        )
        monkeypatch.setattr(
            recurrent_module, "_select_recurrent_launch_config", launch_config
        )
        buffer = torch.zeros(N, T, HV, V, K, dtype=torch.bfloat16, device="cuda")
        out = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=state_bf16.clone(),
            initial_state_indices=indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            intermediate_states_buffer=buffer,
            intermediate_state_indices=indices,
            cache_steps=T,
            retrieve_parent_token=retrieve_parent_token,
            round_beta_to_input_dtype=True,
        )
        return out, buffer, spy.launches

    monkeypatch.setattr(recurrent_module, "_is_h20", lambda: True)
    out_h20, states_h20, h20_launches = run(_select_recurrent_launch_config)
    out_bv4, states_bv4, _ = run(lambda *args, **kwargs: (4, 1))
    out_bv32, states_bv32, _ = run(lambda *args, **kwargs: (32, 1))

    expected_launch = (16, 1) if N * HV >= 64 else (4, 1)
    assert h20_launches == [expected_launch]
    assert torch.equal(out_h20, out_bv4)
    assert torch.equal(states_h20, states_bv4)
    assert torch.equal(out_h20, out_bv32)
    assert torch.equal(states_h20, states_bv32)


@_requires_sm90
@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("N,H,HV", [(2, 16, 32), (4, 16, 32), (16, 8, 16)])
def test_h20_tuple_verify_launch_is_bit_exact(
    state_dtype: torch.dtype, N: int, H: int, HV: int, monkeypatch
):
    """Lossless tuple verify (u/k/g buffers) matches BV=4 and BV=32 bit for bit."""
    T = 4
    K = V = 128
    (A_log, dt_bias, q, k, v, a, b), state_fp32, indices, cu_seqlens = _make_tensors(
        N, T, H, HV, K, V
    )
    state = state_fp32.to(state_dtype)
    orig_kernel = recurrent_module.fused_sigmoid_gating_delta_rule_update_kernel

    def run(launch_config):
        spy = _KernelLaunchSpy(orig_kernel)
        monkeypatch.setattr(
            recurrent_module, "fused_sigmoid_gating_delta_rule_update_kernel", spy
        )
        monkeypatch.setattr(
            recurrent_module, "_select_recurrent_launch_config", launch_config
        )
        u_buf = torch.zeros(N, T, HV, V, dtype=torch.float32, device="cuda")
        k_buf = torch.zeros(N, T, HV, K, dtype=torch.float32, device="cuda")
        g_buf = torch.zeros(N, T, HV, dtype=torch.float32, device="cuda")
        out = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=state.clone(),
            initial_state_indices=indices,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            intermediate_states_buffer=None,
            intermediate_state_indices=indices,
            cache_steps=T,
            round_beta_to_input_dtype=(state_dtype == torch.bfloat16),
            u_states_buffer=u_buf,
            k_states_buffer=k_buf,
            g_states_buffer=g_buf,
        )
        return (out, u_buf, k_buf, g_buf), spy.launches

    monkeypatch.setattr(recurrent_module, "_is_h20", lambda: True)
    res_h20, h20_launches = run(_select_recurrent_launch_config)
    res_bv4, _ = run(lambda *args, **kwargs: (4, 1))
    res_bv32, _ = run(lambda *args, **kwargs: (32, 1))

    if state_dtype == torch.bfloat16:
        expected_launch = (16, 1) if N * HV >= 64 else (4, 1)
    else:
        expected_launch = (8, 1) if N * HV >= 128 else (4, 1)
    assert h20_launches == [expected_launch]
    for t_h20, t_bv4, t_bv32 in zip(res_h20, res_bv4, res_bv32):
        assert torch.equal(t_h20, t_bv4)
        assert torch.equal(t_h20, t_bv32)


_requires_sm120 = pytest.mark.skipif(
    torch.version.hip is not None or get_device_sm() != 120,
    reason="requires SM120",
)


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
def test_sm120_verify_launch_config_is_narrow(monkeypatch):
    assert recurrent_module._is_sm120 == (
        torch.version.hip is None and get_device_sm() == 120
    )
    for flag in ("_is_hip", "_is_gfx95", "_is_sm90", "_is_sm103", "_is_sm107"):
        monkeypatch.setattr(recurrent_module, flag, False)
    monkeypatch.setattr(recurrent_module, "_is_sm120", True)
    # Lossless tuple verify (dense_verify=False): narrow tiles through N<=64.
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, False, True) == (8, 1)
    assert _select_recurrent_launch_config(16, 16, 48, 128, 128, False, True) == (8, 1)
    assert _select_recurrent_launch_config(17, 16, 32, 128, 128, False, True) == (16, 1)
    assert _select_recurrent_launch_config(64, 4, 8, 128, 128, False, True) == (16, 1)
    assert _select_recurrent_launch_config(65, 16, 32, 128, 128, False, True) == (32, 1)
    # Dense snapshot / tree verify (dense_verify=True): BV=8 only for small
    # grids (N*HV <= 64).
    assert _select_recurrent_launch_config(
        1, 16, 32, 128, 128, False, True, dense_verify=True
    ) == (8, 1)
    assert _select_recurrent_launch_config(
        2, 16, 32, 128, 128, False, True, dense_verify=True
    ) == (8, 1)
    assert _select_recurrent_launch_config(
        1, 16, 48, 128, 128, False, True, dense_verify=True
    ) == (8, 1)
    assert _select_recurrent_launch_config(
        8, 4, 8, 128, 128, False, True, dense_verify=True
    ) == (8, 1)
    assert _select_recurrent_launch_config(
        9, 4, 8, 128, 128, False, True, dense_verify=True
    ) == (32, 1)
    assert _select_recurrent_launch_config(
        4, 16, 32, 128, 128, False, True, dense_verify=True
    ) == (32, 1)
    assert _select_recurrent_launch_config(
        8, 16, 48, 128, 128, False, True, dense_verify=True
    ) == (32, 1)
    assert _select_recurrent_launch_config(
        32, 16, 32, 128, 128, False, True, dense_verify=True
    ) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, False, False) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 128, 128, True, True) == (32, 1)
    assert _select_recurrent_launch_config(1, 16, 32, 64, 64, False, True) == (32, 1)


@_requires_sm120
@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
@pytest.mark.parametrize("N", [1, 3, 16, 64])
@pytest.mark.parametrize("T", [4, 16])
@pytest.mark.parametrize("H,HV", [(16, 32), (16, 48)])
@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_sm120_verify_launch_is_bit_exact(
    N: int,
    T: int,
    H: int,
    HV: int,
    tree: bool,
    state_dtype: torch.dtype,
    monkeypatch,
):
    """The tuned SM120 verify launch matches BV=32 bit for bit on FP32 and BF16."""
    K = V = 128
    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)
    state = state.to(state_dtype)
    retrieve_parent_token = None
    if tree:
        steps = torch.arange(T, device="cuda")
        retrieve_parent_token = (torch.rand(N, T, device="cuda") * steps).long()
        retrieve_parent_token[:, 0] = -1

    def run(launch_config, *, tuple_cache=False):
        monkeypatch.setattr(
            recurrent_module, "_select_recurrent_launch_config", launch_config
        )
        if tuple_cache:
            u_buf = torch.zeros(N, T, HV, V, dtype=torch.float32, device="cuda")
            k_buf = torch.zeros(N, T, HV, K, dtype=torch.float32, device="cuda")
            g_buf = torch.zeros(N, T, HV, dtype=torch.float32, device="cuda")
            out = run_fused_mtp(
                *inputs,
                state.clone(),
                indices,
                cu_seqlens,
                disable_state_update=True,
                intermediate_state_indices=indices,
                cache_steps=T,
                u_states_buffer=u_buf,
                k_states_buffer=k_buf,
                g_states_buffer=g_buf,
            )
            return out, (u_buf, k_buf, g_buf)
        buffer = torch.zeros(N, T, HV, V, K, dtype=state_dtype, device="cuda")
        out = run_fused_mtp(
            *inputs,
            state.clone(),
            indices,
            cu_seqlens,
            disable_state_update=True,
            intermediate_states_buffer=buffer,
            intermediate_state_indices=indices,
            cache_steps=T,
            retrieve_parent_token=retrieve_parent_token,
        )
        return out, buffer

    seen_calls = []

    def spy_select(*args, **kwargs):
        cfg = _select_recurrent_launch_config(*args, **kwargs)
        seen_calls.append((kwargs.get("dense_verify"), cfg))
        return cfg

    out_tuned, states_tuned = run(spy_select)
    out_default, states_default = run(lambda *args, **kwargs: (32, 1))

    expected_dense_bv = 8 if N * HV <= 64 else 32
    assert seen_calls[-1] == (True, (expected_dense_bv, 1))
    assert torch.equal(out_tuned, out_default)
    assert torch.equal(states_tuned, states_default)

    if not tree:
        expected_tuple_bv = 8 if N <= 16 else 16
        out_u_tuned, tuples_tuned = run(spy_select, tuple_cache=True)
        assert seen_calls[-1] == (False, (expected_tuple_bv, 1))
        out_u_default, tuples_default = run(
            lambda *args, **kwargs: (32, 1), tuple_cache=True
        )
        assert torch.equal(out_u_tuned, out_u_default)
        assert torch.equal(out_u_tuned, out_tuned)
        for a_buf, b_buf in zip(tuples_tuned, tuples_default):
            assert torch.equal(a_buf, b_buf)


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
@pytest.mark.parametrize("N", [1, 16, 128])
def test_mtp_single_step_decode(N: int):
    """Verify MTP kernel matches reference for T=1 (decode scenario)."""
    T = 1
    H, HV, K, V = 16, 32, 128, 128

    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)

    state_ref = state.clone()
    state_fused = state.clone()

    out_ref = run_reference(
        *inputs, state_ref, indices, cu_seqlens, disable_state_update=False
    )
    out_fused = run_fused_mtp(
        *inputs, state_fused, indices, cu_seqlens, disable_state_update=False
    )

    torch.testing.assert_close(out_ref, out_fused, rtol=1e-2, atol=1e-2)

    # Also verify states match after update
    state_diff = (state_ref.float() - state_fused.float()).abs()
    state_max_diff = state_diff.max().item()
    state_fail_rate = (state_diff > 0.1).float().mean().item() * 100
    print(
        f"  single_step state N={N}: max_diff={state_max_diff:.2e}, "
        f"fail_rate={state_fail_rate:.2f}%"
    )
    assert state_fail_rate < 0.01, f"State mismatch: fail_rate={state_fail_rate:.2f}%"


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernels not available")
def test_verify_scratch_pitch_uses_allocated_steps():
    # Gear below the allocated step dim must not spill into the neighbor block.
    N, T, ALLOCATED = 2, 4, 8
    H, HV, K, V = 16, 32, 128, 128

    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)
    buffer = torch.full(
        (N + 1, ALLOCATED, HV, V, K), float("nan"), dtype=torch.float32, device="cuda"
    )

    run_fused_mtp(
        *inputs,
        state,
        indices,
        cu_seqlens,
        disable_state_update=True,
        intermediate_states_buffer=buffer,
        intermediate_state_indices=indices,
        cache_steps=T,
    )

    assert not torch.isnan(buffer[:N, :T]).any()
    assert torch.isnan(buffer[N:]).all()
    assert torch.isnan(buffer[:N, T:]).all()


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
def test_pp_spec_padded_entry_writes_no_request_row():
    """A padded verify entry must not write a scratch row a request holds."""
    from sglang.srt.layers.attention.linear import utils as linear_utils

    pool_size, T = 3, 4
    H, HV, K, V = 16, 32, 128, 128
    inputs, state, indices, cu_seqlens = _make_tensors(2, T, H, HV, K, V)
    indices[1] = -1  # the second entry pads the batch
    req_pool_indices = torch.tensor([1, 0], dtype=torch.int64, device="cuda")
    # one scratch row per request row (1..pool_size) plus row 0
    buffer = torch.full(
        (pool_size + 1, T, HV, V, K), float("nan"), dtype=torch.float32, device="cuda"
    )
    with patch.object(linear_utils, "pp_spec_stable_rows_enabled", return_value=True):
        scratch = linear_utils.select_verify_intermediate_state_indices(
            None, req_pool_indices, indices >= 0, pool_size
        )

    run_fused_mtp(
        *inputs,
        state,
        indices,
        cu_seqlens,
        disable_state_update=True,
        intermediate_states_buffer=buffer,
        intermediate_state_indices=scratch,
        cache_steps=T,
    )

    assert not torch.isnan(buffer[1]).any()
    assert torch.isnan(buffer[2:]).all()


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
def test_verify_scratch_in_padded_request_entry():
    """Verify scratch that is one part of a multi-layer request entry, whose
    pitch is padded to whole states, is written at arbitrary rows exactly as a
    contiguous scratch; a pitch that is not whole states is refused."""
    from sglang.srt.mem_cache.kv.decl import TensorPartDecl
    from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout

    N, T, ALLOCATED, units, layer = 3, 4, 5, 6, 1
    H, HV, K, V = 4, 8, 128, 128
    state_bytes = HV * V * K * 4
    inputs, state, indices, cu_seqlens = _make_tensors(N, T, H, HV, K, V)
    indices[1] = -1  # a padded entry, whose scratch row is the row-0 sink
    rows = torch.tensor([4, 0, 2], dtype=torch.int32, device="cuda")

    def layout(pitch_multiple):
        return TensorEntryLayout(
            (
                TensorPartDecl(
                    name="ssm",
                    shape=(ALLOCATED, HV, V, K),
                    dtype=torch.float32,
                    layer_ids=(0, 1),
                ),
                TensorPartDecl(
                    name="conv",
                    shape=(T, 3, 40),
                    dtype=torch.bfloat16,
                    layer_ids=(0, 1),
                ),
            ),
            pitch_multiple=pitch_multiple,
        )

    def verify(buffer):
        run_fused_mtp(
            *inputs,
            state,
            indices,
            cu_seqlens,
            disable_state_update=True,
            intermediate_states_buffer=buffer,
            intermediate_state_indices=rows,
            cache_steps=T,
        )

    padded = layout(state_bytes)
    raw = torch.zeros(units * padded.entry_bytes, dtype=torch.uint8, device="cuda")
    scratch = padded.views(raw, units)["ssm"][layer]
    assert scratch.stride(0) > ALLOCATED * HV * V * K
    contiguous = torch.zeros(units, ALLOCATED, HV, V, K, device="cuda")
    raw_before = raw.clone()

    verify(scratch)
    verify(contiguous)

    live = [0, 2]
    assert torch.equal(scratch[rows[live].long()], contiguous[rows[live].long()])
    written = torch.zeros_like(raw, dtype=torch.bool)
    base = scratch.storage_offset() * 4
    for row in (0, *rows[live].tolist()):
        start = base + row * scratch.stride(0) * 4
        written[start : start + T * state_bytes] = True
    assert torch.equal(raw[~written], raw_before[~written])

    unpadded = layout(1)
    assert unpadded.entry_bytes % state_bytes
    raw = torch.zeros(units * unpadded.entry_bytes, dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError, match="whole number"):
        verify(unpadded.views(raw, units)["ssm"][layer])


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
@pytest.mark.parametrize("is_kda", [False, True])
def test_verify_scratch_rows_past_int32_elements(is_kda):
    """KDA and GDN verify write request-unit scratch whose rows are a whole entry
    apart, the last starting past 2**31 elements, at units that are neither batch
    positions nor state slots; a padded request writes the sink unit 0."""
    if torch.cuda.mem_get_info()[0] < 14 * 2**30:
        pytest.skip("needs 14 GiB of free device memory")
    torch.manual_seed(0)
    N, T, H, HV, K, V, rows = 3, 4, 2, 2, 128, 128, 4
    state_elems = HV * K * V
    entry = ((2**31 // (rows - 1)) // state_elems + 1) * state_elems
    gate_shape = (HV, K) if is_kda else (HV,)
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(*gate_shape, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(1, N * T, *gate_shape, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(1, N * T, HV, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(1, N * T, H, K, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, N * T, H, K, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, N * T, HV, V, dtype=torch.bfloat16, device="cuda")
    state = torch.randn(rows, HV, K, V, device="cuda")
    slots = torch.tensor([2, 0, -1], dtype=torch.int32, device="cuda")
    units = torch.tensor([1, 3, 0], dtype=torch.int32, device="cuda")
    cu_seqlens = torch.arange(0, N * T + 1, T, dtype=torch.int32, device="cuda")

    def verify(buffer):
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=state,
            initial_state_indices=slots,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=is_kda,
            disable_state_update=True,
            intermediate_states_buffer=buffer,
            intermediate_state_indices=units,
            cache_steps=T,
        )

    compact = torch.zeros(rows, T, HV, K, V, device="cuda")
    expected = verify(compact)
    raw = torch.zeros(rows * entry, device="cuda")
    scratch = raw.as_strided((rows, T, HV, K, V), (entry, state_elems, K * V, V, 1))
    assert 3 * scratch.stride(0) > 2**31
    out = verify(scratch)

    live = 2 * T
    assert torch.equal(out[:, :live], expected[:, :live])
    for unit in (1, 3):
        assert torch.equal(scratch[unit], compact[unit])


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
def test_fused_recurrent_update_strided_state_pool():
    """A strided state pool is updated in place and matches a contiguous pool."""
    from sglang.srt.mem_cache.kv.decl import TensorPartDecl
    from sglang.srt.mem_cache.kv.layout.state import state_entry_layout

    # Jet-Nemotron-2B, as JetNemotronConfig.mamba2_cache_params builds it.
    H, K = 12, 96
    V = 2 * K
    conv_shape = (H * V + 2 * H * K, 4 - 1)
    temporal_shape = (H, V, K)  # (num_heads, head_dim, state_size)
    num_layers, layer = 4, 2
    num_slots = 9  # slot 0 reserved
    slots = torch.tensor([3, 6, 8], dtype=torch.int32, device="cuda")

    layers = tuple(range(num_layers))
    layout = state_entry_layout(
        (
            TensorPartDecl(
                name="conv.0",
                shape=conv_shape,
                dtype=torch.bfloat16,
                layer_ids=layers,
                slice_axis=0,
            ),
            TensorPartDecl(
                name="temporal",
                shape=temporal_shape,
                dtype=torch.float32,
                layer_ids=layers,
                slice_axis=0,
            ),
        )
    )
    raw = torch.zeros(num_slots * layout.entry_bytes, dtype=torch.uint8, device="cuda")
    views = layout.views(raw, num_slots, entry_bytes=layout.entry_bytes)
    strided_pool = views["temporal"][layer]
    contiguous_pool = torch.zeros(
        num_slots, *temporal_shape, dtype=torch.float32, device="cuda"
    )

    # Slots strided apart, each slot's block contiguous.
    assert not strided_pool.is_contiguous()
    assert strided_pool.stride(0) > H * V * K
    assert strided_pool[0].is_contiguous()

    # A non-zero initial state, so the kernel must also read the pool.
    torch.manual_seed(20261127)
    init_state = torch.randn(
        len(slots), *temporal_shape, dtype=torch.float32, device="cuda"
    )
    strided_pool[slots] = init_state
    contiguous_pool[slots] = init_state

    A_log = torch.rand(H, device="cuda") * 1.5
    dt_bias = torch.randn(H, device="cuda") * 0.5
    scale = K**-0.5

    def run_step(pool, lens):
        cu = torch.tensor(
            [0, *torch.tensor(lens).cumsum(0).tolist()],
            dtype=torch.int64,
            device="cuda",
        )
        total = int(cu[-1])
        q = torch.nn.functional.silu(
            torch.randn(total, H, K, device="cuda", dtype=torch.bfloat16)
        )
        k = torch.nn.functional.silu(
            torch.randn(total, H, K, device="cuda", dtype=torch.bfloat16)
        )
        v = torch.randn(total, H, V, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(total, H, device="cuda", dtype=torch.bfloat16)
        g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
        beta = torch.sigmoid(torch.randn(total, H, device="cuda", dtype=torch.bfloat16))
        return fused_recurrent_gated_delta_rule_update(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            scale=scale,
            initial_state_source=pool,
            initial_state_indices=slots,
            # Jet passes int64 query_start_loc as cu_seqlens.
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
        )

    for step, lens in enumerate(((5, 3, 7), (1, 1, 1))):
        raw_before = raw.clone()
        strided_before = strided_pool.clone()
        contiguous_before = contiguous_pool.clone()
        other_layers_before = {
            other: views["temporal"][other].clone()
            for other in range(num_layers)
            if other != layer
        }
        other_slots = [s for s in range(num_slots) if s not in slots.tolist()]

        torch.manual_seed(100 + step)
        out_strided = run_step(strided_pool, lens)
        torch.manual_seed(100 + step)
        out_contiguous = run_step(contiguous_pool, lens)

        torch.testing.assert_close(out_strided, out_contiguous, rtol=1e-2, atol=1e-2)
        # Updated in place, not in a copy.
        assert not torch.equal(strided_pool[slots], strided_before[slots])
        torch.testing.assert_close(
            strided_pool[slots],
            contiguous_pool[slots],
            rtol=1e-5,
            atol=1e-5,
        )
        # Nothing else in the arena changes.
        assert torch.equal(strided_pool[other_slots], strided_before[other_slots])
        assert torch.equal(contiguous_pool[other_slots], contiguous_before[other_slots])
        for other, before in other_layers_before.items():
            assert torch.equal(views["temporal"][other], before)
        mask = torch.ones_like(raw, dtype=torch.bool)
        base = strided_pool.storage_offset() * 4
        for s in slots.tolist():
            start = base + s * strided_pool.stride(0) * 4
            mask[start : start + H * V * K * 4] = False
        assert torch.equal(raw[mask], raw_before[mask])


@pytest.mark.skipif(not KERNELS_AVAILABLE, reason="Kernel not available")
def test_fused_recurrent_update_rejects_unpacked_state_slots():
    """A slot whose state is not contiguous cannot be updated in place."""
    H, K, V = 2, 4, 8
    pool = torch.zeros(3, H, K, V, dtype=torch.float32, device="cuda")
    unpacked = pool.transpose(2, 3)
    assert not unpacked[0].is_contiguous()
    kwargs = dict(
        q=torch.zeros(1, 1, H, K, device="cuda", dtype=torch.bfloat16),
        k=torch.zeros(1, 1, H, K, device="cuda", dtype=torch.bfloat16),
        v=torch.zeros(1, 1, H, V, device="cuda", dtype=torch.bfloat16),
        g=torch.zeros(1, 1, H, device="cuda", dtype=torch.float32),
        beta=torch.zeros(1, 1, H, device="cuda", dtype=torch.bfloat16),
        initial_state_source=unpacked,
        initial_state_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
    )
    with pytest.raises(ValueError, match="updated in place"):
        fused_recurrent_gated_delta_rule_update(**kwargs)
    assert torch.count_nonzero(pool) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
