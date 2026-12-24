"""The FlashInfer SM103 mhc_pre route: token-count gate, feature detection, kill switch, numerics."""

import sys
import types
from contextlib import nullcontext

import pytest
import torch

import sglang.kernels.ops.layernorm.mhc as mhc
from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# The only GB300 stage that runs per PR; the real-kernel tests need the device.
register_cuda_ci(est_time=180, stage="base-c", runner_config="4-gpu-gb300")

HC_MULT = 4
HIDDEN = 4096
SCALARS = dict(
    rms_eps=1e-5,
    hc_pre_eps=1e-6,
    hc_sinkhorn_eps=1e-6,
    hc_post_mult_value=2.0,
    sinkhorn_repeat=20,
)


@pytest.fixture
def single_process(monkeypatch):
    """Single-process kernel test: no TP group, no symmetric-memory pool."""
    from sglang.srt.runtime_context import get_parallel

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    monkeypatch.setattr(mhc, "use_symmetric_memory", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(mhc, "is_allocation_symmetric", lambda: False)
    monkeypatch.setattr(mhc, "_FLASHINFER_MHC_PRE_RUNTIME_DISABLED", False)
    with get_parallel().override(tp_group=None):
        yield


def _inputs(num_tokens, hidden_size=HIDDEN, residual_scale=0.1):
    torch.manual_seed(0)
    device = torch.device("cuda")
    mix = 2 * HC_MULT + HC_MULT * HC_MULT
    residual = (
        torch.randn(
            num_tokens, HC_MULT, hidden_size, device=device, dtype=torch.bfloat16
        )
        * residual_scale
    )
    fn = (
        torch.randn(mix, HC_MULT * hidden_size, device=device, dtype=torch.float32)
        * 0.01
    )
    scale = torch.tensor([0.5, 0.25, 0.25], device=device, dtype=torch.float32)
    base = torch.zeros(mix, device=device, dtype=torch.float32)
    norm_weight = (
        torch.rand(hidden_size, device=device, dtype=torch.float32) + 0.5
    ).bfloat16()
    return residual, fn, scale, base, norm_weight


class _ReportedArch:
    """The local arch with only the SM103 answer overridden."""

    def __init__(self, is_sm103):
        self._real = current_arch()
        self._is_sm103 = is_sm103
        self.num_sms = self._real.num_sms

    def is_sm(self, major, minor=None):
        if (major, minor) == (10, 3):
            return self._is_sm103
        return self._real.is_sm(major, minor)


def _fake_flashinfer(monkeypatch, with_norm_arguments):
    """Install a stand-in ``flashinfer.mhc`` and report the local GPU as a GB300."""
    if with_norm_arguments:

        def mhc_pre(
            residual, fn, hc_scale, hc_base, backend="auto", norm_weight=None,
            norm_eps=1e-6, **kwargs,
        ):  # fmt: skip
            num_tokens = residual.shape[0]
            return (
                residual.new_zeros((num_tokens, HC_MULT, 1), dtype=torch.float32),
                residual.new_zeros((num_tokens, HC_MULT, HC_MULT), dtype=torch.float32),
                residual.new_zeros((num_tokens, residual.shape[-1])),
            )

    else:

        def mhc_pre(residual, fn, hc_scale, hc_base, backend="auto", **kwargs):
            raise AssertionError("FlashInfer without the norm arguments was called")

    module = types.ModuleType("flashinfer.mhc")
    module.mhc_pre = mhc_pre
    monkeypatch.setitem(sys.modules, "flashinfer.mhc", module)
    monkeypatch.setattr(mhc, "current_arch", lambda: _ReportedArch(True))
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda *a: mhc._FLASHINFER_MHC_PRE_DEVICE_NAME
    )
    mhc._flashinfer_mhc_pre_fn.cache_clear()
    monkeypatch.setattr(mhc, "_FLASHINFER_MHC_PRE_MODULE_BUILT", False)


@pytest.fixture(autouse=True)
def _reset_feature_cache():
    yield
    mhc._flashinfer_mhc_pre_fn.cache_clear()


@pytest.mark.parametrize(
    "num_tokens,routed",
    [(576, True), (577, False), (2047, False), (2048, True),
     (16384, True), (16385, False)],
)  # fmt: skip
def test_token_count_gate_boundaries(monkeypatch, single_process, num_tokens, routed):
    _fake_flashinfer(monkeypatch, with_norm_arguments=True)
    residual = torch.empty(num_tokens, HC_MULT, HIDDEN, dtype=torch.bfloat16)
    assert mhc._use_flashinfer_mhc_pre(residual) is routed


def test_other_geometry_kill_switch_and_old_flashinfer_stay_on_tilelang(
    monkeypatch, single_process
):
    _fake_flashinfer(monkeypatch, with_norm_arguments=True)
    eligible = torch.empty(8, HC_MULT, HIDDEN, dtype=torch.bfloat16)
    assert mhc._use_flashinfer_mhc_pre(eligible)
    assert not mhc._use_flashinfer_mhc_pre(
        torch.empty(8, HC_MULT, 7168, dtype=torch.bfloat16)
    )
    with envs.SGLANG_OPT_USE_FLASHINFER_MHC_PRE_SM103.override(False):
        assert not mhc._use_flashinfer_mhc_pre(eligible)

    # Each block below changes one condition from the routed state above.
    monkeypatch.setattr(mhc, "current_arch", lambda: _ReportedArch(False))
    mhc._flashinfer_mhc_pre_fn.cache_clear()
    assert not mhc._use_flashinfer_mhc_pre(eligible)

    _fake_flashinfer(monkeypatch, with_norm_arguments=False)
    assert mhc._flashinfer_mhc_pre_fn() is None
    assert not mhc._use_flashinfer_mhc_pre(eligible)


def test_other_sm103_device_stays_on_tilelang(monkeypatch, single_process):
    """The gate was measured on GB300; another SM103 device is not routed."""
    _fake_flashinfer(monkeypatch, with_norm_arguments=True)
    eligible = torch.empty(8, HC_MULT, HIDDEN, dtype=torch.bfloat16)
    assert mhc._use_flashinfer_mhc_pre(eligible)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA B300 SXM6 AC")
    mhc._flashinfer_mhc_pre_fn.cache_clear()
    assert mhc._flashinfer_mhc_pre_fn() is None
    assert not mhc._use_flashinfer_mhc_pre(eligible)


@pytest.mark.parametrize(
    "error,latches",
    [(ValueError("cannot serve"), True), (torch.OutOfMemoryError("oom"), False)],
)
def test_dispatch_latches_off_on_failure_except_oom(
    monkeypatch, single_process, error, latches
):
    """Out of memory falls back for that call only; any other error latches."""
    _fake_flashinfer(monkeypatch, with_norm_arguments=True)
    monkeypatch.setattr(mhc, "is_dsa_prefill_cp_interleave", lambda: False)
    residual, fn, scale, base, norm_weight = _inputs(8)
    kwargs = dict(
        fn=fn, hc_scale=scale, hc_base=base, norm_weight=norm_weight, norm_eps=1e-5,
        **SCALARS,
    )  # fmt: skip

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(mhc, "_flashinfer_mhc_pre_fn", lambda: broken)
    assert mhc._use_flashinfer_mhc_pre(residual)
    post_mix, comb_mix, layer_input, norm_fused = mhc._mhc_pre_dispatch(
        residual=residual, **kwargs
    )
    assert mhc._FLASHINFER_MHC_PRE_RUNTIME_DISABLED is latches
    assert mhc._use_flashinfer_mhc_pre(residual) is not latches
    assert norm_fused and torch.isfinite(layer_input.float()).all()


def _flashinfer_serves_sm103():
    if not torch.cuda.is_available():
        return False
    mhc._flashinfer_mhc_pre_fn.cache_clear()
    return mhc._flashinfer_mhc_pre_fn() is not None


def _assert_route_matches_tilelang(monkeypatch, residual_scale, num_tokens, **eps):
    if not _flashinfer_serves_sm103():
        pytest.skip(
            "requires SM103 and a FlashInfer mhc_pre with runtime norm arguments"
        )
    monkeypatch.setattr(mhc, "is_dsa_prefill_cp_interleave", lambda: False)
    # Cleared so the assertion below is about this call, not an earlier one.
    monkeypatch.setattr(mhc, "_FLASHINFER_MHC_PRE_MODULE_BUILT", False)
    residual, fn, scale, base, norm_weight = _inputs(
        num_tokens, residual_scale=residual_scale
    )
    kwargs = dict(
        residual=residual, fn=fn, hc_scale=scale, hc_base=base,
        norm_weight=norm_weight, **{**SCALARS, "norm_eps": 1e-5, **eps},
    )  # fmt: skip
    with envs.SGLANG_OPT_USE_FLASHINFER_MHC_PRE_SM103.override(False):
        post_ref, comb_ref, layer_ref, _ = mhc._mhc_pre_dispatch(**kwargs)
    post_mix, comb_mix, layer_input, norm_fused = mhc._mhc_pre_dispatch(**kwargs)
    assert norm_fused and mhc._FLASHINFER_MHC_PRE_MODULE_BUILT
    assert not mhc._FLASHINFER_MHC_PRE_RUNTIME_DISABLED
    assert layer_input.shape == layer_ref.shape and layer_input.dtype == layer_ref.dtype
    torch.testing.assert_close(post_mix, post_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(comb_mix, comb_ref, atol=1e-3, rtol=1e-3)
    close = torch.isclose(layer_input.float(), layer_ref.float(), atol=2e-2, rtol=2e-2)
    assert close.float().mean().item() >= 0.995


@pytest.mark.parametrize("num_tokens", [1, 8, 37, 64, 100, 300, 576, 2048, 3000])
def test_flashinfer_route_matches_tilelang(monkeypatch, single_process, num_tokens):
    """Normalized layer_input within the mixed-precision tolerance of the TileLang path."""
    _assert_route_matches_tilelang(monkeypatch, 0.1, num_tokens)


@pytest.mark.parametrize("num_tokens", [8, 300, 2048])
@pytest.mark.parametrize("rms_eps,norm_eps", [(1e-5, 1e-6), (1e-6, 1e-5)])
def test_flashinfer_route_passes_each_eps(
    monkeypatch, single_process, num_tokens, rms_eps, norm_eps
):
    """Residual mean square near both eps values, which differ from each other,
    so a swapped or dropped rms_eps / norm_eps moves the outputs past tolerance."""
    _assert_route_matches_tilelang(
        monkeypatch, 1e-3, num_tokens, rms_eps=rms_eps, norm_eps=norm_eps
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
