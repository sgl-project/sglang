import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DType = deepep.DispatcherOutputDtype
Normal = deepep._DeepEPDispatcherImplNormal


def make_dispatcher(dtype):
    with (
        patch.object(deepep, "use_deepep", True),
        patch.object(deepep, "get_deepep_output_dtype", return_value=dtype),
    ):
        return Normal(
            async_finish=False,
            group=None,
            router_topk=1,
            permute_fusion=False,
            num_experts=2,
            num_local_experts=2,
            hidden_size=2,
            params_dtype=torch.bfloat16,
            deepep_mode=deepep.DeepEPMode.NORMAL,
        )


def dispatch_with(dispatch, dtype, arch35):
    x = torch.zeros(1, 2)
    with (
        patch.object(deepep, "_is_npu", True),
        patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=arch35
        ),
        patch.object(deepep, "get_global_expert_distribution_recorder"),
        patch.object(deepep, "_deepep_precompile_tp_barrier"),
        patch.object(
            deepep.DeepEPConfig,
            "get_instance",
            return_value=SimpleNamespace(normal_dispatch_config=None),
        ),
    ):
        dispatcher = make_dispatcher(dtype)
        dispatcher._get_buffer = lambda: SimpleNamespace(
            dispatch=dispatch, get_dispatch_layout=lambda *args, **kwargs: (None,) * 5
        )
        return dispatcher._dispatch_core(x, x, x, None)


@pytest.mark.parametrize("arch35", [False, True])
def test_flag_api_switches_from_int8_target_to_bf16_draft(monkeypatch, arch35):
    key = "DEEP_NORMAL_MODE_USE_INT8_QUANT"
    monkeypatch.setenv(key, "1")
    dtypes = []

    def dispatch(*args, use_fp8=False, use_mxfp4=False, use_mxfp8=False, **kwargs):
        if use_fp8:
            dtypes.append("fp8" if arch35 else "int8")
        else:
            dtypes.append("int8" if os.environ.get(key) == "1" else "bf16")
        return (None,) * 6

    dispatch_with(dispatch, DType.INT8, arch35)
    assert os.environ[key] == "1"
    dispatch_with(dispatch, DType.BF16, arch35)
    assert os.environ[key] == "1"
    assert dtypes == ["int8", "bf16"]


def test_legacy_binding_restores_environment_on_failure(monkeypatch):
    key = "DEEP_NORMAL_MODE_USE_INT8_QUANT"
    monkeypatch.delenv(key, raising=False)

    def dispatch(*args, **kwargs):
        assert os.environ[key] == "1"
        raise ValueError("provider failure")

    dispatch.__signature__ = object()
    with pytest.raises(ValueError, match="provider failure"):
        dispatch_with(dispatch, DType.INT8, True)
    assert key not in os.environ


@pytest.mark.parametrize(
    "dtype,expected",
    [(DType.BF16, "bf16"), (DType.INT8, "int8"), (DType.FP8, "pertoken_fp8_e4m3")],
)
def test_quant_mode_receives_resolved_wire_dtype(monkeypatch, dtype, expected):
    key = "DEEP_NORMAL_MODE_USE_INT8_QUANT"
    monkeypatch.setenv(key, "user-value")

    def dispatch(*args, quant_mode=None, **kwargs):
        assert quant_mode == expected
        assert os.environ[key] == "user-value"
        return (None,) * 6

    dispatch_with(dispatch, dtype, True)


def test_cuda_omits_npu_options():
    dispatcher = make_dispatcher(DType.BF16)
    with patch.object(deepep, "_is_npu", False):
        assert dispatcher._get_quantization_kwargs(None) == {}


def test_legacy_binding_rejects_unadvertised_fp8_and_mxfp():
    def dispatch(*args, **kwargs):
        pytest.fail("unsupported wire format reached the native provider")

    dispatch.__signature__ = object()
    for dtype in (DType.FP8, DType.MXFP4, DType.MXFP8):
        with pytest.raises(RuntimeError, match="does not advertise"):
            dispatch_with(dispatch, dtype, True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
