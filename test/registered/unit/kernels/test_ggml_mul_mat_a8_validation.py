"""Validate K, row, and quant_type for the GGUF a8 matmul wrappers.

Covers #64149: ``ggml_mul_mat_a8`` / ``ggml_mul_mat_vec_a8`` forwarded their
arguments to the kernels unchecked. A K not a multiple of the 32-element
quant block silently returned all zeros, a ``row`` beyond ``weight.shape[0]``
read out of bounds into adjacent GPU memory, and an invalid ``quant_type``
silently returned all zeros instead of raising.

The tests load the AOT wrapper module directly from its source file so no CUDA
extension build is required, and stub ``torch.ops.sgl_kernel`` to observe that
the kernels are only launched for validated inputs.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_GGUF_SRC = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "kernels"
    / "aot"
    / "python"
    / "sgl_kernel"
    / "quantization"
    / "gguf.py"
)


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "_sgl_kernel_gguf_matmul_under_test", _GGUF_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    mmvq = Mock(return_value=torch.zeros(1))
    mmq = Mock(return_value=torch.zeros(1))
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(
            ggml_mul_mat_vec_a8=SimpleNamespace(default=mmvq),
            ggml_mul_mat_a8=SimpleNamespace(default=mmq),
        ),
        raising=False,
    )
    return module, mmvq, mmq


def _weight():
    return torch.randn(4, 64, dtype=torch.bfloat16)


def _x(k=64):
    return torch.randn(1, k, dtype=torch.bfloat16)


def test_mmq_rejects_invalid_quant_type(wrapper):
    module, mmvq, mmq = wrapper

    with pytest.raises(ValueError, match="unsupported GGML quant_type 99"):
        module.ggml_mul_mat_a8(_weight(), _x(), 99, 4)

    mmvq.assert_not_called()
    mmq.assert_not_called()


def test_mmvq_rejects_invalid_quant_type(wrapper):
    module, mmvq, mmq = wrapper

    with pytest.raises(ValueError, match="unsupported GGML quant_type 99"):
        module.ggml_mul_mat_vec_a8(_weight(), _x(), 99, 4)

    mmvq.assert_not_called()


def test_mmq_rejects_iq_only_type(wrapper):
    module, mmvq, mmq = wrapper

    # 16 (IQ2_XXS) is dispatched by the vec kernel but not by the MMQ kernel.
    with pytest.raises(ValueError, match="unsupported GGML quant_type 16"):
        module.ggml_mul_mat_a8(_weight(), _x(), 16, 4)

    mmq.assert_not_called()


def test_k_not_block_multiple_raises(wrapper):
    module, mmvq, mmq = wrapper

    with pytest.raises(ValueError, match="multiple of the 32-element"):
        module.ggml_mul_mat_a8(_weight(), _x(k=31), 2, 4)

    mmq.assert_not_called()


def test_vec_k_not_block_multiple_raises(wrapper):
    module, mmvq, mmq = wrapper

    with pytest.raises(ValueError, match="multiple of the 32-element"):
        module.ggml_mul_mat_vec_a8(_weight(), _x(k=33), 2, 4)

    mmvq.assert_not_called()


def test_row_beyond_weight_raises(wrapper):
    module, mmvq, mmq = wrapper

    with pytest.raises(ValueError, match=r"within \[1, 4\]"):
        module.ggml_mul_mat_a8(_weight(), _x(), 2, 12)

    mmq.assert_not_called()


def test_valid_mmq_launches(wrapper):
    module, mmvq, mmq = wrapper

    module.ggml_mul_mat_a8(_weight(), _x(), 2, 4)

    mmq.assert_called_once()
    assert mmq.call_args.args[2:] == (2, 4)


def test_valid_mmvq_launches(wrapper):
    module, mmvq, mmq = wrapper

    # IQ2_XXS (16) is legal for the vec kernel.
    module.ggml_mul_mat_vec_a8(_weight(), _x(), 16, 4)

    mmvq.assert_called_once()
    assert mmvq.call_args.args[2:] == (16, 4)
