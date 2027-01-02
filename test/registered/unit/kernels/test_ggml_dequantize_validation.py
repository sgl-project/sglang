"""Validate ``quant_type`` and declared shape for ``ggml_dequantize``.

Covers #64156: the wrapper forwarded both arguments to the kernel unchecked.
An invalid ``quant_type`` made ``ggml_get_to_cuda`` return nullptr and
SIGSEGV'd the host process, and declared ``M``/``N`` larger than the packed
weight can fill produced out-of-bounds reads with the declared shape. The
wrapper now rejects both with checked errors.

The tests load the AOT wrapper module directly from its source file so no CUDA
extension build is required, and stub ``torch.ops.sgl_kernel`` to observe that
the kernel is only launched for validated inputs.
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
        "_sgl_kernel_gguf_quant_under_test", _GGUF_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    recorder = Mock(return_value=torch.zeros(1))
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(ggml_dequantize=SimpleNamespace(default=recorder)),
        raising=False,
    )
    return module, recorder


def test_invalid_quant_type_raises_before_launch(wrapper):
    module, recorder = wrapper

    w = torch.randint(0, 255, (4, 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="unsupported GGML quant_type 99"):
        module.ggml_dequantize(w, 99, 4, 32, torch.bfloat16)

    recorder.assert_not_called()


def test_valid_enum_but_unsupported_type_raises(wrapper):
    module, recorder = wrapper

    # type 1 (F16) is a real GGML enum value but the CUDA dequantize kernel
    # has no dispatch arm for it.
    w = torch.randint(0, 255, (4, 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="unsupported GGML quant_type 1"):
        module.ggml_dequantize(w, 1, 4, 32, torch.bfloat16)

    recorder.assert_not_called()


def test_oversized_declared_shape_raises(wrapper):
    module, recorder = wrapper

    # Q8_0: row of 34 bytes holds 32 values; declaring 256x256 would read far
    # past the packed buffer.
    w = torch.randint(0, 255, (4, 34), dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"expected \(4, 32\)"):
        module.ggml_dequantize(w, 8, 256, 256, torch.bfloat16)

    recorder.assert_not_called()


def test_undersized_declared_shape_raises(wrapper):
    module, recorder = wrapper

    w = torch.randint(0, 255, (4, 34), dtype=torch.uint8)
    with pytest.raises(ValueError, match="does not match the packed"):
        module.ggml_dequantize(w, 8, 4, 16, torch.bfloat16)

    recorder.assert_not_called()


def test_non_block_multiple_row_raises(wrapper):
    module, recorder = wrapper

    w = torch.randint(0, 255, (4, 35), dtype=torch.uint8)
    with pytest.raises(ValueError, match="multiple of 34 bytes"):
        module.ggml_dequantize(w, 8, 4, 32, torch.bfloat16)

    recorder.assert_not_called()


def test_valid_q8_0_launches(wrapper):
    module, recorder = wrapper

    w = torch.randint(0, 255, (4, 34), dtype=torch.uint8)
    module.ggml_dequantize(w, 8, 4, 32, torch.bfloat16)

    recorder.assert_called_once()
    assert recorder.call_args.args[1:4] == (8, 4, 32)


def test_valid_k_quant_launches(wrapper):
    module, recorder = wrapper

    # Q6_K: 210 bytes per 256 values.
    w = torch.randint(0, 255, (2, 420), dtype=torch.uint8)
    module.ggml_dequantize(w, 14, 2, 512, torch.bfloat16)

    recorder.assert_called_once()
    assert recorder.call_args.args[1:4] == (14, 2, 512)
