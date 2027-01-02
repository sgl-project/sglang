"""Validate ``dst2src_map`` bounds for ``shuffle_rows`` before kernel launch.

Covers #64152: out-of-range or negative ``dst2src_map`` entries previously
reached the kernel unchecked and silently wrote zero rows, producing garbage
gather output without any error. The wrapper must reject both with a checked
error before launching.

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
_GEMM_SRC = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "kernels"
    / "aot"
    / "python"
    / "sgl_kernel"
    / "gemm.py"
)


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "_sgl_kernel_gemm_under_test", _GEMM_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    recorder = Mock(return_value=None)
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(shuffle_rows=SimpleNamespace(default=recorder)),
        raising=False,
    )
    return module, recorder


def _input_tensor():
    return torch.randn(4, 8)


def _output_shape():
    return (4, 8)


def test_negative_index_raises_before_launch(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 4\)"):
        module.shuffle_rows(
            _input_tensor(), torch.tensor([-1, 2], dtype=torch.int32), _output_shape()
        )

    recorder.assert_not_called()


def test_out_of_range_index_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 4\)"):
        module.shuffle_rows(
            _input_tensor(), torch.tensor([0, 4], dtype=torch.int32), _output_shape()
        )

    recorder.assert_not_called()


def test_large_overflow_index_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"max=1000"):
        module.shuffle_rows(
            _input_tensor(), torch.tensor([1000], dtype=torch.int32), _output_shape()
        )

    recorder.assert_not_called()


def test_mixed_bounds_raise(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError):
        module.shuffle_rows(
            _input_tensor(), torch.tensor([1, -5, 2], dtype=torch.int32), _output_shape()
        )

    recorder.assert_not_called()


def test_valid_map_reaches_the_kernel(wrapper):
    module, recorder = wrapper

    src = _input_tensor()
    module.shuffle_rows(
        src, torch.tensor([3, 0, 1, 2], dtype=torch.int32), _output_shape()
    )

    recorder.assert_called_once()
    assert recorder.call_args.args[0] is src
    assert recorder.call_args.args[1].tolist() == [3, 0, 1, 2]


def test_full_range_boundary_values_launch(wrapper):
    module, recorder = wrapper

    module.shuffle_rows(
        _input_tensor(), torch.tensor([0, 3], dtype=torch.int32), _output_shape()
    )

    recorder.assert_called_once()


def test_empty_map_launch(wrapper):
    module, recorder = wrapper

    module.shuffle_rows(_input_tensor(), torch.tensor([], dtype=torch.int32), (0, 8))

    recorder.assert_called_once()
