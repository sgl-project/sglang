"""Validate batch indices for ``apply_token_bitmask_inplace_cuda`` before kernel launch.

Covers #64158: negative indices previously reached the kernel and caused a raw
CUDA illegal-memory-access, while positive out-of-range indices were silently
accepted as a no-op. The wrapper must reject both with a checked error.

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
_GRAMMAR_SRC = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "kernels"
    / "aot"
    / "python"
    / "sgl_kernel"
    / "grammar.py"
)


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "_sgl_kernel_grammar_under_test", _GRAMMAR_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    recorder = Mock()
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(apply_token_bitmask_inplace_cuda=recorder),
        raising=False,
    )
    return module, recorder


def _logits():
    return torch.randn(4, 64)


def _bitmask():
    return torch.zeros(4, 2, dtype=torch.int32)


def test_negative_index_raises_before_launch(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 4\)"):
        module.apply_token_bitmask_inplace_cuda(_logits(), _bitmask(), [-1])

    recorder.assert_not_called()


def test_positive_out_of_range_index_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 4\)"):
        module.apply_token_bitmask_inplace_cuda(_logits(), _bitmask(), [64])

    recorder.assert_not_called()


def test_tensor_indices_with_mixed_bounds_raise(wrapper):
    module, recorder = wrapper

    indices = torch.tensor([-1, 2], dtype=torch.int32)
    with pytest.raises(ValueError):
        module.apply_token_bitmask_inplace_cuda(_logits(), _bitmask(), indices)

    recorder.assert_not_called()


def test_valid_list_indices_reach_the_kernel(wrapper):
    module, recorder = wrapper

    logits = _logits()
    bitmask = _bitmask()
    module.apply_token_bitmask_inplace_cuda(logits, bitmask, [0, 2])

    recorder.assert_called_once()
    called_indices = recorder.call_args.args[2]
    assert called_indices.tolist() == [0, 2]


def test_valid_tensor_indices_reach_the_kernel(wrapper):
    module, recorder = wrapper

    module.apply_token_bitmask_inplace_cuda(
        _logits(), _bitmask(), torch.tensor([1, 3], dtype=torch.int32)
    )

    recorder.assert_called_once()


def test_none_indices_skip_validation_and_launch(wrapper):
    module, recorder = wrapper

    module.apply_token_bitmask_inplace_cuda(_logits(), _bitmask(), None)

    recorder.assert_called_once()
    assert recorder.call_args.args[2] is None


def test_empty_indices_launch(wrapper):
    module, recorder = wrapper

    module.apply_token_bitmask_inplace_cuda(_logits(), _bitmask(), [])

    recorder.assert_called_once()
