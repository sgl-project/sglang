"""Validate ``pad_slot_id`` for ``causal_conv1d_fwd`` before kernel launch.

Covers #64157: the kernel consumes ``pad_slot_id`` unchecked, so an
out-of-range id overwrites a live conv-state row instead of being rejected.
The wrapper must bound-check it while keeping ``-1`` (the documented
``PAD_SLOT_ID`` sentinel for "no padding slots") passing through.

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
_MAMBA_SRC = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "kernels"
    / "aot"
    / "python"
    / "sgl_kernel"
    / "mamba.py"
)


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(
        "_sgl_kernel_mamba_under_test", _MAMBA_SRC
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
        SimpleNamespace(causal_conv1d_fwd=recorder),
        raising=False,
    )
    return module, recorder


_DEFAULT_CONV_STATES = object()


def _args(pad_slot_id, conv_states=_DEFAULT_CONV_STATES):
    x = torch.randn(8, 4)
    weight = torch.randn(8, 3)
    if conv_states is _DEFAULT_CONV_STATES:
        conv_states = torch.zeros(6, 8, 3)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    idx = torch.tensor([0], dtype=torch.int32)
    hi = torch.tensor([True])
    return (x, weight, None, conv_states, qsl, idx, hi, True, pad_slot_id)


def test_negative_beyond_sentinel_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 6\)"):
        module.causal_conv1d_fwd(*_args(-2))

    recorder.assert_not_called()


def test_slot_at_upper_bound_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"within \[0, 6\)"):
        module.causal_conv1d_fwd(*_args(6))

    recorder.assert_not_called()


def test_large_overflow_raises(wrapper):
    module, recorder = wrapper

    with pytest.raises(ValueError, match=r"got 100"):
        module.causal_conv1d_fwd(*_args(100))

    recorder.assert_not_called()


def test_sentinel_minus_one_launches(wrapper):
    module, recorder = wrapper

    module.causal_conv1d_fwd(*_args(-1))

    recorder.assert_called_once()
    assert recorder.call_args.args[8] == -1


def test_valid_slot_launches(wrapper):
    module, recorder = wrapper

    module.causal_conv1d_fwd(*_args(3))

    recorder.assert_called_once()
    assert recorder.call_args.args[8] == 3


def test_none_conv_states_skips_validation(wrapper):
    module, recorder = wrapper

    args = _args(100, conv_states=None)
    module.causal_conv1d_fwd(*args)

    recorder.assert_called_once()
