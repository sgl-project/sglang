"""Bound-check conv-state indices for the causal_conv1d wrappers.

Covers #64150: ``causal_conv1d_fwd`` / ``causal_conv1d_update`` index the
conv-state pool with caller-provided index tensors and perform no
upper-bound validation — an id past the pool writes a full state row into
adjacent memory. Negative ids are the documented padding / no-write
sentinel (skipped by the kernels) and keep passing through.

The tests load the AOT wrapper module directly from its source file so no
CUDA extension build is required, and stub ``torch.ops.sgl_kernel`` to
observe that the kernels are only launched for validated inputs.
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
        "_sgl_kernel_mamba_conv_under_test", _MAMBA_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    fwd = Mock(return_value=None)
    upd = Mock(return_value=None)
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(causal_conv1d_fwd=fwd, causal_conv1d_update=upd),
        raising=False,
    )
    return module, fwd, upd


def test_update_one_past_pool_raises(wrapper):
    module, fwd, upd = wrapper

    conv_state = torch.zeros(6, 8, 3)
    x = torch.randn(1, 8, 1)
    idx = torch.tensor([6], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"within \[-1, 6\)"):
        module.causal_conv1d_update(x, conv_state, None, None, True, None, idx, -1)

    upd.assert_not_called()


def test_update_large_overflow_raises(wrapper):
    module, fwd, upd = wrapper

    conv_state = torch.zeros(6, 8, 3)
    x = torch.randn(1, 8, 1)
    idx = torch.tensor([100], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"within \[-1, 6\)"):
        module.causal_conv1d_update(x, conv_state, None, None, True, None, idx, -1)

    upd.assert_not_called()


def test_update_negative_skip_id_passes(wrapper):
    module, fwd, upd = wrapper

    conv_state = torch.zeros(6, 8, 3)
    x = torch.randn(1, 8, 1)
    idx = torch.tensor([-1], dtype=torch.int32)
    module.causal_conv1d_update(x, conv_state, None, None, True, None, idx, -1)

    upd.assert_called_once()


def test_update_valid_index_launches(wrapper):
    module, fwd, upd = wrapper

    conv_state = torch.zeros(6, 8, 3)
    x = torch.randn(1, 8, 1)
    idx = torch.tensor([5], dtype=torch.int32)
    module.causal_conv1d_update(x, conv_state, None, None, True, None, idx, -1)

    upd.assert_called_once()


def test_update_none_indices_launch(wrapper):
    module, fwd, upd = wrapper

    conv_state = torch.zeros(6, 8, 3)
    x = torch.randn(1, 8, 1)
    module.causal_conv1d_update(x, conv_state, None, None, True, None, None, -1)

    upd.assert_called_once()


def _fwd_args(cache_indices, slots=6):
    conv_states = torch.zeros(slots, 8, 3)
    x = torch.randn(8, 4)
    weight = torch.randn(8, 3)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    idx = cache_indices
    hi = torch.tensor([True])
    return (x, weight, None, conv_states, qsl, idx, hi, True, -1)


def test_fwd_one_past_pool_raises(wrapper):
    module, fwd, upd = wrapper

    with pytest.raises(ValueError, match=r"within \[-1, 6\)"):
        module.causal_conv1d_fwd(*_fwd_args(torch.tensor([6], dtype=torch.int32)))

    fwd.assert_not_called()


def test_fwd_valid_indices_launch(wrapper):
    module, fwd, upd = wrapper

    module.causal_conv1d_fwd(*_fwd_args(torch.tensor([0, 5], dtype=torch.int32)))

    fwd.assert_called_once()


def test_fwd_none_indices_launch(wrapper):
    module, fwd, upd = wrapper

    module.causal_conv1d_fwd(*_fwd_args(None))

    fwd.assert_called_once()
