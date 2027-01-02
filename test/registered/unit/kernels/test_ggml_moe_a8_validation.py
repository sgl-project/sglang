"""Validate quant_type and dispatch shapes for the GGUF MoE a8 wrappers.

Covers #64159: ``ggml_moe_a8`` / ``ggml_moe_a8_vec`` forwarded their
arguments to the kernels unchecked. An invalid ``quant_type`` silently
returned an all-zero output (each MoE kernel only dispatches a subset of
the GGML enum), and mismatched ``sorted_token_ids``/``expert_ids`` lengths
or an out-of-range ``num_token_post_padded`` corrupted the dispatch.
``expert_ids`` element bounds cannot be validated in this wrapper — the
expert count is not an argument and the real caller pads the weight buffer
— so that half of the report needs a kernel-contract change and is out of
scope here.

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
        "_sgl_kernel_gguf_moe_under_test", _GGUF_SRC
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    moe = Mock(return_value=torch.zeros(1))
    moe_vec = Mock(return_value=torch.zeros(1))
    monkeypatch.setattr(
        torch.ops,
        "sgl_kernel",
        SimpleNamespace(
            ggml_moe_a8=SimpleNamespace(default=moe),
            ggml_moe_a8_vec=SimpleNamespace(default=moe_vec),
        ),
        raising=False,
    )
    return module, moe, moe_vec


def _moe_args(type=2):
    inp = torch.randn(4, 32, dtype=torch.bfloat16)
    weight = torch.randint(0, 255, (4 * 18,), dtype=torch.uint8)
    stid = torch.arange(8, dtype=torch.int32)
    eids = torch.zeros(8, dtype=torch.int32)
    npp = torch.tensor([8], dtype=torch.int32)
    return (inp, weight, stid, eids, npp, type, 32, 2, 4)


def test_moe_rejects_invalid_quant_type(wrapper):
    module, moe, moe_vec = wrapper

    with pytest.raises(ValueError, match="unsupported GGML quant_type 99"):
        module.ggml_moe_a8(*_moe_args(type=99))

    moe.assert_not_called()
    moe_vec.assert_not_called()


def test_moe_rejects_iq_only_type(wrapper):
    module, moe, moe_vec = wrapper

    # 16 (IQ2_XXS) is dispatched by the vec kernel but not by the MMQ kernel.
    with pytest.raises(ValueError, match="unsupported GGML quant_type 16"):
        module.ggml_moe_a8(*_moe_args(type=16))

    moe.assert_not_called()


def test_moe_rejects_mismatched_ids_lengths(wrapper):
    module, moe, moe_vec = wrapper

    args = _moe_args()
    bad = list(args)
    bad[3] = torch.zeros(6, dtype=torch.int32)  # expert_ids shorter
    with pytest.raises(ValueError, match="same length"):
        module.ggml_moe_a8(*bad)

    moe.assert_not_called()


def test_moe_rejects_out_of_range_post_padded(wrapper):
    module, moe, moe_vec = wrapper

    args = _moe_args()
    bad = list(args)
    bad[4] = torch.tensor([9], dtype=torch.int32)  # > 8 sorted slots
    with pytest.raises(ValueError, match="num_token_post_padded"):
        module.ggml_moe_a8(*bad)

    moe.assert_not_called()


def test_valid_moe_launches(wrapper):
    module, moe, moe_vec = wrapper

    module.ggml_moe_a8(*_moe_args(type=2))

    moe.assert_called_once()
    assert moe.call_args.args[5] == 2


def test_vec_rejects_invalid_quant_type(wrapper):
    module, moe, moe_vec = wrapper

    args = (torch.randn(4, 32), torch.randint(0, 255, (4 * 18,), dtype=torch.uint8),
            torch.zeros(8, dtype=torch.int64), 2, 99, 32, 4)
    with pytest.raises(ValueError, match="unsupported GGML quant_type 99"):
        module.ggml_moe_a8_vec(*args)

    moe_vec.assert_not_called()


def test_valid_vec_accepts_iq_type(wrapper):
    module, moe, moe_vec = wrapper

    args = (torch.randn(4, 32), torch.randint(0, 255, (4 * 18,), dtype=torch.uint8),
            torch.zeros(8, dtype=torch.int64), 2, 16, 32, 4)
    module.ggml_moe_a8_vec(*args)

    moe_vec.assert_called_once()
    assert moe_vec.call_args.args[4] == 16
