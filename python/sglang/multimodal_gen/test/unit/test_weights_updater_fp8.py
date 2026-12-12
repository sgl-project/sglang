# SPDX-License-Identifier: Apache-2.0
"""Unit tests for FP8 weight hot-reload in WeightsUpdater (sglang#55635).

``Fp8LinearMethod.process_weights_after_loading`` repacks linear weights for
inference (``apply_fp8_linear`` consumes ``[K, N]`` weights), so
``_load_weights_into_module`` must restore the checkpoint
``(out_features, in_features)`` layout before loading and re-run the
post-load step afterwards. Without that, rectangular FP8 projections crash
with a shape assertion and square ones silently store un-transposed weights.

These tests run on CPU: the transposition and (re-)quantization logic under
test does not need CUDA.
"""

from contextlib import contextmanager
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.runtime.layers import linear as linear_mod
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedReplicatedLinear,
    ReplicatedLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import fp8 as fp8_mod
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    RowwiseFp8Config,
)
from sglang.multimodal_gen.runtime.models import parameter as parameter_mod
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)


@contextmanager
def _mock_tp(tp_size=1, tp_rank=0):
    group = object()
    with (
        mock.patch.object(linear_mod, "get_tp_group", return_value=group),
        mock.patch.object(linear_mod, "get_group_size", return_value=tp_size),
        mock.patch.object(linear_mod, "get_group_rank", return_value=tp_rank),
        mock.patch.object(parameter_mod, "get_tp_rank", return_value=tp_rank),
        mock.patch.object(
            fp8_mod, "get_tensor_model_parallel_world_size", return_value=tp_size
        ),
    ):
        yield


def _rowwise_config(*prefixes):
    return RowwiseFp8Config(format_version="1.1", fp8_layers=frozenset(prefixes))


def _load_rowwise(layer, weight, scale=None):
    layer.weight.weight_loader(layer.weight, weight)
    if scale is not None:
        layer.weight_scale.weight_loader(layer.weight_scale, scale)
    layer.quant_method.process_weights_after_loading(layer)


class _Container(nn.Module):
    def __init__(self, layers):
        super().__init__()
        for name, layer in layers.items():
            self.add_module(name, layer)


def test_rowwise_rectangular_update_stores_transposed_weights():
    """Rectangular FP8 projections used to crash with an AssertionError."""
    config = _rowwise_config("rect")
    layer = ReplicatedLinear(
        64,
        128,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="rect",
    )
    w_old = torch.randn(128, 64).to(torch.float8_e4m3fn)
    s_old = torch.rand(128) + 0.5
    _load_rowwise(layer, w_old, s_old)
    assert torch.equal(layer.weight.float(), w_old.float().t())

    w_new = (torch.randn(128, 64) * 0.25).to(torch.float8_e4m3fn)
    s_new = torch.rand(128) + 2.0
    _load_weights_into_module(layer, [("weight", w_new), ("weight_scale", s_new)])

    assert layer.weight.dtype == torch.float8_e4m3fn
    assert torch.equal(layer.weight.float(), w_new.float().t())
    assert torch.equal(layer.weight_scale, s_new)


def test_rowwise_square_update_stores_transposed_weights():
    """Square FP8 projections used to silently store un-transposed weights."""
    config = _rowwise_config("sq")
    layer = ReplicatedLinear(
        64,
        64,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="sq",
    )
    w_old = torch.triu(torch.ones(64, 64), diagonal=1).to(torch.float8_e4m3fn)
    _load_rowwise(layer, w_old)
    assert torch.equal(layer.weight.float(), w_old.float().t())

    w_new = (torch.tril(torch.ones(64, 64), diagonal=-1) * 0.5).to(torch.float8_e4m3fn)
    _load_weights_into_module(layer, [("weight", w_new)])

    assert torch.equal(layer.weight.float(), w_new.float().t())
    assert not torch.equal(layer.weight.float(), w_new.float())


def test_rowwise_update_in_container_module():
    """Nested FP8 layers are found via their parameter-name prefix."""
    config = _rowwise_config("a", "b")
    a = ReplicatedLinear(
        16,
        32,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="a",
    )
    b = ReplicatedLinear(
        32,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="b",
    )
    container = _Container({"a": a, "b": b})
    w_a = torch.randn(32, 16).to(torch.float8_e4m3fn)
    w_b = torch.randn(16, 32).to(torch.float8_e4m3fn)
    _load_rowwise(a, w_a)
    _load_rowwise(b, w_b)

    w_a_new = torch.randn(32, 16).to(torch.float8_e4m3fn)
    w_b_new = torch.randn(16, 32).to(torch.float8_e4m3fn)
    _load_weights_into_module(container, [("a.weight", w_a_new), ("b.weight", w_b_new)])

    assert torch.equal(a.weight.float(), w_a_new.float().t())
    assert torch.equal(b.weight.float(), w_b_new.float().t())


def test_merged_replicated_rowwise_update():
    config = _rowwise_config("qkv")
    layer = MergedReplicatedLinear(
        16,
        [8, 8],
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="qkv",
    )
    w_old = torch.randn(16, 16).to(torch.float8_e4m3fn)
    _load_rowwise(layer, w_old)

    w_new = torch.randn(16, 16).to(torch.float8_e4m3fn)
    _load_weights_into_module(layer, [("weight", w_new)])

    assert torch.equal(layer.weight.float(), w_new.float().t())


def test_online_fp8_update_requantizes_weight_and_scale():
    """Online Fp8Config weights are BF16 on disk and must be re-quantized."""
    torch.manual_seed(0)
    layer = ReplicatedLinear(
        32,
        48,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=Fp8Config(),
        prefix="lin",
    )
    w_old = torch.randn(48, 32, dtype=torch.bfloat16)
    layer.weight.weight_loader(layer.weight, w_old)
    layer.quant_method.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert tuple(layer.weight.shape) == (32, 48)

    w_new = torch.randn(48, 32, dtype=torch.bfloat16) * 0.1
    _load_weights_into_module(layer, [("weight", w_new)])

    assert layer.weight.dtype == torch.float8_e4m3fn
    assert tuple(layer.weight.shape) == (32, 48)
    # Dequantized weights must track the NEW weights with the NEW scale.
    dequantized = layer.weight.float() * layer.weight_scale.float()
    assert torch.allclose(dequantized, w_new.float().t(), atol=0.02)


def test_failed_update_can_be_retried():
    """Restore is idempotent: a failed update must not poison the next one."""
    config = _rowwise_config("sq")
    layer = ReplicatedLinear(
        64,
        64,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="sq",
    )
    w_old = torch.triu(torch.ones(64, 64), diagonal=1).to(torch.float8_e4m3fn)
    _load_rowwise(layer, w_old)

    w_new = (torch.tril(torch.ones(64, 64), diagonal=-1) * 0.5).to(torch.float8_e4m3fn)
    with pytest.raises((ValueError, AssertionError)):
        # Bad bias shape fails mid-load, after the weight was restored.
        _load_weights_into_module(layer, [("weight", w_new), ("bias", torch.ones(33))])

    w_retry = (torch.triu(torch.ones(64, 64), diagonal=2) * 0.25).to(
        torch.float8_e4m3fn
    )
    _load_weights_into_module(layer, [("weight", w_retry)])
    assert torch.equal(layer.weight.float(), w_retry.float().t())


def test_serialized_per_tensor_fp8_update_rejected_without_mutation():
    """Layouts that cannot be restored fail loudly instead of corrupting."""
    layer = ReplicatedLinear(
        16,
        24,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=Fp8Config(is_checkpoint_fp8_serialized=True),
        prefix="pt",
    )
    w_old = torch.randn(24, 16).to(torch.float8_e4m3fn)
    layer.weight.weight_loader(layer.weight, w_old)
    layer.weight_scale.weight_loader(layer.weight_scale, torch.tensor([0.5]))
    layer.quant_method.process_weights_after_loading(layer)
    before = layer.weight.detach().clone()

    with pytest.raises(NotImplementedError, match="serialized per-tensor"):
        _load_weights_into_module(layer, [("weight", w_old)])

    assert torch.equal(layer.weight.detach(), before)


def test_block_quant_fp8_update_left_unchanged():
    """Block-quantized FP8 is out of scope: its update behaves as before."""
    with _mock_tp():
        layer = ReplicatedLinear(
            128,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(
                is_checkpoint_fp8_serialized=True, weight_block_size=(128, 128)
            ),
            prefix="bq",
        )
    w_new = torch.randn(128, 128).to(torch.float8_e4m3fn)
    _load_weights_into_module(layer, [("weight", w_new)])
    assert torch.equal(layer.weight, w_new)


def test_unquantized_linear_update_unchanged():
    layer = ReplicatedLinear(
        8, 8, bias=False, params_dtype=torch.bfloat16, prefix="plain"
    )
    w_old = torch.randn(8, 8, dtype=torch.bfloat16)
    layer.weight.weight_loader(layer.weight, w_old)

    w_new = torch.randn(8, 8, dtype=torch.bfloat16)
    _load_weights_into_module(layer, [("weight", w_new)])

    assert torch.equal(layer.weight, w_new)


def test_fp8_layer_untouched_when_weight_not_in_payload():
    """A layer whose weight is not updated keeps its post-load layout."""
    config = _rowwise_config("rect")
    layer = ReplicatedLinear(
        64,
        128,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="rect",
    )
    w_old = torch.randn(128, 64).to(torch.float8_e4m3fn)
    _load_rowwise(layer, w_old)
    before = layer.weight.detach().clone()

    _load_weights_into_module(layer, [("bias", torch.zeros(128, dtype=torch.bfloat16))])

    assert torch.equal(layer.weight.detach(), before)
