# SPDX-License-Identifier: Apache-2.0
"""One call of a parameter's own loader, and what that call must not get.

A parameter's loader slices, pads and casts what it is given, so it can store a wrong
tensor without a word. Each step has checks that refuse such a tensor. They need only its
shape and dtype, so a plan runs them on the file headers, before it reads any weight.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import msgspec
import torch
from torch import nn

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    PerTensorScaleParameter,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader

_FLOATS = (torch.float64, torch.float32, torch.float16, torch.bfloat16)


class Mismatch(ValueError):
    """Why a source cannot fill a parameter."""


class LoadStep(msgspec.Struct, frozen=True, eq=False):
    """One call of a parameter's loader, made once all its inputs are there."""

    # The parameter, and the expert in it if there is one.
    fills: str
    inputs: tuple[str, ...]
    store: Callable[[torch.Tensor], None]
    # Each refuses something that the loader would store wrong without a word.
    checks: Sequence[Callable[[torch.Tensor], None]]
    # Makes one tensor of the inputs.
    convert: Callable[..., torch.Tensor] = lambda tensor: tensor
    via: str = ""
    # Why this rank leaves the inputs unread, if it does.
    skip: str = ""
    # Such steps run one after another. The loader compares the value of one with what
    # the one before it stored.
    serial: bool = False

    def validate(self, headers: Mapping[str, torch.Tensor]) -> None:
        """Raise ``Mismatch`` if ``run`` would go wrong. Needs only meta tensors."""
        if absent := [name for name in self.inputs if name not in headers]:
            raise Mismatch(f"the checkpoint has no {', '.join(absent)}")
        try:
            value = self._value(headers)
        except Mismatch:
            raise
        except Exception as e:
            raise Mismatch(f"{self.via} rejects {', '.join(self.inputs)}: {e}") from e
        for check in self.checks:
            check(value)

    @torch.no_grad()
    def run(self, tensors: Mapping[str, torch.Tensor]) -> None:
        try:
            self.store(self._value(tensors))
        except Exception as e:
            e.add_note(f"while loading {self}")
            raise

    def _value(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.convert(*(tensors[name] for name in self.inputs))

    def __str__(self):
        inputs = ", ".join(self.inputs)
        return f"{self.fills} <- {f'{self.via}({inputs})' if self.via else inputs}"


class ModelParam(msgspec.Struct, frozen=True, eq=False):
    """A parameter of the built model, and the module that has it."""

    path: str
    tensor: nn.Parameter
    module: nn.Module

    def loader(self, *args: Any, **kwargs: Any) -> Callable[[torch.Tensor], None]:
        """The parameter's own loader. The arguments name a part of it, such as a shard."""
        load = getattr(self.tensor, "weight_loader", default_weight_loader)
        return lambda tensor: load(self.tensor, tensor, *args, **kwargs)

    def fill(
        self, inputs: tuple[str, ...], *, shard: Any = None, **how: Any
    ) -> LoadStep:
        """One step for the whole parameter, or for one shard of a fused one.

        ``how`` has the ``convert`` and the ``via`` of the step, if it needs them.
        """
        checks = [partial(check_dtype, self.tensor)]
        if shard is None:
            checks.append(partial(_check_shape, self.tensor))
        checks.append(partial(_check_linear, self, shard))
        store = self.loader() if shard is None else self.loader(shard)
        return LoadStep(self.path, inputs, store, checks, **how)


def check_dtype(param: nn.Parameter, value: torch.Tensor) -> None:
    """Refuse a cast that needs a scale."""
    if not (
        value.dtype == param.dtype
        or (value.dtype in _FLOATS and param.dtype in _FLOATS)
        or (value.dtype == torch.float8_e8m0fnu and param.dtype == torch.float32)
    ):
        raise Mismatch(f"{value.dtype} cannot be stored as {param.dtype}")


def _check_shape(param: nn.Parameter, value: torch.Tensor) -> None:
    """Refuse a shape that is certain to be wrong.

    A parameter without a loader of its own takes only its own shape. A loader slices and
    pads, so with one, only two things are certain: another number of dimensions, and a
    size of 1 that the copy would repeat. One value fits one value in any shape.
    """
    if (
        value.shape == param.shape
        or value.numel() == param.numel() == 1
        or (isinstance(param, PerTensorScaleParameter) and value.numel() == 1)
    ):
        return
    if (
        not hasattr(param, "weight_loader")
        or value.dim() != param.dim()
        or any(n == 1 < m for n, m in zip(value.shape, param.shape))
    ):
        raise Mismatch(f"{tuple(value.shape)} does not match {tuple(param.shape)}")


def shard_sizes(layer: nn.Module) -> dict[Any, int]:
    """The output channels of each shard of a fused linear layer, on all ranks.

    Empty for any other module: only its own loader knows its shards.
    """
    if isinstance(layer, QKVParallelLinear):
        # Its output_sizes count a head again on each rank that has a copy of it.
        kv_heads = layer.total_num_kv_heads
        return {
            "q": layer.total_num_heads * layer.head_size,
            "k": kv_heads * layer.head_size,
            "v": kv_heads * layer.v_head_size,
        }
    if isinstance(layer, MergedColumnParallelLinear):
        return dict(enumerate(layer.output_sizes))
    return {}


def _check_linear(param: ModelParam, shard: Any, value: torch.Tensor) -> None:
    """Refuse a weight, a bias or a scale that has not the shape of its linear layer on
    all ranks.

    The loader of a layer that is split over ranks takes this rank's channels. It fills
    missing ones with zeros, and leaves out those that are too many. A wrong size in
    another dimension stops it, but only after the weights were read.
    """
    layer, tensor = param.module, param.tensor
    # A block scale has one value for each block of the weight, and a channel scale has one
    # for each row, like a bias.
    block_scale = isinstance(tensor, BlockQuantScaleParameter)
    scale = block_scale or isinstance(tensor, ChannelQuantScaleParameter)
    if param.path.rpartition(".")[2] not in ("weight", "bias") and not scale:
        return
    if getattr(layer, "use_presharded_weights", False):
        raise Mismatch("a checkpoint with a file for each rank is not supported")
    # The dimension that the layer splits, and its size on all ranks.
    if isinstance(layer, RowParallelLinear):
        split, size = getattr(tensor, "input_dim", None), layer.input_size
    elif isinstance(layer, ColumnParallelLinear):
        sizes = shard_sizes(layer)
        split = getattr(tensor, "output_dim", None)
        if shard is None:
            size = sum(sizes.values()) if sizes else layer.output_size
        elif shard in sizes:
            size = sizes[shard]
        else:
            return
    elif isinstance(layer, ReplicatedLinear):
        split, size = None, 0
    else:
        return
    expected = list(layer.weight.shape if block_scale else tensor.shape)
    if split is not None:
        expected[split] = size
    if block_scale:
        blocks = list(layer._scale_block_size())
        if getattr(tensor, "format_ue8m0", False):
            blocks[0] = 1
        expected = [-(-n // block) for n, block in zip(expected, blocks)]
    if list(value.shape) != expected:
        raise Mismatch(
            f"{tuple(value.shape)} is not {tuple(expected)}, its shape on all ranks"
        )
