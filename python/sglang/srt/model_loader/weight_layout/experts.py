# SPDX-License-Identifier: Apache-2.0
"""Sources for the experts of a ``FusedMoE``, and all that a layout knows about it.

The module holds one parameter per kind of tensor: ``w13_weight`` has the ``weight`` of
the projections w1 and w3, for every expert that this rank owns. Its loader takes one
projection at a time, and stores some wrong tensors without a word. The checks are here.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from typing import Optional

import torch
from torch import nn

from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.model_loader.weight_layout.paths import is_path, join, placeholders_in
from sglang.srt.model_loader.weight_layout.sources import Rules, Source, plain_name
from sglang.srt.model_loader.weight_layout.steps import (
    LoadStep,
    Mismatch,
    ModelParam,
    check_dtype,
)
from sglang.srt.runtime_context import get_exec

# What FusedMoE turns into FP4 when it fuses an FP8 shared expert with FP4 experts.
_BECOMES_FP4 = {
    "weight": (torch.float8_e4m3fn,),
    "weight_scale_inv": (torch.float8_e8m0fnu, torch.float32),
}


class _ExpertSource(Source):
    """A source for the experts of a FusedMoE. Its key names that module."""

    def child(self, part, rules):
        return _ExpertParameter(self, part, rules)

    def projection_steps(
        self, projection: str, *, field: str, param: ModelParam, rules: Rules
    ) -> Iterable[LoadStep]:
        """The steps for w1, w2 or w3 of every expert, into the parameter for ``field``."""
        raise NotImplementedError


class _ExpertParameter(Source):
    """One parameter of a FusedMoE, such as ``w13_weight``, filled projection by
    projection."""

    def __init__(self, experts: _ExpertSource, name: str, rules: Rules):
        self.names = experts.names
        self.experts, self.name, self.rules = experts, name, rules

    def load_steps(self, param):
        if get_exec().moe.enable_paged_experts:
            # Only experts with a slot on the GPU would be read, and the host needs all.
            raise Mismatch("paged experts are not supported")
        gated = param.module.moe_runner_config.is_gated
        projections = {"w13": ("w1", "w3") if gated else ("w1",), "w2": ("w2",)}
        # ``w13_weight_scale_inv`` has the ``weight_scale_inv`` of w1 and of w3.
        fused, _, field = self.name.partition("_")
        if fused not in projections:
            raise Mismatch(f"{self.experts} fills only w13_* and w2_*")
        for projection in projections[fused]:
            yield from self.experts.projection_steps(
                projection, field=field, param=param, rules=self.rules
            )


class Experts(_ExpertSource):
    """All experts of a FusedMoE, from one tensor per expert and projection.

    ``routed`` has an ``{expert}`` where the checkpoint has the number of the expert.
    ``shared`` takes the slot after the routed experts when the build fuses it.
    """

    def __init__(
        self,
        routed: str,
        *,
        w1: str,
        w2: str,
        w3: Optional[str] = None,
        shared: Optional[str] = None,
    ):
        super().__init__(routed, *([] if shared is None else [shared]))
        above, expert, self.below = routed.partition("{expert}")
        if not expert:
            raise ValueError(f"Experts: {routed!r} needs an {{expert}}")
        if placeholders_in(self.below):
            raise ValueError(f"Experts: {routed!r} has a placeholder below {{expert}}")
        # A key fills in the numbers of ``self.names``. The number of an expert is not
        # one of them, so the first name ends above it.
        self.names = (above.rstrip("."), *self.names[1:])
        named = {"w1": w1, "w2": w2, "w3": w3}
        for name in named.values():
            if name is not None and not is_path(name):
                raise ValueError(f"Experts: {name!r} is not a checkpoint name")
        self.projections = {k: name for k, name in named.items() if name is not None}

    def projection_steps(self, projection, *, field, param, rules):
        moe, tensor = param.module, param.tensor
        if projection not in self.projections:
            raise Mismatch(f"the entry names no {projection}")
        # The checkpoint name of each expert, in the order of their numbers.
        routed, *shared = self.names
        experts = [
            join(routed, f"{i}{self.below}") for i in range(_num_routed_experts(moe))
        ]
        if num_shared := moe.num_fused_shared_experts:
            if num_shared != 1 or not shared:
                raise Mismatch(f"no entry for {num_shared} fused shared experts")
            experts += shared
        # The slots of the parameter that take each expert, as FusedMoE counts them. An
        # expert of another rank has none here, and no slot may stay without an expert.
        slots = _check_expert_slots(moe, tensor, len(experts), projection)

        leaf = join(self.projections[projection], plain_name(field, rules))
        fp4 = getattr(moe.quant_config, "is_fp4_experts", False)
        dtype_check = (
            partial(_check_fp4_weight_dtype, tensor)
            if fp4 and field == "weight"
            else partial(check_dtype, tensor)
        )
        # One check of the shape for all experts: each must be like the first.
        as_built = [
            dtype_check,
            _SameShape(),
            partial(_check_sizes, projection, field, param),
        ]
        as_fp4 = partial(_check_becomes_fp4, projection, field, param)
        for i, expert in enumerate(experts):
            # FusedMoE makes FP4 of an FP8 shared expert itself. The file's tensor is
            # then not what the parameter stores.
            converted = fp4 and expert in shared and field in _BECOMES_FP4
            yield LoadStep(
                fills=f"{param.path}[{i}].{projection}",
                inputs=(join(expert, leaf),),
                store=param.loader(
                    weight_name=param.path, shard_id=projection, expert_id=i
                ),
                checks=[as_fp4] if converted else as_built,
                skip="" if slots[i] else "belong to experts of other ranks",
                # w1 and w3 share one input scale, and FusedMoE refuses two that differ.
                serial=field == "input_scale",
            )

    def __repr__(self):
        routed, *shared = self.names
        parts = [join(routed, f"{{expert}}{self.below}")]
        parts += [f"shared={name}" for name in shared]
        parts += [f"{k}={name}" for k, name in self.projections.items()]
        return f"Experts({', '.join(parts)})"


class PackedExperts(_ExpertSource):
    """All routed experts of a FusedMoE, from one tensor per projection.

    ``w13`` is ``[expert, gate rows then up rows, hidden]`` and ``w2`` is
    ``[expert, hidden, intermediate]``. Both are full names, as such a tensor often has
    no ``.weight`` at its end.
    """

    def __init__(self, *, w13: str, w2: str):
        super().__init__(w13, w2)

    def projection_steps(self, projection, *, field, param, rules):
        moe, tensor = param.module, param.tensor
        if moe.num_fused_shared_experts or not moe.moe_runner_config.is_gated:
            raise Mismatch(
                "packed experts need a gated MoE without a fused shared expert"
            )
        if field != "weight":
            raise Mismatch(f"packed experts have no {field}")
        fused = getattr(moe, "weight_loader_fused", None)
        if fused is not None and getattr(tensor, "weight_loader", None) == fused:
            raise Mismatch("packed experts do not support weight_loader_fused")
        _check_expert_slots(moe, tensor, _num_routed_experts(moe), projection)
        w13, w2 = self.names

        def store(experts):
            moe.load_stacked_expert_weights(tensor, experts, param.path, projection)

        def check_sizes(experts):
            _check_sizes(projection, field, param, experts[0])

        yield LoadStep(
            fills=f"{param.path}.{projection}",
            inputs=(w2 if projection == "w2" else w13,),
            store=store,
            checks=[partial(check_dtype, tensor), check_sizes],
            convert=partial(_unpack, projection, moe),
            via="PackedExperts",
        )


def _check_expert_slots(
    moe: nn.Module, tensor: nn.Parameter, num_experts: int, projection: str
) -> list[set[int]]:
    """The local slots filled by each expert. Refuses any slot left without an expert."""
    slots = [set(moe._weight_loader_expert_ids(tensor, i)) for i in range(num_experts)]
    filled = set().union(*slots) if slots else set()
    if empty := tensor.shape[0] - len(filled):
        raise Mismatch(f"{empty} slots get no {projection}")
    return slots


def _num_routed_experts(moe: nn.Module) -> int:
    """How many the checkpoint has. The build may add copies of them, and shared ones."""
    locations = get_global_expert_location_metadata()
    if moe.uses_expert_location and locations is not None:
        return locations.num_logical_experts
    return moe._num_global_routed


def _unpack(projection: str, moe: nn.Module, packed: torch.Tensor) -> torch.Tensor:
    """One projection of all experts. Refuses another number or order of dimensions."""
    order, hidden = "gate and up rows, hidden", 2
    if projection == "w2":
        order, hidden = "hidden, intermediate", 1
    num_experts = _num_routed_experts(moe)
    if (
        packed.dim() != 3
        or packed.shape[0] != num_experts
        or packed.shape[hidden] != moe.hidden_size
    ):
        raise Mismatch(
            f"{tuple(packed.shape)} is not [expert, {order}] for {num_experts} "
            f"experts of hidden size {moe.hidden_size}"
        )
    if projection == "w2":
        return packed
    gate, up = packed.unflatten(1, (2, -1)).unbind(1)
    return gate if projection == "w1" else up


class _SameShape:
    """Refuses an expert of another size than the first, which FusedMoE would pad."""

    def __init__(self):
        self.first: Optional[torch.Size] = None

    def __call__(self, value: torch.Tensor) -> None:
        if self.first is None:
            self.first = value.shape
        if value.shape != self.first:
            raise Mismatch(
                f"{tuple(value.shape)} is not {tuple(self.first)}, as in the experts "
                "before it"
            )


def _check_sizes(
    projection: str, field: str, param: ModelParam, value: torch.Tensor
) -> None:
    """Refuse an expert whose sizes are not the ones that were built.

    FusedMoE repeats a tensor that has a dimension less or a size of 1. It fills missing
    intermediate channels with zeros, which is right only where the build rounded the
    size of its own buffer up.
    """
    moe, tensor = param.module, param.tensor
    halves = 2 if moe.moe_runner_config.is_gated else 1
    if field == "input_scale" and value.numel() != 1:
        raise Mismatch(f"{tuple(value.shape)} is not a scalar input scale")
    # FusedMoE has other loaders for a parameter with one value or one row per expert.
    if tensor.dim() != 3 or getattr(tensor, "is_transposed", False):
        return
    if value.dim() != 2:
        raise Mismatch(f"{tuple(value.shape)} is not a matrix, as an expert has here")
    if projection == "w2":
        hidden, size = value.shape
        built_hidden, built = tensor.shape[1:]
    else:
        size, hidden = value.shape
        built, built_hidden = tensor.shape[1:]
        built //= halves
    if hidden != built_hidden:
        raise Mismatch(
            f"{tuple(value.shape)} has {hidden} along the hidden size, not "
            f"{built_hidden}"
        )
    if field != "weight" and getattr(moe.quant_method, "w2_weight_block_size", None):
        # The build keeps these scales on a finer grid than the checkpoint has;
        # validate against the checkpoint's unrefined block grid instead.
        ckpt_block = getattr(
            getattr(moe, "quant_config", None), "weight_block_size", None
        )
        if not ckpt_block:
            return
        block = ckpt_block[1 if projection == "w2" else 0]
        inter = (
            getattr(tensor, "moe_intermediate_size", None)
            or moe.intermediate_size_per_partition * moe.moe_tp_size
        )
        sizes = {-(-inter // block)}
    elif projection == "w2" and getattr(tensor, "quant_method", None) == "channel":
        # One value for each row of w2, which every rank has in full.
        sizes = {built}
    else:
        # All ranks together have this much. Less is right only if the build rounded up the
        # size that the model has, which it notes on the parameter.
        sizes = {built * moe.moe_tp_size}
        if model_size := getattr(tensor, "moe_intermediate_size", None):
            w13 = getattr(moe, "w13_weight", getattr(moe, "w13_weight_packed", None))
            if w13 is not None:
                channels = w13.shape[1] // halves
                sizes.add(-(-built * model_size // channels))
    if size not in sizes:
        raise Mismatch(
            f"{tuple(value.shape)} has {size} along the intermediate size, not "
            f"{min(sizes)}"
        )


def _check_fp4_weight_dtype(param: nn.Parameter, value: torch.Tensor) -> None:
    """Packed FP4 expert checkpoints may store raw bytes as uint8 or int8."""
    if value.dtype == torch.uint8 and param.dtype == torch.int8:
        return
    check_dtype(param, value)


def _check_becomes_fp4(
    projection: str, field: str, param: ModelParam, value: torch.Tensor
) -> None:
    """Refuse what FusedMoE would not turn into FP4 of the sizes that were built.

    It leaves the slot unset for another dtype, and fills a short weight with zeros.
    """
    if value.dtype not in _BECOMES_FP4[field]:
        raise Mismatch(
            f"a shared expert joins FP4 experts only as FP8 with an E8M0 or FP32 "
            f"scale, and this {field} is {value.dtype}"
        )
    if value.dim() != 2:
        raise Mismatch(f"{tuple(value.shape)} is not a matrix, as an expert has here")
    rows, columns = value.shape
    if field == "weight":
        # FP4 has two values in a byte.
        if columns % 2:
            raise Mismatch(f"{tuple(value.shape)} has an odd number of columns for FP4")
        columns //= 2
    else:
        # An FP8 scale is for a block of the weight. FP4 has one for 32 values of a row.
        weight_block_size = getattr(
            param.module.quant_config, "weight_block_size", None
        )
        if not weight_block_size:
            raise Mismatch(
                "FP8-to-FP4 shared expert conversion requires weight_block_size"
            )
        block_rows, block_columns = weight_block_size
        if (columns * block_columns) % 32:
            raise Mismatch(
                f"{tuple(value.shape)} with block size {tuple(weight_block_size)} "
                "does not align to 32-value FP4 scale blocks"
            )
        rows, columns = rows * block_rows, columns * block_columns // 32
    try:
        _check_sizes(projection, field, param, value.new_empty(rows, columns))
    except Mismatch as e:
        raise Mismatch(f"as FP4, {e}") from None
