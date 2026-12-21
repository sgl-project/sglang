"""Use gfx1250 native group32 GEMMs for the separate DSpark shared expert."""

import functools
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.models.deepseek_common.amd.dspark_projections import (
    HIDDEN,
    PREPARE_ERRORS,
    RELOAD_ERROR,
    TP,
    eligible_rows,
    logger,
    matrix_is,
    quantize_bf16,
    read_weight,
)
from sglang.srt.runtime_context import get_forward

_LOCAL, _MAX_BATCH = 576, 16
_PROJECTIONS = (
    ("gate_up_proj", MergedColumnParallelLinear, 2 * _LOCAL, HIDDEN),
    ("down_proj", RowParallelLinear, HIDDEN, _LOCAL),
)
_ACTIVE_ROWS = ContextVar("dspark_gfx1250_shared_rows", default=0)


@contextmanager
def shared_scope(x, batch):
    rows = x.shape[0]
    token = _ACTIVE_ROWS.set(rows if eligible_rows(batch, rows, _MAX_BATCH) else 0)
    try:
        yield
    finally:
        _ACTIVE_ROWS.reset(token)


def _apply(layer, x, bias=None, *, fallback, ops, k, allowed):
    rows = _ACTIVE_ROWS.get()
    if not (
        rows in allowed
        and bias is None
        and matrix_is(x, (rows, k), torch.bfloat16)
        and x.device == layer._draft_shared_weight.device
    ):
        return fallback(layer, x, bias=bias)
    flags = get_forward()
    if flags.sp_active or flags.attn_input_scattered:
        return fallback(layer, x, bias=bias)
    q, scale = quantize_bf16(x)
    return ops.run(q, scale, layer._draft_shared_weight, layer._draft_shared_scale)


def _layout(layer, layer_type):
    if (
        type(layer) is not layer_type
        or getattr(layer.tp_group, "world_size", None) != TP
    ):
        return False
    if layer_type is MergedColumnParallelLinear:
        return not layer.gather_output and tuple(layer.output_partition_sizes) == (
            _LOCAL,
            _LOCAL,
        )
    return layer.input_is_parallel and layer.parallel_group == "tp"


@torch.no_grad()
def prepare_shared(model, ops):
    config = model.config
    if not (
        config.moe_intermediate_size == _LOCAL * TP
        and config.n_shared_experts == 1
        and get_moe_a2a_backend().is_none()
    ):
        return
    for name, layer_type, n, k in _PROJECTIONS:
        try:
            rows = ops.rows(n, k, max_batch=_MAX_BATCH)
            if not rows:
                continue
            packed = []
            for stage in model.stages:
                moe = stage.mlp
                shared = moe.shared_experts
                if (
                    shared is None
                    or shared.is_replicated
                    or moe.num_fused_shared_experts
                ):
                    raise ValueError("expected a separate TP-local draft shared expert")
                layer = getattr(shared, name)
                if not _layout(layer, layer_type):
                    raise ValueError(f"unexpected draft shared {name} parallel layout")
                weight, scale = ops.pack(*read_weight(layer, layer_type, n, k))
                packed.append((stage, layer, weight, scale))
        except PREPARE_ERRORS as err:
            logger.debug("gfx1250 DSpark shared %s preparation declined: %s", name, err)
            continue
        for stage, layer, weight, scale in packed:
            layer.register_buffer("_draft_shared_weight", weight, persistent=False)
            layer.register_buffer("_draft_shared_scale", scale, persistent=False)
            method = layer.quant_method
            method.apply = functools.partial(
                _apply, fallback=method.apply, ops=ops, k=k, allowed=rows
            )
            stage._draft_shared_scope = shared_scope
        model._derived_weight_cache_error = RELOAD_ERROR
        logger.info(
            "gfx1250 DSpark shared %s prepared for row counts %s", name, sorted(rows)
        )
