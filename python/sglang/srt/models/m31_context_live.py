# SPDX-License-Identifier: Apache-2.0
"""MiniMax TP4 draft prefix writes for the plain, unit-scale FP8 pool."""

from __future__ import annotations

import logging

import msgspec
import torch

from sglang.kernels.plugin_kernels.amd.ops import find_op
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

logger = logging.getLogger(__name__)


def prepare_op(model):
    if not envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
        return
    op, reason = find_op("attention.minimax_m31.fp8.draft_prefix_commit_d128")
    if op is None:
        logger.info("Using per-layer MiniMax draft commits: %s", reason)
        return
    norm = model.layers[0].self_attn.k_norm
    op.warmup_commit_fp8_prefix(
        norm.weight.device, norm.weight.dtype, norm.variance_epsilon
    )
    model._m31_commit_fp8 = op.commit_fp8_prefix


class _PrefixWrite(msgspec.Struct, frozen=True):
    weights: torch.Tensor
    eps: float
    cos_sin: torch.Tensor
    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]


def _prepare(model, pool) -> _PrefixWrite | None:
    if not (
        pool.kv_cache_layout == "nhd"
        and pool.dtype == torch.float8_e4m3fn
        and not pool.requires_physical_write_loc
        and not pool.is_quantized_kv_cache
        and pool.start_layer == 0
        and pool.layer_num == len(model.layers) == 5
    ):
        return None
    layers = [layer.self_attn for layer in model.layers]
    eps = layers[0].k_norm.variance_epsilon
    trig = layers[0].rotary_emb.cos_sin_cache_as(torch.bfloat16)
    if trig.ndim != 2 or trig.shape[1] != 64 or not trig.is_contiguous():
        return None
    for i, layer in enumerate(layers):
        rope = layer.rotary_emb
        route = pool.layer_router.layer(i)
        attn = layer.attn
        if not (
            attn.layer_id == i
            and route.plain
            and route.view is pool
            and route.view_layer_id == i
            and layer.kv_size == layer.head_dim == 128
            and isinstance(layer.k_norm, GemmaRMSNorm)
            and layer.k_norm.weight.shape == (128,)
            and layer.k_norm.variance_epsilon == eps
            and rope.is_neox_style
            and rope.rotary_dim == 64
            and rope.position_start == 0
            and rope.use_fallback_kernel
            and torch.equal(rope.cos_sin_cache_as(torch.bfloat16), trig)
            and attn.k_scale_float == attn.v_scale_float == 1.0
            and all(
                s is not None and s.numel() == 1 and s.item() == 1.0
                for s in (attn.k_scale, attn.v_scale)
            )
        ):
            return None
        for buf in (pool.k_buffer[i], pool.v_buffer[i]):
            if not (
                buf.shape == (pool.size + pool.page_size, 1, 128)
                and buf.is_contiguous()
                and buf.dtype in (torch.uint8, torch.float8_e4m3fn)
                and buf.device == trig.device
            ):
                return None
    return _PrefixWrite(
        torch.stack([layer.k_norm.weight.detach() for layer in layers]),
        eps,
        trig,
        tuple(k.view(torch.float8_e4m3fn) for k in pool.k_buffer),
        tuple(v.view(torch.float8_e4m3fn) for v in pool.v_buffer),
    )


def commit(model, original, args):
    """Use the fused write only for an eager, fixed-width verification commit."""
    loc, lengths = args.get("cache_loc_2d"), args.get("commit_lens")
    positions, pool = args["positions"], args["pool"]
    write = getattr(model, "_m31_commit_fp8", None)
    if (
        write is None
        or loc is None
        or lengths is None
        or loc.ndim != 2
        or not loc.is_cuda
        or loc.shape[0] == 0
        or loc.shape[1] not in (4, 8)
        or args.get("ctx_kv") is not None
        or args.get("swa_loc") is not None
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or type(pool) is not MHATokenToKVPool
        or pool.post_capture_active
    ):
        return original(**args)
    stacked = model._stacked_ctx_kv_params()
    if stacked is None or stacked["widths"] != [256] * 5:
        return original(**args)

    # The tensors depend on both the active pool and the current checkpoint.
    # Loading weights discards this entry, including a cached negative result.
    cached = model._m31_prefix_write
    if cached is None or cached[0] is not pool:
        cached = model._m31_prefix_write = (pool, _prepare(model, pool))
    state = cached[1]
    if not (
        state is not None
        and positions.shape == (loc.numel(),)
        and lengths.shape == (loc.shape[0],)
        and loc.dtype == positions.dtype == torch.int64
        and lengths.dtype == torch.int32
        and all(
            t.device == state.cos_sin.device and t.is_contiguous()
            for t in (positions, lengths, loc)
        )
    ):
        return original(**args)
    hidden = args["target_hidden"]
    if not args.get("target_hidden_is_projected", False):
        hidden = model.project_target_hidden(hidden)
    kv = stacked["method"].apply(stacked["projection"], hidden)
    if (
        kv.shape != (loc.numel(), 1280)
        or kv.dtype != torch.bfloat16
        or not kv.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16 [tokens, 1280] packed MiniMax draft KV"
        )
    write(
        kv,
        state.weights,
        state.cos_sin,
        positions,
        loc,
        lengths,
        state.keys,
        state.values,
        state.eps,
    )
