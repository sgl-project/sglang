# SPDX-License-Identifier: Apache-2.0
"""M3.1 DSpark context injection on the TP1 prefill worker.

One stacked GEMM, as in ROCm/ATOM #3801 and SGLang #55608. Use the
post-load AITER block weights and SGLang's unit-scale FP8 NHD ring.
"""

import logging
from dataclasses import dataclass

import torch

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.models.m31_context import _five_prefix

logger = logging.getLogger(__name__)

_Q = 8192
_KV = 1024
_K = 6144
_LAYERS = 5
_HEADS = 4
_BLOCK = 128
_FP8 = torch.float8_e4m3fn
_PAD = (_Q + _KV) - _LAYERS * _KV


def stack_kv(weights, scales):
    # The AITER (16,16) permutation never crosses a 16-output tile.
    # [Q | K | V] is aligned at both the shuffle and 128-row scale boundary.
    # Read scale rows in logical [N/128, K/128] order, even for a strided
    # source. Repacking E8M0, PTPC or another scale format here is invalid.
    if len(weights) != _LAYERS or len(scales) != _LAYERS:
        raise ValueError("expected five draft QKV projections")
    if not all(
        w.shape == (_Q + _KV, _K)
        and w.is_contiguous()
        and w.dtype == _FP8
        and s.shape == ((_Q + _KV) // _BLOCK, _K // _BLOCK)
        and s.dtype == torch.float32
        and w.device == s.device == weights[0].device
        for w, s in zip(weights, scales)
    ):
        raise ValueError("expected 9216x6144 block-FP8 QKV with 72x48 scales")
    # AITER selects the kernel and split-K from (M, N, K). On MI355X at
    # M=257, N=5120 dispatches ASM 96x128 but N=9216 uses CK and some BF16
    # outputs differ. Keep N=9216, including 4096 unused real Q rows, so
    # every M follows the exact same route as each stock draft projection.
    weight = torch.cat(
        [weights[0].detach()[:_PAD].view(torch.uint8)]
        + [w.detach()[_Q:].view(torch.uint8) for w in weights]
    ).view(_FP8)
    weight.is_shuffled = True
    scale = torch.cat(
        [scales[0].detach()[: _PAD // _BLOCK]]
        + [s.detach()[_Q // _BLOCK :] for s in scales]
    ).contiguous()
    return weight, scale


def project(hidden, weight, scale):
    full = fp8_utils.aiter_w8a8_block_fp8_linear(
        hidden, weight, [_BLOCK, _BLOCK], scale
    )
    return full[:, _PAD:]


def write_ring(kv, norm, trig, positions, locs, keys, values, eps):
    rows = positions.shape[0]
    _five_prefix[(rows, _LAYERS * _HEADS)](
        kv,
        norm,
        trig,
        positions,
        locs,
        None,
        *keys,
        *values,
        rows,
        keys[0].shape[0],
        trig.shape[0],
        128,
        kv.stride(0),
        1,
        eps,
        None,
        None,
        ROUND_PRODUCTS=True,
        DEBUG_VALUES=False,
        BLOCK_N=128,
        WIDTH=1,
        HEADS=_HEADS,
        PREFILL=True,
        num_warps=4,
    )


@dataclass
class _State:
    weight: torch.Tensor
    scale: torch.Tensor
    norm: torch.Tensor
    trig: torch.Tensor
    eps: float
    keys: tuple
    values: tuple


def _unit_scale(tensor, scalar):
    return scalar in (None, 1.0) and (
        tensor is None or (tensor.numel() == 1 and tensor.item() == 1.0)
    )


def _prepare(model, pool):
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if not (
        type(pool) is MHATokenToKVPool
        and pool.kv_cache_layout == "nhd"
        and pool.dtype == _FP8
        and pool.page_size == 128
        and pool.start_layer == 0
        and pool.layer_num == _LAYERS
        and len(pool.k_buffer) == len(pool.v_buffer) == _LAYERS
        and not pool.is_quantized_kv_cache
        and not pool.post_capture_active
        and not pool.requires_physical_write_loc
        and fp8_utils._use_aiter_bpreshuffle_gfx95
        and not fp8_utils.use_aiter_triton_gemm_w8a8_tuned_gfx950(_Q + _KV, _K)
    ):
        return None
    layers = [layer.self_attn for layer in model.layers]
    if len(layers) != _LAYERS:
        return None
    for i, a in enumerate(layers):
        p = a.qkv_proj
        m = p.quant_method
        route = pool.layer_router.layer(i)
        if not (
            route.plain
            and route.view is pool
            and route.view_layer_id == i
            and a.attn.layer_id == i
            and a.q_size == _Q
            and a.kv_size == _KV // 2
            and a.head_dim == 128
            and a.num_kv_heads == _HEADS
            and isinstance(m, Fp8LinearMethod)
            and m.block_quant
            and not m.use_mxfp8
            and not m.use_marlin
            and not m.block_fp8_as_mxfp8
            and m.weight_block_size == [_BLOCK, _BLOCK]
            and m.w8a8_block_fp8_linear is fp8_utils.aiter_w8a8_block_fp8_linear
            and getattr(p, "aiter_bpreshuffled", False)
            and p.bias is None
            and getattr(p.weight, "_pow2_scale_words", None) is None
            and getattr(p.weight, "_mxscale_w_scale", None) is None
            and type(a.k_norm).__name__ == "GemmaRMSNorm"
            and a.k_norm.weight.shape == (128,)
            and a.k_norm.variance_epsilon == layers[0].k_norm.variance_epsilon
            and a.rotary_emb.is_neox_style
            and a.rotary_emb.rotary_dim == 64
            and a.rotary_emb.position_start == 0
            and a.rotary_emb.use_fallback_kernel
            and not getattr(a.rotary_emb, "_force_native", False)
            and _unit_scale(a.attn.k_scale, a.attn.k_scale_float)
            and _unit_scale(a.attn.v_scale, a.attn.v_scale_float)
        ):
            return None

    trig = layers[0].rotary_emb.cos_sin_cache_as(torch.bfloat16)
    if not (
        trig.ndim == 2
        and trig.size(1) == 64
        and trig.is_contiguous()
        and trig.dtype == torch.bfloat16
        and trig.is_cuda
        and all(
            a.rotary_emb is layers[0].rotary_emb
            or torch.equal(a.rotary_emb.cos_sin_cache_as(torch.bfloat16), trig)
            for a in layers[1:]
        )
    ):
        return None
    if not all(
        plane.shape == (pool.size + pool.page_size, _HEADS, 128)
        and plane.dtype in (torch.uint8, _FP8)
        and plane.is_contiguous()
        and plane.device == trig.device
        for planes in (pool.k_buffer, pool.v_buffer)
        for plane in planes
    ):
        return None
    try:
        weight, scale = stack_kv(
            [a.qkv_proj.weight for a in layers],
            [a.qkv_proj.weight_scale_inv for a in layers],
        )
    except ValueError:
        return None
    return _State(
        weight,
        scale,
        torch.stack([a.k_norm.weight.detach() for a in layers]),
        trig,
        layers[0].k_norm.variance_epsilon,
        tuple(buf.view(_FP8) for buf in pool.k_buffer),
        tuple(buf.view(_FP8) for buf in pool.v_buffer),
    )


def try_write_prefill(model, args):
    pos, loc = args["positions"], args["cache_loc"]
    # Leave small-M rowwise GEMMs on the original implementation.
    if (
        pos.numel() <= fp8_utils.MXFP8_DENSE_PTPC_DECODE_MAX_M
        or pos.ndim != 1
        or pos.shape != loc.shape
        or pos.dtype != torch.int64
        or loc.dtype != torch.int64
        or not pos.is_contiguous()
        or not loc.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    pool = args["pool"]
    state = getattr(model, "_m31_tp1_ctx", None)
    if state is None or state[0] is not pool:
        bundle = _prepare(model, pool)
        model._m31_tp1_ctx = state = (pool, bundle)
        if bundle is None:
            logger.warning("M31_TP1_DRAFT_KV fallback: incompatible projection or ring")
        else:
            logger.info(
                "M31_TP1_DRAFT_KV ready: 5x1024 at N=9216, FP8 block128, NHD ring"
            )
    bundle = state[1]
    if bundle is None or not pos.device == loc.device == bundle.trig.device:
        return False
    hidden = args["target_hidden"]
    if not args.get("target_hidden_is_projected", False):
        hidden = model.project_target_hidden(hidden)
    if (
        hidden.shape != (pos.numel(), _K)
        or hidden.dtype != torch.bfloat16
        or hidden.device != bundle.weight.device
        or hidden.device != pos.device
    ):
        # If the caller takes the original path, reuse the FC result.
        args.update(target_hidden=hidden, target_hidden_is_projected=True)
        return False
    kv = project(hidden, bundle.weight, bundle.scale)
    write_ring(
        kv, bundle.norm, bundle.trig, pos, loc, bundle.keys, bundle.values, bundle.eps
    )
    return True
