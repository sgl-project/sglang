# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V1 M3.1 TP4 draft native MXFP8 + 5-layer AKR fusion (Bf16ArNormComm + SwiGLU + VocabGather)."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import logging
import os
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.minimax_common.amd import m31_akr_projection as akr
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import is_gfx95_supported

QKV = (2304, 6144)
KV = (1280, 6144)
_ENABLE_FUSED_DRAFT = os.getenv("M31_V1_DRAFT_FUSED", "1") != "0"
logger = logging.getLogger(__name__)


def _kv_rows(projections, param):
    return torch.cat(
        [getattr(p, param).detach()[2048:2304] for p in projections], dim=0
    ).contiguous()


def stacked_kv(projections):
    if len(projections) != 5:
        raise ValueError("M3.1 stacked context KV requires 5 layers")
    for p in projections:
        akr._check(p, QKV)
    proj = SimpleNamespace(
        weight=_kv_rows(projections, "weight"),
        weight_scale_inv=_kv_rows(projections, "weight_scale_inv"),
        orig_dtype=torch.bfloat16,
        bias=None,
    )
    method = akr.AkrProjection(KV)
    method.process_weights_after_loading(proj)
    return {"method": method, "projection": proj, "widths": [256] * 5}


def prepare(model):
    layers = list(model.layers)
    if (
        not is_gfx95_supported()
        or get_parallel().attn_tp_size != 4
        or len(layers) != 5
        or any(
            layer.self_attn.q_size != 2048
            or layer.self_attn.kv_size != 128
            or layer.self_attn.head_dim != 128
            or layer.decoder_layer.is_layer_sparse
            for layer in layers
        )
    ):
        raise ValueError("M3.1 native MXFP8 draft requires 5 dense TP4 gfx950 layers")
    stacked = envs.SGLANG_DSPARK_STACKED_CTX_KV.get()
    if stacked:
        model._mxfp8_ctx_kv_cache = stacked_kv(
            [layer.self_attn.qkv_proj for layer in layers]
        )
    fly_qknr = os.getenv("M31_V23_FLY_DRAFT_QKNR", "1") != "0"
    fly_qknr_fn = None
    if fly_qknr:
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        _qknr_mod = _require_amd_op("attention.minimax_m31.fp8.norm_rope_insert_d128_rot64")
        fly_qknr_fn = _qknr_mod.qkv_norm_rope_insert.host.qkv_norm_rope_inplace
        _qknr_mod.qkv_norm_rope_insert.host.warmup_qkv_norm_rope_inplace(
            16, 1, layers[0].self_attn.q_norm.weight.device
        )
    for layer in layers:
        attn = layer.self_attn
        akr._install(attn.qkv_proj, QKV)
        akr._install(attn.o_proj, akr.O)
        akr.install_dense(layer.decoder_layer.mlp)
        attn.qkv_proj._m31_accepts_prequant = True
        layer.decoder_layer.mlp.gate_up_proj._m31_accepts_prequant = True
        layer.decoder_layer.mlp.down_proj._m31_accepts_prequant = True
        if (
            fly_qknr_fn is not None
            and isinstance(attn.q_norm, GemmaRMSNorm)
            and isinstance(attn.k_norm, GemmaRMSNorm)
            and attn.rotary_emb.is_neox_style
            and attn.rotary_emb.rotary_dim == 64
            and attn.num_heads == 16
            and attn.num_kv_heads == 1
        ):
            attn._m31_fly_qknr_fn = fly_qknr_fn
            attn._m31_fly_qknr_cs = attn.rotary_emb.cos_sin_cache_as(torch.bfloat16)
    model._m31_draft_ready = True
    logger.info(
        "M3.1 native MXFP8 draft at 5 layers, stacked context KV = %s", stacked
    )


@contextmanager
def _capture_draft(comm):
    with comm.capture():
        yield


def install_fused_runtime(model):
    """Install & warm up Bf16ArNormComm + swiglu_oai_mxfp8 + mxfp8_gateup_swiglu_bf16 before graph capture."""
    if not _ENABLE_FUSED_DRAFT or not getattr(model, "_m31_draft_ready", False):
        return
    if getattr(model, "_m31_draft_comm", None) is not None:
        return
    from sglang.srt.models.minimax_common.amd import m31_akr_post_norm as pn
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    ar = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce")
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    host = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host")

    p = get_parallel()
    if not pn._supported(p):
        logger.warning("Skipping M3.1 draft AKR fusion: unsupported parallel layout")
        return
    tp = p.tp_group
    rank = tp.rank_in_group
    dev_idx = torch.cuda.current_device()
    device = torch.device("cuda", dev_idx)
    peer_devs = host.exchange(dev_idx, rank, tp.cpu_group)
    err = None
    try:
        reason = ar.unsupported_reason(4, 6144)
        if reason:
            raise ValueError(reason)
        if (
            torch.cuda.device_count() < 4
            or len(set(peer_devs)) != 4
            or not all(torch.cuda.can_device_access_peer(dev_idx, i) for i in peer_devs if i != dev_idx)
            or not isinstance(model.norm, GemmaRMSNorm)
            or model.norm.weight.shape != (6144,)
            or model.norm.weight.dtype != torch.bfloat16
            or not model.norm.weight.is_contiguous()
        ):
            raise ValueError("Incompatible device/norm for draft AKR fusion")
        for layer in model.layers:
            dec = layer.decoder_layer
            for nm in (dec.input_layernorm, dec.post_attention_layernorm):
                if not (isinstance(nm, GemmaRMSNorm) and nm.weight.shape == (6144,)
                        and nm.weight.dtype == torch.bfloat16 and nm.weight.is_contiguous()):
                    raise ValueError("Incompatible draft layer norm")
            if dec.self_attn.o_proj.reduce_results or dec.mlp.down_proj.reduce_results:
                raise ValueError("Expected unreduced o_proj/down_proj partials for draft AKR fusion")
    except Exception as exc:
        err = repr(exc)
    errs = host.exchange(err, rank, tp.cpu_group)
    if any(errs):
        logger.warning("Skipping M3.1 draft AKR fusion: %s", errs)
        return

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    Bf16ArNormComm = _require_amd_op("norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144").Bf16ArNormComm
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_swiglu_oai_mxfp8 = _require_amd_op("activation.minimax_m31.mxfp8.swiglu_oai_i3072").warmup_swiglu_oai_mxfp8
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_mxfp8_gateup_swiglu_bf16 = _require_amd_op("gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072").warmup_mxfp8_gateup_swiglu_bf16
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_gemma_rmsnorm_mxfp8 = _require_amd_op("norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144").warmup_gemma_rmsnorm_mxfp8

    comm = Bf16ArNormComm(rank, tp.cpu_group, device)
    w0 = model.layers[0].decoder_layer.input_layernorm.weight.data
    eps0 = model.layers[0].decoder_layer.input_layernorm.variance_epsilon
    comm.warm_up(w0, eps0)
    warmup_swiglu_oai_mxfp8(device=device, forms=("bf16_chain",))
    warmup_gemma_rmsnorm_mxfp8(device=device)
    q16 = torch.zeros((16, 6144), dtype=torch.float8_e4m3fn, device=device)
    s32 = torch.full((32, 192), 127, dtype=torch.uint8, device=device)
    gu0 = model.layers[0].decoder_layer.mlp.gate_up_proj
    warmup_mxfp8_gateup_swiglu_bf16(q16, s32, gu0.weight.data, gu0.weight_scale_inv.data, forms=("bf16_chain",))
    model._m31_draft_comm = comm
    model._m31_post_norm_capture = partial(_capture_draft, comm)
    logger.info("M31_V1_DRAFT_FUSED installed on TP%d (10x Bf16ArNormComm + 5x swiglu_oai_mxfp8)", rank)


def warmup_vocab_gather_norm(model):
    if not _ENABLE_FUSED_DRAFT:
        return
    embed = getattr(model, "embed_tokens", None)
    vg = getattr(embed, "_m31_vocab_gather", None)
    if vg is None or getattr(model, "_m31_vg_norm_warmed", False):
        return
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_vocab_gather_gemma_mxfp8 = _require_amd_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144").warmup_vocab_gather_gemma_mxfp8
    w0 = model.layers[0].decoder_layer.input_layernorm.weight.data
    warmup_vocab_gather_gemma_mxfp8(vg, w0)
    model._m31_vg_norm_warmed = True
    logger.info("M31_V1_DRAFT_VG_NORM warmed up")


def forward_fused(model, input_ids, positions, forward_batch, input_embeds):
    comm = getattr(model, "_m31_draft_comm", None)
    if comm is None:
        return None
    m = input_ids.numel() if input_embeds is None else input_embeds.shape[0]
    if not (1 <= m <= 2048):
        return None
    if torch.compiler.is_compiling() or is_in_breakable_cuda_graph() or get_forward().sp_active:
        return None

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    G = _require_amd_op("gemm.common.mxfp8")
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    vocab_gather_gemma_mxfp8 = _require_amd_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144").vocab_gather_gemma_mxfp8
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gemma_rmsnorm_mxfp8 = _require_amd_op("norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144").gemma_rmsnorm_mxfp8
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    swiglu_oai_mxfp8 = _require_amd_op("activation.minimax_m31.mxfp8.swiglu_oai_i3072").swiglu_oai_mxfp8
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    mxfp8_gateup_swiglu_bf16 = _require_amd_op("gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072").mxfp8_gateup_swiglu_bf16

    tile_qkv = G.prequant_code_tile_rows(m, 2304, 6144, torch.bfloat16)
    tile_gu = G.prequant_code_tile_rows(m, 6144, 6144, torch.bfloat16)
    tile_down = G.prequant_code_tile_rows(m, 6144, 3072, torch.bfloat16)

    L0 = model.layers[0].decoder_layer
    vg = getattr(model.embed_tokens, "_m31_vocab_gather", None)
    if input_embeds is None and vg is not None:
        q, s, residual = vocab_gather_gemma_mxfp8(
            input_ids.reshape(-1).contiguous(), vg,
            L0.input_layernorm.weight, L0.input_layernorm.variance_epsilon, tile_qkv,
        )
    else:
        residual = model.forward_embed(input_ids) if input_embeds is None else input_embeds
        q, s = gemma_rmsnorm_mxfp8(
            residual, L0.input_layernorm.weight, L0.input_layernorm.variance_epsilon, tile_qkv,
        )

    for i, wrapper in enumerate(model.layers):
        dec = wrapper.decoder_layer
        attn, mlp = dec.self_attn, dec.mlp
        o_partial = attn(positions=positions, hidden_states=(q, s, m), forward_batch=forward_batch)
        q, s, residual = comm.ar_add_rmsnorm_mxfp8(
            o_partial, residual,
            dec.post_attention_layernorm.weight, dec.post_attention_layernorm.variance_epsilon,
            code_tile_rows=tile_gu, owned_residual=True,
        )
        gu, dn = mlp.gate_up_proj, mlp.down_proj
        if m <= 8 and q.shape[0] == 16:
            act = mxfp8_gateup_swiglu_bf16(
                q, s, gu.weight, gu.weight_scale_inv, m,
                mlp.swiglu_alpha, 1.0, mlp.swiglu_limit, form="bf16_chain",
            )
            d_partial = G.mxfp8_linear(act, dn.weight, dn.weight_scale_inv, torch.bfloat16)
        else:
            h = G.mxfp8_gemm_prequant(q, s, gu.weight, gu.weight_scale_inv, torch.bfloat16, m)
            qd, sd = swiglu_oai_mxfp8(
                h, mlp.swiglu_alpha, 1.0, mlp.swiglu_limit, tile_down, form="bf16_chain",
            )
            d_partial = G.mxfp8_gemm_prequant(qd, sd, dn.weight, dn.weight_scale_inv, torch.bfloat16, m)
        if i + 1 < len(model.layers):
            nxt = model.layers[i + 1].decoder_layer.input_layernorm
            q, s, residual = comm.ar_add_rmsnorm_mxfp8(
                d_partial, residual, nxt.weight, nxt.variance_epsilon,
                code_tile_rows=tile_qkv, owned_residual=True,
            )
        else:
            hidden_states, _ = comm.ar_add_rmsnorm(
                d_partial, residual, model.norm.weight, model.norm.variance_epsilon,
                owned_residual=True,
            )
    return hidden_states
