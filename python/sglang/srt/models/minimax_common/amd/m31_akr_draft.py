# SPDX-License-Identifier: Apache-2.0
"""TP4 MXFP8 projections and fused residual updates for the MiniMax draft."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

from sglang.kernels.plugin_kernels.amd.ops import require_op
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.minimax_common.amd import m31_akr_projection as akr
from sglang.srt.runtime_context import get_forward, get_parallel

logger = logging.getLogger(__name__)
QKV = (2304, 6144)
KV = (1280, 6144)


def _stacked_kv(projections):
    # Copy the K and V rows before the loader shuffles each QKV matrix.
    for proj in projections:
        akr._check(proj, QKV)

    def rows(name):
        return torch.cat([getattr(proj, name).detach()[2048:] for proj in projections])

    proj = SimpleNamespace(
        weight=rows("weight"),
        weight_scale_inv=rows("weight_scale_inv"),
        orig_dtype=torch.bfloat16,
        bias=None,
    )
    method = akr.AkrProjection(KV)
    method.process_weights_after_loading(proj)
    return {"method": method, "projection": proj, "widths": [256] * 5}


def prepare(model):
    """Install draft projections before the loader processes checkpoint weights."""
    if len(model.layers) != 5 or any(
        layer.self_attn.q_size != 2048
        or layer.self_attn.kv_size != 128
        or layer.self_attn.head_dim != 128
        or layer.decoder_layer.is_layer_sparse
        or not layer.decoder_layer.mlp.fuse_swiglu_oai_mxfp8
        for layer in model.layers
    ):
        return
    projections = [layer.self_attn.qkv_proj for layer in model.layers]
    if not all(
        getattr(p.quant_method, "use_mxfp8", False)
        or isinstance(p.quant_method, akr.AkrProjection)
        for p in projections
    ):
        return
    if envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
        model._mxfp8_ctx_kv_cache = _stacked_kv(projections)
    qknr = require_op("attention.minimax_m31.fp8.norm_rope_insert_d128_rot64.qkv_host")
    qknr.warmup_qkv_norm_rope_inplace(
        16, 1, model.layers[0].self_attn.q_norm.weight.device
    )
    for layer in model.layers:
        attn = layer.self_attn
        mlp = layer.decoder_layer.mlp
        akr._install(attn.qkv_proj, QKV)
        akr._install(attn.o_proj, akr.O)
        akr.install_dense(mlp)
        attn.qkv_proj._m31_accepts_prequant = True
        mlp.gate_up_proj._m31_accepts_prequant = True
        mlp.down_proj._m31_accepts_prequant = True
        if (
            isinstance(attn.q_norm, GemmaRMSNorm)
            and isinstance(attn.k_norm, GemmaRMSNorm)
            and attn.rotary_emb.is_neox_style
            and attn.rotary_emb.rotary_dim == 64
            and attn.num_heads == 16
            and attn.num_kv_heads == 1
        ):
            attn._m31_fly_qknr_fn = qknr.qkv_norm_rope_inplace
            attn._m31_fly_qknr_cs = attn.rotary_emb.cos_sin_cache_as(torch.bfloat16)
    model._m31_draft_ready = True


def _can_fuse(model, tp, device):
    """All ranks must agree before opening peer handles or recording graphs."""
    host = require_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host")
    ar = require_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce")
    peers = host.exchange(device.index, tp.rank_in_group, tp.cpu_group)
    layers = [layer.decoder_layer for layer in model.layers]
    norms = [model.norm]
    for layer in layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
    supported = (
        not ar.unsupported_reason(4, 6144)
        and torch.cuda.device_count() >= 4
        and len(set(peers)) == 4
        and all(
            torch.cuda.can_device_access_peer(device.index, peer)
            for peer in peers
            if peer != device.index
        )
        and all(
            isinstance(norm, GemmaRMSNorm)
            and norm.weight.shape == (6144,)
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.device == device
            and norm.weight.is_contiguous()
            for norm in norms
        )
        and all(
            not layer.self_attn.o_proj.reduce_results
            and not layer.mlp.down_proj.reduce_results
            for layer in layers
        )
    )
    return all(host.exchange(supported, tp.rank_in_group, tp.cpu_group))


def install_fused_runtime(model):
    from sglang.srt.models import m31_context_live
    from sglang.srt.models.minimax_common.amd import m31_akr_post_norm

    if not getattr(model, "_m31_draft_ready", False):
        return
    if hasattr(model, "_m31_draft_runtime"):
        return
    m31_context_live.prepare_op(model)
    parallel = get_parallel()
    tp = parallel.tp_group
    device = model.norm.weight.device
    if not m31_akr_post_norm._supported(parallel) or not _can_fuse(model, tp, device):
        logger.info("MiniMax draft using separate residual updates for this TP layout")
        return
    runtime = _DraftRuntime(tp, device, model.layers[0].decoder_layer)
    model._m31_draft_runtime = runtime
    model._m31_post_norm_capture = runtime.comm.capture
    logger.info("Enabled MiniMax TP4 draft projection and fused residual updates")


def warmup_vocab_gather_norm(model):
    # The target owns this peer gather. The draft borrows it with its own norm.
    vg = getattr(model.embed_tokens, "_m31_vocab_gather", None)
    if vg is not None and hasattr(model, "_m31_draft_runtime"):
        weight = model.layers[0].decoder_layer.input_layernorm.weight
        model._m31_draft_runtime.vocab.warmup_vocab_gather_gemma_mxfp8(vg, weight)


class _DraftRuntime:
    def __init__(self, tp, device, first):
        norm = require_op("norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144")
        comm = require_op("norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144")
        activation = require_op("activation.minimax_m31.mxfp8.swiglu_oai_i3072")
        gate = require_op("gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072")
        self.vocab = require_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144")
        self.gemm = require_op("gemm.minimax_m31.mxfp8")
        self.norm = norm.gemma_rmsnorm_mxfp8
        self.swiglu = activation.swiglu_oai_mxfp8
        self.gate_swiglu = gate.mxfp8_gateup_swiglu_bf16
        self.comm = comm.Bf16ArNormComm(tp.rank_in_group, tp.cpu_group, device)
        tp.on_destroy(self.comm.close)
        self.comm.warm_up(
            first.input_layernorm.weight, first.input_layernorm.variance_epsilon
        )
        activation.warmup_swiglu_oai_mxfp8(device=device, forms=("bf16_chain",))
        norm.warmup_gemma_rmsnorm_mxfp8(device=device)
        codes = torch.zeros((16, 6144), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.full((32, 192), 127, dtype=torch.uint8, device=device)
        gu = first.mlp.gate_up_proj
        gate.warmup_mxfp8_gateup_swiglu_bf16(
            codes, scales, gu.weight, gu.weight_scale_inv, forms=("bf16_chain",)
        )

    def down_partial(self, mlp, q, scales, rows):
        gate, down = mlp.gate_up_proj, mlp.down_proj
        # The draft rounds intermediate activations to BF16, unlike the target.
        if rows <= 8 and q.shape[0] == 16:
            act = self.gate_swiglu(
                q,
                scales,
                gate.weight,
                gate.weight_scale_inv,
                rows,
                mlp.swiglu_alpha,
                1.0,
                mlp.swiglu_limit,
                form="bf16_chain",
            )
            return self.gemm.mxfp8_linear(
                act, down.weight, down.weight_scale_inv, torch.bfloat16
            )
        gate_up = self.gemm.mxfp8_gemm_prequant(
            q, scales, gate.weight, gate.weight_scale_inv, torch.bfloat16, rows
        )
        tile = self.gemm.prequant_code_tile_rows(rows, 6144, 3072, torch.bfloat16)
        codes, scales = self.swiglu(
            gate_up, mlp.swiglu_alpha, 1.0, mlp.swiglu_limit, tile, form="bf16_chain"
        )
        return self.gemm.mxfp8_gemm_prequant(
            codes, scales, down.weight, down.weight_scale_inv, torch.bfloat16, rows
        )


def forward_fused(model, input_ids, positions, forward_batch, input_embeds):
    runtime = getattr(model, "_m31_draft_runtime", None)
    if runtime is None or torch.compiler.is_compiling() or is_in_breakable_cuda_graph():
        return None
    rows = input_ids.numel() if input_embeds is None else input_embeds.shape[0]
    if not 1 <= rows <= 2048 or get_forward().sp_active:
        return None
    comm, gemm = runtime.comm, runtime.gemm
    qkv_tile = gemm.prequant_code_tile_rows(rows, 2304, 6144, torch.bfloat16)
    gate_tile = gemm.prequant_code_tile_rows(rows, 6144, 6144, torch.bfloat16)

    norm = model.layers[0].decoder_layer.input_layernorm
    vg = getattr(model.embed_tokens, "_m31_vocab_gather", None)
    if input_embeds is None and vg is not None:
        q, scales, residual = runtime.vocab.vocab_gather_gemma_mxfp8(
            input_ids.reshape(-1).contiguous(),
            vg,
            norm.weight,
            norm.variance_epsilon,
            qkv_tile,
        )
    else:
        residual = (
            model.forward_embed(input_ids) if input_embeds is None else input_embeds
        )
        q, scales = runtime.norm(residual, norm.weight, norm.variance_epsilon, qkv_tile)

    for i, wrapper in enumerate(model.layers):
        layer = wrapper.decoder_layer
        partial = layer.self_attn(
            positions=positions,
            hidden_states=(q, scales, rows),
            forward_batch=forward_batch,
        )
        norm = layer.post_attention_layernorm
        q, scales, residual = comm.ar_add_rmsnorm_mxfp8(
            partial,
            residual,
            norm.weight,
            norm.variance_epsilon,
            code_tile_rows=gate_tile,
            owned_residual=True,
        )
        partial = runtime.down_partial(layer.mlp, q, scales, rows)
        if i + 1 == len(model.layers):
            hidden, _ = comm.ar_add_rmsnorm(
                partial,
                residual,
                model.norm.weight,
                model.norm.variance_epsilon,
                owned_residual=True,
            )
            return hidden
        norm = model.layers[i + 1].decoder_layer.input_layernorm
        q, scales, residual = comm.ar_add_rmsnorm_mxfp8(
            partial,
            residual,
            norm.weight,
            norm.variance_epsilon,
            code_tile_rows=qkv_tile,
            owned_residual=True,
        )
