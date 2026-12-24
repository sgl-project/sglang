# SPDX-License-Identifier: Apache-2.0
"""MiniMax TP4 residual reductions and shared vocabulary reads on gfx950."""

import logging
from functools import partial

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_forward,
    get_lora,
    get_parallel,
)

from .minimax_m3_hip import NormFp8Readout

logger = logging.getLogger(__name__)


def _eligible(x, residual, batch, norm, decoder):
    return (
        decoder is not None
        and batch.forward_mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        and not batch.can_run_tbo
        and batch.tbo_parent_token_range is None
        and not torch.compiler.is_compiling()
        and not is_in_prefill_graph_scope()
        and not is_in_breakable_cuda_graph()
        and not get_forward().sp_active
        and residual is not None
        and isinstance(x, torch.Tensor)
        and x.shape[0] in range(4, 1025, 4)
        and x.is_contiguous()
        and x.device == residual.device == norm.weight.device
        and decoder.accepts(x, residual)
    )


def _reduce_and_read(x, residual, batch, norm):
    decoder = getattr(norm, "_m31_post_norm", None)
    if not _eligible(x, residual, batch, norm, decoder):
        return None
    return decoder.add_rmsnorm(
        residual, norm.weight, norm.variance_epsilon, partial=x, owned_residual=True
    )


class PostNormReadout(NormFp8Readout):
    # The boundary still owns the residual write and the ordinary fallback.
    completing_fusions = (
        ReadoutFusion(SumGroup.ATTN_TP, _reduce_and_read, reads=True),
    )


def _supported(p):
    """Target and draft share a single local group with identical rank ordering."""
    tp = p.tp_group
    return (
        p.nnodes == p.pp_size == p.dp_size == p.dcp_size == 1
        and p.moe_ep_size == p.moe_dp_size == p.attn_dp_size == p.attn_cp_size == 1
        and tp.world_size == 4
        and list(tp.ranks) == [0, 1, 2, 3]
        and p.attn_tp_group.ranks == p.moe_tp_group.ranks == tp.ranks
        and p.attn_tp_group.rank_in_group
        == p.moe_tp_group.rank_in_group
        == tp.rank_in_group
        and not p.enable_attn_tp_input_scattered
        and not p.enable_layernorm_sp
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_exec().overlap.enable_single_batch_overlap
        and not get_lora().enable_lora
        and not get_flags().capture.enable_torch_compile
        and not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
    )


def _check_layers(model, device):
    """Validate every adjacent pair before replacing either TP reduction."""
    from .m31_akr_projection import AkrProjection

    def packed(proj):
        return (
            isinstance(proj.quant_method, AkrProjection) and proj.quant_method._packed
        )

    def gemma(norm):
        return (
            isinstance(norm, GemmaRMSNorm)
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.shape == (6144,)
            and norm.weight.is_contiguous()
            and norm.weight.device == device
        )

    if not (
        model.start_layer == 0
        and model.end_layer == len(model.layers) == 60
        and model.use_gemma_norm
        and model.finalize_norm is None
        and gemma(model.layers[0].input_layernorm)
    ):
        raise ValueError("Expected all 60 MiniMax layers with Gemma normalization")
    for i, layer in enumerate(model.layers):
        mlp = layer.mlp
        boundary = layer.ffn_boundary
        proj = layer.self_attn.o_proj
        nxt = model.layers[i + 1] if i + 1 < model.end_layer else None
        norm, attn = layer._mega_moe_next
        if not (
            isinstance(boundary.declaration.read, PostNormReadout)
            and boundary.declaration.row_transport is None
            and boundary.fusions is None
            and not proj.reduce_results
            and packed(proj)
            and layer.self_attn.disable_index_value
            and layer.is_layer_sparse == (i >= 3)
            and norm is (nxt.input_layernorm if nxt is not None else model.norm)
            and attn is (nxt.self_attn if nxt is not None else None)
            and gemma(layer.post_attention_layernorm)
            and gemma(norm)
        ):
            raise ValueError(f"Unsupported MiniMax residual boundary at layer {i}")
        if attn is not None:
            qkv = attn._fused_qkv_index
            if not (
                getattr(qkv, "_m31_akr_mxfp8", False)
                and qkv.weight.device == device
                and qkv.weight.shape == (2560, 6144)
                and qkv.weight.dtype == torch.float8_e4m3fn
            ):
                raise ValueError(f"Expected packed MXFP8 QKV following layer {i}")
        if layer.is_layer_sparse:
            if mlp._mxfp4_moe is None or mlp._mxfp4_weights.shared_weights is None:
                raise ValueError(f"Expected MXFP4 MoE with shared expert at layer {i}")
        elif mlp.down_proj.reduce_results or not (
            packed(mlp.gate_up_proj) and packed(mlp.down_proj)
        ):
            raise ValueError(f"Expected rank-local MXFP8 FFN at layer {i}")


def _ffn_and_read(decoder, layer, x, batch, owned_residual=False):
    """Complete the rank-local FFN and read the next layer's normalized input."""
    stream = batch.residual_stream
    residual = stream.residual
    norm, attn = layer._mega_moe_next
    if (
        stream.pending is not None
        or stream.transport is not None
        or not _eligible(x, residual, batch, norm, decoder)
        or get_forward().defer_moe_finalize
        or not decoder.supports(x.shape[0])
    ):
        return None

    # The four-slot reduction emits MXFP8 codes. The final norm needs BF16.
    mlp = layer.mlp
    slots = shared = output = None
    if not layer.is_layer_sparse:
        output = mlp(x, forward_batch=batch)
    elif attn is None:
        output = mlp._mxfp4_moe(x, mlp._mxfp4_weights)
    else:
        slots, shared = mlp._mxfp4_moe(x, mlp._mxfp4_weights, return_partials=True)
    out, updated = decoder.add_rmsnorm(
        residual,
        norm.weight,
        norm.variance_epsilon,
        partial=output,
        slots=slots,
        shared=shared,
        gemm_weight=attn._fused_qkv_index.weight if attn is not None else None,
        owned_residual=owned_residual,
    )
    if attn is not None:
        from .m31_akr_qkv import AkrQkvInput

        out = AkrQkvInput(*out, x.shape[0])
    return out, updated


def _install_vocab_gather(model, tp, host, device):
    """The target owns the IPC mapping. The draft borrows the same embedding."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    embed = model.embed_tokens
    eligible = (
        isinstance(embed, VocabParallelEmbedding)
        and embed.tp_size == 4
        and embed.num_added_embeddings == 0
        and embed.org_vocab_size == embed.num_embeddings_padded
        and embed.weight.shape == (embed.num_embeddings_padded // 4, 6144)
        and embed.weight.dtype == torch.bfloat16
        and embed.weight.is_contiguous()
        and embed.weight.device == device
        and embed.output_dtype is None
    )
    if not all(host.exchange(eligible, tp.rank_in_group, tp.cpu_group)):
        return
    gather = require_op("embedding.minimax_m31.bf16.vocab_gather_h6144")
    norm = require_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144")
    vg = gather.VocabGather(embed.weight.detach(), tp.rank_in_group, tp.cpu_group)
    tp.on_destroy(vg.close)
    vg.warm_up()
    norm.warmup_vocab_gather_gemma_mxfp8(vg, model.layers[0].input_layernorm.weight)
    embed._m31_vocab_gather = vg
    embed._m31_vocab_gather_norm_warmed = True


def install(target):
    """Install once after packing target projections and before graph capture."""
    if not torch.version.hip or hasattr(target, "_m31_post_norm_capture"):
        return
    from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled

    if not tp4_enabled() or target.model is None or not _supported(get_parallel()):
        return
    from sglang.kernels.plugin_kernels.amd.ops import require_op

    ar = require_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce")
    host = require_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host")
    tp = get_parallel().tp_group
    rank = tp.rank_in_group
    device = torch.device("cuda", torch.cuda.current_device())
    peers = host.exchange(device.index, rank, tp.cpu_group)
    # All ranks must agree before any rank opens peer handles.
    error = None
    try:
        reason = ar.unsupported_reason(tp.world_size, 6144)
        if reason:
            raise ValueError(reason)
        if len(set(peers)) != 4 or not all(
            torch.cuda.can_device_access_peer(device.index, peer)
            for peer in peers
            if peer != device.index
        ):
            raise ValueError("Expected four peer-accessible devices")
        if tp.qr_comm is not None and not tp.qr_comm.disabled:
            raise ValueError("Expected uncompressed TP reductions")
        _check_layers(target.model, device)
        host.check_ipc(device)
    except Exception as exc:
        error = repr(exc)
    errors = host.exchange(error, rank, tp.cpu_group)
    if any(errors):
        logger.warning("MiniMax TP4 fused residuals unavailable: %s", errors)
        return

    norm = target.model.layers[0].post_attention_layernorm
    decoder = ar.DecoderArNorm(
        rank,
        tp.cpu_group,
        device,
        norm.weight.detach(),
        norm.variance_epsilon,
        moe=target.model.layers[3].mlp._mxfp4_weights,
    )
    tp.on_destroy(decoder.close)
    target._m31_post_norm_capture = decoder.capture
    _install_vocab_gather(target.model, tp, host, device)
    ffn_and_read = partial(_ffn_and_read, decoder)
    for layer in target.model.layers:
        layer.post_attention_layernorm._m31_post_norm = decoder
        layer._m31_ffn_norm = ffn_and_read
