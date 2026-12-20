# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 target attention partial -> BF16 FFN input on gfx950."""
import ctypes
import logging
import os
from contextlib import contextmanager
from functools import cache, partial

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_forward,
    get_lora,
    get_parallel,
)

from .minimax_m3_hip import NormFp8Readout

logger = logging.getLogger(__name__)
# Checked C64 graph sizes for TP4 with a three-token draft.
_ROWS = tuple(range(4, 1025, 4))


@cache
def _report():
    logger.info("M3.1 consuming AKR post-attention BF16 TP4 reduction and Gemma norm")


def _reduce_and_read(x, residual, batch, norm):
    """The boundary supplies a plain add with an outstanding attention TP sum."""
    if (
        batch.forward_mode not in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        or batch.can_run_tbo
        or batch.tbo_parent_token_range is not None
        or torch.compiler.is_compiling()
        or is_in_prefill_graph_scope()
        or is_in_breakable_cuda_graph()
        or get_forward().sp_active
        or residual is None
        or x.shape[0] not in _ROWS
    ):
        return None
    decoder = getattr(norm, "_m31_post_norm", None)
    if (
        decoder is None
        or not decoder.accepts(x, residual)
        or not x.is_contiguous()
        or x.device != norm.weight.device
        or residual.device != x.device
    ):
        return None
    result = decoder.add_rmsnorm(
        residual, norm.weight, norm.variance_epsilon, partial=x, owned_residual=True
    )
    _report()
    return result


class PostNormReadout(NormFp8Readout):
    # Let StageBoundary own the residual write and the normal fallback.
    completing_fusions = (
        ReadoutFusion(SumGroup.ATTN_TP, _reduce_and_read, reads=True),
    )


def _supported(p):
    tp = p.tp_group
    return (
        p.nnodes == p.pp_size == p.dp_size == p.dcp_size == 1
        and p.moe_ep_size == p.moe_dp_size == p.attn_dp_size == p.attn_cp_size == 1
        and tp.world_size == 4
        and list(tp.ranks) == [0, 1, 2, 3]
        and p.attn_tp_group.ranks == p.moe_tp_group.ranks == tp.ranks
        and p.attn_tp_group.rank_in_group == tp.rank_in_group
        and p.moe_tp_group.rank_in_group == tp.rank_in_group
        and not p.enable_attn_tp_input_scattered
        and not p.enable_layernorm_sp
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_exec().overlap.enable_single_batch_overlap
        and not get_lora().enable_lora
        and not get_flags().capture.enable_torch_compile
        and not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
    )


def _verify_hip(host, device):
    """Check both AKR runtime handles before the first peer wait."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    hip_runtime = _require_amd_op("common.hip_runtime")

    stream = torch.cuda.Stream(device=device)
    stream.synchronize()
    owner = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    address = ctypes.cast(owner.hipGetDevice, ctypes.c_void_p).value
    for lib in (hip_runtime._hip(), host._hip()):
        ordinal = ctypes.c_int(-1)
        if (
            ctypes.cast(lib.hipGetDevice, ctypes.c_void_p).value != address
            or lib.hipGetDevice(ctypes.byref(ordinal))
            or ordinal.value != device.index
            or lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
        ):
            raise RuntimeError("AKR post-attention HIP runtime, device or stream mismatch")
    sample = torch.empty((320, 6144), dtype=torch.bfloat16, device=device)
    host._alloc_handle(sample.data_ptr())


def _check_layers(model, device):
    from .m31_akr_projection import AkrProjection

    if not (
        model.start_layer == 0
        and model.end_layer == len(model.layers) == 60
        and model.use_gemma_norm
        and model.finalize_norm is None
    ):
        raise ValueError("Expected the 60-layer target with Gemma norms")
    for layer in model.layers:
        norm = layer.post_attention_layernorm
        proj = layer.self_attn.o_proj
        if not (
            isinstance(layer.ffn_boundary.declaration.read, PostNormReadout)
            and isinstance(norm, GemmaRMSNorm)
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.shape == (6144,)
            and norm.weight.is_contiguous()
            and norm.weight.device == device
            and not proj.reduce_results
            and isinstance(proj.quant_method, AkrProjection)
            and proj.quant_method._packed
            and layer.self_attn.disable_index_value
        ):
            raise ValueError(f"Unsupported MiniMax attention tail at {layer.layer_id}")


@contextmanager
def _capture(decoder):
    # The pinned library fills the table after capture, before the first replay.
    table = decoder.staged._inplace
    start = table._filled
    with decoder.capture():
        yield
    added = table._filled - start
    if added:
        logger.info("M3.1 AKR post-attention registered %d graph inputs", added)


def install(target):
    """Once per target after projection packing and before sizing the KV cache."""
    p = get_parallel()
    if target.model is None or not _supported(p):
        logger.warning("Skipping M3.1 AKR post-attention outside the TP4 target recipe")
        return

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    ar = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce")
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    host = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host")

    tp = p.tp_group
    rank = tp.rank_in_group
    dev_idx = torch.cuda.current_device()
    device = torch.device("cuda", dev_idx)
    peer_devs = host.exchange(dev_idx, rank, tp.cpu_group)
    error = None
    try:
        reason = ar.unsupported_reason(4, 6144)
        if reason:
            raise ValueError(reason)
        if (
            torch.cuda.device_count() < 4
            or len(set(peer_devs)) != 4
            or not all(
                torch.cuda.can_device_access_peer(dev_idx, i)
                for i in peer_devs
                if i != dev_idx
            )
            or os.getenv("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE") != "NONE"
            or envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4.get()
        ):
            raise ValueError("Expected four peer-accessible devices and uncompressed TP")
        _check_layers(target.model, device)
        ffn_norm = envs.SGLANG_MINIMAX_M3_AMD_AKR_FFN_NORM.get()
        if ffn_norm:
            _check_ffn(target.model, device)
        _verify_hip(host, device)
    except Exception as exc:
        error = repr(exc)
    errors = host.exchange(error, rank, tp.cpu_group)
    if any(errors):
        raise RuntimeError(f"M3.1 AKR post-attention collective preflight failed {errors}")
    logger.info("M3.1 post-attention AKR verified HIP device %d (tp_rank=%d)", dev_idx, rank)
    norm = target.model.layers[0].post_attention_layernorm
    decoder = ar.DecoderArNorm(
        rank,
        tp.cpu_group,
        device,
        norm.weight.data,
        norm.variance_epsilon,
        moe=target.model.layers[3].mlp._mxfp4_weights if ffn_norm else None,
    )
    target._m31_post_norm_capture = partial(_capture, decoder)
    if os.getenv("M31_V1_VOCAB_GATHER", "1") != "0":
        _install_vocab_gather(target.model, rank, tp.cpu_group)
    for layer in target.model.layers:
        layer.post_attention_layernorm._m31_post_norm = decoder
        if ffn_norm:
            layer._m31_ffn_norm = partial(_ffn_and_read, decoder)


def _check_ffn(model, device):
    from .m31_akr_projection import AkrProjection

    for i, layer in enumerate(model.layers):
        mlp = layer.mlp
        nxt = model.layers[i + 1] if i + 1 < model.end_layer else None
        norm, attn = layer._mega_moe_next
        if not (
            layer.is_layer_sparse == (i >= 3)
            and layer.ffn_boundary.declaration.row_transport is None
            and layer.ffn_boundary.plan.fusions is None
            and norm is (nxt.input_layernorm if nxt is not None else model.norm)
            and attn is (nxt.self_attn if nxt is not None else None)
            and isinstance(norm, GemmaRMSNorm)
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.shape == (6144,)
            and norm.weight.is_contiguous()
            and norm.weight.device == device
        ):
            raise ValueError(f"Unsupported MiniMax FFN boundary at {i}")
        if attn is not None:
            qkv = attn._fused_qkv_index
            if not (
                getattr(qkv, "_m31_akr_mxfp8", False)
                and qkv.weight.device == device
                and qkv.weight.shape == (2560, 6144)
                and qkv.weight.dtype == torch.float8_e4m3fn
            ):
                raise ValueError(f"Expected packed next MXFP8 QKV at {i}")
        if layer.is_layer_sparse:
            if mlp._mxfp4_moe is None or mlp._mxfp4_weights.shared_weights is None:
                raise ValueError(f"Expected packed MXFP4 MoE with shared expert at {i}")
        elif mlp.down_proj.reduce_results or not all(
            isinstance(proj.quant_method, AkrProjection) and proj.quant_method._packed
            for proj in (mlp.gate_up_proj, mlp.down_proj)
        ):
            raise ValueError(f"Expected rank-local dense MXFP8 FFN at {i}")


@cache
def _report_ffn(route):
    logger.info("M3.1 consuming AKR FFN %s", route)


def _ffn_and_read(decoder, layer, x, batch, owned_residual=False):
    """Take ownership of the rank-local FFN, its TP sum and the next norm."""
    stream = batch.residual_stream
    residual = stream.residual
    if (
        batch.forward_mode not in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        or batch.can_run_tbo
        or batch.tbo_parent_token_range is not None
        or torch.compiler.is_compiling()
        or is_in_prefill_graph_scope()
        or is_in_breakable_cuda_graph()
        or get_forward().sp_active
        or get_forward().defer_moe_finalize
        or stream.pending is not None
        or stream.transport is not None
        or residual is None
        or not isinstance(x, torch.Tensor)
        or not decoder.accepts(x, residual)
        or not x.is_contiguous()
        or x.shape[0] not in _ROWS
        or not decoder.supports(x.shape[0])
        or x.device != residual.device
        or x.device != layer._mega_moe_next[0].weight.device
    ):
        return None

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    FfnPartial = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce").FfnPartial

    from .m31_akr_qkv import AkrQkvInput

    # After this point never retry a collective on the ordinary path.
    norm, attn = layer._mega_moe_next
    mlp = layer.mlp
    if not layer.is_layer_sparse:
        ffn = FfnPartial(partial=mlp(x, forward_batch=batch))
        route = "dense to MXFP8"
    elif attn is None:
        # The final norm must produce BF16. The four-slot tail only emits codes.
        ffn = FfnPartial(partial=mlp._mxfp4_moe(x, mlp._mxfp4_weights))
        route = "final to BF16"
    else:
        slots, shared = mlp._mxfp4_moe(x, mlp._mxfp4_weights, return_partials=True)
        ffn = FfnPartial(slots=slots, shared=shared)
        route = "slots to MXFP8"

    out, updated = decoder.pre_attention(
        ffn,
        residual,
        norm.weight,
        norm.variance_epsilon,
        gemm_weight=attn._fused_qkv_index.weight if attn is not None else None,
        owned_residual=bool(owned_residual),
    )
    if attn is not None:
        out = AkrQkvInput(*out, x.shape[0])
    _report_ffn(route)
    return out, updated


def _install_vocab_gather(model, rank, cpu_group):
    """Install shared TP4 peer VocabGather on target.model.embed_tokens (reused by draft)."""
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    host = _require_amd_op("norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host")

    embed = getattr(model, "embed_tokens", None)
    err = None
    try:
        if not (
            isinstance(embed, VocabParallelEmbedding)
            and embed.tp_size == 4
            and embed.num_added_embeddings == 0
            and embed.org_vocab_size == embed.num_embeddings_padded
            and embed.weight.ndim == 2
            and embed.weight.shape[1] == 6144
            and embed.weight.dtype == torch.bfloat16
            and embed.weight.is_contiguous()
            and embed.output_dtype is None
        ):
            raise ValueError("Incompatible embed_tokens for AKR VocabGather")
    except Exception as exc:
        err = repr(exc)
    errs = host.exchange(err, rank, cpu_group)
    if any(errs):
        logger.warning("Skipping AKR VocabGather: %s", errs)
        return
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    VocabGather = _require_amd_op("embedding.minimax_m31.bf16.vocab_gather_h6144").VocabGather

    vg = VocabGather(embed.weight.data, rank, cpu_group)
    vg.warm_up()
    embed._m31_vocab_gather = vg
    if os.getenv("M31_V15_TARGET_VG_NORM", "1") != "0":
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        warmup_vocab_gather_gemma_mxfp8 = _require_amd_op("embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144").warmup_vocab_gather_gemma_mxfp8
        warmup_vocab_gather_gemma_mxfp8(vg, model.layers[0].input_layernorm.weight.data)
        embed._m31_vocab_gather_norm_warmed = True
    logger.info("M31 installed shared AKR VocabGather (+L0 norm) on TP%d", rank)
