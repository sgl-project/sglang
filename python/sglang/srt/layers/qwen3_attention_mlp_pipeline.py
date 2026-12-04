"""Qwen3 prefill attention-output projection, residual norm, and MLP pipeline."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.ops import keep_output
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.runtime_context import (
    attention_backends,
    get_exec,
    get_flags,
    get_parallel,
    get_spec,
)

logger = logging.getLogger(__name__)

TOKENS = 8192
ATTENTION_ROWS = 4096
MLP_ROWS = 2048
_TP4_FOUR_CHUNK_VARIANT = "qwen3_attn4_mlp4_tp4_parallel"
_MODES = {
    "parallel": ("qwen3_attn2_mlp4_parallel", 2, ATTENTION_ROWS, MLP_ROWS),
    "parallel2_2_tp2": (
        "qwen3_attn2_mlp2_tp2_parallel",
        2,
        ATTENTION_ROWS,
        ATTENTION_ROWS,
    ),
    "parallel4": ("qwen3_attn4_mlp4_parallel", 2, MLP_ROWS, MLP_ROWS),
    "parallel2_2": ("qwen3_attn2_mlp2_parallel", 4, ATTENTION_ROWS, ATTENTION_ROWS),
    "parallel_tp4": ("qwen3_attn2_mlp4_tp4_parallel", 4, ATTENTION_ROWS, MLP_ROWS),
    "parallel4_tp4": (_TP4_FOUR_CHUNK_VARIANT, 4, MLP_ROWS, MLP_ROWS),
}
_CAPTURE_VARIANTS = {
    variant: (tp_size, attention_rows, mlp_rows)
    for variant, tp_size, attention_rows, mlp_rows in _MODES.values()
}


_current = ContextVar("qwen3_prefill_overlap", default=None)


def current_pipeline():
    if torch.compiler.is_compiling():
        return None
    return _current.get()


@contextmanager
def capture_scope(overlap):
    """Select a topology only while its warmups and graph are being captured."""
    token = _current.set(overlap)
    try:
        yield
    finally:
        _current.reset(token)


def eligible_batch(batch, *, for_capture=False):
    """Host-only, per-forward domain; longer requests may have an eligible first chunk."""
    return (
        batch.batch_size == 1
        and batch.num_running_decode_reqs == 0
        and batch.input_ids.shape[0] == TOKENS
        and batch.global_num_token_non_padded_cpu == TOKENS
        and batch.logical_forward_mode.is_extend_without_speculative()
        and batch.forward_mode.is_extend_without_speculative()
        and list(batch.extend_seq_lens_cpu) == [TOKENS]
        and list(batch.extend_prefix_lens_cpu) == [0]
        and batch.req_pool_indices.shape[0] == 1
        and batch.spec_info is None
        and not batch.contains_mm_inputs()
        and batch.replace_embeds is None
        and getattr(batch, "mm_input_embeds", None) is None
        and (for_capture or batch.input_embeds is None)
        and batch.mamba_track_mask is None
        and getattr(batch, "_original_batch_size", None) in (None, 1)
    )


def _boundary_ok(layer, batch):
    boundary = layer.ffn_boundary
    path = boundary.plan.path_for(batch)
    return (
        boundary.plan.variant_for(batch) is BatchVariant.ORDINARY
        and boundary.declaration.row_transport is None
        and boundary.plan.fusions is None
        and path.output.group is SumGroup.TP
        and path.output.sum_impl is None
        and path.output.transform is None
        and path.output_move is keep_output
        and not path.output_move_completes_sum
        and not path.returns_over_dp
        and not path.writes_at_handoff
        and path.output.update.is_plain_add
        and not path.output.update.applied_at_exit
        and not path.output.update.writes_stream
    )


def _quant_ok(layer, group):
    mlp = layer.mlp
    if (
        type(mlp).__name__ != "Qwen2MLP"
        or type(mlp.act_fn).__name__ != "SiluAndMul"
        or mlp._enable_silu_fp4_quant_fusion
        or mlp.down_proj.reduce_results
        or mlp.down_proj.tp_group is not group
        or mlp.gate_up_proj.tp_group is not group
    ):
        return False
    return all(
        _projection_quant_ok(projection)
        for projection in (mlp.gate_up_proj, mlp.down_proj)
    )


def _projection_quant_ok(projection):
    scheme = getattr(projection, "scheme", None)
    return (
        type(scheme).__name__ == "CompressedTensorsW8A8Fp8"
        and scheme.strategy == "channel"
        and scheme.weight_block_size is None
        and not scheme.is_static_input_scheme
        and projection.input_scale is None
        and projection.bias is None
        and projection.weight.ndim == 2
        and projection.weight_scale.numel() == projection.weight.shape[1]
    )


def _capture_eligible(runner, tp_size):
    mr, p, comm, flags = (
        runner.model_runner,
        get_parallel(),
        get_exec().comm,
        get_flags(),
    )
    cfg = mr.model_config.hf_text_config
    return (
        cfg.model_type == "qwen3"
        and cfg.hidden_size == 4096
        and cfg.intermediate_size == 12288
        and cfg.num_hidden_layers == 36
        and type(mr.model).__name__ == "Qwen3ForCausalLM"
        and p.tp_size == p.attn_tp_size == tp_size
        and p.pp_size == p.attn_dp_size == p.attn_cp_size == p.attn_dcp_size == 1
        and p.moe_ep_size == p.moe_dp_size == 1
        and not p.enable_cp_tp_group_sharing
        and torch.device(mr.device).type == "cuda"
        and torch.cuda.get_device_capability(mr.device) == (12, 0)
        and mr.dtype == torch.bfloat16
        and TOKENS in runner.capture_num_tokens
        and type(runner.backend).__name__ == "BreakableCudaGraphBackend"
        and not get_exec().graph.debug_cuda_graph
        and attention_backends()[0] == "flashinfer"
        and not runner.enable_lora
        and not mr.is_draft_worker
        and not get_spec().speculative_algorithm
        and not get_exec().features.enable_mis
        and get_exec().deterministic.rl_on_policy_target is None
        and not flags.sp.enabled
        and not flags.moe.tbo_enabled
        and not flags.moe.sbo_enabled
        and not comm.enable_symm_mem
        and not comm.enable_mscclpp
        and not comm.enable_torch_symm_mem
        and not comm.enable_quant_communications
        and comm.flashinfer_allreduce_fusion_backend is None
    )


def capture_variant(runner, request):
    mode = request.mode
    if mode == "off":
        return None
    if mode not in _MODES:
        logger.warning("Ignoring unsupported Qwen3 prefill pipeline mode %r", mode)
        return None
    variant, tp_size, _, _ = _MODES[mode]
    if get_fused_op_backend() is not None or is_batch_invariant_mode_enabled():
        return None
    if runner.model_runner.dtype != torch.bfloat16:
        return None
    return variant if _capture_eligible(runner, tp_size) else None


def _norm_ok(norm):
    method = getattr(norm, "_forward_method", None)
    return (
        type(norm) is RMSNorm
        and norm.variance_size_override is None
        and not norm.fp32_residual
        and not norm.cast_x_before_out_mul
        and norm.override_orig_dtype is None
        and norm._quant_linear is None
        and (
            method is None or getattr(method, "__func__", None) is RMSNorm.forward_cuda
        )
    )


def _native_routes(group, whole, tp_size, attention_rows, mlp_rows):
    pynccl = group.get_available_pynccl_comm()
    # NCCL can change rank accumulation order with message size and version.
    rows = (
        (attention_rows,) if attention_rows == mlp_rows else (attention_rows, mlp_rows)
    )
    return (
        pynccl is not None
        and not pynccl.disabled
        and (tp_size != 4 or pynccl.nccl_version == 22809)
        and all(
            group._resolve_outplace_all_reduce_method(value) is None
            for value in (whole, *(whole[:n] for n in rows))
        )
    )


def make_capture_overlap(runner, batch, key):
    if (
        key.size != TOKENS
        or key.variant_label is not None
        or key.attention_variant not in _CAPTURE_VARIANTS
        or not eligible_batch(batch, for_capture=True)
    ):
        return None
    parallel = get_parallel()
    tp_size, attention_rows, mlp_rows = _CAPTURE_VARIANTS[key.attention_variant]
    group = parallel.tp_group
    layers = list(runner.model_runner.model.model.layers)
    if (
        parallel.tp_size != tp_size
        or parallel.attn_tp_group is not group
        or len(layers) != 36
    ):
        return None
    for layer in layers:
        if (
            type(layer).__name__ != "Qwen3DecoderLayer"
            or type(layer.self_attn).__name__ != "Qwen3Attention"
            or not _boundary_ok(layer, batch)
            or not _quant_ok(layer, group)
            or not _norm_ok(layer.ffn_boundary.norm)
            or layer.self_attn.o_proj.tp_group is not group
            or layer.self_attn.o_proj.reduce_results
            or not _projection_quant_ok(layer.self_attn.o_proj)
            or not layer.ffn_boundary.can_prepare_completed_attention_chunks(
                layer.attn_boundary, batch, group=SumGroup.ATTN_TP
            )
        ):
            return None
    # Header-only output-shape probes; no allocation/tensor value read/SUM.
    model_runner = runner.model_runner
    if model_runner.dtype != torch.bfloat16:
        return None
    weight = model_runner.model.model.embed_tokens.weight
    if (
        not weight.is_cuda
        or weight.dtype != model_runner.dtype
        or weight.ndim != 2
        or weight.shape[0] < TOKENS
        or weight.shape[1] != 4096
        or not weight.is_contiguous()
    ):
        return None
    whole = weight[:TOKENS]
    if not _native_routes(group, whole, tp_size, attention_rows, mlp_rows):
        return None
    return Qwen3AttentionMLPPipeline(
        layers,
        model_runner.device,
        group,
        attention_rows,
        mlp_rows,
        model_runner.dtype,
    )


class Qwen3AttentionMLPPipeline:
    communication_backend = "pynccl"

    def __init__(self, layers, device, group, attention_rows, mlp_rows, dtype):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate pipeline resources before CUDA graph capture")
        self.group = group
        self.dtype = dtype
        self.piece_tokens = mlp_rows
        self.attention_rows = attention_rows
        self.models = {layer.layer_id: layer for layer in layers}
        self.attentions = {id(layer.self_attn): layer for layer in layers}
        self.captured_layers = set()
        self.comm = torch.cuda.Stream(device=device)
        self.events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in range(TOKENS // mlp_rows)
        ]
        self.owners = None
        self.attention_events = [
            (torch.cuda.Event(), torch.cuda.Event())
            for _ in range(TOKENS // attention_rows)
        ]

    def _check_partial(self, value, rows, device):
        if (
            type(value) is not torch.Tensor
            or value.shape != (rows, 4096)
            or value.dtype != self.dtype
            or value.device != device
            or not value.is_contiguous()
        ):
            raise RuntimeError(
                f"native projection/SUM must return a contiguous {self.dtype} partial"
            )

    def _sum(self, partial, compute, events):
        ready, done = events
        ready.record(compute)
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(ready)
            partial.record_stream(self.comm)
            value = self.group.all_reduce(partial)
            done.record(self.comm)
        self._check_partial(value, partial.shape[0], partial.device)
        value.record_stream(compute)
        return value

    def run(self, attention, x, batch):
        layer = self.attentions.get(id(attention))
        if (
            layer is None
            or type(x) is not torch.Tensor
            or x.shape != (TOKENS, attention.o_proj.weight.shape[0])
            or x.dtype != self.dtype
            or not x.is_cuda
            or not x.is_contiguous()
        ):
            raise RuntimeError("captured Qwen3 attention output contract changed")
        attention_rows = self.attention_rows
        mlp_rows = self.piece_tokens
        preparation = layer.ffn_boundary.begin_completed_attention_chunks(
            layer.attn_boundary,
            batch,
            group=SumGroup.ATTN_TP,
            chunk_rows=attention_rows,
            chunk_count=TOKENS // attention_rows,
        )
        if (
            preparation.residual.shape != (TOKENS, 4096)
            or preparation.residual.dtype != self.dtype
            or preparation.residual.device != x.device
        ):
            raise RuntimeError(
                f"pipeline requires the original full {self.dtype} residual"
            )
        compute = torch.cuda.current_stream(x.device)
        keep, attention_sums, mlp_sums = [x, preparation], [], []
        # Enqueue all attention reductions before the MLP reductions.
        for part, start in enumerate(range(0, TOKENS, attention_rows)):
            partial, _ = attention.o_proj(x[start : start + attention_rows])
            self._check_partial(partial, attention_rows, x.device)
            value = self._sum(partial, compute, self.attention_events[part])
            keep.extend((partial, value))
            attention_sums.append(value)
        for part, value in enumerate(attention_sums):
            compute.wait_event(self.attention_events[part][1])
            normalized = preparation.prepare_part(part * attention_rows, value)
            keep.append(normalized)
            for start in range(0, attention_rows, mlp_rows):
                piece = (part * attention_rows + start) // mlp_rows
                partial = layer.mlp(
                    normalized[start : start + mlp_rows], forward_batch=batch
                )
                self._check_partial(partial, mlp_rows, x.device)
                reduced = self._sum(partial, compute, self.events[piece])
                keep.extend((partial, reduced))
                mlp_sums.append(reduced)
        for _, done in self.events:
            compute.wait_event(done)
        result = torch.cat(mlp_sums, dim=0)
        output = preparation.finish(result)
        self.owners = (keep, attention_sums, mlp_sums, result, output)
        if torch.cuda.is_current_stream_capturing():
            self.captured_layers.add(layer.layer_id)
        return output
