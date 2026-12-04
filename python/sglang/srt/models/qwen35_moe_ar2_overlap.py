"""Qwen3.5 prefill graph selection and MoE output reduction overlap."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config_lookup
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    post_experts_reduction_group,
    post_experts_sum_is_one_all_reduce,
)
from sglang.srt.prefill_overlap_plans import QWEN35
from sglang.srt.prefill_overlap_policy import supports_qwen35_geometry
from sglang.srt.runtime_context import get_exec, get_flags, get_parallel, get_spec

ROWS = 8192
HIDDEN_SIZE = 2048
_DEFAULT_AR2_ROWS = 4096
_PARTITION_ROWS = (2048, 4096)
_TP4_NCCL_VERSION = 23007
_MODES = ("off", "parallel")


def _variant_name(enable_ar1, ar1_rows, ar2_rows):
    parts = ["qwen35"]
    if enable_ar1:
        parts.append("ar1_parallel")
        if ar1_rows is not None:
            parts.append(str(ar1_rows))
    if ar2_rows is not None:
        parts.append(f"ar2_parallel_{ar2_rows}")
    return "_".join(parts)


# An enabled AR1 with no row override keeps the established transport-dependent
# partition. The key distinguishes that choice from explicitly requested rows.
_VARIANTS = {
    _variant_name(enable_ar1, ar1_rows, ar2_rows): (enable_ar1, ar1_rows, ar2_rows)
    for enable_ar1, ar1_rows in (
        (False, None),
        (True, None),
        *((True, rows) for rows in _PARTITION_ROWS),
    )
    for ar2_rows in (None, *_PARTITION_ROWS)
    if enable_ar1 or ar2_rows is not None
}
logger = logging.getLogger(__name__)
_current = ContextVar("qwen35_prefill_overlap", default=None)


def current_overlap():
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
        and batch.input_ids.shape[0] == ROWS
        and batch.global_num_token_non_padded_cpu == ROWS
        and batch.logical_forward_mode.is_extend_without_speculative()
        and batch.forward_mode.is_extend_without_speculative()
        and list(batch.extend_seq_lens_cpu) == [ROWS]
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


def owns_variant(variant):
    return variant in _VARIANTS


def capture_variants(runner, request) -> tuple[str, ...]:
    """Try the requested combination before either requested constituent."""
    ar1, ar2 = request.ar1, request.ar2
    if ar1 not in _MODES or ar2 not in _MODES:
        raise ValueError("Qwen3.5 AR1 and AR2 modes must be off or parallel")
    if ar1 == ar2 == "off":
        return ()
    enable_ar1 = ar1 == "parallel"
    ar1_rows = request.ar1_rows if enable_ar1 else None
    ar2_rows = None
    if ar2 == "parallel":
        ar2_rows = _DEFAULT_AR2_ROWS if request.ar2_rows is None else request.ar2_rows
    if any(
        rows is not None and (type(rows) is not int or rows not in _PARTITION_ROWS)
        for rows in (ar1_rows, ar2_rows)
    ):
        raise ValueError("Qwen3.5 prefill partitions must contain 2048 or 4096 rows")
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

    model_runner = runner.model_runner
    cfg = model_runner.model_config.hf_text_config
    parallel, flags, comm = get_parallel(), get_flags(), get_exec().comm
    linear = getattr(model_runner.attn_backend, "linear_attn_backend", None)
    domain = {
        "q35_35b": (
            type(model_runner.model).__name__ == QWEN35
            and supports_qwen35_geometry(cfg)
        ),
        "tp_layout": (
            (parallel.tp_size == 2 or (parallel.tp_size == 4 and request.allow_tp4))
            and parallel.attn_tp_size == parallel.tp_size
            and parallel.pp_size == parallel.attn_dp_size == parallel.attn_cp_size == 1
            and parallel.attn_dcp_size
            == parallel.moe_ep_size
            == parallel.moe_dp_size
            == 1
            and not parallel.enable_cp_tp_group_sharing
        ),
        "native_gdn_gi_bcg": (
            runner.use_captured_attn_metadata
            and not get_exec().graph.debug_cuda_graph
            and type(runner.backend).__name__ == "BreakableCudaGraphBackend"
            and type(linear).__name__ == "GDNAttnBackend"
            and isinstance(linear.kernel_dispatcher.extend_kernel, TritonGDNKernel)
            and linear.state_pool.mamba_cache.temporal.dtype == torch.float32
            and linear.supports_prefill_graph_extend()
        ),
        "ordinary_bf16_sum": (
            not comm.enable_symm_mem
            and not comm.enable_mscclpp
            and not comm.enable_torch_symm_mem
            and not comm.enable_quant_communications
            and comm.flashinfer_allreduce_fusion_backend is None
        ),
        "known_moe": (
            get_moe_a2a_backend().is_none()
            and (
                get_moe_runner_backend().is_auto()
                or get_moe_runner_backend().is_triton()
            )
            and not flags.moe.tbo_enabled
            and not flags.moe.sbo_enabled
            and not flags.sp.enabled
            and not get_exec().moe.enable_paged_experts
        ),
        "no_lora_spec_track_mis": (
            not runner.enable_lora
            and not model_runner.is_draft_worker
            and not get_spec().speculative_algorithm
            and not get_exec().features.enable_mis
            and not runner.mamba_track_enabled
        ),
        "sm120_bf16_8k": (
            torch.device(model_runner.device).type == "cuda"
            and torch.cuda.get_device_capability(model_runner.device) == (12, 0)
            and model_runner.dtype == torch.bfloat16
            and ROWS in runner.capture_num_tokens
            and model_runner.model_config.context_len >= ROWS
        ),
    }
    if not all(domain.values()):
        logger.warning(
            "Qwen3.5 AR1=%s AR2=%s unsupported (%s); original graphs retained",
            ar1,
            ar2,
            ", ".join(k for k, supported in domain.items() if not supported),
        )
        return ()
    variant = _variant_name(enable_ar1, ar1_rows, ar2_rows)
    if not enable_ar1 or ar2_rows is None:
        return (variant,)
    return (
        variant,
        _variant_name(False, None, ar2_rows),
        _variant_name(True, ar1_rows, None),
    )


def _communication_backend(group, whole, *, allow_tp4):
    """Resolve the ordinary whole BF16 route without allocating a workspace."""
    pynccl = group.get_available_pynccl_comm()
    if pynccl is None or pynccl.disabled:
        return None
    if group.world_size == 4:
        # This experiment qualifies only the ordinary in-place NCCL path.
        # A different eligible route must retain the original graph.
        if (
            allow_tp4
            and pynccl.nccl_version == _TP4_NCCL_VERSION
            and group._resolve_outplace_all_reduce_method(whole) is None
        ):
            return "pynccl"
        return None
    if group.world_size != 2:
        return None
    ipc = group.pcie_ipc_comm
    if ipc is None or ipc.disabled or ipc._workspace is None:
        # Admission must not create or tune a workspace lazily.
        return None
    if group._resolve_outplace_all_reduce_method(whole) != "pcie_ipc":
        return None
    return "pcie_ipc"


def make_capture_overlap(runner, forward_batch, shape_key, *, allow_tp4):
    plan = _VARIANTS.get(shape_key.attention_variant)
    if (
        plan is None
        or shape_key.size != ROWS
        or shape_key.variant_label is not None
        or not eligible_batch(forward_batch, for_capture=True)
    ):
        return None
    # Reuse the existing static input slot as a metadata-only shape probe.
    whole = forward_batch.input_embeds
    if (
        type(whole) is not torch.Tensor
        or not whole.is_cuda
        or whole.dtype != torch.bfloat16
        or whole.shape != (ROWS, HIDDEN_SIZE)
        or not whole.is_contiguous()
    ):
        return None
    group = get_parallel().attn_tp_group
    backend = _communication_backend(group, whole, allow_tp4=allow_tp4)
    if backend is None:
        return None
    enable_ar1, requested_ar1_rows, ar2_rows = plan
    layers = [
        layer
        for layer in runner.model_runner.model.modules()
        if type(layer).__name__
        in ("Qwen3_5LinearDecoderLayer", "Qwen3_5AttentionDecoderLayer")
    ]
    ar1_layers = []
    ar1_rows = None
    if enable_ar1:
        from sglang.srt.models.qwen35_gdn_ar1_overlap import capture_partition

        ar1_layers = [layer for layer in layers if hasattr(layer, "linear_attn")]
        ar1_rows = capture_partition(
            ar1_layers,
            forward_batch,
            group,
            whole,
            backend,
            requested_rows=requested_ar1_rows,
        )
        if ar1_rows is None:
            logger.warning(
                "Qwen3.5 AR1 requires the qualified FlashInfer CUTLASS projection "
                "and a compatible attention boundary and BF16 segment SUM route"
            )
            return None
    ar2_partitions = () if ar2_rows is None else (ar2_rows,) * (ROWS // ar2_rows)
    if ar2_partitions:
        rejection = graph_rejection(
            layers, forward_batch, group, whole, backend, ar2_partitions
        )
        if rejection:
            logger.warning(
                "Qwen3.5 AR2 %d-row partition unsupported (%s)",
                ar2_rows,
                ", ".join(rejection),
            )
            return None
    return Qwen35PrefillOverlap(
        group, runner.model_runner.device, backend, ar1_layers, ar1_rows, ar2_partitions
    )


class Qwen35PrefillOverlap:
    """Own the communication stream and event pairs for one captured graph."""

    def __init__(
        self, group, device, communication_backend, layers, ar1_rows, ar2_rows
    ):
        self.ar2_mode = "parallel" if ar2_rows else "off"
        self.group = group
        self.communication_backend = communication_backend
        self.ar2_rows = ar2_rows
        self.ar1_rows = ar1_rows
        self.comm = torch.cuda.Stream(device=device)
        self.ar1 = None
        if ar1_rows is not None:
            from sglang.srt.models.qwen35_gdn_ar1_overlap import GDNPrefillAR1

            self.ar1 = GDNPrefillAR1(
                [layer.linear_attn for layer in layers],
                group,
                device,
                self.comm,
                ar1_rows,
            )
        self.ar2_events = [
            (torch.cuda.Event(), torch.cuda.Event()) for _ in self.ar2_rows
        ]
        ar1_events = self.ar1.events if self.ar1 is not None else []
        compute = torch.cuda.current_stream(device)
        for ready, done in ar1_events + self.ar2_events:
            ready.record(compute)
            done.record(self.comm)
        self.comm.synchronize()
        compute.synchronize()
        self.captured_ar2_layers = set()

    def validate_capture(self):
        if self.ar1 is not None:
            self.ar1.validate_capture()
        expected_ar2 = set(range(40)) if self.ar2_rows else set()
        if self.captured_ar2_layers != expected_ar2:
            raise RuntimeError(
                "Qwen3.5 prefill variant did not capture the expected MoE layers"
            )


def _supports_triton_fp8_experts(experts):
    backend = getattr(experts, "runner_backend", None)
    if backend is None or not backend.is_triton():
        return False
    if type(getattr(experts, "scheme", None)).__name__ == "CompressedTensorsW8A8Fp8MoE":
        return True

    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

    method = getattr(experts, "quant_method", None)
    return (
        type(method) is Fp8MoEMethod
        and type(method.quant_config) is Fp8Config
        and method.weight_block_size == [128, 128]
        and method.w2_weight_block_size in (None, [128, 128])
        and method.quant_config.scale_fmt is None
        and not method.use_mxfp8
        and not method.is_fp4_expert
        and not method.with_bias
    )


def _layer_checks(layer, batch):
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    if experts is None:
        return {"moe": False}
    boundary = layer.ffn_boundary
    path = boundary.plan.path_for(batch)
    return {
        "triton_fp8": _supports_triton_fp8_experts(experts),
        "standard_dispatch": type(experts.dispatcher) is StandardDispatcher,
        "non_inplace_combine": not experts.moe_runner_config.inplace
        and not experts.moe_runner_config.no_combine,
        "partial": not experts.reduce_results and not mlp.reduce_results,
        "shared_expert": mlp.alt_stream is not None
        and mlp.shared_expert is not None
        and mlp.shared_expert_gate is not None
        and not mlp.enable_shared_expert_fusion
        and not mlp.supports_deferred_finalize,
        "ordinary": boundary.plan.fusions is None
        and boundary.declaration.row_transport is None
        and boundary.plan.variant_for(batch) is BatchVariant.ORDINARY,
        "post_expert_sum": path.output.group is SumGroup.MOE_OUTPUT
        and path.output.sum_impl is None
        and path.output.transform is None
        and path.output.update.is_plain_add,
        "whole_output": not path.output_move_completes_sum
        and not path.returns_over_dp
        and not path.exit.sum_in_reduce_scatter
        and path.exit.sum_left_to_next_input is None,
    }


def graph_rejection(layers, batch, group, whole, communication_backend, ar2_rows):
    if group.world_size == 2 and communication_backend == "pcie_ipc":
        expected_route = "pcie_ipc"
    elif group.world_size == 4 and communication_backend == "pynccl":
        # Both whole and segment SUMs must use the native in-place NCCL route.
        expected_route = None
    else:
        return ["unsupported_AR2_transport"]
    checks = {
        "layer_count": len(layers) == 40,
        "post_expert_group": post_experts_sum_is_one_all_reduce()
        and post_experts_reduction_group() is group,
        "whole_route": group._resolve_outplace_all_reduce_method(whole)
        == expected_route,
        "segment_route": all(
            group._resolve_outplace_all_reduce_method(segment) == expected_route
            for segment in whole.split(ar2_rows)
        ),
    }
    reasons = [name for name, passed in checks.items() if not passed]
    for layer in layers:
        missing = [
            name for name, passed in _layer_checks(layer, batch).items() if not passed
        ]
        if missing:
            reasons.extend(missing)
            break
    return reasons


def run(mlp, hidden, graph):
    if (
        hidden.shape != (ROWS, HIDDEN_SIZE)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
    ):
        raise RuntimeError("Qwen3.5 AR2 requires contiguous 8192-row BF16 input")

    compute = torch.cuda.current_stream(hidden.device)
    experts_stream = mlp.alt_stream
    experts_stream.wait_stream(compute)
    # Match the native graph's full shared-expert producer and keep the gate
    # on each MoE partial, at the original BF16 output boundary.
    shared = mlp._forward_shared_experts(hidden.clone(), apply_gate=False)
    shared.record_stream(experts_stream)
    hidden.record_stream(experts_stream)
    reduced = []

    def publish(index, segment, partial):
        ready, done = graph.ar2_events[index]
        if index == 0:
            experts_stream.wait_stream(compute)
        fused_gate_sigmoid_mul_add(
            hidden[segment],
            mlp.shared_expert_gate.weight.squeeze(),
            shared[segment],
            partial,
        )
        ready.record(experts_stream)
        with torch.cuda.stream(graph.comm):
            graph.comm.wait_event(ready)
            partial.record_stream(graph.comm)
            value = graph.group.all_reduce(partial)
            done.record(graph.comm)
        if (
            value.shape != partial.shape
            or value.dtype != partial.dtype
            or value.device != partial.device
        ):
            raise RuntimeError("Qwen3.5 AR2 received incompatible SUM output")
        value.record_stream(compute)
        reduced.append(value)

    with torch.cuda.stream(experts_stream):
        # Keep full-batch gate and top-k. Each segment then follows the
        # native dispatcher and runs both expert GEMMs on its own routes.
        router_logits, _ = mlp.gate(hidden)
        routes = mlp.topk(hidden, router_logits)
        if type(routes) is not StandardTopKOutput:
            raise RuntimeError("Qwen3.5 AR2 requires standard top-k output")
        top_k = routes.topk_ids.shape[1]
        offset = 0
        for index, rows in enumerate(graph.ar2_rows):
            segment = slice(offset, offset + rows)
            offset += rows
            routed = StandardTopKOutput(
                routes.topk_weights[segment],
                routes.topk_ids[segment],
                routes.router_logits[segment],
            )
            # Preserve whole-batch tile and arithmetic choices, while actual
            # routing buffers and work continue to use this segment's rows.
            with override_config_lookup(ROWS, top_k):
                partial = mlp.experts(hidden[segment], routed)
            if (
                partial.shape != (rows, HIDDEN_SIZE)
                or partial.dtype != hidden.dtype
                or not partial.is_contiguous()
            ):
                raise RuntimeError("Qwen3.5 AR2 received incompatible expert output")
            publish(index, segment, partial)

    for _, done in graph.ar2_events:
        compute.wait_event(done)
    compute.wait_stream(experts_stream)
    if torch.cuda.is_current_stream_capturing():
        graph.captured_ar2_layers.add(mlp.layer_id)
    return torch.cat(reduced, dim=0)
