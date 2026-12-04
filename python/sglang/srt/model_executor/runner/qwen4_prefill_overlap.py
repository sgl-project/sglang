"""Capture-only BF16 TP overlap for cold Qwen4-Exp prefill."""

from __future__ import annotations

import itertools
import logging
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.prefill_overlap_plans import BUCKET, QWEN4_CHUNK_ROWS

ROWS = BUCKET
HIDDEN_SIZE = 2560
SUPPORTED_TP_SIZE = 2
VARIANT = "qwen4_tp_overlap"
_GIB = 1 << 30
_CAPTURE_MIN_FREE_GIB = 12
_current = ContextVar("qwen4_prefill_overlap", default=None)
logger = logging.getLogger(__name__)


def current_overlap():
    if torch.compiler.is_compiling():
        return None
    return _current.get()


@contextmanager
def capture_overlap(overlap):
    token = _current.set(overlap)
    try:
        yield
    finally:
        _current.reset(token)


def eligible_batch(batch, *, capture=False):
    return (
        batch.batch_size == 1
        and batch.input_ids.shape[0] == ROWS
        and batch.global_num_token_non_padded_cpu == ROWS
        and batch.forward_mode == ForwardMode.EXTEND
        and batch.logical_forward_mode == ForwardMode.EXTEND
        and batch.extend_seq_lens_cpu is not None
        and tuple(batch.extend_seq_lens_cpu) == (ROWS,)
        and batch.extend_prefix_lens_cpu is not None
        and tuple(batch.extend_prefix_lens_cpu) == (0,)
        and batch.spec_info is None
        and not batch.contains_mm_inputs()
        and batch.replace_embeds is None
        and batch.mm_input_embeds is None
        and (capture or batch.input_embeds is None)
        and batch.mamba_track_mask is None
        and getattr(batch, "_original_batch_size", None) in (None, 1)
    )


def agree_capability(group, local_value):
    """Every TP rank participates, including ranks that cannot use overlap."""
    votes = group.all_gather_object(local_value)
    return local_value is not None and all(value == local_value for value in votes)


def has_capture_headroom(device: str, gpu_id: int, group, mode: str | None) -> bool:
    """Agree on the variant and free memory before optional CUDA capture."""
    known_mode = mode in QWEN4_CHUNK_ROWS

    # Keep the floor from the measured two-chunk plan for both candidates.
    # Allocator fragmentation and workspaces can still affect capacity.
    def local_memory():
        if not known_mode or torch.device(device).type != "cuda":
            return None
        free_bytes, _ = torch.cuda.mem_get_info(gpu_id)
        return mode, free_bytes

    votes = gather_local_setup(group, local_memory)
    if not known_mode or any(vote is None or vote[0] != mode for vote in votes):
        return False
    free_by_rank = [free_bytes for _, free_bytes in votes]
    if min(free_by_rank) >= _CAPTURE_MIN_FREE_GIB * _GIB:
        return True

    if group.rank_in_group == 0:
        logger.warning(
            "Qwen4 prefill overlap %s needs at least %d GiB free per TP rank "
            "before capture, available MiB by rank: %s. Keeping the whole graph.",
            mode,
            _CAPTURE_MIN_FREE_GIB,
            [nbytes // (1 << 20) for nbytes in free_by_rank],
        )
    return False


def gather_local_setup(group, prepare):
    """Collect rank-local preparation results before extra GPU collectives."""
    vote = None
    error = None
    try:
        vote = prepare()
    except torch.OutOfMemoryError:
        # A graph variant is optional. All ranks keep the already captured
        # ordinary graph when any one cannot allocate the variant's setup.
        pass
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    votes = group.all_gather_object((vote, error))
    failures = [(rank, error) for rank, (_, error) in enumerate(votes) if error]
    if failures:
        raise RuntimeError(f"TP prefill overlap local setup failed: {failures}")
    return [peer for peer, _ in votes]


def validate_local_setup(group, build):
    """Build only local objects, then agree before running split collectives."""
    value = None

    def prepare():
        nonlocal value
        value = build()
        return value is not None

    return value if all(gather_local_setup(group, prepare)) else None


def qualification_payload(device, rank):
    # Swapping the rank inputs exercises both operand orders without changing
    # RNG state. Repeat over the real message size so
    # channel and chunk boundaries are covered.
    values = (128.0, -0.375)
    lanes = torch.tensor(
        [items[rank] for items in itertools.permutations(values)],
        device=device,
        dtype=torch.bfloat16,
    )
    pattern = lanes.repeat_interleave(37)
    numel = ROWS * HIDDEN_SIZE
    payload = pattern.repeat((numel + pattern.numel() - 1) // pattern.numel())
    return payload[:numel].view(ROWS, HIDDEN_SIZE)


def same_reduction(whole_references, split_comm, split, *, chunk_rows, replay=False):
    def enqueue():
        for native, reference in whole_references:
            with native.change_state(enable=True):
                native.all_reduce(reference)
        with split_comm.change_state(enable=True):
            for chunk in split.split(chunk_rows, dim=0):
                split_comm.all_reduce(chunk)

    graph = None
    if replay:
        pending = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pending, stream=torch.cuda.current_stream(split.device)):
            enqueue()
        graph = pending
        graph.replay()
    else:
        enqueue()
    try:
        # BF16 comparisons include the sign of zero.
        return all(
            torch.equal(reference.view(torch.int16), split.view(torch.int16))
            for _, reference in whole_references
        )
    finally:
        if graph is not None:
            graph.reset()


def _qualify_reduction(group, references, overlap, payload, seed):
    for replay in (False, True):
        # AllReduce mutates both sides. Start every transport and replay check
        # from the original input, even on ranks that passed the previous vote.
        payload.copy_(seed)
        for _, reference in references:
            reference.copy_(seed)
        passed = same_reduction(
            references,
            overlap.stock,
            payload,
            chunk_rows=overlap.chunk_rows,
            replay=replay,
        )
        if not agree_capability(group, True if passed else None):
            return False
    return True


class Qwen4PrefillOverlap:
    """Own side streams and metadata for one capture key."""

    def __init__(self, device, mode, ar1, stock):
        self.device = device
        self.mode = mode
        self.chunk_rows = QWEN4_CHUNK_ROWS[mode]
        self.ar1 = ar1
        self.stock = stock
        self.comm = torch.cuda.Stream(device=device)
        self.ar1_events = self._events()
        self.ar2_compute = torch.cuda.Stream(device=device)
        self.ar2_events = self._events()
        self.replayed = False
        self.ar1_captured = set()
        self.ar2_captured = set()

    def _events(self):
        events = [
            (torch.cuda.Event(), torch.cuda.Event())
            for _ in range(ROWS // self.chunk_rows)
        ]
        # Allocate native event handles before entering CUDA capture.
        current = torch.cuda.current_stream(self.device)
        for ready, done in events:
            ready.record(current)
            done.record(current)
        return events

    def reduce(self, tensor):
        with self.stock.change_state(enable=True):
            self.stock.all_reduce(tensor)


def build_overlap(runner, batch, mode):
    """Prepare a rank-symmetric capture candidate, or keep the whole graph."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.tp_group
    if group.world_size != SUPPORTED_TP_SIZE:
        return None
    candidate = validate_local_setup(
        group, lambda: _prepare_local(runner, batch, mode, parallel)
    )
    if candidate is None:
        return None

    overlap, references, payload, seed = candidate
    fingerprint = (
        mode,
        overlap.chunk_rows,
        tuple(group.ranks),
        overlap.stock.nccl_version,
    )
    if not agree_capability(group, fingerprint):
        return None

    if _qualify_reduction(group, references, overlap, payload, seed):
        return overlap
    torch.cuda.synchronize(overlap.device)
    logger.warning(
        "Qwen4 prefill overlap %s: BF16 split SUM did not match whole SUM", mode
    )
    return None


def _prepare_local(runner, batch, mode, parallel):
    chunk_rows = QWEN4_CHUNK_ROWS.get(mode)
    if chunk_rows is None:
        return None

    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
    from sglang.srt.layers.attention.linear.qwen4_gdn_prefill_overlap import (
        Qwen4GDNPrefillOverlap,
    )
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.layers.moe.qwen4_moe_prefill_overlap import (
        supports_qwen4_moe_overlap,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpAttentionDecoderLayer,
        Qwen4ExpLinearDecoderLayer,
    )
    from sglang.srt.runtime_context import get_exec, get_flags, get_spec

    model_runner = runner.model_runner
    cfg = model_runner.model_config.hf_text_config
    execution, flags = get_exec(), get_flags()
    attn_group = parallel.attn_tp_group
    moe_group = parallel.moe_tp_group
    device = torch.device(model_runner.device)
    linear = getattr(model_runner.attn_backend, "linear_attn_backend", None)
    dispatcher = getattr(linear, "kernel_dispatcher", None)
    if (
        not eligible_batch(batch, capture=True)
        or cfg.model_type != "qwen4_exp_text"
        or cfg.hidden_size != HIDDEN_SIZE
        or cfg.num_hidden_layers != 48
        or parallel.tp_size != SUPPORTED_TP_SIZE
        or parallel.nnodes != 1
        or parallel.attn_tp_size != parallel.tp_size
        or parallel.moe_tp_size != parallel.tp_size
        or parallel.pp_size != 1
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_dcp_size != 1
        or parallel.moe_ep_size != 1
        or parallel.moe_dp_size != 1
        or parallel.enable_cp_tp_group_sharing
        or attn_group.ranks != parallel.tp_group.ranks
        or moe_group.ranks != parallel.tp_group.ranks
        or flags.moe.tbo_enabled
        or flags.moe.sbo_enabled
        or flags.sp.enabled
        or runner.enable_lora
        or get_spec().speculative_algorithm
        or execution.features.enable_mis
        or execution.mamba.enable_mamba_extra_buffer
        or execution.comm.enable_symm_mem
        or execution.comm.enable_mscclpp
        or execution.comm.enable_torch_symm_mem
        or execution.comm.enable_quant_communications
        or execution.comm.flashinfer_allreduce_fusion_backend is not None
        or execution.graph.debug_cuda_graph
        or envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get()
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device) != (12, 0)
        or model_runner.dtype != torch.bfloat16
        or not isinstance(getattr(dispatcher, "extend_kernel", None), TritonGDNKernel)
        or not linear.supports_prefill_graph_extend()
        or linear.state_pool.mamba_cache.temporal.dtype != torch.float32
    ):
        return None

    layers = [
        layer
        for layer in model_runner.model.modules()
        if type(layer) in (Qwen4ExpLinearDecoderLayer, Qwen4ExpAttentionDecoderLayer)
    ]
    gdn = [layer for layer in layers if type(layer) is Qwen4ExpLinearDecoderLayer]
    if len(layers) != 48 or len(gdn) != 36:
        return None
    for layer in gdn:
        output_proj = layer.linear_attn.out_proj
        boundary = layer.attn_boundary
        output = boundary.plan.path_for(batch).output
        if (
            output_proj.tp_group is not attn_group
            or output_proj.reduce_results
            or output_proj.bias is not None
            or not isinstance(output_proj.quant_method, UnquantizedLinearMethod)
            or output_proj.weight.dtype != torch.bfloat16
            or not output_proj.weight.is_contiguous()
            or output_proj.weight.shape[0] != HIDDEN_SIZE
            or not boundary.plan.finishes_directly
            or boundary.declaration.row_transport is not None
            or output.group is not SumGroup.ATTN_TP
            or output.sum_impl is not None
            or not output.always_partial
        ):
            return None
    for layer in layers:
        boundary = layer.ffn_boundary
        steps = boundary.plan.path_for(batch)
        if (
            not supports_qwen4_moe_overlap(layer)
            or boundary.plan.fusions is not None
            or boundary.declaration.row_transport is not None
            or steps.output.group is not SumGroup.MOE_OUTPUT
            or steps.output.sum_impl is not None
            or steps.output_move_completes_sum
            or steps.returns_over_dp
        ):
            return None

    whole = qualification_payload(device, attn_group.rank_in_group)
    group_choices = (
        (attn_group, moe_group) if moe_group is not attn_group else (attn_group,)
    )
    whole_comms = []
    for choice in group_choices:
        native = choice.get_available_pynccl_comm()
        if (
            native is None
            or native.disabled
            or choice._can_use_flashinfer_allreduce(whole)
            or choice._resolve_outplace_all_reduce_method(whole) is not None
        ):
            return None
        whole_comms.append(native)
    stock = whole_comms[0]
    ar1 = Qwen4GDNPrefillOverlap(device, batch.req_pool_indices.dtype, chunk_rows)
    overlap = Qwen4PrefillOverlap(device, mode, ar1, stock)
    references = [(native, torch.empty_like(whole)) for native in whole_comms]
    return overlap, references, torch.empty_like(whole), whole
