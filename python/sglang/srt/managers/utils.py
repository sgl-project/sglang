from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import msgspec
import torch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import ExpertDistributionMetrics
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskOutput,
)
from sglang.srt.managers import io_struct
from sglang.srt.managers.auxiliary_output import append_auxiliary_output
from sglang.srt.managers.io_struct import AbortReq, FinishReasonDict
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionRecord
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.runtime_context import (
    get_memory,
    get_serving,
    get_spec,
    max_speculative_num_draft_tokens,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.state_capturer.base import TopkCaptureOutput
from sglang.srt.utils.device import async_d2h as _async_d2h
from sglang.srt.utils.device import is_cuda, is_pin_memory_available
from sglang.srt.utils.weight_versions import compute_weight_version_spans

if TYPE_CHECKING:
    from sglang.srt.dllm.overlap import DllmBlock
    from sglang.srt.kv_canary.prefix import PrefixObservation
    from sglang.srt.managers.async_d2h_copy_worker import HostCopyDone
    from sglang.srt.managers.auxiliary_output import (
        DeviceAuxiliaryOutput,
        HostAuxiliaryOutput,
    )
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.observability.forward_pass_metrics import (
        FpmTiming,
        ScheduledRequestMetrics,
    )
    from sglang.srt.speculative.spec_info import SpecInput


logger = logging.getLogger(__name__)


# Async copy of the top logprobs to the host: one copy for the [rows, k] tensor
# (every row asks the same k), or one batched copy for the per-row list.
def _async_d2h_top_logprobs(
    rows: Optional[Union[torch.Tensor, List]],
) -> Optional[Union[torch.Tensor, List]]:
    if rows is None:
        return None
    if torch.is_tensor(rows):
        return _async_d2h(rows)
    return _async_d2h_rows(rows)


def allocate_distinct_stream(device_module, avoid_streams):
    """Draw a stream that aliases none of ``avoid_streams``.

    CUDA/HIP and XPU streams come from a fixed round-robin pool, so a fresh
    ``Stream()`` may hand back one that is already in use. ``stream_id`` names
    the pool slot on every backend (XPU streams have no ``cuda_stream``).
    """
    avoid = {stream.stream_id for stream in avoid_streams}
    for _ in range(65):
        stream = device_module.Stream(priority=0)
        if stream.stream_id not in avoid:
            return stream
    raise RuntimeError("Unable to allocate a distinct stream")


def create_pp_comm_stream(*, device: str, device_module, avoid_streams):
    """A dedicated PP communication stream, or None where overlap is unsupported."""
    if not str(device).startswith(("cuda", "xpu")):
        logger.warning(
            f"SGLANG_PP_COMM_OVERLAP is ignored on {device}: PP communication "
            "overlap runs only on CUDA, ROCm and Intel XPU."
        )
        return None
    stream = allocate_distinct_stream(device_module, avoid_streams)
    logger.info(
        f"PP tensor communication overlap enabled on a dedicated {device} stream"
    )
    return stream


def is_war_barrier_enabled() -> bool:
    # On by default on CUDA. Unified memory frees ids and rewrites request rows on the
    # schedule stream at once, so it needs the barrier on every device.
    return (
        is_cuda()
        or get_memory().enable_unified_memory
        or envs.SGLANG_ENABLE_WAR_BARRIER.get()
    )


def _async_d2h_rows(rows: List[Any]) -> List[Any]:
    """`_async_d2h` over per-request rows with one host buffer and one copy.

    The rows come back as host views with their shapes, in order; entries that
    are not tensors pass through.
    """
    tensors = [row for row in rows if torch.is_tensor(row)]
    if len(tensors) < 2 or len({row.dtype for row in tensors}) > 1:
        return [_async_d2h(row) if torch.is_tensor(row) else row for row in rows]
    flat = torch.cat([row.reshape(-1) for row in tensors])
    device = flat.device
    if device.type != "cpu" and is_pin_memory_available(device):
        # use record_stream so rows don't get reused before torch.cat finished
        stream = torch.get_device_module(device).current_stream()
        for row in tensors:
            row.record_stream(stream)
    host = _async_d2h(flat)
    host_rows = iter(
        chunk.view(row.shape)
        for chunk, row in zip(host.split([row.numel() for row in tensors]), tensors)
    )
    return [next(host_rows) if torch.is_tensor(row) else row for row in rows]


class PinnedSmallD2HRing:
    """Reusable pinned host buffers for small per-step async D2H copies.

    Callers must finish reading a step's tensors before its slot wraps after
    eight steps. The overlap scheduler keeps at most two results in flight.
    """

    _RING_SIZE = 8
    _MAX_NUMEL = 4096

    def __init__(self) -> None:
        self._step_idx = 0
        self._slots: dict[tuple[str, torch.dtype], list[torch.Tensor]] = {}
        self._pin_available: dict[str, bool] = {}

    def next_slot(self) -> int:
        idx = self._step_idx
        self._step_idx = (idx + 1) & (self._RING_SIZE - 1)
        return idx

    def copy(
        self,
        slot_idx: int,
        name: str,
        tensor: torch.Tensor,
        stream,
    ) -> torch.Tensor:
        dev_type = tensor.device.type
        if dev_type == "cpu":
            return tensor
        pin_ok = self._pin_available.get(dev_type)
        if pin_ok is None:
            pin_ok = is_pin_memory_available(tensor.device)
            self._pin_available[dev_type] = pin_ok
        numel = tensor.numel()
        if numel > self._MAX_NUMEL or not tensor.is_contiguous() or not pin_ok:
            return _async_d2h(tensor)
        key = (name, tensor.dtype)
        ring = self._slots.get(key)
        if ring is None:
            cap = max(numel, 64)
            ring = [
                torch.empty((cap,), dtype=tensor.dtype, pin_memory=True)
                for _ in range(self._RING_SIZE)
            ]
            self._slots[key] = ring
        buf = ring[slot_idx]
        if buf.numel() < numel:
            buf = torch.empty((numel,), dtype=tensor.dtype, pin_memory=True)
            ring[slot_idx] = buf
        host = buf[:numel].view(tensor.shape)
        host.copy_(tensor, non_blocking=True)
        tensor.record_stream(stream)
        return host


class PrefillDraftHostRows(msgspec.Struct, frozen=True, kw_only=True):
    """Host copies of a PD prefill result's EAGLE draft rows, one row per request."""

    hidden_states: torch.Tensor
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    dsa_topk_indices: Optional[torch.Tensor]

    @classmethod
    def from_draft_input(cls, draft_input) -> PrefillDraftHostRows:
        return cls(
            hidden_states=_async_d2h(draft_input.hidden_states),
            topk_p=_async_d2h(draft_input.topk_p),
            topk_index=_async_d2h(draft_input.topk_index),
            dsa_topk_indices=(
                None
                if draft_input.dsa_topk_indices is None
                else _async_d2h(draft_input.dsa_topk_indices)
            ),
        )


@dataclasses.dataclass
class GenerationBatchResult:
    logits_output: Optional[LogitsProcessorOutput] = None
    pp_hidden_states_proxy_tensors: Optional[PPProxyTensors] = None
    next_token_ids: Optional[
        Union[torch.Tensor, List[torch.Tensor], List[List[int]]]
    ] = None
    num_correct_drafts: int = 0  # no bonus included
    num_correct_drafts_per_req_cpu: Optional[List[int]] = None
    num_block_accept_tokens: int = 0
    num_cap_tokens: int = 0
    # FDFO dLLM batching: per-request accepted block length and carried algo state.
    accept_length_per_req_cpu: Optional[List[int]] = None
    dllm_algo_state: Optional[List[Any]] = None
    # Block identities at launch. The corresponding token tensor is copied
    # independently, so the next forward can consume its device rows.
    dllm_blocks: Optional[tuple[DllmBlock, ...]] = None
    dllm_block_done: Optional[torch.Tensor] = None
    # The canvas decision can precede sampling and self-conditioning.
    dllm_output_ready: Optional[torch.cuda.Event] = None
    # Host stop bits are sufficient for scheduling a continuing canvas.
    dllm_decision_ready: Optional[torch.cuda.Event] = None
    can_run_cuda_graph: bool = False

    # PP: no output came over the ring and next_token_ids are placeholder zeros.
    # A regular prefill result must never consume them; a PD prefill stage off
    # the ring does, and leaves decode's aux to the last stage.
    skipped_output_comm: bool = False
    # Requests whose external-linker load failed on this or an earlier PP stage.
    pp_failed_load_rids: tuple[str, ...] = ()

    # For output processing
    extend_input_len_per_req: Optional[List[int]] = None
    extend_logprob_start_len_per_req: Optional[List[int]] = None

    # For overlap scheduling
    copy_done: Optional[Union[torch.cuda.Event, HostCopyDone]] = None
    # Side-stream work still writing this batch's KV; copy_done is recorded after it.
    side_stream_done: Optional[torch.cuda.Event] = None
    # The unified pool's record of this forward; processing the result retires
    # it, so page moves stop treating its pages as in flight.
    unified_forward_done: Optional[torch.cuda.Event] = None
    # The step's launch record, for the unified pool's processing.
    forward_launch: Optional[ForwardLaunch] = None
    speculative_num_draft_tokens: Optional[int] = None
    # Padded row width in flattened speculative output. Existing algorithms
    # default to speculative_num_draft_tokens; linear UNO emits F + 1 columns.
    speculative_output_stride: Optional[int] = None
    # Valid output tokens that are not accepted draft proposals. Existing
    # algorithms have one bonus token; UNO also emits its clean root.
    num_non_draft_tokens_per_req: int = 1

    # Per batch row, set together by SchedulerBatchResultProcessor.resolve_output_ids:
    # what this result adds to req.output_ids, grammar rejection, spec accept lens.
    output_ids: Optional[List[List[int]]] = None
    grammar_rejected_rows: Optional[List[bool]] = None
    accept_lens_cpu: Optional[List[int]] = None

    # Set by emit_decode_output, which streams a decode result before its retire;
    # per row, the accepted tokens it sent (None for a row that left the batch).
    output_emitted: bool = False
    emitted_accept_tokens: Optional[List[Optional[List[int]]]] = None

    # FIXME(lsyin): maybe move to a better place?
    # sync path: forward stream -> output processor
    accept_lens: Optional[torch.Tensor] = None

    block_accept_lens: Optional[torch.Tensor] = None

    cap_lens: Optional[torch.Tensor] = None

    # Next-iter seq_lens; published via on_publish.
    new_seq_lens: Optional[torch.Tensor] = None

    # relay path: forward stream -> next step forward
    next_draft_input: Optional[SpecInput] = None

    # PP+spec: tail-drafted chain tokens (flat bs*num_draft_tokens, root =
    # bonus) for the NEXT verify round, relayed last stage -> all stages,
    # with the tree topology the tokens were arranged by (parent_list and
    # top_scores_index have different widths, so they stay separate).
    next_verify_chain: Optional[torch.Tensor] = None
    next_verify_parent_list: Optional[torch.Tensor] = None
    next_verify_top_scores_index: Optional[torch.Tensor] = None

    # PP+spec: the verify forward's KV slots on a non-last stage. That stage
    # prepares verify inside forward isolation, which restores
    # batch.out_cache_loc, so the slots have to travel on the result to survive
    # until the accepted path comes back over the relay.
    spec_verify_out_cache_loc: Optional[torch.Tensor] = None

    # The plan the forward wrote its KV through, when the caller asked for it
    # (`return_iteration_ids`): a speculative worker's own writes into the same
    # slots take their ids from it.
    iteration_ids: Optional[IterationIds] = None

    # PP+spec: [bs, spec_steps + 1] global node indices of the accepted path.
    # Every stage holds the KV for its own layers, so every stage has to compact
    # that path into its committed prefix; only the last stage can compute it.
    accept_index: Optional[torch.Tensor] = None
    # The optional fourth item is the prepared draft-extend layout.
    prepared_draft_extend_inputs: Optional[tuple] = None

    # Refs the worker wants scheduler to keep alive for the same 2-iter window
    # as batch_record_buf. Used for cross-stream tensor lifetime (e.g. a spec
    # V2 verify ForwardBatch whose tensors must outlive mid-iter SB rebinds).
    extra_keep_alive_refs: Optional[List[Any]] = None

    # Routed experts: pending async D2H for overlap scheduling
    routed_experts_output: Optional[TopkCaptureOutput] = None
    indexer_topk_output: Optional[TopkCaptureOutput] = None
    kv_weight_version_record: Optional[KvWeightVersionRecord] = None
    prefix_observation: PrefixObservation | None = None

    # metrics
    expert_distribution_metrics: Optional[ExpertDistributionMetrics] = None

    # Forward pass metrics (FPM)
    fpm_timing: Optional[FpmTiming] = None
    fpm_scheduled_requests: Optional[ScheduledRequestMetrics] = None

    # ForwardObserver output, copied together with the sampling observer's.
    forward_auxiliary_output: Optional[DeviceAuxiliaryOutput] = None
    auxiliary_host_output: Optional[HostAuxiliaryOutput] = None
    # PD prefill: host copies of the EAGLE draft rows, taken in
    # `EAGLEWorkerV2._forward_prefill_batch` (`pp_size == 1`) or
    # `copy_pp_prefill_result_to_host` (`pp_size > 1`).
    prefill_draft_host: Optional[PrefillDraftHostRows] = None

    @property
    def has_sampled_token_ids(self) -> bool:
        """True when this iter produced next tokens (sampled, or a beam placeholder);
        False when none were produced this rank/split (a non-last PP rank or a
        non-final prefill split)."""
        return self.dllm_blocks is None and isinstance(
            self.next_token_ids, torch.Tensor
        )

    @property
    def has_draft_proposals(self) -> bool:
        """Whether to record this verification in speculative acceptance statistics."""
        return True

    def get_num_generated_tokens(self, batch_size: int) -> int:
        return self.num_correct_drafts + batch_size * self.num_non_draft_tokens_per_req

    @torch.profiler.record_function("copy_result_to_cpu")
    def copy_to_cpu(
        self,
        return_logprob: bool,
        return_hidden_states: bool = True,
        pinned_ring: Optional[PinnedSmallD2HRing] = None,
        copy_stream=None,
    ):
        """Copy tensors to CPU in overlap scheduling.
        Only the tensors which are needed for processing results are copied,
        e.g., next_token_ids, logits outputs
        """
        if return_logprob:
            if self.logits_output.next_token_logprobs is not None:
                self.logits_output.next_token_logprobs = _async_d2h(
                    self.logits_output.next_token_logprobs
                )
            if self.logits_output.input_token_logprobs is not None:
                self.logits_output.input_token_logprobs = _async_d2h(
                    self.logits_output.input_token_logprobs
                )
            self.logits_output.next_token_top_logprobs_val = _async_d2h_top_logprobs(
                self.logits_output.next_token_top_logprobs_val
            )
            self.logits_output.next_token_top_logprobs_idx = _async_d2h_top_logprobs(
                self.logits_output.next_token_top_logprobs_idx
            )
            if self.logits_output.next_token_token_ids_logprobs_val is not None:
                self.logits_output.next_token_token_ids_logprobs_val = _async_d2h_rows(
                    self.logits_output.next_token_token_ids_logprobs_val
                )
            if self.logits_output.input_token_ids_logprobs_val:
                # One tensor per request (a read at token_indices_to_pool). Left on the
                # device, the scheduler's .tolist() waits for the next forward.
                self.logits_output.input_token_ids_logprobs_val = _async_d2h_rows(
                    self.logits_output.input_token_ids_logprobs_val
                )
        if return_hidden_states and self.logits_output.hidden_states is not None:
            self.logits_output.hidden_states = _async_d2h(
                self.logits_output.hidden_states
            )
        if self.dllm_block_done is not None:
            self.dllm_block_done = _async_d2h(self.dllm_block_done)
            if self.dllm_output_ready is not None:
                self.dllm_decision_ready = torch.cuda.Event()
                self.dllm_decision_ready.record()
        if pinned_ring is not None and copy_stream is not None:
            slot_idx = pinned_ring.next_slot()
            self.next_token_ids = pinned_ring.copy(
                slot_idx, "next_token_ids", self.next_token_ids, copy_stream
            )
            if self.accept_lens is not None:
                self.accept_lens = pinned_ring.copy(
                    slot_idx, "accept_lens", self.accept_lens, copy_stream
                )
            if self.block_accept_lens is not None:
                self.block_accept_lens = pinned_ring.copy(
                    slot_idx, "block_accept_lens", self.block_accept_lens, copy_stream
                )
            if self.cap_lens is not None:
                self.cap_lens = pinned_ring.copy(
                    slot_idx, "cap_lens", self.cap_lens, copy_stream
                )
        else:
            self.next_token_ids = _async_d2h(self.next_token_ids)

            if self.accept_lens is not None:
                self.accept_lens = _async_d2h(self.accept_lens)

            if self.block_accept_lens is not None:
                self.block_accept_lens = _async_d2h(self.block_accept_lens)

            if self.cap_lens is not None:
                self.cap_lens = _async_d2h(self.cap_lens)

        # Sub-objects only declare their device fields; the single copy+safety
        # primitive (_async_d2h: pinned D2H + record_stream) is injected here so
        # all device->host copying and lifetime safety lives in one place.
        sampling_mask_output = (
            self.logits_output.sampling_mask_output
            if self.logits_output is not None
            else None
        )
        for holder in (
            sampling_mask_output,
            self.routed_experts_output,
            self.indexer_topk_output,
            self.kv_weight_version_record,
            self.prefix_observation,
            self.expert_distribution_metrics,
        ):
            if holder is not None:
                holder.map_device_tensors(_async_d2h)

        self.copy_auxiliary_output_to_cpu()

        self.copy_done.record()

    def copy_auxiliary_output_to_cpu(self) -> None:
        if self.logits_output is None or self.auxiliary_host_output is not None:
            return
        device_output = append_auxiliary_output(
            self.forward_auxiliary_output, self.logits_output.auxiliary_device_output
        )
        if device_output is not None:
            self.auxiliary_host_output = device_output.copy_to_host(_async_d2h)
            self.logits_output.auxiliary_device_output = None
            self.forward_auxiliary_output = None


def get_preserve_last_token_id(tokenizer, is_generation: bool) -> Optional[int]:
    """Token to keep last when auto-truncating: the separator for embedding models."""
    if is_generation or tokenizer is None:
        return None
    # Non-HF tokenizers (e.g. TiktokenTokenizer) have no sep_token_id.
    return getattr(tokenizer, "sep_token_id", None)


def truncate_input_ids(
    input_ids: List[int],
    max_len: int,
    preserve_last_token_id: Optional[int] = None,
) -> List[int]:
    """Head-truncate ``input_ids`` to ``max_len`` tokens.

    If the input ended with ``preserve_last_token_id`` (e.g. a BERT ``[SEP]``),
    that token stays last, as with Hugging Face ``truncation=True``; encoder
    embedding models depend on it. ``None`` gives a plain head slice.
    """
    truncated = input_ids[:max_len]
    if (
        preserve_last_token_id is not None
        and input_ids
        and input_ids[-1] == preserve_last_token_id
        and truncated
        and truncated[-1] != preserve_last_token_id
    ):
        truncated[-1] = preserve_last_token_id
    return truncated


def get_request_length_limits(
    context_len: int,
    kv_capacity: int,
    *,
    dllm_block_size: int,
    num_reserved_tokens: int,
    single_token_read: bool = False,
    kv_page_overhead: int = 1,
) -> tuple[int, int]:
    """(max_req_len, max_req_input_len): prompt + output cap, and the longest prompt (inclusive).

    The prompt leaves room for the first output token, a dLLM block, and
    reserved tokens. General generation keeps its existing five-token margin,
    while single-token reads reserve one KV alignment page on the pool side so
    an idle fixed-pool scheduler can admit the advertised maximum.
    """
    max_req_len = min(context_len, kv_capacity)
    if single_token_read:
        aligned_capacity = kv_capacity // kv_page_overhead * kv_page_overhead
        kv_input_limit = aligned_capacity - kv_page_overhead - 1
        max_req_input_len = (
            min(context_len - 1, kv_input_limit) - dllm_block_size - num_reserved_tokens
        )
    else:
        max_req_input_len = max_req_len - 1 - 5 - dllm_block_size - num_reserved_tokens
    return max_req_len, max_req_input_len


def get_context_length_sentence(max_tokens: int) -> str:
    """OpenAI's context-overflow sentence; clients match on it."""
    return f"This model's maximum context length is {max_tokens} tokens on this server."


def get_input_length_error(
    input_len: int,
    max_req_input_len: int,
    *,
    is_multimodal: bool,
    is_bidir: bool = False,
) -> Optional[str]:
    """The rejection of a prompt over max_req_input_len, or None.

    A multimodal prompt is never truncated (a cut can split placeholder tokens),
    nor is a block-bidirectional one (its boundary indexes the whole prompt).
    """
    if input_len <= max_req_input_len:
        return None
    error_msg = (
        f"Input length ({input_len} tokens) exceeds the maximum allowed length "
        f"({max_req_input_len} tokens). "
        f"{get_context_length_sentence(max_req_input_len)} "
    )
    if is_multimodal:
        return (
            "Multimodal prompt is too long after expanding multimodal tokens. "
            f"{error_msg}Use a shorter input."
        )
    if is_bidir:
        return (
            f"{error_msg}Use a shorter input because "
            "a bidir_prefix_len prompt is never truncated."
        )
    return f"{error_msg}Use a shorter input or enable --allow-auto-truncate."


def validate_input_length(
    req: Req,
    max_req_input_len: int,
    allow_auto_truncate: bool,
    preserve_last_token_id: Optional[int] = None,
    *,
    is_multimodal: bool,
) -> Optional[str]:
    """Validate and potentially truncate input length.

    Args:
        req: The request containing input_ids to validate
        max_req_input_len: Maximum allowed input length, inclusive
        allow_auto_truncate: Whether to truncate long inputs to that length
        preserve_last_token_id: See ``truncate_input_ids``.
        is_multimodal: See ``get_input_length_error``.

    Returns:
        Error message if validation fails, None if successful
    """
    is_bidir = req.bidir_prefix_len >= 0
    error_msg = get_input_length_error(
        input_len=len(req.origin_input_ids),
        max_req_input_len=max_req_input_len,
        is_multimodal=is_multimodal,
        is_bidir=is_bidir,
    )
    if error_msg is None or is_multimodal or is_bidir or not allow_auto_truncate:
        return error_msg
    logger.warning(
        "Request length is longer than the KV cache pool size or "
        "the max context length. Truncated. "
        f"{len(req.origin_input_ids)=}, {max_req_input_len=}."
    )
    req.origin_input_ids = truncate_input_ids(
        req.origin_input_ids,
        max_len=max_req_input_len,
        preserve_last_token_id=preserve_last_token_id,
    )
    return None


def get_logprob_dict_from_result(result: GenerationBatchResult) -> dict:
    """Build the tensor payload needed to reconstruct PP output processing state."""

    logits_output = result.logits_output
    assert logits_output is not None
    # Nested pinned CPU tensors are serialized as Python metadata by PP, so
    # their forward-stream copies must be complete before pickling starts.
    logits_output.finalize_input_logprobs()
    sampling_mask_output = logits_output.sampling_mask_output

    return {
        "extend_input_len_per_req": result.extend_input_len_per_req,
        "extend_logprob_start_len_per_req": result.extend_logprob_start_len_per_req,
        "next_token_logprobs": result.logits_output.next_token_logprobs,
        "next_token_top_logprobs_val": result.logits_output.next_token_top_logprobs_val,
        "next_token_top_logprobs_idx": result.logits_output.next_token_top_logprobs_idx,
        "next_token_token_ids_logprobs_val": result.logits_output.next_token_token_ids_logprobs_val,
        "next_token_token_ids_logprobs_idx": result.logits_output.next_token_token_ids_logprobs_idx,
        "sampling_mask_token_ids": (
            None if sampling_mask_output is None else sampling_mask_output.token_ids
        ),
        "sampling_mask_lengths": (
            None if sampling_mask_output is None else sampling_mask_output.lengths
        ),
        "sampling_mask_selected_logprobs": (
            None
            if sampling_mask_output is None
            else sampling_mask_output.selected_logprobs
        ),
        "sampling_mask_support_logprobs": (
            None
            if sampling_mask_output is None
            else sampling_mask_output.support_logprobs
        ),
        "sampling_mask_statuses": (
            None if sampling_mask_output is None else sampling_mask_output.statuses
        ),
        "sampling_mask_num_accept_tokens": (
            None
            if sampling_mask_output is None
            else sampling_mask_output.num_accept_tokens
        ),
        "input_token_logprobs": result.logits_output.input_token_logprobs,
        "input_top_logprobs_val": result.logits_output.input_top_logprobs_val,
        "input_top_logprobs_idx": result.logits_output.input_top_logprobs_idx,
        **(
            {"input_logprob_columns": logits_output.input_logprob_columns}
            if logits_output.input_logprob_columns is not None
            else {}
        ),
        "input_token_ids_logprobs_val": result.logits_output.input_token_ids_logprobs_val,
        "input_token_ids_logprobs_idx": result.logits_output.input_token_ids_logprobs_idx,
    }


def pp_output_rows_to_host(tensor_dict: dict) -> bool:
    """Start one host copy per row list of device tensors (top and token-id logprobs)
    on the current stream; returns whether any started."""
    copied = False
    for key, rows in tensor_dict.items():
        if isinstance(rows, list) and any(
            torch.is_tensor(row) and row.device.type != "cpu" for row in rows
        ):
            tensor_dict[key] = _async_d2h_rows(rows)
            copied = True
    return copied


def copy_pp_prefill_result_to_host(
    result: GenerationBatchResult, *, copy_draft: bool
) -> None:
    """Start host copies of a PD prefill result's sampled ids and (when
    ``copy_draft`` is True) EAGLE draft rows on the current stream; an event
    recorded after them on that stream retires them."""
    result.next_token_ids = _async_d2h(result.next_token_ids)
    if not copy_draft:
        return
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    draft_input = result.next_draft_input
    if not isinstance(draft_input, EagleDraftInput):
        return
    result.prefill_draft_host = PrefillDraftHostRows.from_draft_input(draft_input)


def pp_output_rows_to_lists(tensor_dict: dict, rows_ready: torch.Event) -> None:
    """Before the output message is pickled: wait for the host copies and turn the rows
    into Python lists. Pickle stores a view's whole storage, and the rows share one."""
    if not any(
        isinstance(rows, list) and any(torch.is_tensor(row) for row in rows)
        for rows in tensor_dict.values()
    ):
        return
    rows_ready.synchronize()
    for key, rows in tensor_dict.items():
        if isinstance(rows, list) and any(torch.is_tensor(row) for row in rows):
            tensor_dict[key] = [
                row.tolist() if torch.is_tensor(row) else row for row in rows
            ]


def get_logprob_from_pp_outputs(
    next_pp_outputs: PPProxyTensors,
) -> tuple[LogitsProcessorOutput, list[int], list[int]]:
    """Reconstruct output processing state received from the last PP stage."""
    sampling_mask_output = None
    if next_pp_outputs["sampling_mask_token_ids"] is not None:
        sampling_mask_output = SamplingMaskOutput(
            token_ids=next_pp_outputs["sampling_mask_token_ids"],
            lengths=next_pp_outputs["sampling_mask_lengths"],
            selected_logprobs=next_pp_outputs["sampling_mask_selected_logprobs"],
            support_logprobs=next_pp_outputs["sampling_mask_support_logprobs"],
            statuses=next_pp_outputs["sampling_mask_statuses"],
            num_accept_tokens=next_pp_outputs["sampling_mask_num_accept_tokens"],
        )
    logits_output = LogitsProcessorOutput(
        # Do not send logits and hidden states because they are large
        next_token_logits=None,
        hidden_states=None,
        next_token_logprobs=next_pp_outputs["next_token_logprobs"],
        next_token_top_logprobs_val=next_pp_outputs["next_token_top_logprobs_val"],
        next_token_top_logprobs_idx=next_pp_outputs["next_token_top_logprobs_idx"],
        next_token_token_ids_logprobs_val=next_pp_outputs[
            "next_token_token_ids_logprobs_val"
        ],
        next_token_token_ids_logprobs_idx=next_pp_outputs[
            "next_token_token_ids_logprobs_idx"
        ],
        sampling_mask_output=sampling_mask_output,
        input_token_logprobs=next_pp_outputs["input_token_logprobs"],
        input_top_logprobs_val=next_pp_outputs["input_top_logprobs_val"],
        input_top_logprobs_idx=next_pp_outputs["input_top_logprobs_idx"],
        input_logprob_columns=next_pp_outputs.tensors.get("input_logprob_columns"),
        input_token_ids_logprobs_val=next_pp_outputs["input_token_ids_logprobs_val"],
        input_token_ids_logprobs_idx=next_pp_outputs["input_token_ids_logprobs_idx"],
    )
    extend_input_len_per_req = next_pp_outputs["extend_input_len_per_req"]
    extend_logprob_start_len_per_req = next_pp_outputs[
        "extend_logprob_start_len_per_req"
    ]

    return logits_output, extend_input_len_per_req, extend_logprob_start_len_per_req


@dataclass
class EmbeddingBatchResult:
    """Result from an embedding/classification forward pass.

    Attributes:
        embeddings: Model output — pooled embeddings or classification logits.
        pooled_hidden_states: Raw hidden states before the task head.  Present
            only when the batch contained ``return_pooled_hidden_states=True``
            requests.  Tensor (uniform shapes) or list of tensors (MIS).
        copy_done: CUDA event recorded after the async CPU copy completes.
        unified_forward_done: The unified pool's record of an overlapped
            forward; processing the result retires it.
    """

    embeddings: torch.Tensor
    pooled_hidden_states: Optional[torch.Tensor] = None
    copy_done: Optional[Union[torch.cuda.Event, HostCopyDone]] = None
    unified_forward_done: Optional[torch.cuda.Event] = None
    can_run_cuda_graph: bool = False
    fpm_timing: Optional[FpmTiming] = None
    # The step's launch record, for the unified pool's processing.
    forward_launch: Optional[ForwardLaunch] = None

    @torch.profiler.record_function("copy_embedding_to_cpu")
    def copy_to_cpu(self):
        """Copy embeddings and pooled hidden states to CPU for overlap scheduling."""
        if isinstance(self.embeddings, torch.Tensor):
            self.copy_done = torch.get_device_module(self.embeddings.device).Event()
            self.embeddings = _async_d2h(self.embeddings)
        else:
            assert isinstance(self.embeddings, list)
            if len(self.embeddings) == 0:
                return

            self.copy_done = torch.get_device_module(self.embeddings[0].device).Event()
            self.embeddings = [_async_d2h(emb) for emb in self.embeddings]

        if self.pooled_hidden_states is not None:
            if isinstance(self.pooled_hidden_states, list):
                self.pooled_hidden_states = [
                    _async_d2h(t) for t in self.pooled_hidden_states
                ]
            else:
                self.pooled_hidden_states = _async_d2h(self.pooled_hidden_states)

        self.copy_done.record()


def is_health_check_generate_req(recv_req):
    rid = getattr(recv_req, "rid", None)
    return rid is not None and rid.startswith(HEALTH_CHECK_RID_PREFIX)


class MsgpackDecodeError(ValueError):
    """A msgpack frame the typed decoder rejected, with the failure explained:
    ``rid`` (when recoverable from the raw tagged array) and a human-readable
    ``reason`` whose leading ``$[<n>]`` array index is resolved to the struct
    field name.
    """

    def __init__(self, rid: Optional[str], reason: str):
        super().__init__(reason)
        self.rid = rid
        self.reason = reason


def msgpack_decode_explained(data: bytes) -> Any:
    """`io_struct.msgpack_decode`, but a rejected frame raises
    `MsgpackDecodeError` carrying the rid (recovered via an untyped re-decode of
    the tagged array) and a reason with the failing field named — for callers
    that must report the failure back to a client (e.g. the rust ingress)
    instead of just crashing."""
    # TODO: the hook_custom_types() currently only apply for unit tests, once it
    # esclate to the main code, we can provide a function to access the _all_types

    try:
        return io_struct.msgpack_decode(data)
    except Exception as e:
        msg = str(e)
        try:
            arr = msgspec.msgpack.decode(data)
        except Exception:
            arr = None
        if not (isinstance(arr, (list, tuple)) and arr):
            raise MsgpackDecodeError(None, msg) from e
        # Tagged array_like layout is [tag, *fields]; rid is the first field of
        # every BaseReq struct.
        rid = str(arr[1]) if len(arr) > 1 and arr[1] is not None else None
        tag_to_fields = {
            cls.__struct_config__.tag: cls.__struct_fields__
            for cls in io_struct._all_types
            if isinstance(cls, type) and issubclass(cls, msgspec.Struct)
        }
        fields = tag_to_fields.get(arr[0])
        if fields is not None:
            # Leading ``$[<n>]`` in a msgspec ValidationError path, e.g.
            # ``$[12][0]``.
            m = re.search(r"\$\[(\d+)\]", msg)
            if m is not None:
                idx = int(m.group(1))
                if 1 <= idx <= len(fields):
                    msg = f"{msg[: m.start()]}$.{fields[idx - 1]}{msg[m.end() :]}"
        raise MsgpackDecodeError(rid, msg) from e


def compute_num_reserved_tokens() -> int:
    """Output token slots reserved per request, on top of its input.

    The current eagle implementation stores draft tokens in the output token
    slots, so the context budget has to account for them; every other algorithm
    reserves nothing. Shared by the scheduler's `max_req_input_len`
    (`get_request_length_limits`), `TokenizerManager`, and the rust server's
    `server_args` handoff (`RustServer._build_server_args`), which needs the same
    number to run the total-token check in Rust.
    """
    spec = get_spec()
    algorithm = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    if not algorithm.is_eagle():
        return 0
    return max(
        spec.speculative_eagle_topk * spec.speculative_num_steps,
        max_speculative_num_draft_tokens(),
    )


def make_abort_req(
    req: Req, finished_reason: Optional[FinishReasonDict] = None
) -> AbortReq:
    return AbortReq(
        rid=req.rid,
        finished_reason=finished_reason,
        weight_versions=compute_weight_version_spans(
            req.weight_version_events,
            current_version=get_serving().weight_version,
            num_output_tokens=len(req.output_ids),
        ),
        prefill_weight_versions=req.prefill_weight_versions,
    )


def scheduler_died_error(rank: int, proc) -> RuntimeError:
    """Build a descriptive error for a scheduler process that died during init."""
    proc.join(timeout=10)
    return RuntimeError(
        f"Rank {rank} scheduler died during initialization "
        f"(exit code: {proc.exitcode}). "
        f"If exit code is -9 (SIGKILL), a common cause is the OS OOM killer. "
        f"Run `dmesg -T | grep -i oom` to check."
    )


def wait_for_scheduler_ready(
    scheduler_pipe_readers: List,
    scheduler_procs: List,
) -> List[Dict]:
    """Wait for the model to finish loading and return scheduler infos.

    Uses poll() with timeout instead of blocking recv(), so that child process
    death (e.g. OOM SIGKILL) is detected promptly instead of hanging forever.
    """
    scheduler_infos = []
    for i in range(len(scheduler_pipe_readers)):
        while True:
            if scheduler_pipe_readers[i].poll(timeout=5.0):
                try:
                    data = scheduler_pipe_readers[i].recv()
                except EOFError:
                    raise scheduler_died_error(i, scheduler_procs[i])
                if data["status"] != "ready":
                    raise RuntimeError(
                        "Initialization failed. Please see the error messages above."
                    )
                scheduler_infos.append(data)
                break

            # Poll timed out — check all processes for early death
            for j in range(len(scheduler_procs)):
                if not scheduler_procs[j].is_alive():
                    raise scheduler_died_error(j, scheduler_procs[j])

    return scheduler_infos
