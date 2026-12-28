# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Logits processing."""

import dataclasses
import functools
import logging
from contextlib import contextmanager
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from torch import nn

from sglang.kernels.ops.activation.softcap import (
    cast_to_float32_logits,
    gathered_softcap_logits,
)
from sglang.kernels.ops.activation.softcap import (
    softcap_inplace_logits as fused_softcap,
)
from sglang.kernels.ops.activation.softcap import (
    softcap_to_float32_logits,
)
from sglang.kernels.ops.sampling.softcap_row_argmax import (
    merge_row_argmax_shards,
    softcap_row_argmax,
)
from sglang.kernels.ops.speculative.topk1 import (
    draft_topk1_shard_partials,
    draft_topk1_shard_partials_width,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
from sglang.srt.distributed.device_communicators import triton_symm_mem_ag
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    hidden_all_gather,
    row_all_to_all,
    vocab_gather_for,
)
from sglang.srt.distributed.device_communicators.vocab_gather import make_vocab_gather
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates, pack_aux_hidden_states
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    attn_tp_all_gather,
    attn_tp_all_gather_into_tensor,
    dp_gather_replicate,
    dp_scatter,
    get_dp_device,
    get_dp_dtype,
    get_dp_hidden_size,
    get_is_extend_in_batch,
    lm_head_vp_spans_replicas,
    note_dp_exchange_in_prefill_graph,
    world_dp_gather_enabled,
)
from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    LogprobStage,
    compute_row_log_normalizer,
    gather_token_id_logprobs,
    get_token_ids_logprobs_raw,
    get_top_logprobs_raw,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    lm_head_vp_group,
)
from sglang.srt.managers.auxiliary_output import DeviceAuxiliaryOutput
from sglang.srt.managers.req_types import TokenIdRows
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (
    LoRABatchLayout,
    get_disagg,
    get_exec,
    get_forward,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import (
    async_d2h,
    async_h2d_tensor,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_pin_memory_available,
    use_intel_amx_backend,
)

if TYPE_CHECKING:
    from sglang.srt.beam_search.trie_output_head import BeamTrieOutputHead

logger = logging.getLogger(__name__)

_is_npu = is_npu()
_NEXTN_DRAFT_HOP = envs.SGLANG_OPT_NEXTN_DRAFT_HOP.get()
_is_gfx95 = is_hip() and is_gfx95_supported()
_is_cpu = is_cpu()
_is_cuda = is_cuda()
# On gfx1250, torch.mm for a bf16 lm_head is slower than aiter's GEMM.
_use_aiter_lm_head = use_aiter() and is_gfx1250_supported()
if _use_aiter_lm_head:
    from aiter.tuned_gemm import tgemm


def _aiter_lm_head_ok(hidden_states: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _use_aiter_lm_head
        and hidden_states.dim() == 2
        and hidden_states.dtype == weight.dtype == torch.bfloat16
    )


def apply_logit_scale(
    logits: torch.Tensor, logit_scale: Optional[float]
) -> torch.Tensor:
    """Scale ``logits`` in place by ``logit_scale``. None and 1.0 leave them as they are
    without launching a kernel (many models pass 1.0 as their default scale)."""
    if logit_scale is not None and logit_scale != 1.0:
        logits.mul_(logit_scale)
    return logits


_UNQUANTIZED_LM_HEAD_METHODS = {
    "UnquantizedEmbeddingMethod",
    "UnquantizedLinearMethod",
    "PackWeightMethod",
}

# None outside a FlashInfer autotune pass; inside one, whether that pass runs the
# LM head. Not-None means the forward's output is discarded -- attention backends
# read that via get_in_autotune_dummy_run() to skip a cross-node exchange.
# Skipping the LM head skips its [batch * num_dp_ranks, vocab] all-gather, which OOMs
# under DP attention with a tight mem_fraction_static.
_autotune_run_lm_head: Optional[bool] = None


def _runtime_optimized_vocab_shards_enabled() -> bool:
    return envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()


# Target-verify logits formats a graph runner captures for a sharded-verify processor.
VERIFY_VOCAB_SHARDS = "vocab_shards"
VERIFY_FULL_LOGITS = "full_logits"
VERIFY_LOGITS_VARIANTS = (VERIFY_VOCAB_SHARDS, VERIFY_FULL_LOGITS)

_GFX1250_LMHEAD = None


def _gfx1250_lmhead_applies(x: torch.Tensor, w: torch.Tensor) -> bool:
    """gfx1250: split-K Triton FP32-output lm_head for decode widths."""
    global _GFX1250_LMHEAD
    if _GFX1250_LMHEAD is None:
        try:
            _GFX1250_LMHEAD = (
                "gfx1250" in torch.cuda.get_device_properties(x.device).gcnArchName
            )
        except Exception:
            _GFX1250_LMHEAD = False
    if not _GFX1250_LMHEAD:
        return False
    from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import applies, wide_applies

    return applies(x, w) or wide_applies(x, w)


class SamplingMaskStatus(IntEnum):
    """Ordered by severity so distributed MAX reaches one policy decision."""

    OK = 0
    OVERFLOW = 1
    INVALID = 2


@dataclasses.dataclass
class SamplingMaskOutput:
    """Sampling-support IDs and optional full-support behavior logprobs."""

    token_ids: torch.Tensor
    lengths: torch.Tensor
    selected_logprobs: torch.Tensor
    support_logprobs: Optional[torch.Tensor]
    statuses: torch.Tensor
    num_accept_tokens: Optional[torch.Tensor] = None

    def map_device_tensors(self, fn) -> None:
        self.token_ids = fn(self.token_ids)
        self.lengths = fn(self.lengths)
        self.selected_logprobs = fn(self.selected_logprobs)
        if self.support_logprobs is not None:
            self.support_logprobs = fn(self.support_logprobs)
        self.statuses = fn(self.statuses)
        if self.num_accept_tokens is not None:
            self.num_accept_tokens = fn(self.num_accept_tokens)


def _trace_e2e_logits(stage: str, **fields) -> None:
    if not envs.SGLANG_TRACE_LOGITS_E2E.get():
        return
    try:
        parallel = get_parallel()
        rank = f"dp={parallel.attn_dp_rank} tp={parallel.tp_rank}"
    except Exception:
        rank = "rank=unknown"
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"SGLANG_TRACE_LOGITS_E2E {rank} stage={stage} {details}", flush=True)


def get_in_autotune_dummy_run() -> bool:
    return _autotune_run_lm_head is not None


@contextmanager
def autotune_dummy_run_mode(*, run_lm_head: bool):
    global _autotune_run_lm_head
    _autotune_run_lm_head = run_lm_head
    try:
        yield
    finally:
        _autotune_run_lm_head = None


@dataclasses.dataclass
class _TypedCustomizedInfo:
    """A ``customized_info`` value with one row per request of the batch."""

    # Host lists once the scheduler materializes the batch's rows.
    rows: Union[torch.Tensor, List[Any]]
    # Recorded after the rows' copy to the host; reading the rows waits on it.
    ready: Optional[torch.Event] = None


class TokenCustomizedInfo(_TypedCustomizedInfo):
    """``[batch_size, width]``: one value per emitted token, stored at that
    token's output position. A speculative step stores its accepted tokens'."""


class RequestCustomizedInfo(_TypedCustomizedInfo):
    """``[batch_size]``: one value per request, stored once at its first output."""


@dataclasses.dataclass
class LogitsProcessorOutput:
    ## Part 1: This part will be assigned in python/sglang/srt/layers/logits_processor.py::LogitsProcessor
    # The logits of the next tokens.       shape: [#seq, vocab_size]
    # Can be None for certain prefill-only requests (e.g., multi-item scoring) that don't need next token generation
    next_token_logits: Optional[torch.Tensor]
    # Used by speculative decoding (EAGLE)
    # The last hidden layers
    hidden_states: Optional[torch.Tensor] = None

    # Original flattened token indices when only a subset of hidden rows is captured.
    hidden_states_token_indices: Optional[torch.Tensor] = None
    # None means next_token_logits is the full [rows, V] logits.
    next_token_logits_layout: Optional[LogitsLayout] = None

    # Post-norm last-layer hidden states of every token, kept under full capture
    # when `hidden_states` holds the aux hidden states
    # (--enable-return-aux-hidden-states).
    # For in-process consumers of this output; not copied into the response path.
    last_hidden_states: Optional[torch.Tensor] = None
    # Under the draft_argmax_only forward flag, set instead of next_token_logits:
    # all-reduced draft_topk1_shard_partials, fp32 [#seq, tp_size * num_splits * 4].
    next_token_argmax_partials: Optional[torch.Tensor] = None

    ## Part 2: This part will be assigned in python/sglang/srt/layers/sampler.py::Sampler
    # Log probs of the output tokens. With SGLANG_RETURN_ORIGINAL_LOGPROB set,
    # they are taken before temperature is applied; otherwise after.
    next_token_logprobs: Optional[torch.Tensor] = None
    # The logprobs and ids of the top-k tokens in output positions. shape: [#seq, k]
    # A per-row list, or one [#seq, k] tensor when every row has the same k.
    next_token_top_logprobs_val: Optional[Union[List, torch.Tensor]] = None
    next_token_top_logprobs_idx: Optional[Union[List, torch.Tensor]] = None
    # The logprobs and ids of the requested token ids in output positions. shape: [#seq, n] (n is the number of requested token ids)
    # Can contain either lists or GPU tensors (for delayed copy optimization in prefill-only requests)
    next_token_token_ids_logprobs_val: Optional[
        List[Union[List[float], torch.Tensor]]
    ] = None
    next_token_token_ids_logprobs_idx: Optional[List] = None
    # Post-filter support IDs and requested behavior logprobs, bounded by server
    # capacity. Logprobs are normalized over the full realized support.
    sampling_mask_output: Optional[SamplingMaskOutput] = None
    next_token_sampling_mask_idx: Optional[
        List[Optional[Union[np.ndarray, List[np.ndarray]]]]
    ] = None
    next_token_sampling_logprobs: Optional[
        List[Optional[Union[np.ndarray, List[np.ndarray]]]]
    ] = None
    next_token_sampling_mask_status: Optional[List[Optional[int]]] = None

    ## Part 3: Prefill-only. This part will be assigned in python/sglang/srt/layers/logits_processor.py::LogitsProcessor
    # The logprobs of input tokens.        shape: [#token]
    input_token_logprobs: Optional[torch.Tensor] = None
    # The logprobs and ids of the top-k tokens in input positions.  shape: [#seq, #token, k]
    # The chunked input logprob path gives each sequence [rows, k] CPU spans
    # until finalize_input_logprobs turns them into rows.
    input_top_logprobs_val: Optional[List] = None
    input_top_logprobs_idx: Optional[List] = None
    # Per sequence, the [rows, k] float32 host spans of its input candidate
    # selector's weights; None when the batch has no such request.
    input_top_logprobs_weights: Optional[List[List[torch.Tensor]]] = None
    input_logprob_columns: Optional[List[dict[str, List[torch.Tensor]]]] = None
    # The logprobs and ids of the requested token ids in input positions. shape: [#seq, n] (n is the number of requested token ids)
    # Can contain either lists or GPU tensors (for delayed GPU-to-CPU transfer optimization)
    input_token_ids_logprobs_val: Optional[List[Union[List[float], torch.Tensor]]] = (
        None
    )
    input_token_ids_logprobs_idx: Optional[List] = None

    # Completion of input-logprob copies from borrowed graph storage.
    input_logprobs_copy_done: Optional[torch.cuda.Event] = None

    ## Part 4: Diffusion LLM only.
    full_logits: Optional[torch.Tensor] = None

    # Beam search only: raw pre-sample logits for the scheduler-side joint
    # selection; see beam_search.logits_capture.
    beam: Optional[BeamLogitsCapture] = None
    beam_normalizer: Optional[torch.Tensor] = None

    ## Part 5: Customized Info
    customized_info: Optional[Dict[str, List[Any]]] = None

    ## Part 6: Temporary variables
    # FIXME: These fields are not logits-related but are passed through here as a
    # workaround since ForwardBatch is local to forward_batch_generation().
    # They should be moved to GenerationBatchResult to keep this class clean.
    mm_input_embeds: Optional[torch.Tensor] = None

    # Scheduler-local output copied alongside the ordinary generation result.
    auxiliary_device_output: Optional[DeviceAuxiliaryOutput] = None

    def replace_next_token_logits(
        self,
        logits: Optional[torch.Tensor],
        layout: Optional[LogitsLayout] = None,
    ) -> None:
        self.next_token_logits = logits
        self.next_token_logits_layout = layout

    def materialize_logits(
        self, raw_num_tokens: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        layout = self.next_token_logits_layout
        if self.next_token_logits is not None:
            if layout is not None:
                self.replace_next_token_logits(
                    layout.to_full(
                        self.next_token_logits, raw_num_tokens=raw_num_tokens
                    )
                )
            elif raw_num_tokens is not None:
                self.next_token_logits = self.next_token_logits[:raw_num_tokens]
        return self.next_token_logits

    def own_customized_info(self) -> None:
        """Copy this forward's typed customized_info rows to the host.

        Producers may publish views of CUDA-graph or persistent buffers, and a
        graph replay hands back its capture-time dict, so the next forward
        rewrites them before the scheduler reads the result.
        """
        if not self.customized_info:
            return
        owned = dict(self.customized_info)
        ready = None
        for key, value in owned.items():
            if isinstance(value, _TypedCustomizedInfo):
                if ready is None and value.rows.device.type != "cpu":
                    ready = torch.get_device_module(value.rows.device).Event()
                owned[key] = type(value)(async_d2h(value.rows), ready)
        if ready is not None:
            ready.record()
        self.customized_info = owned

    def gather_vocab_shard(self) -> torch.Tensor:
        """Replace a vocabulary shard of `next_token_logits` with the full FP32
        logits, gathered over its layout's group; returns `next_token_logits`."""
        return self.materialize_logits()

    def finalize_input_logprobs(
        self, keep_top_logprob_spans: Optional[Sequence[bool]] = None
    ) -> None:
        """Wait for the input logprob copies, then turn each sequence's CPU
        spans into rows. A sequence whose ``keep_top_logprob_spans`` entry is
        set keeps its top-logprob spans: the scheduler assembles them into
        flat arrays (``return_flat_raw_top_logprobs``) with no list per row."""
        borrowed = self.input_logprobs_copy_done is not None
        if borrowed:
            self.input_logprobs_copy_done.synchronize()
            self.input_logprobs_copy_done = None
            # Only borrowed results contain token-id spans within each
            # sequence. Other producers (including multi-item scoring) keep
            # their existing layout.
            if self.input_token_ids_logprobs_val is not None:
                for i, spans in enumerate(self.input_token_ids_logprobs_val):
                    self.input_token_ids_logprobs_val[i] = [
                        row for span in spans for row in span.tolist()
                    ]
        keep = keep_top_logprob_spans
        for sequences in (self.input_top_logprobs_val, self.input_top_logprobs_idx):
            if sequences is None:
                continue
            assert keep is None or len(keep) == len(sequences)
            for i, spans in enumerate(sequences):
                # Rows already: another producer's layout, or finalized.
                if not (
                    isinstance(spans, list)
                    and spans
                    and isinstance(spans[0], torch.Tensor)
                ):
                    continue
                if keep is not None and keep[i]:
                    continue
                sequences[i] = [row for span in spans for row in span.tolist()]


def extend_reads_input_logprobs(forward_batch: ForwardBatch) -> bool:
    """Whether an extend batch returns logprobs for some token before a
    segment's last, so the LM head reads more than the last rows."""
    return forward_batch.return_logprob and any(
        extend_len > start_len
        for extend_len, start_len in zip(
            forward_batch.extend_seq_lens_cpu,
            forward_batch.extend_logprob_start_lens_cpu,
        )
    )


@dataclasses.dataclass
class LogitsMetadata:
    forward_mode: ForwardMode
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL
    next_token_logits_buffer: Optional[torch.Tensor] = None

    extend_return_logprob: bool = False
    extend_return_top_logprob: bool = False
    extend_token_ids_logprob: bool = False
    extend_seq_lens: Optional[torch.Tensor] = None
    extend_seq_lens_cpu: Optional[List[int]] = None
    extend_logprob_start_lens_cpu: Optional[List[int]] = None
    extend_logprob_pruned_lens_cpu: Optional[List[int]] = None
    top_logprobs_nums: Optional[List[int]] = None
    # Per request, ReqLogprob.input_candidate_selector; the prefix lens give
    # the position of a selector's first row.
    input_candidate_selectors: Optional[List[Optional[Any]]] = None
    extend_prefix_lens_cpu: Optional[List[int]] = None
    extend_input_logprob_token_ids_gpu: Optional[torch.Tensor] = None
    sample_indices_cpu: Optional[List[int]] = None
    input_logprob_indices_cpu: Optional[List[int]] = None
    token_ids_logprobs: Optional[List[Optional[Union[List[int], TokenIdRows]]]] = None

    # DP attention metadata. Not needed when DP attention is not used.
    # Number of tokens in the request.
    global_num_tokens_gpu: Optional[torch.Tensor] = None
    # The start position of local hidden states.
    dp_local_start_pos: Optional[torch.Tensor] = None
    dp_local_num_tokens: Optional[torch.Tensor] = None
    global_dp_buffer_len: Optional[int] = None
    # Number of tokens to sample per DP rank
    global_num_tokens_for_logprob_cpu: Optional[torch.Tensor] = None
    global_num_tokens_for_logprob_gpu: Optional[torch.Tensor] = None
    # The gather mode for DP attention
    dp_padding_mode: Optional[DpPaddingMode] = None

    # Whether this batch is prefill-only (no token generation needed)
    is_prefill_only: bool = False
    beam_trie_levels: Optional[torch.Tensor] = None
    # The only reader of these logits takes them in the LM head's dtype: skip the
    # fp32 copy where the processor can.
    logits_in_lm_head_dtype: bool = False

    # Carried from ForwardBatch so logits pruning can reconstruct the SP gather.
    attn_tp_sequence_sharded: bool = False

    mm_input_embeds: Optional[torch.Tensor] = None

    # DRAFT_EXTEND_V2: when set, lm_head and LAST hidden capture use only these
    # rows (see EagleDraftExtendInput.select_index).
    draft_extend_select_index: Optional[torch.Tensor] = None

    # TARGET_VERIFY: keep this batch's logits as vocabulary shards.
    verify_vocab_shards: bool = False

    @classmethod
    def from_forward_batch(cls, forward_batch: ForwardBatch):
        # MLP-sync may turn an idle rank into a dummy EXTEND for DP prefill
        # graphs. It still has no real request whose last token needs logits.
        forward_mode = forward_batch.forward_mode
        if forward_batch._original_forward_mode == ForwardMode.IDLE:
            forward_mode = ForwardMode.IDLE
        if (
            forward_mode.is_extend()
            and forward_batch.return_logprob
            and not forward_mode.is_target_verify()
        ):
            extend_return_top_logprob = any(
                x > 0 for x in forward_batch.top_logprobs_nums
            )
            extend_token_ids_logprob = any(
                x is not None for x in forward_batch.token_ids_logprobs
            )
            extend_return_logprob = extend_reads_input_logprobs(forward_batch)
            extend_logprob_pruned_lens_cpu = [
                extend_len - start_len
                for extend_len, start_len in zip(
                    forward_batch.extend_seq_lens_cpu,
                    forward_batch.extend_logprob_start_lens_cpu,
                )
            ]
        else:
            extend_return_logprob = extend_return_top_logprob = (
                extend_token_ids_logprob
            ) = extend_logprob_pruned_lens_cpu = False

        if forward_batch.forward_mode.is_draft_extend_v2():
            draft_extend_select_index = forward_batch.spec_info.select_index
        else:
            draft_extend_select_index = None

        return cls(
            forward_mode=forward_mode,
            capture_hidden_mode=forward_batch.capture_hidden_mode,
            next_token_logits_buffer=forward_batch.next_token_logits_buffer,
            extend_return_logprob=extend_return_logprob,
            extend_return_top_logprob=extend_return_top_logprob,
            extend_token_ids_logprob=extend_token_ids_logprob,
            extend_seq_lens=forward_batch.extend_seq_lens,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            extend_logprob_start_lens_cpu=forward_batch.extend_logprob_start_lens_cpu,
            extend_logprob_pruned_lens_cpu=extend_logprob_pruned_lens_cpu,
            top_logprobs_nums=forward_batch.top_logprobs_nums,
            input_candidate_selectors=forward_batch.input_candidate_selectors,
            extend_prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
            token_ids_logprobs=forward_batch.token_ids_logprobs,
            extend_input_logprob_token_ids_gpu=forward_batch.extend_input_logprob_token_ids_gpu,
            is_prefill_only=forward_batch.is_prefill_only,
            attn_tp_sequence_sharded=forward_batch.attn_tp_sequence_sharded,
            beam_trie_levels=(
                None if forward_batch.beam is None else forward_batch.beam.trie_levels
            ),
            logits_in_lm_head_dtype=(
                forward_batch.beam is not None
                and forward_batch.beam.logits_in_lm_head_dtype
            ),
            global_num_tokens_gpu=forward_batch.global_num_tokens_gpu,
            dp_local_start_pos=forward_batch.dp_local_start_pos,
            dp_local_num_tokens=forward_batch.dp_local_num_tokens,
            global_dp_buffer_len=forward_batch.global_dp_buffer_len,
            global_num_tokens_for_logprob_cpu=forward_batch.global_num_tokens_for_logprob_cpu,
            global_num_tokens_for_logprob_gpu=forward_batch.global_num_tokens_for_logprob_gpu,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
            mm_input_embeds=forward_batch.mm_input_embeds,
            draft_extend_select_index=draft_extend_select_index,
        )

    def compute_dp_attention_metadata(self):
        cumtokens = torch.cumsum(self.global_num_tokens_for_logprob_gpu, dim=0)
        dp_rank = get_parallel().attn_dp_rank
        if dp_rank == 0:
            dp_local_start_pos = torch.zeros_like(
                self.global_num_tokens_for_logprob_gpu[0]
            )
        else:
            dp_local_start_pos = cumtokens[dp_rank - 1]

        self.dp_local_start_pos = dp_local_start_pos
        self.dp_local_num_tokens = self.global_num_tokens_for_logprob_gpu[dp_rank]

        hidden_size = get_dp_hidden_size()
        dtype = get_dp_dtype()
        device = get_dp_device()

        if self.global_num_tokens_for_logprob_cpu is not None:
            # create a smaller buffer to reduce peak memory usage
            self.global_dp_buffer_len = sum(self.global_num_tokens_for_logprob_cpu)

        self.gathered_buffer = torch.empty(
            (
                self.global_dp_buffer_len,
                hidden_size,
            ),
            dtype=dtype,
            device=device,
        )


# Rows of rank-major staging a deferred gather into a caller's buffer holds at a time.
_DEFERRED_GATHER_CHUNK_ROWS = 512


def gathered_shards_to_float32(
    logits: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    """The permuted all-gather view [rows, num_shards, shard_width] of vocab
    shards to float32 [rows, vocab], in one pass."""
    rows, num_shards, shard_width = logits.shape
    width = num_shards * shard_width if vocab_size is None else vocab_size
    if out is None:
        out = torch.empty((rows, width), dtype=torch.float32, device=logits.device)
    else:
        assert tuple(out.shape) == (rows, width), (
            f"out shape {tuple(out.shape)} != ({rows}, {width})"
        )
        assert out.dtype == torch.float32, f"out dtype {out.dtype} != float32"
    if rows == 0:
        return out
    gathered = logits.permute(1, 0, 2)
    if logits.is_cuda and gathered.is_contiguous():
        return gathered_softcap_logits(gathered, None, out)
    flat = logits.reshape(rows, num_shards * shard_width)[:, :width].float()
    return out.copy_(flat)


@functools.cache
def row_gather(group):
    return make_vocab_gather(group, local_width=4, symm_rows=0)


def lm_head_vp_max_rows_for_group(
    *,
    local_rows: int,
    counts: Sequence[int],
    first_replica: int,
    replicas_per_group: int,
    attn_tp_size: int,
    is_extend_in_batch: bool,
) -> int:
    """Rank-uniform row count for an LM-head VP group's hidden all-gather."""
    group_rows = max(
        ceil_align(count, attn_tp_size)
        for count in counts[first_replica : first_replica + replicas_per_group]
    )
    if is_extend_in_batch:
        return group_rows
    # Decode rows arrive padded by prepare_mlp_sync_batch: to attn_tp_size, or all to the max.
    return max(local_rows, group_rows)


class LogitsProcessor(nn.Module):
    # Override point: a subclass serving input candidate selectors names its
    # InputLogprobProcessor subclass here.
    input_logprob_processor_cls = InputLogprobProcessor
    # deferred_argmax via row_gather (Muse Spark, Hopper)
    use_row_gather = False

    def __init__(
        self,
        config,
        skip_all_gather: bool = False,
        logit_scale: Optional[float] = None,
        return_full_logits: bool = False,
        is_draft: bool = False,
    ):
        super().__init__()
        self.config = config
        self.is_draft = is_draft
        self.vocab_size = config.vocab_size
        # Columns at [valid_vocab_size:] are padding, masked to -inf.
        self.valid_vocab_size: Optional[int] = None
        self.logit_scale = logit_scale
        self._lm_head_vp_group = lm_head_vp_group()
        self._lm_head_vp_spans_replicas = (
            self._lm_head_vp_group is not None and lm_head_vp_spans_replicas()
        )
        self._lm_head_vp_slot_rows = 0
        if self._lm_head_vp_spans_replicas:
            # The hidden rows of the largest captured decode step take the NVLink push.
            cuda_graph_config = get_exec().graph.cuda_graph_config
            decode_max_bs = (
                cuda_graph_config.decode.max_bs
                if cuda_graph_config is not None
                else None
            )
            self._lm_head_vp_slot_rows = (decode_max_bs or 0) * (
                get_spec().speculative_num_draft_tokens or 1
            )
        self.use_attn_tp_group = get_parallel().enable_dp_lm_head
        self.use_tp_lm_head_all_to_all = get_parallel().enable_tp_lm_head_all_to_all
        self.use_fp32_lm_head = get_exec().features.enable_fp32_lm_head or getattr(
            config, "enable_lm_head_fp32", False
        )
        self.use_fp32_lm_head_output = getattr(
            config, "enable_lm_head_output_fp32", False
        )
        if self.use_attn_tp_group:
            self.attn_tp_size = get_parallel().attn_tp_size
            self.do_tensor_parallel_all_gather = (
                not skip_all_gather and self.attn_tp_size > 1
            )
            self.do_tensor_parallel_all_gather_dp_attn = False
        else:
            self.do_tensor_parallel_all_gather = (
                not skip_all_gather and get_parallel().tp_size > 1
            )
            self.do_tensor_parallel_all_gather_dp_attn = (
                self.do_tensor_parallel_all_gather and get_parallel().attn_dp_size != 1
            )
        # Set before graph capture by a speculative worker that finishes the TP
        # gather itself (see finish_deferred_gather / deferred_argmax).
        self.defer_verify_gather = False
        # Set before graph capture by a megakernel binding that computes the target-verify
        # lm_head itself: hidden -> this rank's vocab-shard logits, or None (SGLang's runs).
        self.verify_lm_head = None
        self.defer_plain_gather = envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER.get()
        self._sharded_verify_eligible = (
            _runtime_optimized_vocab_shards_enabled()
            and self.do_tensor_parallel_all_gather
            and not self.use_attn_tp_group
            and not self.do_tensor_parallel_all_gather_dp_attn
            and not self.use_tp_lm_head_all_to_all
            and not return_full_logits
            and self._lm_head_vp_group is None
        )
        # A speculative worker must explicitly opt in after establishing that
        # its verify consumer understands ``next_token_logits_layout``.
        # UNO, DSpark, and out-of-tree consumers otherwise retain the stock
        # full-vocabulary gather even when the runtime master switch is on.
        self.sharded_verify = False
        self._sharded_verify_temperature_keys = False
        self.final_logit_softcapping = getattr(
            self.config, "final_logit_softcapping", None
        )
        if (
            self.final_logit_softcapping is not None
            and self.final_logit_softcapping <= 0
        ):
            self.final_logit_softcapping = None
        # A draft's plain TP gather is all-gather + movedim copy + fp32 cast;
        # _gather_softcap_fused does the last two in one pass. Validated on gfx950.
        self.fuse_plain_gather_cast = (
            self.is_draft and _is_gfx95 and not self.final_logit_softcapping
        )

        # Pure-TP vocab-parallel logits that are only gathered and cast: the
        # top-1 can be taken per shard (see enable_draft_argmax_exchange).
        self.can_exchange_argmax = (
            _is_cuda
            and envs.SGLANG_SPEC_DRAFT_ARGMAX_EXCHANGE.get()
            and self.do_tensor_parallel_all_gather
            and not self.use_attn_tp_group
            and not self.do_tensor_parallel_all_gather_dp_attn
            and not self.use_tp_lm_head_all_to_all
            and self.final_logit_softcapping is None
        )
        # The replicated --enable-dp-lm-head head, run vocab-parallel over the DP
        # ranks for a greedy draft (see _get_argmax_partials_dp).
        self.can_exchange_argmax_dp = _is_cuda and _dp_lm_head_can_shard_for_draft(
            use_attn_tp_group=self.use_attn_tp_group,
            final_logit_softcapping=self.final_logit_softcapping,
            fp32_lm_head=self.use_fp32_lm_head or self.use_fp32_lm_head_output,
        )
        # Opted in only on speculative draft processors; see _draft_argmax_requested.
        self.draft_argmax_exchange = False
        # (group name, rows, partials width) -> all-reduce method or None.
        self._argmax_exchange_methods: Dict[Tuple[str, int, int], Optional[str]] = {}
        self._argmax_exchange_logged: Set[str] = set()

        self.return_full_logits = return_full_logits
        features = get_exec().features
        self.keep_last_hidden_states = features.aux_hidden_state_capture is not None
        # Capture-only mode: how many layers the model must capture, when
        # --return-aux-hidden-state-layer-ids names them.
        layer_ids = features.return_aux_hidden_state_layer_ids
        self.expected_aux_hidden_states = (
            len(layer_ids)
            if self.keep_last_hidden_states and layer_ids is not None
            else None
        )
        self._aux_hidden_states_checked = False
        self.rl_on_policy_target = get_exec().deterministic.rl_on_policy_target
        self.beam_trie_output_head: Optional[BeamTrieOutputHead] = None

        self._logits_gatherer = triton_symm_mem_ag.MultimemAllGatherer(
            max_tokens=triton_symm_mem_ag.recommended_max_tokens(
                include_prefill=False, floor=128
            ),
            enabled=self.do_tensor_parallel_all_gather and not self.use_attn_tp_group,
            skip_entry_sync=True,
        )

        chunking_group = None
        if (
            self.do_tensor_parallel_all_gather
            and not self.do_tensor_parallel_all_gather_dp_attn
        ):
            parallel = get_parallel()
            group = (
                parallel.attn_tp_group if self.use_attn_tp_group else parallel.tp_group
            )
            chunking_group = group.cpu_group
        self.input_logprob_processor = self.input_logprob_processor_cls(
            self.vocab_size, chunking_group=chunking_group
        )

    def enable_sharded_verify(self, *, temperature_keys: bool = False) -> None:
        """Opt in a verify consumer that understands vocab-shard outputs.

        temperature_keys: the bound local key policy may serve temperature rows;
        the stock policy serves greedy rows only.
        """
        self.sharded_verify = self._sharded_verify_eligible
        self._sharded_verify_temperature_keys = temperature_keys

    def verify_uses_vocab_shards(self, forward_batch: ForwardBatch) -> bool:
        """Whether this target verify keeps its logits as vocabulary shards.

        Every TP rank must take the same LM-head collective, so this reads only
        batch sampling parameters that every rank receives identically.
        """
        if not (self.sharded_verify and forward_batch.forward_mode.is_target_verify()):
            return False
        info = forward_batch.sampling_info
        if info is None:
            return False
        from sglang.srt.speculative.sharded_verify import (
            sampling_allows_vocab_shards,
            spec_allows_vocab_shards,
        )

        return sampling_allows_vocab_shards(
            info.facts,
            return_logprob=forward_batch.return_logprob,
            # request seeds stay on stock seeded sampling
            has_local_keys=self._sharded_verify_temperature_keys
            and not info.facts.seeded,
        ) and spec_allows_vocab_shards(get_spec())

    def _batch_vocab_shards(self, forward_batch: ForwardBatch) -> bool:
        if not self.sharded_verify:
            return False
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_logits_variant,
            get_is_capture_mode,
        )

        if get_is_capture_mode():
            # A runner capturing both formats names the one it is recording.
            return (
                forward_batch.forward_mode.is_target_verify()
                and get_capture_logits_variant() == VERIFY_VOCAB_SHARDS
            )
        return self.verify_uses_vocab_shards(forward_batch)

    @property
    def logits_gatherer_pending(self) -> bool:
        return self._logits_gatherer.prebuild_pending

    def prebuild_logits_gatherer(self, *, shard_width: int, dtype: torch.dtype) -> bool:
        """Build the TP logits all-gather state; True when built.
        ``dtype`` is the lm_head output dtype unless _compute_lm_head forces one."""
        return self._logits_gatherer.prebuild(
            hidden_size=shard_width, dtype=self._logits_dtype(dtype)
        )

    def prebuild_lm_head_vp_gather(
        self, lm_head: VocabParallelEmbedding, *, dtype: torch.dtype
    ) -> None:
        """Build the vocab gather the VP LM head uses, keyed as the forward keys it."""
        if self._lm_head_vp_spans_replicas:
            vocab_gather_for(
                self._lm_head_vp_group,
                local_width=lm_head.embedding_dim,
                dtype=dtype,
                slot_rows=self._lm_head_vp_slot_rows,
            )
        else:
            vocab_gather_for(
                self._lm_head_vp_group,
                local_width=lm_head.num_embeddings_per_partition,
                dtype=self._logits_dtype(dtype),
            )

    def _logits_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if self.use_fp32_lm_head or self.use_fp32_lm_head_output:
            return torch.float32
        if self.rl_on_policy_target is not None:
            return torch.bfloat16
        return dtype

    def enable_draft_argmax_exchange(self) -> bool:
        """Opt this speculative-draft processor into argmax partials.

        Afterwards a forward under ``get_forward().scoped(draft_argmax_only=True)``
        may return ``next_token_argmax_partials`` instead of logits; it still
        returns logits whenever the exchange does not apply, so callers handle
        both. Returns whether the processor is eligible (rank-invariant).
        """
        self.draft_argmax_exchange = (
            self.can_exchange_argmax or self.can_exchange_argmax_dp
        )
        return self.draft_argmax_exchange

    def _draft_argmax_requested(self) -> bool:
        # Processors never opted in (targets) and compiled forwards skip the
        # flag read: it is contextvar-backed, which Dynamo cannot trace.
        return (
            self.draft_argmax_exchange
            and not torch.compiler.is_compiling()
            and get_forward().draft_argmax_only
        )

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head: VocabParallelEmbedding,
        logits_metadata: Union[LogitsMetadata, ForwardBatch],
        aux_hidden_states: Optional[AuxHiddenStates] = None,
        hidden_states_before_norm: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        # Extract MIS / setwise indices before ForwardBatch → LogitsMetadata conversion
        multi_item_delimiter_indices = None
        token_indices_to_pool = None
        if isinstance(logits_metadata, ForwardBatch):
            multi_item_delimiter_indices = logits_metadata.multi_item_delimiter_indices
            token_indices_to_pool = logits_metadata.token_indices_to_pool
            verify_vocab_shards = self._batch_vocab_shards(logits_metadata)
            logits_metadata = LogitsMetadata.from_forward_batch(logits_metadata)
            logits_metadata.verify_vocab_shards = verify_vocab_shards

        # Autotune dummy run discards this output. `is False` not `not`: None
        # means no autotune pass, which must not skip. Placed before the MIS /
        # DLLM / common dispatch so all three LM-head paths are skipped.
        if _autotune_run_lm_head is False:
            return LogitsProcessorOutput(next_token_logits=None)

        # Under LayerNorm SP the decoder loop leaves these sequence-sharded; undo
        # that before the LM head, which must not participate.
        hidden_states, hidden_states_before_norm = layernorm_sp.maybe_exit_gather(
            hidden_states=hidden_states,
            hidden_states_before_norm=hidden_states_before_norm,
            input_ids=input_ids,
            forward_mode=logits_metadata.forward_mode,
        )

        if self.expected_aux_hidden_states is not None:
            self._check_aux_hidden_states(
                aux_hidden_states, hidden_states, logits_metadata
            )

        if logits_metadata.input_candidate_selectors is not None and (
            token_indices_to_pool is not None
            or multi_item_delimiter_indices is not None
        ):
            # The two scoring paths below read top_logprobs_nums only.
            raise NotImplementedError(
                "Position scoring serves no input candidate selector"
            )

        # Setwise scoring (CausalLM): read label-token logprobs AT each anchor
        # position instead of the last token. Takes precedence over the MIS
        # delimiter path; the two are mutually exclusive for generation.
        if token_indices_to_pool is not None and logits_metadata.is_prefill_only:
            return self.compute_logprobs_at_positions(
                input_ids,
                hidden_states,
                lm_head,
                logits_metadata,
                token_indices_to_pool,
            )

        # Multi-item scoring only for prefill-only requests with pre-computed indices.
        if multi_item_delimiter_indices is not None and logits_metadata.is_prefill_only:
            return self.compute_logprobs_for_multi_item_scoring(
                input_ids,
                hidden_states,
                lm_head,
                logits_metadata,
                multi_item_delimiter_indices,
            )

        # Diffusion LLM only.
        if logits_metadata.forward_mode.is_dllm_extend():
            return self._get_dllm_logits(hidden_states, lm_head, logits_metadata)

        # Get the last hidden states and last logits for the next token prediction
        (
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            input_logprob_indices,
            token_to_seq_idx,
        ) = self._get_pruned_states(
            hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            logits_metadata,
        )

        hidden_states_to_store = self._get_hidden_states_to_store(
            hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            logits_metadata,
        )
        last_hidden_states_to_store = self._get_last_hidden_states_to_store(
            hidden_states, aux_hidden_states, logits_metadata
        )
        del hidden_states

        if not logits_metadata.extend_return_logprob:
            if self._draft_argmax_requested():
                partials = (
                    self._get_argmax_partials_dp(
                        pruned_states, lm_head, logits_metadata
                    )
                    if self.can_exchange_argmax_dp
                    else self._get_argmax_partials(pruned_states, lm_head)
                )
                if (
                    _NEXTN_DRAFT_HOP
                    and partials is not None
                    and not isinstance(partials, torch.Tensor)
                ):
                    # This step's top-1 runs in the next step's hop kernel (the sink is filled).
                    return LogitsProcessorOutput(
                        next_token_logits=None,
                        hidden_states=hidden_states_to_store,
                        last_hidden_states=last_hidden_states_to_store,
                        mm_input_embeds=logits_metadata.mm_input_embeds,
                    )
                if partials is not None:
                    return LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_argmax_partials=(
                            partials[sample_indices]
                            if sample_indices is not None
                            else partials
                        ),
                        hidden_states=hidden_states_to_store,
                        last_hidden_states=last_hidden_states_to_store,
                        mm_input_embeds=logits_metadata.mm_input_embeds,
                    )
            vocab_shard = self._verify_vocab_shard(lm_head, logits_metadata)
            if vocab_shard is not None:
                return LogitsProcessorOutput(
                    next_token_logits=self._get_shard_logits(
                        pruned_states, lm_head, logits_metadata
                    ),
                    next_token_logits_layout=LogitsLayout(
                        kind="vocab",
                        group="tp",
                        vocab=vocab_shard,
                        valid_vocab_size=self.valid_vocab_size,
                    ),
                    hidden_states=hidden_states_to_store,
                    last_hidden_states=last_hidden_states_to_store,
                    mm_input_embeds=logits_metadata.mm_input_embeds,
                )
            # Compute logits for both input and sampled tokens.
            beam_normalizer = None
            if self.beam_trie_output_head is None:
                logits = self._get_logits(pruned_states, lm_head, logits_metadata)
            else:
                from sglang.srt.beam_search.trie_output_head import beam_trie_logits

                logits, beam_normalizer = beam_trie_logits(
                    self, pruned_states, lm_head, logits_metadata
                )
            sampled_logits = (
                logits[sample_indices] if sample_indices is not None else logits
            )
            logits_layout = (
                self._deferred_vocab_layout(sampled_logits)
                if beam_normalizer is None
                and logits_metadata.forward_mode.is_target_verify()
                and self.is_deferred_shard(sampled_logits)
                else None
            )

            # Decode mode or extend mode without return_logprob.
            return LogitsProcessorOutput(
                next_token_logits=sampled_logits,
                next_token_logits_layout=logits_layout,
                hidden_states=hidden_states_to_store,
                last_hidden_states=last_hidden_states_to_store,
                mm_input_embeds=logits_metadata.mm_input_embeds,
                beam_normalizer=beam_normalizer,
            )

        logprobs_result, sampled_logits = self.input_logprob_processor.forward(
            pruned_states=pruned_states,
            sample_indices=sample_indices,
            input_logprob_indices=input_logprob_indices,
            token_to_seq_idx=token_to_seq_idx,
            lm_head=lm_head,
            get_logits_fn=self._get_logits,
            logits_metadata=logits_metadata,
            skip_chunking_for_dp_attn=(
                self.do_tensor_parallel_all_gather_dp_attn
                or (self._is_lm_head_vp(lm_head) and self._lm_head_vp_spans_replicas)
            ),
            lm_head_scratch_bytes=self.lm_head_scratch_bytes(pruned_states, lm_head),
        )

        logits_output = LogitsProcessorOutput(
            next_token_logits=sampled_logits,
            hidden_states=hidden_states_to_store,
            last_hidden_states=last_hidden_states_to_store,
            mm_input_embeds=logits_metadata.mm_input_embeds,
        )
        logprobs_result.write_input_to(logits_output)
        return logits_output

    def _is_lm_head_vp(self, lm_head: VocabParallelEmbedding) -> bool:
        return (
            self._lm_head_vp_group is not None
            and isinstance(lm_head, VocabParallelEmbedding)
            and lm_head.tp_group is self._lm_head_vp_group
        )

    def _verify_vocab_shard(
        self, lm_head: VocabParallelEmbedding, logits_metadata: LogitsMetadata
    ):
        """The VocabShard a target verify keeps its logits in, or None for the gather."""
        if not (
            self.sharded_verify
            and logits_metadata.verify_vocab_shards
            and not self.defer_verify_gather
            and logits_metadata.forward_mode.is_target_verify()
            and self.final_logit_softcapping is None
            and isinstance(lm_head, VocabParallelEmbedding)
            and lm_head.shard_indices.num_added_elements_padded == 0
        ):
            return None
        indices = lm_head.shard_indices
        start = indices.org_vocab_start_index
        valid = self._shard_valid_width(start, indices.num_org_elements)
        return VocabSlice(
            start=start,
            valid=valid,
            vocab_size=self.vocab_size,
        )

    def _get_shard_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> torch.Tensor:
        out = self._borrow_logits_buffer_storage(
            hidden_states, lm_head, logits_metadata.next_token_logits_buffer
        )
        logits = self._compute_lm_head(hidden_states, lm_head, out=out)
        return apply_logit_scale(logits, self.logit_scale)

    def _borrow_logits_buffer_storage(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        backing: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Borrow the graph's otherwise-unused full-vocabulary logits storage."""
        if (
            backing is None
            or not backing.is_contiguous()
            or backing.device != hidden_states.device
            or not hasattr(lm_head, "weight")
        ):
            return None
        output_dtype = (
            torch.float32
            if self.use_fp32_lm_head or self.use_fp32_lm_head_output
            else lm_head.weight.dtype
        )
        flat = backing.view(output_dtype).reshape(-1)
        shape = (hidden_states.shape[0], lm_head.weight.shape[0])
        numel = shape[0] * shape[1]
        if flat.numel() < numel:
            return None
        return flat[:numel].view(shape)

    def _get_pruned_states(
        self,
        hidden_states: torch.Tensor,
        hidden_states_before_norm: Optional[torch.Tensor],
        aux_hidden_states: Optional[AuxHiddenStates],
        logits_metadata: LogitsMetadata,
    ):
        pruned_states_before_norm: Optional[torch.Tensor] = None
        aux_pruned_states = None
        token_to_seq_idx = []

        if (
            logits_metadata.forward_mode.is_decode_or_idle()
            or logits_metadata.forward_mode.is_target_verify()
            or logits_metadata.forward_mode.is_draft_extend_v2()
        ):
            draft_extend_select_index = logits_metadata.draft_extend_select_index
            if draft_extend_select_index is not None:
                # The draft-extend graph returns LAST hidden states alongside
                # selected logits. Build selected variants for every hidden-state
                # representation; FULL capture below still uses the original
                # unpruned tensors.
                pruned_states = hidden_states[draft_extend_select_index]
                pruned_states_before_norm = (
                    hidden_states_before_norm[draft_extend_select_index]
                    if hidden_states_before_norm is not None
                    else None
                )
            else:
                pruned_states = hidden_states
                pruned_states_before_norm = hidden_states_before_norm
            if aux_hidden_states is not None:
                if draft_extend_select_index is not None:
                    aux_pruned_states = (
                        aux_hidden_states[draft_extend_select_index]
                        if isinstance(aux_hidden_states, torch.Tensor)
                        else [
                            hidden[draft_extend_select_index]
                            for hidden in aux_hidden_states
                        ]
                    )
                else:
                    aux_pruned_states = (
                        aux_hidden_states
                        if isinstance(aux_hidden_states, torch.Tensor)
                        else [hidden for hidden in aux_hidden_states]
                    )
            sample_indices = None
            input_logprob_indices = None

        elif (
            logits_metadata.forward_mode.is_extend()
            and not logits_metadata.extend_return_logprob
        ):
            # Prefill without input logprobs.
            last_index = torch.cumsum(logits_metadata.extend_seq_lens, dim=0) - 1
            pruned_states = hidden_states[last_index]
            if hidden_states_before_norm is not None:
                pruned_states_before_norm = hidden_states_before_norm[last_index]
            if aux_hidden_states is not None:
                aux_pruned_states = (
                    aux_hidden_states[last_index]
                    if isinstance(aux_hidden_states, torch.Tensor)
                    else [hidden[last_index] for hidden in aux_hidden_states]
                )
            sample_indices = None
            input_logprob_indices = None
        else:
            # Prefill with input logprobs.
            # Find 4 different indices.
            # 1. pruned_states: hidden states that we want logprobs from.
            # 2. sample_indices: Indices that have sampled tokens.
            # 3. input_logprob_indices: Indices that have input logprob tokens.
            # 4. token_to_seq_idx: map each token to its sequence index
            #
            # Example
            # -------
            # Suppose a batch (flattened by sequence):
            # [t00, t01, t02, t03, t10, t11, t12, t13, t14, t20, t21, t22, t23, t24, t25]
            # extend_seq_lens_cpu           = [4, 5, 6]
            # extend_logprob_start_lens_cpu = [0, 5, 3]
            #
            # Then, the indices are:
            # pruned_states         -> [t00, t01, t02, t03, t14, t23, t24, t25]
            # sample_indices        -> [3, 4, 7]
            # input_logprob_indices -> [0, 1, 2, 3, 5, 6, 7]
            # token_to_seq_idx      -> [0, 0, 0, 0, 1, 2, 2, 2]
            #
            # If chunk is enabled and chunk_size = 3, the chunks will be computed in a chunked manner:
            # [t00, t01, t02], [t03, t14, t23], [t24, t25]

            sample_index_pt = -1
            sample_indices = []
            input_logprob_indices_pt = 0
            input_logprob_indices = []
            pt, pruned_states_list, pruned_states_before_norm_list = 0, [], []
            is_packed_aux_hidden_states = isinstance(aux_hidden_states, torch.Tensor)
            aux_pruned_states_lists = None
            if aux_hidden_states is not None:
                aux_pruned_states_lists = (
                    []
                    if is_packed_aux_hidden_states
                    else [[] for _ in aux_hidden_states]
                )

            for idx, (extend_logprob_start_len, extend_len) in enumerate(
                zip(
                    logits_metadata.extend_logprob_start_lens_cpu,
                    logits_metadata.extend_seq_lens_cpu,
                )
            ):
                # It can happen in chunked prefill. We still need to sample 1 token,
                # But we don't want to include it in input logprob.
                if extend_len == extend_logprob_start_len:
                    start_len = extend_logprob_start_len - 1
                else:
                    start_len = extend_logprob_start_len

                # We always need at least 1 token to sample because that's required
                # by a caller.
                assert extend_len > start_len
                pruned_states_list.append(
                    hidden_states[pt + start_len : pt + extend_len]
                )
                if hidden_states_before_norm is not None:
                    pruned_states_before_norm_list.append(
                        hidden_states_before_norm[pt + start_len : pt + extend_len]
                    )
                if aux_pruned_states_lists is not None:
                    if is_packed_aux_hidden_states:
                        aux_pruned_states_lists.append(
                            aux_hidden_states[pt + start_len : pt + extend_len]
                        )
                    else:
                        for j, hidden in enumerate(aux_hidden_states):
                            aux_pruned_states_lists[j].append(
                                hidden[pt + start_len : pt + extend_len]
                            )
                # Map each token to its sequence index, for chunked computation
                # of input logprobs
                token_to_seq_idx.extend([idx] * (extend_len - start_len))
                pt += extend_len
                sample_index_pt += extend_len - start_len
                sample_indices.append(sample_index_pt)
                input_logprob_indices.extend(
                    [
                        input_logprob_indices_pt + i
                        for i in range(extend_len - extend_logprob_start_len)
                    ]
                )
                input_logprob_indices_pt += extend_len - start_len

            pruned_states = torch.cat(pruned_states_list)
            if hidden_states_before_norm is not None:
                pruned_states_before_norm = torch.cat(pruned_states_before_norm_list)
            if aux_pruned_states_lists is not None:
                aux_pruned_states = (
                    torch.cat(aux_pruned_states_lists)
                    if is_packed_aux_hidden_states
                    else [torch.cat(lst) for lst in aux_pruned_states_lists]
                )

            logits_metadata.sample_indices_cpu = sample_indices
            logits_metadata.input_logprob_indices_cpu = input_logprob_indices
            # Build the index tensors via pinned host memory + non-blocking H2D
            # so the small copy doesn't drain the stream.
            sample_indices = torch.tensor(
                sample_indices,
                dtype=torch.int64,
                pin_memory=is_pin_memory_available(),
            ).to(pruned_states.device, non_blocking=True)
            input_logprob_indices = torch.tensor(
                input_logprob_indices,
                dtype=torch.int64,
                pin_memory=is_pin_memory_available(),
            ).to(pruned_states.device, non_blocking=True)

        return (
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            input_logprob_indices,
            token_to_seq_idx,
        )

    def _get_hidden_states_to_store(
        self,
        hidden_states: torch.Tensor,
        hidden_states_before_norm: Optional[torch.Tensor],
        aux_hidden_states: Optional[AuxHiddenStates],
        pruned_states: torch.Tensor,
        pruned_states_before_norm: Optional[torch.Tensor],
        aux_pruned_states: Optional[AuxHiddenStates],
        sample_indices: Optional[torch.Tensor],
        logits_metadata: LogitsMetadata,
    ) -> Optional[torch.Tensor]:
        hidden_states_to_store: Optional[torch.Tensor] = None
        hidden_states_to_store_before_norm: Optional[torch.Tensor] = None
        if logits_metadata.capture_hidden_mode.need_capture():
            if logits_metadata.capture_hidden_mode.is_full():
                if aux_hidden_states is not None:
                    hidden_states_to_store = pack_aux_hidden_states(aux_hidden_states)
                else:
                    hidden_states_to_store = hidden_states
                hidden_states_to_store_before_norm = hidden_states_before_norm
            elif logits_metadata.capture_hidden_mode.is_last():
                # Get the last token hidden states. If sample_indices is None,
                # pruned states only contain the last tokens already.
                if aux_hidden_states is not None:
                    assert aux_pruned_states is not None
                    aux_pruned_states = pack_aux_hidden_states(aux_pruned_states)
                    hidden_states_to_store = (
                        aux_pruned_states[sample_indices]
                        if sample_indices is not None
                        else aux_pruned_states
                    )
                else:
                    hidden_states_to_store = (
                        pruned_states[sample_indices]
                        if sample_indices is not None
                        else pruned_states
                    )
                    if hidden_states_before_norm is not None:
                        hidden_states_to_store_before_norm = (
                            pruned_states_before_norm[sample_indices]
                            if sample_indices is not None
                            else pruned_states_before_norm
                        )
            else:
                assert False, "Should never reach"

        if hidden_states_to_store_before_norm is not None:
            # NOTE: when hidden_states_before_norm is provided, we always
            # prefer to return it.
            hidden_states_to_store = hidden_states_to_store_before_norm

        return hidden_states_to_store

    def _get_last_hidden_states_to_store(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: Optional[AuxHiddenStates],
        logits_metadata: LogitsMetadata,
    ) -> Optional[torch.Tensor]:
        if (
            self.keep_last_hidden_states
            and aux_hidden_states is not None
            and logits_metadata.capture_hidden_mode.is_full()
        ):
            return hidden_states
        return None

    def _check_aux_hidden_states(
        self,
        aux_hidden_states: Optional[AuxHiddenStates],
        hidden_states: torch.Tensor,
        logits_metadata: LogitsMetadata,
    ) -> None:
        """Fail at the first forward if the model captured fewer layers than asked.

        Most models cannot capture their last layer: the hooks capture a layer's
        output as the next layer's input, and nothing follows the last one.
        """
        if (
            self._aux_hidden_states_checked
            or logits_metadata.forward_mode.is_idle()
            or hidden_states.shape[0] == 0
        ):
            return
        expected = self.expected_aux_hidden_states
        if aux_hidden_states is None:
            captured = 0
        elif isinstance(aux_hidden_states, torch.Tensor):
            captured = aux_hidden_states.shape[-1] / hidden_states.shape[-1]
        else:
            captured = len(aux_hidden_states)
        if captured != expected:
            raise ValueError(
                f"The model captured {captured:g} aux hidden states, but "
                f"--return-aux-hidden-state-layer-ids names {expected} layers. A "
                "layer this model cannot capture, usually its last layer, is the "
                "likely cause."
            )
        self._aux_hidden_states_checked = True

    def _get_lm_head_vp_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        *,
        embedding_bias: Optional[torch.Tensor] = None,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        group = self._lm_head_vp_group
        local_rows = hidden_states.shape[0]
        if not self._lm_head_vp_spans_replicas:
            # Every rank of the group holds the same rows.
            if local_rows == 0:
                return hidden_states.new_empty(
                    (0, self.vocab_size), dtype=torch.float32
                )
            local_logits = self._compute_lm_head(hidden_states, lm_head, embedding_bias)
            apply_logit_scale(local_logits, self.logit_scale)
            gather = vocab_gather_for(
                group, local_width=local_logits.shape[1], dtype=local_logits.dtype
            )
            return self._finish_logits(
                gather(local_logits), logits_metadata, use_logits_buffer
            )

        note_dp_exchange_in_prefill_graph()
        max_rows = self._lm_head_vp_max_rows(local_rows, logits_metadata)
        if max_rows == 0:
            return hidden_states.new_empty((0, self.vocab_size), dtype=torch.float32)
        if logits_metadata.forward_mode.is_idle() and get_is_extend_in_batch():
            # The dummy extend has no logits to return, but must join the exchange.
            hidden_states = hidden_states[:0]
            local_rows = 0
        elif local_rows > max_rows:
            hidden_states = hidden_states[:max_rows]
            local_rows = max_rows
        padded = hidden_states
        if local_rows < max_rows:
            padded = hidden_states.new_zeros((max_rows, hidden_states.shape[1]))
            padded[:local_rows].copy_(hidden_states)
        local_logits = self._compute_lm_head(
            hidden_all_gather(group, padded, slot_rows=self._lm_head_vp_slot_rows),
            lm_head,
            embedding_bias,
        )
        apply_logit_scale(local_logits, self.logit_scale)
        out = logits_metadata.next_token_logits_buffer if use_logits_buffer else None
        if out is not None and tuple(out.shape) != (local_rows, self.vocab_size):
            out = None
        return self._mask_invalid_vocab_columns(
            row_all_to_all(
                group,
                local_logits,
                local_rows=local_rows,
                vocab_size=self.vocab_size,
                softcap=self.final_logit_softcapping,
                out=out,
            )
        )

    def _lm_head_vp_max_rows(
        self, local_rows: int, logits_metadata: LogitsMetadata
    ) -> int:
        """The most rows any replica of this rank's LM-head group holds this step."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        group = self._lm_head_vp_group
        if get_is_capture_mode() or (
            group.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        ):
            # require_mlp_tp_gather gives every replica the same captured bucket.
            return local_rows
        counts = logits_metadata.global_num_tokens_for_logprob_cpu
        if counts is None:
            # Eager forwards without scheduler counts still need a common shape.
            if logits_metadata.forward_mode.is_idle() and get_is_extend_in_batch():
                local_rows = 0
            rows = torch.tensor(local_rows, dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                rows,
                op=torch.distributed.ReduceOp.MAX,
                group=group.cpu_group,
            )
            return int(rows.item())
        parallel = get_parallel()
        replicas_per_group = group.world_size // (
            parallel.attn_tp_size * parallel.attn_cp_size
        )
        first = parallel.attn_dp_rank // replicas_per_group * replicas_per_group
        return lm_head_vp_max_rows_for_group(
            local_rows=local_rows,
            counts=counts,
            first_replica=first,
            replicas_per_group=replicas_per_group,
            attn_tp_size=parallel.attn_tp_size,
            is_extend_in_batch=get_is_extend_in_batch(),
        )

    @property
    def valid_vocab_limit(self) -> int:
        return (
            self.vocab_size if self.valid_vocab_size is None else self.valid_vocab_size
        )

    def _shard_valid_width(self, start: int, shard_width: int) -> int:
        return max(0, min(shard_width, self.valid_vocab_limit - start))

    def _deferred_vocab_layout(self, logits: torch.Tensor) -> LogitsLayout:
        group = get_parallel().tp_group
        shard_width = logits.shape[-1]
        start = group.rank_in_group * shard_width
        return LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(
                start=start,
                valid=self._shard_valid_width(start, shard_width),
                vocab_size=self.vocab_size,
            ),
            softcap=self.final_logit_softcapping,
            valid_vocab_size=self.valid_vocab_size,
        )

    def _mask_invalid_vocab_columns(self, logits: torch.Tensor) -> torch.Tensor:
        if (
            self.valid_vocab_size is not None
            and self.valid_vocab_size < logits.shape[-1]
        ):
            logits[..., self.valid_vocab_size :] = float("-inf")
        return logits

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        embedding_bias: Optional[torch.Tensor] = None,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        """Get logits from hidden_states."""
        if self._is_lm_head_vp(lm_head):
            return self._get_lm_head_vp_logits(
                hidden_states,
                lm_head,
                logits_metadata,
                embedding_bias=embedding_bias,
                use_logits_buffer=use_logits_buffer,
            )
        _trace_e2e_logits(
            "get_logits_enter",
            hidden_shape=tuple(hidden_states.shape),
            dp_gather=self.do_tensor_parallel_all_gather_dp_attn,
            tp_gather=self.do_tensor_parallel_all_gather,
        )
        hidden_states, local_hidden_states = self._gather_dp_attn_hidden_states(
            hidden_states, logits_metadata
        )
        _trace_e2e_logits(
            "dp_hidden_gather_returned",
            global_shape=tuple(hidden_states.shape),
            local_shape=tuple(local_hidden_states.shape),
        )

        if envs.SGLANG_TRACE_LOGITS_E2E_SYNC.get():
            _trace_e2e_logits("pre_lm_head_sync_enter")
            torch.cuda.synchronize()
            _trace_e2e_logits("pre_lm_head_sync_returned")

        _trace_e2e_logits("lm_head_enter", hidden_shape=tuple(hidden_states.shape))
        lora_batch_layout = (
            LoRABatchLayout.TP_GLOBAL
            if self.do_tensor_parallel_all_gather_dp_attn
            else LoRABatchLayout.DP_LOCAL
        )
        logits_buffer = (
            logits_metadata.next_token_logits_buffer
            if use_logits_buffer and not self.do_tensor_parallel_all_gather
            else None
        )
        keeps_lm_head_dtype = (
            logits_metadata.logits_in_lm_head_dtype
            # Softcapping writes fp32; the tensor-parallel gather is not supported.
            and not self.final_logit_softcapping
            and not self.do_tensor_parallel_all_gather
        )
        logits = None
        if (
            self.verify_lm_head is not None
            and embedding_bias is None
            and logits_metadata.forward_mode.is_target_verify()
        ):
            logits = self.verify_lm_head(hidden_states)
        if logits is None:
            if keeps_lm_head_dtype:
                logits_buffer = self._borrow_logits_buffer_storage(
                    hidden_states=hidden_states, lm_head=lm_head, backing=logits_buffer
                )
            with get_forward().scoped(lora_batch_layout=lora_batch_layout):
                logits = self._compute_lm_head(
                    hidden_states, lm_head, embedding_bias, out=logits_buffer
                )
        _trace_e2e_logits("lm_head_returned", logits_shape=tuple(logits.shape))
        if envs.SGLANG_TRACE_LOGITS_E2E_SYNC.get():
            _trace_e2e_logits("post_lm_head_sync_enter")
            torch.cuda.synchronize()
            _trace_e2e_logits("post_lm_head_sync_returned")

        apply_logit_scale(logits, self.logit_scale)

        if self._can_gather_softcap_fused(
            logits, local_hidden_states, lm_head, logits_metadata
        ):
            if (
                self.defer_verify_gather
                and logits_metadata.forward_mode.is_target_verify()
            ):
                return logits
            return self._gather_softcap_fused(
                logits, logits_metadata, use_logits_buffer
            )
        if (
            self.defer_verify_gather
            and logits_metadata.forward_mode.is_target_verify()
            and self._can_defer_plain_gather(
                logits, local_hidden_states, lm_head, logits_metadata
            )
        ):
            return logits

        used_tp_lm_head_all_to_all = False
        if self.do_tensor_parallel_all_gather:
            _trace_e2e_logits(
                "tp_logits_gather_enter", logits_shape=tuple(logits.shape)
            )
            if self.use_attn_tp_group:
                logits = self._gather_attn_tp_logits(logits)
            elif self._can_use_tp_lm_head_all_to_all(
                logits, local_hidden_states, lm_head, logits_metadata
            ):
                logits = self._tp_lm_head_all_to_all(logits)
                used_tp_lm_head_all_to_all = True
            else:
                logits = self._logits_gatherer(logits)
            _trace_e2e_logits(
                "tp_logits_gather_returned", logits_shape=tuple(logits.shape)
            )

        if not used_tp_lm_head_all_to_all:
            _trace_e2e_logits(
                "dp_logits_scatter_enter", logits_shape=tuple(logits.shape)
            )
            logits = self._scatter_dp_attn_logits(
                logits, local_hidden_states, logits_metadata
            )
            _trace_e2e_logits(
                "dp_logits_scatter_returned", logits_shape=tuple(logits.shape)
            )

        if keeps_lm_head_dtype:
            return self._mask_invalid_vocab_columns(logits[:, : self.vocab_size])
        return self._finish_logits(logits, logits_metadata, use_logits_buffer)

    def _finish_logits(
        self,
        logits: torch.Tensor,
        logits_metadata: LogitsMetadata,
        use_logits_buffer: bool,
    ) -> torch.Tensor:
        """Crop, cast to FP32 and softcap full-vocab logits."""
        fuse_cast_softcap = (
            self.final_logit_softcapping
            and logits.is_cuda
            and logits.dtype in (torch.float16, torch.bfloat16)
        )
        logits = self._copy_logits_to_buffer(
            logits,
            logits_metadata,
            use_buffer=use_logits_buffer,
            softcap=self.final_logit_softcapping if fuse_cast_softcap else None,
        )

        if self.final_logit_softcapping and not fuse_cast_softcap:
            if not (_is_npu or _is_cpu):
                fused_softcap(logits, self.final_logit_softcapping)
            else:
                logits = self.final_logit_softcapping * torch.tanh(
                    logits / self.final_logit_softcapping
                )

        return self._mask_invalid_vocab_columns(logits)

    def _can_gather_softcap_fused(
        self,
        logits: torch.Tensor,
        local_hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> bool:
        softcap = bool(self.final_logit_softcapping)
        plain_fused = (
            self.fuse_plain_gather_cast
            and not self.defer_verify_gather
            and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )
        return (
            self.do_tensor_parallel_all_gather
            and not self.use_attn_tp_group
            and not self.do_tensor_parallel_all_gather_dp_attn
            and (softcap or plain_fused)
            and logits.is_cuda
            and not (_is_npu or _is_cpu)
            and (logits.dtype == torch.float32 or plain_fused)
            and logits.dim() == 2
            and logits.is_contiguous()
            and not self._can_use_tp_lm_head_all_to_all(
                logits, local_hidden_states, lm_head, logits_metadata
            )
        )

    def _can_defer_plain_gather(
        self,
        logits: torch.Tensor,
        local_hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> bool:
        return (
            self.defer_plain_gather
            and not self.final_logit_softcapping
            and self.do_tensor_parallel_all_gather
            and not self.use_attn_tp_group
            and not self.do_tensor_parallel_all_gather_dp_attn
            and logits.is_cuda
            and not (_is_npu or _is_cpu)
            and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and logits.dim() == 2
            and logits.is_contiguous()
            and not self._can_use_tp_lm_head_all_to_all(
                logits, local_hidden_states, lm_head, logits_metadata
            )
        )

    def is_deferred_shard(self, logits: torch.Tensor) -> bool:
        return self.defer_verify_gather and logits.shape[-1] < self.vocab_size

    def finish_deferred_gather(
        self, logits: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The TP all-gather a deferred target verify left to the caller. ``out`` (FP32 [rows, vocab]) is
        where the whole-vocab logits go when it fits: storage the caller already holds, such as the graph's
        logits buffer, which a deferred verify leaves unwritten. The one-shot gather allocates a rows x vocab
        tensor plus a rank-major staging of the same size, neither of which the KV pool sizing counts."""
        if self.final_logit_softcapping:
            return self._gather_softcap_fused(logits, None, use_buffer=False)
        if out is not None and self._fits_gather_out(logits, out):
            return self._mask_invalid_vocab_columns(
                self._gather_shards_into(logits, out)
            )
        # The undeferred gather; its symmetric buffer is sized by the first eager
        # full-width call (the prefill logits).
        return self._mask_invalid_vocab_columns(
            self._logits_gatherer(logits)[:, : self.vocab_size].float()
        )

    def materialize_deferred_logits(
        self,
        logits_output: LogitsProcessorOutput,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert logits_output.next_token_logits is not None
        full = self.finish_deferred_gather(logits_output.next_token_logits, out)
        logits_output.replace_next_token_logits(full)
        return full

    def _fits_gather_out(self, logits: torch.Tensor, out: torch.Tensor) -> bool:
        width = min(
            self.vocab_size, get_parallel().tp_group.world_size * logits.shape[-1]
        )
        return (
            out.dtype == torch.float32
            and out.device == logits.device
            and out.dim() == 2
            and out.stride(-1) == 1
            and tuple(out.shape) == (logits.shape[0], width)
        )

    def _gather_shards_into(
        self, logits: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """All-gather the vocab shards ``logits`` [rows, shard_width] into ``out`` [rows, vocab], a chunk of
        rows at a time through one rank-major staging, so the staging is chunk-sized, not rows x vocab."""
        group = get_parallel().tp_group
        rows, shard_width = logits.shape
        chunk = max(1, min(rows, _DEFERRED_GATHER_CHUNK_ROWS))
        staging = torch.empty(
            group.world_size * chunk * shard_width,
            dtype=logits.dtype,
            device=logits.device,
        )
        for start in range(0, rows, chunk):
            part = logits[start : start + chunk]
            gathered = staging[: group.world_size * part.numel()].view(
                group.world_size, *part.shape
            )
            group.all_gather_into_tensor(gathered.view(-1, shard_width), part)
            gathered_softcap_logits(gathered, None, out[start : start + part.shape[0]])
        return out

    def deferred_argmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Full-logits ``argmax`` from a target-verify vocab shard; ties resolve to
        the lowest vocab index, as ``torch.argmax`` over the gathered row does."""
        group = get_parallel().tp_group
        num_tokens = logits.shape[0]
        local = self.deferred_local_argmax(logits)
        if self.use_row_gather and num_tokens % 2 == 0 and local.is_contiguous():
            gathered = (
                row_gather(group)
                .gather_stacked(local.view(-1, 4))
                .view(group.world_size, num_tokens, 2)
            )
        else:
            gathered = torch.empty(
                (group.world_size, num_tokens, 2),
                dtype=local.dtype,
                device=local.device,
            )
            group.all_gather_into_tensor(gathered.view(-1, 2), local)
        if is_hip():
            return merge_row_argmax_shards(gathered)
        best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
        return gathered[..., 1].gather(0, best_rank).squeeze(0).long()

    def deferred_local_argmax(self, logits: torch.Tensor) -> torch.Tensor:
        """This rank's row maxima of a target-verify vocab shard: fp32 [num_tokens, 2]
        (the (softcapped) max, its global vocab index)."""
        group = get_parallel().tp_group
        shard_width = logits.shape[1]
        col_offset = group.rank_in_group * shard_width
        valid_width = self._shard_valid_width(col_offset, shard_width)
        return softcap_row_argmax(
            logits, self.final_logit_softcapping, valid_width, col_offset
        )

    def _gather_softcap_fused(
        self,
        logits: torch.Tensor,
        logits_metadata: Optional[LogitsMetadata],
        use_buffer: bool,
    ) -> torch.Tensor:
        group = get_parallel().tp_group
        num_tokens, shard_width = logits.shape
        gathered = torch.empty(
            (group.world_size, num_tokens, shard_width),
            dtype=logits.dtype,
            device=logits.device,
        )
        group.all_gather_into_tensor(gathered.view(-1, shard_width), logits)
        width = min(self.vocab_size, group.world_size * shard_width)
        output = logits_metadata.next_token_logits_buffer if use_buffer else None
        if output is None or tuple(output.shape) != (num_tokens, width):
            output = torch.empty(
                (num_tokens, width), dtype=torch.float32, device=logits.device
            )
        assert output.dtype == torch.float32
        return self._mask_invalid_vocab_columns(
            gathered_softcap_logits(
                gathered, self.final_logit_softcapping or None, output
            )
        )

    def lm_head_scratch_bytes(
        self, hidden_states: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> Tuple[int, int]:
        """(per call, per row) bytes ``_compute_lm_head`` allocates beside its
        logits on the path it takes for these hidden states. A subclass that
        overrides ``_compute_lm_head`` with other copies overrides this too."""
        quant_method = getattr(lm_head, "quant_method", None)
        if (
            (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
            or should_apply_lm_head_quant_method(lm_head, quant_method)
            or not hasattr(lm_head, "weight")
        ):
            return 0, 0
        weight = lm_head.weight
        # The batch-invariant aten::mm.dtype override copies the transposed weight
        # (_mm_dtype_compat). Reserve it too for an override of _compute_lm_head
        # that does not report its own copies.
        mm_dtype_copy = weight.nbytes if is_batch_invariant_mode_enabled() else 0
        if type(self)._compute_lm_head is not LogitsProcessor._compute_lm_head:
            return mm_dtype_copy, 0
        if _lm_head_uses_mm_out_dtype(hidden_states, weight) and (
            self.use_fp32_lm_head or self.use_fp32_lm_head_output
        ):
            return mm_dtype_copy, 0
        if self.use_fp32_lm_head:
            cast_dtype = torch.float32
        elif self.rl_on_policy_target is not None:
            cast_dtype = torch.bfloat16
        else:
            return 0, 0
        # An explicit cast copies the weight and each hidden row.
        return (
            0 if weight.dtype == cast_dtype else weight.numel() * cast_dtype.itemsize,
            (
                0
                if hidden_states.dtype == cast_dtype
                else hidden_states.shape[-1] * cast_dtype.itemsize
            ),
        )

    def _get_argmax_partials(
        self, hidden_states: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> Optional[torch.Tensor]:
        """All-reduced draft_topk1_shard_partials of this rank's LM-head shard.

        None when the exchange does not apply; the caller then gathers logits.
        Every check is rank-invariant (group state, config, tensor metadata).
        """
        group = get_parallel().tp_group
        num_rows = hidden_states.shape[0]
        if num_rows == 0:
            return None
        if not _is_plain_vocab_parallel_head(lm_head, tp_size=group.world_size):
            self._log_argmax_exchange_once(
                group=group,
                outcome="falls back to the logits gather: the LM head is not a "
                "plain vocab-parallel shard",
            )
            return None
        local_width = lm_head.num_embeddings_per_partition
        assert (
            lm_head.shard_indices.padded_org_vocab_start_index
            == group.rank_in_group * local_width
        ), "LM-head shard is not at its rank's slot of the gathered logits"
        shape = (
            num_rows,
            draft_topk1_shard_partials_width(
                local_width=local_width, tp_size=group.world_size
            ),
        )
        key = (group.unique_name, *shape)
        partials = None
        if key not in self._argmax_exchange_methods:
            partials = torch.empty(
                shape, dtype=torch.float32, device=hidden_states.device
            )
            method = group.device_all_reduce_method(partials)
            self._argmax_exchange_methods[key] = method
            self._log_argmax_exchange_once(
                group=group,
                outcome=(
                    f"engaged: {method} all-reduce of fp32 partials"
                    if method is not None
                    else "falls back to the logits gather: the TP all-reduce of "
                    "fp32 partials would run on NCCL"
                ),
                shape=shape,
            )
        # An NCCL all-reduce costs more than the gather it would replace.
        if self._argmax_exchange_methods[key] is None:
            return None
        if partials is None:
            partials = torch.empty(
                shape, dtype=torch.float32, device=hidden_states.device
            )

        with get_forward().scoped(lora_batch_layout=LoRABatchLayout.DP_LOCAL):
            logits = self._compute_lm_head(hidden_states, lm_head)
        if self.logit_scale is not None:
            logits.mul_(self.logit_scale)
        assert logits.shape == (num_rows, local_width), logits.shape
        if _NEXTN_DRAFT_HOP:
            from sglang.srt.speculative import nextn_draft_hop

            if nextn_draft_hop.try_park(logits):
                return nextn_draft_hop.DEFERRED
        draft_topk1_shard_partials(
            logits,
            tp_rank=group.rank_in_group,
            tp_size=group.world_size,
            vocab_size=self.vocab_size,
            out=partials,
        )
        return group.all_reduce(partials)

    def _get_argmax_partials_dp(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> Optional[torch.Tensor]:
        """This rank's rows of the all-reduced draft_topk1_shard_partials, with the
        replicated head run vocab-parallel over the TP group (the attention-DP ranks).

        None (the replicated head runs, logged once per rank and reason) unless every
        rank holds the same number of rows. Every check is rank-invariant (group
        state, config, DP-global counts).
        (SGLANG_OPT_SPEC_DRAFT_TP_LM_HEAD).
        """
        group = get_parallel().tp_group
        tp_size, tp_rank = group.world_size, group.rank_in_group
        num_rows = hidden_states.shape[0]
        reason = _dp_rows_unequal_reason(
            logits_metadata, num_rows=num_rows, tp_size=tp_size
        )
        if reason is not None:
            self._log_argmax_exchange_once(
                group=group,
                outcome=f"keeps the replicated LM head: {reason}",
                all_ranks=True,
            )
            return None
        if world_dp_gather_enabled() or not _is_replicated_plain_head(
            lm_head, tp_size=tp_size
        ):
            self._log_argmax_exchange_once(
                group=group,
                outcome="keeps the replicated LM head: it is not a plain "
                "full-vocab weight, or DP gathers span the world group",
                all_ranks=True,
            )
            return None
        assert tp_rank == get_parallel().attn_dp_rank, (tp_rank, "attn_dp_rank")
        local_width = lm_head.weight.shape[0] // tp_size
        shape = (
            tp_size * num_rows,
            draft_topk1_shard_partials_width(local_width=local_width, tp_size=tp_size),
        )
        partials = torch.empty(shape, dtype=torch.float32, device=hidden_states.device)
        key = (group.unique_name, *shape)
        if key not in self._argmax_exchange_methods:
            method = group.device_all_reduce_method(partials)
            self._argmax_exchange_methods[key] = method
            self._log_argmax_exchange_once(
                group=group,
                outcome="engaged on the DP-attention ranks, replicated LM head "
                f"sharded {tp_size} ways: {method or 'nccl'} all-reduce of fp32 "
                "partials",
                shape=shape,
                # One line per rank: the startup gate checks every DP rank.
                all_ranks=True,
            )

        # Rank-major rows: rank r's rows land at [r * num_rows, (r + 1) * num_rows).
        gathered = torch.empty(
            (tp_size * num_rows, hidden_states.shape[1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        group.all_gather_into_tensor(gathered, hidden_states.contiguous())
        shard = lm_head.weight[tp_rank * local_width : (tp_rank + 1) * local_width]
        # The plain branch of _compute_lm_head, on this rank's vocab rows.
        logits = torch.matmul(gathered.to(shard.dtype), shard.T)
        if self.logit_scale is not None:
            logits.mul_(self.logit_scale)
        draft_topk1_shard_partials(
            logits,
            tp_rank=tp_rank,
            tp_size=tp_size,
            vocab_size=self.vocab_size,
            out=partials,
        )
        partials = group.all_reduce(partials)
        return partials[tp_rank * num_rows : (tp_rank + 1) * num_rows]

    def _log_argmax_exchange_once(
        self,
        *,
        group,
        outcome: str,
        shape: Optional[Tuple[int, int]] = None,
        all_ranks: bool = False,
    ) -> None:
        if outcome in self._argmax_exchange_logged:
            return
        self._argmax_exchange_logged.add(outcome)
        if all_ranks or group.rank_in_group == 0:
            logger.info(
                "Draft argmax exchange (vocab %d, TP %d%s%s) %s.",
                self.vocab_size,
                group.world_size,
                f", first partials {list(shape)}" if shape is not None else "",
                f", rank {group.rank_in_group}" if all_ranks else "",
                outcome,
            )

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        quant_method = getattr(lm_head, "quant_method", None)
        if hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"):
            # This is a LoRA-wrapped module, use its forward method
            logits = lm_head(hidden_states)
        elif should_apply_lm_head_quant_method(lm_head, quant_method):
            logits = quant_method.apply(lm_head, hidden_states, embedding_bias)
        elif hasattr(lm_head, "weight"):
            # Normal linear layer
            if out is not None and out.shape != (
                hidden_states.shape[0],
                lm_head.weight.shape[0],
            ):
                out = None
            use_mm_out_dtype = _lm_head_uses_mm_out_dtype(hidden_states, lm_head.weight)
            # A shared FP32 buffer must not change the lm_head's output precision.
            # Keep the same rounding as the unbuffered path unless FP32 is enabled.
            if use_mm_out_dtype and (
                self.use_fp32_lm_head or self.use_fp32_lm_head_output
            ):
                from sglang.srt.layers.quantization.unquant import (
                    sm12x_fp32_lm_head,
                    sm12x_fp32_lm_head_applies,
                )

                if sm12x_fp32_lm_head_applies(hidden_states, lm_head.weight, out):
                    logits = sm12x_fp32_lm_head(hidden_states, lm_head.weight, out)
                elif out is None and _gfx1250_lmhead_applies(
                    hidden_states, lm_head.weight
                ):
                    # gfx1250: hipBLASLt's FP32-output pick is slow at decode
                    # widths; split-K Triton head instead.
                    from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import (
                        lmhead_fp32,
                    )

                    logits = lmhead_fp32(hidden_states, lm_head.weight)
                else:
                    logits = torch.mm(
                        hidden_states,
                        lm_head.weight.T,
                        out_dtype=torch.float32,
                        out=out,
                    )
            elif self.use_fp32_lm_head:
                logits = torch.matmul(
                    hidden_states.to(torch.float32),
                    lm_head.weight.to(torch.float32).T,
                )
            elif use_intel_amx_backend(lm_head):
                logits = torch.ops.sgl_kernel.weight_packed_linear(
                    hidden_states.to(lm_head.weight.dtype),
                    lm_head.weight,
                    None,  # bias
                    True,  # is_vnni
                )
            elif self.rl_on_policy_target is not None:
                # Due to tie-weight, we may not be able to change lm_head's weight dtype
                logits = torch.matmul(
                    hidden_states.bfloat16(), lm_head.weight.T.bfloat16()
                )
            elif _aiter_lm_head_ok(hidden_states, lm_head.weight):
                logits = tgemm.mm(hidden_states, lm_head.weight)
            else:
                lhs = hidden_states.to(lm_head.weight.dtype)
                if out is not None and out.dtype == lm_head.weight.dtype:
                    logits = torch.matmul(lhs, lm_head.weight.T, out=out)
                else:
                    logits = torch.matmul(lhs, lm_head.weight.T)
        else:
            # GGUF models
            # TODO: use weight_packed_linear for GGUF models
            if self.use_fp32_lm_head:
                with torch.cuda.amp.autocast(enabled=False):
                    logits = lm_head.quant_method.apply(
                        lm_head, hidden_states.to(torch.float32), embedding_bias
                    )
            else:
                logits = lm_head.quant_method.apply(
                    lm_head, hidden_states, embedding_bias
                )
        return logits

    def _gather_dp_attn_hidden_states(
        self, hidden_states: torch.Tensor, logits_metadata: LogitsMetadata
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.do_tensor_parallel_all_gather_dp_attn:
            _trace_e2e_logits(
                "dp_metadata_enter",
                local_shape=tuple(hidden_states.shape),
                global_counts_cpu=logits_metadata.global_num_tokens_for_logprob_cpu,
            )
            logits_metadata.compute_dp_attention_metadata()
            _trace_e2e_logits(
                "dp_metadata_returned",
                buffer_shape=tuple(logits_metadata.gathered_buffer.shape),
                local_start=logits_metadata.dp_local_start_pos,
                local_tokens=logits_metadata.dp_local_num_tokens,
            )
            local_hidden_states = hidden_states
            hidden_states = logits_metadata.gathered_buffer
            _trace_e2e_logits(
                "dp_hidden_gather_enter",
                global_shape=tuple(hidden_states.shape),
                local_shape=tuple(local_hidden_states.shape),
            )
            dp_gather_replicate(hidden_states, local_hidden_states, logits_metadata)
            _trace_e2e_logits("dp_hidden_gather_collective_returned")
            return hidden_states, local_hidden_states
        return hidden_states, hidden_states

    def _gather_attn_tp_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.vocab_size % self.attn_tp_size == 0:
            global_logits = torch.empty(
                (
                    self.attn_tp_size,
                    logits.shape[0],
                    self.vocab_size // self.attn_tp_size,
                ),
                device=logits.device,
                dtype=logits.dtype,
            )
            attn_tp_all_gather_into_tensor(global_logits, logits)
            global_logits = global_logits.permute(1, 0, 2)
            if not self._casts_gathered_shards(global_logits):
                global_logits = global_logits.reshape(logits.shape[0], self.vocab_size)
        else:
            global_logits = torch.empty(
                (self.vocab_size, logits.shape[0]),
                device=logits.device,
                dtype=logits.dtype,
            )
            global_logits = global_logits.T
            attn_tp_all_gather(
                list(global_logits.tensor_split(self.attn_tp_size, dim=-1)),
                logits,
            )
        return global_logits

    def _casts_gathered_shards(self, logits: torch.Tensor) -> bool:
        """Whether _copy_logits_to_buffer lays the gathered [rows, attn_tp, shard]
        logits out as [rows, vocab] in its float32 cast, saving a copy."""
        return (
            not _is_npu
            and logits.is_cuda
            and logits.dtype in (torch.float16, torch.bfloat16)
            and not self.final_logit_softcapping
            and not self.do_tensor_parallel_all_gather_dp_attn
        )

    def _can_use_tp_lm_head_all_to_all(
        self,
        logits: torch.Tensor,
        local_hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> bool:
        if not self.use_tp_lm_head_all_to_all:
            return False

        tp_size = get_parallel().tp_size
        base_lm_head = getattr(lm_head, "base_layer", lm_head)
        if getattr(base_lm_head, "tp_size", None) != tp_size:
            # Tied embeddings may be replicated across DP ranks (tp_size=1),
            # even though the logits processor runs in a larger global TP
            # group. Such logits are full-vocabulary rather than TP shards and
            # therefore do not satisfy the all-to-all layout contract.
            return False

        # Every participant must make the same collective choice. Decode CUDA
        # graphs omit CPU counts and fill every GPU count with the same padded
        # bucket size. Eager batches carry the same global CPU count list on
        # every rank, so they are also safe when all entries are equal.
        global_counts_cpu = logits_metadata.global_num_tokens_for_logprob_cpu
        is_equal_padded_graph_layout = global_counts_cpu is None and (
            logits_metadata.global_num_tokens_for_logprob_gpu is not None
        )
        is_equal_eager_layout = (
            global_counts_cpu is not None
            and len(global_counts_cpu) == tp_size
            and len(global_counts_cpu) > 0
            and all(count == global_counts_cpu[0] for count in global_counts_cpu)
        )
        if not (is_equal_padded_graph_layout or is_equal_eager_layout):
            return False

        local_rows = local_hidden_states.shape[0]
        return local_rows > 0 and logits.shape[0] == local_rows * tp_size

    def _tp_lm_head_all_to_all(self, logits: torch.Tensor) -> torch.Tensor:
        """Exchange only the row block owned by each destination DP rank."""
        logits = logits.contiguous()
        all_to_all_output = torch.empty_like(logits)
        get_parallel().tp_group.all_to_all_single(
            all_to_all_output.view(-1), logits.view(-1)
        )
        return _reassemble_tp_lm_head_all_to_all_output(all_to_all_output)

    def _scatter_dp_attn_logits(
        self,
        logits: torch.Tensor,
        local_hidden_states: torch.Tensor,
        logits_metadata: LogitsMetadata,
    ) -> torch.Tensor:
        if self.do_tensor_parallel_all_gather_dp_attn:
            global_logits = logits
            logits = torch.empty(
                (local_hidden_states.shape[0], global_logits.shape[1]),
                device=global_logits.device,
                dtype=global_logits.dtype,
            )
            dp_scatter(logits, global_logits, logits_metadata)
        return logits

    def _copy_logits_to_buffer(
        self,
        logits: torch.Tensor,
        logits_metadata: LogitsMetadata,
        use_buffer: bool = True,
        softcap: Optional[float] = None,
    ) -> torch.Tensor:
        logits_buffer = logits_metadata.next_token_logits_buffer if use_buffer else None
        if logits is logits_buffer and softcap is None:
            return logits
        if logits.dim() == 3:
            assert softcap is None, "3D gathered shards do not support softcap here"
            rows = logits.shape[0]
            if logits_buffer is not None and tuple(logits_buffer.shape) != (
                rows,
                self.vocab_size,
            ):
                logits_buffer = None
            if logits_buffer is not None:
                assert logits_buffer.dtype == torch.float
            return gathered_shards_to_float32(
                logits, out=logits_buffer, vocab_size=self.vocab_size
            )
        if logits.shape[-1] > self.vocab_size:
            logits = logits[:, : self.vocab_size]
        if softcap is not None:
            if logits_buffer is None or tuple(logits_buffer.shape) != tuple(
                logits.shape
            ):
                logits_buffer = torch.empty_like(logits, dtype=torch.float32)
            assert logits_buffer.dtype == torch.float
            return softcap_to_float32_logits(logits, softcap, logits_buffer)
        # The shared logits buffer is keyed by vocab width and rows; skip it
        # when this batch has a different logits shape than the graph buffer.
        if logits_buffer is not None and tuple(logits_buffer.shape) == tuple(
            logits.shape
        ):
            assert logits_buffer.dtype == torch.float
            if logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16):
                # Measured on GB300: torch's dtype-casting copy_ is ~2.8x slower.
                return cast_to_float32_logits(logits, logits_buffer)
            logits_buffer.copy_(logits)
            logits = logits_buffer
        else:
            logits = logits.float()
        return logits

    def _get_dllm_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
    ) -> LogitsProcessorOutput:
        assert self.return_full_logits
        full_logits = self._get_logits(hidden_states, lm_head, logits_metadata)
        return LogitsProcessorOutput(
            full_logits=full_logits,
            next_token_logits=None,
        )

    def compute_logprobs_for_multi_item_scoring(
        self,
        input_ids,
        hidden_states,
        lm_head: VocabParallelEmbedding,
        logits_metadata: Union[LogitsMetadata, ForwardBatch],
        multi_item_delimiter_indices: List[torch.Tensor],
    ):
        """
        Compute logprobs for multi-item scoring using pre-computed delimiter indices.

        Sequence format: Query<delimiter>Item1<delimiter>Item2<delimiter>...
        Scoring positions: Extracts logprobs at positions before each <delimiter>

        Args:
            input_ids: Input token IDs. Shape: [total_sequence_length].
            hidden_states: Hidden states from the model. Shape: [sequence_length, hidden_dim].
            lm_head: Language model head for computing logits.
            logits_metadata: Metadata containing batch info and logprob specs.
            multi_item_delimiter_indices: Pre-computed delimiter positions per request (CPU tensors).
        """
        # Compute positions just before each delimiter.
        # Build offset-adjusted indices on CPU, then do a single CPU→GPU transfer.
        device = input_ids.device
        all_tensors = []
        if logits_metadata.extend_seq_lens_cpu is not None:
            offset = 0
            for req_seq_len, indices_tensor in zip(
                logits_metadata.extend_seq_lens_cpu, multi_item_delimiter_indices
            ):
                if len(indices_tensor) > 0:
                    # Note: if the first delimiter is at position 0 (empty query),
                    # indices - 1 wraps to -1. This is harmless — the first
                    # delimiter entry is always discarded by
                    # _process_multi_item_scoring_results.
                    all_tensors.append(indices_tensor + (offset - 1))
                offset += req_seq_len
        else:
            all_tensors.append(multi_item_delimiter_indices[0] - 1)
        multi_item_indices = torch.cat(all_tensors).to(device, non_blocking=True)

        # Extract hidden states at delimiter positions for multi-item scoring
        sliced_hidden = hidden_states[multi_item_indices]

        sliced_logits = self._get_logits(sliced_hidden, lm_head, logits_metadata)
        sliced_logprobs = torch.nn.functional.log_softmax(sliced_logits, dim=-1)

        # Initialize return values
        input_token_ids_logprobs_val = []
        input_token_ids_logprobs_idx = []
        input_top_logprobs_val = None
        input_top_logprobs_idx = None

        # Recalculate extend_logprob_pruned_lens_cpu to match delimiter counts per request
        if (
            logits_metadata.token_ids_logprobs
            or logits_metadata.extend_return_top_logprob
        ):
            logits_metadata.extend_logprob_pruned_lens_cpu = [
                len(t) for t in multi_item_delimiter_indices
            ]

        # Get the logprobs of specified token ids
        if logits_metadata.extend_token_ids_logprob:
            (
                input_token_ids_logprobs_val,
                input_token_ids_logprobs_idx,
            ) = get_token_ids_logprobs_raw(
                sliced_logprobs,
                logits_metadata.token_ids_logprobs,
                stage=LogprobStage.PREFILL,
                extend_logprob_pruned_lens_cpu=logits_metadata.extend_logprob_pruned_lens_cpu,
                no_copy_to_cpu=True,
            )

        # Get the logprob of top-k tokens
        if logits_metadata.extend_return_top_logprob:
            (
                input_top_logprobs_val,
                input_top_logprobs_idx,
            ) = get_top_logprobs_raw(
                sliced_logprobs,
                logits_metadata.top_logprobs_nums,
                stage=LogprobStage.PREFILL,
                extend_logprob_pruned_lens_cpu=logits_metadata.extend_logprob_pruned_lens_cpu,
            )

        # MIS scores come from input_token_ids_logprobs_val (label-token logprobs),
        # not from per-position input_token_logprobs. However, the shared logprob
        # pipeline (add_input_logprob_return_values) asserts input_token_logprobs is
        # non-None, converts it to a tuple, slices it, and validates its length —
        # all before score_request() ever sees the result. We can't set it to None
        # without changing those shared asserts, so we fill with zeros to satisfy
        # the pipeline. score_request() ignores this field entirely.
        input_token_logprobs = torch.zeros(multi_item_indices.shape[0], device=device)

        return LogitsProcessorOutput(
            next_token_logits=None,
            input_token_logprobs=input_token_logprobs,
            input_top_logprobs_val=input_top_logprobs_val,
            input_top_logprobs_idx=input_top_logprobs_idx,
            input_token_ids_logprobs_val=input_token_ids_logprobs_val,
            input_token_ids_logprobs_idx=input_token_ids_logprobs_idx,
            mm_input_embeds=logits_metadata.mm_input_embeds,
        )

    def compute_logprobs_at_positions(
        self,
        input_ids,
        hidden_states,
        lm_head: VocabParallelEmbedding,
        logits_metadata: Union[LogitsMetadata, ForwardBatch],
        token_indices_to_pool: List[torch.Tensor],
    ):
        """Compute label-token logprobs AT each requested position (setwise, CausalLM).

        Mirrors ``compute_logprobs_for_multi_item_scoring`` but reads the LM head
        AT ``token_indices_to_pool`` (no delimiter - 1 shift, no discarded row):
        each anchor's logprobs are P(next token | prefix up to and including the
        anchor), one row per anchor.
        """
        # input_ids is None when the model ran on embeddings:
        # general_mm_embed_routine calls the language model without them.
        device = hidden_states.device
        counts = [len(t) for t in token_indices_to_pool]
        total = sum(counts)
        top = logits_metadata.extend_return_top_logprob
        token_ids = logits_metadata.extend_token_ids_logprob
        top_vals = [[] for _ in counts] if top else None
        top_idxs = [[] for _ in counts] if top else None
        parts = [[] for _ in counts] if token_ids else []
        idxs = []
        if token_ids:
            idxs = [
                [ids] * count if ids is not None else []
                for ids, count in zip(logits_metadata.token_ids_logprobs, counts)
            ]

        # Empty extends need one empty entry per request, but no LM head.
        if total:
            offset = 0
            pooled = []
            for length, indices in zip(
                logits_metadata.extend_seq_lens_cpu or [len(hidden_states)],
                token_indices_to_pool,
            ):
                if len(indices):
                    pooled.append(indices + offset)
                offset += length
            pooled_indices = async_h2d_tensor(torch.cat(pooled), device)
            processor = self.input_logprob_processor
            chunk_size = processor.logprobs_chunk_size
            if chunk_size <= 0:
                chunk_size = total
            # LoRA prepares separate routing metadata for each LM head pass.
            use_lora_pass = total > chunk_size and hasattr(lm_head, "set_lm_head_pass")
            for pass_idx, start in enumerate(range(0, total, chunk_size)):
                chunk = pooled_indices[start : start + chunk_size]
                if use_lora_pass:
                    lm_head.set_lm_head_pass(pass_idx)
                try:
                    logits = self._get_logits(
                        hidden_states[chunk],
                        lm_head,
                        logits_metadata,
                        use_logits_buffer=total <= chunk_size,
                    )
                finally:
                    if use_lora_pass:
                        lm_head.reset_lm_head_pass()
                # Match ordinary input logprobs, including the exact
                # log_softmax path for deterministic inference.
                if processor.enable_fast_input_logprobs:
                    normalizer = compute_row_log_normalizer(logits)
                else:
                    logits = torch.nn.functional.log_softmax(logits, dim=-1)
                    normalizer = None

                # A chunk boundary can split a request or skip empty ones.
                lengths = []
                offset = -start
                for i, count in enumerate(counts):
                    lo = max(offset, 0)
                    offset += count
                    hi = min(offset, len(chunk))
                    lengths.append(max(hi - lo, 0))
                    if token_ids and hi > lo:
                        ids = logits_metadata.token_ids_logprobs[i]
                        if ids is not None:
                            parts[i].append(
                                gather_token_id_logprobs(
                                    logits, ids, lo, hi, normalizer
                                )
                            )
                if top:
                    vals, indices = get_top_logprobs_raw(
                        logits,
                        logits_metadata.top_logprobs_nums,
                        stage=LogprobStage.PREFILL,
                        extend_logprob_pruned_lens_cpu=lengths,
                        log_normalizer=normalizer,
                    )
                    for i in range(len(counts)):
                        top_vals[i].extend(vals[i])
                        top_idxs[i].extend(indices[i])
                del logits

        return LogitsProcessorOutput(
            next_token_logits=None,
            input_token_logprobs=torch.zeros(total, device=device),
            input_top_logprobs_val=top_vals,
            input_top_logprobs_idx=top_idxs,
            input_token_ids_logprobs_val=[
                torch.cat(rows) if len(rows) > 1 else rows[0] if rows else []
                for rows in parts
            ],
            input_token_ids_logprobs_idx=idxs,
            mm_input_embeds=logits_metadata.mm_input_embeds,
        )


def _reassemble_tp_lm_head_all_to_all_output(
    all_to_all_output: torch.Tensor,
) -> torch.Tensor:
    """Convert source-major all-to-all output to row-major full-vocab logits.

    Each source TP rank contributes ``[local_rows, vocab_shard]`` for this
    destination DP rank. ``all_to_all_single`` concatenates those contributions
    along dim 0, while the sampler expects the vocab shards concatenated along
    dim 1.
    """
    tp_size = get_parallel().tp_size
    assert all_to_all_output.shape[0] % tp_size == 0
    local_rows = all_to_all_output.shape[0] // tp_size
    vocab_shard = all_to_all_output.shape[1]
    return (
        all_to_all_output.view(tp_size, local_rows, vocab_shard)
        .permute(1, 0, 2)
        .reshape(local_rows, tp_size * vocab_shard)
    )


def _has_lm_head_runtime_attrs(lm_head, attr_names: Tuple[str, ...]) -> bool:
    return all(hasattr(lm_head, attr_name) for attr_name in attr_names)


def _lm_head_uses_mm_out_dtype(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> bool:
    return (
        hidden_states.is_cuda
        and hidden_states.dtype == weight.dtype
        and hidden_states.dtype in (torch.float16, torch.bfloat16)
    )


def should_apply_lm_head_quant_method(lm_head, quant_method) -> bool:
    if (
        quant_method is None
        or not hasattr(lm_head, "weight")
        or not callable(getattr(quant_method, "apply", None))
    ):
        return False

    method_name = type(quant_method).__name__
    if method_name in _UNQUANTIZED_LM_HEAD_METHODS:
        return False

    # Some draft models share an unquantized target lm_head tensor while still
    # carrying the draft model's stale ModelOpt quant_method. Only use the
    # ModelOpt lm_head kernel when the runtime quantization state matches it.
    if method_name == "ModelOptFp4LinearMethod":
        if quant_method.quant_mode == "w4a16":
            return lm_head.weight.dtype == torch.uint8 and _has_lm_head_runtime_attrs(
                lm_head,
                (
                    "weight_scale_interleaved",
                    "alpha",
                    "input_size_per_partition",
                    "output_size_per_partition",
                ),
            )
        if lm_head.weight.dtype == torch.int32 and _has_lm_head_runtime_attrs(
            lm_head,
            (
                "weight_scale",
                "weight_global_scale",
                "workspace",
                "input_size_per_partition",
                "output_size_per_partition",
            ),
        ):
            return True
        return lm_head.weight.dtype == torch.uint8 and _has_lm_head_runtime_attrs(
            lm_head,
            (
                "weight_scale_interleaved",
                "alpha",
                "input_scale_inv",
                "input_size_per_partition",
                "output_size_per_partition",
            ),
        )
    if method_name == "ModelOptNvFp4A16LinearMethod":
        return lm_head.weight.dtype == torch.int32 and _has_lm_head_runtime_attrs(
            lm_head,
            (
                "weight_scale",
                "weight_global_scale",
                "workspace",
                "input_size_per_partition",
                "output_size_per_partition",
            ),
        )
    if method_name == "ModelOptFp8LinearMethod":
        return (
            lm_head.weight.dtype == torch.float8_e4m3fn
            and _has_lm_head_runtime_attrs(lm_head, ("weight_scale", "input_scale"))
        )

    return True


def prebuild_lm_head_vp_gathers(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Build the VP vocab gathers, whose workspaces must exist before finalize."""
    vp_group = lm_head_vp_group()
    if vp_group is None:
        return
    heads = [
        module
        for module in model.modules()
        if isinstance(module, ParallelLMHead) and module.tp_group is vp_group
    ]
    if not heads:
        return
    for module in model.modules():
        if isinstance(module, LogitsProcessor):
            module.prebuild_lm_head_vp_gather(heads[0], dtype=dtype)


def prebuild_logits_gatherers(model: nn.Module, *, dtype: torch.dtype) -> int:
    """Returns how many LogitsProcessors got their state;
    logits dtype is known only at forward, so ``dtype`` is the model (lm_head) dtype."""
    processors = [
        module
        for module in model.modules()
        if isinstance(module, LogitsProcessor) and module.logits_gatherer_pending
    ]
    heads = [module for module in model.modules() if isinstance(module, ParallelLMHead)]
    vp_group = lm_head_vp_group()
    if heads and vp_group is not None:
        heads = [head for head in heads if head.tp_group is not vp_group]
        if not heads:
            return 0
    if not heads:
        # Tied word embeddings project through the input embedding.
        heads = [
            module
            for module in model.modules()
            if isinstance(module, VocabParallelEmbedding)
        ]
    if not processors or not heads:
        return 0
    shard_width = max(head.num_embeddings_per_partition for head in heads)
    return sum(
        processor.prebuild_logits_gatherer(shard_width=shard_width, dtype=dtype)
        for processor in processors
    )


def _is_plain_vocab_parallel_head(lm_head, *, tp_size: int) -> bool:
    """Shard r holds global vocab [r * width, (r + 1) * width), the layout the
    TP all-gather along the last dim assumes. LoRA wrappers do not qualify."""
    return (
        isinstance(lm_head, VocabParallelEmbedding)
        and lm_head.tp_size == tp_size
        and not lm_head.use_attn_tp_group
        and lm_head.num_added_embeddings == 0
        # No plain weight (GGUF), or rows re-sliced after construction (a
        # hot-token draft vocab): the logits are not this shard's vocab range.
        and hasattr(lm_head, "weight")
        and lm_head.weight.shape[0] == lm_head.num_embeddings_per_partition
        # draft_topk1_shard_partials carries indices as exact fp32 integers.
        and tp_size * lm_head.num_embeddings_per_partition < (1 << 24)
    )


def _dp_lm_head_shard_layout_checks() -> Dict[str, bool]:
    """The deployment-wide conditions of SGLANG_OPT_SPEC_DRAFT_TP_LM_HEAD (no
    per-processor ones): rank-invariant server config only."""
    parallel = get_parallel()
    return {
        "enable_dp_lm_head": parallel.enable_dp_lm_head,
        "attn_tp_size==1": parallel.attn_tp_size == 1,
        "attn_cp_size==1": parallel.attn_cp_size == 1,
        "attn_dp_size>1": parallel.attn_dp_size > 1,
        "tp_size==attn_dp_size": parallel.tp_size == parallel.attn_dp_size,
        "decode_role": get_disagg().disaggregation_mode == "decode",
        # Sampled drafts need logits, and whether a batch samples differs per DP rank.
        "no_rejection_sampling": not get_spec().speculative_use_rejection_sampling,
    }


def draft_lm_head_dp_shard_needs_dp_synced_rows() -> bool:
    """Whether the draft must run DP-synchronized batches (every rank padded to the
    DP-max graph bucket, with global row counts) so its LM head can be sharded.

    require_mlp_tp_gather reads this for the draft: the shard's all-gather and
    all-reduce need the same row count on every DP rank, which a draft MoE A2A
    backend that pads per rank (DeepEP with --moe-dense-tp-size 1) does not give.
    """
    return envs.SGLANG_OPT_SPEC_DRAFT_TP_LM_HEAD.get() and all(
        _dp_lm_head_shard_layout_checks().values()
    )


def _dp_lm_head_can_shard_for_draft(
    *,
    use_attn_tp_group: bool,
    final_logit_softcapping: Optional[float],
    fp32_lm_head: bool,
) -> bool:
    """A pure-DP-attention decode node whose TP group is the DP ranks in DP-rank
    order, where every draft LM-head call runs in the same phase on every rank."""
    if not envs.SGLANG_OPT_SPEC_DRAFT_TP_LM_HEAD.get():
        return False
    parallel = get_parallel()
    checks = {
        **_dp_lm_head_shard_layout_checks(),
        "enable_dp_lm_head": use_attn_tp_group,
        "no_softcapping": final_logit_softcapping is None,
        "no_fp32_lm_head": not fp32_lm_head,
        "no_rl_on_policy_target": get_exec().deterministic.rl_on_policy_target is None,
    }
    failed = [name for name, ok in checks.items() if not ok]
    # One line per processor construction and rank: the startup gate reads it.
    logger.info(
        "Draft LM head DP shard (SGLANG_OPT_SPEC_DRAFT_TP_LM_HEAD): %s (tp %s, attn_dp %s, "
        "attn_tp %s, disaggregation_mode %r)",
        "eligible" if not failed else "not eligible: " + ", ".join(failed),
        parallel.tp_size,
        parallel.attn_dp_size,
        parallel.attn_tp_size,
        get_disagg().disaggregation_mode,
    )
    return not failed


def _dp_rows_unequal_reason(
    logits_metadata: LogitsMetadata, *, num_rows: int, tp_size: int
) -> Optional[str]:
    """None when every DP rank holds num_rows > 0 rows, else why not. Decode CUDA
    graphs padded to the DP-max bucket carry GPU counts only; eager batches carry
    the global CPU counts. Rank-invariant whenever the counts are DP-global."""
    counts = logits_metadata.global_num_tokens_for_logprob_cpu
    if counts is None:
        if logits_metadata.global_num_tokens_for_logprob_gpu is None:
            return (
                "the forward carries no DP row counts (a graph padded per rank, "
                "not to the DP-max bucket)"
            )
        return None if num_rows > 0 else "no rows"
    if len(counts) != tp_size:
        return f"the forward carries DP-local row counts ({len(counts)} of {tp_size})"
    if any(c != counts[0] for c in counts):
        return "an eager batch with uneven rows per DP rank"
    return None if counts[0] > 0 and num_rows == counts[0] else "no rows"


def _is_replicated_plain_head(lm_head, *, tp_size: int) -> bool:
    """The whole padded vocab on this rank, multiplied by the plain matmul branch
    of _compute_lm_head, splitting into tp_size equal row slices."""
    return (
        isinstance(lm_head, VocabParallelEmbedding)
        and lm_head.tp_size == 1
        and lm_head.num_added_embeddings == 0
        and hasattr(lm_head, "weight")
        and lm_head.weight.shape[0] == lm_head.num_embeddings_padded
        and lm_head.weight.shape[0] % tp_size == 0
        # draft_topk1_shard_partials carries indices as exact fp32 integers.
        and lm_head.weight.shape[0] < (1 << 24)
        and not should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )
        and not use_intel_amx_backend(lm_head)
    )
