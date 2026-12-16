# Copyright 2023-2026 SGLang Team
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
"""DecodeCudaGraphRunner — runs DECODE / TARGET_VERIFY / DLLM_EXTEND under
a pluggable backend.

Backend selection comes from cuda_graph_config.decode:
  - "full"      — default, FullCudaGraphBackend: one
                      torch.cuda.CUDAGraph per shape.
  - "breakable" — experimental, BreakableCudaGraphBackend:
                      segmented capture (no torch.compile).
  - "tc_piecewise"     — not implemented for decode; logs a one-shot warning
                      and falls back to "full".
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import logging
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Optional, Union, cast

import torch
import tqdm

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import (
    megakernel_can_run_graph,
    megakernel_tensor_graph_variants,
    megakernel_verify_variants,
)
from sglang.srt.layers.attention.base_attn_backend import (
    SharedReadEnds,
)
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.attention.graph_variants import (
    DSV41_EARLY_VERIFY_VARIANTS,
    AttentionGraphVariants,
    Dsv41CandidateGraphVariants,
    create_attention_graph_variants,
    create_dsv41_candidate_graph_variants,
)
from sglang.srt.layers.cp.utils import is_mla_cp_enabled
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_capacity_for,
    dp_moe_pad_rows_enabled,
    require_attn_tp_gather,
    require_mlp_tp_gather,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
from sglang.srt.layers.dsv41_sm90 import (
    dsv41_sm90_is_decode_or_dp_mix,
    dsv41_sm90_on,
)
from sglang.srt.layers.logits_processor import (
    VERIFY_FULL_LOGITS,
    VERIFY_LOGITS_VARIANTS,
    VERIFY_VOCAB_SHARDS,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
    PaddingPolicy,
    build_decode_registry,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
    _dp_tp_moe_masks_pad_rows,
    _dp_tp_moe_skips_pad_rows,
    _model_skips_dp_pad_rows,
    compute_local_num_token_non_padded,
    enable_num_token_non_padded,
    get_required_capture_hidden_mode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    BaseCudaGraphRunner,
    freeze_gc,
    get_batch_sizes_to_capture,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (
    STAGED_SLOTS,
    EarlyVerifyMetadata,
    VerifyInputSources,
)
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    capture_with_flashinfer_replay,
    flashinfer_tactics_cache_for_persistence,
    maybe_flashinfer_autotune_speculative_draft,
    uses_flashinfer_capture_replay,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
    BaseBreakableGraphBackend,
)
from sglang.srt.model_executor.runner_backend.capture_profile import (
    CaptureProfileOptions,
)
from sglang.srt.model_executor.runner_backend.utils import resolve_decode_backend
from sglang.srt.model_executor.runner_backend_utils import CUDA_GRAPH_CAPTURE_FAILED_MSG
from sglang.srt.model_executor.runner_utils.buffers import DecodeInputBuffers
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
    capture_logits_variant,
    capture_lora_variant,
    get_capture_attention_variant,
    get_capture_logits_variant,
    model_capture_mode,
)
from sglang.srt.model_executor.runner_utils.deepep_adapter import (
    DeepEPCudaGraphRunnerAdapter,
)
from sglang.srt.model_executor.runner_utils.forked_metadata_prep import (
    fork_in_graph_metadata_prep,
    join_in_graph_metadata_prep,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
)
from sglang.srt.model_executor.runner_utils.shared_read_event import make_external_event
from sglang.srt.models.unlimited_ocr_v2_support.decode_graph_io import UOCRDecodeGraphIO
from sglang.srt.runtime_context import get_exec, get_flags, get_parallel, get_spec
from sglang.srt.utils import empty_context, get_available_gpu_memory
from sglang.srt.utils.device import is_pin_memory_available
from sglang.srt.utils.device_timer import device_timer_ctx
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

try:
    from kt_kernel import KTMoEWrapper

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _attention_variant_during_prep(attention_variant):
    before = get_capture_attention_variant()
    _set_capture_attention_variant(attention_variant)
    try:
        yield
    finally:
        _set_capture_attention_variant(before)


def _sharded_verify_logits_processor(model) -> Optional[LogitsProcessor]:
    processors = [
        module
        for module in model.modules()
        if isinstance(module, LogitsProcessor)
        and getattr(module, "sharded_verify", False)
    ]
    return processors[0] if len(processors) == 1 else None


# Draft metadata glue: steps between two "draft glue" tally lines per rank
DRAFT_GLUE_LOG_EVERY = 1000
_PINNED_H2D_RING_SLOTS = 8


class _PinnedInt32Ring:
    """Reusable ring of pinned host int32 slots for non-blocking H2D copies.

    Each slot lives in pinned host memory (when supported by the target device)
    and tracks a completion event so wrapping around never races with an
    in-flight DMA transfer, eliminating per-step pageable ``torch.tensor``
    allocations and host-device stalls.
    """

    def __init__(
        self, width: int, device, slots: int = _PINNED_H2D_RING_SLOTS
    ) -> None:
        self.width = int(width)
        self.slots = int(slots)
        dev_obj = torch.device(device)
        use_event = dev_obj.type != "cpu"
        dev_mod = torch.get_device_module(dev_obj) if use_event else None
        pin = use_event and is_pin_memory_available(dev_obj)
        # Pad each ring slot to a 64B cache-line boundary (16 int32s) so consecutive
        # slots never false-share CPU cache lines with in-flight PCIe DMA reads.
        self._stride = ((self.width + 15) // 16) * 16 if self.width > 0 else 0
        self._buf = torch.empty(
            (self.slots, self._stride),
            dtype=torch.int32,
            device="cpu",
            pin_memory=pin,
        )
        self._slot_tensors = [self._buf[i, : self.width] for i in range(self.slots)]
        self._slot_views = [
            memoryview(t.numpy()).cast("B") for t in self._slot_tensors
        ]
        self._packer = struct.Struct(f"={self.width}i")
        self._events = (
            [dev_mod.Event() for _ in range(self.slots)]
            if dev_mod is not None and hasattr(dev_mod, "Event")
            else [None] * self.slots
        )
        self._recorded = [False] * self.slots
        self._idx = 0

    def copy_to(self, dst: torch.Tensor, values) -> None:
        if self.width == 0:
            return
        slot = self._idx
        self._idx = (slot + 1) % self.slots
        ev = self._events[slot]
        if ev is not None and self._recorded[slot] and not ev.query():
            ev.synchronize()
        mv = self._slot_views[slot]
        vals = values if isinstance(values, (list, tuple)) else tuple(values)
        try:
            self._packer.pack_into(mv, 0, *vals)
        except TypeError:
            self._packer.pack_into(mv, 0, *(int(v) for v in vals))
        dst.copy_(self._slot_tensors[slot], non_blocking=True)
        if ev is not None:
            ev.record()
            self._recorded[slot] = True

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def ragged_verify_compact_graphs_enabled(spec_algorithm: SpeculativeAlgorithm) -> bool:
    if not spec_algorithm.supports_ragged_verify():
        return False
    from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled

    return ragged_verify_compact_enabled()


def _compute_dp_moe_live_rows(
    forward_batch: ForwardBatch,
    *,
    captured_req_width: int,
    capture_bs: list[int],
    graph_num_tokens: Optional[int],
) -> list[int]:
    """Bound the live prefix of each rank's MoE slot for graph replay."""
    counts = forward_batch.original_global_num_tokens_cpu
    assert counts is not None
    if getattr(forward_batch, "dp_spec_prefill_coordination_applied", False):
        slot_cap = (
            BaseCudaGraphRunner._pad_to_bucket(max(counts), capture_bs)
            * captured_req_width
        )
        return [slot_cap if c > 0 else 0 for c in counts]
    if graph_num_tokens is None:
        return [int(c) * captured_req_width for c in counts]

    # Compact verify packs real tokens before all padding in each rank's slot.
    live_rows = [
        min(max(int(c), 0) * captured_req_width, graph_num_tokens) for c in counts
    ]
    spec_live = getattr(forward_batch, "global_spec_verify_live_rows_cpu", None)
    if spec_live is not None and len(spec_live) == len(counts):
        for rank, (bound, count) in enumerate(zip(spec_live, counts)):
            # Every real request has an anchor. Unknown (-1) or sub-anchor
            # bounds keep the full-width limit for this rank.
            if int(bound) >= count > 0:
                live_rows[rank] = min(int(bound), live_rows[rank])
    return live_rows


def _stage_swapab_live_tokens(
    buf: torch.Tensor,
    forward_batch: ForwardBatch,
    captured_req_width: int,
    ragged_layout: RaggedVerifyLayout | None,
) -> None:
    """Update the runner-owned scalar before every replay, including preplanned steps."""
    mode = forward_batch.forward_mode
    if mode.is_idle() or forward_batch.batch_size == 0:
        buf.zero_()
    elif forward_batch.dp_spec_prefill_coordination_applied or not (
        mode.is_decode() or mode.is_target_verify()
    ):
        # Coordinated prefill can count prompt tokens on one DP rank and
        # fixed-width requests on another. A negative bound runs every tile.
        buf.fill_(-1)
    elif ragged_layout is not None:
        # Packed request rows end at the original planner indptr, before the
        # attention backend pads that indptr to its graph tier. No D2H sync.
        buf.copy_(ragged_layout.qo_indptr_device[-1])
    else:
        # Fixed-width verify owns every candidate row, including unaccepted
        # candidates. Plain decode has width one.
        buf.fill_(forward_batch.batch_size * captured_req_width)


def build_replay_fb_view(
    forward_batch: ForwardBatch,
    buffers: DecodeInputBuffers,
    bs: int,
    raw_bs: int,
    num_tokens: int,
    global_num_tokens_cpu: Optional[list[int]],
    seq_len_fill_value: int,
    capture_forward_mode: ForwardMode,
    is_encoder_decoder: bool,
) -> SimpleNamespace:
    """Construct a ForwardBatch-like view for backend replay-side init.

    Combines the original forward_batch (for unpadded / per-iter
    fields like spec_info, out_cache_loc, and the runtime
    actual_forward_mode) with the padded capture-time buffers from
    buffers (for req_pool_indices, seq_lens, seq_lens_cpu,
    positions, encoder_lens).

    forward_mode is the capture-time mode (used by backends for
    bucket / dispatch decisions); actual_forward_mode is the
    runtime mode (may be IDLE while the captured graph targets DECODE
    — DSV4's replay metadata prep uses this for IDLE substitution).

    Subsumes the _replay_forward_batch side channel that DSV4 used to
    read out-of-band before the init_forward_metadata 3-method ABC.
    """
    return SimpleNamespace(
        batch_size=bs,
        forward_mode=capture_forward_mode,
        actual_forward_mode=forward_batch.forward_mode,
        input_ids=buffers.input_ids[:num_tokens],
        positions=buffers.positions[:num_tokens],
        req_pool_indices=buffers.req_pool_indices[:bs],
        seq_lens=buffers.seq_lens[:bs],
        seq_lens_sum=(
            None
            if forward_batch.seq_lens_sum is None
            else forward_batch.seq_lens_sum + (bs - raw_bs) * seq_len_fill_value
        ),
        # Propagate mirror absence: the pinned buffer is not refreshed when the
        # batch has no CPU mirror; a stale non-None tensor defeats None-guards.
        seq_lens_cpu=(
            None if forward_batch.seq_lens_cpu is None else buffers.seq_lens_cpu[:bs]
        ),
        max_seq_len_host=forward_batch.max_seq_len_host,
        num_padding=bs - raw_bs,
        encoder_lens=buffers.encoder_lens[:bs] if is_encoder_decoder else None,
        out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
        out_cache_loc_virtual=forward_batch.out_cache_loc_virtual,
        iteration_ids=forward_batch.iteration_ids,
        iteration_cols=forward_batch.iteration_cols,
        origin_out_cache_loc=getattr(forward_batch, "origin_out_cache_loc", None),
        out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),
        max_seq_len_override=forward_batch.max_seq_len_override,
        # The mamba-track registry slot (VIRTUAL ids) is the v2p translate SOURCE
        # for the backend, which copies the result into its own static buffer and
        # reads THAT in the decode track-save — this slot is never mutated. None
        # when mamba-track is disabled, slice to [:bs] like every other buffer
        mamba_track_indices=(
            None
            if buffers.mamba_track_indices is None
            else buffers.mamba_track_indices[:bs]
        ),
        spec_info=forward_batch.spec_info,
        ragged_verify_layout=forward_batch.ragged_verify_layout,
        lora_ids=(
            None
            if forward_batch.lora_ids is None
            else forward_batch.lora_ids + [None] * (bs - len(forward_batch.lora_ids))
        ),
        can_run_decode_cuda_graph=forward_batch.can_run_decode_cuda_graph,
        global_num_tokens_cpu=global_num_tokens_cpu,
        dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
    )


def _should_record_nolora_graph(model_runner, explicitly_requested=False) -> bool:
    manager = model_runner.lora_manager
    return explicitly_requested or (
        manager is not None
        and manager.lora_backend.skip_inactive_dense_lora
        and envs.SGLANG_ENABLE_LORA_DUAL_GRAPH.get()
    )


class DecodeCudaGraphRunner(BaseCudaGraphRunner):
    """Decode-phase CUDA graph runner.

    Owns: static input buffers (DecodeInputBuffers), capture-bs list,
    attention backend, two-batch-overlap plugin, DeepEP adapter, and the
    pluggable self.backend that handles the actual capture/replay.

    Subclasses outside SGLang override private methods, so keep their signatures
    and call points: the NVIDIA megakernel's DSpark graph runners (installed through
    ``ModelRunner.decode_graph_runner_cls``) override ``_private_input_slots``,
    ``_init_capture_attn_metadata``, ``_run_in_graph_metadata_prep``,
    ``_run_capture_tail_hooks``, ``_glue_key``, ``_take_staged_inputs``,
    ``_init_replay_attn_metadata`` and ``_process_output_after_replay``.
    """

    _restage_skip = False
    _staged_inputs = None
    # Unlimited-OCR v2 decode input/output relay; None for every other model.
    uocr_graph_io: Optional[UOCRDecodeGraphIO] = None

    _draft_glue_logged = 0
    _batched_small_copy = False

    dllm_input_preparation = None
    dllm_attention = None
    # The attention variants, captured at attention_variant_sizes (None: every batch
    # size); class defaults, since runners built without __init__ set neither
    attention_graph_variants: Optional[AttentionGraphVariants] = None
    attention_variant_sizes: Optional[frozenset[int]] = None
    # The target-verify logits formats, (None,) unless the target shards its verify
    logits_graph_variants: tuple = (None,)
    _verify_logits_processor: Optional[LogitsProcessor] = None
    # Set in __init__: which DSpark runner's prep the glue graph serves past the guard.
    _draft_metadata_glue = False
    _target_metadata_glue = False
    _padded_glue = False
    _metadata_prep_fork: Optional[tuple] = None
    # Set in __init__: a speculative verify's checkpoint ids for its replay prep.
    _verify_checkpoint_ids: Optional[torch.Tensor] = None
    _metadata_prep_fork_resolved = False
    _early_verify_metadata = None
    _skips_prefilled_inputs = False
    _prefilled_inputs: Optional[tuple] = None
    num_prefilled_input_skips = 0
    _swapab_live_num_tokens: Optional[torch.Tensor] = None
    _private_dp_moe_live_rows = False
    _dp_moe_counts_h2d_ring: Optional[_PinnedInt32Ring] = None
    _dp_moe_live_rows_h2d_ring: Optional[_PinnedInt32Ring] = None
    # SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW, read in __init__.
    _skip_glued_replay_view = False
    # Set in __init__ under a MAX_LEN DP gather (see _set_dp_real_rows).
    dp_real_rows: Optional[torch.Tensor] = None

    def __init__(
        self,
        model_runner: ModelRunner,
        *,
        attn_backend=None,
        speculative_num_steps: Optional[int] = None,
        speculative_num_draft_tokens: Optional[int] = None,
        record_nolora_graph: bool = False,
    ):
        super().__init__(model_runner)
        # The env only opts in to the automatic LoRA variant pair; explicit
        # requests (the UNO runner) are honoured regardless.
        self.record_nolora_graph = _should_record_nolora_graph(
            model_runner, record_nolora_graph
        )

        # In-graph metadata prep: shared buffers -> in-graph private data
        self.in_graph_metadata_prep_done: Optional[torch.cuda.Event] = None
        # SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS: the (input_ids, positions)
        # tensors the plan-time load already copied into this runner's buffers.
        self._prefilled_inputs: Optional[tuple] = None
        self.num_prefilled_input_skips = 0
        # SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK: (stream, event) the draft graph's
        # in-graph metadata prep is forked onto; resolved at the first capture.
        self._metadata_prep_fork: Optional[tuple] = None
        self._metadata_prep_fork_resolved = False

        # --- core state ------------------------------------------------
        self.enable_torch_compile = get_flags().capture.enable_torch_compile
        self.disable_padding = get_exec().graph.disable_cuda_graph_padding
        self.is_encoder_decoder = model_runner.model_config.is_encoder_decoder
        self.require_mlp_tp_gather, self.require_attn_tp_gather = (
            self.decode_graph_gather_requirements(model_runner)
        )
        # Composite predicates derive from the instance values so the dp-local
        # draft exemption above stays consistent (require_gathered_buffer ==
        # mlp_tp_gather or attn_tp_gather; require_mlp_sync adds dp attention).
        self.require_gathered_buffer = (
            self.require_mlp_tp_gather or self.require_attn_tp_gather
        )
        self.require_mlp_sync = (
            get_parallel().attn_dp_enabled or self.require_gathered_buffer
        )
        self.enable_two_batch_overlap = get_exec().overlap.enable_two_batch_overlap
        self.use_ngram_embedding = model_runner.ngram_embedding_manager.enabled
        self.enable_profile_cuda_graph = get_exec().graph.enable_profile_cuda_graph

        # True if the DSA or MLA prefill-CP flavor is active. These flavors
        # feed a zigzag-split rank-local layout into the runner; MHA-arch
        # prefill CP (Qwen3/Qwen2 MoE via PR #18233) keeps an
        # attn_tp-replicated layout and is intentionally excluded so the
        # attn_tp-local num_token_non_padded adjustment still runs for it.
        self.enable_prefill_cp = is_dsa_enable_prefill_cp() or is_mla_cp_enabled()

        self.deepep_adapter = DeepEPCudaGraphRunnerAdapter()

        self.dllm_config = DllmConfig.from_server_args(model_runner.server_args)
        self.is_dllm = self.dllm_config is not None
        self.dllm_input_preparation = None
        if self.is_dllm and self.dllm_config.capture_input_preparation:
            from sglang.srt.dllm.algorithm import get_algorithm_cls

            self.dllm_input_preparation = get_algorithm_cls(
                self.dllm_config.algorithm
            ).prepare_graph_inputs
        self.dllm_uses_input_embeds = (
            self.is_dllm and self.dllm_config.requires_separate_context_encoding
        )
        self.attn_backend = attn_backend or model_runner.attn_backend
        self.speculative_num_steps = (
            get_spec().speculative_num_steps
            if speculative_num_steps is None
            else speculative_num_steps
        )
        self.speculative_num_draft_tokens = (
            get_spec().speculative_num_draft_tokens
            if speculative_num_draft_tokens is None
            else speculative_num_draft_tokens
        )

        # --- capture mode + tokens-per-bs ------------------------------
        self.capture_forward_mode = ForwardMode.DECODE
        self.capture_hidden_mode = self.return_hidden_states_mode
        # Static capture width.
        self.captured_req_width = model_runner.decode_num_tokens_per_req(
            num_draft_tokens=self.speculative_num_draft_tokens
        )
        if model_runner.spec_algorithm.is_speculative():
            if self.model_runner.is_draft_worker:
                # Draft workers can use TARGET_VERIFY mode.
                if not self.model_runner.spec_algorithm.supports_target_verify_for_draft():
                    raise RuntimeError("This should not happen")
            self.capture_forward_mode = ForwardMode.TARGET_VERIFY
        elif self.is_dllm:
            self.capture_forward_mode = ForwardMode.DLLM_EXTEND

        self.dllm_attention = self.attn_backend.dllm_attention
        self.attention_graph_variants: Optional[AttentionGraphVariants] = (
            self.dllm_attention.graph_variants(self.captured_req_width)
            if self.dllm_attention is not None and self.is_dllm
            else create_attention_graph_variants(model_runner.model_config.hf_config)
            or create_dsv41_candidate_graph_variants(
                model_runner, self.capture_forward_mode, self.captured_req_width
            )
            or self.attn_backend.get_decode_graph_variants(
                self.capture_forward_mode, self.captured_req_width
            )
        )

        self.attention_graph_variants = megakernel_tensor_graph_variants(
            self.model_runner.model, self.attention_graph_variants
        )

        if (
            self.dllm_attention is not None
            and self.attention_graph_variants is not None
        ):
            self._resolve_attention_variant = self.attention_graph_variants.select

        # --- bucket sizes ---------------------------------------------
        self.capture_bs, self.compile_bs = get_batch_sizes_to_capture(
            model_runner,
            self.captured_req_width,
            gathered_buffer_required=self.require_gathered_buffer,
        )
        self.max_bs = max(self.capture_bs)
        if KTRANSFORMERS_AVAILABLE:
            KTMoEWrapper.set_capture_batch_sizes(self.capture_bs)
        # a target megakernel's verify variants, unless SGLang captures its own
        if (
            self.attention_graph_variants is None
            and self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and not model_runner.is_draft_worker
        ):
            self.attention_graph_variants, self.attention_variant_sizes = (
                megakernel_verify_variants(
                    model_runner.model,
                    capture_bs=self.capture_bs,
                    tokens_per_request=self.captured_req_width,
                )
            )
        # A sharded-verify target captures both logits formats; each batch picks one.
        self._verify_logits_processor = (
            _sharded_verify_logits_processor(model_runner.model)
            if self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and not model_runner.is_draft_worker
            else None
        )
        self.logits_graph_variants = (
            VERIFY_LOGITS_VARIANTS
            if self._verify_logits_processor is not None
            else (None,)
        )

        self.ragged_verify_mode = (
            ragged_verify_compact_graphs_enabled(self.model_runner.spec_algorithm)
            and (self.capture_forward_mode == ForwardMode.TARGET_VERIFY)
            and not self.model_runner.is_draft_worker
        )
        self.capture_num_tokens: Optional[list[int]] = (
            self._build_ragged_verify_token_buckets()
            if self.ragged_verify_mode
            else None
        )
        self._ragged_graph_size = 0
        # Per-tier capture layouts; their verify_lens / qo_indptr tensors are
        # baked into the captured graphs and refreshed in place each replay.
        self._captured_ragged_layouts: dict[int, object] = {}
        if self.ragged_verify_mode and (
            self.enable_two_batch_overlap
            or model_runner.lora_manager is not None
            or self.disable_padding
        ):
            raise ValueError(
                "Compact ragged verify does not support two-batch-overlap, "
                "LoRA, or disable-cuda-graph-padding (bs pads to the captured "
                "tier); disable SGLANG_RAGGED_VERIFY_MODE or the conflicting "
                "feature."
            )

        # Attention backend
        self.max_num_token = (
            max(self.capture_num_tokens)
            if self.capture_num_tokens is not None
            else self.max_bs * self.captured_req_width
        )
        self.attn_backend.init_cuda_graph_state(self.max_bs, self.max_num_token)

        self.seq_len_fill_value = (
            self.attn_backend.get_cuda_graph_seq_len_fill_value()
            if self.dllm_config is None
            else self.dllm_config.block_size
        )

        # Non-zero encoder length ensures cross-attention kernels are captured in the graph.
        self.encoder_len_fill_value = (
            getattr(model_runner.model_config.hf_config, "max_source_positions", 0)
            if self.is_encoder_decoder
            else 0
        )

        if self.enable_torch_compile:
            set_torch_compile_config()

        if self.model_runner.lora_manager is not None:
            # Phase 2 of LoRA CUDA graph init: dense LoRA batch metadata.
            # Phase 1 (MoE buffers) was handled earlier in ModelRunner via
            # lora_manager.init_cuda_graph_moe_buffers().
            self.model_runner.lora_manager.init_decode_cuda_graph_batch_info(
                max_bs_in_cuda_graph=self.max_bs,
                num_tokens_per_req=self.captured_req_width,
            )

        enable_mamba_track = (
            get_exec().mamba.enable_mamba_decode_tracking
            and self.model_runner.spec_algorithm.is_none()
        )
        # A verify's commit writes checkpoint slots that have no graph input;
        # the replay prep resolves them from this stable buffer.
        self._verify_checkpoint_ids: Optional[torch.Tensor] = (
            torch.zeros(self.max_bs, dtype=torch.int64, device=self.device)
            if get_exec().mamba.enable_mamba_extra_buffer
            and not enable_mamba_track
            and self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and not model_runner.is_draft_worker
            else None
        )

        if self.require_gathered_buffer:
            assert self.require_mlp_tp_gather or self.require_attn_tp_gather

        # Select device capabilities before allocating static inputs.
        self.backend = resolve_decode_backend(self)

        # --- buffers ---------------------------------------------------
        logits_buffer_rows = self._next_token_logits_buffer_capacity_rows(
            self.max_num_token
        )
        self.buffers: DecodeInputBuffers = DecodeInputBuffers.create(
            device=self.device,
            max_bs=self.max_bs,
            max_num_token=self.max_num_token,
            hidden_size=self.model_runner.model_config.hidden_size,
            next_token_logits_buffer=self.model_runner.graph_shared_output.get_logits_buffer(
                self.model_runner.model_config.vocab_size, rows=logits_buffer_rows
            ),
            dtype=self.model_runner.model_config.dtype,
            num_dp_ranks=self.num_dp_ranks,
            pp_size=self.pp_size,
            is_encoder_decoder=self.is_encoder_decoder,
            require_mlp_tp_gather=self.require_mlp_tp_gather,
            seq_len_fill_value=self.seq_len_fill_value,
            encoder_len_fill_value=self.encoder_len_fill_value,
            num_tokens_per_req=self.captured_req_width,
            cache_loc_dtype=self._cache_loc_dtype(),
            enable_mamba_track=enable_mamba_track,
            ne_token_table=(
                model_runner.ngram_embedding_manager.table
                if self.use_ngram_embedding
                else None
            ),
            hc_hidden_size=getattr(
                self.model_runner.model_config, "hc_hidden_size", None
            ),
            pp_proxy_topk_size=self.model_runner.get_pp_proxy_topk_size(),
            pp_proxy_residual_num_blocks=(
                self.model_runner.get_pp_proxy_residual_num_blocks()
            ),
            pp_proxy_dspark_hidden_size=(
                self.model_runner.get_pp_proxy_dspark_hidden_size()
            ),
            aux_hidden_states_width=self.model_runner.get_aux_hidden_states_width(),
        )
        # Real rows in each DP rank's slot of the gathered MoE input, so routing
        # skips the padding rows; refreshed on every replay (_set_dp_real_rows).
        self.dp_real_rows = (
            torch.empty(self.num_dp_ranks, dtype=torch.int64, device=self.device)
            if self.require_mlp_tp_gather
            and self.capture_forward_mode.is_decode()
            and self.captured_req_width == 1
            and not self.model_runner.spec_algorithm.is_speculative()
            and _dp_tp_moe_skips_pad_rows()
            and _model_skips_dp_pad_rows(self.model_runner)
            else None
        )
        private_slots = set(self._private_input_slots())
        draft_dp_local_router = (
            model_runner.is_draft_worker
            and envs.SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER.get()
        )
        self._private_dp_moe_live_rows = (
            (
                envs.SGLANG_OPT_DSV41_NVLINK_LIVE_PREFIX_AG.get()
                or envs.SGLANG_OPT_DSV41_FUSE_PAD_SENTINELS.get()
                or draft_dp_local_router
            )
            and dp_moe_pad_rows_enabled()
            and self.require_mlp_tp_gather
            and model_runner.spec_algorithm.is_dspark()
            and (not model_runner.is_draft_worker or draft_dp_local_router)
        )
        if self._private_dp_moe_live_rows:
            # Layer kernels still read this address after the graph's early
            # attention-metadata release. Draft preparation may reuse pooled IO.
            private_slots.add("dp_moe_live_rows")
        self.buffers.share_buffers(exclude=frozenset(private_slots))
        if (
            envs.SGLANG_OPT_DSV41_DECODE_FAST_REPLAY_PREP.get()
            and self.require_mlp_tp_gather
            and model_runner.spec_algorithm.is_dspark()
        ):
            self._dp_moe_counts_h2d_ring = _PinnedInt32Ring(
                self.buffers.dp_moe_request_counts.numel(),
                self.buffers.dp_moe_request_counts.device,
            )
            if getattr(self.buffers, "dp_moe_live_rows", None) is not None:
                self._dp_moe_live_rows_h2d_ring = _PinnedInt32Ring(
                    self.buffers.dp_moe_live_rows.numel(),
                    self.buffers.dp_moe_live_rows.device,
                )
        if (
            (
                envs.SGLANG_OPT_DSV41_SWAPAB_SKIP_EMPTY_TILES.get()
                or envs.SGLANG_OPT_DSV41_LM_HEAD_SKIP_EMPTY_TILES.get()
            )
            and dsv41_sm90_on("fp8_gemm")
            and dsv41_sm90_is_decode_or_dp_mix()
            and getattr(model_runner.model_config.hf_text_config, "model_type", None)
            == "deepseek_v41"
            and not model_runner.is_draft_worker
            and not self.is_dllm
            and not self.enable_two_batch_overlap
            and get_parallel().attn_cp_size == 1
        ):
            # Separate runner storage: plan-stream draft and target IO may overlap.
            self._swapab_live_num_tokens = torch.empty(
                (), dtype=torch.int32, device=self.device
            )
        # FB-shared slot registry adopting DecodeInputBuffers storage (same
        # physical tensors, stable data_ptr for capture vs replay). Provides
        # the unified fill_from / slot access surface for capture/replay.
        self.buffer_registry: CudaGraphBufferRegistry = build_decode_registry(
            device=self.device,
            max_bs=self.max_bs,
            max_num_token=self.max_num_token,
            seq_len_fill_value=self.seq_len_fill_value,
            cache_loc_dtype=self._cache_loc_dtype(),
            enable_mamba_track=enable_mamba_track,
            is_encoder_decoder=self.is_encoder_decoder,
            encoder_len_fill_value=self.encoder_len_fill_value,
            enable_num_token_non_padded=enable_num_token_non_padded(),
            require_gathered_buffer=self.require_gathered_buffer,
            enable_prefill_cp=self.enable_prefill_cp,
            require_mlp_tp_gather=self.require_mlp_tp_gather,
            attn_tp_sharded_fn=self.model_runner.attn_tp_sequence_sharded,
            num_dp_ranks=self.num_dp_ranks,
            source=self.buffers,
        )
        if self.dllm_input_preparation is not None:
            width = self.buffers.input_embeds.shape[-1]
            self.buffer_registry.register_slot(
                GraphSlot(
                    "dllm_input_preparation_state",
                    lambda bs, tokens: (tokens, width),
                    self.buffers.input_embeds.dtype,
                    axis="tokens",
                    padding_policy=PaddingPolicy.ZERO,
                )
            )
        self.maybe_init_uocr_graph_io(model_runner)

        # Captures the per-replay attention-metadata prep into a small CUDA
        # graph; see metadata_glue_graph.py for the correctness contract.
        # Force-off for DFlash-family spec: verify installs host-fed fast
        # plans (sync-free begin_forward that recomputes plan inputs on the
        # host every replay), and capturing one freezes the capture-time
        # plan — drafts go stale and accept length collapses to ~1.
        enable_metadata_glue = envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get()
        if enable_metadata_glue and model_runner.spec_algorithm.is_dflash_family():
            logger.warning(
                "SGLANG_ENABLE_METADATA_GLUE_GRAPH is incompatible with "
                "DFlash-family speculative decoding (host-fed fast verify "
                "plans must re-run on the host every replay); disabling the "
                "metadata glue graph."
            )
            enable_metadata_glue = False
        self._metadata_glue = (
            MetadataGlueGraph(self.device) if enable_metadata_glue else None
        )
        # SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS: a pre-planned replay skips copying input_ids and
        # positions again when the full load_batch copied them (_restage_is_redundant)
        self._restage_skip = envs.SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS.get()
        self._batched_small_copy = envs.SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY.get()
        self._staged_inputs: Optional[tuple] = None
        # The DSpark draft runner's prep has no host-fed plan, so the guard above does
        # not apply where its backend says so.
        self._draft_metadata_glue = (
            self._metadata_glue is None and self._glues_draft_metadata()
        )
        # Likewise the DSpark target verify runner's static prep, behind its own switch.
        self._target_metadata_glue = (
            not self._draft_metadata_glue
            and self._metadata_glue is None
            and self._glues_target_verify_metadata()
        )
        self._draft_glue_logged = 0
        self._skips_prefilled_inputs = self._resolve_skips_prefilled_inputs()
        if self._draft_metadata_glue or self._target_metadata_glue:
            # The backend declared its prep capturable: in CI a failed capture fails.
            self._metadata_glue = MetadataGlueGraph(
                self.device, strict=envs.SGLANG_IS_IN_CI.get()
            )
        self._skip_glued_replay_view = envs.SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW.get()
        self._padded_glue = (
            self._draft_metadata_glue or self._target_metadata_glue
        ) and not self.ragged_verify_mode
        # SGLANG_OPT_DSV41_TARGET_METADATA_EARLY: the verify's inputs and metadata glue
        # graph run on a side stream beside the draft graph (stage_verify_metadata_early).
        self._early_verify_metadata: Optional[EarlyVerifyMetadata] = (
            EarlyVerifyMetadata(device=self.device, log_every=10000)
            if self._wants_early_verify_metadata()
            and self._target_metadata_glue
            and self.model_runner.lora_manager is None
            else None
        )
        if self._early_verify_metadata is not None:
            self.attn_backend.enable_early_verify_metadata()
            logger.info(
                "Target verify metadata staged on a side stream beside the draft graph "
                "for variants %s.",
                sorted(DSV41_EARLY_VERIFY_VARIANTS),
            )

        # --- capture --------------------------------------------------
        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(
                f"Capture cuda graph failed: {e}\n{CUDA_GRAPH_CAPTURE_FAILED_MSG}"
            )

    def _private_input_slots(self) -> frozenset:
        """Input slots kept out of the process-wide shared buffer pool."""
        # The early verify metadata writes these slots beside the draft graph.
        return STAGED_SLOTS if self._wants_early_verify_metadata() else frozenset()

    def _next_token_logits_buffer_capacity_rows(self, max_num_tokens: int) -> int:
        """Rows reserved for the largest shared logits output."""
        return max_num_tokens

    def _forks_draft_metadata_prep(self) -> bool:
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        return (
            envs.SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK.get()
            # The unified-KV store location is not a join point.
            and not is_unified_kv_triton()
            and self.model_runner.spec_algorithm.is_dspark()
            and self.model_runner.is_draft_worker
            and self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            # Its KV store-location reads are where the forked prep joins.
            and isinstance(self.attn_backend, DeepseekV4AttnBackend)
            and self.device_module is torch.cuda
            and not get_exec().graph.debug_cuda_graph
            and not self.enable_torch_compile
            and not get_parallel().attn_dp_enabled
            and not self.enable_two_batch_overlap
            and self.model_runner.lora_manager is None
        )

    def _run_in_graph_metadata_prep(self, attn_backend, forward_batch) -> None:
        def prep():
            attn_backend.init_forward_metadata_in_graph(forward_batch)
            self._record_in_graph_metadata_prep_done()

        if not self._metadata_prep_fork_resolved:
            self._metadata_prep_fork_resolved = True
            if self._forks_draft_metadata_prep():
                self._metadata_prep_fork = (torch.cuda.Stream(), torch.cuda.Event())
                logger.info(
                    "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK: draft in-graph "
                    "metadata prep forked onto a side stream."
                )
        if self._metadata_prep_fork is None:
            prep()
            return
        stream, done = self._metadata_prep_fork
        fork_in_graph_metadata_prep(stream=stream, done=done, prep=prep)

    def _record_in_graph_metadata_prep_done(self):
        if not self.backend.supports_shared_read_events:
            return
        # Purely a marker at this point in the graph; where the shared reads
        # actually end is the attn backend's call.
        if not self.device_module.is_current_stream_capturing():
            # Warmup shares this body. Breakable capture still plants: it opens
            # segment 1 on context entry and every segment re-arms the node.
            # Routed through device_module so XPU (torch.xpu) is picked up
            # instead of hitting torch.cuda dummy stubs on non-CUDA builds.
            return
        if self.in_graph_metadata_prep_done is None:
            self.in_graph_metadata_prep_done = make_external_event(self.device_module)
        event = self.in_graph_metadata_prep_done
        if event is not None:
            # Stays None without external-event support, so the read-end
            # resolution below never hands out an unrecorded event.
            event.record()

    def _resolve_shared_read_ends(self, attn_backend, forward_mode) -> SharedReadEnds:
        declared = attn_backend.shared_read_ends(forward_mode)
        if (
            declared is SharedReadEnds.IN_REPLAY
            and self.in_graph_metadata_prep_done is None
        ):
            # no in-graph marker (e.g. HIP): only a post-replay event covers its reads
            return SharedReadEnds.POST_REPLAY
        return declared

    def _publish_read_done(self, in_graph: bool):
        """Hand the scheduler's WAR barrier the event marking this phase's
        shared-buffer reads as done."""
        if in_graph:
            # Reads end at the in-graph marker: wire it through, don't re-record.
            self.model_runner.shared_read_done_event = self.in_graph_metadata_prep_done
        else:
            read_done = self.device_module.Event()
            read_done.record()
            self.model_runner.shared_read_done_event = read_done

    def _build_ragged_verify_token_buckets(self) -> list[int]:
        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})
        assert buckets and buckets[0] > 0, f"{buckets=}"
        return buckets

    def _autotune_buffers(self):
        """Reuse these static decode buffers (sized to max_bs) for the warmup
        flashinfer-autotune dummy forward instead of allocating a throwaway set
        — see BaseRunner._autotune_buffers / BaseRunner._dummy_run.

        The dummy forward derives its shape from max_bs and must match these
        buffers exactly; _dummy_run asserts that. Every autotune-reachable
        decode shape (plain decode, spec target-verify) matches. DLLM would not
        (its buffers hold block_size tokens/bs while the dummy run derives 1),
        but DLLM does not use a flashinfer MoE backend, so autotune never runs
        for it and this is never reached there.
        """
        return self.buffers, self.max_bs

    def _cache_loc_dtype(self):
        return self.backend.cache_loc_dtype

    def _make_graph_key(self, size, variant_label=None, attention_variant=None):
        return ShapeKey(
            size=size,
            variant_label=variant_label,
            attention_variant=attention_variant,
        )

    def _with_logits_variant(self, key, logits_variant: Optional[str]):
        if logits_variant is None:
            return key
        return dataclasses.replace(key, logits_variant=logits_variant)

    def _resolve_logits_variant(
        self, forward_batch: ForwardBatch, *, padded: bool = False
    ) -> Optional[str]:
        processor = self._verify_logits_processor
        if processor is None:
            return None
        # The full-logits graph gathers the vocabulary of every padding row too;
        # a padded replay keeps shards so the consumer gathers only real rows.
        if padded or processor.verify_uses_vocab_shards(forward_batch):
            return VERIFY_VOCAB_SHARDS
        return VERIFY_FULL_LOGITS

    def _replay_pads_rows(self, *, raw_bs: int, bs: int, is_ragged: bool) -> bool:
        # Every TP rank sees the same raw_bs and bucket list, hence the same
        # choice. Under MLP TP gather the bucket follows the largest DP batch,
        # so padding differs per rank and only the sampling decides there.
        return not is_ragged and not self.require_mlp_tp_gather and bs != raw_bs

    def _capture_graph_size(self, *, bs: int, num_tokens: int) -> int:
        return num_tokens if self.ragged_verify_mode else bs

    def _global_num_tokens_for_graph(self, num_tokens: int) -> Optional[list[int]]:
        if self.require_mlp_tp_gather:
            return [num_tokens] * self.num_dp_ranks
        if self.require_attn_tp_gather:
            return [num_tokens]
        return None

    def _resolve_attention_variant(
        self, forward_batch: ForwardBatch, capture_batch_size: int
    ) -> Optional[str]:
        if not self._attention_varies_at(capture_batch_size):
            return None
        return self.attention_graph_variants.select(forward_batch)

    def _attention_varies_at(self, bs: int) -> bool:
        sizes = self.attention_variant_sizes
        return self.attention_graph_variants is not None and (
            sizes is None or bs in sizes
        )

    def _resolve_lora_variant(self, forward_batch: ForwardBatch):
        if not self.record_nolora_graph:
            return None
        if forward_batch.lora_ids is not None and any(
            uid is not None for uid in forward_batch.lora_ids
        ):
            return "lora"
        return "nolora"

    @classmethod
    def decode_graph_gather_requirements(cls, model_runner) -> tuple[bool, bool]:
        """(mlp_tp_gather, attn_tp_gather) needed by this runner's decode graphs.

        Startup sizing (logits rows, reduction workspaces) asks the runner class
        so it aligns capture buckets exactly as the runner itself will."""
        return (
            require_mlp_tp_gather() and not cls._forward_is_dp_local(model_runner),
            require_attn_tp_gather(),
        )

    @staticmethod
    def _forward_is_dp_local(model_runner) -> bool:
        """Drafts that run attn-TP-local (draft_tp_context) build batches with no
        dp-global metadata, so their graphs key by local batch size."""
        if not model_runner.is_draft_worker:
            return False
        if model_runner.spec_algorithm.is_dflash():
            return True
        if not model_runner.spec_algorithm.is_dspark():
            return False
        from sglang.srt.speculative.dspark_components.dspark_config import (
            draft_uses_compressed_kv_attention,
        )

        return not draft_uses_compressed_kv_attention()

    def _ragged_capture_slots(self, num_tokens: int) -> int:
        if envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get():
            return num_tokens // self.captured_req_width
        return min(num_tokens, self.max_bs)

    def _capture_ragged_verify_layout(self, num_tokens: int):
        if not self.ragged_verify_mode:
            return None
        if envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get():
            return None
        layout = self._captured_ragged_layouts.get(num_tokens)
        if layout is not None:
            return layout
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyLayout,
            build_capture_verify_lens,
        )

        verify_lens_cpu = build_capture_verify_lens(
            num_tokens=num_tokens,
            num_slots=self._ragged_capture_slots(num_tokens),
            num_draft_tokens=self.captured_req_width,
        )
        layout = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=verify_lens_cpu,
            device=self.device,
            grid=self.capture_num_tokens,
        )
        self._captured_ragged_layouts[num_tokens] = layout
        return layout

    def _stage_ragged_verify_layout(self, ragged_layout, graph_size_key: int) -> None:
        # Without this refresh every replay reuses the capture-time synthetic
        # verify_lens / qo_indptr and mis-slices the packed q rows.
        cap_layout = self._captured_ragged_layouts.get(graph_size_key)
        if cap_layout is None:
            return
        from sglang.kernels.ops.speculative.ragged_verify_kernels import (
            PaddedLayout,
            PadVerifyLayout,
        )

        live = ragged_layout
        if live.bs == cap_layout.bs and live.cap is not None:
            cap_layout.verify_lens.copy_(live.verify_lens)
            cap_layout.qo_indptr_device.copy_(live.qo_indptr_device)
            cap_layout.extend_start_loc.copy_(live.extend_start_loc)
            return
        PadVerifyLayout.execute(
            verify_lens=live.verify_lens,
            graph_num_tokens=live.graph_num_tokens,
            padded_bs=cap_layout.bs,
            cap=self.captured_req_width,
            out=PaddedLayout(
                verify_lens=cap_layout.verify_lens,
                qo_indptr=cap_layout.qo_indptr_device,
                extend_start_loc=cap_layout.extend_start_loc,
            ),
        )

    @staticmethod
    def _max_dp_batch_size(forward_batch: ForwardBatch) -> int:
        request_counts = forward_batch.original_global_num_tokens_cpu
        if request_counts is None:
            raise RuntimeError(
                "DP CUDA graph replay requires raw per-rank request counts"
            )
        return max(request_counts)

    def maybe_init_uocr_graph_io(self, model_runner: ModelRunner) -> None:
        """Relay Unlimited-OCR v2 decode tokens through the captured graphs."""
        greedy_graph = model_runner.uocr_greedy_graph
        if greedy_graph is None:
            return
        self.uocr_graph_io = UOCRDecodeGraphIO.maybe_create(
            attn_backend=self.attn_backend,
            greedy_graph=greedy_graph,
            num_rows=model_runner.req_to_token_pool.req_to_token.shape[0],
            device=model_runner.device,
        )
        # Runs right after the greedy argmax, which writes the ids it relays; a
        # recapture's I/O replaces the previous runner's.
        greedy_graph.bind_relay_tail(
            self.uocr_graph_io.record_tail if self.uocr_graph_io is not None else None
        )

    def can_run_graph(self, forward_batch: ForwardBatch):
        if not megakernel_can_run_graph(self.model_runner.model, forward_batch):
            return False
        # Disable for token embedding overrides (dynamic per-request)
        if forward_batch.replace_embeds is not None:
            return False

        ragged_layout = (
            forward_batch.ragged_verify_layout if self.ragged_verify_mode else None
        )
        if ragged_layout is not None:
            return self._can_run_ragged_verify_graph(forward_batch, ragged_layout)
        if self.ragged_verify_mode and forward_batch.forward_mode.is_target_verify():
            return False

        # Uniform-width replay invariant: the batch's actual per-request width
        # must match this runner's capture width; anything else falls back to
        # eager. (Unset widths pass: not every path fills the field yet.)
        spec_info = forward_batch.spec_info
        if (
            spec_info is not None
            and spec_info.num_tokens_per_req > 0
            and spec_info.num_tokens_per_req != self.captured_req_width
        ):
            return False

        # Compact-trie logits and shared-context attention run eagerly, unless a
        # subclass captured a beam graph that fits the batch.
        if forward_batch.beam is not None and not self._can_run_beam_graph(
            forward_batch
        ):
            return False

        if self.require_mlp_tp_gather:
            cuda_graph_bs = self._max_dp_batch_size(forward_batch)
        else:
            cuda_graph_bs = forward_batch.batch_size

        graph_key = self._with_logits_variant(
            self._make_graph_key(
                cuda_graph_bs,
                variant_label=self._resolve_lora_variant(forward_batch),
                attention_variant=(
                    self._resolve_attention_variant(forward_batch, cuda_graph_bs)
                    if self.disable_padding
                    else None
                ),
            ),
            self._resolve_logits_variant(forward_batch),
        )

        is_bs_supported = (
            self.backend.can_run(forward_batch, graph_key)
            if self.disable_padding
            else cuda_graph_bs <= self.max_bs
        )

        if self.require_mlp_sync:
            is_bs_supported = (
                is_bs_supported and forward_batch.can_run_decode_cuda_graph
            )

        # NOTE: cuda graph cannot handle mixed batch (encoder_len = 0)
        # If mixed batch cannot be supported, then encoder_lens can be removed in cuda graph
        # because the full_text_row_masked_out_mask tensor will always be ones
        is_encoder_lens_supported = (
            torch.all(forward_batch.encoder_lens > 0)
            if self.is_encoder_decoder
            else True
        )

        is_tbo_supported = (
            forward_batch.can_run_tbo if self.enable_two_batch_overlap else True
        )

        is_ngram_supported = (
            (
                forward_batch.batch_size * self.captured_req_width
                == forward_batch.input_ids.numel()
            )
            if self.model_runner.spec_algorithm.is_ngram()
            else True
        )

        return (
            is_bs_supported
            and is_encoder_lens_supported
            and is_tbo_supported
            and is_ngram_supported
        )

    def _can_run_beam_graph(self, forward_batch: ForwardBatch) -> bool:
        return False

    def _can_run_ragged_verify_graph(self, forward_batch: ForwardBatch, ragged_layout):
        if not self.attn_backend.supports_ragged_verify_graph:
            return False

        admission_tokens = ragged_layout.graph_num_tokens
        is_tokens_supported = admission_tokens <= self.capture_num_tokens[
            -1
        ] and forward_batch.batch_size <= self._ragged_capture_slots(admission_tokens)

        is_dp_supported = (
            forward_batch.can_run_decode_cuda_graph if self.require_mlp_sync else True
        )

        is_encoder_lens_supported = (
            torch.all(forward_batch.encoder_lens > 0)
            if self.is_encoder_decoder
            else True
        )

        capture_hidden_mode_matches = (
            forward_batch.capture_hidden_mode <= self.capture_hidden_mode
        )

        return (
            is_tokens_supported
            and is_dp_supported
            and is_encoder_lens_supported
            and capture_hidden_mode_matches
        )

    def _graph_batch_capture_active(self) -> bool:
        """Whether the per-batch-size capture-trace feature is active.

        Gated by SGLANG_GRAPH_BATCH_CAPTURE. The original single-trace export
        (SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE) takes precedence: when both are
        set we fall back to the original behavior.
        """
        return (
            envs.SGLANG_GRAPH_BATCH_CAPTURE.get()
            and not envs.SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE.get()
        )

    def _set_profile_trace_tag(
        self,
        bs: int,
        variant_label: Optional[str],
        attention_variant: Optional[str],
        logits_variant: Optional[str] = None,
    ) -> None:
        """Name the trace for one capture. bs alone is not unique: the capture
        loop multiplies it by the lora and attention variants (DSA captures
        dense + sparse per bs). Absent variants are omitted so single-variant
        runners keep the historical `bs_<n>` stem.
        """
        if getattr(self, "_profiler", None) is None:
            return
        parts = [f"bs_{bs}"]
        if attention_variant is not None:
            parts.append(attention_variant)
        if logits_variant is not None:
            parts.append(logits_variant)
        if variant_label is not None:
            parts.append(variant_label)
        self._profile_trace_tag = "_".join(parts)

    def _profile_runner_name(self) -> str:
        """Runner name used in capture-trace filenames. DSPARK / DFLASH draft
        workers capture their verify graphs with this base class too, at the
        same shapes as the target, so the name alone would collide; prefix it.
        Draft-specific subclasses (EAGLEDraft*, Uno*, ...) are already unique.
        """
        name = type(self).__name__
        if type(self) is DecodeCudaGraphRunner and self.model_runner.is_draft_worker:
            return f"Draft{name}"
        return name

    def capture_prepare(
        self,
        size: int,
        num_tokens: Optional[int] = None,
    ):
        """Build the dummy decode ForwardBatch for capture at size (=bs),
        populate static input buffers, choose the active attn backend, and
        optionally build pp_proxy_tensors.

        num_tokens defaults to the uniform bs * num_tokens_per_req; ragged
        verify capture passes the decoupled (slots, tier tokens) pair.

        Returns (forward_batch, attn_backend, pp_proxy_tensors);
        pp_proxy_tensors is None unless pp_size > 1.
        """
        bs = size
        buffers: DecodeInputBuffers = self.buffers
        if num_tokens is None:
            num_tokens = bs * self.captured_req_width

        # Registry-owned FB-shared slots come through the registry (which
        # shares physical storage with self.buffers via source=...); the rest
        # still come off buffers directly.
        registry = self.buffer_registry

        def _slot(name):
            return registry.get_slot(name).slice_for(bs, num_tokens)

        input_ids = _slot("input_ids")
        req_pool_indices = _slot("req_pool_indices")
        seq_lens = _slot("seq_lens")
        seq_lens_cpu = _slot("seq_lens_cpu")
        out_cache_loc = _slot("out_cache_loc")
        positions = _slot("positions")
        encoder_lens = (
            _slot("encoder_lens") if registry.has_slot("encoder_lens") else None
        )
        mrope_positions = _slot("mrope_positions")
        next_token_logits_buffer = buffers.next_token_logits_buffer[:num_tokens]
        aux_hidden_states_buffer = (
            buffers.aux_hidden_states[:num_tokens]
            if buffers.aux_hidden_states is not None
            else None
        )
        rids_int = buffers.rids_int[:bs] if buffers.rids_int is not None else None
        bootstrap_room_ids_int = (
            buffers.bootstrap_room_ids_int[:bs]
            if buffers.bootstrap_room_ids_int is not None
            else None
        )

        # Localize the count when this bucket is attn-TP sharded (SP on).
        attn_tp_sharded = self.model_runner.attn_tp_sequence_sharded(num_tokens)
        if buffers.num_token_non_padded is not None:
            buffers.num_token_non_padded[...] = num_tokens
            if not self.enable_prefill_cp and attn_tp_sharded:
                local = compute_local_num_token_non_padded(
                    global_num_token_non_padded=buffers.num_token_non_padded,
                    num_tokens_per_dp=num_tokens,
                    sharded=True,
                )
                buffers.num_token_non_padded.copy_(local)

        pp_proxy_tensors = None
        # pipeline parallelism
        if self.pp_size > 1:
            pp_proxy_tensors = PPProxyTensors(
                {k: v[:num_tokens] for k, v in buffers.pp_proxy_tensors.items()}
            )

        global_num_tokens_cpu = self._global_num_tokens_for_graph(num_tokens)
        # Captured at the buffer ceiling; replay fills only the live num_dp_ranks.
        if self.require_mlp_tp_gather:
            global_num_tokens_cpu = [num_tokens] * dp_capacity_for(self.num_dp_ranks)

        if global_num_tokens_cpu is not None:
            global_dp_buffer_len = sum(global_num_tokens_cpu)
            num_tokens_tensor = torch.tensor(
                global_num_tokens_cpu, dtype=torch.int32, device=input_ids.device
            )
            buffers.global_num_tokens_gpu.copy_(num_tokens_tensor)
            buffers.global_num_tokens_for_logprob_gpu.copy_(num_tokens_tensor)
            if self.dp_real_rows is not None:
                self.dp_real_rows.fill_(bs)
        else:
            global_dp_buffer_len = None

        capture_ragged_verify_layout = self._capture_ragged_verify_layout(num_tokens)
        spec_info = self.get_spec_info(
            num_tokens, ragged_verify_layout=capture_ragged_verify_layout
        )
        self.capture_hidden_mode = get_required_capture_hidden_mode(
            self.capture_hidden_mode,
            spec_info,
        )
        self._capture_custom_mask = (
            spec_info.custom_mask if spec_info is not None else None
        )

        if self.model_runner.lora_manager is not None:
            # It is safe to capture CUDA graph using empty LoRA id, as the LoRA kernels will always be launched whenever
            # `--enable-lora` is set to True (and return immediately if the LoRA id is empty for perf optimization).
            lora_ids = [None] * bs
        else:
            lora_ids = None

        # mamba state tracking (registry-owned when enabled)
        mamba_track_indices = (
            _slot("mamba_track_indices")
            if registry.has_slot("mamba_track_indices")
            else None
        )
        mamba_track_mask = (
            _slot("mamba_track_mask") if registry.has_slot("mamba_track_mask") else None
        )

        attn_backend = self.attn_backend

        forward_batch = ForwardBatch(
            forward_mode=self.capture_forward_mode,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            next_token_logits_buffer=next_token_logits_buffer,
            aux_hidden_states_buffer=aux_hidden_states_buffer,
            orig_seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens.sum().item(),
            mamba_track_indices=mamba_track_indices,
            mamba_track_mask=mamba_track_mask,
            mamba_track_seqlens=None,
            encoder_lens=encoder_lens,
            return_logprob=False,
            positions=positions,
            global_num_tokens_gpu=buffers.global_num_tokens_gpu,
            dp_moe_request_counts=buffers.dp_moe_request_counts,
            dp_moe_live_rows=buffers.dp_moe_live_rows,
            global_num_tokens_for_logprob_gpu=buffers.global_num_tokens_for_logprob_gpu,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(
                global_num_tokens_cpu
            ),
            global_dp_buffer_len=global_dp_buffer_len,
            global_num_tokens_cpu=global_num_tokens_cpu,
            can_run_decode_cuda_graph=True,
            mrope_positions=mrope_positions,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=spec_info,
            ragged_verify_layout=capture_ragged_verify_layout,
            capture_hidden_mode=self.capture_hidden_mode,
            # Maintained only under expert parallelism; None elsewhere so routing
            # does not mask every row against a never-filled zero count.
            num_token_non_padded=(
                buffers.num_token_non_padded if enable_num_token_non_padded() else None
            ),
            dp_real_rows_gpu=self.dp_real_rows,
            attn_tp_sequence_sharded=attn_tp_sharded,
            global_forward_mode=self.capture_forward_mode,
            lora_ids=lora_ids,
            rids_int=rids_int,
            bootstrap_room_ids_int=bootstrap_room_ids_int,
        )
        self.model_runner.runner_ids.bind_runner_slots(forward_batch)

        # Trip the coordinator so the hisparse code path is captured into the
        # graph; backends read it from self.model_runner.hisparse_coordinator.
        forward_batch.hisparse_coordinator = self.model_runner.hisparse_coordinator
        if forward_batch.hisparse_coordinator is not None:
            forward_batch.hisparse_coordinator.num_real_reqs.fill_(bs)

        if buffers.ngram_embedding_info is not None:
            forward_batch.ngram_embedding_info = buffers.ngram_embedding_info.slice(bs)

        return forward_batch, attn_backend, pp_proxy_tensors

    def capture(self) -> None:
        # Foundry: SAVE archives the graphs this loop captures, LOAD restores them.
        with (
            self.model_context(),
            get_foundry_adapter().capture_scope(
                phase="decode",
                model=self.model_runner.model,
                # Read only when active: a test may drive capture() on a stand-in.
                kind=self._foundry_graph_kind()
                if get_foundry_adapter().enabled
                else None,
                flashinfer_tactics=flashinfer_tactics_cache_for_persistence(
                    self.model_runner
                ),
            ),
        ):
            self._capture()

    def _capture_profile_options(self) -> CaptureProfileOptions:
        per_shape = self._graph_batch_capture_active()
        if per_shape:
            self._profile_trace_tag = None
        return CaptureProfileOptions(
            runner_name=self._profile_runner_name(),
            per_shape=per_shape,
            get_trace_tag=lambda: getattr(self, "_profile_trace_tag", None),
        )

    def _foundry_graph_kind(self) -> str:
        # Names this runner's graph set in Foundry's archive, EAGLE subclasses included:
        # target_decode, target_verify, draft_decode, draft_extend, draft_verify.
        role = "draft" if self.model_runner.is_draft_worker else "target"
        mode = self.capture_forward_mode
        if mode.is_target_verify():
            return f"{role}_verify"
        if mode.is_draft_extend_v2():
            return f"{role}_extend"
        return f"{role}_{mode.name.lower()}"

    def _capture(self) -> None:
        # Warm up + autotune kernels once before capture (run-once across the
        # decode + prefill runners; see BaseRunner.warmup).
        self.warmup()
        # warmup() may disable torch.compile for a model whose _can_torch_compile
        # is False; recompute the compile bucket so capture matches.
        if self.enable_torch_compile and not (get_flags().capture.enable_torch_compile):
            self.enable_torch_compile = False
            _, self.compile_bs = get_batch_sizes_to_capture(
                self.model_runner,
                self.captured_req_width,
                gathered_buffer_required=self.require_gathered_buffer,
            )
        profile_context = empty_context()
        # Holds the active torch profiler during capture so the backend can
        # advance its schedule (profiler.step()) per batch size. Only the
        # scheduled per-bs profiler (SGLANG_GRAPH_BATCH_CAPTURE) needs stepping;
        # the original unscheduled pass leaves this None.
        self._profiler = None
        if self.enable_profile_cuda_graph:
            profile_options = self._capture_profile_options()
            profile_context = self.backend.capture_profile_context(profile_options)
            if profile_options.per_shape:
                self._profiler = profile_context

        # share_buffers() coalesces seq_lens / seq_lens_cpu through the process-
        # wide pool, so they may alias a buffer seeded by an earlier runner (the
        # eager registry fills them with 0). The capture-time attention-metadata
        # plan reads these as the per-request KV length, and the prefill wrapper
        # (DLLM_EXTEND) asserts kv_len >= qo_len, so restore the fill value the
        # captured graph needs before capturing.
        self.buffers.seq_lens.fill_(self.seq_len_fill_value)
        self.buffers.seq_lens_cpu.fill_(self.seq_len_fill_value)
        # Capture runs real forwards, so a mid-serving recapture would index --
        # and write KV -- through the previous batch's live values. Replay is
        # already covered by the registry's padding policy.
        self.buffers.reset_index_buffers()
        if uses_flashinfer_capture_replay(self):
            logger.info(
                "FlashInfer autotune: decode graphs capture only stored tactics."
            )

        # Trigger CUDA graph capture for specific shapes.
        # Capture the large shapes first so that the smaller shapes
        # can reuse the memory pool allocated for the large shapes.
        with freeze_gc(get_exec().graph.enable_cudagraph_gc):
            with (
                graph_capture(
                    stream=get_or_create_global_graph_capture_stream()
                ) as graph_capture_context,
                profile_context as prof,
            ):
                self.stream = graph_capture_context.stream
                with self.backend.capture_session(self.stream):
                    self._capture_one_stream()

        if self.enable_profile_cuda_graph:
            self.backend.finish_capture_profile(profile_options, prof)
        self._profiler = None

    def _capture_one_stream(self) -> None:
        avail_mem = get_available_gpu_memory(
            self.model_runner.device,
            self.model_runner.gpu_id,
            empty_cache=False,
        )
        # Reverse so cuda graphs share memory better.
        capture_range = (
            tqdm.tqdm(list(reversed(self.capture_bs)))
            if get_parallel().tp_rank == 0
            else reversed(self.capture_bs)
        )
        lora_variants = ("lora", "nolora") if self.record_nolora_graph else (None,)
        for bs in capture_range:
            attention_variants = (
                self.attention_graph_variants.capture_labels
                if self._attention_varies_at(bs)
                else (None,)
            )
            if get_parallel().tp_rank == 0:
                avail_mem = get_available_gpu_memory(
                    self.model_runner.device,
                    self.model_runner.gpu_id,
                    empty_cache=False,
                )
                capture_range.set_description(
                    f"Capturing batches ({bs=} {avail_mem=:.2f} GB)"
                )

            for variant_label in lora_variants:
                with capture_lora_variant(variant_label):
                    for attention_variant in attention_variants:
                        _set_capture_attention_variant(attention_variant)
                        for logits_variant in self.logits_graph_variants:
                            self._set_profile_trace_tag(
                                bs,
                                variant_label,
                                attention_variant,
                                logits_variant,
                            )
                            with (
                                capture_logits_variant(logits_variant),
                                self.backend.prepare_capture_forward(
                                    self.model_runner.model,
                                    enable_compile=bs in self.compile_bs,
                                    num_tokens=bs * self.captured_req_width,
                                    tp_group=get_parallel().tp_group,
                                ) as forward,
                            ):
                                self.capture_one_shape(
                                    bs,
                                    forward,
                                    variant_label,
                                    attention_variant,
                                )
        _set_capture_attention_variant(None)

    def capture_one_shape(
        self,
        size: int,
        forward: Callable,
        variant_label: Optional[str] = None,
        attention_variant: Optional[str] = None,
    ):
        num_tokens = size * self.captured_req_width
        bs = self._ragged_capture_slots(num_tokens) if self.ragged_verify_mode else size

        # Sanity-check: --debug-cuda-graph requires breakable backend.
        if get_exec().graph.debug_cuda_graph:
            assert isinstance(self.backend, BaseBreakableGraphBackend), (
                "Breakable CUDA graph is required for --debug-cuda-graph"
            )

        forward_batch, attn_backend, pp_proxy_tensors = self.capture_prepare(
            bs, num_tokens=num_tokens
        )
        local_decode_token_bound = None
        if (
            self._swapab_live_num_tokens is not None
            and not forward_batch.attn_tp_sequence_sharded
        ):
            self._swapab_live_num_tokens.fill_(num_tokens)
            local_decode_token_bound = (num_tokens, self._swapab_live_num_tokens)

        # All setup hooks below read get_attn_backend() (TboForwardBatchPreparer,
        # DeepEP adapter, …) so they must run inside the same ForwardContext
        # that wraps the warmup/capture forward.
        with forward_context(
            ForwardContext(attn_backend=attn_backend), forward_batch=forward_batch
        ):
            self.tbo_plugin.capture_one_batch_size(forward_batch, num_tokens=num_tokens)

            if forward_batch.lora_ids is not None:
                self.model_runner.lora_manager.prepare_lora_batch(forward_batch)

            self._init_capture_attn_metadata(attn_backend, forward_batch)

            def run_once():
                if self.uocr_graph_io is not None:
                    self.uocr_graph_io.record_prologue(forward_batch)
                # Debug replay retains this callback beyond the capture scope.
                with forward_context(
                    ForwardContext(
                        attn_backend=attn_backend,
                        local_decode_token_bound=local_decode_token_bound,
                    ),
                    forward_batch=forward_batch,
                ):
                    if forward_batch.lora_ids is not None:
                        self.model_runner.lora_manager.reset_routing_cache()
                    for capture_hook in self.model_runner.capture_head_hooks:
                        capture_hook(self, forward_batch)
                    # Backends may gather live pool mappings into their static
                    # metadata here; these nodes run before any model KV reads.
                    self._run_in_graph_metadata_prep(attn_backend, forward_batch)

                    forward_batch.dp_local_start_pos = (
                        forward_batch.dp_local_num_tokens
                    ) = None
                    set_dp_buffer_len(
                        forward_batch.global_dp_buffer_len,
                        num_tokens,
                        forward_batch.dp_padding_mode.is_max_len(),
                        forward_batch.global_num_tokens_cpu,
                    )
                    set_is_extend_in_batch(False)

                    kwargs = {}
                    if (
                        self.pp_size > 1
                        and "pp_proxy_tensors" in inspect.signature(forward).parameters
                    ):
                        kwargs["pp_proxy_tensors"] = PPProxyTensors(
                            {k: v.clone() for k, v in pp_proxy_tensors.tensors.items()}
                        )
                    if (
                        (
                            self.dllm_uses_input_embeds
                            or (
                                self.model_runner.spec_algorithm.is_dflash_family()
                                and self.model_runner.is_draft_worker
                            )
                        )
                        and "input_embeds" in inspect.signature(forward).parameters
                        and not hasattr(self.model_runner.model, "forward_embed")
                    ):
                        if self.dllm_input_preparation is None:
                            kwargs["input_embeds"] = self.buffers.input_embeds[
                                :num_tokens
                            ]
                        else:
                            state = self.buffer_registry.get_slot(
                                "dllm_input_preparation_state"
                            ).buffer[:num_tokens]
                            kwargs["input_embeds"] = self.dllm_input_preparation(
                                self.model_runner.model, forward_batch.input_ids, state
                            )

                    out = forward(
                        forward_batch.input_ids,
                        forward_batch.positions,
                        forward_batch,
                        **kwargs,
                    )
                    if join_in_graph_metadata_prep():
                        raise RuntimeError(
                            "The draft forward never joined its forked metadata prep; "
                            "unset SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK."
                        )
                    self._run_capture_tail_hooks(out, forward_batch, num_tokens)
                    return out

            self.deepep_adapter.capture(is_extend_in_batch=False)
            canary_ctx = (
                c.with_active_single_forward_manager(0)
                if (c := self.model_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )

            with canary_ctx:
                shape_key = self._with_logits_variant(
                    self._make_graph_key(
                        self._capture_graph_size(bs=bs, num_tokens=num_tokens),
                        variant_label,
                        attention_variant,
                    ),
                    get_capture_logits_variant(),
                )
                # Adaptive runners may own a different backend than model_runner.
                post_warmup_hook = getattr(
                    attn_backend,
                    "on_after_cuda_graph_warmup",
                    None,
                )
                maybe_flashinfer_autotune_speculative_draft(
                    self,
                    run_once,
                    post_warmup_hook=post_warmup_hook,
                    run_lm_head=True,
                )
                capture_with_flashinfer_replay(
                    self,
                    functools.partial(
                        self.backend.capture_one,
                        shape_key,
                        run_once,
                        capture_inputs=None,
                        post_warmup_hook=post_warmup_hook,
                    ),
                    run_once,
                    post_warmup_hook,
                )

    def _init_capture_attn_metadata(self, attn_backend, forward_batch) -> None:
        """The attention backend's out-of-graph metadata prep for one capture."""
        attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

    def _run_capture_tail_hooks(self, out, forward_batch, num_tokens: int) -> None:
        """The model runner's capture tail hooks, recorded after the forward."""
        for capture_hook in self.model_runner.capture_tail_hooks:
            capture_hook(self, out, forward_batch, num_tokens)

    def _set_dp_real_num_tokens(self, raw_num_token: int) -> None:
        # An idle DP rank replays a fabricated batch whose count may not reach
        # the slot, leaving the previous replay's value; the model masks DP pad
        # rows by this count, so write the real one on every replay.
        buf = self.buffers.num_token_non_padded
        if buf is not None and _dp_tp_moe_masks_pad_rows():
            buf.fill_(raw_num_token)

    def _set_dp_real_rows(self, forward_batch: ForwardBatch) -> None:
        # Each DP rank owns one bs-row slot of the gathered MoE input, and its
        # first rows are real. Outside prepare_mlp_sync_batch (which the graph
        # path skips), global_num_tokens_gpu still holds those per-rank counts.
        if self.dp_real_rows is None:
            return
        counts = forward_batch.global_num_tokens_gpu
        if counts is None or counts.shape != self.dp_real_rows.shape:
            self.dp_real_rows.fill_(torch.iinfo(torch.int64).max)
        else:
            self.dp_real_rows.copy_(counts)

    def _copy_i32_to_device(
        self, ring_attr: str, dst: torch.Tensor, values
    ) -> None:
        if envs.SGLANG_OPT_DSV41_DECODE_FAST_REPLAY_PREP.get():
            ring = getattr(self, ring_attr, None)
            if ring is None or ring.width != dst.numel():
                ring = _PinnedInt32Ring(dst.numel(), dst.device)
                setattr(self, ring_attr, ring)
            ring.copy_to(dst, values)
            return
        dst.copy_(
            torch.tensor(values, dtype=torch.int32, device="cpu"), non_blocking=True
        )

    def _stage_dp_moe_live_rows(self, batch, ragged_layout):
        live_rows = _compute_dp_moe_live_rows(
            batch,
            captured_req_width=self.captured_req_width,
            capture_bs=self.capture_bs,
            graph_num_tokens=int(ragged_layout.graph_num_tokens)
            if ragged_layout is not None
            else None,
        )
        self._copy_i32_to_device(
            "_dp_moe_live_rows_h2d_ring", self.buffers.dp_moe_live_rows, live_rows
        )

    def load_batch(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if (
            self.dllm_uses_input_embeds
            and self.dllm_input_preparation is None
            and forward_batch.input_embeds is None
        ):
            raise ValueError(
                "Diffusion graph replay requires prepared input embeddings"
            )
        ragged_layout = (
            forward_batch.ragged_verify_layout if self.ragged_verify_mode else None
        )
        is_ragged = ragged_layout is not None

        self.deepep_adapter.replay()
        # Keep true DP activity separate from graph bucket / collective sizes.
        # Update before the pre-planned early return as that path reuses storage.
        if self.require_mlp_tp_gather and self.model_runner.spec_algorithm.is_dspark():
            counts = forward_batch.original_global_num_tokens_cpu
            assert (
                counts is not None
                and len(counts) == self.buffers.dp_moe_request_counts.numel()
            )
            self._copy_i32_to_device(
                "_dp_moe_counts_h2d_ring", self.buffers.dp_moe_request_counts, counts
            )
        if (
            self.require_mlp_tp_gather
            and self.model_runner.spec_algorithm.is_dspark()
            and not self._private_dp_moe_live_rows
            and getattr(self.buffers, "dp_moe_live_rows", None) is not None
            and dp_moe_pad_rows_enabled()
        ):
            self._stage_dp_moe_live_rows(forward_batch, ragged_layout)

        if not forward_batch.needs_forward_metadata_init():
            if self.dllm_input_preparation is not None:
                slot = self.buffer_registry.get_slot("dllm_input_preparation_state")
                source = forward_batch.dllm_input_preparation_state
                padded_tokens = self.bs * self.captured_req_width
                slot.buffer[: self.raw_num_token].copy_(source)
                slot.reset_padding(self.raw_num_token, padded_tokens)
                self.buffers.input_ids[self.raw_num_token : padded_tokens].zero_()
            # Pre-planned (plan-stream load_batch already ran).
            # In speculative decoding, these two fields are still needed.
            graph_size_key = (
                self._ragged_graph_size
                if is_ragged
                else self._capture_graph_size(
                    bs=self.bs, num_tokens=self.bs * self.captured_req_width
                )
            )
            if is_ragged:
                assert self.raw_num_token == ragged_layout.graph_num_tokens, (
                    f"stale ragged raw_num_token {self.raw_num_token} != "
                    f"{ragged_layout.graph_num_tokens}"
                )
                self._stage_ragged_verify_layout(ragged_layout, graph_size_key)
            self._set_dp_real_num_tokens(self.raw_num_token)
            self._set_dp_real_rows(forward_batch)
            self._copy_replay_inputs(forward_batch)
            if (
                pp_proxy_tensors is not None
                and self.buffers.pp_proxy_tensors is not None
            ):
                # PP + spec verify: the pre-planned load ran without the proxy
                # (eagle_prepare_for_verify has no access to it), so the
                # graph's proxy input buffers must be refreshed here -- the
                # captured graph reads these rows (mirrors fill_from's
                # side-slot copy).
                for k, v in pp_proxy_tensors.tensors.items():
                    buf = self.buffers.pp_proxy_tensors.get(k)
                    if buf is not None:  # skip markers like __msg_type__
                        buf[: v.shape[0]].copy_(v)
            if (
                not is_ragged
                and (
                    self.dllm_uses_input_embeds
                    or (
                        self.model_runner.spec_algorithm.is_dflash_family()
                        and self.model_runner.is_draft_worker
                    )
                )
                and forward_batch.input_embeds is not None
            ):
                self.buffers.input_embeds[: self.raw_num_token].copy_(
                    forward_batch.input_embeds
                )
            variant_label = self._resolve_lora_variant(forward_batch)
            attention_variant = self._resolve_attention_variant(forward_batch, self.bs)
            self._replay_graph_key = self._with_logits_variant(
                self._make_graph_key(graph_size_key, variant_label, attention_variant),
                self._resolve_logits_variant(
                    forward_batch,
                    padded=self._replay_pads_rows(
                        raw_bs=self.raw_bs, bs=self.bs, is_ragged=is_ragged
                    ),
                ),
            )
            return

        buffers = self.buffers
        self._validate_capture_hidden_mode(forward_batch)

        raw_bs = forward_batch.batch_size

        if is_ragged:
            # The layout tier is always on this runner's capture grid, so no
            # re-round or assert here: the planner rounds on
            # ragged_capture_num_tokens, which returns this runner's
            # capture_num_tokens (same source), and verify_layout_grid's
            # [total] escape branches only fire with ragged_verify_mode off,
            # where this branch is unreachable.
            raw_num_token = graph_size_key = ragged_layout.graph_num_tokens
            bs = self._ragged_capture_slots(graph_size_key)
            assert bs >= raw_bs, (
                f"ragged capture slots {bs} (tier {graph_size_key}) < raw_bs "
                f"{raw_bs}; the planner must reject this batch before replay"
            )
            padded_num_tokens = graph_size_key
            self._stage_ragged_verify_layout(ragged_layout, graph_size_key)
        else:
            raw_num_token = raw_bs * self.captured_req_width
            if self.require_mlp_tp_gather:
                max_batch_size = self._max_dp_batch_size(forward_batch)
                bs = self._pad_to_bucket(max_batch_size, self.capture_bs)
            else:
                bs = self._pad_to_bucket(raw_bs, self.capture_bs)
            padded_num_tokens = bs * self.captured_req_width
            graph_size_key = self._capture_graph_size(
                bs=bs, num_tokens=padded_num_tokens
            )

        attention_variant = self._resolve_attention_variant(forward_batch, bs)
        glue_key = self._glue_key(
            bs, str(forward_batch.forward_mode), attention_variant
        )
        staged_slots = self._take_staged_inputs(
            forward_batch, raw_bs=raw_bs, bs=bs, is_ragged=is_ragged, glue_key=glue_key
        )
        early_staged = bool(staged_slots)
        self.buffer_registry.fill_from(
            forward_batch,
            raw_bs=raw_bs,
            padded_bs=bs,
            raw_num_tokens=raw_num_token,
            padded_num_tokens=padded_num_tokens,
            pp_proxy_tensors=pp_proxy_tensors,
            skip_slots=staged_slots,
        )
        if self._restage_skip and not early_staged:
            self._staged_inputs = self._staged_signature(forward_batch)
        if self._skips_prefilled_inputs:
            self._prefilled_inputs = (forward_batch.input_ids, forward_batch.positions)

        if (
            not is_ragged
            and (
                self.dllm_uses_input_embeds
                or (
                    self.model_runner.spec_algorithm.is_dflash_family()
                    and self.model_runner.is_draft_worker
                )
            )
            and forward_batch.input_embeds is not None
        ):
            buffers.input_embeds[:raw_num_token].copy_(forward_batch.input_embeds)
        # Padded tokens aren't read, so skip zeroing. Ragged input_ids arrive
        # from the planner already padded to the tier, invalid slots zeroed.
        self._set_dp_real_num_tokens(raw_num_token)
        self._set_dp_real_rows(forward_batch)
        if self.enable_two_batch_overlap:
            self.tbo_plugin.replay_prepare(
                forward_mode=self.capture_forward_mode,
                bs=bs,
                num_token_non_padded=len(forward_batch.input_ids),
                spec_info=forward_batch.spec_info,
            )
        if (
            not is_ragged
            and forward_batch.forward_mode.is_idle()
            and forward_batch.spec_info is not None
        ):
            # Idle replay uses the same mask mode as capture.
            forward_batch.spec_info.custom_mask = self._capture_custom_mask

        self._init_replay_attn_metadata(
            forward_batch,
            raw_bs=raw_bs,
            bs=bs,
            num_tokens=padded_num_tokens,
            glue_key=glue_key,
            early_staged=early_staged,
            attention_variant=attention_variant,
        )
        if self._draft_metadata_glue or self._target_metadata_glue:
            self._maybe_log_draft_glue()

        self.raw_bs = raw_bs
        self.raw_num_token = raw_num_token
        self.bs = bs
        if is_ragged:
            self._ragged_graph_size = graph_size_key

        if self.model_runner.hisparse_coordinator is not None:
            self.model_runner.hisparse_coordinator.num_real_reqs.fill_(raw_bs)

        variant_label = self._resolve_lora_variant(forward_batch)
        if self._early_verify_metadata is not None:
            self._early_verify_metadata.count_variant(
                attention_variant, taken=early_staged
            )
        self._replay_graph_key = self._with_logits_variant(
            self._make_graph_key(graph_size_key, variant_label, attention_variant),
            self._resolve_logits_variant(
                forward_batch,
                padded=self._replay_pads_rows(
                    raw_bs=raw_bs, bs=bs, is_ragged=is_ragged
                ),
            ),
        )

    def _staged_signature(self, forward_batch: ForwardBatch) -> Optional[tuple]:
        input_ids, positions = forward_batch.input_ids, forward_batch.positions
        # inference tensors (SGLANG_ENABLE_TORCH_INFERENCE_MODE) keep no version
        if (
            input_ids is None
            or positions is None
            or input_ids.is_inference()
            or positions.is_inference()
        ):
            return None
        # PyTorch bumps a tensor's version on every in-place write it makes
        versions = (input_ids._version, positions._version)
        return input_ids, positions, versions, self.device_module.current_stream()

    def _restage_is_redundant(
        self, staged: Optional[tuple], forward_batch: ForwardBatch
    ) -> bool:
        # a load on another stream, such as the plan stream, is never trusted
        if staged is None:
            return False
        now = self._staged_signature(forward_batch)
        return (
            now is not None
            and staged[0] is now[0]
            and staged[1] is now[1]
            and staged[2:] == now[2:]
        )

    def _glues_draft_metadata(self) -> bool:
        """Whether this draft runner's metadata prep runs through the glue graph: a
        draft runner whose backend accepts it."""
        if not self.model_runner.is_draft_worker:
            return False
        why = self.attn_backend.glue_draft_metadata()
        if why:
            logger.info("Draft metadata glue graph off: %s.", why)
            return False
        logger.info("Draft metadata prep through the glue graph, one per replay key.")
        return True

    def _init_replay_attn_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        bs: int,
        num_tokens: int,
        glue_key: tuple,
        early_staged: bool,
        attention_variant,
    ) -> None:
        """The attention backend's out-of-graph metadata prep for this replay."""
        self._stage_verify_checkpoint_ids(forward_batch, bs)
        # Glue-graph fast path: pointer-stable prep (static buffers + pool
        # tensors only) is captured per key; guards keep every python-visible
        # branch inside the backends constant for that key.
        glue_route = (
            self._metadata_glue is not None
            and not self._metadata_glue.disabled
            and (raw_bs == bs or (self._padded_glue and 0 < raw_bs < bs))
            and not self.enable_two_batch_overlap
            and self.model_runner.lora_manager is None
        )
        if early_staged:
            # The side stream already replayed the glue graph for this step's inputs.
            self._metadata_glue.reinstall(glue_key)
        elif (
            glue_route
            and self._skip_glued_replay_view
            and isinstance(self._metadata_glue, MetadataGlueGraph)
            and self._metadata_glue.is_captured(glue_key)
        ):
            # A captured glue graph reads slots and backend buffers by address: no
            # replay view, no out_cache_loc re-point.
            self._metadata_glue.replay(glue_key)
        else:
            self._init_replay_attn_metadata_from_view(
                forward_batch,
                raw_bs=raw_bs,
                bs=bs,
                num_tokens=num_tokens,
                glue_key=glue_key if glue_route else None,
                attention_variant=attention_variant,
            )

    def _init_replay_attn_metadata_from_view(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        bs: int,
        num_tokens: int,
        glue_key: Optional[tuple],
        attention_variant,
    ) -> None:
        """The replay metadata prep through the replay ForwardBatch view: the glue
        graph's warm-ups and capture (``glue_key``), or the eager prep (None)."""
        attn_backend = self.attn_backend
        fb_view = build_replay_fb_view(
            forward_batch=forward_batch,
            buffers=self.buffers,
            bs=bs,
            raw_bs=raw_bs,
            num_tokens=num_tokens,
            global_num_tokens_cpu=self._global_num_tokens_for_graph(num_tokens),
            seq_len_fill_value=self.seq_len_fill_value,
            capture_forward_mode=self.capture_forward_mode,
            is_encoder_decoder=self.is_encoder_decoder,
        )
        if (
            self.model_runner.lora_manager is not None
            and self.model_runner.lora_manager.attn_dp_enabled
        ):
            self.model_runner.lora_manager.prepare_lora_batch(
                cast(ForwardBatch, fb_view)
            )
        if (
            self._verify_checkpoint_ids is not None
            and fb_view.mamba_track_indices is None
            and forward_batch.mamba_track_indices is not None
        ):
            fb_view.mamba_track_indices = self._verify_checkpoint_ids[:bs]
        if glue_key is not None:
            self._glue_draft_inputs(fb_view, num_tokens)
            with self._prep_attention_variant(attention_variant):
                self._metadata_glue.run(attn_backend, fb_view, glue_key)
        else:
            if self._metadata_glue is not None:
                self._metadata_glue.note_not_routed()
            with self._prep_attention_variant(attention_variant):
                attn_backend.init_forward_metadata_out_graph(fb_view)

    def _stage_verify_checkpoint_ids(self, forward_batch: ForwardBatch, bs: int):
        """Copy the batch's checkpoint ids into their static buffer, padded rows
        on the reserved slot 0."""
        if self._verify_checkpoint_ids is None:
            return
        ids = forward_batch.mamba_track_indices
        if ids is None:
            return
        n = ids.shape[0]
        assert n <= bs <= self._verify_checkpoint_ids.shape[0], (
            f"checkpoint ids do not fit the replay: {n=} {bs=}"
        )
        self._verify_checkpoint_ids[:n].copy_(ids, non_blocking=True)
        if n < bs:
            self._verify_checkpoint_ids[n:bs].zero_()

    def _wants_early_verify_metadata(self) -> bool:
        """SGLANG_OPT_DSV41_TARGET_METADATA_EARLY, from facts fixed before the buffers
        are shared."""
        return (
            envs.SGLANG_OPT_DSV41_TARGET_METADATA_EARLY.get()
            and self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and not self.model_runner.is_draft_worker
            and self.model_runner.spec_algorithm.is_dspark()
            and not self.ragged_verify_mode
            and torch.device(self.model_runner.device).type == "cuda"
            and not get_parallel().attn_dp_enabled
            and not self.require_gathered_buffer
            and not self.enable_two_batch_overlap
        )

    def _glue_key(self, bs: int, actual_mode: str, attention_variant) -> tuple:
        # actual_forward_mode belongs in the key even though the captured graph always
        # targets capture_forward_mode: DSV4's replay prep substitutes seq_lens /
        # seq_lens_cpu / seq_lens_sum / req_pool_indices / out_cache_loc when the
        # runtime mode is IDLE, so IDLE and active DECODE are different python branches
        # and must not share a captured graph. Under the early metadata the variant
        # picks the prep's branch too; every early variant installs the same metadata,
        # so they share one glue graph.
        key = (bs, str(self.capture_forward_mode), actual_mode)
        if self._early_verify_metadata is None:
            return key
        if attention_variant in DSV41_EARLY_VERIFY_VARIANTS:
            return key + ("early",)
        return key + (attention_variant,)

    def _prep_attention_variant(self, attention_variant):
        """The variant set while this replay's prep runs in python, so the backend
        builds the metadata the variant's graph reads (early metadata only)."""
        if self._early_verify_metadata is None:
            return contextlib.nullcontext()
        return _attention_variant_during_prep(attention_variant)

    def _early_variant_for(self, max_seq_len: Optional[int]) -> Optional[str]:
        variants = self.attention_graph_variants
        if not isinstance(variants, Dsv41CandidateGraphVariants):
            return None
        return variants.select_for_max_seq_len(max_seq_len)

    def stage_verify_metadata_early(
        self,
        *,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        out_cache_loc: Optional[torch.Tensor],
        positions: torch.Tensor,
        max_seq_len: Optional[int],
        after: torch.cuda.Event,
    ) -> bool:
        """After the draft launch, stage the verify inputs and glue replay on a side
        stream waiting on ``after``; False when this batch cannot be staged."""
        early = self._early_verify_metadata
        if early is None:
            return False
        bs = seq_lens.shape[0]
        num_tokens = bs * self.captured_req_width
        variant = self._early_variant_for(max_seq_len)
        key = self._glue_key(bs, str(ForwardMode.TARGET_VERIFY), variant)
        if (
            bs not in self.capture_bs
            or variant not in DSV41_EARLY_VERIFY_VARIANTS
            or positions.shape[0] != num_tokens
            or out_cache_loc is None
            or out_cache_loc.shape[0] != num_tokens
            or not self._metadata_glue.is_captured(key)
        ):
            early.discard()
            return False
        early.stage(
            glue=self._metadata_glue,
            key=key,
            registry=self.buffer_registry,
            sources=VerifyInputSources(
                positions=positions,
                out_cache_loc=out_cache_loc,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
            ),
            after=after,
        )
        return True

    def _take_staged_inputs(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        bs: int,
        is_ragged: bool,
        glue_key: tuple,
    ) -> frozenset:
        """The input slots already filled for this replay; ``fill_from`` skips them."""
        taken = self._take_early_verify_metadata(
            forward_batch, raw_bs=raw_bs, bs=bs, is_ragged=is_ragged, key=glue_key
        )
        return STAGED_SLOTS if taken else frozenset()

    def _take_early_verify_metadata(
        self, forward_batch: ForwardBatch, *, raw_bs: int, bs: int, is_ragged: bool, key
    ) -> bool:
        early = self._early_verify_metadata
        if early is None:
            return False
        if is_ragged or raw_bs != bs or not self._metadata_glue.is_captured(key):
            early.discard()
            return False
        return early.take(key=key, forward_batch=forward_batch)

    def _copy_replay_inputs(self, forward_batch: ForwardBatch) -> None:
        prefilled = self._prefilled_inputs
        self._prefilled_inputs = None
        staged = None
        if self._restage_skip:
            staged, self._staged_inputs = self._staged_inputs, None
        if self._restage_is_redundant(staged, forward_batch):
            return
        # The plan-time load (or the early stage it took) filled these from the very
        # same tensors.
        if (
            prefilled is None
            and self._batched_small_copy
            and try_small_copy(
                [
                    self.buffers.input_ids[: self.raw_num_token],
                    self.buffers.positions[: self.raw_num_token],
                ],
                [forward_batch.input_ids, forward_batch.positions],
            )
        ):
            return
        if prefilled is None or forward_batch.input_ids is not prefilled[0]:
            self.buffers.input_ids[: self.raw_num_token].copy_(forward_batch.input_ids)
        if prefilled is None or forward_batch.positions is not prefilled[1]:
            self.buffers.positions[: self.raw_num_token].copy_(forward_batch.positions)
        if prefilled is not None:
            self._note_prefilled_input_skip()

    def _note_prefilled_input_skip(self) -> None:
        self.num_prefilled_input_skips += 1
        if self.num_prefilled_input_skips == 1:
            logger.info(
                "Pre-planned verify replay skipped its input_ids / positions "
                "re-copy (first step)."
            )

    def _resolve_skips_prefilled_inputs(self) -> bool:
        """The DSpark target verify runner, whose verify batches are pre-planned by
        prepare_for_verify and then replayed from the same tensors."""
        return (
            envs.SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS.get()
            and not self.model_runner.is_draft_worker
            and self.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and self.model_runner.spec_algorithm.is_dspark()
        )

    def _glues_target_verify_metadata(self) -> bool:
        """Whether this DSpark target verify runner's metadata prep runs through the
        glue graph: switched on, and its backend declares the prep host-free."""
        if (
            not envs.SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE.get()
            or self.model_runner.is_draft_worker
            or self.capture_forward_mode != ForwardMode.TARGET_VERIFY
            or not self.model_runner.spec_algorithm.is_dspark()
        ):
            return False
        why = self.attn_backend.glue_target_verify_metadata()
        if why:
            logger.info("Target verify metadata glue graph off: %s.", why)
            return False
        logger.info("Target verify metadata prep through the glue graph, one per key.")
        return True

    def _maybe_log_draft_glue(self) -> None:
        glue = self._metadata_glue
        steps = glue.replays + glue.eager
        if steps >= self._draft_glue_logged + DRAFT_GLUE_LOG_EVERY:
            self._draft_glue_logged = steps
            logger.debug(
                "%s glue: %d graph replays, %d eager (since warm-up)",
                "target verify" if self._target_metadata_glue else "draft",
                glue.replays,
                glue.eager,
            )

    def _glue_draft_inputs(self, fb_view, num_tokens: int) -> None:
        """The draft glue graph reads its inputs by address: out_cache_loc from the
        registry slot fill_from just wrote, not the step's own (fresh) tensor. A
        padded replay reads the whole padded slot (fill_from zeroed its tail)."""
        if (
            self._draft_metadata_glue or self._target_metadata_glue
        ) and fb_view.out_cache_loc is not None:
            fb_view.out_cache_loc = self.buffers.out_cache_loc[:num_tokens]

    def execute(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[LogitsProcessorOutput, PPProxyTensors]:
        timer_ctx = device_timer_ctx(
            self.model_runner.device_timer, forward_batch.forward_mode.name.lower()
        )
        shared_read_ends = SharedReadEnds.UNKNOWN
        if self.backend.supports_shared_read_events:
            shared_read_ends = self._resolve_shared_read_ends(
                self.attn_backend, forward_batch.forward_mode
            )
        with self.model_context(), timer_ctx, self.backend.replay_session():
            if not self.backend.prepare_replay(forward_batch):
                self.load_batch(forward_batch, pp_proxy_tensors)
            if envs.SGLANG_LOG_DECODE_GRAPH_KEY.get():
                logger.info(
                    "Decode graph replay: worker=%s key_size=%s (%s) mode=%s raw_bs=%d "
                    "attention=%s%s",
                    "draft" if self.model_runner.is_draft_worker else "target",
                    self._replay_graph_key.size,
                    "num_tokens" if self.ragged_verify_mode else "bs",
                    forward_batch.forward_mode.name,
                    forward_batch.batch_size,
                    self._replay_graph_key.attention_variant,
                    (
                        f" slots={self._ragged_capture_slots(self._replay_graph_key.size)}"
                        if self.ragged_verify_mode
                        else ""
                    ),
                )
            if (
                self._swapab_live_num_tokens is not None
                or self._private_dp_moe_live_rows
            ):
                # Stage on the replay stream, even if a planning stream already
                # loaded the next step or prepare_replay skipped load_batch.
                layout = (
                    forward_batch.ragged_verify_layout
                    if self.ragged_verify_mode
                    else None
                )
                if self._swapab_live_num_tokens is not None:
                    _stage_swapab_live_tokens(
                        self._swapab_live_num_tokens,
                        forward_batch,
                        self.captured_req_width,
                        layout,
                    )
                if self._private_dp_moe_live_rows:
                    self._stage_dp_moe_live_rows(forward_batch, layout)
            if shared_read_ends is SharedReadEnds.PRE_REPLAY:
                self._publish_read_done(in_graph=False)

            output = self.backend.replay(self._replay_graph_key, forward_batch)

            if shared_read_ends is SharedReadEnds.IN_REPLAY:
                self._publish_read_done(in_graph=True)

            if shared_read_ends is SharedReadEnds.POST_REPLAY:
                self._publish_read_done(in_graph=False)

            output = self._process_output_after_replay(output, forward_batch)

        if isinstance(output, LogitsProcessorOutput):
            if self.is_dllm:
                next_token_logits = None
                full_logits = (
                    output.full_logits[: self.raw_num_token]
                    if output.full_logits is not None
                    else None
                )
            else:
                full_logits = None
                next_token_logits = (
                    output.next_token_logits[: self.raw_num_token]
                    if output.next_token_logits is not None
                    else None
                )

            # Preserve extension fields produced by the eager output processor.
            return dataclasses.replace(
                output,
                next_token_logits=next_token_logits,
                full_logits=full_logits,
                hidden_states=(
                    output.hidden_states[: self.raw_num_token]
                    if output.hidden_states is not None
                    else None
                ),
                last_hidden_states=(
                    output.last_hidden_states[: self.raw_num_token]
                    if output.last_hidden_states is not None
                    else None
                ),
            )
        else:
            assert isinstance(output, PPProxyTensors)
            # Slice in token rows, not request rows: under speculative verify
            # each request carries captured_req_width tokens (identical for
            # plain decode, where captured_req_width == 1).
            return PPProxyTensors(
                {
                    k: v[: self.bs * self.captured_req_width]
                    for k, v in output.tensors.items()
                }
            )

    def _process_output_after_replay(self, output, forward_batch: ForwardBatch):
        """Optional eager tail executed after graph replay and inside its timer."""
        return output

    def get_spec_info(self, num_tokens: int, ragged_verify_layout=None):
        spec_info = None
        if (
            self.model_runner.spec_algorithm.is_eagle()
            or self.model_runner.spec_algorithm.is_standalone()
        ):
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            if self.model_runner.is_draft_worker:
                raise RuntimeError("This should not happen.")
            else:
                capture_mode = (
                    CaptureHiddenMode.NULL
                    if self.model_runner.spec_algorithm.is_standalone()
                    else CaptureHiddenMode.FULL
                )
                spec_info = EagleVerifyInput(
                    draft_token=None,
                    custom_mask=self.buffers.custom_mask,
                    positions=None,
                    retrieve_index=None,
                    retrieve_next_token=None,
                    retrieve_next_sibling=None,
                    retrieve_cum_len=None,
                    spec_steps=self.speculative_num_steps,
                    topk=get_spec().speculative_eagle_topk,
                    draft_token_num=self.speculative_num_draft_tokens,
                    capture_hidden_mode=capture_mode,
                    seq_lens_sum=None,
                    seq_lens_cpu=None,
                )
                # MTP models (e.g. deepseek_nextn) read spec_info.hidden_states
                spec_info.hidden_states = torch.zeros(
                    (num_tokens, self.model_runner.model_config.hidden_size),
                    dtype=self.model_runner.dtype,
                    device=self.model_runner.device,
                )
        elif self.model_runner.spec_algorithm.uses_block_verify():
            from sglang.srt.speculative.dflash_info import DFlashVerifyInput
            from sglang.srt.speculative.dflash_utils import (
                resolve_dflash_verify_mask_policy,
            )

            # Avoid enabling custom-mask modes during graph capture for backends that
            # can express DFLASH verify via their built-in causal path.
            _, build_custom_mask = resolve_dflash_verify_mask_policy(
                self.model_runner.attn_backend
            )
            spec_info = DFlashVerifyInput(
                draft_token=None,
                positions=None,
                draft_token_num=self.captured_req_width,
                custom_mask=(
                    None
                    if (self.model_runner.is_draft_worker or not build_custom_mask)
                    else self.buffers.custom_mask
                ),
                capture_hidden_mode=(
                    CaptureHiddenMode.NULL
                    if self.model_runner.is_draft_worker
                    else CaptureHiddenMode.FULL
                ),
                ragged_verify_layout=ragged_verify_layout,
            )

        elif self.model_runner.spec_algorithm.is_ngram():
            from sglang.srt.speculative.ngram_info import NgramVerifyInput

            spec_info = NgramVerifyInput(
                draft_token=None,
                custom_mask=self.buffers.custom_mask,
                positions=None,
                retrieve_index=None,
                retrieve_next_token=None,
                retrieve_next_sibling=None,
                draft_token_num=self.captured_req_width,
            )
            spec_info.capture_hidden_mode = CaptureHiddenMode.NULL

        return spec_info
