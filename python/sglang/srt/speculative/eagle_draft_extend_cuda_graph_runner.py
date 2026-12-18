from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.kernels.ops.speculative import eager2_prep as _eager2
from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.kernel_plugins.nvidia.binding import (
    megakernel_graph_variants,
    megakernel_variant_sizes,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    deployment_attn_dp_size,
    is_sm107_tep,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.input_buffers import ForwardInputBuffers
from sglang.srt.model_executor.runner import (
    DecodeCudaGraphRunner,
    DeepEPCudaGraphRunnerAdapter,
    ShapeKey,
    _grouped_foreach_copy_,
    get_batch_sizes_to_capture,
    model_capture_mode,
)
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    maybe_flashinfer_autotune_speculative_draft,
)
from sglang.srt.model_executor.runner_backend.utils import resolve_decode_backend
from sglang.srt.model_executor.runner_backend_utils import (
    CUDA_GRAPH_CAPTURE_FAILED_MSG,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
    get_spec,
)
from sglang.srt.speculative.draft_checkpoint import refresh_track_indices, track_indices
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.speculative.eagle_utils import get_draft_input_from_target_hidden_dim
from sglang.srt.speculative.perfll_step2 import DRAFT_EXTEND_STAGED_INPUTS
from sglang.srt.speculative.spec_utils import resolve_num_tokens_per_req
from sglang.srt.utils import (
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_sync,
    require_mlp_tp_gather,
)
from sglang.srt.utils import host_trace
from sglang.srt.utils.device_timer import device_timer_ctx

if TYPE_CHECKING:
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

_GRAPH_INPUTS = envs.SGLANG_PERFLL_HOST_GRAPH_INPUTS.get() and os.environ.get("SGLANG_Q38_DRAFT_EXTEND_NO_GRAPH_INPUTS", "0") != "1"  # L70: never engages at DEP8 (padded rounds)

_SPEC_GLUE = os.environ.get("SGLANG_Q38_SPEC_GLUE", "0").lower() in ("1", "true", "yes")
if _SPEC_GLUE:
    from sglang.kernels.ops.memory import spec_glue
logger = logging.getLogger(__name__)
_Q38C_EXTEND_TOP1_GRAPH = envs.SGLANG_GREEDY_DRAFT_FASTPATH.get() or envs.SGLANG_Q10_SDS.get()
# LLK3 I1b (read at each capture): 1 = the full-input tail takes the split partial argmax and
# _publish finalizes it (no torch argmax); 2 = also keep the head's BF16 logits (no FP32 widening copy).
_EXTEND_FOLD = int(os.environ.get("SGLANG_Q38_EXTEND_FOLD", "0") or 0)
_EXTEND_FOLD_LOGGED: set = set()
# ISL2 lab (q38_ab key, read at each merged capture): 1 = the draft metadata in line after the extend, as on M20
_ISL2_LAB_META_LATE = os.environ.get("SGLANG_ISL2_LAB_META_LATE", "0") == "1"
_EH_STATS = [0, 0]  # SGLANG_Q38_EAGER_EH: rounds whose own hidden copy was skipped / still made


def resolve_draft_extend_seq_len_fill_value(
    attn_backend, captured_req_width: int
) -> int:
    """Pad synthetic history past the fixed draft-width subtraction and KPool offset."""
    fill_value = attn_backend.get_cuda_graph_seq_len_fill_value()
    full_attn_backend = getattr(attn_backend, "full_attn_backend", attn_backend)
    dsa_index_kpool = getattr(full_attn_backend, "dsa_index_kpool", 1)
    if dsa_index_kpool > 1:
        fill_value = max(fill_value, captured_req_width + dsa_index_kpool)
    return fill_value


def _g4_rs_top1(ret):
    """Q10H2: the merged next draft's inputs under rejection sampling, (q(d1) [1, 1], d1 [1, 1], q [1, V]) of the SDS
    extend draw (LogitsProcessor._draft_shard_top1 under RS: next_token_logits holds q)."""
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import G4Refused

    if getattr(ret, "q10_sds", None) is None or ret.next_token_topk_ids is None:
        raise G4Refused("rejection sampling without the SDS extend draw (sds_select refused)")
    return ret.q10_sds[0].view(-1, 1), ret.next_token_topk_ids[:, :1], ret.next_token_logits


@dataclass
class EagleDraftExtendInputBuffers(ForwardInputBuffers):
    input_ids: torch.Tensor
    req_pool_indices: torch.Tensor
    mamba_track_indices: Optional[torch.Tensor]
    out_cache_loc: torch.Tensor
    positions: torch.Tensor
    mrope_positions: torch.Tensor
    hidden_states: Optional[torch.Tensor]
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    extend_seq_lens: torch.Tensor
    num_correct_drafts: torch.Tensor
    num_accept_tokens: torch.Tensor
    select_index: torch.Tensor
    next_token_logits_buffer: torch.Tensor
    global_num_tokens_gpu: Optional[torch.Tensor]
    global_num_tokens_for_logprob_gpu: Optional[torch.Tensor]
    dsa_seed_topk_capture: Optional[torch.Tensor] = None


class EAGLEDraftExtendCudaGraphRunner(DecodeCudaGraphRunner):
    """EAGLE draft-extend cuda-graph runner.

    Subclasses DecodeCudaGraphRunner to inherit the outer capture
    loop + backend scaffolding. Overrides capture_one_shape,
    replay, can_run_graph for EAGLE-specific draft-extend semantics.
    """

    # SGLANG_Q38_EAGER_EH (EAGER1): (source, its version, rows, event) of the side-stream hidden copy issued right
    # after this round's verify forward; execute() waits on the event and skips its own copy of the same source.
    _eh: Optional[tuple] = None
    _eh_stream = None

    def __init__(
        self,
        eagle_worker: EagleDraftWorker,
        *,
        draft_extend_attn_backend=None,
        speculative_num_steps: Optional[int] = None,
    ):
        # Parse args
        self.eagle_worker = eagle_worker
        self.model_runner = model_runner = eagle_worker.draft_runner
        # The next draft reads the selected hidden rows before this runner's next replay
        # (SGLANG_Q35MF_SPEC_RELAY_BYPASS), so they need no copy out of the graph output.
        self.keep_hidden_in_place = envs.SGLANG_Q35MF_SPEC_RELAY_BYPASS.get()
        self._q38_full_tails = {}
        self._q38_full_tail_tokens = {}
        self._q38c_extend_top1 = {}
        # Keys of the merged draft-extend + next-draft graphs (bs 1, one per arm)
        self._g4_keys = set()
        # Q10B1 SDS under rejection sampling: static per-row (top_k, temperature) of the batch and the graph keys
        # whose capture drew d1 with the sharded sampler
        self._q10_buf = None
        self._q10_keys = set()
        self._g4_side = None
        # GLUE5: the draft extend's QSA metadata launch captured once (bs 1), and the composed launches
        self._g5_meta = None
        self._g5_meta_refused = False
        self._g5_comp = {}
        self.forward_mode = ForwardMode.DRAFT_EXTEND_V2

        # Fields the parent's capture() reads:
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
        self.attn_dp_size = deployment_attn_dp_size()
        self.pp_size = get_parallel().pp_size
        self.enable_torch_compile = get_flags().capture.enable_torch_compile
        self.disable_padding = get_exec().graph.disable_cuda_graph_padding
        self.require_gathered_buffer = require_gathered_buffer()
        self.require_mlp_tp_gather = require_mlp_tp_gather()
        self.require_mlp_sync = require_mlp_sync()
        self.require_attn_tp_gather = require_attn_tp_gather()
        self.enable_profile_cuda_graph = get_exec().graph.enable_profile_cuda_graph
        self.speculative_num_steps = (
            get_spec().speculative_num_steps
            if speculative_num_steps is None
            else speculative_num_steps
        )
        self.draft_extend_attn_backend = (
            draft_extend_attn_backend or eagle_worker.draft_extend_attn_backend
        )
        self.attn_backend = self.draft_extend_attn_backend

        # Disable parent paths that don't apply.
        self.compile_bs = []
        self.enable_pdmux = False
        self.record_nolora_graph = False
        self.is_dllm = False

        self.deepep_adapter = DeepEPCudaGraphRunnerAdapter()

        self.capture_forward_mode = self.forward_mode
        self.capture_hidden_mode = CaptureHiddenMode.LAST

        self.capture_bs, _ = get_batch_sizes_to_capture(model_runner)

        # Static capture width: full tree width (num_draft_tokens), not
        # num_steps + 1 -- topk > 1 draft-extend overflows the buffers.
        self.captured_req_width = resolve_num_tokens_per_req(phase="draft_extend")
        self.max_bs = max(self.capture_bs)
        self.max_num_token = self.max_bs * self.captured_req_width

        self.draft_extend_attn_backend.init_cuda_graph_state(
            self.max_bs, self.max_num_token
        )
        self.seq_len_fill_value = resolve_draft_extend_seq_len_fill_value(
            self.draft_extend_attn_backend, self.captured_req_width
        )
        self.extend_seq_lens_cpu = [self.captured_req_width] * self.max_bs

        if self.enable_torch_compile:
            set_torch_compile_config()

        with torch.device(model_runner.device):
            input_ids = torch.zeros((self.max_num_token,), dtype=torch.int64)
            req_pool_indices = torch.zeros((self.max_bs,), dtype=torch.int64)
            out_cache_loc = torch.ones(
                (self.max_num_token,), dtype=self._cache_loc_dtype()
            )
            positions = torch.zeros((self.max_num_token,), dtype=torch.int64)
            mrope_positions = torch.zeros((3, self.max_num_token), dtype=torch.int64)

            # Width and dtype both come from the draft `model_runner` so the
            # source stays consistent (the draft dtype matches the target dtype
            # that produced these hidden states).
            _hidden_dtype = model_runner.model_config.dtype
            _hidden_size = (
                None
                if self.eagle_worker.speculative_algorithm.is_standalone()
                else get_draft_input_from_target_hidden_dim(model_runner)
            )
            hidden_states = (
                torch.zeros(
                    (self.max_num_token, _hidden_size),
                    dtype=_hidden_dtype,
                )
                if _hidden_size is not None
                else None
            )
            self.seq_len_fill_value = resolve_draft_extend_seq_len_fill_value(
                self.draft_extend_attn_backend, self.captured_req_width
            )
            seq_lens = torch.full(
                (self.max_bs,), self.seq_len_fill_value, dtype=torch.int64
            )
            extend_seq_lens = torch.full(
                (self.max_bs,), self.captured_req_width, dtype=torch.int32
            )
            num_correct_drafts = torch.full(
                (self.max_bs,), self.captured_req_width, dtype=torch.int32
            )
            num_accept_tokens = torch.full(
                (self.max_bs,), self.captured_req_width, dtype=torch.int32
            )
            select_index = (
                torch.arange(self.max_bs, dtype=torch.int64) * self.captured_req_width
                + self.captured_req_width
                - 1
            )

            if self.require_gathered_buffer:
                if self.require_mlp_tp_gather:
                    global_num_tokens_gpu = torch.zeros(
                        (self.attn_dp_size,), dtype=torch.int32
                    )
                    global_num_tokens_for_logprob_gpu = torch.zeros(
                        (self.attn_dp_size,), dtype=torch.int32
                    )
                else:
                    assert self.require_attn_tp_gather
                    global_num_tokens_gpu = torch.zeros((1,), dtype=torch.int32)
                    global_num_tokens_for_logprob_gpu = torch.zeros(
                        (1,), dtype=torch.int32
                    )
            else:
                global_num_tokens_gpu = None
                global_num_tokens_for_logprob_gpu = None

            hot_token_id = getattr(self.eagle_worker, "hot_token_id", None)
            if hasattr(
                self.model_runner.model_config.hf_config, "draft_vocab_size"
            ):  # llama_eagle
                vocab_size = self.model_runner.model_config.hf_config.draft_vocab_size
            elif hasattr(
                self.model_runner.model_config.hf_config, "hot_vocab_size"
            ):  # llama_eagle3
                vocab_size = self.model_runner.model_config.hf_config.hot_vocab_size
            elif hot_token_id is not None:
                # FR-Spec: reduced vocab is injected via a late
                # json_model_override_args, so hf_config lacks it; size from the head.
                vocab_size = len(hot_token_id)
            else:
                vocab_size = self.model_runner.model_config.vocab_size

            next_token_logits_buffer = (
                self.model_runner.graph_shared_output.get_logits_buffer(
                    vocab_size, rows=self.max_bs
                )
            )

        seq_lens_cpu = torch.full(
            (self.max_bs,), self.seq_len_fill_value, dtype=torch.int64, device="cpu"
        )

        dsa_seed_topk_capture = (
            torch.full(
                (self.max_num_token, self.eagle_worker.dsa_seed_topk_width),
                -1,
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.eagle_worker.seed_dsa_topk_from_draft_extend
            else None
        )

        self.buffers = EagleDraftExtendInputBuffers(
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            mamba_track_indices=(
                torch.zeros(self.max_bs, dtype=torch.int64, device=self.device)
                if get_exec().mamba.enable_mamba_extra_buffer
                else None
            ),
            out_cache_loc=out_cache_loc,
            positions=positions,
            mrope_positions=mrope_positions,
            hidden_states=hidden_states,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            num_correct_drafts=num_correct_drafts,
            num_accept_tokens=num_accept_tokens,
            select_index=select_index,
            next_token_logits_buffer=next_token_logits_buffer,
            global_num_tokens_gpu=global_num_tokens_gpu,
            global_num_tokens_for_logprob_gpu=global_num_tokens_for_logprob_gpu,
            dsa_seed_topk_capture=dsa_seed_topk_capture,
        )
        # The values depend on captured_req_width, while adaptive speculative
        # decoding owns multiple runners whose select_index buffers all have
        # shape [max_bs]. Sharing by field name and shape would alias those
        # width-specific indices and can make a narrower graph gather OOB.
        # the inputs the post-verify graph writes in place (greedy draft fast path) stay out of the shared pool
        staged = (envs.SGLANG_GREEDY_DRAFT_FASTPATH.get() or envs.SGLANG_Q10_SDS.get()) and is_sm107_tep()
        self.buffers.share_buffers(
            exclude=frozenset({"select_index"}) | (DRAFT_EXTEND_STAGED_INPUTS if staged else frozenset())
        )
        # (raw_bs, field mask) -> (destination views, copy plan); None once refused.
        self._planned_inputs = {}
        # the batch sizes whose graphs run the draft megakernel's draft_extend,
        # captured once per label of the graph variants it offers this runner
        self.megakernel = self.eagle_worker.megakernel
        self.megakernel_served = (
            frozenset()
            if self.megakernel is None
            else self.megakernel.bind_extend_graphs(self)
        )
        self.attention_graph_variants = megakernel_graph_variants(
            model_runner.model, "draft_extend", batch_sizes=self.megakernel_served
        )
        self.attention_variant_sizes = megakernel_variant_sizes(
            self.attention_graph_variants, self.megakernel_served
        )

        self.backend = resolve_decode_backend(self)

        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(
                f"Capture cuda graph failed: {e}\n{CUDA_GRAPH_CAPTURE_FAILED_MSG}"
            )

    def _replay_graph(self, shape_key, forward_batch):
        with self.model_context():
            return self.backend.replay(shape_key, forward_batch)

    def _cache_loc_dtype(self):
        return torch.int64

    def _make_graph_key(
        self, bs, stream_idx=None, variant_label=None, attention_variant=None
    ):
        return ShapeKey(size=bs, attention_variant=attention_variant)

    def can_run_graph(self, forward_batch: ForwardBatch):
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

        if self.require_mlp_tp_gather:
            # Raw sync values are per-rank request counts on decode-family rounds.
            cuda_graph_bs = max(forward_batch.original_global_num_tokens_cpu)
        else:
            cuda_graph_bs = forward_batch.seq_lens.numel()

        is_bs_supported = (
            self.backend.can_run(
                forward_batch,
                self._make_graph_key(
                    cuda_graph_bs,
                    attention_variant=self._resolve_attention_variant(
                        forward_batch, cuda_graph_bs
                    ),
                ),
            )
            if self.disable_padding
            else cuda_graph_bs <= self.max_bs
        )

        if self.require_mlp_sync:
            is_bs_supported = (
                is_bs_supported and forward_batch.can_run_decode_cuda_graph
            )

        return is_bs_supported

    def capture_one_shape(
        self,
        size: int,
        forward: Callable,
        stream_idx: Optional[int] = None,
        variant_label: Optional[str] = None,
        attention_variant: Optional[str] = None,
    ):
        bs = size
        buffers = self.buffers
        num_tokens = bs * self.captured_req_width

        # Graph inputs
        input_ids = buffers.input_ids[:num_tokens]
        req_pool_indices = buffers.req_pool_indices[:bs]
        seq_lens = buffers.seq_lens[:bs]
        seq_lens_cpu = buffers.seq_lens_cpu[:bs]
        extend_seq_lens = buffers.extend_seq_lens[:bs]
        extend_seq_lens_cpu = self.extend_seq_lens_cpu[:bs]
        out_cache_loc = buffers.out_cache_loc[:num_tokens]
        positions = buffers.positions[:num_tokens]
        mrope_positions = buffers.mrope_positions[:, :num_tokens]
        hidden_states = (
            buffers.hidden_states[:num_tokens]
            if buffers.hidden_states is not None
            else None
        )
        num_correct_drafts = buffers.num_correct_drafts[:bs]
        num_accept_tokens = buffers.num_accept_tokens[:bs]
        select_index = buffers.select_index[:bs]
        next_token_logits_buffer = buffers.next_token_logits_buffer[:bs]

        # The worker samples only the last accepted row from each request.
        # Keep the full tree width for the draft forward, but run the lm_head
        # and logits path on those selected rows only.
        num_tokens_for_logprob = bs

        if self.require_mlp_tp_gather:
            global_num_tokens_cpu = [num_tokens] * self.attn_dp_size
            global_num_tokens_for_logprob_cpu = [bs] * self.attn_dp_size
        elif self.require_attn_tp_gather:
            global_num_tokens_cpu = [num_tokens]
            global_num_tokens_for_logprob_cpu = [bs]
        else:
            global_num_tokens_cpu = None
            global_num_tokens_for_logprob_cpu = None

        if global_num_tokens_cpu is not None:
            global_dp_buffer_len = sum(global_num_tokens_cpu)
            buffers.global_num_tokens_gpu.copy_(
                torch.tensor(
                    global_num_tokens_cpu,
                    dtype=torch.int32,
                    device=buffers.input_ids.device,
                )
            )
            buffers.global_num_tokens_for_logprob_gpu.copy_(
                torch.tensor(
                    [num_tokens_for_logprob] * len(global_num_tokens_cpu),
                    dtype=torch.int32,
                    device=buffers.input_ids.device,
                )
            )
        else:
            global_dp_buffer_len = None

        spec_info = EagleDraftExtendInput(
            hidden_states=hidden_states,
            num_correct_drafts=num_correct_drafts,
            num_accept_tokens=num_accept_tokens,
            # Padded tree width per req; drives the constant qo layout.
            num_tokens_per_req=self.captured_req_width,
            num_tokens_for_logprob_per_req=1,
            select_index=select_index,
        )

        forward_batch = ForwardBatch(
            forward_mode=self.forward_mode,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            mamba_track_indices=track_indices(buffers.mamba_track_indices, bs),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            next_token_logits_buffer=next_token_logits_buffer,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens.sum().item(),
            return_logprob=False,
            positions=positions,
            mrope_positions=mrope_positions,
            global_num_tokens_gpu=buffers.global_num_tokens_gpu,
            global_num_tokens_for_logprob_cpu=global_num_tokens_for_logprob_cpu,
            global_num_tokens_for_logprob_gpu=buffers.global_num_tokens_for_logprob_gpu,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            global_dp_buffer_len=global_dp_buffer_len,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )
        self.model_runner.runner_ids.bind_runner_slots(forward_batch)

        if self.buffers.dsa_seed_topk_capture is not None:
            spec_info.dsa_seed_topk_capture = self.buffers.dsa_seed_topk_capture[
                :num_tokens
            ]
        served = bs in self.megakernel_served
        draft_graph = self.eagle_worker.cuda_graph_runner
        full_frames = tuple(getattr(draft_graph, "_q38_full_frames", {}).values()) if bs == 1 and not served else ()
        forward_batch._q38_full_tail = bool(full_frames)
        full_topki = torch.empty((1, 1), dtype=torch.int64, device=input_ids.device) if full_frames else None
        fold_partials = None
        if full_frames:
            key = self._make_graph_key(bs, attention_variant=attention_variant)
            self._q38_full_tails[key] = full_frames
            self._q38_full_tail_tokens[key] = full_topki
            from sglang.kernels.ops.speculative.topk1 import _DRAFT_TOPK1_BLOCK

            splits = -(-full_frames[0].weight.shape[0] // _DRAFT_TOPK1_BLOCK)
            fold_partials = (
                torch.empty((1, splits), dtype=torch.float32, device=input_ids.device),
                torch.empty((1, splits), dtype=torch.int32, device=input_ids.device),
            )
        graph_top1 = None
        if (
            _Q38C_EXTEND_TOP1_GRAPH
            and bs == 1
            and not served
            and not full_frames
            and type(self.model_runner.model).__name__ == "Qwen4ExpForCausalLMMTP"
            and self.eagle_worker.topk == 1
            and self.eagle_worker.hot_token_id is None
            and not get_spec().speculative_use_rejection_sampling
        ):
            graph_top1 = (
                torch.ones((1, 1), dtype=torch.float32, device=input_ids.device),
                torch.empty((1, 1), dtype=torch.int64, device=input_ids.device),
            )
            key = self._make_graph_key(bs, attention_variant=attention_variant)
            self._q38c_extend_top1[key] = graph_top1
            logger.info("Q38C extend top1 graph active: %s", key)
        # Q10B1 SDS (SGLANG_Q10_SDS read per capture arm in run_once): d1 drawn in the graph under rejection
        # sampling, unseeded batches only (a seeded server keeps the stock eager sample_draft_proposal)
        q10_ok = (
            get_spec().speculative_use_rejection_sampling
            and not served
            and not full_frames
            and self.eagle_worker.topk == 1
            and self.eagle_worker.hot_token_id is None
            and not get_exec().deterministic.enable_deterministic_inference
        )
        if q10_ok and self._q10_buf is None:
            self._q10_buf = (
                torch.ones((self.max_bs,), dtype=torch.int32, device=input_ids.device),
                torch.ones((self.max_bs, 1), dtype=torch.float32, device=input_ids.device),
            )

        def run_once():
            self.draft_extend_attn_backend.init_forward_metadata_in_graph(forward_batch)

            # Clean intermediate result cache for DP attention
            forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
            set_dp_buffer_len(
                global_dp_buffer_len,
                num_tokens,
                forward_batch.dp_padding_mode.is_max_len(),
                global_num_tokens_cpu,
            )
            set_is_extend_in_batch(False)
            if served:
                return self.megakernel.run_draft_extend(
                    runner=self, forward_batch=forward_batch
                )

            output_cache_loc_backup = forward_batch.out_cache_loc
            hidden_states_backup = forward_batch.spec_info.hidden_states
            fold = _EXTEND_FOLD if full_frames else 0
            forward_batch._q38_extend_bf16 = fold >= 2
            q10 = None
            if q10_ok and envs.SGLANG_Q10_SDS.get():
                from sglang.srt.speculative.q10_sds import SdsArgs

                q10 = SdsArgs(self._q10_buf[0][:bs], self._q10_buf[1][:bs], None, None, 0, 0)
                self._q10_keys.add(self._make_graph_key(bs, attention_variant=attention_variant))
            forward_batch._q10_sds_args = q10

            ret = self.model_runner.model.forward(
                forward_batch.input_ids,
                forward_batch.positions,
                forward_batch,
            )
            forward_batch._q38_extend_bf16 = False
            forward_batch._q10_sds_args = None

            # SGLANG_Q38_HEAD_SHARD: the argmax is already reduced to ids
            head_shard_ids = ret.next_token_topk_ids
            if graph_top1 is not None:
                if head_shard_ids is not None:
                    graph_top1[1].copy_(head_shard_ids[:, :1])
                else:
                    torch.argmax(
                        ret.next_token_logits, dim=-1, keepdim=True, out=graph_top1[1]
                    )
            if full_frames:
                from sglang.kernels.ops.speculative.draft_full_inputs import publish

                partials = None
                if head_shard_ids is not None:
                    full_topki.copy_(head_shard_ids[:, :1])
                elif fold:
                    from sglang.kernels.ops.speculative.draft_full_inputs import (
                        extend_partial_argmax,
                    )

                    partials = extend_partial_argmax(ret.next_token_logits, *fold_partials)
                    tag = (fold, str(ret.next_token_logits.dtype))
                    if tag not in _EXTEND_FOLD_LOGGED:
                        _EXTEND_FOLD_LOGGED.add(tag)
                        logger.info("Draft extend argmax fold: mode=%d logits=%s splits=%d",
                                    fold, tag[1], fold_partials[0].shape[1])
                else:
                    torch.argmax(
                        ret.next_token_logits, dim=-1, keepdim=True, out=full_topki
                    )
                for frame in full_frames:
                    publish(
                        frame, token=full_topki, hidden=ret.hidden_states,
                        seed=forward_batch.spec_info.dsa_seed_topk_capture,
                        source=draft_graph.buffers, select=forward_batch.spec_info.select_index,
                        request_slots=forward_batch.req_pool_indices, partials=partials,
                    )
                ret.hidden_states = full_frames[0].buffers.hidden_states[:1]
            forward_batch.out_cache_loc = output_cache_loc_backup
            forward_batch.spec_info.hidden_states = hidden_states_backup
            return ret

        with forward_context(
            ForwardContext(attn_backend=self.draft_extend_attn_backend),
            forward_batch=forward_batch,
        ):
            self.draft_extend_attn_backend.init_forward_metadata_out_graph(
                forward_batch, in_capture=True
            )
            self.deepep_adapter.capture(is_extend_in_batch=True)
            canary_ctx = (
                c.with_active_single_forward_manager(0)
                if (c := self.model_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )
            with canary_ctx:
                shape_key = self._make_graph_key(
                    bs, attention_variant=attention_variant
                )
                post_warmup_hook = getattr(
                    self.draft_extend_attn_backend,
                    "on_after_cuda_graph_warmup",
                    None,
                )
                maybe_flashinfer_autotune_speculative_draft(
                    self,
                    run_once,
                    post_warmup_hook=post_warmup_hook,
                    run_lm_head=True,
                )
                self.backend.capture_one(
                    shape_key,
                    run_once,
                    capture_inputs=None,
                    post_warmup_hook=post_warmup_hook,
                )
                if graph_top1 is not None and attention_variant is None:
                    self._g4_capture(shape_key, run_once, graph_top1, post_warmup_hook)
                elif (
                    q10_ok
                    and _Q38C_EXTEND_TOP1_GRAPH
                    and bs == 1
                    and attention_variant is None
                    and type(self.model_runner.model).__name__ == "Qwen4ExpForCausalLMMTP"
                ):
                    # Q10H2: under rejection sampling the merge reads the SDS extend draw (q(d1), d1, q) inside the
                    # same graph, so it needs no static top-1 buffers
                    self._g4_capture(shape_key, run_once, None, post_warmup_hook)

    def _g4_capture(self, shape_key, run_once, top1, hook) -> None:
        """Greedy draft fast path: this bs-1 draft extend and the next round's draft as one graph, with the draft's
        QSA metadata on a branch beside the extend. Width and passes are the runners' own (extend rows k + 1, k draft
        passes)."""
        from dataclasses import replace

        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import G4Refused

        if not ((envs.SGLANG_GREEDY_DRAFT_FASTPATH.get() or envs.SGLANG_Q10_SDS.get()) and is_sm107_tep()):
            return
        key = replace(shape_key, variant_label="g4m")
        draft = self.eagle_worker.cuda_graph_runner
        refusal = (
            "no draft graph runner" if draft is None
            else "draft-extend megakernel or KV canary"
            if self.megakernel is not None or self.model_runner.canary_manager is not None
            else "DeepEP" if self.deepep_adapter._captured_deepep_mode is not None
            else draft.g4_refusal()
        )
        if not refusal and top1 is None:
            # Q10H2 (rejection sampling): the merge reads the SDS extend draw in the same graph
            refusal = (
                "rejection sampling needs SGLANG_Q10_SDS=1"
                if not envs.SGLANG_Q10_SDS.get()
                else "rejection sampling needs the SDS extend draw"
                if shape_key not in self._q10_keys
                else None
            )
        if refusal:
            logger.warning("Merged draft extend + draft graph refused at capture: %s", refusal)
            return
        meta, run, draft_hook = draft.g4_parts()
        # The draft QSA metadata reads only the post-verify-staged length / slot and req_to_token: a branch forked at
        # the graph start runs it beside the extend, off the extend -> first draft pass chain.
        side = torch.cuda.Stream()

        def merged():
            if _ISL2_LAB_META_LATE:
                ret = run_once()
                meta()
                return ret, run(top1 if top1 is not None else _g4_rs_top1(ret), ret.hidden_states[:1])
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                meta()
            ret = run_once()
            cur.wait_stream(side)
            return ret, run(top1 if top1 is not None else _g4_rs_top1(ret), ret.hidden_states[:1])

        def hooks():
            for h in (hook, draft_hook):
                if h is not None:
                    h()

        from sglang.srt.model_executor.runner_backend import q38_ab

        arms = q38_ab.capture_arms(self, shape_key)
        try:
            if arms is None:
                self.backend._capture_one(key, merged, hooks)
            else:
                # q38_ab: one merged graph per arm, captured with that arm's env (replay maps the ab=0 key)
                for i, akey in arms:
                    q38_ab.apply(i)
                    self.backend._capture_one(replace(akey, variant_label="g4m"), merged, hooks)
                    logger.info("Q38_AB_G4_CAPTURE arm=%d key=%s", i, replace(akey, variant_label="g4m"))
                    logger.info("ISL2_LAB_ENGAGED g4 arm=%d meta_late=%d", i, int(_ISL2_LAB_META_LATE))
                q38_ab.apply(0)
        except G4Refused as e:
            logger.warning("Merged draft extend + draft graph refused at capture: %s", e)
            return
        self._g4_keys.add(key)
        logger.info(
            "Merged draft extend + draft graph captured key=%s extend_rows=%d draft_passes=%d rs=%d",
            key, self.captured_req_width, draft.speculative_num_steps, top1 is None,
        )

    def _g5_capture_meta(self, fb_view) -> None:
        """GLUE5: capture this bs-1 round's QSA metadata launch (static inputs the post-verify graph writes)."""
        from sglang.srt.speculative import g5_compose

        if not g5_compose.KEEP:
            return
        try:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)
            n = g5_compose.num_nodes(graph)
        except Exception as e:  # noqa: BLE001 - any capture failure keeps the stock launches
            self._g5_meta_refused = True
            logger.warning("Draft extend metadata graph refused: capture failed: %s", e)
            return
        if not 1 <= n <= 4:
            self._g5_meta_refused = True
            logger.warning("Draft extend metadata graph refused: %d nodes", n)
            return
        self._g5_meta = graph
        logger.info("Captured the draft extend metadata graph (%d nodes)", n)

    def g5_key(self):
        """GLUE5: this round's merged (GLUE4) bs-1 key if captured, else None."""
        if self._g5_meta is None or not self._g4_keys:
            return None
        if self._q10_keys:
            # Q10H2: under rejection sampling the merged draft reads (top_k, T) rows execute fills before its replay
            return None
        from dataclasses import replace

        key = replace(self._make_graph_key(1, attention_variant=None), variant_label="g4m")
        return key if key in self._g4_keys else None

    def g5_composed(self, pv_graph, main_done, mkey, commit_graph=None):
        """GLUE5: one parent graph, post-verify -> QSA metadata -> merged extend + draft, with the commit event
        record (modes 1, 2) or the commit graph itself (mode 3); at the draft extend (modes 4, 6) when pv_graph is
        None."""
        from sglang.srt.speculative import g5_compose

        m = g5_compose.mode()
        ck = (id(pv_graph), mkey, m)
        comp = self._g5_comp.get(ck, False)
        if comp is False:
            merged = self.backend._graphs[mkey]
            if m == "1":
                parts = [("graph", pv_graph), ("event", main_done), ("graph", self._g5_meta), ("graph", merged)]
            elif m == "2":
                parts = [("graph", pv_graph), ("event", main_done, (0,)), ("graph", self._g5_meta, (0,)),
                         ("graph", merged)]
            elif m == "3":
                parts = [("graph", pv_graph), ("graph", commit_graph, (0,)), ("graph", self._g5_meta, (0,)),
                         ("graph", merged)]
            elif m == "4":
                parts = [("graph", self._g5_meta), ("graph", merged)]
            else:
                parts = [("graph", merged)]
            try:
                comp = g5_compose.Composed(parts, has_commit=m == "3")
                logger.info(
                    "GLUE5_COMPOSE built mode=%s key=%s parts=%d pdl src=%s child=%s",
                    m, mkey, len(parts),
                    [g5_compose.pdl_edges(p[1].raw_cuda_graph()) for p in parts if p[0] == "graph"],
                    g5_compose.child_pdl_edges(comp),
                )
            except Exception as e:  # noqa: BLE001 - a key that cannot compose keeps the stock launches
                comp = None
                logger.warning("Graph composition refused mode=%s key=%s: %s", m, mkey, e)
            self._g5_comp[ck] = comp
        return comp

    def _copy_planned_inputs(
        self,
        forward_batch: ForwardBatch,
        *,
        select_index: torch.Tensor,
        raw_bs: int,
    ) -> bool:
        """SGLANG_PERFLL_HOST_GRAPH_INPUTS: an unpadded round's input copies (the
        default path's fields and hidden states) as one field-copy launch into views
        cached per input layout; False leaves them all to the default path."""
        buffers = self.buffers
        spec_info = forward_batch.spec_info
        if forward_batch.extend_seq_lens is None:
            return False
        srcs = [
            forward_batch.input_ids,
            forward_batch.seq_lens,
            forward_batch.out_cache_loc,
            forward_batch.positions,
            forward_batch.req_pool_indices,
        ]
        mask = 0
        if self.model_runner.model_config.model_is_mrope:
            if forward_batch.mrope_positions is None:
                return False
            srcs.append(forward_batch.mrope_positions)
            mask |= 1
        srcs.append(forward_batch.extend_seq_lens)
        if spec_info.num_correct_drafts is not None:
            srcs.append(spec_info.num_correct_drafts)
            srcs.append(spec_info.num_accept_tokens)
            mask |= 2
        srcs.append(select_index)
        if buffers.mamba_track_indices is not None:
            if forward_batch.mamba_track_indices is None:
                return False
            srcs.append(forward_batch.mamba_track_indices)
            mask |= 4
        hidden_states = spec_info.hidden_states
        if (
            buffers.hidden_states is not None
            and hidden_states is not None
            and hidden_states.shape[1] == buffers.hidden_states.shape[1]
        ):
            srcs.append(hidden_states)
            mask |= 8
        key = (raw_bs, mask)
        entry = self._planned_inputs.get(key, False)
        if entry is False:
            entry = self._planned_inputs[key] = self._plan_inputs(
                raw_bs=raw_bs, mask=mask
            )
        if entry is not None and entry[1](entry[0], srcs):
            return True
        # A refused layout keeps the default path from then on.
        self._planned_inputs[key] = None
        return False

    def _plan_inputs(self, *, raw_bs: int, mask: int):
        from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan

        buffers = self.buffers
        num_tokens = raw_bs * self.captured_req_width
        dsts = [
            buffers.input_ids[:num_tokens],
            buffers.seq_lens[:raw_bs],
            buffers.out_cache_loc[:num_tokens],
            buffers.positions[:num_tokens],
            buffers.req_pool_indices[:raw_bs],
        ]
        if mask & 1:
            dsts.append(buffers.mrope_positions[:, :num_tokens])
        dsts.append(buffers.extend_seq_lens[:raw_bs])
        if mask & 2:
            dsts.append(buffers.num_correct_drafts[:raw_bs])
            dsts.append(buffers.num_accept_tokens[:raw_bs])
        dsts.append(buffers.select_index[:raw_bs])
        if mask & 4:
            dsts.append(buffers.mamba_track_indices[:raw_bs])
        if mask & 8:
            dsts.append(buffers.hidden_states[:num_tokens])
        return dsts, SmallFieldCopyPlan()

    def drop_early_hidden(self) -> None:
        """Forget an early copy no execute() consumed (an eager draft extend), ordering the stream after it."""
        eh, self._eh = self._eh, None
        if eh is not None:
            self.device_module.current_stream().wait_event(eh[3])

    def issue_early_hidden(self, src: Optional[torch.Tensor]) -> None:
        """SGLANG_Q38_EAGER_EH: copy this round's verify hidden states into the static input buffer on a side
        stream, ordered after the verify forward. Bitwise the same write as execute()'s copy; any later mismatch
        (another source object, an in-place edit, other rows) makes execute() copy again after the event. Called
        every non-idle verify round, so a token never outlives its round's draft extend."""
        self.drop_early_hidden()
        buf = self.buffers.hidden_states
        if (
            src is None
            or buf is None
            or not src.is_cuda
            or src.is_inference()  # keeps no _version for execute()'s hit check
            or src.dim() != 2
            or src.shape[1] != buf.shape[1]
            or not 0 < src.shape[0] <= buf.shape[0]
            or self.device_module.is_current_stream_capturing()
        ):
            return
        if self._eh_stream is None:
            self._eh_stream = self.device_module.Stream(device=src.device)
        side = self._eh_stream
        side.wait_stream(self.device_module.current_stream())
        n = src.shape[0]
        with self.device_module.stream(side):
            buf[:n].copy_(src)
            event = self.device_module.Event()
            event.record(side)
        src.record_stream(side)
        self._eh = (src, src._version, n, event)

    def execute(
        self,
        forward_batch: ForwardBatch,
        select_index: torch.Tensor,
        *,
        inputs_staged: bool = False,
        g4=None,
        g5=None,
    ):
        """``inputs_staged`` (greedy draft fast path): the post-verify graph already wrote this
        unpadded batch's inputs, hidden rows included, into the static buffers. ``g4`` (GLUE4
        greedy draft fast path): the post-verify graph's staging of the next draft, when that draft may
        run inside this graph."""
        assert forward_batch.out_cache_loc is not None
        self.deepep_adapter.replay()
        buffers = self.buffers
        eh, self._eh = self._eh, None
        if eh is not None:
            self.device_module.current_stream().wait_event(eh[3])

        raw_bs = forward_batch.batch_size
        num_tokens = forward_batch.input_ids.shape[0]
        if self.require_mlp_tp_gather:
            max_num_tokens = max(forward_batch.global_num_tokens_cpu)
            max_batch_size = (
                max_num_tokens // self.captured_req_width
                if self.model_runner.spec_algorithm.is_eagle()
                else max_num_tokens
            )
            bs = self._pad_to_bucket(int(max_batch_size), self.capture_bs)
        else:
            bs = self._pad_to_bucket(raw_bs, self.capture_bs)

        unpadded = bs == raw_bs and bs * self.captured_req_width == num_tokens
        if inputs_staged and not unpadded:
            # the padding fill below would clear inputs that this batch's own fields alias
            raise RuntimeError(
                "PERF-LL rs-d1: staged draft extend inputs for a padded batch"
            )
        if bs * self.captured_req_width != num_tokens:
            buffers.seq_lens.fill_(self.seq_len_fill_value)
            buffers.out_cache_loc.zero_()
            buffers.positions.zero_()
            # Pair with seq_lens fill: padded rows must point at reserved
            # req_pool slot 0 (req_to_token[0, :] is all zeros from init).
            buffers.req_pool_indices.zero_()
            buffers.num_correct_drafts.fill_(self.captured_req_width)
            buffers.num_accept_tokens.fill_(self.captured_req_width)
            buffers.extend_seq_lens.fill_(self.captured_req_width)

        global_filled = False
        e2 = False
        staged = inputs_staged or (
            _GRAPH_INPUTS
            and unpadded
            and self._copy_planned_inputs(
                forward_batch, select_index=select_index, raw_bs=raw_bs
            )
        )
        if not staged:
            # Batch the small per-field device copies into a grouped foreach copy
            # (one foreach call per dtype pair) to cut launch overhead. hidden_states
            # is handled separately below (see note), and seq_lens_cpu is handled
            # further down since it lives on host.
            copy_dsts = [
                buffers.input_ids[:num_tokens],
                buffers.seq_lens[:raw_bs],
                buffers.out_cache_loc[:num_tokens],
                buffers.positions[:num_tokens],
                buffers.req_pool_indices[:raw_bs],
            ]
            copy_srcs = [
                forward_batch.input_ids,
                forward_batch.seq_lens,
                forward_batch.out_cache_loc,
                forward_batch.positions,
                forward_batch.req_pool_indices,
            ]
            if self.model_runner.model_config.model_is_mrope:
                if (
                    bs * self.captured_req_width != num_tokens
                    or forward_batch.mrope_positions is None
                ):
                    buffers.mrope_positions.zero_()
                if forward_batch.mrope_positions is not None:
                    copy_dsts.append(buffers.mrope_positions[:, :num_tokens])
                    copy_srcs.append(forward_batch.mrope_positions)
            if forward_batch.extend_seq_lens is not None:
                copy_dsts.append(buffers.extend_seq_lens[:raw_bs])
                copy_srcs.append(forward_batch.extend_seq_lens)
            else:
                buffers.extend_seq_lens[:raw_bs].fill_(self.captured_req_width)
            if forward_batch.spec_info.num_correct_drafts is not None:
                copy_dsts.append(buffers.num_correct_drafts[:raw_bs])
                copy_srcs.append(forward_batch.spec_info.num_correct_drafts)
                copy_dsts.append(buffers.num_accept_tokens[:raw_bs])
                copy_srcs.append(forward_batch.spec_info.num_accept_tokens)
            copy_dsts.append(buffers.select_index[:raw_bs])
            copy_srcs.append(select_index)
            # L44: constant writes become fields of this grouped copy — the track
            # index zeroing (a memset) and the two global-count fills below.
            track_zero = None
            if (
                _SPEC_GLUE
                and buffers.mamba_track_indices is not None
                and forward_batch.mamba_track_indices is None
            ):
                track = buffers.mamba_track_indices[:bs]
                track_zero = spec_glue.const_like(track, 0)
            if track_zero is None:
                refresh_track_indices(
                    buffers.mamba_track_indices,
                    forward_batch.mamba_track_indices,
                    raw_bs=raw_bs,
                    bs=bs,
                    copy_dsts=copy_dsts,
                    copy_srcs=copy_srcs,
                )
            else:
                copy_dsts.append(track)
                copy_srcs.append(track_zero)
            if _SPEC_GLUE and self.require_gathered_buffer:
                pairs = [
                    (buffers.global_num_tokens_gpu, bs * self.captured_req_width),
                    (buffers.global_num_tokens_for_logprob_gpu, bs),
                ]
                pairs = [(buf, spec_glue.const_like(buf, v)) for buf, v in pairs]
                if all(src is not None for _, src in pairs):
                    copy_dsts += [dst for dst, _ in pairs]
                    copy_srcs += [src for _, src in pairs]
                    global_filled = True
            # SGLANG_Q38_EAGER2_R1 (read per call): this copy and the QSA extend metadata below as one launch
            e2 = _eager2.R1
            if e2:
                _eager2.begin("R1")
            if not (e2 and _eager2.defer_copy(copy_dsts, copy_srcs)):
                _grouped_foreach_copy_(copy_dsts, copy_srcs)
        elif is_sm107_tep():
            # Rubin TEP: the inputs are staged, so the region holds only the QSA extend metadata (layout + row
            # metadata as one launch)
            e2 = True
            _eager2.begin("R1")
        if host_trace.ENABLED:
            host_trace.mark(host_trace.EXA)

        # hidden_states is large + contiguous: copy_() uses the cudaMemcpyAsync
        # DMA engine; foreach would force the ~3x slower compute-kernel copy.
        if (
            not staged
            and buffers.hidden_states is not None
            and forward_batch.spec_info.hidden_states is not None
            and forward_batch.spec_info.hidden_states.shape[1]
            == buffers.hidden_states.shape[1]
        ):
            src = forward_batch.spec_info.hidden_states
            hit = (
                eh is not None
                and src is eh[0]
                and src._version == eh[1]
                and num_tokens == eh[2]
            )
            if not hit:
                buffers.hidden_states[:num_tokens].copy_(src)
            if eh is not None:
                _EH_STATS[0 if hit else 1] += 1
                if _EH_STATS[0 if hit else 1] == 1:
                    logger.info("Draft extend hidden-state reuse %s: rows=%d", "hit" if hit else "miss", num_tokens)

        # TODO(ch-wan): support num_token_non_padded
        if self.require_gathered_buffer and not global_filled:
            buffers.global_num_tokens_gpu.fill_(bs * self.captured_req_width)
            buffers.global_num_tokens_for_logprob_gpu.fill_(bs)

        if forward_batch.seq_lens_cpu is not None:
            if bs != raw_bs:
                buffers.seq_lens_cpu.fill_(self.seq_len_fill_value)
            buffers.seq_lens_cpu[:raw_bs].copy_(forward_batch.seq_lens_cpu)

        if forward_batch.extend_seq_lens_cpu is not None:
            self.extend_seq_lens_cpu[:raw_bs] = forward_batch.extend_seq_lens_cpu
        else:
            self.extend_seq_lens_cpu[:raw_bs] = [self.captured_req_width] * raw_bs
        if bs > raw_bs:
            self.extend_seq_lens_cpu[raw_bs:bs] = [self.captured_req_width] * (
                bs - raw_bs
            )
        forward_batch.spec_info.extend_seq_lens_cpu = list(
            self.extend_seq_lens_cpu[:bs]
        )
        forward_batch.spec_info.extend_seq_lens_tensor = buffers.extend_seq_lens[:bs]

        if bs != raw_bs:
            forward_batch.spec_info.positions = buffers.positions[:num_tokens]
            forward_batch.spec_info.num_correct_drafts = buffers.num_correct_drafts[:bs]
            forward_batch.spec_info.num_accept_tokens = buffers.num_accept_tokens[:bs]

        from types import SimpleNamespace

        seq_lens_sum = forward_batch.seq_lens_sum
        if seq_lens_sum is not None:
            seq_lens_sum = seq_lens_sum + (bs - raw_bs) * self.seq_len_fill_value
        fb_view = SimpleNamespace(
            batch_size=bs,
            forward_mode=self.forward_mode,
            input_ids=getattr(forward_batch, "input_ids", None),
            req_pool_indices=buffers.req_pool_indices,
            seq_lens=buffers.seq_lens,
            seq_lens_sum=seq_lens_sum,
            # Mirror absence must survive replay (stale buffer defeats None-guards).
            seq_lens_cpu=(
                None if forward_batch.seq_lens_cpu is None else buffers.seq_lens_cpu
            ),
            max_seq_len_host=getattr(forward_batch, "max_seq_len_host", None),
            encoder_lens=None,
            out_cache_loc=buffers.out_cache_loc[:num_tokens],
            out_cache_loc_virtual=forward_batch.out_cache_loc_virtual,
            iteration_ids=forward_batch.iteration_ids,
            iteration_cols=forward_batch.iteration_cols,
            out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),
            # Virtual input stays separate from the backend's physical buffer.
            mamba_track_indices=track_indices(buffers.mamba_track_indices, bs),
            spec_info=forward_batch.spec_info,
        )
        g5x = None
        if g5 is None and inputs_staged and g4 is not None and unpadded and bs == 1:
            from sglang.srt.speculative import g5_compose

            # GLUE5 modes 4 / 6: this draft extend's launch as one parent graph
            m = g5_compose.at_extend()
            g5x = self.g5_key() if m else None
            comp = None if g5x is None else self.g5_composed(None, None, g5x)
            if comp is None:
                g5x = None
                g5_compose.STATS["miss"] += bool(m)
            m4 = m == "4" and g5x is not None
        if g5 is None and not (g5x is not None and m4):
            self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)
        else:
            # GLUE5: the composed launch ran this metadata; keep only the host side here
            from sglang.srt.speculative.g5_compose import Skip

            with Skip():
                self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)
            if Skip.dropped < 1:
                raise RuntimeError("GLUE5: the draft extend metadata took a path the composed graph lacks")
        if e2:
            _eager2.end()
        if host_trace.ENABLED:
            host_trace.mark(host_trace.EXB)

        # Draft extend is the last shared reader. UNKNOWN must discard any
        # earlier phase's event so the scheduler uses its whole-forward fence.
        self.model_runner.shared_read_done_event = None
        shared_read_ends = self.draft_extend_attn_backend.shared_read_ends(
            self.forward_mode
        )
        if shared_read_ends is SharedReadEnds.PRE_REPLAY:
            self._publish_read_done(in_graph=False)

        self.raw_bs = raw_bs
        self.bs = bs
        shape_key = self._make_graph_key(
            bs, attention_variant=self._resolve_attention_variant(forward_batch, bs)
        )
        mkey = None
        if g4 is not None and unpadded and bs == 1 and self._g4_keys:
            from dataclasses import replace

            mkey = replace(shape_key, variant_label="g4m")
            mkey = mkey if mkey in self._g4_keys else None
        if g5 is not None or g5x is not None:
            if mkey != (g5 if g5 is not None else g5x):
                raise RuntimeError(f"GLUE5: composed key {g5 or g5x} but this round takes {mkey}")
        elif mkey is not None and inputs_staged and self._g5_meta is None and not self._g5_meta_refused:
            self._g5_capture_meta(fb_view)
        if self._q10_keys and mkey is not None and forward_batch.sampling_info.is_all_greedy:
            # Q10H2: the merged draft is the sampled variant; an all-greedy RS round drafts with the greedy one
            mkey = None
        if self._q10_keys:
            if shape_key in self._q10_keys:
                # Q10B1 SDS: this graph draws d1 from the batch's (top_k, temperature) rows; Q10H2 with a merged
                # (GLUE4) key: the next draft in it reads the draft runner's rows too, in the same launch
                si = forward_batch.sampling_info
                dsts = [self._q10_buf[0][:raw_bs], self._q10_buf[1][:raw_bs]]
                srcs = [si.top_ks[:raw_bs], si.temperatures[:raw_bs]]
                if mkey is not None:
                    d = self.eagle_worker.cuda_graph_runner
                    dsts += [d.top_ks[:raw_bs], d.temperatures[:raw_bs]]
                    srcs = srcs * 2
                torch._foreach_copy_(dsts, srcs)
        with device_timer_ctx(self.model_runner.device_timer, "eagle_draft_extend"):
            if g5 is not None or g5x is not None:
                # GLUE5: the composed launch ran (or runs here) this draft extend and the next draft
                if g5x is not None:
                    comp.launch()
                    g5_compose.STATS["hit"] += 1
                    n = g5_compose.STATS["hit"]
                    if n in (1, 100) or n % 4000 == 0:
                        logger.info("Composed graphs at draft extend: hit %d miss %d", n, g5_compose.STATS["miss"])
                out, draft_out = self.backend._outputs[mkey]
                self.eagle_worker.cuda_graph_runner.g4_stash(g4, draft_out)
            elif mkey is None:
                out = self._replay_graph(shape_key, forward_batch)
            else:
                # GLUE4: the next round's draft ran inside; draft() takes its outputs when that round is staged
                out, draft_out = self._replay_graph(mkey, forward_batch)
                self.eagle_worker.cuda_graph_runner.g4_stash(g4, draft_out)

        # This runner has no in-graph read-done marker. A later event is safe;
        # an event before replay cannot cover metadata reads inside the graph.
        if shared_read_ends in (SharedReadEnds.IN_REPLAY, SharedReadEnds.POST_REPLAY):
            self._publish_read_done(in_graph=False)

        full_frames = self._q38_full_tails.get(shape_key) if raw_bs == bs == 1 else None
        out = LogitsProcessorOutput(
            # None when the megakernel's draft_extend kept the logits
            next_token_logits=(
                None
                if out.next_token_logits is None
                else out.next_token_logits[:raw_bs]
            ),
            # CUDA graph replay reuses its captured output storage. These states
            # survive into the next draft step, so detach them from that buffer.
            hidden_states=(
                out.hidden_states[:raw_bs]
                if self.keep_hidden_in_place or full_frames
                else out.hidden_states[:raw_bs].clone()
            ),
            q38c_draft_top1=(
                self._q38c_extend_top1.get(shape_key) if raw_bs == bs == 1 else None
            ),
            next_token_topk_ids=(
                None
                if out.next_token_topk_ids is None
                else out.next_token_topk_ids[:raw_bs]
            ),
            q10_sds=(
                None
                if getattr(out, "q10_sds", None) is None
                else (out.q10_sds[0][:raw_bs], out.q10_sds[1][:raw_bs])
            ),
        )
        out.q38_prepared_frames = full_frames
        return out
