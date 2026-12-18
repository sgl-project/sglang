from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.kernels.ops.speculative import eager2_prep as _eager2
from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import (
    megakernel_graph_variants,
    megakernel_variant_sizes,
)
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    deployment_attn_dp_size,
    is_sm107_tep,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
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
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_utils import get_draft_recurrent_hidden_state_spec
from sglang.srt.speculative.spec_utils import resolve_num_tokens_per_req
from sglang.srt.utils import (
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_sync,
    require_mlp_tp_gather,
)
from sglang.srt.utils import host_trace
from sglang.srt.utils.async_probe import maybe_detect_nan, maybe_detect_oob
from sglang.srt.utils.device_timer import device_timer_ctx

if TYPE_CHECKING:
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

_GREEDY_VARIANT = "greedy"
logger = logging.getLogger(__name__)


class G4Refused(RuntimeError):
    """GLUE4: a merged draft-extend + draft capture that cannot hold; raised in its first warmup."""


_GRAPH_INPUTS = envs.SGLANG_PERFLL_HOST_GRAPH_INPUTS.get()
# SGLANG_Q38_SPEC_FEWER_LAUNCHES: bitwise-safe launch removals (L70 bundle)
import os as _os
_SPEC_FEWER_LAUNCHES = _os.environ.get("SGLANG_Q38_SPEC_FEWER_LAUNCHES", "0") == "1"

_SPEC_GLUE = _os.environ.get("SGLANG_Q38_SPEC_GLUE", "0").lower() in ("1", "true", "yes")
if _SPEC_GLUE:
    from sglang.kernels.ops.memory import spec_glue
# Q10H2: largest batch whose draft probs stack into the static buffer the post-verify graphs read in place
_H2_MAX_BS = 8


@dataclass
class EagleDraftInputBuffers(ForwardInputBuffers):
    input_ids: torch.Tensor
    req_pool_indices: torch.Tensor
    out_cache_loc: torch.Tensor
    positions: torch.Tensor
    mrope_positions: torch.Tensor
    rids_int: Optional[torch.Tensor]
    bootstrap_room_ids_int: Optional[torch.Tensor]
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    extend_seq_lens: torch.Tensor
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    draft_probs: Optional[torch.Tensor]
    sampling_seed: Optional[torch.Tensor]
    hidden_states: Optional[torch.Tensor]
    global_num_tokens_gpu: Optional[torch.Tensor]
    global_num_tokens_for_logprob_gpu: Optional[torch.Tensor]
    dsa_seed_topk: Optional[torch.Tensor] = None


def _same_storage(src: Optional[torch.Tensor], buf: torch.Tensor) -> bool:
    """Whether ``src`` is ``buf``'s leading rows already (draft_extend wrote them in place,
    SGLANG_PERFLL_STEP5A), so copying it in would copy a buffer onto itself."""
    return src is not None and src.data_ptr() == buf.data_ptr()


def _topk_in_place(spec_info, buffers) -> bool:
    """Whether both top-1 inputs are the runner's buffers already (they are copied together)."""
    return _same_storage(spec_info.topk_index, buffers.topk_index) and _same_storage(
        spec_info.topk_p, buffers.topk_p
    )


# the draft inputs a staged round takes from the previous post-verify graph (SGLANG_PERFLL_STEP2=3)
_STAGED_INPUTS = frozenset({"seq_lens", "out_cache_loc", "positions", "mrope_positions"})


def _private_inputs() -> frozenset:
    """The draft inputs written outside this runner's own fill, kept out of the shared pool:
    SGLANG_PERFLL_STEP2=3's staged inputs and the request slots a staged round keeps, and
    SGLANG_PERFLL_STEP5A's top-1 / hidden rows that draft_extend writes in place."""
    private = set()
    if envs.SGLANG_PERFLL_STEP2.get() >= 3:
        private |= _STAGED_INPUTS | {"req_pool_indices"}
    if envs.SGLANG_PERFLL_STEP5A.get():
        private |= {"topk_p", "topk_index", "hidden_states"}
    return frozenset(private)


class EAGLEDraftCudaGraphRunner(DecodeCudaGraphRunner):
    """EAGLE draft cuda-graph runner.

    Subclasses DecodeCudaGraphRunner to inherit the outer capture
    loop (capture()), bucket-padding helper (_pad_to_bucket),
    and the backend-driven capture/replay scaffolding. EAGLE-specific
    bits — buffer dataclass, dummy ForwardBatch construction in
    capture_one_shape, replay output unwrap, and can_run_graph — are
    overridden.

    EAGLE does not call DecodeCudaGraphRunner.__init__ (that init
    sets up many decode-only fields like SWA/encoder-decoder/MLA-aware
    state). Instead it sets up its own state directly while making sure
    the parent's capture() / backend contract is satisfied.
    """

    def __init__(
        self,
        eagle_worker: EagleDraftWorker,
        *,
        draft_attn_backend=None,
        speculative_num_steps: Optional[int] = None,
    ):
        # Parse args
        self.eagle_worker = eagle_worker
        if not hasattr(eagle_worker, "model_runner"):
            # V2: EagleDraftWorker
            self.model_runner = model_runner = eagle_worker.draft_runner
        else:
            self.model_runner = model_runner = eagle_worker.model_runner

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
        self.topk = get_spec().speculative_eagle_topk
        self.draft_attn_backend = draft_attn_backend or model_runner.draft_attn_backend

        # Patch_model in parent's capture() needs an attn_backend reference.
        # EAGLE doesn't use it (capture_one_shape calls draft_forward instead),
        # but the field must exist.
        self.attn_backend = self.draft_attn_backend

        # Disable parent paths that don't apply to EAGLE.
        self.compile_bs = []  # disables patch_model torch.compile wrapping
        self.enable_pdmux = False
        self.record_nolora_graph = False
        self.is_dllm = False

        self.deepep_adapter = DeepEPCudaGraphRunnerAdapter()

        # Capture-time globals required by parent's capture_one_shape signature.
        self.capture_forward_mode = ForwardMode.DECODE
        self.capture_hidden_mode = CaptureHiddenMode.LAST

        # Bucket sizes
        self.capture_bs, _ = get_batch_sizes_to_capture(model_runner)
        # Static capture width.
        self.captured_req_width = resolve_num_tokens_per_req(phase="draft_decode")
        self.max_bs = max(self.capture_bs)
        self.max_num_token = self.max_bs * self.captured_req_width

        # Attention backend init
        self.draft_attn_backend.init_cuda_graph_state(self.max_bs, self.max_num_token)
        self.seq_len_fill_value = self.draft_attn_backend.attn_backends[
            0
        ].get_cuda_graph_seq_len_fill_value()
        self.extend_seq_lens_cpu = [self.seq_len_fill_value] * self.max_bs

        if self.enable_torch_compile:
            set_torch_compile_config()

        # Static buffers
        with torch.device(model_runner.device):
            input_ids = torch.zeros((self.max_num_token,), dtype=torch.int64)
            req_pool_indices = torch.zeros((self.max_bs,), dtype=torch.int64)
            out_cache_loc = torch.zeros(
                (self.max_num_token * self.speculative_num_steps,),
                dtype=self._cache_loc_dtype(),
            )
            positions = torch.zeros((self.max_num_token,), dtype=torch.int64)
            mrope_positions = torch.zeros((3, self.max_num_token), dtype=torch.int64)
            rids_int = (
                torch.zeros((self.max_bs,), dtype=torch.int64)
                if envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get()
                else None
            )
            bootstrap_room_ids_int = (
                torch.full((self.max_bs,), -1, dtype=torch.int64)
                if envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get()
                else None
            )
            seq_lens = torch.full(
                (self.max_bs,), self.seq_len_fill_value, dtype=torch.int64
            )
            extend_seq_lens = torch.ones((self.max_bs,), dtype=torch.int32)
            topk_p = torch.zeros((self.max_bs, self.topk), dtype=torch.float32)
            topk_index = torch.zeros((self.max_bs, self.topk), dtype=torch.int64)
            draft_probs = (
                torch.zeros(
                    (self.max_bs, self.model_runner.model_config.vocab_size),
                    dtype=torch.float32,
                )
                if get_spec().speculative_use_rejection_sampling
                else None
            )
            sampling_seed = (
                torch.zeros((self.max_bs,), dtype=torch.int64)
                if get_exec().deterministic.enable_deterministic_inference
                and get_spec().speculative_use_rejection_sampling
                else None
            )
            _hidden_size, _hidden_dtype = get_draft_recurrent_hidden_state_spec(
                model_runner
            )
            hidden_states = (
                torch.zeros(
                    (self.max_bs, _hidden_size),
                    dtype=_hidden_dtype,
                )
                if _hidden_size is not None
                else None
            )

            self.temperatures = torch.ones((self.max_bs, 1), dtype=torch.float)
            # Real per-request top_k, for the same reason temperatures are
            # carried: the draft proposal cannot tell a greedy request from a
            # T=1 one by temperature alone, because SamplingParams rewrites
            # temperature 0 to temperature=1.0 with top_k=1.
            # TOP_K_ALL, not -1: -1 is not a top_k this pipeline ever carries
            # (SamplingParams rewrites it), and it would read as top_k <= 1, i.e.
            # greedy, for the padded rows and for a run that never copies in.
            self.top_ks = torch.full((self.max_bs,), TOP_K_ALL, dtype=torch.int32)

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

        seq_lens_cpu = torch.full(
            (self.max_bs,), self.seq_len_fill_value, dtype=torch.int64, device="cpu"
        )

        dsa_seed_topk = (
            torch.zeros(
                (self.max_bs, self.eagle_worker.dsa_seed_topk_width),
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.eagle_worker.seed_dsa_topk_from_draft_extend
            else None
        )

        self.buffers = EagleDraftInputBuffers(
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            out_cache_loc=out_cache_loc,
            positions=positions,
            mrope_positions=mrope_positions,
            rids_int=rids_int,
            bootstrap_room_ids_int=bootstrap_room_ids_int,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=draft_probs,
            sampling_seed=sampling_seed,
            hidden_states=hidden_states,
            global_num_tokens_gpu=global_num_tokens_gpu,
            global_num_tokens_for_logprob_gpu=global_num_tokens_for_logprob_gpu,
            dsa_seed_topk=dsa_seed_topk,
        )
        # Inputs written outside this runner's fill stay private: the process-wide pool would
        # alias them to the draft extend's same-named buffers, which its replay refills in between.
        self.buffers.share_buffers(exclude=_private_inputs())
        # Q10H2 (SGLANG_Q10_SDS booted on, rejection sampling): the draft forward stacks its proposal distributions
        # into this static buffer (not the graph pool, not shared), so the worker needs no clone and the post-verify
        # graphs read it in place; batch sizes up to _H2_MAX_BS take it
        self._h2_probs = None
        if get_spec().speculative_use_rejection_sampling and envs.SGLANG_Q10_SDS.get():
            self._h2_probs = torch.zeros(
                (
                    min(self.max_bs, _H2_MAX_BS),
                    self.speculative_num_steps,
                    self.model_runner.model_config.vocab_size,
                ),
                dtype=torch.float32,
                device=model_runner.device,
            )
        # (raw_bs, field mask) -> (destination views, copy plan); None once refused.
        self._planned_inputs = {}
        # Capture-owned storage: no reuse across graph variants or requests.
        self._q38_step_fold_slots = {}
        self._q38_full_frames = {}
        # the batch sizes whose graphs run the draft megakernel's draft_loop, captured
        # once per label of the graph variants it offers this runner
        self.megakernel = eagle_worker.megakernel
        self.megakernel_served = (
            frozenset()
            if self.megakernel is None
            else self.megakernel.bind_draft_graphs(self)
        )
        self.attention_graph_variants = megakernel_graph_variants(
            model_runner.model, "draft_loop", batch_sizes=self.megakernel_served
        )
        self.attention_variant_sizes = megakernel_variant_sizes(
            self.attention_graph_variants, self.megakernel_served
        )
        # Merged draft: the bs-1 draft body the draft-extend runner captures behind its own
        # forward, the outputs of the last such run with the staging they were drafted from, and hit counts
        self._g4_body = None
        self._g4_stash = None
        self._g4_counts = [0, 0]

        self.backend = resolve_decode_backend(self)

        # Capture
        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(
                f"Capture cuda graph failed: {e}\n{CUDA_GRAPH_CAPTURE_FAILED_MSG}"
            )

        # Metadata glue graph is intentionally not used for the EAGLE draft
        # runner.  FlashInferMLAMultiStepDraftBackend.init_forward_metadata_out_graph
        # re-plans the per-step CUDA-graph wrappers that were already captured
        # (decode_cuda_graph_metadata dict entries).  Capturing that re-plan
        # into a secondary glue graph would corrupt the wrapper's internal GPU
        # state on replay.  The main decode runner (DecodeCudaGraphRunner) is
        # where the glue graph saves latency; draft metadata is cheaper and
        # already amortised over speculative_num_steps.
        self._metadata_glue = None

    def _replay_graph(self, shape_key, forward_batch):
        with self.model_context():
            return self.backend.replay(shape_key, forward_batch)

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------
    def _cache_loc_dtype(self):
        return torch.int64

    def _make_graph_key(
        self, bs, stream_idx=None, variant_label=None, attention_variant=None
    ):
        # EAGLE doesn't use stream_idx; variant_label is _GREEDY_VARIANT or None.
        return ShapeKey(
            size=bs, variant_label=variant_label, attention_variant=attention_variant
        )

    def _sampling_variant(self, forward_batch: ForwardBatch) -> Optional[str]:
        # Under rejection sampling an all-greedy batch replays the graph that
        # skips the draft proposal distribution (see draft_forward).
        if (
            get_spec().speculative_use_rejection_sampling
            and forward_batch.sampling_info is not None
            and forward_batch.sampling_info.is_all_greedy
        ):
            return _GREEDY_VARIANT
        return None

    # -----------------------------------------------------------------
    # can_run_graph
    # -----------------------------------------------------------------
    def can_run_graph(self, forward_batch: ForwardBatch):
        if self._q38_full_frames and forward_batch.mm_input_embeds is not None:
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

        if self.require_mlp_tp_gather:
            # Raw sync values are per-rank request counts on decode-family rounds.
            cuda_graph_bs = max(forward_batch.original_global_num_tokens_cpu)
        else:
            cuda_graph_bs = forward_batch.batch_size

        is_bs_supported = (
            self.backend.can_run(
                forward_batch,
                self._make_graph_key(
                    cuda_graph_bs,
                    variant_label=self._sampling_variant(forward_batch),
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
                is_bs_supported
                and forward_batch.can_run_decode_cuda_graph
                and forward_batch.can_run_dp_draft_cuda_graph
            )

        return is_bs_supported

    # -----------------------------------------------------------------
    # Capture (per-shape)
    # -----------------------------------------------------------------
    def capture_one_shape(
        self,
        size: int,
        forward: Callable,
        stream_idx: Optional[int] = None,
        variant_label: Optional[str] = None,
        attention_variant: Optional[str] = None,
    ):
        num_seqs = size  # EAGLE legacy name
        buffers = self.buffers
        from sglang.kernels.ops.speculative.draft_full_inputs import make_frame

        frame = make_frame(
            self.model_runner.model, buffers, self.speculative_num_steps,
            eligible=(size == 1 and self.topk == 1 and self.captured_req_width == 1
                      and not get_spec().speculative_use_rejection_sampling
                      and not self.require_gathered_buffer
                      and self.eagle_worker.hot_token_id is None
                      and size not in self.megakernel_served),
        )
        if frame is not None:
            buffers = frame.buffers
            self._q38_full_frames[self._make_graph_key(
                size, variant_label=variant_label, attention_variant=attention_variant
            )] = frame
        num_tokens = num_seqs * self.captured_req_width

        # Graph inputs
        req_pool_indices = buffers.req_pool_indices[:num_seqs]
        seq_lens = buffers.seq_lens[:num_seqs]
        seq_lens_cpu = buffers.seq_lens_cpu[:num_seqs]
        extend_seq_lens = buffers.extend_seq_lens[:num_seqs]
        extend_seq_lens_cpu = self.extend_seq_lens_cpu[:num_seqs]
        out_cache_loc = buffers.out_cache_loc[: num_tokens * self.speculative_num_steps]
        positions = buffers.positions[:num_tokens]
        mrope_positions = buffers.mrope_positions[:, :num_tokens]
        rids_int = buffers.rids_int[:num_seqs] if buffers.rids_int is not None else None
        bootstrap_room_ids_int = (
            buffers.bootstrap_room_ids_int[:num_seqs]
            if buffers.bootstrap_room_ids_int is not None
            else None
        )
        hidden_states = (
            buffers.hidden_states[:num_seqs]
            if buffers.hidden_states is not None
            else None
        )
        topk_p = buffers.topk_p[:num_seqs]
        topk_index = buffers.topk_index[:num_seqs]
        draft_probs = (
            buffers.draft_probs[:num_seqs] if buffers.draft_probs is not None else None
        )

        if self.require_mlp_tp_gather:
            global_num_tokens_cpu = [num_tokens] * self.attn_dp_size
        elif self.require_attn_tp_gather:
            global_num_tokens_cpu = [num_tokens]
        else:
            global_num_tokens_cpu = None

        if global_num_tokens_cpu is not None:
            global_dp_buffer_len = sum(global_num_tokens_cpu)
            num_tokens_tensor = torch.tensor(
                global_num_tokens_cpu,
                dtype=torch.int32,
                device=buffers.input_ids.device,
            )
            buffers.global_num_tokens_gpu.copy_(num_tokens_tensor)
            buffers.global_num_tokens_for_logprob_gpu.copy_(num_tokens_tensor)
            global_num_tokens = buffers.global_num_tokens_gpu
            global_num_tokens_for_logprob = buffers.global_num_tokens_for_logprob_gpu
        else:
            global_dp_buffer_len = None
            global_num_tokens = None
            global_num_tokens_for_logprob = None

        capture_mode = (
            CaptureHiddenMode.NULL
            if self.model_runner.spec_algorithm.is_standalone()
            else CaptureHiddenMode.LAST
        )
        spec_info = EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=draft_probs,
            hidden_states=hidden_states,
            capture_hidden_mode=capture_mode,
        )
        if buffers.dsa_seed_topk is not None:
            spec_info.dsa_topk_indices = buffers.dsa_seed_topk[:num_seqs]

        sampling_info = SamplingBatchInfo(
            temperatures=self.temperatures[:num_seqs],
            top_ps=torch.ones((num_seqs,), dtype=torch.float),
            top_ks=self.top_ks[:num_seqs],
            min_ps=torch.zeros((num_seqs,), dtype=torch.float),
            is_all_greedy=False,
            is_any_greedy=False,
            need_top_p_sampling=False,
            need_top_k_sampling=False,
            need_min_p_sampling=False,
            vocab_size=self.model_runner.model_config.vocab_size,
            sampling_seed=(
                self.buffers.sampling_seed[:num_seqs]
                if self.buffers.sampling_seed is not None
                else None
            ),
        )

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=num_seqs,
            input_ids=None,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens.sum().item(),
            return_logprob=False,
            positions=positions,
            mrope_positions=mrope_positions,
            global_num_tokens_gpu=global_num_tokens,
            global_num_tokens_for_logprob_gpu=global_num_tokens_for_logprob,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            global_dp_buffer_len=global_dp_buffer_len,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=spec_info,
            sampling_info=sampling_info,
            rids_int=rids_int,
            bootstrap_room_ids_int=bootstrap_room_ids_int,
            capture_hidden_mode=(
                spec_info.capture_hidden_mode if spec_info else CaptureHiddenMode.NULL
            ),
        )
        self.model_runner.runner_ids.bind_runner_slots(forward_batch)
        from sglang.kernels.ops.speculative.draft_step_fold import make_fold_slots

        fold_slots = (
            make_fold_slots(self.model_runner.model, num_seqs, self.speculative_num_steps)
            if self.topk == 1 and self.captured_req_width == 1
            else None
        )
        self._q38_step_fold_slots[(size, stream_idx, variant_label, attention_variant)] = fold_slots
        forward_batch._q38_step_fold_slots = fold_slots
        # Q10H2: draft_forward stacks into it when SGLANG_Q10_SDS is on for the arm being captured
        forward_batch._q10h2_probs_out = (
            self._h2_probs[:num_seqs]
            if self._h2_probs is not None and num_seqs <= self._h2_probs.shape[0]
            else None
        )
        forward_batch._q38_full_frame = frame
        served = num_seqs in self.megakernel_served

        def run_once():
            self.draft_attn_backend.init_forward_metadata_in_graph(forward_batch)

            forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
            set_dp_buffer_len(
                global_dp_buffer_len,
                num_tokens,
                forward_batch.dp_padding_mode.is_max_len(),
                global_num_tokens_cpu,
            )
            set_is_extend_in_batch(False)
            if served:
                # leaves positions as they are, so nothing is subtracted after it
                return self.megakernel.run_draft_loop(
                    runner=self, forward_batch=forward_batch
                )

            output_cache_loc_backup = forward_batch.out_cache_loc
            hidden_states_backup = forward_batch.spec_info.hidden_states
            dsa_topk_indices_backup = forward_batch.spec_info.dsa_topk_indices

            # The last draft finalize may restore the positions itself
            forward_batch._g3_restore_ok, forward_batch._g3_pos_restored = True, False
            ret = self.eagle_worker.draft_forward(forward_batch)
            restored = forward_batch._g3_pos_restored
            forward_batch._g3_restore_ok = forward_batch._g3_pos_restored = False

            forward_batch.out_cache_loc = output_cache_loc_backup
            forward_batch.spec_info.hidden_states = hidden_states_backup
            forward_batch.spec_info.dsa_topk_indices = dsa_topk_indices_backup
            if not restored:
                forward_batch.positions.sub_(self.eagle_worker.speculative_num_steps - 1)
            return ret

        with forward_context(
            ForwardContext(attn_backend=self.draft_attn_backend),
            forward_batch=forward_batch,
        ):
            self.draft_attn_backend.init_forward_metadata_out_graph(
                forward_batch, in_capture=True
            )
            # The capture batch is planned here (out-of-forward), so the
            # per-step forwards inside draft_forward must not re-plan.
            forward_batch.mark_forward_metadata_ready()
            self.deepep_adapter.capture(is_extend_in_batch=False)
            post_warmup_hook = getattr(
                self.draft_attn_backend, "on_after_cuda_graph_warmup", None
            )
            maybe_flashinfer_autotune_speculative_draft(
                self,
                run_once,
                post_warmup_hook=post_warmup_hook,
                run_lm_head=True,
            )
            variants = (
                (None, _GREEDY_VARIANT)
                if get_spec().speculative_use_rejection_sampling
                else (None,)
            )
            for variant in variants:
                sampling_info.is_all_greedy = variant == _GREEDY_VARIANT
                self.backend.capture_one(
                    self._make_graph_key(
                        num_seqs,
                        variant_label=variant,
                        attention_variant=attention_variant,
                    ),
                    run_once,
                    capture_inputs=None,
                    post_warmup_hook=post_warmup_hook,
                )
        if (
            num_seqs == 1
            and not served
            and frame is None
            and (variants == (None,) or self._h2_probs is not None)
            and attention_variant is None
        ):
            # Q10H2: under rejection sampling the merged draft is the sampled variant (g4_parts().run)
            self._g4_body = (run_once, forward_batch, post_warmup_hook)

    # -----------------------------------------------------------------
    # Merged draft: the next round's draft inside this round's draft-extend graph (bs 1)
    # -----------------------------------------------------------------
    def g4_refusal(self) -> Optional[str]:
        if self._g4_body is None:
            return "no plain bs-1 draft graph (rejection sampling, full frame, megakernel or attention variant)"
        if self.megakernel is not None or self.model_runner.canary_manager is not None:
            return "draft megakernel or KV canary"
        if self.buffers.dsa_seed_topk is not None or self.require_gathered_buffer:
            return "DSA seed or gathered DP buffers"
        if self.buffers.rids_int is not None or self.buffers.bootstrap_room_ids_int is not None:
            return "rid / bootstrap inputs"
        if (
            self.buffers.draft_probs is not None and (self._h2_probs is None or self.buffers.sampling_seed is not None)
        ) or self.buffers.hidden_states is None:
            return "draft probs without the Q10H2 static buffer, seeded rejection sampling, or no hidden input"
        if self.deepep_adapter._captured_deepep_mode is not None or self.pp_size != 1:
            return "DeepEP or pipeline parallel"
        if envs.SGLANG_PERFLL_STEP2.get() < 3:
            return "needs SGLANG_PERFLL_STEP2=3 (staged lengths, write slots and positions)"
        if self.eagle_worker.draft_runner.runner_ids.is_translating:
            return "translated draft KV ids"
        if self._g4_meta_args() is None:
            return "QSA draft metadata has no graph kernel here"
        return None

    def _g4_meta_args(self):
        """The arguments execute's QSA draft-metadata launch uses at bs 1 (QwenSparseMultiStepDraftBackend), or None."""
        be = self.draft_attn_backend
        if type(be).__name__ != "QwenSparseMultiStepDraftBackend" or not be.attn_backends:
            return None
        from sglang.srt.layers.attention.qsa.graph_metadata import prepare_draft_graph_metadata

        seq_lens = self.buffers.seq_lens[:1]
        metadata = tuple(b._cuda_graph_metadata.get((ForwardMode.DECODE, 1)) for b in be.attn_backends)
        first = be.attn_backends[0]
        if any(m is None for m in metadata) or not all(
            b.req_to_token is first.req_to_token
            and b._can_replay_with_gpu_kernels(m, seq_lens)
            and m.indexer_metadata.token_to_kv_pool is metadata[0].indexer_metadata.token_to_kv_pool
            and m.sequence_lengths.numel() == 1
            and m.indexer_metadata.graph_compressed_page_table.shape
            == metadata[0].indexer_metadata.graph_compressed_page_table.shape
            for b, m in zip(be.attn_backends, metadata)
        ):
            return None
        return prepare_draft_graph_metadata(
            metadata, first.req_to_token, metadata[0].indexer_metadata.token_to_kv_pool
        )

    def g4_parts(self):
        """(meta, run, hook) for the merged capture. meta(): execute's QSA draft-metadata launch for the staged
        bs-1 row (pv1's E2 wrote its length, the request slot is in place). run(top1, hidden): the draft forward
        reading the draft extend's top-1 buffers and hidden rows in place of the copies execute would make."""
        from sglang.srt.layers.attention.qsa.graph_metadata import _launch_draft_graph_metadata

        run_once, fb, hook = self._g4_body
        args = self._g4_meta_args()
        rb = self.buffers
        seq_lens, slots = rb.seq_lens[:1], rb.req_pool_indices[:1]

        def meta():
            _launch_draft_graph_metadata(args, seq_lens, slots, 1, 0)

        def run(top1, hidden):
            sp = fb.spec_info
            if (
                top1[0].shape != sp.topk_p.shape or top1[0].dtype != sp.topk_p.dtype
                or top1[1].shape != sp.topk_index.shape or top1[1].dtype != sp.topk_index.dtype
                or hidden.shape != sp.hidden_states.shape or hidden.dtype != sp.hidden_states.dtype
            ):
                raise G4Refused(
                    f"input layout: top1 {tuple(top1[0].shape)}/{tuple(top1[1].shape)} hidden {tuple(hidden.shape)} "
                    f"{hidden.dtype} vs {tuple(sp.topk_p.shape)}/{tuple(sp.topk_index.shape)} "
                    f"{tuple(sp.hidden_states.shape)} {sp.hidden_states.dtype}"
                )
            rs = len(top1) > 2
            if rs and (
                sp.draft_probs is None or top1[2].shape != sp.draft_probs.shape or top1[2].dtype != sp.draft_probs.dtype
            ):
                raise G4Refused(
                    f"draft probs layout: {tuple(top1[2].shape)} {top1[2].dtype} vs "
                    f"{None if sp.draft_probs is None else (tuple(sp.draft_probs.shape), sp.draft_probs.dtype)}"
                )
            saved = sp.topk_p, sp.topk_index, sp.hidden_states
            sp.topk_p, sp.topk_index, sp.hidden_states = top1[0], top1[1], hidden
            if rs:
                # Q10H2: top1 = (q(d1), d1, q) of the SDS extend draw; the sampled variant reads q in place
                saved_rs = sp.draft_probs, fb.sampling_info.is_all_greedy
                sp.draft_probs, fb.sampling_info.is_all_greedy = top1[2], False
            try:
                with forward_context(ForwardContext(attn_backend=self.draft_attn_backend), forward_batch=fb):
                    return run_once()
            finally:
                sp.topk_p, sp.topk_index, sp.hidden_states = saved
                if rs:
                    sp.draft_probs, fb.sampling_info.is_all_greedy = saved_rs

        return meta, run, hook

    def g4_stash(self, next_draft, out) -> None:
        self._g4_stash = (next_draft, out)

    def g4_take(self, staged, forward_batch: ForwardBatch):
        """At draft(): the stashed outputs when they were drafted from this round's staging (the same object
        count_draft handed back), else None; the stash is cleared either way."""
        stash, self._g4_stash = self._g4_stash, None
        if stash is None:
            return None
        if (
            staged is None
            or stash[0] is not staged
            or forward_batch.batch_size != 1
            # Q10H2: the merged draft is the sampled variant; an all-greedy RS round replays the greedy one
            or (self._h2_probs is not None and self._sampling_variant(forward_batch) is not None)
        ):
            self._g4_counts[1] += 1
            return None
        if forward_batch.seq_lens_cpu is not None:
            self.buffers.seq_lens_cpu[:1].copy_(forward_batch.seq_lens_cpu)
        self.raw_bs = self.bs = 1
        self._g4_counts[0] += 1
        n = self._g4_counts[0]
        if n == 1 or n % 2000 == 0:
            logger.info("Merged draft graph: hit %d miss %d", n, self._g4_counts[1])
        return stash[1]

    def _postprocess_output_to_raw_bs(self, out, raw_bs):
        parent_list, top_scores_index, draft_tokens, draft_probs = (
            t[:raw_bs] if t is not None else None for t in out
        )
        return parent_list, top_scores_index, draft_tokens, draft_probs

    def _copy_planned_inputs(
        self, forward_batch: ForwardBatch, *, raw_bs: int, inputs_staged: bool = False
    ) -> bool:
        """SGLANG_PERFLL_HOST_GRAPH_INPUTS: an unpadded round's input copies (the
        default path's fields, draft probs and hidden states) as one field-copy launch
        into views cached per input layout; False leaves them all to the default path.
        ``inputs_staged``: the lengths, write slots and positions are in the buffers
        already (SGLANG_PERFLL_STEP2=3), so they are not copied."""
        buffers = self.buffers
        spec_info = forward_batch.spec_info
        # a staged round's batch is the previous round's, whose request slots are in place
        srcs = [] if inputs_staged else [forward_batch.req_pool_indices]
        mask = 0
        if _topk_in_place(spec_info, buffers):
            mask |= 64
        else:
            srcs = [spec_info.topk_p, spec_info.topk_index, *srcs]
        if inputs_staged:
            mask |= 32
        else:
            srcs = [
                forward_batch.seq_lens,
                forward_batch.out_cache_loc,
                forward_batch.positions,
                *srcs,
            ]
        if self.model_runner.model_config.model_is_mrope and not inputs_staged:
            if forward_batch.mrope_positions is None:
                return False
            srcs.append(forward_batch.mrope_positions)
            mask |= 1
        if buffers.rids_int is not None and forward_batch.rids_int is not None:
            srcs.append(forward_batch.rids_int)
            mask |= 2
        if (
            buffers.bootstrap_room_ids_int is not None
            and forward_batch.bootstrap_room_ids_int is not None
        ):
            srcs.append(forward_batch.bootstrap_room_ids_int)
            mask |= 4
        if buffers.draft_probs is not None and spec_info.draft_probs is not None:
            srcs.append(spec_info.draft_probs)
            mask |= 8
        if (
            buffers.hidden_states is not None
            and spec_info.hidden_states is not None
            and not _same_storage(spec_info.hidden_states, buffers.hidden_states)
        ):
            srcs.append(spec_info.hidden_states)
            mask |= 16
        self._l70_fills_folded = False
        if _SPEC_FEWER_LAUNCHES and self.require_gathered_buffer:
            # SGLANG_Q38_SPEC_FEWER_LAUNCHES: execute's two global-count fills as constant-source fields
            from sglang.kernels.ops.memory import spec_glue

            fills = [
                spec_glue.const_like(buf, raw_bs * self.captured_req_width)
                for buf in (
                    buffers.global_num_tokens_gpu,
                    buffers.global_num_tokens_for_logprob_gpu,
                )
            ]
            if all(src is not None for src in fills):
                srcs += fills
                mask |= 128
        key = (raw_bs, mask)
        entry = self._planned_inputs.get(key, False)
        if entry is False:
            entry = self._planned_inputs[key] = self._plan_inputs(
                raw_bs=raw_bs, mask=mask
            )
        if entry is not None and (
            not srcs
            or (_eager2.active() and _eager2.defer_copy(entry[0], srcs))  # SGLANG_Q38_EAGER2_R2
            or entry[1](entry[0], srcs)
        ):
            self._l70_fills_folded = bool(mask & 128)
            return True
        # A refused layout keeps the default path from then on.
        self._planned_inputs[key] = None
        return False

    def _plan_inputs(self, *, raw_bs: int, mask: int):
        from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan

        buffers = self.buffers
        raw_num_token = raw_bs * self.captured_req_width
        dsts = [] if mask & 32 else [buffers.req_pool_indices[:raw_bs]]
        if not mask & 64:
            dsts = [buffers.topk_p[:raw_bs], buffers.topk_index[:raw_bs], *dsts]
        if not mask & 32:
            dsts = [
                buffers.seq_lens[:raw_bs],
                buffers.out_cache_loc[: raw_num_token * self.speculative_num_steps],
                buffers.positions[:raw_num_token],
                *dsts,
            ]
        if mask & 1:
            dsts.append(buffers.mrope_positions[:, :raw_num_token])
        if mask & 2:
            dsts.append(buffers.rids_int[:raw_bs])
        if mask & 4:
            dsts.append(buffers.bootstrap_room_ids_int[:raw_bs])
        if mask & 8:
            dsts.append(buffers.draft_probs[:raw_bs])
        if mask & 16:
            dsts.append(buffers.hidden_states[:raw_bs])
        if mask & 128:
            dsts += [buffers.global_num_tokens_gpu, buffers.global_num_tokens_for_logprob_gpu]
        return dsts, SmallFieldCopyPlan()

    # -----------------------------------------------------------------
    # Replay
    # -----------------------------------------------------------------
    def execute(self, forward_batch: ForwardBatch, inputs_staged: bool = False):
        """``inputs_staged``: the previous post-verify graph wrote this round's lengths,
        write slots and positions into the buffers (SGLANG_PERFLL_STEP2=3)."""
        assert forward_batch.out_cache_loc is not None
        self.deepep_adapter.replay()
        buffers = self.buffers

        raw_bs = forward_batch.batch_size
        raw_num_token = raw_bs * self.captured_req_width

        # Pad to nearest captured shape
        if self.require_mlp_tp_gather:
            max_num_tokens = max(forward_batch.global_num_tokens_cpu)
            max_batch_size = (
                max_num_tokens // self.captured_req_width
                if self.model_runner.spec_algorithm.is_eagle()
                or self.model_runner.spec_algorithm.is_standalone()
                else max_num_tokens
            )
            bs = self._pad_to_bucket(int(max_batch_size), self.capture_bs)
        else:
            bs = self._pad_to_bucket(raw_bs, self.capture_bs)

        shape_key = self._make_graph_key(
            bs, variant_label=self._sampling_variant(forward_batch),
            attention_variant=self._resolve_attention_variant(forward_batch, bs),
        )
        frame = self._q38_full_frames.get(shape_key) if raw_bs == bs == 1 else None
        full_prepared = False
        if frame is not None:
            from sglang.kernels.ops.speculative.draft_full_inputs import publish

            # Only native STEP2's actual row/order validation permits the tail
            # frame. A new/filtered/merged batch always loads current tensors.
            prepared = getattr(forward_batch.spec_info, "q38_prepared_frames", None)
            full_prepared = inputs_staged and prepared is not None and any(
                f is frame for f in prepared
            )
            if not full_prepared:
                source = self.buffers if inputs_staged else forward_batch
                publish(
                    frame, token=forward_batch.spec_info.topk_index,
                    hidden=forward_batch.spec_info.hidden_states,
                    seed=forward_batch.spec_info.dsa_topk_indices, source=source,
                    request_slots=forward_batch.req_pool_indices,
                )
            forward_batch.spec_info.q38_prepared_frames = None
            buffers = frame.buffers

        if bs != raw_bs:
            buffers.seq_lens.fill_(self.seq_len_fill_value)
            buffers.out_cache_loc.zero_()
            buffers.positions.zero_()
            if buffers.rids_int is not None:
                buffers.rids_int.zero_()
            if buffers.bootstrap_room_ids_int is not None:
                buffers.bootstrap_room_ids_int.fill_(-1)
            # draft_extend may have written this round's rows in place (SGLANG_PERFLL_STEP5A):
            # clear only the padding rows of such a buffer
            spec_info = forward_batch.spec_info
            for buf, src in (
                (buffers.topk_p, spec_info.topk_p),
                (buffers.topk_index, spec_info.topk_index),
                (buffers.hidden_states, spec_info.hidden_states),
            ):
                if buf is None:
                    continue
                if _same_storage(src, buf):
                    buf[raw_bs:].zero_()
                else:
                    buf.zero_()
            if buffers.draft_probs is not None:
                buffers.draft_probs.zero_()
            if buffers.dsa_seed_topk is not None:
                buffers.dsa_seed_topk.zero_()
            buffers.req_pool_indices.zero_()

        num_tokens = bs * self.captured_req_width

        maybe_detect_nan(
            forward_batch.spec_info.topk_p,
            "EagleDraftCudaGraphRunner.replay: topk_p",
        )
        maybe_detect_oob(
            forward_batch.spec_info.topk_index,
            0,
            self.model_runner.model_config.vocab_size,
            "EagleDraftCudaGraphRunner.replay: topk_index vs vocab_size="
            f"{self.model_runner.model_config.vocab_size}",
        )

        inputs_staged = inputs_staged and bs == raw_bs
        global_filled = False
        # SGLANG_Q38_EAGER2_R2 or Rubin TEP: the input copy and the per-step QSA draft metadata as one launch
        e2 = (_eager2.R2 or is_sm107_tep()) and frame is None
        if e2:
            _eager2.begin("R2")
        staged = frame is not None or (
            _GRAPH_INPUTS
            and bs == raw_bs
            and self._copy_planned_inputs(
                forward_batch, raw_bs=raw_bs, inputs_staged=inputs_staged
            )
        )
        if staged and frame is None and _GRAPH_INPUTS:
            if getattr(self, "_l70_fills_folded", False):
                global_filled = True
        if not staged:
            # Common inputs — batch the small per-field device copies into a grouped
            # foreach copy (one foreach call per dtype pair) to cut launch overhead.
            # hidden_states is handled separately below (see note), and seq_lens_cpu
            # is handled further down since it lives on host.
            copy_dsts = [] if inputs_staged else [buffers.req_pool_indices[:raw_bs]]
            copy_srcs = [] if inputs_staged else [forward_batch.req_pool_indices]
            if not _topk_in_place(forward_batch.spec_info, buffers):
                copy_dsts += [buffers.topk_p[:raw_bs], buffers.topk_index[:raw_bs]]
                copy_srcs += [
                    forward_batch.spec_info.topk_p,
                    forward_batch.spec_info.topk_index,
                ]
            if not inputs_staged:
                copy_dsts += [
                    buffers.seq_lens[:raw_bs],
                    buffers.out_cache_loc[: raw_num_token * self.speculative_num_steps],
                    buffers.positions[:raw_num_token],
                ]
                copy_srcs += [
                    forward_batch.seq_lens,
                    forward_batch.out_cache_loc,
                    forward_batch.positions,
                ]
            if self.model_runner.model_config.model_is_mrope and not inputs_staged:
                if bs != raw_bs or forward_batch.mrope_positions is None:
                    buffers.mrope_positions.zero_()
                if forward_batch.mrope_positions is not None:
                    copy_dsts.append(buffers.mrope_positions[:, :raw_num_token])
                    copy_srcs.append(forward_batch.mrope_positions)
            if buffers.rids_int is not None and forward_batch.rids_int is not None:
                copy_dsts.append(buffers.rids_int[:raw_bs])
                copy_srcs.append(forward_batch.rids_int)
            if (
                buffers.bootstrap_room_ids_int is not None
                and forward_batch.bootstrap_room_ids_int is not None
            ):
                copy_dsts.append(buffers.bootstrap_room_ids_int[:raw_bs])
                copy_srcs.append(forward_batch.bootstrap_room_ids_int)
            if _SPEC_GLUE and self.require_gathered_buffer:
                # The two global-count fills below as fields of this grouped copy.
                pairs = [
                    (buf, spec_glue.const_like(buf, bs * self.captured_req_width))
                    for buf in (
                        buffers.global_num_tokens_gpu,
                        buffers.global_num_tokens_for_logprob_gpu,
                    )
                ]
                if all(src is not None for _, src in pairs):
                    copy_dsts += [dst for dst, _ in pairs]
                    copy_srcs += [src for _, src in pairs]
                    global_filled = True
            if not (e2 and _eager2.defer_copy(copy_dsts, copy_srcs)):
                _grouped_foreach_copy_(copy_dsts, copy_srcs)
        if host_trace.ENABLED:
            host_trace.mark(host_trace.DXA)

        if not staged:
            # hidden_states is large + contiguous: copy_() uses the cudaMemcpyAsync
            # DMA engine; foreach would force the ~3x slower compute-kernel copy.
            if (
                buffers.draft_probs is not None
                and forward_batch.spec_info.draft_probs is not None
            ):
                buffers.draft_probs[:raw_bs].copy_(forward_batch.spec_info.draft_probs)
            if (
                buffers.hidden_states is not None
                and forward_batch.spec_info.hidden_states is not None
                and not _same_storage(
                    forward_batch.spec_info.hidden_states, buffers.hidden_states
                )
            ):
                buffers.hidden_states[:raw_bs].copy_(
                    forward_batch.spec_info.hidden_states
                )
        if frame is None and buffers.dsa_seed_topk is not None:
            seed = forward_batch.spec_info.dsa_topk_indices
            if seed is not None:
                buffers.dsa_seed_topk[:raw_bs].copy_(seed)
            else:
                buffers.dsa_seed_topk[:raw_bs].zero_()
        # Only rejection sampling reads temperatures (renorm_draft_probs); skip
        # the copy otherwise to keep the non-RS path free of extra work.
        if (
            get_spec().speculative_use_rejection_sampling
            and forward_batch.sampling_info is not None
        ):
            self.temperatures[:raw_bs].copy_(
                forward_batch.sampling_info.temperatures[:raw_bs]
            )
            if self.buffers.sampling_seed is not None:
                self.buffers.sampling_seed[:raw_bs].copy_(
                    forward_batch.sampling_info.sampling_seed[:raw_bs]
                )
            self.top_ks[:raw_bs].copy_(forward_batch.sampling_info.top_ks[:raw_bs])

        # TODO(ch-wan): support num_token_non_padded
        if self.require_gathered_buffer and not global_filled:
            buffers.global_num_tokens_gpu.fill_(bs * self.captured_req_width)
            buffers.global_num_tokens_for_logprob_gpu.fill_(
                bs * self.captured_req_width
            )

        # Save the raw seq_lens_sum; it is restored after replay. While the graph
        # runs it must reflect the padded fake rows (set below), since draft decode
        # backends read seq_lens_sum to size/slice kv_indices.
        raw_seq_lens_sum = forward_batch.seq_lens_sum

        if bs != raw_bs:
            raw_out_cache_loc = forward_batch.out_cache_loc
            forward_batch.batch_size = bs
            forward_batch.seq_lens = buffers.seq_lens[:bs]
            forward_batch.req_pool_indices = buffers.req_pool_indices[:bs]
            forward_batch.positions = buffers.positions[:num_tokens]
            # Match out_cache_loc to the padded graph batch for metadata replay.
            forward_batch.out_cache_loc = buffers.out_cache_loc[
                : num_tokens * self.speculative_num_steps
            ]
            if raw_seq_lens_sum is not None:
                forward_batch.seq_lens_sum = (
                    raw_seq_lens_sum + (bs - raw_bs) * self.seq_len_fill_value
                )
            if buffers.rids_int is not None and forward_batch.rids_int is not None:
                forward_batch.rids_int = buffers.rids_int[:bs]
            if (
                buffers.bootstrap_room_ids_int is not None
                and forward_batch.bootstrap_room_ids_int is not None
            ):
                forward_batch.bootstrap_room_ids_int = buffers.bootstrap_room_ids_int[
                    :bs
                ]

        if forward_batch.seq_lens_cpu is not None:
            if bs != raw_bs:
                buffers.seq_lens_cpu.fill_(self.seq_len_fill_value)
            buffers.seq_lens_cpu[:raw_bs].copy_(forward_batch.seq_lens_cpu)
            forward_batch.seq_lens_cpu = buffers.seq_lens_cpu[:bs]

        # Prepare per-step draft attention metadata (kv_indptr / kv_indices for
        # each speculative step).  The glue-graph optimisation is not applied
        # here — see __init__ comment for why.
        self.draft_attn_backend.init_forward_metadata_out_graph(
            SimpleNamespace(**vars(forward_batch), num_padding=bs - raw_bs)
        )
        if e2:
            _eager2.end()
        if host_trace.ENABLED:
            host_trace.mark(host_trace.DXB)
        self.raw_bs = raw_bs
        self.bs = bs

        # Replay via backend
        shape_key = self._make_graph_key(
            bs,
            variant_label=self._sampling_variant(forward_batch),
            attention_variant=self._resolve_attention_variant(forward_batch, bs),
        )
        with device_timer_ctx(self.model_runner.device_timer, "eagle_draft"):
            out = self._replay_graph(shape_key, forward_batch)
        if self.buffers.dsa_seed_topk is not None:
            forward_batch.spec_info.dsa_topk_indices = None

        if bs != raw_bs:
            out = self._postprocess_output_to_raw_bs(out, raw_bs)
            forward_batch.batch_size = raw_bs
            forward_batch.positions = buffers.positions[:raw_num_token]
            forward_batch.seq_lens = buffers.seq_lens[:raw_bs]
            forward_batch.req_pool_indices = buffers.req_pool_indices[:raw_bs]
            if buffers.rids_int is not None and forward_batch.rids_int is not None:
                forward_batch.rids_int = buffers.rids_int[:raw_bs]
            if (
                buffers.bootstrap_room_ids_int is not None
                and forward_batch.bootstrap_room_ids_int is not None
            ):
                forward_batch.bootstrap_room_ids_int = buffers.bootstrap_room_ids_int[
                    :raw_bs
                ]
            if forward_batch.seq_lens_cpu is not None:
                forward_batch.seq_lens_cpu = buffers.seq_lens_cpu[:raw_bs]
            forward_batch.seq_lens_sum = raw_seq_lens_sum
            forward_batch.out_cache_loc = raw_out_cache_loc

        return out
