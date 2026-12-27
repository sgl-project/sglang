from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    deployment_attn_dp_size,
    dp_ranks_can_run_decode_graph,
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_sync,
    require_mlp_tp_gather,
    require_uniform_dp_decode_graph,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.overlap_utils import spec_relay_bypass_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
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
    get_schedule,
    get_spec,
)
from sglang.srt.speculative.draft_checkpoint import refresh_track_indices, track_indices
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.speculative.eagle_utils import get_draft_input_from_target_hidden_dim
from sglang.srt.speculative.sharded_verify import sharded_target_tokens
from sglang.srt.speculative.spec_utils import (
    draft_top1_proposal,
    resolve_num_tokens_per_req,
)
from sglang.srt.utils import is_cuda
from sglang.srt.utils.device_timer import device_timer_ctx
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.log_utils import log_info_on_rank0

logger = logging.getLogger(__name__)
_is_cuda = is_cuda()

if TYPE_CHECKING:
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker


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


@dataclass
class DraftExtendLogitsOutput(LogitsProcessorOutput):
    """A draft-extend graph's output. With ``captures_top1``, also the rows the eager
    path computes after the forward: the top-1 proposal and the DSA seed rows."""

    topk_p: Optional[torch.Tensor] = None
    topk_index: Optional[torch.Tensor] = None
    dsa_seed_topk: Optional[torch.Tensor] = None


class EAGLEDraftExtendCudaGraphRunner(DecodeCudaGraphRunner):
    """EAGLE draft-extend cuda-graph runner.

    Subclasses DecodeCudaGraphRunner to inherit the outer capture
    loop + backend scaffolding. Overrides capture_one_shape,
    replay, can_run_graph for EAGLE-specific draft-extend semantics.
    """

    # Set in __init__; the defaults keep a runner built without it on the stock path.
    keep_hidden_in_place: bool = False
    in_graph_metadata_prep_done: Optional[torch.cuda.Event] = None
    _runtime_optimization: bool = False
    kv_reuse_guard = None
    _pd_reuse_needs_full_replay: bool = False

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
        # An unchanged top-k-1 batch reads these rows before this runner's next
        # replay, so the generic relay lease need not copy them out.
        self.keep_hidden_in_place = spec_relay_bypass_enabled()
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
        self.require_uniform_dp_decode_graph = require_uniform_dp_decode_graph()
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
        from sglang.srt.layers.moe.mega_moe import model_ep_fp8_block_max_tokens

        self.ep_fp8_block_max_tokens = model_ep_fp8_block_max_tokens(model_runner.model)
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

        self.backend = resolve_decode_backend(self)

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
        self.buffers.share_buffers(exclude={"select_index"})
        # Resolve the always-present graph dispatch before capture. Specialized
        # batch sizes are used only to select compatible graph variants.
        self.draft_runtime = self.eagle_worker.draft_runtime
        if self.captures_top1():
            log_info_on_rank0(
                logger,
                "Draft-extend graphs compute the top-1 draft proposal"
                + (
                    " and the DSA seed rows"
                    if self.buffers.dsa_seed_topk_capture is not None
                    else ""
                ),
            )
        self.attention_graph_variants, self.attention_variant_sizes = (
            self.draft_runtime.graph_variants(
                model_runner.model,
                "draft_extend",
                batch_sizes=self.draft_runtime.bind_extend_graphs(self),
                attn_backend=self.attn_backend,
            )
        )

        self.in_graph_metadata_prep_done: Optional[torch.cuda.Event] = None
        self._runtime_optimization = (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.get()
        )
        allocator = (
            self.model_runner.token_to_kv_pool_allocator
            if self._runtime_optimization
            else None
        )
        # A PD transfer can overwrite a freed page before the replay's KV
        # writes finish. Only expose an early read fence with guarded reuse.
        self.kv_reuse_guard = (
            allocator
            if self._runtime_optimization
            and allocator.need_sort
            and allocator.supports_reuse_guard
            else None
        )
        self._pd_reuse_needs_full_replay = (
            self._runtime_optimization
            and allocator.need_sort
            and self.kv_reuse_guard is None
        )

        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(
                f"Capture cuda graph failed: {e}\n{CUDA_GRAPH_CAPTURE_FAILED_MSG}"
            )

        # Metadata glue graph for pure-device DSA draft-extend metadata replay.
        self._metadata_glue = None
        if envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get():
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )
            from sglang.srt.model_executor.runner.metadata_glue_graph import (
                MetadataGlueGraph,
            )

            if (
                isinstance(self.draft_extend_attn_backend, DeepseekSparseAttnBackend)
                and not self.draft_extend_attn_backend.requires_eager_metadata
                and self.draft_extend_attn_backend.dsa_decode_impl != "flashmla_kv"
            ):
                self._metadata_glue = MetadataGlueGraph(self.device)

    def _replay_graph(self, shape_key, forward_batch):
        with self.model_context():
            return self.backend.replay(shape_key, forward_batch)

    def _draft_extend_shared_read_ends(self) -> SharedReadEnds:
        shared_read_ends = self._resolve_shared_read_ends(
            self.draft_extend_attn_backend, self.forward_mode
        )
        if self._pd_reuse_needs_full_replay and shared_read_ends in (
            SharedReadEnds.PRE_REPLAY,
            SharedReadEnds.IN_REPLAY,
        ):
            return SharedReadEnds.POST_REPLAY
        return shared_read_ends

    def _kv_writes_done_event(self, shared_read_ends: SharedReadEnds):
        if shared_read_ends not in (
            SharedReadEnds.PRE_REPLAY,
            SharedReadEnds.IN_REPLAY,
        ):
            return None
        event = self.device_module.Event()
        event.record()
        return event

    def _cache_loc_dtype(self):
        return self.backend.cache_loc_dtype

    def _make_graph_key(self, bs, variant_label=None, attention_variant=None):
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
            from sglang.srt.layers.moe.mega_moe import ep_fp8_block_dp_can_run_graph

            dp_num_tokens_cpu = (
                forward_batch.dp_all_num_tokens_cpu
                or forward_batch.original_global_num_tokens_cpu
            )
            is_bs_supported = (
                is_bs_supported
                and forward_batch.can_run_decode_cuda_graph
                and dp_ranks_can_run_decode_graph(
                    require_mlp_sync=self.require_mlp_sync,
                    require_mlp_tp_gather=self.require_mlp_tp_gather,
                    require_uniform_dp_decode_graph=self.require_uniform_dp_decode_graph,
                    max_bs=self.max_bs,
                    capture_bs=self.capture_bs,
                    disable_padding=self.disable_padding,
                    dp_num_tokens_cpu=dp_num_tokens_cpu,
                )
                and ep_fp8_block_dp_can_run_graph(
                    require_mlp_sync=self.require_mlp_sync,
                    require_mlp_tp_gather=self.require_mlp_tp_gather,
                    ep_max_tokens=self.ep_fp8_block_max_tokens,
                    captured_req_width=self.captured_req_width,
                    max_bs=self.max_bs,
                    capture_bs=self.capture_bs,
                    disable_padding=self.disable_padding,
                    global_num_tokens_cpu=dp_num_tokens_cpu,
                )
            )

        return is_bs_supported

    def captures_top1(self) -> bool:
        """Whether the captured draft extend also runs what the worker's eager path
        runs after the forward: the stock top-1 proposal and the DSA seed gather."""
        from sglang.srt.speculative.eagle_megakernel import STOCK_EAGLE_DRAFT_RUNTIME

        return (
            self.draft_runtime is STOCK_EAGLE_DRAFT_RUNTIME
            and self.eagle_worker.topk == 1
            and not get_spec().speculative_use_rejection_sampling
            and _is_cuda
            # The last PP stage sends a round's draft rows after later microbatches
            # replay this graph, so they must not live in its output.
            and self.pp_size == 1
            # The rows live in the shared graph pool, where a replay of an earlier
            # captured graph can overwrite them. The overlap scheduler copies them
            # right after the forward; without it a batch keeps them across a
            # prefill and merges them afterwards.
            and not get_schedule().disable_overlap_schedule
            # Graph persistence captures without warm-up forwards, so the split-row
            # argmax would allocate its workspace inside the capture, and it restores
            # the output as a plain LogitsProcessorOutput.
            and not get_foundry_adapter().enabled
        )

    def _capture_top1(
        self, out: LogitsProcessorOutput, *, bs: int, num_tokens: int
    ) -> DraftExtendLogitsOutput:
        """The captured forward's output plus the rows the worker's eager path would
        compute from it after replay."""
        topk_p, topk_index = draft_top1_proposal(
            out.next_token_logits, in_cuda_graph=True
        )
        seed_capture = self.buffers.dsa_seed_topk_capture
        return DraftExtendLogitsOutput(
            next_token_logits=out.next_token_logits,
            hidden_states=out.hidden_states,
            topk_p=topk_p,
            topk_index=topk_index,
            # The selected positions' indexer top-k: the next draft's seed.
            dsa_seed_topk=(
                None
                if seed_capture is None
                else seed_capture[:num_tokens].index_select(
                    0, self.buffers.select_index[:bs]
                )
            ),
        )

    def _run_capture_tail_hooks(self, out, forward_batch, num_tokens: int) -> None:
        """The model runner's capture tail hooks, after the draft-extend forward of a
        captured batch size (under the runner's own attention backend)."""
        for capture_hook in self.model_runner.capture_tail_hooks:
            capture_hook(self, out, forward_batch, num_tokens)

    def capture_one_shape(
        self,
        size: int,
        forward: Callable,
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

        captures_top1 = self.captures_top1()

        def run_stock():
            output_cache_loc_backup = forward_batch.out_cache_loc
            hidden_states_backup = forward_batch.spec_info.hidden_states

            ret = self.model_runner.model.forward(
                forward_batch.input_ids,
                forward_batch.positions,
                forward_batch,
            )
            layout = getattr(ret, "next_token_logits_layout", None)
            vocab_shard = (
                layout.vocab if layout is not None and layout.kind == "vocab" else None
            )
            if (
                vocab_shard is not None
                and self.eagle_worker.topk == 1
                and not get_spec().speculative_use_rejection_sampling
            ):
                ret.next_token_sharded_argmax = sharded_target_tokens(
                    ret.next_token_logits,
                    vocab_shard,
                    get_parallel().tp_group,
                ).unsqueeze(-1)

            forward_batch.out_cache_loc = output_cache_loc_backup
            forward_batch.spec_info.hidden_states = hidden_states_backup
            self._run_capture_tail_hooks(ret, forward_batch, num_tokens)
            if captures_top1 and vocab_shard is None:
                return self._capture_top1(ret, bs=bs, num_tokens=num_tokens)
            return ret

        def run_once():
            self.draft_extend_attn_backend.init_forward_metadata_in_graph(forward_batch)
            if (
                self._runtime_optimization
                and self.draft_extend_attn_backend.shared_read_ends(self.forward_mode)
                is SharedReadEnds.IN_REPLAY
                and not self._pd_reuse_needs_full_replay
            ):
                self._record_in_graph_metadata_prep_done()

            # Clean intermediate result cache for DP attention
            forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
            set_dp_buffer_len(
                global_dp_buffer_len,
                num_tokens,
                forward_batch.dp_padding_mode.is_max_len(),
                global_num_tokens_cpu,
            )
            set_is_extend_in_batch(False)
            return self.draft_runtime.run_draft_extend(
                runner=self,
                forward_batch=forward_batch,
                stock=run_stock,
            )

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

    def execute(self, forward_batch: ForwardBatch, select_index: torch.Tensor):
        assert forward_batch.out_cache_loc is not None
        self.deepep_adapter.replay()
        buffers = self.buffers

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
            from sglang.srt.layers.moe.mega_moe import ep_fp8_block_dp_replay_bs

            bs = ep_fp8_block_dp_replay_bs(
                raw_bs=raw_bs,
                pad_to_bucket=self._pad_to_bucket,
                capture_bs=self.capture_bs,
                require_mlp_sync=self.require_mlp_sync,
                require_mlp_tp_gather=self.require_mlp_tp_gather,
                ep_max_tokens=self.ep_fp8_block_max_tokens,
                captured_req_width=self.captured_req_width,
                global_num_tokens_cpu=(
                    forward_batch.dp_all_num_tokens_cpu
                    or forward_batch.original_global_num_tokens_cpu
                ),
            )

        if bs * self.captured_req_width != num_tokens:
            buffers.input_ids[num_tokens : bs * self.captured_req_width].zero_()
            buffers.seq_lens.fill_(self.seq_len_fill_value)
            buffers.out_cache_loc.zero_()
            buffers.positions.zero_()
            # Pair with seq_lens fill: padded rows must point at reserved
            # req_pool slot 0 (req_to_token[0, :] is all zeros from init).
            buffers.req_pool_indices.zero_()
            buffers.num_correct_drafts.fill_(self.captured_req_width)
            buffers.num_accept_tokens.fill_(self.captured_req_width)
            buffers.extend_seq_lens.fill_(self.captured_req_width)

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
        refresh_track_indices(
            buffers.mamba_track_indices,
            forward_batch.mamba_track_indices,
            raw_bs=raw_bs,
            bs=bs,
            copy_dsts=copy_dsts,
            copy_srcs=copy_srcs,
        )
        _grouped_foreach_copy_(copy_dsts, copy_srcs)

        # hidden_states is large + contiguous: copy_() uses the cudaMemcpyAsync
        # DMA engine; foreach would force the ~3x slower compute-kernel copy.
        if (
            buffers.hidden_states is not None
            and forward_batch.spec_info.hidden_states is not None
            and forward_batch.spec_info.hidden_states.shape[1]
            == buffers.hidden_states.shape[1]
        ):
            buffers.hidden_states[:num_tokens].copy_(
                forward_batch.spec_info.hidden_states
            )

        # TODO(ch-wan): support num_token_non_padded
        if self.require_gathered_buffer:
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

        metadata_glue = getattr(self, "_metadata_glue", None)
        server_args = getattr(self.model_runner, "server_args", None)
        glue_route = (
            metadata_glue is not None
            and not metadata_glue.disabled
            and raw_bs == bs
            and not getattr(server_args, "enable_two_batch_overlap", False)
            and getattr(self.model_runner, "lora_manager", None) is None
        )
        if glue_route and metadata_glue.is_captured((bs,)):
            metadata_glue.replay((bs,))
        else:
            from types import SimpleNamespace

            seq_lens_sum = forward_batch.seq_lens_sum
            if seq_lens_sum is not None:
                seq_lens_sum = seq_lens_sum + (bs - raw_bs) * self.seq_len_fill_value
            fb_view = SimpleNamespace(
                batch_size=bs,
                forward_mode=self.forward_mode,
                ragged_verify_layout=None,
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
            if glue_route:
                # Point spec_info fields at static buffers so captured ops read
                # pointer-stable device inputs across replays.
                spec_info = forward_batch.spec_info
                fb_view.spec_info = SimpleNamespace(
                    extend_seq_lens_cpu=spec_info.extend_seq_lens_cpu,
                    extend_seq_lens_tensor=buffers.extend_seq_lens[:bs],
                    positions=buffers.positions[:num_tokens],
                    num_correct_drafts=buffers.num_correct_drafts[:bs],
                    num_accept_tokens=buffers.num_accept_tokens[:bs],
                )
                metadata_glue.run(self.draft_extend_attn_backend, fb_view, (bs,))
            else:
                if metadata_glue is not None:
                    metadata_glue.note_not_routed()
                self.draft_extend_attn_backend.init_forward_metadata_out_graph(fb_view)

        # Draft extend is the last shared reader. UNKNOWN must discard any
        # earlier phase's event so the scheduler uses its whole-forward fence.
        self.model_runner.shared_read_done_event = None
        shared_read_ends = self._draft_extend_shared_read_ends()
        if shared_read_ends is SharedReadEnds.PRE_REPLAY:
            self._publish_read_done(in_graph=False)

        self.raw_bs = raw_bs
        self.bs = bs
        shape_key = self._make_graph_key(
            bs, attention_variant=self._resolve_attention_variant(forward_batch, bs)
        )
        with device_timer_ctx(self.model_runner.device_timer, "eagle_draft_extend"):
            out = self._replay_graph(shape_key, forward_batch)

        # The backend declaration covers every child, including hybrid linear
        # attention. UNKNOWN keeps the scheduler's whole-forward fallback.
        if shared_read_ends in (SharedReadEnds.IN_REPLAY, SharedReadEnds.POST_REPLAY):
            self._publish_read_done(
                in_graph=shared_read_ends is SharedReadEnds.IN_REPLAY
            )
        if self.kv_reuse_guard is not None:
            self.kv_reuse_guard.set_reuse_guard_event(
                self._kv_writes_done_event(shared_read_ends)
            )

        sharded_argmax = getattr(out, "next_token_sharded_argmax", None)
        ret = DraftExtendLogitsOutput(
            # None when the megakernel's draft_extend kept the logits
            next_token_logits=(
                None
                if out.next_token_logits is None
                else out.next_token_logits[:raw_bs]
            ),
            next_token_logits_layout=getattr(out, "next_token_logits_layout", None),
            next_token_sharded_argmax=(
                None if sharded_argmax is None else sharded_argmax[:raw_bs]
            ),
            # The unchanged megakernel batch consumes the graph-owned rows before
            # replay; every other path detaches the recurrent state from that buffer.
            hidden_states=(
                out.hidden_states[:raw_bs]
                if self.keep_hidden_in_place
                else out.hidden_states[:raw_bs].clone()
            ),
        )
        if isinstance(out, DraftExtendLogitsOutput):
            # Graph-owned rows (captures_top1), read or relayed before this graph's
            # next replay.
            ret.topk_p = out.topk_p[:raw_bs]
            ret.topk_index = out.topk_index[:raw_bs]
            if out.dsa_seed_topk is not None:
                ret.dsa_seed_topk = out.dsa_seed_topk[:raw_bs]
        return ret
