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

from __future__ import annotations

import contextlib
import copy
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Iterator, List, Optional, Sequence, Tuple

import torch

from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.dp_attention import require_gathered_buffer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.graph_memory_usage import measure_graph_capture
from sglang.srt.observability.profile_utils import build_step_span_name
from sglang.srt.runtime_context import (
    get_device,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.draft_parallel import resolve_draft_parallel_layout
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.draft_worker_common import (
    alloc_draft_runner_memory_pool,
    build_draft_model_runners,
    collect_cuda_graph_runners,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
    EagleVerifyInput,
)
from sglang.srt.speculative.eagle_utils import (
    default_tree_mask_mode,
    get_draft_recurrent_hidden_state_spec,
    organize_draft_results,
)
from sglang.srt.speculative.eagle_worker_common import (
    build_eagle_verify_input,
    build_topk1_chain_buffers,
    check_draft_branch_tail_copy,
    init_draft_extend_metadata,
    init_eagle_verify_runtime,
    prepare_for_draft,
    prepare_for_draft_extend,
    qsa_index_share_requested,
    run_eagle_worker_verify,
)
from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
    MultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
    OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.multi_layer_eagle_utils import (
    compute_widened_draft_extend_locs_positions,
    fill_widened_draft_extend_inputs_triton,
    rotate_input_ids,
    stash_append_boundary_state_triton,
)
from sglang.srt.speculative.pp_draft_embedding import (
    resolve_draft_embed_and_head_for_runners,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    draft_scope,
    get_plan_stream,
    sample_draft_proposal,
    select_top_k_tokens,
    use_fused_draft_sample,
)
from sglang.srt.utils import is_cpu, is_npu
from sglang.srt.utils.async_probe import (
    maybe_detect_inf,
    maybe_detect_nan,
    maybe_detect_oob,
)
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.nvtx_utils import forward_nvtx_range

_is_npu = is_npu()
_is_cpu = is_cpu()


if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner, ModelRunnerOutput
    from sglang.srt.model_executor.runner import BaseRunner


logger = logging.getLogger(__name__)


def _rotate_mm_input_embeds(
    mm_input_embeds: torch.Tensor,
    extend_start_loc: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_cpu: Optional[list[int]] = None,
) -> torch.Tensor:
    rotated = torch.empty_like(mm_input_embeds)
    if extend_seq_lens_cpu is not None:
        start = 0
        for length in extend_seq_lens_cpu:
            if length > 1:
                rotated[start : start + length - 1] = mm_input_embeds[
                    start + 1 : start + length
                ]
            start += length
        return rotated
    for start, length in zip(extend_start_loc.tolist(), extend_seq_lens.tolist()):
        if length > 1:
            rotated[start : start + length - 1] = mm_input_embeds[
                start + 1 : start + length
            ]
    return rotated


def draft_step_capture_mode(
    *,
    chain_mtp_hidden_states: bool,
    step: int,
    num_steps: int,
    mode: CaptureHiddenMode,
) -> CaptureHiddenMode:
    if chain_mtp_hidden_states and step == num_steps - 1:
        return CaptureHiddenMode.NULL
    return mode


def compute_draft_window_reaches(
    draft_runners,
    draft_extend_num_front_tokens: int,
) -> dict[str, int]:
    # Widened extend reads front rows before the committed length. The
    # attention role "swa" may route to a different storage band per runner.
    reaches: dict[str, int] = {}
    for runner in draft_runners:
        if not runner.runner_ids.is_fused_draft:
            continue
        router = runner.token_to_kv_pool.layer_router
        if router.routes_to(IdSpaceKind.SLIDING_WINDOW):
            name = router.storage_name(IdSpaceKind.SLIDING_WINDOW)
            reach = runner.sliding_window_size + draft_extend_num_front_tokens
            reaches[name] = max(reaches.get(name, 0), reach)
    return reaches


def select_multi_layer_draft_extend_graph_runner_cls(
    draft_runners,
    *,
    is_npu_device: Optional[bool] = None,
) -> type:
    npu = _is_npu if is_npu_device is None else is_npu_device
    # NPU updates lengths in the backend. A combined CUDA graph needs
    # every step to refresh metadata in-graph or stage it before replay.
    use_single_graph = not npu and all(
        runner.attn_backend.draft_extend_metadata_captured_in_graph()
        or runner.attn_backend.supports_draft_extend_metadata_staging
        for runner in draft_runners
    )
    if use_single_graph:
        return OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner
    if not npu:
        logger.warning(
            "A draft backend cannot refresh metadata for a combined graph. "
            "Falling back to per-step draft graphs."
        )
    return MultiLayerEagleMultiStepDraftExtendCudaGraphRunner


def compute_boundary_kv_front_tokens(
    *,
    topk: int,
    num_steps: int,
    holds_state_slots: bool,
    target_hidden_size: int,
    draft_hidden_size: int,
    conv_kernel_size: int,
) -> int:
    if not (
        topk == 1
        and num_steps > 1
        # The fix stashes the mamba/sconv boundary state, so it only applies
        # to hybrid models; non-hybrid MTP drafts (e.g. MiMoV2) must skip it.
        and holds_state_slots
    ):
        return 0
    if draft_hidden_size != target_hidden_size:
        logger.warning(
            "Skipping boundary KV repair: draft hidden size %d != "
            "target hidden size %d (the stash holds verify hiddens).",
            draft_hidden_size,
            target_hidden_size,
        )
        return 0
    return num_steps - 1 + conv_kernel_size


class MultiLayerEagleWorkerV2(BaseSpecWorker):
    last_draft_extend_staged: bool = False
    _topk1_parents_prealloc: Optional[torch.Tensor] = None
    _topk1_score_indices_prealloc: Optional[torch.Tensor] = None
    cuda_graph_runner_for_draft_extend: Optional[BaseRunner] = None
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()

        self.gpu_id = gpu_id
        self._target_worker = target_worker
        self.draft_extend_attn_backend_list = []
        self.model_config = target_worker.model_config

        self.device = get_device().device
        self.topk = get_spec().speculative_eagle_topk
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        # Leviathan/Chen rejection sampling (temp>0): the draft samples X ~ q and
        # provides q so the verify accepts iff coin*q < p and resamples the residual.
        # Draft-extend graphs sample in-graph where the runner can
        # (samples_in_graph); otherwise the worker samples between replays.
        self.use_rejection_sampling = get_spec().speculative_use_rejection_sampling
        self.use_fused_draft_sample = self.use_rejection_sampling and (
            use_fused_draft_sample(self.target_worker.model_config.vocab_size)
        )
        assert self.speculative_num_draft_tokens == self.speculative_num_steps + 1, (
            "multi-layer EAGLE requires speculative_num_draft_tokens == "
            "speculative_num_steps + 1, "
            f"got {self.speculative_num_draft_tokens} and {self.speculative_num_steps}"
        )
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )

        self._topk1_parents_prealloc, self._topk1_score_indices_prealloc = (
            build_topk1_chain_buffers(
                topk=self.topk,
                num_steps=self.speculative_num_steps,
                num_draft_tokens=self.speculative_num_draft_tokens,
                device=self.device,
            )
        )

        # Retain the target's attention topology when swapping TP groups.
        self.draft_parallel_layout = resolve_draft_parallel_layout(
            DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)
        )

        # Load draft model weights only, in the draft's scope (its own MoE
        # runner, the target's all-to-all backend), as every draft phase runs.
        with draft_scope(self.draft_parallel_layout, isolate_pp=True):
            self.draft_runner_list: List[ModelRunner] = build_draft_model_runners(
                num_runners=self.speculative_num_steps,
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
            )

        self.draft_runner: ModelRunner = self.draft_runner_list[0]

        # Chain-style MTP: each step propagates its own output hidden states to the
        # next step. Non-chain: each step uses the target model's hidden states.
        draft_arch = self.draft_runner.model_config.hf_config.architectures[0]
        self.chain_mtp_hidden_states = draft_arch in [
            "Step3p5MTP",
            "Step5MTP",
            "InklingForConditionalGenerationMTP",
            "GigaChat35ForCausalLMNextN",
        ]
        self.draft_consumes_mm_input_embeds = bool(
            getattr(self.draft_runner.model, "consumes_mm_input_embeds", False)
        )
        self.tree_mask_mode = default_tree_mask_mode()
        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        return tuple(self.draft_runner_list)

    def weight_update_runners(self) -> List[Tuple[str, ModelRunner]]:
        return [(f"draft_step_{i}", r) for i, r in enumerate(self.draft_runner_list)]

    def mtp_model_runner(self, step: int) -> ModelRunner:
        return self.draft_runner_list[step]

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        """Allocate draft KV cache pools (called by scheduler)."""
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        alloc_draft_runner_memory_pool(
            self.draft_runner_list,
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        check_draft_branch_tail_copy(
            self.draft_runner.token_to_kv_pool, self.topk, get_schedule().page_size
        )
        self.init_lm_head()
        self._init_boundary_kv_fix_state()

    def init_attention_backends(self):
        with draft_scope(self.draft_parallel_layout, isolate_pp=True):
            for runner in self.draft_runner_list:
                runner.init_attention_backends()
            self.init_attention_backend()
        self._speculative_runtime_hooks, _, _ = init_eagle_verify_runtime(
            self.target_worker,
            topk=self.topk,
            enable_post_verify_graphs=False,
        )

    def init_cuda_graphs(self) -> None:
        with draft_scope(self.draft_parallel_layout, isolate_pp=True):
            for runner in self.draft_runner_list:
                runner.init_cuda_graphs(capture_decode_cuda_graph=False)
            self._capture_cuda_graphs()

        for runner in self.draft_runner_list:
            if (c := runner.canary_manager) is not None:
                c.mark_init_finished()

    def cuda_graph_runners(self) -> list:
        # The draft-extend runner is a composite: its per-step runners hold the
        # graphs (the single-graph variant captures into the first of them).
        extend = self.cuda_graph_runner_for_draft_extend
        return [
            *collect_cuda_graph_runners(self.draft_runner_list),
            *(extend.runners if extend is not None else ()),
        ]

    @property
    def last_shared_read_runner(self):
        if self.last_draft_extend_staged:
            return self.target_worker.model_runner
        # Multi-layer eagle has no draft forward, only draft extend.
        return self.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (
            self.target_worker.model_runner.attn_backend,
            *(
                backend or runner.attn_backend
                for backend, runner in zip(
                    self.draft_extend_attn_backend_list,
                    self.draft_runner_list,
                )
            ),
        )

    @property
    def draft_window_reaches(self) -> dict[str, int]:
        return compute_draft_window_reaches(
            self.draft_runner_list, self.draft_extend_num_front_tokens
        )

    @contextlib.contextmanager
    def _draft_canary_ctx(
        self, forward_batch: ForwardBatch, *, steps: Sequence[int]
    ) -> Iterator[None]:
        # Each step's runner checks its own pool with its own canary manager.
        with contextlib.ExitStack() as stack:
            for step in steps:
                if (c := self.draft_runner_list[step].canary_manager) is not None:
                    stack.enter_context(
                        c.with_ops_outside_graph(
                            single_forward_indices=[0],
                            maybe_inaccurate_forward_batch=forward_batch,
                        )
                    )
                    stack.enter_context(c.with_active_single_forward_manager(0))
            yield

    def _init_boundary_kv_fix_state(self):
        """Boundary-KV fix state: stash + widened draft-extend front. Chain topk=1 only."""
        self.draft_extend_num_front_tokens = 0
        self.draft_extend_num_warmup_tokens = 0
        self.boundary_kv_stash_tokens = None
        self.boundary_kv_stash_hiddens = None
        self.boundary_kv_stash_valid_lens = None
        holds_state_slots = self.req_to_token_pool.holds_state_slots
        draft_model_runner = self.draft_runner_list[0]
        draft_hidden_size = draft_model_runner.model_config.hidden_size
        target_hidden_size = self.target_worker.model_runner.model_config.hidden_size
        conv_kernel_size = 0
        if (
            holds_state_slots
            and self.topk == 1
            and self.speculative_num_steps > 1
            and draft_hidden_size == target_hidden_size
        ):
            target_pool = self.target_worker.model_runner.token_to_kv_pool
            conv_state = target_pool.layer_router.part_view(STATE_PART).mamba_cache.conv
            conv_kernel_size = min(conv_state[0].shape[2:])
        front = compute_boundary_kv_front_tokens(
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            holds_state_slots=holds_state_slots,
            target_hidden_size=target_hidden_size,
            draft_hidden_size=draft_hidden_size,
            conv_kernel_size=conv_kernel_size,
        )
        if front == 0:
            return
        self.draft_extend_num_warmup_tokens = conv_kernel_size
        self.draft_extend_num_front_tokens = front
        req_pool_size = self.req_to_token_pool.req_to_token.shape[0]
        with torch.device(self.device):
            self.boundary_kv_stash_tokens = torch.zeros(
                (req_pool_size, front), dtype=torch.int64
            )
            self.boundary_kv_stash_hiddens = torch.zeros(
                (req_pool_size, front, draft_hidden_size),
                dtype=draft_model_runner.dtype,
            )
            self.boundary_kv_stash_valid_lens = torch.zeros(
                (req_pool_size,), dtype=torch.int32
            )
        logger.info(
            "Boundary KV repair widens draft-extend windows by "
            "%d front rows (%d conv warm-up).",
            front,
            self.draft_extend_num_warmup_tokens,
        )

    def _compute_boundary_kv_locs_positions(self, batch):
        if self.draft_extend_num_front_tokens == 0 or batch.forward_mode.is_idle():
            return None, None
        return compute_widened_draft_extend_locs_positions(
            batch.seq_lens,
            batch.req_pool_indices,
            self.req_to_token_pool.req_to_token,
            self.boundary_kv_stash_valid_lens,
            self.speculative_num_draft_tokens,
            self.draft_extend_num_front_tokens,
            self.draft_extend_num_warmup_tokens,
        )

    def _seed_boundary_kv_stash(self, forward_batch, target_hidden_states):
        if (
            self.draft_extend_num_front_tokens == 0
            or forward_batch.forward_mode.is_idle()
            or forward_batch.extend_seq_lens is None
            or target_hidden_states is None
        ):
            return
        extend_seq_lens = forward_batch.extend_seq_lens
        src_row_ends = (forward_batch.extend_start_loc + extend_seq_lens).to(
            torch.int64
        )
        stash_append_boundary_state_triton(
            forward_batch.input_ids,
            target_hidden_states,
            src_row_ends,
            extend_seq_lens,
            forward_batch.req_pool_indices,
            self.boundary_kv_stash_tokens,
            self.boundary_kv_stash_hiddens,
            self.boundary_kv_stash_valid_lens,
            set_valid=True,
        )

    def _fill_boundary_kv_front_and_update_stash(
        self, batch, forward_batch, predict, verify_hiddens, accept_lens
    ):
        if self.draft_extend_num_front_tokens == 0 or batch.forward_mode.is_idle():
            return
        draft_token_num = self.speculative_num_draft_tokens
        fill_widened_draft_extend_inputs_triton(
            forward_batch.input_ids,
            forward_batch.spec_info.hidden_states,
            predict,
            verify_hiddens,
            self.boundary_kv_stash_tokens,
            self.boundary_kv_stash_hiddens,
            self.boundary_kv_stash_valid_lens,
            batch.seq_lens,
            batch.req_pool_indices,
            draft_token_num=draft_token_num,
        )
        bs = len(batch.seq_lens)
        arange = torch.arange(bs, device=predict.device, dtype=torch.int64)
        src_row_ends = arange * draft_token_num + accept_lens.to(torch.int64)
        stash_append_boundary_state_triton(
            predict,
            verify_hiddens,
            src_row_ends,
            accept_lens,
            batch.req_pool_indices,
            self.boundary_kv_stash_tokens,
            self.boundary_kv_stash_hiddens,
            self.boundary_kv_stash_valid_lens,
            set_valid=False,
        )

    def init_lm_head(self):
        target_runner = self.target_worker.model_runner
        for i in range(self.speculative_num_steps):
            embed, head = resolve_draft_embed_and_head_for_runners(
                target_runner, self.draft_runner_list[i]
            )
            self.draft_runner_list[i].model.set_embed_and_head(embed, head)

    def init_attention_backend(self):
        hf_config = self.draft_runner_list[0].model_config.hf_config
        if qsa_index_share_requested(hf_config):
            logger.warning(
                "index_share_for_mtp_iteration is not supported with "
                "multi-layer EAGLE; the draft indexer runs every step"
            )
        qsa_profile = parse_qsa_profile(hf_config)
        self.draft_extend_attn_backend_list = []
        for step in range(self.speculative_num_steps):
            draft_backend_factory = DraftBackendFactory(
                self.draft_runner_list[step],
                self.topk,
                self.speculative_num_steps,
                qsa_profile=qsa_profile,
            )
            self.draft_extend_attn_backend_list.append(
                draft_backend_factory.create_draft_extend_backend()
            )
            if self.draft_extend_attn_backend_list[-1] is not None:
                self.draft_runner_list[
                    step
                ].attn_backend = self.draft_extend_attn_backend_list[-1]
            # Boot guard: every backend a draft forward reaches must carry
            # its runner's `RunnerIds` or the index builders emit virtual ids.
            runner_ids = self.draft_runner_list[step].runner_ids
            from sglang.srt.kv_canary.gate import check_canary_backends

            check_canary_backends(self.draft_runner_list[step])
            if runner_ids.is_translating:
                runner_ids.bind_and_verify_backends(
                    [self.draft_extend_attn_backend_list[-1]]
                )

    def _capture_cuda_graphs(self) -> None:
        self.cuda_graph_runner_for_draft_extend = None

        if _is_cpu or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
            return

        if envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get():
            return

        with measure_graph_capture("draft_extend", self.device, self.gpu_id) as capture:
            runner_cls = select_multi_layer_draft_extend_graph_runner_cls(
                self.draft_runner_list
            )
            self.cuda_graph_runner_for_draft_extend = runner_cls(self)
        first_extend_runner = next(
            (
                r
                for r in self.cuda_graph_runner_for_draft_extend.runners
                if r is not None
            ),
            None,
        )
        if first_extend_runner is not None:
            first_extend_runner.capture_usage = capture.usage

    def draft(self, batch: ScheduleBatch):
        draft_input: EagleDraftInput = batch.spec_info
        forward_batch, _, iteration_ids = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            None,
            self.draft_runner_list[0],
            self.topk,
            self.speculative_num_steps,
            target_translator=self.target_worker.model_runner.runner_ids,
            num_draft_tokens=self.speculative_num_draft_tokens,
        )

        parent_list, top_scores_index, draft_tokens = self.draft_forward(forward_batch)

        verify_input = build_eagle_verify_input(
            batch,
            draft_input,
            parent_list,
            top_scores_index,
            draft_tokens,
            draft_input.draft_probs,
            target_worker=self.target_worker,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            num_draft_tokens=self.speculative_num_draft_tokens,
            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
        )
        if iteration_ids is not None:
            # Verify and draft extend write the window the draft planned.
            verify_input.iteration_ids = iteration_ids
            verify_input.prepared_out_cache_loc = iteration_ids.write_virtual
        return verify_input

    def draft_forward(self, forward_batch: ForwardBatch):
        spec_info: EagleDraftInput = forward_batch.spec_info
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")

        # Chain-style (topk=1, one token per draft step, all of them selected):
        # _draft_forward_organize's slice/cat/topk/sort/gather is the identity on
        # topk_index, and parent_list is the constant [-1, 0, .., S-2] per row.
        parents_prealloc = self._topk1_parents_prealloc
        if (
            parents_prealloc is not None
            and topk_index.shape[1] == self.speculative_num_steps
            and topk_index.shape[0] <= parents_prealloc.shape[0]
        ):
            bs = topk_index.shape[0]
            return (
                parents_prealloc[:bs],
                self._topk1_score_indices_prealloc[:bs],
                topk_index,
            )

        return self._draft_forward_organize(topk_p, topk_index, hidden_states)

    def _draft_forward_organize(
        self,
        topk_p: torch.Tensor,
        topk_index: torch.Tensor,
        hidden_states: torch.Tensor,
    ):
        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []

        scores = None
        _, hidden_states, scores, tree_info = select_top_k_tokens(
            0, topk_p, topk_index, hidden_states, scores, self.topk
        )
        if self.speculative_num_steps == 1:
            score_list.append(tree_info[0])
            token_list.append(tree_info[1])
            parents_list.append(tree_info[2])
        else:
            for i in range(self.speculative_num_steps):
                score_list.append(tree_info[0][:, :, i].unsqueeze(-1))
                token_index = tree_info[1][:, i].unsqueeze(-1)
                token_list.append(token_index)
                if i == 0:
                    parents_list.append(tree_info[2])
                else:
                    parents_list.append(
                        torch.full(
                            (tree_info[2].size(0), 1),
                            i,
                            dtype=torch.long,
                            device=tree_info[2].device,
                        )
                    )

        return organize_draft_results(
            score_list, token_list, parents_list, self.speculative_num_draft_tokens
        )

    def _make_eager_step_forward_batch(
        self,
        base_batch: ForwardBatch,
        *,
        step: int,
        live_input_ids: torch.Tensor,
        live_hidden_states: Optional[torch.Tensor],
        select_index: Optional[torch.Tensor],
    ) -> ForwardBatch:
        """Keep padding and attention metadata local to each eager draft step."""
        step_spec_info = copy.copy(base_batch.spec_info)
        step_spec_info.hidden_states = live_hidden_states
        step_spec_info.select_index = select_index
        # Padding can mutate speculative, sampling and LoRA metadata in place.
        step_fb = replace(
            base_batch,
            input_ids=live_input_ids,
            spec_info=step_spec_info,
            sampling_info=copy.copy(base_batch.sampling_info),
            lora_ids=copy.copy(base_batch.lora_ids),
            capture_hidden_mode=self._draft_step_capture_mode(
                step, base_batch.capture_hidden_mode
            ),
            # Each step runner owns its own attention backend and planning
            # state; never inherit runner[0]'s forward_metadata_ready mark.
            forward_metadata_ready=False,
            forward_metadata_planned_bs=None,
            forward_metadata_planned_num_tokens=None,
            forward_metadata_replan_equivalent=False,
        )
        step_runner = self.draft_runner_list[step]
        step_fb.req_to_token_pool = step_runner.req_to_token_pool
        step_fb.token_to_kv_pool = step_runner.token_to_kv_pool
        return step_fb

    def _draft_step_capture_mode(
        self, step: int, mode: CaptureHiddenMode
    ) -> CaptureHiddenMode:
        return draft_step_capture_mode(
            chain_mtp_hidden_states=self.chain_mtp_hidden_states,
            step=step,
            num_steps=self.speculative_num_steps,
            mode=mode,
        )

    def _apply_deferred_mamba_init_to_draft_pools(self, forward_batch) -> None:
        if (
            self.draft_runner.model_config.hf_config.architectures[0]
            != "InklingForConditionalGenerationMTP"
        ):
            return
        fm = forward_batch.forward_mode
        if not (fm.is_extend(include_draft_extend_v2=True) or fm.is_decode()):
            return
        clear = forward_batch.mamba_clear_indices
        cow_src = forward_batch.mamba_cow_src_indices
        cow_dst = forward_batch.mamba_cow_dst_indices
        if (clear is None or len(clear) == 0) and (
            cow_src is None or len(cow_src) == 0
        ):
            return
        seen = set()
        for runner in self.draft_runner_list:
            req_pool = runner.req_to_token_pool
            pool = runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
            if id(pool) in seen:
                continue
            seen.add(id(pool))
            # The pool is a PHYSICAL store; the unified allocator hands out
            # virtual slot ids (identity on a static pool).
            state_ids = runner.runner_ids.state_ids(req_pool.state_sub_pool)
            if clear is not None and len(clear) > 0:
                pool.clear_slots(state_ids.ids(clear))
            if cow_src is not None and len(cow_src) > 0:
                pool.copy_from(state_ids.ids(cow_src), state_ids.ids(cow_dst))
        forward_batch.mamba_clear_indices = None
        forward_batch.mamba_cow_src_indices = None
        forward_batch.mamba_cow_dst_indices = None

    def _draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        iteration_ids: Optional[IterationIds] = None,
        mm_input_embeds: Optional[torch.Tensor] = None,
    ):
        # The draft embed clamps unconditionally (to tolerate multimodal pad
        # sentinels), so probe next_token_ids here first -- otherwise a corrupted id
        # would be clamped away instead of surfacing.
        maybe_detect_oob(
            next_token_ids,
            0,
            self.model_config.vocab_size,
            "draft_extend_for_prefill: next_token_ids before draft embed",
        )

        extend_input = EagleDraftExtendInput(
            hidden_states=target_hidden_states,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )
        batch.spec_info = extend_input

        # Chain-style MTP needs FULL to get all-token hidden states;
        # non-chain only needs LAST (the target model's hidden states).
        # STANDALONE skips hidden states end-to-end.
        if self.speculative_algorithm.is_standalone():
            draft_capture_hidden_mode = CaptureHiddenMode.NULL
        elif self.chain_mtp_hidden_states:
            draft_capture_hidden_mode = CaptureHiddenMode.FULL
        else:
            draft_capture_hidden_mode = CaptureHiddenMode.LAST

        forward_batch = ForwardBatch.init_new(
            batch,
            self.draft_runner_list[0],
            capture_hidden_mode=draft_capture_hidden_mode,
            return_hidden_states_before_norm=True,
            iteration_ids=iteration_ids,
        )

        self._apply_deferred_mamba_init_to_draft_pools(forward_batch)

        # TODO: same chunked-prefill chain divergence as PR #26329.
        if not batch.forward_mode.is_idle():
            rotate_input_ids(
                forward_batch.input_ids,
                forward_batch.extend_start_loc,
                forward_batch.extend_seq_lens,
                next_token_ids,
            )
            if self.draft_consumes_mm_input_embeds and mm_input_embeds is not None:
                forward_batch.mm_input_embeds = _rotate_mm_input_embeds(
                    mm_input_embeds,
                    forward_batch.extend_start_loc,
                    forward_batch.extend_seq_lens,
                    forward_batch.extend_seq_lens_cpu,
                )
                forward_batch.replace_embeds = None
                forward_batch.replace_positions = None

        self._seed_boundary_kv_stash(forward_batch, target_hidden_states)

        topk_p_list = []
        topk_index_list = []
        draft_probs_list = []
        for step in range(self.speculative_num_steps):
            step_runner = self.draft_runner_list[step]
            # DP/MLP-sync padding mutates ForwardBatch fields in place. Keep
            # those per-runner mutations from leaking into the next MTP step.
            step_forward_batch = replace(
                forward_batch,
                capture_hidden_mode=self._draft_step_capture_mode(
                    step, draft_capture_hidden_mode
                ),
                forward_metadata_ready=False,
                forward_metadata_planned_bs=None,
                forward_metadata_planned_num_tokens=None,
                forward_metadata_replan_equivalent=False,
            )
            step_forward_batch.req_to_token_pool = step_runner.req_to_token_pool
            step_forward_batch.token_to_kv_pool = step_runner.token_to_kv_pool
            with self._draft_canary_ctx(step_forward_batch, steps=[step]):
                output: ModelRunnerOutput = step_runner.forward(step_forward_batch)
            maybe_detect_nan(
                output.logits_output.next_token_logits,
                f"draft_extend_for_prefill step {step}",
            )
            maybe_detect_inf(
                output.logits_output.next_token_logits,
                f"draft_extend_for_prefill step {step}",
            )
            if self.use_rejection_sampling and self.topk == 1:
                probs, topk_p, topk_index = sample_draft_proposal(
                    output.logits_output.next_token_logits,
                    forward_batch.sampling_info.temperatures,
                    # Greedy argmax is free in the fused kernel; the stock chain would add a full-vocab one.
                    forward_batch.sampling_info.top_ks
                    if self.use_fused_draft_sample
                    else None,
                    sampling_seeds=forward_batch.sampling_info.sampling_seeds,
                    positions=forward_batch.seq_lens,
                    draft_step=step,
                    fused=self.use_fused_draft_sample,
                )
                draft_probs_list.append(probs)
            else:
                probs = torch.softmax(output.logits_output.next_token_logits, dim=-1)
                topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
            topk_p_list.append(topk_p)
            topk_index_list.append(topk_index)
            if (
                self.chain_mtp_hidden_states
                and step < self.speculative_num_steps - 1
                and output.logits_output.hidden_states is not None
            ):
                forward_batch.spec_info.hidden_states = (
                    output.logits_output.hidden_states
                )
            if forward_batch.extend_seq_lens is not None:
                rotate_input_ids(
                    forward_batch.input_ids,
                    forward_batch.extend_start_loc,
                    forward_batch.extend_seq_lens,
                    topk_index,
                )
                if (
                    forward_batch.mm_input_embeds is not None
                    and step < self.speculative_num_steps - 1
                ):
                    source_mm_embeds = (
                        step_forward_batch.mm_input_embeds
                        if step_forward_batch.mm_input_embeds is not None
                        else forward_batch.mm_input_embeds
                    )
                    forward_batch.mm_input_embeds = _rotate_mm_input_embeds(
                        source_mm_embeds[: forward_batch.mm_input_embeds.shape[0]],
                        forward_batch.extend_start_loc,
                        forward_batch.extend_seq_lens,
                        forward_batch.extend_seq_lens_cpu,
                    )

        next_draft_input = EagleDraftInput(
            topk_p=torch.cat(topk_p_list, dim=1),
            topk_index=torch.cat(topk_index_list, dim=1),
            # Chain-style left the last step's hidden_states on the extend
            # input; non-chain keeps the target hidden states.
            hidden_states=extend_input.hidden_states,
            bonus_tokens=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )
        # q [bs, num_steps, vocab] for the first verify's Leviathan step (rejection only).
        next_draft_input.draft_probs = (
            torch.stack(draft_probs_list, dim=1)
            if self.use_rejection_sampling and draft_probs_list
            else None
        )

        return next_draft_input

    def _draft_extend_plan_for_decode(self, batch: ScheduleBatch) -> bool:
        runner = self.cuda_graph_runner_for_draft_extend
        if runner is None:
            return False
        assert self.draft_extend_attn_backend_list, (
            "Draft graphs require initialized attention backends"
        )
        target_graph = self.target_worker.model_runner.decode_cuda_graph_runner
        # In-graph mapping reads still require the final draft fence.
        if (
            batch.forward_mode.is_idle()
            or getattr(target_graph, "in_graph_metadata_prep_done", None) is None
            or not all(
                b.supports_draft_extend_metadata_staging
                and not b.draft_extend_metadata_captured_in_graph()
                for b in self.draft_extend_attn_backend_list
            )
            or self.draft_runner_list[0].runner_ids.is_translating
            or runner.require_mlp_tp_gather
            or len(batch.seq_lens) > runner.max_bs
            or (runner.disable_padding and len(batch.seq_lens) not in runner.capture_bs)
        ):
            return False
        assert self.topk == 1, "Draft-extend metadata staging requires topk=1"
        locs, positions = self._compute_boundary_kv_locs_positions(batch)
        if locs is None:
            from sglang.kernels.ops.speculative.cache_locs import (
                assign_extend_cache_locs_uniform_func,
            )

            locs = assign_extend_cache_locs_uniform_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                batch_size=len(batch.seq_lens),
                draft_token_num=self.speculative_num_draft_tokens,
                device=batch.device,
            )
        seq_lens = batch.seq_lens + self.speculative_num_draft_tokens
        runner.stage_shared_reads(
            seq_lens=seq_lens,
            req_pool_indices=batch.req_pool_indices,
            out_cache_loc=locs,
            positions=positions,
            # Both loc sources read req_to_token untranslated: `locs` is virtual.
            out_cache_loc_virtual=locs,
            iteration_ids=self.draft_runner_list[0].runner_ids.plan(
                req_pool_indices=batch.req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                write_virtual=locs,
            ),
        )
        return True

    def _draft_extend_for_decode(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        *,
        staged: bool = False,
        iteration_ids: Optional[IterationIds] = None,
    ):
        draft_extend_input = EagleDraftExtendInput(
            hidden_states=batch_result.logits_output.hidden_states,
            # Actual width: the multi-layer chain fills num_steps + 1 rows/req,
            # plus the boundary-KV front rows when the widened window is active
            # (must match the capture width in the draft-extend graph runner).
            num_tokens_per_req=self.speculative_num_steps
            + 1
            + self.draft_extend_num_front_tokens,
            num_tokens_for_logprob_per_req=1,
            num_front_tokens=self.draft_extend_num_front_tokens,
        )

        if staged and self.draft_extend_num_front_tokens:
            runner = self.cuda_graph_runner_for_draft_extend
            num_tokens = len(batch.seq_lens) * runner.captured_req_width
            boundary_kv_locs = runner.buffers.out_cache_loc[:num_tokens]
            boundary_kv_positions = runner.buffers.positions[:num_tokens]
        else:
            boundary_kv_locs, boundary_kv_positions = (
                self._compute_boundary_kv_locs_positions(batch)
            )
        boundary_kv_ready_event = None
        if boundary_kv_locs is not None and self.plan_stream:
            boundary_kv_ready_event = torch.get_device_module(self.device).Event()
            boundary_kv_ready_event.record()

        with self.plan_stream_ctx:
            if boundary_kv_ready_event is not None:
                self.plan_stream.wait_event(boundary_kv_ready_event)
            forward_batch = prepare_for_draft_extend(
                draft_extend_input,
                batch,
                batch_result.next_token_ids,
                self.speculative_num_draft_tokens,
                self.draft_runner_list[0],
                self.cuda_graph_runner_for_draft_extend,
                return_hidden_states_before_norm=True,
                widened_out_cache_loc=boundary_kv_locs,
                widened_positions=boundary_kv_positions,
                iteration_ids=iteration_ids,
            )

        if self.plan_stream:
            torch.get_device_module(self.device).current_stream().wait_stream(
                self.plan_stream
            )

        self._apply_deferred_mamba_init_to_draft_pools(forward_batch)
        self._fill_boundary_kv_front_and_update_stash(
            batch,
            forward_batch,
            batch_result.next_token_ids,
            batch_result.logits_output.hidden_states,
            batch_result.accept_lens,
        )

        # `batch_result.accept_lens` includes the bonus token, so drafts-only
        # is accept_lens - 1. Stash on spec_info for the cuda-graph prepare().
        forward_batch.spec_info.num_correct_drafts = batch_result.accept_lens - 1
        forward_batch.spec_info.num_accept_tokens = batch_result.accept_lens

        can_run_decode_cuda_graph = (
            self.cuda_graph_runner_for_draft_extend
            and self.cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
        )
        ret_topk_p_list = []
        ret_topk_index_list = []
        ret_topk_p_table = None
        ret_topk_index_table = None
        ret_draft_probs_list = []
        ret_draft_probs = None

        if can_run_decode_cuda_graph:
            # Graph replay bypasses ModelRunner.forward, which emits the
            # step[...] trace span for every other phase; emit it here.
            # Every step's bracket spans the loop: the single-CG runner replays
            # all steps at step 0.
            with (
                forward_nvtx_range(build_step_span_name(forward_batch)),
                self._draft_canary_ctx(
                    forward_batch, steps=range(self.speculative_num_steps)
                ),
            ):
                cgr = self.cuda_graph_runner_for_draft_extend
                # Populate the single shared buffer set once; each step replays
                # against it and the chain is advanced in place between steps.
                cgr.prepare(forward_batch, staged=staged)
                rotates_in_graph = cgr.rotates_in_graph
                samples_in_graph = cgr.samples_in_graph
                for step in range(self.speculative_num_steps):
                    _out, ret_topk_p, ret_topk_index = cgr.replay(step)
                    # Rejection sampling on a runner whose graphs don't sample
                    # re-picks X ~ q here so the rotation carries it to step N+1;
                    # otherwise the graph drew X (q cloned after the loop).
                    if (
                        self.use_rejection_sampling
                        and self.topk == 1
                        and not samples_in_graph
                    ):
                        if cgr.prune_draft_extend_logits:
                            step_logits = _out.next_token_logits
                        else:
                            sel = cgr.buffers.select_index[: cgr.raw_bs]
                            step_logits = _out.next_token_logits[sel]
                        probs, ret_topk_p, ret_topk_index = sample_draft_proposal(
                            step_logits,
                            forward_batch.sampling_info.temperatures,
                            # Greedy argmax is free in the fused kernel; the stock chain would add a full-vocab one.
                            forward_batch.sampling_info.top_ks
                            if self.use_fused_draft_sample
                            else None,
                            sampling_seeds=forward_batch.sampling_info.sampling_seeds,
                            positions=forward_batch.seq_lens,
                            draft_step=step,
                            fused=self.use_fused_draft_sample,
                        )
                        ret_draft_probs_list.append(probs)
                    if rotates_in_graph:
                        # Single-CG step outputs coexist until the trailing cat.
                        ret_topk_p_list.append(ret_topk_p)
                        ret_topk_index_list.append(ret_topk_index)
                    else:
                        # Per-step graphs share the global graph pool; allocate one
                        # independent [bs, num_steps * width] table per round and write
                        # each step directly in place (drops per-step clone + tail cat).
                        p_width = ret_topk_p.shape[1]
                        i_width = ret_topk_index.shape[1]
                        if ret_topk_p_table is None:
                            ret_topk_p_table = torch.empty(
                                (
                                    ret_topk_p.shape[0],
                                    self.speculative_num_steps * p_width,
                                ),
                                dtype=ret_topk_p.dtype,
                                device=ret_topk_p.device,
                            )
                            ret_topk_index_table = torch.empty(
                                (
                                    ret_topk_index.shape[0],
                                    self.speculative_num_steps * i_width,
                                ),
                                dtype=ret_topk_index.dtype,
                                device=ret_topk_index.device,
                            )
                        ret_topk_p_table[
                            :, step * p_width : (step + 1) * p_width
                        ].copy_(ret_topk_p)
                        ret_topk_index_table[
                            :, step * i_width : (step + 1) * i_width
                        ].copy_(ret_topk_index)
                    # Advance the draft chain by rotating the shared input_ids window
                    # in place; step N+1's graph then reads the rotated values. The
                    # single-CG runner rotates in-graph, so skip the worker-side rotate.
                    if step < self.speculative_num_steps - 1 and not rotates_in_graph:
                        rotate_input_ids(
                            cgr.buffers.input_ids[: cgr.raw_num_tokens],
                            cgr.buffers.extend_start_loc[: cgr.raw_bs],
                            cgr.buffers.extend_seq_lens[: cgr.raw_bs],
                            ret_topk_index,
                            cgr.buffers.select_index[: cgr.raw_bs],
                        )
                if samples_in_graph:
                    ret_draft_probs = cgr.clone_draft_probs()
        else:
            logger.warning_once(
                "can't use cuda graph for draft extend! may have correctness issue!"
            )
            select_index = (
                torch.arange(len(batch.seq_lens), device=self.device)
                * (
                    self.speculative_num_draft_tokens
                    + self.draft_extend_num_front_tokens
                )
                + self.draft_extend_num_front_tokens
                + batch_result.accept_lens
                - 1
            )
            if self.cuda_graph_runner_for_draft_extend:
                prune_logits = (
                    self.cuda_graph_runner_for_draft_extend.prune_draft_extend_logits
                )
            else:
                prune_logits = not require_gathered_buffer()
            live_bs = forward_batch.seq_lens.shape[0]
            live_num_tokens = forward_batch.input_ids.shape[0]
            # Rotate a private buffer between steps. Padding rebinds the step's
            # input_ids, so the live tokens only need to be copied once.
            live_input_ids = forward_batch.input_ids.clone()
            live_hidden_states = forward_batch.spec_info.hidden_states
            for step in range(self.speculative_num_steps):
                step_runner = self.draft_runner_list[step]
                step_forward_batch = self._make_eager_step_forward_batch(
                    forward_batch,
                    step=step,
                    live_input_ids=live_input_ids,
                    live_hidden_states=live_hidden_states,
                    select_index=select_index if prune_logits else None,
                )
                if not step_forward_batch.forward_mode.is_idle():
                    # An idle round (DP attention: this rank has no requests) has nothing
                    # to plan pre-pad. Avoid raising when seq_lens is empty here.
                    init_draft_extend_metadata(
                        step_forward_batch, step_runner.attn_backend
                    )
                with self._draft_canary_ctx(step_forward_batch, steps=[step]):
                    draft_logits_output = step_runner.forward(step_forward_batch)
                raw_logits = draft_logits_output.logits_output.next_token_logits
                if prune_logits:
                    logits_sel = raw_logits[:live_bs]
                else:
                    logits_sel = raw_logits[select_index]
                if self.use_rejection_sampling and self.topk == 1:
                    probs, ret_topk_p, ret_topk_index = sample_draft_proposal(
                        logits_sel,
                        forward_batch.sampling_info.temperatures,
                        # Greedy argmax is free in the fused kernel; the stock chain would add a full-vocab one.
                        forward_batch.sampling_info.top_ks
                        if self.use_fused_draft_sample
                        else None,
                        sampling_seeds=forward_batch.sampling_info.sampling_seeds,
                        positions=forward_batch.seq_lens,
                        draft_step=step,
                        fused=self.use_fused_draft_sample,
                    )
                    ret_draft_probs_list.append(probs)
                else:
                    probs = torch.softmax(logits_sel, dim=-1)
                    ret_topk_p, ret_topk_index = fast_topk(probs, self.topk, dim=-1)
                # Chain-style: carry only live hidden states and rotated live
                # input_ids into step + 1, keeping step padding strictly local.
                if (
                    self.chain_mtp_hidden_states
                    and step < self.speculative_num_steps - 1
                    and draft_logits_output.logits_output.hidden_states is not None
                ):
                    live_hidden_states = (
                        draft_logits_output.logits_output.hidden_states[
                            :live_num_tokens
                        ]
                    )
                if (
                    forward_batch.extend_seq_lens is not None
                    and live_bs > 0
                    and step < self.speculative_num_steps - 1
                ):
                    rotate_input_ids(
                        live_input_ids,
                        forward_batch.extend_start_loc,
                        forward_batch.extend_seq_lens,
                        ret_topk_index,
                        select_index,
                    )
                ret_topk_p_list.append(ret_topk_p)
                ret_topk_index_list.append(ret_topk_index)

        next_draft_input = batch_result.next_draft_input
        if ret_topk_p_table is not None:
            next_topk_p = ret_topk_p_table
            next_topk_index = ret_topk_index_table
        else:
            next_topk_p = torch.cat(ret_topk_p_list, dim=1)
            next_topk_index = torch.cat(ret_topk_index_list, dim=1)
        (
            next_draft_input.topk_p,
            next_draft_input.topk_index,
            next_draft_input.hidden_states,
        ) = (
            next_topk_p,
            next_topk_index,
            None,
        )
        # Under rejection sampling, carry the per-chain-step draft distributions
        # q [bs, num_steps, vocab] so the next verify runs Leviathan (accept iff
        # coin*q < p). None otherwise (default target-only tree sampling).
        if ret_draft_probs is None and ret_draft_probs_list:
            ret_draft_probs = torch.stack(ret_draft_probs_list, dim=1)
        next_draft_input.draft_probs = ret_draft_probs

        self.last_draft_extend_staged = bool(
            staged and can_run_decode_cuda_graph and batch_result.can_run_cuda_graph
        )

        if self.last_draft_extend_staged:
            self._finish_staged_reads()

    def _finish_staged_reads(self) -> None:
        """Staging covers attention. Draft canaries still read during replay.

        The scheduler takes the target's event for a staged extend. Advance
        that boundary to the last draft's marker, or withhold the event if a
        late reader or a missing marker prevents early reuse.
        """
        target = self.target_worker.model_runner
        if target.shared_read_done_event is None:
            return
        if not any(r.canary_manager is not None for r in self.draft_runner_list):
            return
        last = self.cuda_graph_runner_for_draft_extend.runners[-1]
        late = any(
            r.canary_manager is not None
            and r.canary_manager.reads_shared_tables_after_forward
            for r in self.draft_runner_list
        )
        target.shared_read_done_event = (
            None if late or last is None else last.canary_read_done
        )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ):
        self._wait_for_fused_hicache_load(batch)
        self.last_draft_extend_staged = False
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            target_capture_mode = (
                CaptureHiddenMode.NULL
                if self.speculative_algorithm.is_standalone()
                else CaptureHiddenMode.FULL
            )
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=target_capture_mode,
                return_iteration_ids=True,
            )
            iteration_ids, batch_output.iteration_ids = batch_output.iteration_ids, None

            # Spec_v2 convention: batch.seq_lens = length BEFORE this iter's tokens.
            # Extend processed L prompt tokens; next verify iter expects same L.
            batch_output.new_seq_lens = batch.seq_lens
            # Publish before draft_extend so the fence is at target-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            with draft_model_scope():
                batch_output.next_draft_input = self._draft_extend_for_prefill(
                    batch,
                    batch_output.logits_output.hidden_states,
                    batch_output.next_token_ids,
                    iteration_ids=iteration_ids,
                    mm_input_embeds=batch_output.logits_output.mm_input_embeds,
                )
            return batch_output
        else:
            if batch.spec_info is None:
                capture_mode = (
                    CaptureHiddenMode.NULL
                    if self.speculative_algorithm.is_standalone()
                    else CaptureHiddenMode.LAST
                )
                hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                    self.draft_runner
                )
                batch.spec_info = EagleDraftInput.create_idle_input(
                    device=self.device,
                    hidden_size=hidden_size,
                    dtype=hidden_dtype,
                    topk=self.topk * self.speculative_num_steps,
                    capture_hidden_mode=capture_mode,
                )
            with draft_model_scope():
                verify_input: EagleVerifyInput = self.draft(batch)
                assert verify_input.is_verify_input()
                batch.spec_info = verify_input
                staged = self._draft_extend_plan_for_decode(batch)
            batch_output = self.verify(batch)
            # Publish before draft_extend so the fence is at verify-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            with draft_model_scope():
                self._draft_extend_for_decode(
                    batch,
                    batch_output,
                    staged=staged,
                    iteration_ids=verify_input.iteration_ids,
                )
            return batch_output

    def verify(self, batch: ScheduleBatch):
        return run_eagle_worker_verify(
            self,
            batch,
            finalize_tree_path=False,
            use_compact_verify=False,
        )
