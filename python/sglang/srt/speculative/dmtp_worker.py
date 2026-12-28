from __future__ import annotations

import logging
from contextlib import contextmanager
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.model_execution import (
    ModelRole,
    draft_model_scope,
    in_draft_model_scope,
    resolve_model_execution_configs,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.speculative import eagle_megakernel
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.srt.speculative.dflash_worker_v2 import (
    DFlashWorkerV2,
    _SelectorDraftSampler,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.draft_worker_common import (
    alloc_draft_runner_memory_pool,
    build_draft_model_runner,
    collect_cuda_graph_runners,
)
from sglang.srt.speculative.eagle_draft_extend import (
    DraftExtendHost,
    bind_shared_draft_embed_and_head,
    can_split_prefill_draft_extend,
    capture_draft_extend_cuda_graph,
    draft_extend_for_decode,
    draft_extend_for_prefill,
    ensure_dsa_extend_topk_buf,
    init_draft_token_map,
    init_dsa_index_share_state,
    refresh_nvfp4_draft_lm_head_copy,
)
from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime
from sglang.srt.speculative.eagle_worker_common import check_draft_branch_tail_copy
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    draft_pp_context,
    draft_tp_context,
    get_plan_stream,
    use_fused_draft_sample,
)
from sglang.srt.utils.device import is_hip

_is_hip = is_hip()

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner import BaseRunner


@in_draft_model_scope
def _tail_lattice(draft_model, hidden_states, t1, num_pred):
    # Legacy 9/9 scores 1..7; an 8/9 draft scores those same seven
    # queries, including its last slot. Slot zero is never scored.
    pred_hidden = hidden_states[:, 1 : 1 + num_pred]
    bs, num_pred = pred_hidden.shape[:2]
    candidate_ids, unary_logits = draft_model.compute_candidates(
        pred_hidden.reshape(bs * num_pred, -1)
    )
    candidate_ids = candidate_ids.view(bs, num_pred, -1)
    return candidate_ids, draft_model.candidate_selector.build_lattice(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits.view(bs, num_pred, -1),
        hidden_states=pred_hidden,
        anchor_token_ids=t1,
    )


class _DMTPSelectorDraftSampler(_SelectorDraftSampler):
    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "fused_select": None})
        self.draft_block_size = int(self.draft_model.block_size)
        self.tail_uniforms = torch.empty(
            (self.max_bs, self.block_size - 2),
            dtype=torch.float32,
            device=self.uniforms.device,
        )

    def __call__(self, hidden_states, input_ids, req_pool_indices):
        bs = hidden_states.shape[0] // self.draft_block_size
        self._resolve_rows(bs, req_pool_indices)
        block_ids = input_ids.view(bs, self.draft_block_size)
        candidate_ids, scores = _tail_lattice(
            self.draft_model,
            hidden_states.view(bs, self.draft_block_size, -1),
            block_ids[:, 1],
            self.block_size - 2,
        )
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.tail_uniforms[:bs].uniform_(),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        out = self.out[: bs * (self.block_size - 1)].view(bs, -1)
        out[:, 0].copy_(block_ids[:, 1])
        out[:, 1:].copy_(tokens)
        self.candidate_out[:bs, 1:].copy_(candidate_ids)
        self.q_out[:bs, 1:].copy_(q_rows)


class _HiddenOnlyExtendRuntime(EagleDraftRuntime):
    def __init__(self):
        self.in_graph = False

    def extend_tokens(self, *, runner, batch, stock, active=True):
        del runner, batch, stock
        self.in_graph = active
        return None, None, None


class _T1Proposer:
    def __init__(self, *, mixer, lm_head, conditioner, top_k, state, max_bs, device):
        self.mixer = mixer
        self.lm_head = lm_head
        self.conditioner = conditioner
        self.top_k = top_k
        self.state = state
        self.max_bs = max_bs
        self.slots = torch.arange(top_k, device=device)
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.uniforms = torch.empty((max_bs,), dtype=torch.float32, device=device)

    def stage(self, *, temperatures, greedy_mask):
        bs = temperatures.shape[0]
        self.temperatures[:bs].copy_(temperatures)
        self.greedy_mask[:bs].copy_(greedy_mask)

    def propose(self, mtp_hidden, rows, temperatures, greedy_mask, uniforms):
        head_hidden, _ = self.mixer.mix(mtp_hidden)
        candidate_ids, logits, _ = candidate_topk(head_hidden, self.lm_head, self.top_k)
        if (
            logits.is_cuda
            and torch.version.hip is None
            and logits.dtype == torch.float32
            and self.top_k == 16
        ):
            from sglang.kernels.ops.speculative.dmtp import dmtp_sample_scatter

            state = self.state
            dmtp_sample_scatter(
                logits,
                candidate_ids,
                temperatures,
                greedy_mask,
                uniforms,
                rows,
                self.conditioner(head_hidden),
                state.tokens,
                state.candidate_ids,
                state.q,
                state.residual,
            )
            return
        argmax = logits.argmax(dim=-1, keepdim=True)
        greedy = greedy_mask[:, None]
        q = torch.where(
            greedy,
            (self.slots == argmax).float(),
            torch.softmax(logits.float() / temperatures[:, None], dim=-1),
        )
        sampled = (
            (q.cumsum(dim=-1) < uniforms[:, None])
            .sum(dim=-1, keepdim=True)
            .clamp_max_(self.top_k - 1)
        )
        choice = torch.where(greedy, argmax, sampled)
        state = self.state
        state.tokens.index_copy_(0, rows, candidate_ids.gather(1, choice)[:, 0])
        state.candidate_ids.index_copy_(0, rows, candidate_ids)
        state.q.index_copy_(0, rows, q)
        state.residual.index_copy_(0, rows, self.conditioner(head_hidden))

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        del runner, num_tokens
        if not forward_batch.forward_mode.is_draft_extend_v2():
            return
        bs = forward_batch.batch_size
        self.propose(
            out.hidden_states,
            forward_batch.req_pool_indices,
            self.temperatures[:bs],
            self.greedy_mask[:bs],
            self.uniforms[:bs].uniform_(),
        )


class DMTPWorkerV2(DFlashWorkerV2):
    _selector_sampler_cls = _DMTPSelectorDraftSampler
    _mtp_extend_graph_runner: Optional[BaseRunner] = None
    _mtp_draft_lm_head_nvfp4: bool = False

    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        parallel = get_parallel()
        if (
            parallel.pp_size != 1
            or parallel.attn_dp_enabled
            or parallel.attn_cp_size != 1
            or parallel.attn_dcp_size != 1
            or get_disagg().disaggregation_mode != "null"
            or get_memory().enable_hierarchical_cache
        ):
            raise ValueError(
                "DMTP supports TP only, without PD disaggregation or HiCache."
            )
        super().__init__(server_args, gpu_id, nccl_port, target_worker)
        self._validate_draft()

        target_model = target_worker.model_runner.model
        if not hasattr(target_model, "capture_hc_with_aux"):
            raise ValueError(
                f"DMTP needs a target with native HC MTP, got {type(target_model).__name__}."
            )
        target_model.capture_hc_with_aux = True
        self._aux_width = self.draft_model.num_context_features * int(
            self.draft_model.config.hidden_size
        )
        self._lm_head = unwrap_lora_layer(target_model.lm_head)
        self._t1_top_k = self.selector.top_k
        self._mtp_spec = dict(
            speculative_algorithm="EAGLE",
            speculative_draft_model_path=get_model().model_path,
            speculative_draft_model_revision=get_model().revision,
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=self.block_size,
            speculative_draft_attention_backend=None,
        )

        with get_spec().override(
            **{**self._mtp_spec, "speculative_num_draft_tokens": 2}
        ):
            self._mtp_execution_configs = self._resolve_mtp_execution_configs(
                server_args, target_worker
            )
        self._mtp_hot_token_id = None
        self._mtp_draft_lm_head_nvfp4 = False
        self._mtp_embed_and_head_shared = False
        self._mtp_use_fused_draft_sample = False
        self._mtp_extend_attn_backend = None
        self._mtp_extend_graph_runner = None
        self._mtp_draft_runtime: EagleDraftRuntime = _HiddenOnlyExtendRuntime()
        self._mtp_dsa_extend_topk_buf: Optional[torch.Tensor] = None
        self._mtp_plan_stream, self._mtp_plan_stream_ctx = get_plan_stream(self.device)
        with self._mtp_build_scope(speculative_num_draft_tokens=2):
            self._mtp_parallel_layout = resolve_draft_parallel_layout(
                model_draft_parallel_spec(
                    target_worker.model_runner.spec_aux_config.draft_model_config,
                    spec_algorithm=SpeculativeAlgorithm.EAGLE,
                )
            )
            load_group = get_pp_stage_load_group()
            with draft_tp_context(self._mtp_parallel_layout), draft_pp_context():
                self._mtp_runner = build_draft_model_runner(
                    server_args=server_args,
                    gpu_id=gpu_id,
                    nccl_port=nccl_port,
                    target_model_config=target_worker.model_runner.model_config,
                    load_group=load_group,
                )
            self._mtp_dsa_state = init_dsa_index_share_state(self._mtp_runner, topk=1)
            self._mtp_can_split_prefill = can_split_prefill_draft_extend(
                self._mtp_runner
            )
            if envs.SGLANG_ENABLE_EMBED_REPLICATION.get():
                self._share_mtp_embed_and_head()

        mtp_model = self._mtp_runner.model
        if not hasattr(mtp_model, "draft_extend_hidden_only"):
            raise ValueError(
                "DMTP needs an MTP model with a hidden-only draft extend, got "
                f"{type(mtp_model).__name__}."
            )
        mtp_model.draft_extend_hidden_only = True
        self._t1_state = None
        self._t1_proposer = None
        if get_parallel().tp_rank == 0:
            logger.info(
                "DMTP: native MTP proposes slot 1, the DFlash2 draft slots 2..%d.",
                self.block_size - 1,
            )

    def _share_mtp_embed_and_head(self) -> None:
        self._mtp_hot_token_id = init_draft_token_map(SpeculativeAlgorithm.EAGLE)
        self._mtp_hot_token_id, nvfp4 = bind_shared_draft_embed_and_head(
            target_worker=self.target_worker,
            draft_runner=self._mtp_runner,
            speculative_algorithm=SpeculativeAlgorithm.EAGLE,
            hot_token_id=self._mtp_hot_token_id,
        )
        if nvfp4:
            self._mtp_draft_lm_head_nvfp4 = True
        self._mtp_embed_and_head_shared = True

    def _get_mtp_dsa_extend_topk_buf(self, num_tokens: int) -> torch.Tensor:
        self._mtp_dsa_extend_topk_buf = ensure_dsa_extend_topk_buf(
            self._mtp_dsa_extend_topk_buf,
            num_tokens=num_tokens,
            width=self._mtp_dsa_state.seed_topk_width,
            device=self.device,
        )
        return self._mtp_dsa_extend_topk_buf[:num_tokens]

    def _resolve_draft_block_size(self) -> int:
        dflash_config = self.draft_model.config.dflash_config
        draft_slots = int(
            dflash_config.get(
                "block_size",
                getattr(self.draft_model.config, "block_size", self.block_size),
            )
        )
        verify_slots = int(self.block_size)
        requested = get_spec().speculative_dflash_block_size
        expected = {
            "mtp_t1_input_slot": 1,
            "known_prefix_tokens": 2,
            "mtp_proposal_token_count": 1,
            "dflash_proposal_token_count": verify_slots - 2,
            "total_proposal_token_count": verify_slots,
            "scored_query_slots": list(range(1, verify_slots - 1)),
        }
        mismatched = {
            key: dflash_config.get(key)
            for key, value in expected.items()
            if dflash_config.get(key) != value
        }
        if (
            mismatched
            or dflash_config.get("mtp_drop_anchor", False)
            or self.draft_model.shift_label
            or draft_slots not in (verify_slots, verify_slots - 1)
            or draft_slots < 2
            or (requested is not None and int(requested) != draft_slots)
        ):
            raise ValueError(
                "DMTP needs a dual-anchor [A, T1, MASK ...] layout with "
                "draft_slots == verify_slots or verify_slots - 1, and all "
                "scored_query_slots == range(1, verify_slots - 1); "
                f"draft_slots={draft_slots}, verify_slots={verify_slots}, "
                f"--speculative-dflash-block-size={requested}, mismatches={mismatched}."
            )
        return draft_slots

    def _validate_draft(self) -> None:
        self._resolve_draft_block_size()
        if (
            self.selector is None
            or self.draft_model.mtp_prefix_conditioner is None
            or self.lilicorr is not None
            or self._is_domino
            or self.use_compact_draft_cache
            or get_spec().speculative_dflash_draft_kv_ring
            or self._megakernel_dflash_runtime is not None
            or getattr(self.draft_model, "own_lm_head", None) is not None
            or self._verify_planner is not None
            or self._acceptance_estimator is not None
        ):
            raise ValueError(
                "DMTP needs a DFlash2 selector draft with a T1 residual, on the "
                "shared draft KV and the stock verify."
            )

    @staticmethod
    def _resolve_mtp_execution_configs(server_args, target_worker):
        mtp_config = ModelConfig.from_server_args(
            server_args,
            model_path=get_model().model_path,
            model_revision=get_model().revision,
            is_draft_model=True,
        )
        resolved = resolve_model_execution_configs(
            {
                ModelRole.TARGET: target_worker.model_runner.model_config,
                ModelRole.DRAFT: mtp_config,
            }
        )
        return MappingProxyType(
            {
                **get_model().execution_configs,
                ModelRole.DRAFT: resolved[ModelRole.DRAFT],
            }
        )

    @contextmanager
    def _mtp_build_scope(self, **spec_overrides):
        with (
            get_spec().override(**{**self._mtp_spec, **spec_overrides}),
            get_model().override(execution_configs=self._mtp_execution_configs),
        ):
            yield

    @contextmanager
    def _mtp_scope(self):
        with (
            self._mtp_build_scope(),
            draft_tp_context(self._mtp_parallel_layout),
            draft_model_scope(),
        ):
            yield

    @property
    def last_shared_read_runner(self):
        return self._mtp_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (*super().spec_v2_attn_backends, self._mtp_runner.attn_backend)

    def draft_model_runners(self) -> tuple:
        return (self.draft_model_runner, self._mtp_runner)

    def weight_update_runners(self):
        return [("draft", self.draft_model_runner), ("mtp", self._mtp_runner)]

    def refresh_weight_copies(self) -> None:
        super().refresh_weight_copies()
        refresh_nvfp4_draft_lm_head_copy(
            draft_lm_head_nvfp4=self._mtp_draft_lm_head_nvfp4,
            draft_runner=self._mtp_runner,
            target_worker=self.target_worker,
            hot_token_id=self._mtp_hot_token_id,
        )

    def cuda_graph_runners(self) -> list:
        return [
            *super().cuda_graph_runners(),
            *collect_cuda_graph_runners(self._mtp_runner),
            self._mtp_extend_graph_runner,
        ]

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config,
            req_to_token_pool,
            token_to_kv_pool_allocator,
            sampling_params_pool,
        )
        with self._mtp_build_scope():
            alloc_draft_runner_memory_pool(
                self._mtp_runner,
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                sampling_params_pool=sampling_params_pool,
            )
            check_draft_branch_tail_copy(
                self._mtp_runner.token_to_kv_pool, 1, get_schedule().page_size
            )
            if not self._mtp_embed_and_head_shared:
                self._share_mtp_embed_and_head()
            vocab_size = (
                self._mtp_hot_token_id.shape[0]
                if self._mtp_hot_token_id is not None
                else self._mtp_runner.model_config.vocab_size
            )
            self._mtp_use_fused_draft_sample = (
                get_spec().speculative_use_rejection_sampling
                and use_fused_draft_sample(vocab_size)
            )
        rows = req_to_token_pool.req_to_token.shape[0]
        k = self._t1_top_k
        self._t1_state = SimpleNamespace(
            tokens=torch.zeros((rows,), dtype=torch.int64, device=self.device),
            candidate_ids=torch.zeros((rows, k), dtype=torch.int64, device=self.device),
            q=torch.zeros((rows, k), dtype=torch.float32, device=self.device),
            residual=torch.zeros(
                (rows, int(self.draft_model.config.hidden_size)),
                dtype=self.draft_model.mtp_prefix_conditioner.proj.weight.dtype,
                device=self.device,
            ),
        )
        self._t1_proposer = _T1Proposer(
            mixer=self._mtp_runner.model.model.hyper_connection_mixer,
            lm_head=self._lm_head,
            conditioner=self.draft_model.mtp_prefix_conditioner,
            top_k=k,
            state=self._t1_state,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs or [], default=0),
            device=self.device,
        )
        # Eager draft fallback must not give post-verify graphs a new pointer
        # each round (torch.cat did). Presize for the entire serving capacity.
        self._selector_candidate_buf = torch.empty(
            (rows, self.block_size - 1, k), dtype=torch.int64, device=self.device
        )
        self._selector_q_buf = torch.empty(
            (rows, self.block_size - 1, k), dtype=torch.float32, device=self.device
        )
        self._t1_tokens_buf = torch.empty(
            (rows,), dtype=torch.int64, device=self.device
        )
        self._mask_offsets = None
        dflash_config = self.draft_model.config.dflash_config
        if dflash_config.get("mask_mode") == "consecutive":
            # Offsets are anchored at slot 1 BEFORE replacing that slot by T1.
            # Thus slots 2..7 contain mask_token_id + [1, 2, 3, 4, 5, 6].
            self._mask_offsets = torch.arange(
                1, self.draft_block_size - 1, dtype=torch.int64, device=self.device
            )

    def init_attention_backends(self):
        with get_spec().override(speculative_num_draft_tokens=self.draft_block_size):
            super().init_attention_backends()
        with (
            self._mtp_build_scope(),
            draft_pp_context(),
            draft_tp_context(self._mtp_parallel_layout),
            draft_model_scope(),
        ):
            self._mtp_runner.init_attention_backends()
            factory = DraftBackendFactory(
                self._mtp_runner,
                topk=1,
                speculative_num_steps=1,
                seed_dsa_topk_from_draft_extend=self._mtp_dsa_state.seed_from_draft_extend,
                qsa_profile=parse_qsa_profile(self._mtp_runner.model_config.hf_config),
            )
            self._mtp_extend_attn_backend = factory.create_draft_extend_backend()
            self._mtp_runner.draft_attn_backend = None
            if self._mtp_extend_attn_backend is not None:
                self._mtp_runner.attn_backend = self._mtp_extend_attn_backend
            runner_ids = self._mtp_runner.runner_ids
            if runner_ids.is_translating or (
                _is_hip and runner_ids.needs_read_translate
            ):
                runner_ids.bind_and_verify_backends([self._mtp_extend_attn_backend])
        if eagle_megakernel.has_eagle_megakernel(draft_model=self._mtp_runner.model):
            raise ValueError("DMTP needs the stock EAGLE draft runtime for native MTP.")

    def init_cuda_graphs(self):
        with get_spec().override(speculative_num_draft_tokens=self.draft_block_size):
            super().init_cuda_graphs()
        hooks = self._mtp_runner.capture_tail_hooks
        if self._t1_proposer.capture_hook not in hooks:
            hooks.append(self._t1_proposer.capture_hook)
        with (
            self._mtp_build_scope(),
            draft_pp_context(),
            draft_tp_context(self._mtp_parallel_layout),
            draft_model_scope(),
        ):
            self._mtp_runner.init_cuda_graphs(capture_decode_cuda_graph=False)
            if check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
                self._mtp_runner.init_prefill_cuda_graph(force_for_draft_worker=True)
            self._mtp_extend_graph_runner = capture_draft_extend_cuda_graph(
                DraftExtendHost(
                    draft_runner=self._mtp_runner,
                    draft_extend_attn_backend=self._mtp_extend_attn_backend,
                    speculative_algorithm=SpeculativeAlgorithm.EAGLE,
                    topk=1,
                    hot_token_id=self._mtp_hot_token_id,
                    draft_runtime=self._mtp_draft_runtime,
                    seed_dsa_topk_from_draft_extend=self._mtp_dsa_state.seed_from_draft_extend,
                    dsa_seed_topk_width=self._mtp_dsa_state.seed_topk_width,
                ),
                target_device=self.target_worker.device,
                device=self.device,
                gpu_id=self.gpu_id,
                draft_attn_backend=None,
                speculative_num_draft_tokens=self.block_size,
            )
        if (c := self._mtp_runner.canary_manager) is not None:
            c.mark_init_finished()

    def _split_target_hidden(self, hidden):
        if hidden is None:
            return None, None
        return (
            hidden[:, : self._aux_width].contiguous(),
            hidden[:, self._aux_width :].contiguous(),
        )

    def _fill_draft_block(self, batch, block_ids):
        if block_ids.is_cuda:
            from sglang.kernels.ops.speculative.dmtp import dmtp_fill_tokens

            # The caller has joined MTP. Retain request indices, not a view of
            # either PV slot's scratch; the state is immutable until next PV.
            self._t1_rows = batch.req_pool_indices
            bs = self._t1_rows.numel()
            self._t1 = self._t1_tokens_buf[:bs]
            sampler = self._draft_sampler
            if sampler is not None and bs <= sampler.max_bs:
                self._t1_candidate_ids = sampler.candidate_out[:bs, 0]
                self._t1_q = sampler.q_out[:bs, 0]
            else:
                self._t1_candidate_ids = self._selector_candidate_buf[:bs, 0]
                self._t1_q = self._selector_q_buf[:bs, 0]
            dmtp_fill_tokens(
                self._t1_rows,
                self._t1_state.tokens,
                block_ids,
                self._t1,
                self.draft_block_size,
                self._mask_offsets is not None,
            )
            return
        if self._mask_offsets is not None:
            block_ids[:, 2 : self.draft_block_size].add_(self._mask_offsets)
        state = self._t1_state
        rows = batch.req_pool_indices
        self._t1 = state.tokens.index_select(0, rows)
        self._t1_candidate_ids = state.candidate_ids.index_select(0, rows)
        self._t1_q = state.q.index_select(0, rows)
        self._t1_residual = state.residual.index_select(0, rows)
        block_ids[:, 1].copy_(self._t1)
        sampler = self._draft_sampler
        bs = rows.shape[0]
        if sampler is not None and bs <= sampler.max_bs:
            sampler.candidate_out[:bs, 0].copy_(self._t1_candidate_ids)
            sampler.q_out[:bs, 0].copy_(self._t1_q)

    def _condition_draft_embeds(self, input_embeds):
        bs = self._t1.shape[0]
        if input_embeds.is_cuda:
            from sglang.kernels.ops.speculative.dmtp import dmtp_prepare_embeds

            state = self._t1_state
            dmtp_prepare_embeds(
                self._t1_rows,
                state.residual,
                state.candidate_ids,
                state.q,
                input_embeds,
                self._t1_candidate_ids,
                self._t1_q,
                self.draft_block_size,
            )
            return input_embeds
        input_embeds.view(bs, self.draft_block_size, -1)[:, 1].add_(self._t1_residual)
        return input_embeds

    def _propose_selector_block(
        self, *, draft_logits_output, bs, lm_head, anchor_token_ids, sampling_info
    ):
        if self.draft_model.lm_head is None:
            self.draft_model.lm_head = lm_head
        hidden = draft_logits_output.hidden_states.view(bs, self.draft_block_size, -1)
        candidate_ids, scores = _tail_lattice(
            self.draft_model, hidden, self._t1, self.block_size - 2
        )
        temperatures, greedy_mask = self._sampling_params(bs, sampling_info)
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=torch.rand(
                bs, self.block_size - 2, dtype=torch.float32, device=self.device
            ),
            temperatures=temperatures,
            greedy_mask=greedy_mask,
        )
        if self._selector_sampling_enabled and not sampling_info.facts.all_greedy:
            candidates = self._selector_candidate_buf[:bs]
            q = self._selector_q_buf[:bs]
            candidates[:, 0].copy_(self._t1_candidate_ids)
            candidates[:, 1:].copy_(candidate_ids)
            q[:, 0].copy_(self._t1_q)
            q[:, 1:].copy_(q_rows)
            self._selector_sample = (candidates, q)
        return torch.cat((self._t1[:, None], tokens), dim=1)

    def _sampling_params(self, bs, sampling_info):
        if sampling_info.facts.all_greedy or not self._selector_sampling_enabled:
            return (
                torch.ones(bs, dtype=torch.float32, device=self.device),
                torch.ones(bs, dtype=torch.bool, device=self.device),
            )
        return (
            sampling_info.temperatures.view(-1).float().clamp_min(1e-5),
            (sampling_info.top_ks <= 1).view(-1),
        )

    @contextmanager
    def _keep_batch(self, batch):
        fields = (
            "input_ids",
            "spec_info",
            "forward_mode",
            "prefix_lens",
            "extend_lens",
            "extend_num_tokens",
        )
        saved = {name: getattr(batch, name) for name in fields}
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(batch, name, value)

    def _after_target_prefill(
        self, batch, extra_hidden, next_token_ids, mm_input_embeds, iteration_ids
    ):
        with self._keep_batch(batch), self._mtp_scope():
            draft_input = draft_extend_for_prefill(
                batch,
                draft_runner=self._mtp_runner,
                target_worker=self.target_worker,
                target_hidden_states=extra_hidden,
                next_token_ids=next_token_ids,
                speculative_algorithm=SpeculativeAlgorithm.EAGLE,
                topk=1,
                use_fused_draft_sample=self._mtp_use_fused_draft_sample,
                draft_runtime=self._mtp_draft_runtime,
                can_split_prefill=self._mtp_can_split_prefill,
                seed_dsa_topk_from_draft_extend=self._mtp_dsa_state.seed_from_draft_extend,
                get_dsa_extend_topk_buf=self._get_mtp_dsa_extend_topk_buf,
                mm_input_embeds=mm_input_embeds,
                iteration_ids=iteration_ids,
            )
        self._propose_t1(batch, draft_input.hidden_states)

    def _after_target_verify(
        self, batch, extra_hidden, out_tokens, commit_lens, new_seq_lens, iteration_ids
    ):
        result = SimpleNamespace(
            prepared_draft_extend_inputs=None,
            accept_lens=commit_lens,
            next_token_ids=out_tokens.reshape(-1),
            logits_output=SimpleNamespace(hidden_states=extra_hidden),
            new_seq_lens=new_seq_lens,
            next_draft_input=SimpleNamespace(),
        )
        bs = batch.req_pool_indices.shape[0]
        if bs <= self._t1_proposer.max_bs:
            temperatures, greedy_mask = self._sampling_params(bs, batch.sampling_info)
            self._t1_proposer.stage(temperatures=temperatures, greedy_mask=greedy_mask)
        with self._keep_batch(batch), self._mtp_scope():
            draft_extend_for_decode(
                batch,
                result,
                draft_runner=self._mtp_runner,
                cuda_graph_runner_for_draft_extend=self._mtp_extend_graph_runner,
                speculative_num_draft_tokens=self.block_size,
                topk=1,
                device=self.device,
                plan_stream=self._mtp_plan_stream,
                plan_stream_ctx=self._mtp_plan_stream_ctx,
                use_fused_draft_sample=self._mtp_use_fused_draft_sample,
                draft_runtime=self._mtp_draft_runtime,
                seed_dsa_topk_from_draft_extend=self._mtp_dsa_state.seed_from_draft_extend,
                get_dsa_extend_topk_buf=self._get_mtp_dsa_extend_topk_buf,
                iteration_ids=iteration_ids,
            )
        if not self._mtp_draft_runtime.in_graph:
            self._propose_t1(batch, result.next_draft_input.hidden_states)

    def _propose_t1(self, batch, mtp_hidden):
        bs = mtp_hidden.shape[0]
        temperatures, greedy_mask = self._sampling_params(bs, batch.sampling_info)
        self._t1_proposer.propose(
            mtp_hidden,
            batch.req_pool_indices,
            temperatures,
            greedy_mask,
            torch.rand(bs, dtype=torch.float32, device=self.device),
        )
