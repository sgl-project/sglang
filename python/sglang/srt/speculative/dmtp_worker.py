import logging
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.models.dflash import (
    DFlash2DraftModel,
    DFlashHCAttention,
    candidate_topk,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_spec,
    get_stream,
)
from sglang.srt.speculative.dflash_utils import can_dflash_slice_qkv_weight
from sglang.srt.speculative.dflash_worker_v2 import (
    DFlashWorkerV2,
    _is_all_greedy,
    _SelectorDraftSampler,
)
from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask
from sglang.srt.speculative.eagle_megakernel import (
    STOCK_EAGLE_DRAFT_RUNTIME,
    EagleDraftRuntime,
)
from sglang.srt.speculative.spec_utils import draft_tp_context

logger = logging.getLogger(__name__)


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
        super().__init__(**kwargs)
        self.draft_block_size = int(self.draft_model.block_size)
        self.tail_uniforms = torch.empty(
            (self.max_bs, self.block_size - 2),
            dtype=torch.float32,
            device=self.uniforms.device,
        )

    def __call__(self, hidden_states, input_ids):
        bs = hidden_states.shape[0] // self.draft_block_size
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
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

        with get_spec().override(
            **{**self._mtp_spec, "speculative_num_draft_tokens": 2}
        ):
            self._mtp = EagleDraftWorker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_worker=target_worker,
            )
        self._mtp.speculative_num_draft_tokens = self.block_size
        mtp_model = self._mtp.draft_runner.model
        if not hasattr(mtp_model, "draft_extend_hidden_only"):
            raise ValueError(
                "DMTP needs an MTP model with a hidden-only draft extend, got "
                f"{type(mtp_model).__name__}."
            )
        mtp_model.draft_extend_hidden_only = True
        self._t1_state = None
        self._t1_proposer = None
        self._post_verify_graphs = None
        self._init_prefill_kv()
        if get_parallel().tp_rank == 0:
            logger.info(
                "DMTP: native MTP proposes slot 1, the DFlash2 draft slots 2..%d.",
                self.block_size - 1,
            )

    def _init_prefill_kv(self):
        self._prefill_kv_stream = None
        self._prefill_kv_done = None
        model = self.draft_model
        # Keep collectives, quantized/unknown implementations and shared fused
        # workspaces off the side stream. Only local BF16 KV append was audited.
        eligible = (
            envs.SGLANG_OPT_DMTP_PREFILL_OVERLAP.get()
            and torch.device(self.device).type == "cuda"
            and torch.version.hip is None
            and type(model) is DFlash2DraftModel
            and not model.quantizable
            and type(model.fc) is torch.nn.Linear
            and model.fc.weight.dtype == torch.bfloat16
            and model.fc_tp_columns is None
            and not self._use_fused_kv_materialize
            and all(
                type(layer.self_attn) is DFlashHCAttention
                and can_dflash_slice_qkv_weight(layer.self_attn.qkv_proj)[0]
                for layer in model.layers
            )
        )
        if eligible:
            self._prefill_kv_stream = get_stream("dmtp_prefill_kv")
            self._prefill_kv_done = torch.cuda.Event()

    @contextmanager
    def _prefill_kv_append(self, batch, **kwargs):
        side = self._prefill_kv_stream
        if side is None:
            with super()._prefill_kv_append(batch, **kwargs):
                yield
            return
        main = torch.cuda.current_stream(self.device)
        side.wait_stream(main)
        try:
            with torch.cuda.stream(side):
                for value in kwargs.values():
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        value.record_stream(side)
                self._append_target_hidden_to_draft_kv_by_loc(**kwargs)
            # Native MTP + T1 retain the main stream and their original scopes.
            yield
        finally:
            self._prefill_kv_done.record(side)
            # Every chunk must join before publishing/reusing its cache slots.
            main.wait_event(self._prefill_kv_done)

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
            or self._runtime is not None
            or self._verify_planner is not None
        ):
            raise ValueError(
                "DMTP needs a DFlash2 selector draft with a T1 residual, on the "
                "shared draft KV and the stock verify."
            )

    @contextmanager
    def _mtp_scope(self):
        with (
            get_spec().override(**self._mtp_spec),
            draft_tp_context(self._mtp.parallel_layout),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            yield

    @property
    def preloaded_weights_bytes(self) -> int:
        return (
            super().preloaded_weights_bytes
            + self._mtp.draft_runner.preloaded_weights_bytes
        )

    @property
    def last_shared_read_runner(self):
        return self._mtp.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (*super().spec_v2_attn_backends, self._mtp.draft_runner.attn_backend)

    def weight_update_runners(self):
        return [*super().weight_update_runners(), ("mtp", self._mtp.draft_runner)]

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
        )
        with get_spec().override(**self._mtp_spec):
            self._mtp.alloc_memory_pool(
                memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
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
            mixer=self._mtp.draft_runner.model.model.hyper_connection_mixer,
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
        if self.draft_model.config.dflash_config.get("mask_mode") == "consecutive":
            # Offsets are anchored at slot 1 BEFORE replacing that slot by T1.
            # Thus slots 2..7 contain mask_token_id + [1, 2, 3, 4, 5, 6].
            self._mask_offsets = torch.arange(
                1, self.draft_block_size - 1, dtype=torch.int64, device=self.device
            )

    def init_attention_backends(self):
        with get_spec().override(speculative_num_draft_tokens=self.draft_block_size):
            super().init_attention_backends()
        with get_spec().override(**self._mtp_spec):
            self._mtp.init_attention_backends()
        if self._mtp.draft_runtime is not STOCK_EAGLE_DRAFT_RUNTIME:
            raise ValueError("DMTP needs the stock EAGLE draft runtime for native MTP.")
        self._mtp.draft_runtime = _HiddenOnlyExtendRuntime()

    def init_cuda_graphs(self):
        with get_spec().override(speculative_num_draft_tokens=self.draft_block_size):
            super().init_cuda_graphs()
        hooks = self._mtp.draft_runner.capture_tail_hooks
        if self._t1_proposer.capture_hook not in hooks:
            hooks.append(self._t1_proposer.capture_hook)
        with get_spec().override(**self._mtp_spec):
            self._mtp.init_cuda_graphs()
        if (
            envs.SGLANG_OPT_DMTP_POST_VERIFY_GRAPH.get()
            and self._mtp.cuda_graph_runner_for_draft_extend is not None
        ):
            from sglang.srt.speculative.dmtp_post_verify_graph import (
                DMTPPostVerifyGraphs,
            )

            self._post_verify_graphs = DMTPPostVerifyGraphs(worker=self)
            logger.info(
                "DMTP: post-verify section replays as CUDA graph(s) (overlap=%d).",
                self._post_verify_graphs.overlap_mode,
            )

    def _run_post_verify_graph(self, *, eligible, **kwargs):
        if self._post_verify_graphs is None or not eligible:
            return None
        return self._post_verify_graphs.run(**kwargs)

    def _join_post_verify(self) -> None:
        if self._post_verify_graphs is not None:
            self._post_verify_graphs.join_all()

    def _join_post_verify_mtp(self) -> None:
        if self._post_verify_graphs is not None:
            self._post_verify_graphs.join_mtp()

    def _join_post_verify_mamba(self) -> None:
        if self._post_verify_graphs is not None:
            self._post_verify_graphs.join_mamba()

    def _post_verify_side_stream_done(self):
        if self._post_verify_graphs is not None:
            return self._post_verify_graphs.side_stream_done()
        return None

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
            self._t1_sampling_info = batch.sampling_info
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

    def _condition_draft_embeds(self, input_embeds):
        bs = self._t1.shape[0]
        if input_embeds.is_cuda:
            from sglang.kernels.ops.speculative.dmtp import dmtp_prepare_embeds

            sampler = self._draft_sampler
            stage = sampler is not None and bs <= sampler.max_bs
            info = self._t1_sampling_info
            params = stage and info is not None and sampler.sampling_enabled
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
                temperatures=info.temperatures if params else None,
                top_ks=info.top_ks if params else None,
                temperatures_out=sampler.temperatures if stage else None,
                greedy_out=sampler.greedy_mask if stage else None,
            )
            return input_embeds
        input_embeds.view(bs, self.draft_block_size, -1)[:, 1].add_(self._t1_residual)
        return input_embeds

    def _stage_draft_sampler(self, *, bs, sampling_info):
        if self._t1.is_cuda:
            # _condition_draft_embeds has already staged the same stable
            # buffers (including temperatures/greedy), before Graph #1.
            return
        super()._stage_draft_sampler(bs=bs, sampling_info=sampling_info)
        sampler = self._draft_sampler
        if sampler is not None and bs <= sampler.max_bs:
            sampler.candidate_out[:bs, 0].copy_(self._t1_candidate_ids)
            sampler.q_out[:bs, 0].copy_(self._t1_q)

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
        if self._selector_sampling_enabled and not _is_all_greedy(sampling_info):
            candidates = self._selector_candidate_buf[:bs]
            q = self._selector_q_buf[:bs]
            candidates[:, 0].copy_(self._t1_candidate_ids)
            candidates[:, 1:].copy_(candidate_ids)
            q[:, 0].copy_(self._t1_q)
            q[:, 1:].copy_(q_rows)
            self._selector_sample = (candidates, q)
        return torch.cat((self._t1[:, None], tokens), dim=1)

    def _sampling_params(self, bs, sampling_info):
        if _is_all_greedy(sampling_info) or not self._selector_sampling_enabled:
            return (
                torch.ones(bs, dtype=torch.float32, device=self.device),
                torch.ones(bs, dtype=torch.bool, device=self.device),
            )
        return (
            sampling_info.temperatures.view(-1).float().clamp_min(1e-5),
            resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=self.device),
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
            draft_input = self._mtp._draft_extend_for_prefill(
                batch,
                extra_hidden,
                next_token_ids,
                mm_input_embeds,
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
            self._mtp._draft_extend_for_decode(
                batch, result, iteration_ids=iteration_ids
            )
        if not self._mtp.draft_runtime.in_graph:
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
