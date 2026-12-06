import logging
from contextlib import contextmanager
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.models.dflash import candidate_topk
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_model,
    get_parallel,
    get_spec,
)
from sglang.srt.speculative.dflash_worker_v2 import (
    DFlashWorkerV2,
    _is_all_greedy,
    _SelectorDraftSampler,
)
from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask
from sglang.srt.speculative.spec_utils import draft_tp_context

logger = logging.getLogger(__name__)


def _tail_lattice(draft_model, hidden_states, t1):
    pred_hidden = hidden_states[:, 1:-1]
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
        self.tail_uniforms = torch.empty(
            (self.max_bs, self.block_size - 2),
            dtype=torch.float32,
            device=self.uniforms.device,
        )

    def __call__(self, hidden_states, input_ids):
        bs = hidden_states.shape[0] // self.block_size
        block_ids = input_ids.view(bs, self.block_size)
        candidate_ids, scores = _tail_lattice(
            self.draft_model,
            hidden_states.view(bs, self.block_size, -1),
            block_ids[:, 1],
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
        self._t1_state = None
        if get_parallel().tp_rank == 0:
            logger.info(
                "DMTP: native MTP proposes slot 1, the DFlash2 draft slots 2..%d.",
                self.block_size - 1,
            )

    def _validate_draft(self) -> None:
        dflash_config = self.draft_model.config.dflash_config
        expected = {
            "mtp_t1_input_slot": 1,
            "known_prefix_tokens": 2,
            "mtp_proposal_token_count": 1,
            "dflash_proposal_token_count": self.block_size - 2,
            "total_proposal_token_count": self.block_size,
            "scored_query_slots": list(range(1, self.block_size - 1)),
        }
        mismatched = {
            key: dflash_config.get(key)
            for key, value in expected.items()
            if dflash_config.get(key) != value
        }
        if mismatched or dflash_config.get("mtp_drop_anchor", False):
            raise ValueError(
                f"DMTP needs the dual-anchor [A, T1, MASK x {self.block_size - 2}] "
                f"layout with --speculative-num-draft-tokens {self.block_size}; the "
                f"draft config has {mismatched}."
            )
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

    def init_attention_backends(self):
        super().init_attention_backends()
        with get_spec().override(**self._mtp_spec):
            self._mtp.init_attention_backends()

    def init_cuda_graphs(self):
        super().init_cuda_graphs()
        with get_spec().override(**self._mtp_spec):
            self._mtp.init_cuda_graphs()

    def _split_target_hidden(self, hidden):
        if hidden is None:
            return None, None
        return (
            hidden[:, : self._aux_width].contiguous(),
            hidden[:, self._aux_width :].contiguous(),
        )

    def _fill_draft_block(self, batch, block_ids):
        state = self._t1_state
        rows = batch.req_pool_indices
        self._t1 = state.tokens.index_select(0, rows)
        self._t1_candidate_ids = state.candidate_ids.index_select(0, rows)
        self._t1_q = state.q.index_select(0, rows)
        self._t1_residual = state.residual.index_select(0, rows)
        block_ids[:, 1].copy_(self._t1)

    def _condition_draft_embeds(self, input_embeds):
        bs = self._t1.shape[0]
        input_embeds.view(bs, self.block_size, -1)[:, 1].add_(self._t1_residual)
        return input_embeds

    def _stage_draft_sampler(self, *, bs, sampling_info):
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
        hidden = draft_logits_output.hidden_states.view(bs, self.block_size, -1)
        candidate_ids, scores = _tail_lattice(self.draft_model, hidden, self._t1)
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
            self._selector_sample = (
                torch.cat((self._t1_candidate_ids[:, None], candidate_ids), dim=1),
                torch.cat((self._t1_q[:, None], q_rows), dim=1),
            )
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
        with self._keep_batch(batch), self._mtp_scope():
            self._mtp._draft_extend_for_decode(
                batch, result, iteration_ids=iteration_ids
            )
        self._propose_t1(batch, result.next_draft_input.hidden_states)

    def _propose_t1(self, batch, mtp_hidden):
        mixer = self._mtp.draft_runner.model.model.hyper_connection_mixer
        head_hidden, _ = mixer.mix(mtp_hidden)
        candidate_ids, logits, _ = candidate_topk(
            head_hidden, self._lm_head, self._t1_top_k
        )
        bs = candidate_ids.shape[0]
        temperatures, greedy_mask = self._sampling_params(bs, batch.sampling_info)
        argmax = logits.argmax(dim=-1, keepdim=True)
        q = torch.where(
            greedy_mask[:, None],
            F.one_hot(argmax[:, 0], self._t1_top_k).float(),
            torch.softmax(logits.float() / temperatures[:, None], dim=-1),
        )
        choice = (
            argmax
            if _is_all_greedy(batch.sampling_info)
            else torch.multinomial(q, 1)
        )
        tokens = candidate_ids.gather(1, choice)[:, 0]
        state = self._t1_state
        rows = batch.req_pool_indices
        state.tokens.index_copy_(0, rows, tokens)
        state.candidate_ids.index_copy_(0, rows, candidate_ids)
        state.q.index_copy_(0, rows, q)
        state.residual.index_copy_(
            0, rows, self.draft_model.mtp_prefix_conditioner(head_hidden)
        )
