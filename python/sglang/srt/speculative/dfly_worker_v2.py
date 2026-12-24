"""Spec-v2 DFly workers for Hy4-Flash and Hy4.

Each decode step runs one target verify forward. Before the target embeds its
input, the draft runs over the anchor plus ``N`` mask queries through the
target's attention backend, writing the block's KV into target layers at the
verify slots; its proposals become the verify input, and the target layers
then overwrite every draft write that could be read again. The draft owns no
KV pool. A decode CUDA graph captures that whole forward, draft included;
prefill runs eagerly or replays a breakable prefill graph of the target. Prefill
and verify forwards write per-request target state (final hidden, index top-k)
by request-pool row for the next step.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.dfly import build_dfly_sparse_indices_stacked
from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.kernels.ops.speculative.dfly import can_fuse_dfly_inputs, plan_dfly_inputs
from sglang.srt.configs.hy_v4_dfly import hyv4_dfly_cuda_graph_conflicts
from sglang.srt.configs.model_execution import draft_model_scope, in_draft_model_scope
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dp_attention import get_dp_tp_group, require_mlp_sync
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    get_in_autotune_dummy_run,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.runtime_context import (
    attention_backends,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_simulated_acceptance,
    block_accept_tokens,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.dfly_utils import (
    DFLY_DISCARD_SLOT,
    DFlyBlock,
    DFlyProducerCapture,
    VLDFlyRequestState,
    build_dfly_sparse_indices,
    check_dfly_attention_backends,
    dfly_draft_topk_planes,
    dfly_full_width_lengths,
    dfly_mrope_positions,
    dfly_position_ids,
    dfly_producer_layers,
    dfly_source_rows,
    dfly_sparse_attention_metadata,
    dfly_verify_positions,
    dfly_window_positions,
    plan_dfly_block,
    split_dfly_drafts_for_verify,
)
from sglang.srt.speculative.draft_worker_common import (
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_input_v2,
)
from sglang.srt.speculative.sharded_verify import (
    prebuild_sharded_verify,
    sharded_target_tokens,
    spec_allows_vocab_shards,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    check_simulate_acc_token_mode,
    simulated_acc_len_generator,
)
from sglang.srt.utils import async_h2d_stack
from sglang.srt.utils.async_probe import sanitize_nan_logits

if TYPE_CHECKING:
    from sglang.srt.models.hunyuan_v4 import HYV4ForCausalLM
    from sglang.srt.models.hunyuan_v4_dfly import HYV4ForCausalLMDFly

logger = logging.getLogger(__name__)


def _hyv4_language_model(model) -> HYV4ForCausalLM:
    get_lm = getattr(model, "dfly_language_model", None)
    if get_lm is None:
        raise ValueError(f"DFLY drafts for HYV4 targets only, got {type(model)}")
    return get_lm()


def _attach_topk_capture(
    *, model: HYV4ForCausalLM, capture: DFlyProducerCapture, layer_ids: tuple[int, ...]
) -> None:
    for layer_id in layer_ids:
        model.model.layers[layer_id].self_attn.dfly_topk_capture = capture


class _BaseDFlyWorkerV2(BaseSpecWorker):
    """One target forward drafts and verifies a block. Only the bonus token
    and lengths travel with the batch; hidden and top-k stay in pool rows.
    """

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()
        self.server_args = server_args
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self._init_draft(gpu_id, nccl_port)
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._target_logits_processor = self._defer_target_verify_gather()

    def _defer_target_verify_gather(self) -> Optional[LogitsProcessor]:
        if get_parallel().tp_size <= 1 or not spec_allows_vocab_shards(get_spec()):
            return None
        model = self.target_worker.model_runner.model
        processors = [m for m in model.modules() if isinstance(m, LogitsProcessor)]
        if len(processors) != 1:
            return None
        lp = processors[0]
        if (
            not lp.do_tensor_parallel_all_gather
            or lp.use_attn_tp_group
            or lp.do_tensor_parallel_all_gather_dp_attn
            or lp.return_full_logits
        ):
            return None
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None and hasattr(model, "dfly_language_model"):
            lm_head = getattr(model.dfly_language_model(), "lm_head", None)
        if not isinstance(lm_head, VocabParallelEmbedding):
            return None
        if lm_head.shard_indices.num_added_elements_padded != 0:
            return None
        lp.defer_verify_gather = True
        lp.defer_plain_gather = True
        shard_width = lm_head.weight.shape[0]
        lp.prebuild_logits_gatherer(shard_width=shard_width, dtype=lm_head.weight.dtype)
        prebuild_sharded_verify(
            get_parallel().tp_group, shard_width=shard_width, device=self.device
        )
        return lp

    def _can_skip_verify_logits(self, batch: ScheduleBatch, verify) -> bool:
        if batch.return_logprob or SIMULATE_ACC_LEN > 0:
            return False
        sampling_info = (
            verify.batch.sampling_info if verify is not None else batch.sampling_info
        )
        if sampling_info is None:
            return True
        if (
            sampling_info.facts.edits_logits
            or sampling_info.sampling_mask_batch_indices is not None
        ):
            return False
        return (
            sampling_info.facts.all_greedy or not is_dflash_sampling_verify_available()
        )

    def _init_draft(self, gpu_id: int, nccl_port: int) -> None:
        raise NotImplementedError

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(on_publish)
        return self._forward_decode(batch, on_publish)

    def _begin_prefill(self, batch):
        pass

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        self._begin_prefill(batch)
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.LAST
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(
                device=self.device
            )
            return result
        logits_output = result.logits_output
        self._save_prefill(batch, logits_output.hidden_states)
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _forward_idle(self, on_publish):
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _allocate_verify_slots(self, batch):
        return assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + self.block_size,
            batch_size=len(batch.seq_lens),
            draft_token_num=self.block_size,
            device=self.device,
        )

    def _prepare_verify_batch(
        self, batch, draft_input, *, verify_ids, verify_slots, positions
    ):
        width = self.block_size
        batch.out_cache_loc = verify_slots.flatten()
        verify_input = DFlashVerifyInput(
            draft_token=verify_ids.flatten(),
            positions=positions.flatten(),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        try:
            if seq_lens_cpu is not None:
                batch.seq_lens_cpu = seq_lens_cpu + width
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
            forward_batch, _ = verify_input.prepare_for_verify(
                batch, self.target_worker, defer_metadata_init=True
            )
            return forward_batch
        finally:
            batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum

    def _run_target(self, forward_batch):
        return self.target_worker.forward_batch_generation(
            batch=None, forward_batch=forward_batch, is_verify=True
        )

    def _forward_decode(self, batch: ScheduleBatch, on_publish):
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(self._draft_input_error)
        prefix_lens = batch.seq_lens
        target_out, candidates, verify = self._verify(batch, draft_input)
        logits_output = target_out.logits_output
        target_lp = self._target_logits_processor
        logits_layout = logits_output.next_token_logits_layout
        argmax_on_shard = False
        if (
            target_lp is not None
            and logits_layout is not None
            and logits_layout.kind == "vocab"
        ):
            argmax_on_shard = self._can_skip_verify_logits(batch, verify)
            if not argmax_on_shard:
                target_lp.materialize_deferred_logits(logits_output)
        if verify is None:
            logits, info = logits_output.next_token_logits, None
            if not argmax_on_shard:
                sanitize_nan_logits(logits, "DFLY verify logits")
        else:
            # The target forward fills the candidates, so copy them only after launch.
            logits, info = verify.adjust(
                logits_output,
                host_tree=(
                    HostVerifyTree.from_block(candidates)
                    if verify.needs_host_tree
                    else None
                ),
                barrier=self.target_worker.sampling_barrier,
            )
        target_predict = None
        if argmax_on_shard:
            if target_lp.final_logit_softcapping:
                target_predict = target_lp.deferred_argmax(logits).view(
                    candidates.shape
                )
            else:
                target_predict = sharded_target_tokens(
                    logits, logits_layout.vocab, get_parallel().tp_group
                ).view(candidates.shape)
        num_correct_drafts, bonus_tokens, target_predict = self._accept(
            candidates=candidates,
            next_token_logits=None if argmax_on_shard else logits,
            sampling_info=info,
            draft_input=draft_input,
            target_predict=target_predict,
        )
        accept_tokens, accept_lens = block_accept_tokens(
            candidates, num_correct_drafts, bonus_tokens
        )
        if verify is not None and SIMULATE_ACC_LEN > 0:
            apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=target_predict,
                num_correct_drafts=num_correct_drafts,
                accept_lens=accept_lens,
                bonus_tokens=bonus_tokens,
                accept_tokens=accept_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=logits,
                generator=self._simulated_acc_len_rng,
            )
            if target_predict is None:
                self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus_tokens)
                self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, accept_tokens)
        accept = BlockAccept(
            num_correct_drafts=num_correct_drafts,
            bonus_tokens=bonus_tokens,
            accept_lens=accept_lens,
            tokens=accept_tokens,
            new_seq_lens=prefix_lens + accept_lens.to(prefix_lens.dtype),
        )
        if verify is not None:
            accept = verify.commit(accept, logits_output=logits_output)
        if argmax_on_shard:
            logits_output.replace_next_token_logits(None)
        new_seq_lens = accept.new_seq_lens
        if on_publish is not None:
            on_publish(new_seq_lens)
        source_rows = dfly_source_rows(
            query_width=self.block_size, commit_lens=accept.accept_lens
        )
        self._commit_state(
            batch, logits_output.hidden_states, source_rows, new_seq_lens
        )
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=accept.bonus_tokens, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )

    def _accept(
        self,
        *,
        candidates,
        next_token_logits,
        sampling_info,
        draft_input,
        target_predict=None,
    ):
        if target_predict is None and (
            sampling_info is not None
            and not sampling_info.facts.all_greedy
            and is_dflash_sampling_verify_available()
        ):
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus_tokens)
            return num_correct_drafts, bonus_tokens, None
        if target_predict is None:
            target_predict = torch.argmax(next_token_logits, dim=-1).view(
                candidates.shape
            )
        target_predict = self._tp_sync.sync(
            SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target_predict
        )
        num_correct_drafts, bonus_tokens = compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )
        return num_correct_drafts, bonus_tokens, target_predict


class DFlyWorkerV2(_BaseDFlyWorkerV2):
    """Hy4-Flash embeds its draft and binds sampling before launching the target."""

    _draft_input_error = "DFLY expects DFlashDraftInputV2 on the running batch"

    def _init_draft(self, gpu_id, nccl_port):
        self.device = self.model_runner.device
        self.dfly = self.model_runner.model.dfly
        if self.dfly is None:
            raise ValueError("DFLY requires a target model with a bundled DFly draft")
        self.dfly_config = self.dfly.dfly_config
        self.block_size = int(get_spec().speculative_num_draft_tokens)
        if self.block_size != self.dfly_config.verify_block_size:
            raise ValueError("DFly draft and verify block sizes disagree")
        self.query_width = self.dfly_config.query_width
        check_simulate_acc_token_mode()
        self._simulated_acc_len_rng = (
            simulated_acc_len_generator(self.target_worker.random_seed)
            if SIMULATE_ACC_LEN > 0
            else None
        )
        self._block_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        )
        max_bs = self._max_batch_size()
        self._max_rows = max_bs * self.block_size
        self._max_draft_rows = max_bs * self.query_width
        self._topk_capture = self._bind_topk_capture()
        self.state: Optional[VLDFlyRequestState] = None

    def _max_batch_size(self) -> int:
        graph = get_exec().graph.cuda_graph_config
        graph_bs = graph.decode.max_bs if graph is not None else None
        return max(graph_bs or 0, get_schedule().max_running_requests or 0, 1)

    def _bind_topk_capture(self) -> torch.Tensor:
        config = self.dfly_config
        capture = torch.full(
            (config.num_layers, self._max_rows, config.target_index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        model = self.model_runner.model.model
        for i, layer_id in enumerate(config.target_index_layers):
            indexer = model.layers[layer_id].self_attn.indexer
            indexer.dfly_topk_capture = capture[i]
        hasher = model.engram_hasher
        if hasher is not None:
            hasher.verify_recent = torch.zeros(
                (self._max_rows, hasher.max_ngram_size - 1),
                dtype=torch.int64,
                device=self.device,
            )
        return capture

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        config = self.dfly_config
        num_req_rows = req_to_token_pool.req_to_token.shape[0]
        max_batch_rows = max(self._max_rows // self.block_size, num_req_rows)
        self.state = VLDFlyRequestState(
            num_rows=num_req_rows,
            hidden_size=self.model_runner.model_config.hidden_size,
            hidden_dtype=self.model_runner.dtype,
            num_producers=config.num_layers,
            topk=config.target_index_topk,
            device=self.device,
        )
        self.dfly.bind_buffers(
            state=self.state,
            draft_rows=torch.full(
                (config.num_layers, self._max_draft_rows, config.draft_index_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            draft_counts=torch.zeros(
                self._max_draft_rows, dtype=torch.int32, device=self.device
            ),
            candidates_out=torch.zeros(
                self._max_rows, dtype=torch.int64, device=self.device
            ),
            live_buf=torch.zeros(max_batch_rows, dtype=torch.bool, device=self.device),
        )

    def clear_cache_pool(self):
        if self.state is not None:
            self.state.invalidate_all()

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        # Publish only once generation and committed length are recorded in self.state.
        result = super().forward_batch_generation(
            batch, pp_proxy_tensors=pp_proxy_tensors
        )
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result

    def init_attention_backends(self):
        backend = self.model_runner.attn_backend
        if not isinstance(backend, DeepseekSparseAttnBackend):
            raise ValueError("DFLY requires the DSA attention backend")
        if not backend.use_fused_topk:
            raise ValueError(
                "DFLY on Hy4-Flash requires fused DSA top-k (use_fused_topk=True) "
                "because FlashIndexPool and build_draft_topk emit physical KV slots."
            )

    def _rows_cpu(self, batch: ScheduleBatch) -> torch.Tensor:
        if batch.req_pool_indices_cpu is not None:
            return batch.req_pool_indices_cpu
        return batch.req_pool_indices.cpu()

    def _write_state(self, batch: ScheduleBatch, **values) -> None:
        rows_cpu = self._rows_cpu(batch)
        self.state.write(
            rows_cpu=rows_cpu,
            rows=batch.req_pool_indices,
            generations=self.model_runner.req_to_token_pool.req_generation[rows_cpu],
            **values,
        )

    def _live_rows(self, batch: ScheduleBatch) -> torch.Tensor:
        rows_cpu = self._rows_cpu(batch)
        live = self.state.live(
            rows_cpu=rows_cpu,
            rows=batch.req_pool_indices,
            generations=self.model_runner.req_to_token_pool.req_generation[rows_cpu],
            committed_len=batch.seq_lens,
        )
        # Radix/HiCache insertion can rebind physical KV pages without reallocating the row.
        for i, req in enumerate(batch.reqs):
            if req.kv.row_rebound:
                live[i] = False
        return live

    def _wait_for_target_hicache_load(self, batch: ScheduleBatch) -> None:
        if batch.hicache_consumer_index >= 0:
            counter = self.target_worker.hicache_layer_transfer_counter
            counter.events[batch.hicache_consumer_index].wait(counter.num_layers - 1)

    def _save_prefill(self, batch, hidden_states):
        bs = batch.batch_size()
        self._write_state(
            batch,
            hidden=hidden_states[:bs],
            topk=self._topk_capture[:, :bs],
            committed_len=batch.seq_lens,
        )

    def _verify(self, batch, draft_input):
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        width = self.block_size
        live = self._live_rows(batch)
        self._wait_for_target_hicache_load(batch)
        # Filled by the target forward, which drafts the candidates.
        candidates = self.dfly.candidates_out[: bs * width].view(bs, width)
        verify = self.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(candidates)
        )
        verify_forward_batch = self._prepare_verify(batch, draft_input)
        self.dfly.stage_live(live)
        try:
            target_out = self._run_target(verify_forward_batch)
        finally:
            self.dfly.unstage_live()
        return target_out, candidates, verify

    def _prepare_verify(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2
    ) -> ForwardBatch:
        bs = len(batch.seq_lens)
        width = self.block_size
        block_ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block_ids[:, 0] = draft_input.bonus_tokens
        positions = batch.seq_lens.to(torch.int64)[:, None] + self._block_offsets
        return self._prepare_verify_batch(
            batch,
            draft_input,
            verify_ids=block_ids,
            verify_slots=self._allocate_verify_slots(batch),
            positions=positions,
        )

    def _commit_state(self, batch, hidden_states, source_rows, new_seq_lens) -> None:
        self._write_state(
            batch,
            hidden=hidden_states[source_rows],
            topk=self._topk_capture[:, source_rows],
            committed_len=new_seq_lens,
        )
        for req in batch.reqs:
            if req.kv.row_rebound:
                req.kv.row_rebound = False
        hasher = self.model_runner.model.model.engram_hasher
        if hasher is not None:
            hasher.commit_verify(batch.req_pool_indices, source_rows)


class VLDFlyDraftInputs(msgspec.Struct, frozen=True, kw_only=True):
    """One step's draft block and the target state it reads: ``[bs, hidden]``
    target hidden, one sparse-row tensor per draft layer, and ``[3, rows]``
    mRoPE positions when the draft rotates by mRoPE."""

    block: DFlyBlock
    target_hidden: torch.Tensor
    topk_indices: tuple[torch.Tensor, ...]
    mrope_positions: Optional[torch.Tensor]


class VLDFlyExecution:
    """Run the draft inside target verify before embedding the input IDs.

    A plain reference keeps the draft out of target module traversal. Fixed
    buffers sized for the request pool cover every decode graph bucket.
    """

    def __init__(
        self,
        *,
        draft_model: HYV4ForCausalLMDFly,
        state: VLDFlyRequestState,
        draft_topk_planes: tuple[int, ...],
        physical_ids: bool,
        max_context_len: int,
        req_to_token: torch.Tensor,
        runner_ids: RunnerIds,
        block_spec_info: DFlashVerifyInput,
        max_requests: int,
        device: torch.device | str,
    ):
        self._draft_model = draft_model
        self._spec = draft_model.spec
        self._state = state
        self._draft_topk_planes = draft_topk_planes
        self._physical_ids = physical_ids
        self._max_context_len = max_context_len
        self._req_to_token = req_to_token
        self._runner_ids = runner_ids
        self._block_spec_info = block_spec_info
        self._max_requests = max_requests
        query_width = self._spec.query_width
        verify_width = getattr(self._spec, "verify_width", query_width)
        self._verify_width = verify_width
        draft_rows = max_requests * query_width
        verify_rows = max_requests * verify_width
        draft_topk = self._spec.draft_index_topk
        self._live = torch.zeros(max_requests, dtype=torch.bool, device=device)
        self._candidates = torch.full(
            (max_requests, verify_width), -1, dtype=torch.int64, device=device
        )
        # One sparse-row plane per producer; draft layers sharing one read it.
        self._draft_rows = torch.full(
            (len(set(draft_topk_planes)), draft_rows, draft_topk),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._draft_lengths, self._draft_cu_lengths = dfly_full_width_lengths(
            num_rows=draft_rows, index_topk=draft_topk, device=device
        )
        self._draft_cu_seqlens_q = (
            torch.arange(draft_rows + 1, dtype=torch.int32, device=device)
            if verify_width != query_width
            else None
        )
        self._fuse_inputs = can_fuse_dfly_inputs(
            device,
            query_width=query_width,
            window=self._spec.context_local_window,
        )
        self._plan_ids = torch.empty(draft_rows, dtype=torch.int64, device=device)
        self._plan_positions = torch.empty_like(self._plan_ids)
        self._plan_verify_positions = torch.empty(
            verify_rows, dtype=torch.int64, device=device
        )
        self._plan_slots = torch.empty_like(self._plan_ids)
        self._plan_anchors = torch.empty(max_requests, dtype=torch.int64, device=device)
        self._plan_active = torch.empty(max_requests, dtype=torch.bool, device=device)
        self._plan_hidden = torch.empty(
            (max_requests, state.hidden.shape[1]),
            dtype=state.hidden.dtype,
            device=device,
        )
        self._plan_mrope = torch.empty(
            (3, draft_rows), dtype=torch.int64, device=device
        )
        self._sorted_window = torch.empty(
            (max_requests, self._spec.context_local_window),
            dtype=torch.int64,
            device=device,
        )
        self._staged_bs: Optional[int] = None

    def stage(self, *, live: torch.Tensor) -> None:
        """Mark which of the next verify's requests may draft; every row past
        them, a graph bucket's padding included, drafts nothing."""
        bs = live.shape[0]
        self._check_capacity(bs)
        self._live[:bs].copy_(live)
        self._live[bs:].zero_()
        self._staged_bs = bs

    def unstage(self) -> None:
        self._staged_bs = None
        self._live.zero_()

    def stage_capture(self, *, batch_size: int) -> None:
        """Stage a decode graph capture's verify over the runner's dummy rows.
        Outside a step no row is live, so it drafts and commits nothing."""
        if self._staged_bs is not None:
            raise RuntimeError("DFly graph capture overlaps a staged decode step")
        self._check_capacity(batch_size)
        self._staged_bs = batch_size

    def end_capture(self) -> None:
        self._staged_bs = None

    def _check_capacity(self, batch_size: int) -> None:
        if batch_size > self._max_requests:
            raise RuntimeError(
                f"DFly verify buffers hold {self._max_requests} requests, "
                f"a verify has {batch_size}"
            )

    def candidates(self, bs: int) -> torch.Tensor:
        """``[bs, N + 1]`` accept candidates of the last verify: the bonus,
        then the drafts, -1 for a request that did not draft."""
        return self._candidates[:bs]

    def plan(
        self,
        *,
        req_pool_indices: torch.Tensor,
        anchors: torch.Tensor,
        bonus_tokens: torch.Tensor,
        live: torch.Tensor,
        verify_slots: torch.Tensor,
    ) -> VLDFlyDraftInputs:
        self._check_capacity(anchors.numel())
        if self._fuse_inputs:
            return self._plan_fused(
                req_pool_indices=req_pool_indices,
                anchors=anchors,
                bonus_tokens=bonus_tokens,
                live=live,
                verify_slots=verify_slots,
            )
        block = plan_dfly_block(
            bonus_tokens=bonus_tokens,
            anchors=anchors,
            sampled=live,
            verify_slots=verify_slots,
            mask_token_id=self._spec.mask_token_id,
            max_context_len=self._max_context_len,
            verify_width=self._verify_width,
        )
        mrope_positions = None
        if self._draft_model.is_mrope_enabled:
            mrope_positions = dfly_mrope_positions(
                positions=block.positions,
                active=block.active,
                deltas=self._state.mrope_delta[req_pool_indices],
            )
        return VLDFlyDraftInputs(
            block=block,
            target_hidden=self._state.hidden[req_pool_indices],
            topk_indices=self._sparse_indices(
                req_pool_indices=req_pool_indices, block=block
            ),
            mrope_positions=mrope_positions,
        )

    def _plan_fused(
        self, *, req_pool_indices, anchors, bonus_tokens, live, verify_slots
    ) -> VLDFlyDraftInputs:
        bs = anchors.numel()
        width = self._spec.query_width
        verify_width = self._verify_width
        num_rows = bs * width
        if verify_slots.shape != (bs, width):
            raise ValueError(f"DFly verify slots must have shape {(bs, width)}")
        if verify_width != width:
            live = live & (
                anchors.to(torch.int64) + verify_width <= self._max_context_len
            )
        block = DFlyBlock(
            input_ids=self._plan_ids[:num_rows],
            positions=self._plan_positions[:num_rows].view(bs, width),
            verify_positions=self._plan_verify_positions[:num_rows].view(bs, width),
            write_slots=self._plan_slots[:num_rows],
            anchors=self._plan_anchors[:bs],
            active=self._plan_active[:bs],
        )
        hidden = self._plan_hidden[:bs]
        mrope = (
            self._plan_mrope[:, :num_rows]
            if self._draft_model.is_mrope_enabled
            else None
        )
        plan_dfly_inputs(
            req_pool_indices=req_pool_indices,
            anchors=anchors,
            bonus_tokens=bonus_tokens,
            live=live,
            verify_slots=verify_slots,
            hidden=self._state.hidden,
            mrope_delta=self._state.mrope_delta,
            req_to_token=self._req_to_token,
            input_ids=block.input_ids,
            positions=block.positions,
            verify_positions=block.verify_positions,
            write_slots=block.write_slots,
            out_anchors=block.anchors,
            active=block.active,
            target_hidden=hidden,
            mrope_positions=mrope,
            sorted_window=self._sorted_window[:bs],
            mask_token_id=self._spec.mask_token_id,
            max_context_len=self._max_context_len,
            discard_slot=DFLY_DISCARD_SLOT,
            physical=self._physical_ids,
        )
        if verify_width != width:
            verify_positions = self._plan_verify_positions[: bs * verify_width].view(
                bs, verify_width
            )
            verify_positions.copy_(
                dfly_verify_positions(
                    anchors=block.anchors,
                    query_width=verify_width,
                    max_context_len=self._max_context_len,
                )
            )
            block = msgspec.structs.replace(block, verify_positions=verify_positions)
        return VLDFlyDraftInputs(
            block=block,
            target_hidden=hidden,
            topk_indices=self._sparse_indices(
                req_pool_indices=req_pool_indices, block=block
            ),
            mrope_positions=mrope,
        )

    @in_draft_model_scope
    def draft_into_verify(
        self, *, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        """Replace ``input_ids`` ``[bs * (N + 1)]``, each request's bonus token
        then placeholders, with the bonus token and its drafts."""
        bs = forward_batch.batch_size
        if self._staged_bs is None and get_in_autotune_dummy_run():
            # FlashInfer autotune's warmup verify has no requests and discards
            # its output, so it tunes the target alone.
            return
        if self._staged_bs != bs:
            raise RuntimeError(
                f"DFly verify of {bs} requests has no staged draft step "
                f"(staged {self._staged_bs})"
            )
        query_width = self._spec.query_width
        verify_width = self._verify_width
        bonus_tokens = input_ids.view(bs, verify_width)[:, 0].clone()
        verify_slots = forward_batch.out_cache_loc.view(bs, verify_width)
        draft_slots = (
            verify_slots
            if query_width == verify_width
            else verify_slots[:, :query_width].contiguous()
        )
        inputs = self.plan(
            req_pool_indices=forward_batch.req_pool_indices,
            anchors=forward_batch.seq_lens,
            bonus_tokens=bonus_tokens,
            live=self._live[:bs],
            verify_slots=draft_slots,
        )
        hidden_states = self._forward_block(forward_batch, inputs)
        drafts = self._draft_model.propose(
            hidden_states, bonus_tokens, inputs.block.active
        )
        candidates, verify_ids = split_dfly_drafts_for_verify(
            bonus_tokens=bonus_tokens, draft_tokens=drafts
        )
        self._candidates[:bs].copy_(candidates)
        input_ids.copy_(verify_ids)

    def _forward_block(
        self, forward_batch: ForwardBatch, inputs: VLDFlyDraftInputs
    ) -> torch.Tensor:
        block = inputs.block
        view = dataclasses.replace(
            forward_batch,
            input_ids=block.input_ids,
            positions=block.positions.flatten(),
            out_cache_loc=block.write_slots,
            origin_out_cache_loc=None,
            mrope_positions=inputs.mrope_positions,
            spec_info=self._block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            residual_stream=None,
        )
        self._runner_ids.bind_own_plan(view)
        num_rows = block.input_ids.shape[0]
        backend = get_attn_backend()
        target_metadata = backend.forward_metadata
        backend.forward_metadata = dfly_sparse_attention_metadata(
            target_metadata,
            lengths=self._draft_lengths[:num_rows],
            cu_lengths=self._draft_cu_lengths[: num_rows + 1],
            verify_width=self._verify_width,
            query_width=self._spec.query_width,
            cu_seqlens_q=(
                None
                if self._draft_cu_seqlens_q is None
                else self._draft_cu_seqlens_q[: num_rows + 1]
            ),
        )
        try:
            with forward_context(get_forward_context(), forward_batch=view):
                return self._draft_model.forward_block(
                    input_ids=view.input_ids,
                    positions=view.positions,
                    forward_batch=view,
                    target_hidden=inputs.target_hidden,
                    topk_indices=inputs.topk_indices,
                )
        finally:
            backend.forward_metadata = target_metadata

    def _sparse_indices(
        self, *, req_pool_indices: torch.Tensor, block: DFlyBlock
    ) -> tuple[torch.Tensor, ...]:
        if self._fuse_inputs:
            num_rows = block.input_ids.numel()
            build_dfly_sparse_indices_stacked(
                target_topk=self._state.topk,
                req_pool_indices=req_pool_indices,
                anchors=block.anchors,
                active=block.active,
                req_to_token=self._req_to_token,
                sorted_window=self._sorted_window[: block.anchors.numel()],
                query_width=self._spec.query_width,
                physical=self._physical_ids,
                out=self._draft_rows[:, :num_rows],
            )
            return tuple(
                self._draft_rows[plane, :num_rows] for plane in self._draft_topk_planes
            )

        def ids(positions):
            return dfly_position_ids(
                positions=positions,
                req_to_token=self._req_to_token,
                req_pool_indices=req_pool_indices,
                physical=self._physical_ids,
            )

        window_ids = ids(
            dfly_window_positions(
                anchors=block.anchors,
                context_local_window=self._spec.context_local_window,
            )
        )
        block_ids = ids(block.positions)
        target_topk = self._state.topk[:, req_pool_indices]
        num_rows = block.input_ids.shape[0]
        rows = [
            build_dfly_sparse_indices(
                target_rows=target_topk[plane],
                window_ids=window_ids,
                block_ids=block_ids,
                active=block.active,
                index_topk=self._spec.draft_index_topk,
                out=self._draft_rows[plane, :num_rows],
            )
            for plane in range(self._draft_rows.shape[0])
        ]
        return tuple(rows[plane] for plane in self._draft_topk_planes)


def _check_serving_layout() -> None:
    graph = get_exec().graph.cuda_graph_config
    conflicts = hyv4_dfly_cuda_graph_conflicts(
        decode_backend=graph.decode.backend, prefill_backend=graph.prefill.backend
    )
    if require_mlp_sync():
        conflicts.append(
            "padded or attention-TP-sharded verify batches (an MoE all-to-all "
            "backend or --moe-dense-tp-size)"
        )
    if conflicts:
        raise ValueError(f"DFLY does not support {'; '.join(conflicts)}.")


class HY4DFlyWorkerV2(_BaseDFlyWorkerV2):
    """Hy4 uses a separate TP runner and stages live rows for composite replay."""

    _draft_input_error = "DFLY decode expects the draft state of its prefill."

    def _init_draft(self, gpu_id, nccl_port):
        _check_serving_layout()
        self.device = self.target_worker.device
        self._target_model = _hyv4_language_model(self.model_runner.model)
        # The draft reads and writes target KV, so it must run the target's DSA backend.
        bundle = build_draft_tp_worker(
            server_args=self.server_args,
            gpu_id=gpu_id,
            nccl_port=nccl_port,
            target_model_config=self.model_runner.model_config,
            algo_label="DFLY",
            attention_backend_override=attention_backends()[0],
        )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        if not getattr(self.draft_model, "is_hyv4_dfly_draft", False):
            raise ValueError(
                f"DFLY needs the HYV4ForCausalLMDFly draft, got {type(self.draft_model)}"
            )
        self.spec = self.draft_model.spec
        self.block_size = self.spec.verify_width
        if get_spec().speculative_num_draft_tokens != self.block_size:
            raise ValueError(
                f"DFLY block width {self.block_size} disagrees with "
                f"speculative_num_draft_tokens={get_spec().speculative_num_draft_tokens}"
            )
        self._share_embed_and_head()
        self._producer_layers = dfly_producer_layers(self.spec.target_index_layers)
        self._draft_topk_planes = dfly_draft_topk_planes(self.spec.target_index_layers)
        self._capture: Optional[DFlyProducerCapture] = None
        self._state: Optional[VLDFlyRequestState] = None
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=self.spec.query_width, device=self.device
        )
        self._max_context_len = self.model_runner.model_config.context_len
        self._physical_ids: Optional[bool] = None
        self._execution: Optional[VLDFlyExecution] = None

    def __getattr__(self, name):
        # Delegate the rest of the TpModelWorker surface to the target worker;
        # the guard keeps a lookup before __init__ from recursing.
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def weight_update_runners(self):
        return [("draft", self.draft_model_runner)]

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (self.model_runner.attn_backend, self.draft_model_runner.attn_backend)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        # The draft keeps its KV in target layers; its own pool is a placeholder.
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=MemoryPoolConfig(
                max_total_num_tokens=64,
                max_running_requests=memory_pool_config.max_running_requests,
            ),
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        num_rows = req_to_token_pool.req_to_token.shape[0]
        topk = self.spec.target_index_topk
        self._state = VLDFlyRequestState(
            num_rows=num_rows,
            hidden_size=self._target_model.config.hidden_size,
            hidden_dtype=self.model_runner.model_config.dtype,
            num_producers=len(self._producer_layers),
            topk=topk,
            device=self.device,
        )
        # Row 0 is the pool's padding row; every other row may be in one verify.
        self._capture = DFlyProducerCapture(
            producer_layers=self._producer_layers,
            max_rows=(num_rows - 1) * self.block_size,
            topk=topk,
            device=self.device,
        )
        _attach_topk_capture(
            model=self._target_model,
            capture=self._capture,
            layer_ids=self._producer_layers,
        )

    def clear_cache_pool(self):
        self._state.invalidate_all()

    def init_attention_backends(self):
        self._draft_worker.init_attention_backends()
        self._physical_ids = self._check_attention_backends()
        self._check_target_kv_layers()
        # One-shot MHA prefill bypasses the MLA core where the top-k capture records.
        self.model_runner.attn_backend.supports_mha_one_shot = False
        self._init_execution()
        self._install_capture_hooks()

    def _init_execution(self) -> None:
        # Bound before the scheduler initializes the target's graphs and runners.
        self._execution = VLDFlyExecution(
            draft_model=self.draft_model,
            state=self._state,
            draft_topk_planes=self._draft_topk_planes,
            physical_ids=self._physical_ids,
            max_context_len=self._max_context_len,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            runner_ids=self.model_runner.runner_ids,
            block_spec_info=self._draft_block_spec_info,
            # A verify holds at most every row but the padding row 0.
            max_requests=self.model_runner.req_to_token_pool.req_to_token.shape[0] - 1,
            device=self.device,
        )
        self.model_runner.model.dfly_execution = self._execution

    def _install_capture_hooks(self) -> None:
        self.model_runner.capture_head_hooks.append(self._stage_graph_capture)
        self.model_runner.capture_tail_hooks.append(self._end_graph_capture)

    def _stage_graph_capture(self, graph_runner, forward_batch: ForwardBatch) -> None:
        # Runs inside the captured region, so it changes host state only.
        self._execution.stage_capture(batch_size=forward_batch.batch_size)
        self._capture.arm(num_rows=forward_batch.input_ids.shape[0])

    def _end_graph_capture(
        self, graph_runner, output, forward_batch: ForwardBatch, num_tokens: int
    ) -> None:
        self._execution.end_capture()
        self._capture.disarm()

    def init_cuda_graphs(self):
        self._draft_worker.init_cuda_graphs(capture_decode_cuda_graph=False)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        # Publish only once the generation and committed length have been recorded.
        result = super().forward_batch_generation(
            batch, pp_proxy_tensors=pp_proxy_tensors
        )
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result

    def _begin_prefill(self, batch):
        extend_lens = torch.tensor(batch.extend_lens, device=self.device)
        self._capture.begin(
            num_rows=len(batch.extend_lens), keep_rows=extend_lens.cumsum(0) - 1
        )

    def _save_prefill(self, batch, hidden_states):
        # Every prefill rewrites its rows, so a resumed or host-restored request
        # never drafts from top-k ids of an earlier KV mapping.
        self._write_state(
            batch,
            hidden=hidden_states,
            topk=self._capture.finish(),
            committed_len=batch.seq_lens,
            mrope_delta=(
                self._mrope_deltas(batch) if self.draft_model.is_mrope_enabled else None
            ),
        )

    def _verify(self, batch, draft_input):
        bs = batch.batch_size()
        block_size = self.block_size
        verify_slots = self._allocate_verify_slots(batch).view(bs, block_size)
        live = self._live_rows(batch)
        bonus_tokens = draft_input.bonus_tokens
        self._wait_for_target_hicache_load(batch)
        # The target drafts into the remaining columns before embedding.
        verify_ids = bonus_tokens.new_zeros((bs, block_size), dtype=torch.int64)
        verify_ids[:, 0].copy_(bonus_tokens)
        verify_forward_batch = self._prepare_verify(
            batch, verify_ids=verify_ids.flatten(), verify_slots=verify_slots
        )
        self._execution.stage(live=live)
        self._capture.begin(num_rows=bs * block_size)
        try:
            # Replays the composite decode graph when the batch fits a bucket,
            # else runs the same forward eagerly.
            target_out = self._run_target(verify_forward_batch)
        finally:
            self._execution.unstage()
        # The next verify rewrites the execution's candidate buffer.
        candidates = self._execution.candidates(bs).clone()
        return target_out, candidates, None

    def _prepare_verify(
        self,
        batch: ScheduleBatch,
        *,
        verify_ids: torch.Tensor,
        verify_slots: torch.Tensor,
    ) -> ForwardBatch:
        return self._prepare_verify_batch(
            batch,
            batch.spec_info,
            verify_ids=verify_ids,
            verify_slots=verify_slots,
            positions=dfly_verify_positions(
                anchors=batch.seq_lens,
                query_width=self.block_size,
                max_context_len=self._max_context_len,
            ),
        )

    def _wait_for_target_hicache_load(self, batch: ScheduleBatch) -> None:
        # The draft reads late target layers before the target's own per-layer
        # load waits run.
        if batch.hicache_consumer_index >= 0:
            counter = self.target_worker.hicache_layer_transfer_counter
            counter.events[batch.hicache_consumer_index].wait(counter.num_layers - 1)

    def _commit_state(self, batch, hidden_states, source_rows, new_seq_lens):
        # Gathers copy out of the capture planes and the graph's hidden output
        # before the next forward rewrites them.
        target_topk = self._capture.finish()
        self._write_state(
            batch,
            hidden=hidden_states[source_rows],
            topk=target_topk[:, source_rows],
            committed_len=new_seq_lens,
        )
        if self._physical_ids:
            for req in batch.reqs:
                if req.kv.row_rebound:
                    req.kv.row_rebound = False

    def _live_rows(self, batch: ScheduleBatch) -> torch.Tensor:
        """``[bs]`` whether each request's state was written for its current
        pool row, cache epoch and committed length; others draft nothing."""
        rows_cpu = batch.req_pool_indices_cpu
        live = self._state.live(
            rows_cpu=rows_cpu,
            rows=batch.req_pool_indices,
            generations=self.model_runner.req_to_token_pool.req_generation[rows_cpu],
            committed_len=batch.seq_lens,
        )
        # Radix insertion can replace physical slots without reallocating the row.
        if self._physical_ids:
            for i, req in enumerate(batch.reqs):
                if req.kv.row_rebound:
                    live[i] = False
        return live

    def _write_state(self, batch: ScheduleBatch, **values) -> None:
        rows_cpu = batch.req_pool_indices_cpu
        self._state.write(
            rows_cpu=rows_cpu,
            rows=batch.req_pool_indices,
            generations=self.model_runner.req_to_token_pool.req_generation[rows_cpu],
            **values,
        )

    def _mrope_deltas(self, batch: ScheduleBatch) -> torch.Tensor:
        deltas = [
            (
                torch.zeros(1, dtype=torch.int64)
                if mm is None
                else mm.mrope_position_delta.squeeze(0)
            )
            for mm in batch.multimodal_inputs
        ]
        return async_h2d_stack(deltas, device=self.device).view(-1)

    def _share_embed_and_head(self) -> None:
        embed, head = self._target_model.get_embed_and_head()
        with draft_model_scope():
            draft_embed, draft_head = self.draft_model.get_embed_and_head()
            shared_pairs = [("embedding", embed, draft_embed)]
            if not self.draft_model.has_own_lm_head:
                shared_pairs.append(("LM head", head, draft_head))
            for name, shared, own in shared_pairs:
                if shared.dtype != torch.bfloat16 or shared.shape != own.shape:
                    raise ValueError(
                        f"DFLY shares the target's BF16 {name}; got {shared.dtype} "
                        f"{tuple(shared.shape)} for a draft {name} of {tuple(own.shape)}"
                    )
            self.draft_model.set_embed_and_head(embed, head)

    def _check_attention_backends(self) -> bool:
        target = self.model_runner.attn_backend
        draft = self.draft_model_runner.attn_backend
        for role, backend in (("target", target), ("draft", draft)):
            if not isinstance(backend, DeepseekSparseAttnBackend):
                raise ValueError(
                    f"DFLY needs the DSA attention backend for the {role}, "
                    f"got {type(backend).__name__}"
                )
        return check_dfly_attention_backends(
            draft_decode_impl=draft.dsa_decode_impl,
            draft_fused_topk=draft.use_fused_topk,
            target_fused_topk=target.use_fused_topk,
            transform_methods={
                "target prefill": target.get_topk_transform_method(ForwardMode.EXTEND),
                "target verify": target.get_topk_transform_method(
                    ForwardMode.TARGET_VERIFY
                ),
                "draft block": draft.get_topk_transform_method(
                    ForwardMode.TARGET_VERIFY
                ),
            },
            index_kpool=draft.dsa_index_kpool,
            has_hisparse=draft.hisparse_coordinator is not None,
            translates_ids=self.model_runner.runner_ids.is_translating,
        )

    def _check_target_kv_layers(self) -> None:
        target_layers = self._target_model.model.layers
        pool = self.model_runner.token_to_kv_pool
        for layer, target_id in zip(
            self.draft_model.model.layers, self.spec.target_kv_layers, strict=True
        ):
            draft_attn = layer.self_attn.attn_mqa
            target_attn = target_layers[target_id].self_attn.attn_mqa
            geometry = [
                (
                    attn.layer_id,
                    attn.tp_q_head_num,
                    attn.tp_k_head_num,
                    attn.head_dim,
                    attn.v_head_dim,
                    attn.scaling,
                )
                for attn in (draft_attn, target_attn)
            ]
            if geometry[0] != geometry[1]:
                raise ValueError(
                    f"DFLY draft attention must alias target layer {target_id} "
                    f"with the same MLA geometry: draft {geometry[0]}, "
                    f"target {geometry[1]}"
                )
            key_buffer = pool.get_key_buffer(target_id)
            if key_buffer.dtype != torch.bfloat16:
                raise ValueError(
                    f"DFLY writes BF16 MLA KV into target layer {target_id}, "
                    f"whose cache is {key_buffer.dtype}"
                )
