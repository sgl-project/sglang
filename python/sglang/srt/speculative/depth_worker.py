"""Self-speculation with shallow recurrent drafting and full-depth verification.

The target drafts at depth t < T without separate weights. A round contains an
anchor (the last sampled token) and k drafts at their unshifted positions.
NGRAM tree verification accepts the anchor plus a matching draft prefix, so
accept_lens - 1 counts accepted drafts.

Each recurrence has separate KV slots. Shallow steps write only the allocated
round slots; full-depth verification overwrites them. Mutable draft depth must
be restored before verification, and forwards run eagerly without overlap.
"""

import logging
from typing import Optional

import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.reconstruct_tree import (
    reconstruct_indices_from_tree_mask_func,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_device, get_schedule, get_spec
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.eagle_worker_common import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
    accept_draft_tree,
    bind_eagle_runtime_hooks,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    prepare_mamba_track_for_verify,
    record_stream_for_v2_verify,
)
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

# Same choice as the NGRAM worker: QLEN_MASK is faster but needs matching
# flashinfer changes, so the mask carries the prefix ones as well.
USE_FULL_MASK = True


def resolve_depth_model(model: torch.nn.Module, draft_depth: int) -> torch.nn.Module:
    """Find the submodule exposing the recurrence bound.

    The target is a ``*ForCausalLM`` whose inner ``.model`` carries
    ``set_draft_depth`` / ``total_ut_steps``, but compilation or platform
    wrappers can add a level, so walk a few instead of assuming one.
    """
    candidate = model
    for _ in range(4):
        if hasattr(candidate, "set_draft_depth") and hasattr(
            candidate, "total_ut_steps"
        ):
            break
        inner = getattr(candidate, "model", None)
        if inner is None or inner is candidate:
            inner = getattr(candidate, "module", None)
        if inner is None or inner is candidate:
            raise ValueError(
                "speculative algorithm DEPTH needs a recurrent-depth target whose "
                "inner model exposes `set_draft_depth` and `total_ut_steps`; "
                f"{type(model).__name__} does not."
            )
        candidate = inner

    full_depth = candidate.total_ut_steps
    if not 0 < draft_depth < full_depth:
        raise ValueError(
            f"speculative_draft_depth={draft_depth} must be in (0, {full_depth}), "
            "the target's full recurrence depth."
        )
    logger.info(
        "Depth-axis drafting with %d of %d recurrence iterations.",
        draft_depth,
        full_depth,
    )
    return candidate


class DepthWorker(BaseSpecWorker):
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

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
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = get_device().device

        spec = get_spec()
        self.draft_depth = spec.speculative_draft_depth
        self.speculative_num_steps = spec.speculative_num_steps
        self.draft_token_num = spec.speculative_num_draft_tokens
        self.speculative_num_draft_tokens = self.draft_token_num
        if self.draft_token_num != self.speculative_num_steps + 1:
            raise ValueError(
                "DEPTH drafts a linear chain, so speculative_num_draft_tokens must "
                f"be speculative_num_steps + 1; got {self.draft_token_num} and "
                f"{self.speculative_num_steps}."
            )
        # Resolved in alloc_memory_pool: the target model is not built yet here.
        self._depth_model = None
        # Node 0 is read off req.output_ids, which the scheduler only keeps
        # current when the previous round's result has been processed. _handle_depth
        # declares overlap off; assert it here rather than trust the resolution,
        # because under overlap the anchor would silently be one round stale.
        if not server_args.disable_overlap_schedule:
            raise ValueError(
                "DEPTH requires --disable-overlap-schedule: it reads the previous "
                "round's token from req.output_ids, which lags under overlap."
            )

    def alloc_memory_pool(self, **kwargs):
        # The target memory pool does not exist yet when __init__ runs.
        self.req_to_token_pool, self.token_to_kv_pool_allocator, _ = (
            self._target_worker.get_memory_pool()
        )
        self.max_batch_size = self.model_runner.max_running_requests
        self._depth_model = resolve_depth_model(
            self.model_runner.model, self.draft_depth
        )
        self._init_preallocated_tensors()

    @property
    def draft_worker(self) -> Optional[EagleDraftWorkerBase]:
        # The drafter is the target itself, so there is no separate draft
        # worker -- and returning None is also what keeps init_cuda_graphs from
        # capturing a graph that would freeze the recurrence bound.
        return None

    def clear_cache_pool(self):
        pass

    def init_attention_backends(self):
        super().init_attention_backends()
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=False
        )

    def _init_preallocated_tensors(self):
        depth = self.draft_token_num
        max_bs = self.max_batch_size
        max_total_drafts = max_bs * depth

        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (max_bs, depth), dtype=torch.int64, device=self.device
        )
        self.retrieve_next_token = torch.empty(
            (max_bs, depth), dtype=torch.int64, device=self.device
        )
        self.retrieve_next_sibling = torch.empty(
            (max_bs, depth), dtype=torch.int64, device=self.device
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_bs * depth * depth,), dtype=torch.bool, device=self.device
        )

        # ``mask[b, i, j]`` marks j as an ancestor of i, and the diagonal is
        # part of that: a node attends to itself. `_derive_tree_links` derives
        # parents by restricting to j < i, which is exactly why the diagonal has
        # to be True here -- leaving it False makes every node blind to its own
        # KV. It is the same for every request and every round, so build once.
        chain = torch.tril(
            torch.ones(depth, depth, dtype=torch.bool, device=self.device), diagonal=0
        )
        self._chain_mask = chain.expand(max_bs, depth, depth).reshape(-1).contiguous()

        # Single-node verify args for the shallow draft steps. The one node is
        # its own ancestor, so this mask is all True.
        self._draft_step_mask = torch.ones(max_bs, dtype=torch.bool, device=self.device)
        self._draft_step_index = torch.zeros(
            (max_bs, 1), dtype=torch.int64, device=self.device
        )
        self._draft_step_none = torch.full(
            (max_bs, 1), -1, dtype=torch.int64, device=self.device
        )

        self.draft_tokens_batch = []
        self.tree_mask_batch = []
        self.retrieve_indexes_batch = []
        self.retrieve_next_token_batch = []
        self.retrieve_next_sibling_batch = []
        self.positions_batch = []
        for bs in range(0, max_bs + 1):
            self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
            self.retrieve_next_token_batch.append(self.retrieve_next_token[:bs, :])
            self.retrieve_next_sibling_batch.append(self.retrieve_next_sibling[:bs, :])
            self.positions_batch.append(self.positions[: bs * depth])
            self.draft_tokens_batch.append(self.draft_tokens[: bs * depth])
            self.tree_mask_batch.append(self.tree_mask[: bs * depth * depth])

    def _run_shallow_step(
        self,
        batch: ScheduleBatch,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        bs: int,
    ) -> torch.Tensor:
        """One one-token target forward bounded to ``draft_depth`` iterations.

        Runs through the target worker on a hand-built ForwardBatch, the same
        way UNO drives its draft block, because there is no draft model runner
        to go through.
        """
        spec_info = NgramVerifyInput(
            draft_token=input_ids,
            custom_mask=self._draft_step_mask[:bs],
            positions=positions,
            retrieve_index=self._draft_step_index[:bs],
            retrieve_next_token=self._draft_step_none[:bs],
            retrieve_next_sibling=self._draft_step_none[:bs],
            draft_token_num=1,
        )
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=batch.req_pool_indices[:bs],
            seq_lens=prefix_lens,
            out_cache_loc=out_cache_loc,
            # Host-side sums: reading them off the GPU would sync every step.
            seq_lens_sum=int(prefix_lens_cpu.sum()),
            seq_lens_cpu=prefix_lens_cpu,
            positions=positions,
            spec_algorithm=SpeculativeAlgorithm.DEPTH,
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        self.model_runner.runner_ids.bind_own_plan(forward_batch)

        # Restored in a finally: a leaked bound would make the *verify* pass
        # shallow too, which silently changes the output distribution.
        self._depth_model.set_draft_depth(self.draft_depth)
        try:
            result = self.target_worker.forward_batch_generation(
                batch=None, forward_batch=forward_batch, is_verify=True
            )
        finally:
            self._depth_model.set_draft_depth(None)

        logits = result.logits_output.next_token_logits
        if logits is None:
            raise RuntimeError("DEPTH draft step returned no logits.")
        # Greedy proposal. Under sampling the verify step's rejection sampler is
        # what makes the result exact, so the proposal may stay argmax.
        return sampling_argmax(logits).view(bs).to(torch.int64)

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        # Decode-only: extend goes through the plain target forward.
        if not batch.forward_mode.is_decode():
            return

        bs = len(batch.reqs)
        depth = self.draft_token_num
        steps = self.speculative_num_steps

        seq_lens = batch.seq_lens
        seq_lens_cpu = batch.seq_lens_cpu

        # D slots per request covering positions L..L+D-1. The k shallow draft
        # steps write the first k of them; verification overwrites all D.
        out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=seq_lens,
            end_offset=seq_lens + depth,
            batch_size=bs,
            draft_token_num=depth,
            device=self.device,
        )
        locs_view = out_cache_loc.view(bs, depth)

        ones_masks = None
        if USE_FULL_MASK and not _is_cpu:
            ones_masks = [
                torch.ones((depth, seq_lens_cpu[i]), device=self.device)
                for i in range(bs)
            ]

        # Node 0 is not a draft: it is the token the target predicted in the
        # previous forward (the prefill's sample on the first decode round, the
        # bonus token after that), so it is accepted unconditionally and
        # `accept_lens - 1` is the number of *correct* drafts. The scheduler
        # hands a spec worker a decode batch with input_ids unset -- spec
        # decoding owns decode preparation -- but it does keep req.output_ids
        # current, and its last entry is exactly this token. That holds only
        # because __init__ insists on overlap being off; under overlap the
        # previous round's accepted tokens are not yet in output_ids, which is
        # why NGRAM splices them from spec_info instead.
        node_tokens = torch.empty(bs, depth, dtype=torch.int64, device=self.device)
        anchors = []
        for req in batch.reqs:
            if len(req.output_ids) == 0:
                raise RuntimeError(
                    f"DEPTH needs the previous round's token for node 0, but "
                    f"request {req.rid} has no output_ids at seq_len "
                    f"{int(batch.seq_lens[0])}; a decode batch should never "
                    "contain a request that has not been sampled yet."
                )
            anchors.append(req.output_ids[-1])
        node_tokens[:, 0] = torch.tensor(anchors, dtype=torch.int64, device=self.device)

        cur = node_tokens[:, 0]
        for step in range(steps):
            cur = self._run_shallow_step(
                batch,
                input_ids=cur,
                positions=(seq_lens + step)[:bs],
                out_cache_loc=locs_view[:, step],
                prefix_lens=(seq_lens + step)[:bs],
                prefix_lens_cpu=(seq_lens_cpu + step)[:bs],
                bs=bs,
            )
            node_tokens[:, step + 1] = cur

        draft_tokens = node_tokens.reshape(-1)
        self.tree_mask_batch[bs].copy_(self._chain_mask[: bs * depth * depth])
        mask = self.tree_mask_batch[bs].view(bs, depth, depth)

        retrieve_index = self.retrieve_indexes_batch[bs]
        retrieve_next_token = self.retrieve_next_token_batch[bs]
        retrieve_next_sibling = self.retrieve_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        reconstruct_indices_from_tree_mask_func(
            self.tree_mask_batch[bs],
            batch.seq_lens,
            positions,  # mutable
            retrieve_index,  # mutable
            retrieve_next_token,  # mutable
            retrieve_next_sibling,  # mutable
            bs,
            depth,
        )

        tree_mask = self.tree_mask_batch[bs]
        if USE_FULL_MASK and not _is_cpu:
            # Widen each request's chain mask with an all-ones prefix block, so
            # every draft node can read the committed context.
            parts = [
                torch.cat((ones_masks[i], mask[i]), dim=1).to(torch.bool).flatten()
                for i in range(bs)
            ]
            tree_mask = torch.cat(parts, dim=0)

        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.input_ids = draft_tokens
        batch.out_cache_loc = out_cache_loc

        prepare_mamba_track_for_verify(batch)

        batch.spec_info = NgramVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            draft_token_num=depth,
        )

    def forward_batch_generation(
        self, batch: ScheduleBatch, on_publish=None, pp_proxy_tensors=None
    ) -> GenerationBatchResult:
        fwd_stream = torch.get_device_module(self.device).current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        bs = len(batch.reqs)

        set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
        self._prepare_for_speculative_decoding(batch)
        set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

        verify_input: NgramVerifyInput = batch.spec_info
        accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)

        if batch.forward_mode.is_target_verify():
            verify = self.model_runner.sampling_pipeline.bind_verify(
                batch, VerifyRows.tree(verify_input, full_mask=True)
            )
            host_tree = (
                HostVerifyTree.from_block(
                    verify_input.draft_token.view(bs, self.draft_token_num)
                )
                if verify.needs_host_tree
                else None
            )
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )
            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            verify_input = batch.spec_info
            logits, sampling_info = verify.adjust(
                logits_output, host_tree=host_tree, barrier=None
            )
            accept = accept_draft_tree(
                batch,
                logits,
                sampling_info,
                watermark=verify.watermark is not None,
                verify_input=verify_input,
                logits_output=logits_output,
                speculative_runtime_hooks=self._speculative_runtime_hooks,
            )
            accept = verify.commit(accept, logits_output=logits_output)
            predict, accept_lens, accept_index = (
                accept.tokens,
                accept.accept_lens,
                accept.accept_index,
            )
            new_seq_lens = batch.seq_lens + accept_lens
            commit_mamba_states_after_verify(
                self.target_worker,
                batch,
                accept_lens,
                accept_index,
                self.draft_token_num,
            )
            accept_tokens = predict[accept_index].flatten()
            next_token_ids = accept_tokens

            # The KV mover expects drafts-only counts; accept_lens counts the
            # anchor, so the number of correct drafts is accept_lens - 1.
            num_correct_drafts_per_req = accept_lens - 1
            move_accept_tokens_to_target_kvcache(
                batch,
                accept_index,
                num_correct_drafts_per_req,
                self.token_to_kv_pool_allocator,
            )
            if on_publish is not None:
                on_publish(new_seq_lens)

            batch.forward_mode = ForwardMode.DECODE
        else:
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
            logits_output, predict, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )
            new_seq_lens = batch.seq_lens.clone()

            accept_tokens = torch.zeros(
                bs, self.draft_token_num, dtype=torch.int32, device=self.device
            )
            accept_tokens[:, 0] = predict
            accept_tokens = accept_tokens.flatten()
            next_token_ids = predict

            if on_publish is not None:
                on_publish(new_seq_lens)

        next_draft_input = NgramVerifyInput(
            draft_token_num=self.draft_token_num,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            # Consumed by the non-overlap V2 scheduler branch to advance
            # batch.seq_lens after the isolation restore.
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )
