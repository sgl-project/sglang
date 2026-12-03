from __future__ import annotations

import logging
from http import HTTPStatus
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.model_executor.forward_batch_info import direct_load_back_ints_to_device
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class ScheduleBatchDisaggregationDecodeMixin:
    def prepare_for_prebuilt(self: ScheduleBatch):
        """
        Prepare a prebuilt extend by populate metadata
        Adapted from .prepare_for_extend().
        """

        self.forward_mode = ForwardMode.PREBUILT
        reqs = self.reqs
        # PREBUILT never enters a model forward. Keep the legacy scalar metadata,
        # but do not flatten and copy every transferred prompt to the GPU only to
        # discard it before the first decode step.
        seq_lens = []
        pre_lens = []
        req_pool_indices = []

        # Pre-calculate total extend tokens for metrics/stats. PREBUILT never
        # enters a model forward, and filter_batch/merge_batch reset
        # out_cache_loc to None before prepare_for_decode allocates decode
        # slots, so skip allocating and copying out_cache_loc on GPU.
        extend_num_tokens = sum(req.extend_len for req in reqs)

        for req in reqs:
            req_pool_indices.append(req.kv.req_pool_idx)
            pre_len = req.prefix_len

            seq_len = pre_alloc_fill_len(req)
            seq_lens.append(seq_len)
            if len(req.output_ids) == 0:
                assert seq_len - pre_len == req.extend_len, (
                    f"seq_len={seq_len}, pre_len={pre_len}, req.extend_len={req.extend_len}"
                )

            if not req.retracted_stain:
                # Clamp to avoid double-counting: already_computed is seeded from
                # the prefill-reported cached_tokens in _commit_transfer_to_req, so
                # a decode-side prefix shorter than the prefill report must not
                # subtract from cached_tokens.
                delta = max(0, pre_len - req.already_computed)
                if delta:
                    storage_end = req.fulfilled_storage_hit_len(pre_len)
                    storage = storage_end - req.fulfilled_storage_hit_len(
                        pre_len - delta
                    )
                    host_tail = min(delta, req.host_loaded_length)
                    # An L3 hit can also be part of this request's host load.
                    storage_in_host = storage_end - req.fulfilled_storage_hit_len(
                        pre_len - host_tail
                    )
                    host = host_tail - storage_in_host
                    req.cached_tokens += delta
                    req.cached_tokens_device += delta - host - storage
                    req.cached_tokens_host += host
                    req.cached_tokens_storage += storage
                req.already_computed = seq_len
            req.is_retracted = False
            pre_lens.append(pre_len)

        # Set fields
        # The first decode input and speculative extras are seeded by
        # process_prebuilt through FutureMap, so merge/forward-entry rebuilds
        # input_ids from the relay.
        self.input_ids = None
        self.req_pool_indices = async_h2d(
            req_pool_indices, dtype=torch.int64, device=self.device
        )
        self.req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
        self.seq_lens = async_h2d(seq_lens, dtype=torch.int64, device=self.device)
        self.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        self.orig_seq_lens = async_h2d(seq_lens, dtype=torch.int32, device=self.device)
        self.out_cache_loc = None
        self.seq_lens_sum = sum(seq_lens)

        if self.return_logprob:
            self.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            self.token_ids_logprobs = [r.logprob.token_ids_logprob for r in reqs]

        self.extend_num_tokens = extend_num_tokens
        self.prefix_lens = [r.prefix_len for r in reqs]
        self.extend_lens = [r.extend_len for r in reqs]
        self.extend_logprob_start_lens = None
        self.extend_input_logprob_token_ids = None
        self.multimodal_inputs = [r.multimodal_inputs for r in reqs]

        # Per-request sampling state is built at each launch.
        self.sampling_info = SamplingBatchInfo(
            vocab_size=self.model_config.vocab_size, device=self.device
        )

    def prepare_prebuilt_host_and_cache(
        self: ScheduleBatch,
    ) -> Optional[torch.Tensor]:
        """Run host-side bookkeeping, radix cache checkpointing, grammar advance,
        and pinned token H2D staging for a prebuilt batch on schedule_stream."""
        last_tokens: List[int] = []
        for req in self.reqs:
            last_tokens.append(req.output_ids[-1])
            # PREBUILT does not materialize a local SWA branching window.
            if req.swa_branching_seqlen is not None:
                req.swa_branching_seqlen = None
            checkpoint_kv_cache(req, self.tree_cache)
            if req.grammar is not None:
                # FIXME: this try-except block is for handling unexpected xgrammar issue.
                try:
                    # if it is not None, then the grammar is from a retracted request, and we should not
                    # accept the token as it's already accepted
                    if req.grammar.current_token is None:
                        req.grammar.accept_token(req.output_ids[-1])
                except ValueError as e:
                    from sglang.srt.managers.req_types import FINISH_ABORT

                    # Grammar accept_token can raise ValueError if the token is not in the grammar.
                    # This can happen if the grammar is not set correctly or the token is invalid.
                    # Use request_finish (not finish_outside_step) so that process_batch_result_prebuilt
                    # handles the release via update_finish_state -> release_kv_cache in one place.
                    error_message = f"Grammar accept_token failed for req {req.rid} with token {req.output_ids[-1]}: {e}"
                    req.request_finish(
                        FINISH_ABORT(error_message, HTTPStatus.INTERNAL_SERVER_ERROR)
                    )
                req.grammar.finished = req.finished()
        if not last_tokens:
            return None
        return direct_load_back_ints_to_device(last_tokens, self.device)

    def seed_prebuilt_future_map(
        self: ScheduleBatch,
        future_map: FutureMap,
        last_tokens_tensor: Optional[torch.Tensor],
    ) -> None:
        """Seed FutureMap (and speculative draft input) for a prebuilt batch."""
        if last_tokens_tensor is None:
            last_tokens = [req.output_ids[-1] for req in self.reqs]
            last_tokens_tensor = direct_load_back_ints_to_device(
                last_tokens, self.device
            )
        spec_info = self.spec_algorithm.build_disagg_draft_input(
            self,
            last_tokens_tensor,
            future_map,
        )
        if spec_info is not None:
            self.spec_info = spec_info
        else:
            # Non-spec: stash last token into the relay so the first DECODE's
            # resolve_forward_inputs gathers it like any other decode iter.
            future_map.stash(
                self.req_pool_indices, RelayPayload(bonus_tokens=last_tokens_tensor)
            )
            self.input_ids = None

    def process_prebuilt(
        self: ScheduleBatch,
        future_map: FutureMap,
    ):
        """Assign the buffered last input id to schedule batch"""
        last_tokens_tensor = (
            ScheduleBatchDisaggregationDecodeMixin.prepare_prebuilt_host_and_cache(self)
        )
        ScheduleBatchDisaggregationDecodeMixin.seed_prebuilt_future_map(
            self, future_map, last_tokens_tensor
        )
