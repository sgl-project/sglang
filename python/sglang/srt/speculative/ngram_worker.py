import logging
from collections import deque
from typing import List, Optional

import numpy as np
import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.reconstruct_tree import (
    reconstruct_indices_from_tree_mask_func,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import (
    get_device,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.srt.speculative.eagle_worker_common import (
    accept_draft_tree,
    bind_eagle_runtime_hooks,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_utils import (
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    prepare_mamba_track_for_verify,
    record_stream_for_v2_verify,
)
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)


USE_FULL_MASK = True
# Tail of each request's context inserted into the trie once its prefill ends.
NGRAM_EXTEND_PROMPT_WINDOW = 1024


def _derive_tree_links(
    mask: np.ndarray, bs: int, draft_token_num: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side (retrive_next_token, retrive_next_sibling), matching what
    reconstruct_indices_from_tree_mask produces on device.

    ``mask[b, i, j]`` marks node j as an ancestor of node i, so i's immediate parent
    is the largest such j < i, and both links follow from the parents alone.
    """
    tree = mask.reshape(bs, draft_token_num, draft_token_num)
    node_order = np.arange(draft_token_num)
    ancestors = tree & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)

    next_token = np.full((bs, draft_token_num), -1, dtype=np.int64)
    next_sibling = np.full((bs, draft_token_num), -1, dtype=np.int64)
    for b in range(bs):
        # Descending scan, so every k > i is already recorded when i is reached.
        earliest_child_of = {}
        for i in reversed(range(draft_token_num)):
            next_token[b, i] = earliest_child_of.get(i, -1)
            parent = int(parents[b, i])
            if parent >= 0:
                next_sibling[b, i] = earliest_child_of.get(parent, -1)
                earliest_child_of[parent] = i
    return torch.from_numpy(next_token), torch.from_numpy(next_sibling)


class NGRAMWorker(BaseSpecWorker):
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

    def alloc_memory_pool(self, **kwargs):
        # The target memory pool does not exist yet when __init__ runs.
        self.req_to_token_pool, self.token_to_kv_pool_allocator, _ = (
            self._target_worker.get_memory_pool()
        )
        self.max_batch_size = self.model_runner.max_running_requests
        self._init_preallocated_tensors()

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
        self.draft_token_num: int = get_spec().speculative_num_draft_tokens
        self.max_trie_depth: int = get_spec().speculative_ngram_max_trie_depth
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.precompute_bonus_topk = max(1, self.draft_token_num)
        self.topk = get_spec().speculative_eagle_topk
        self.speculative_num_steps = get_spec().speculative_num_steps
        # req_to_token_pool / token_to_kv_pool_allocator are set in
        # alloc_memory_pool(), after the target pools are allocated.
        self.device = get_device().device

        # rids of the last decode batch; used to erase corpus match state for
        # requests that left the batch (see forward_batch_generation).
        self._prev_decode_rids: set = set()
        self.staged_tree_parts: Optional[tuple] = None

        self.ngram_corpus = NgramCorpus(
            min_bfs_breadth=get_spec().speculative_ngram_min_bfs_breadth,
            max_bfs_breadth=get_spec().speculative_ngram_max_bfs_breadth,
            match_type=get_spec().speculative_ngram_match_type,
            capacity=get_spec().speculative_ngram_capacity,
            max_trie_depth=get_spec().speculative_ngram_max_trie_depth,
            draft_token_num=get_spec().speculative_num_draft_tokens,
            external_sam_budget=get_spec().speculative_ngram_external_sam_budget,
            external_corpus_max_tokens=get_spec().speculative_ngram_external_corpus_max_tokens,
        )
        if get_spec().speculative_ngram_external_corpus_path is not None:
            from sglang.srt.speculative.cpp_ngram.external_corpus import (
                iter_external_corpus_chunks,
            )

            corpus_path = get_spec().speculative_ngram_external_corpus_path
            chunks = list(
                iter_external_corpus_chunks(
                    corpus_path,
                    target_worker.tokenizer,
                    get_spec().speculative_ngram_external_corpus_max_tokens,
                )
            )
            loaded = self.add_external_corpus(corpus_path, chunks)
            self.commit_corpus_load(corpus_path, loaded)
            logger.info(
                "Loaded external ngram corpus '%s' (%d tokens).",
                corpus_path,
                loaded,
            )

        # Precomputed draft cache: maps (req.rid, path_cols, bonus_token) to
        # (drafts, mask), populated by precompute_draft_tokens and consumed by
        # _prepare_for_speculative_decoding.
        self._precomputed_cache = None
        # Maps (req.rid, path_cols) to the predicted bonus candidates used for
        # bonus_prediction_hit_rate.
        self._precomputed_bonus_candidates = None
        self._precomputed_draft_tokens_np = (
            None  # the current batch's draft tokens (numpy)
        )
        self._precomputed_tree_mask_np = None  # the current batch's tree mask (numpy)
        self.prev_token_ids = None
        self.prev_accept_lens = None
        self._ngram_precompute_stats_interval = max(
            0, envs.SGLANG_LOG_NGRAM_PRECOMPUTE_STATS_INTERVAL.get()
        )
        self._ngram_precompute_stats_forward_ct = 0
        self._bonus_prediction_hit_ct = 0
        self._bonus_prediction_total_ct = 0
        self._bonus_prediction_all_hit_ct = 0
        self._bonus_prediction_all_total_ct = 0
        self._precomputed_cache_hit_ct = 0
        self._precomputed_cache_total_ct = 0
        self._precomputed_cache_all_hit_ct = 0
        self._precomputed_cache_all_total_ct = 0
        self._bonus_prediction_last1000 = deque(maxlen=1000)
        self._precomputed_cache_last1000 = deque(maxlen=1000)

    @property
    def draft_worker(self) -> Optional[EagleDraftWorkerBase]:
        # NGRAM has no draft model; drafts come from the CPU-side corpus.
        return None

    def clear_cache_pool(self):
        # Drain queued inserts first, or they land after the reset.
        self.ngram_corpus.synchronize()
        self.ngram_corpus.reset()
        self._prev_decode_rids = set()
        self._precomputed_cache = None
        self._precomputed_bonus_candidates = None
        self._precomputed_draft_tokens_np = None
        self._precomputed_tree_mask_np = None
        self.prev_token_ids = None
        self.prev_accept_lens = None
        self._ngram_precompute_stats_interval = max(
            0, envs.SGLANG_LOG_NGRAM_PRECOMPUTE_STATS_INTERVAL.get()
        )
        self._ngram_precompute_stats_forward_ct = 0
        self._bonus_prediction_hit_ct = 0
        self._bonus_prediction_total_ct = 0
        self._bonus_prediction_all_hit_ct = 0
        self._bonus_prediction_all_total_ct = 0
        self._precomputed_cache_hit_ct = 0
        self._precomputed_cache_total_ct = 0
        self._precomputed_cache_all_hit_ct = 0
        self._precomputed_cache_all_total_ct = 0
        self._bonus_prediction_last1000.clear()
        self._precomputed_cache_last1000.clear()

    def init_attention_backends(self):
        super().init_attention_backends()
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=False
        )

    def add_external_corpus(self, corpus_id: str, token_chunks: list[list[int]]) -> int:
        return self.ngram_corpus.load_external_corpus_named(corpus_id, token_chunks)

    def commit_corpus_load(self, corpus_id: str, loaded_token_count: int) -> None:
        self.ngram_corpus.commit_external_corpus_load(corpus_id, loaded_token_count)

    def remove_external_corpus(self, corpus_id: str) -> None:
        self.ngram_corpus.remove_external_corpus(corpus_id)

    def list_external_corpora(self) -> dict[str, int]:
        return self.ngram_corpus.list_external_corpora()

    def _efficient_concat_last_n(self, seq1: List[int], seq2: List[int], n: int):
        seq2_len = len(seq2)
        if seq2_len >= n:
            return seq2[-n:]

        need_from_seq1 = n - seq2_len
        return seq1[-need_from_seq1:] + seq2

    def _init_preallocated_tensors(self):
        max_total_drafts = self.max_batch_size * self.draft_token_num
        max_total_mask_size = (
            self.max_batch_size * self.draft_token_num * self.draft_token_num
        )

        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrieve_next_token = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrieve_next_sibling = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_total_mask_size,), dtype=torch.bool, device=self.device
        )

        self.draft_tokens_batch = []
        self.tree_mask_batch = []
        self.retrieve_indexes_batch = []
        self.retrieve_next_token_batch = []
        self.retrieve_next_sibling_batch = []
        self.positions_batch = []

        for bs in range(0, self.max_batch_size + 1):
            self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
            self.retrieve_next_token_batch.append(self.retrieve_next_token[:bs, :])
            self.retrieve_next_sibling_batch.append(self.retrieve_next_sibling[:bs, :])
            self.positions_batch.append(self.positions[: bs * self.draft_token_num])
            self.draft_tokens_batch.append(
                self.draft_tokens[: bs * self.draft_token_num]
            )
            self.tree_mask_batch.append(
                self.tree_mask[: bs * self.draft_token_num * self.draft_token_num]
            )

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        # Signature must match BaseSpecWorker.on_verify_complete_cpu; the
        # result processor calls it with batch_size as a keyword argument.
        if self.adaptive_controller is not None:
            self.adaptive_controller.on_verify_complete(num_correct_drafts_per_req)

    @staticmethod
    def _hit_rate(hit_ct: int, total_ct: int) -> float:
        if total_ct == 0:
            return 0.0
        return hit_ct / total_ct

    @staticmethod
    def _hit_rate_from_events(events) -> float:
        if not events:
            return 0.0
        return sum(events) / len(events)

    def _record_bonus_prediction_stats(
        self, bonus_prediction_hits: list[bool], precomputed_cache_hits: list[bool]
    ) -> None:
        bonus_prediction_hit_ct = sum(1 for hit in bonus_prediction_hits if hit)
        precomputed_cache_hit_ct = sum(1 for hit in precomputed_cache_hits if hit)

        self._ngram_precompute_stats_forward_ct += 1
        self._bonus_prediction_hit_ct += bonus_prediction_hit_ct
        self._bonus_prediction_total_ct += len(bonus_prediction_hits)
        self._bonus_prediction_all_hit_ct += bonus_prediction_hit_ct
        self._bonus_prediction_all_total_ct += len(bonus_prediction_hits)
        self._bonus_prediction_last1000.extend(bonus_prediction_hits)

        self._precomputed_cache_hit_ct += precomputed_cache_hit_ct
        self._precomputed_cache_total_ct += len(precomputed_cache_hits)
        self._precomputed_cache_all_hit_ct += precomputed_cache_hit_ct
        self._precomputed_cache_all_total_ct += len(precomputed_cache_hits)
        self._precomputed_cache_last1000.extend(precomputed_cache_hits)

        if self._ngram_precompute_stats_interval <= 0:
            return

        if (
            self._ngram_precompute_stats_forward_ct
            % self._ngram_precompute_stats_interval
            != 0
        ):
            return

        logger.info(
            "NGRAM precompute stats over %d forward steps: "
            "bonus_prediction_hit_rate=%.4f (%d/%d), "
            "precomputed_cache_hit_rate=%.4f (%d/%d), "
            "avg_bonus_prediction_hit_rate=%.4f (%d/%d), "
            "avg_precomputed_cache_hit_rate=%.4f (%d/%d), "
            "last1000_bonus_prediction_hit_rate=%.4f (%d samples), "
            "last1000_precomputed_cache_hit_rate=%.4f (%d samples)",
            self._ngram_precompute_stats_interval,
            self._hit_rate(
                self._bonus_prediction_hit_ct, self._bonus_prediction_total_ct
            ),
            self._bonus_prediction_hit_ct,
            self._bonus_prediction_total_ct,
            self._hit_rate(
                self._precomputed_cache_hit_ct, self._precomputed_cache_total_ct
            ),
            self._precomputed_cache_hit_ct,
            self._precomputed_cache_total_ct,
            self._hit_rate(
                self._bonus_prediction_all_hit_ct,
                self._bonus_prediction_all_total_ct,
            ),
            self._bonus_prediction_all_hit_ct,
            self._bonus_prediction_all_total_ct,
            self._hit_rate(
                self._precomputed_cache_all_hit_ct,
                self._precomputed_cache_all_total_ct,
            ),
            self._precomputed_cache_all_hit_ct,
            self._precomputed_cache_all_total_ct,
            self._hit_rate_from_events(self._bonus_prediction_last1000),
            len(self._bonus_prediction_last1000),
            self._hit_rate_from_events(self._precomputed_cache_last1000),
            len(self._precomputed_cache_last1000),
        )
        self._bonus_prediction_hit_ct = 0
        self._bonus_prediction_total_ct = 0
        self._precomputed_cache_hit_ct = 0
        self._precomputed_cache_total_ct = 0

    def _try_use_precomputed_drafts(
        self, batch: ScheduleBatch
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Try to use precomputed draft tokens from the previous batch's
        precompute_draft_tokens call. Returns (drafts, mask) on full or partial
        hit, or None if every request misses.

        Match conditions for each request i:
        1. predicted_bonus == bonus_token: the ngram-predicted bonus token
           (from the first-phase batch_get in precompute) must match the
           actual bonus token from verification.
        2. path_cols must match the actual accepted path from verification.
           The path includes the root/echo node, but that root is not a newly
           generated token.
        """
        if self._precomputed_cache is None or batch.has_grammar:
            return None

        bs = len(batch.reqs)
        d = self.draft_token_num

        prev_token_ids, prev_accept_lens = (
            batch.spec_info.accept_tokens,
            batch.spec_info.accept_lens,
        )
        prev_accept_index = batch.spec_info.accept_index
        if prev_accept_index is None:
            return None

        if not prev_token_ids.is_cpu:
            prev_token_ids = prev_token_ids.cpu()
            prev_accept_lens = prev_accept_lens.cpu()
        if not prev_accept_index.is_cpu:
            prev_accept_index = prev_accept_index.cpu()
        prev_token_ids_list = prev_token_ids.tolist()
        prev_accept_lens_list = prev_accept_lens.tolist()

        # Compute accepted local node indices per request from accept_index
        accepted_path_per_req = []
        accept_index_2d = prev_accept_index.reshape(bs, d)
        for i in range(bs):
            accept_len = prev_accept_lens_list[i]  # includes bonus
            local_nodes = []
            for j in range(min(accept_len, d)):
                idx = accept_index_2d[i][j].item()
                if idx != -1:
                    local_nodes.append(idx - i * d)
            accepted_path_per_req.append(tuple(local_nodes))

        result_drafts = np.empty(bs * d, dtype=np.int64)
        result_masks = np.empty(bs * d * d, dtype=np.int64)
        hit_flags = [False] * bs
        hit_count = 0
        bonus_prediction_hits = []
        precomputed_cache_hits = []
        bonus_candidates_by_path = self._precomputed_bonus_candidates or {}

        for i in range(bs):
            accept_len = prev_accept_lens_list[i]  # includes bonus token
            bonus_token = prev_token_ids_list[i * d + accept_len - 1]

            path_key = (batch.reqs[i].rid, accepted_path_per_req[i])
            predicted_bonus_tokens = bonus_candidates_by_path.get(path_key, ())
            bonus_prediction_hits.append(bonus_token in predicted_bonus_tokens)

            key = (*path_key, bonus_token)
            cached = self._precomputed_cache.get(key)
            precomputed_cache_hits.append(cached is not None)
            if cached is not None:
                drafts_for_path, mask_for_path = cached
                result_drafts[i * d : (i + 1) * d] = drafts_for_path
                result_masks[i * d * d : (i + 1) * d * d] = mask_for_path.flatten()
                hit_flags[i] = True
                hit_count += 1

        self._record_bonus_prediction_stats(
            bonus_prediction_hits, precomputed_cache_hits
        )

        # Store prev token info (needed by precompute_draft_tokens of next batch)
        self.prev_token_ids = prev_token_ids_list
        self.prev_accept_lens = prev_accept_lens_list

        if hit_count == bs:
            logger.info(f"Precomputed draft cache HIT for all {bs} requests")
            return result_drafts, result_masks
        elif hit_count == 0:
            logger.info(
                f"Precomputed draft cache MISS for all {bs} requests, "
                "falling back to fresh generation"
            )
            return None
        else:
            # Partial hit: regenerate only the missed requests and merge
            logger.info(
                f"Precomputed draft cache partial HIT: {hit_count}/{bs} requests"
            )
            return self._regenerate_missing_drafts(
                batch,
                result_drafts,
                result_masks,
                hit_flags,
                prev_token_ids_list,
                prev_accept_lens_list,
            )

    def _regenerate_missing_drafts(
        self,
        batch: ScheduleBatch,
        result_drafts: np.ndarray,
        result_masks: np.ndarray,
        hit_flags: list,
        prev_token_ids_list: list,
        prev_accept_lens_list: list,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Regenerate drafts only for requests that missed the precomputed cache,
        then merge with precomputed hits."""
        bs = len(batch.reqs)
        d = self.draft_token_num
        stride = d

        self.ngram_corpus.synchronize()

        # Collect lookup tokens only for missed requests
        miss_indices = []
        miss_req_ids = []
        miss_tokens = []
        miss_total_lens = []
        for i in range(bs):
            if not hit_flags[i]:
                # This request missed the precomputed cache
                miss_indices.append(i)
                req = batch.reqs[i]
                if not batch.has_grammar:
                    prev_tokens = prev_token_ids_list[
                        i * stride : i * stride + prev_accept_lens_list[i]
                    ]
                else:
                    prev_tokens = []
                check_token = self._efficient_concat_last_n(
                    list(req.origin_input_ids),
                    list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                    self.max_trie_depth,
                )
                miss_req_ids.append(req.rid)
                miss_tokens.append(check_token)
                miss_total_lens.append(
                    len(req.origin_input_ids) + len(req.output_ids) + len(prev_tokens)
                )

        if not miss_tokens:
            return result_drafts, result_masks

        # Batch lookup only for missed requests
        miss_drafts, miss_masks = self.ngram_corpus.batch_get(
            miss_req_ids, miss_tokens, miss_total_lens
        )
        miss_drafts_2d = miss_drafts.reshape(len(miss_indices), d)
        miss_masks_3d = miss_masks.reshape(len(miss_indices), d, d)

        # Merge into results
        for j, i in enumerate(miss_indices):
            result_drafts[i * d : (i + 1) * d] = miss_drafts_2d[j]
            result_masks[i * d * d : (i + 1) * d * d] = miss_masks_3d[j].flatten()

        return result_drafts, result_masks

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(batch.reqs)
        stride = self.draft_token_num

        # Splice the last round's accepted tokens until its result is processed;
        # this launch is counted, so a count above one means it is not yet.
        pending = [req.inflight_steps > 1 for req in batch.reqs]

        # Accept-independent prep, hoisted above the blocking .cpu() below.
        req_ids = [req.rid for req in batch.reqs]
        # Only the last max_trie_depth tokens can match; the ids are
        # array.array, so list() the tails for list concat below.
        # multimodal cache padding contains identities, not vocabulary token IDs
        input_tails = [
            list(req.origin_input_ids_unpadded[-self.max_trie_depth :])
            for req in batch.reqs
        ]
        output_tails = [
            list(req.output_ids[-self.max_trie_depth :]) for req in batch.reqs
        ]
        base_lens = [
            len(req.origin_input_ids_unpadded) + len(req.output_ids)
            for req in batch.reqs
        ]

        if any(pending):
            prev_token_ids, prev_accept_lens = (
                batch.spec_info.accept_tokens,
                batch.spec_info.accept_lens,
            )
            if not prev_token_ids.is_cpu:
                prev_token_ids = prev_token_ids.cpu()
                prev_accept_lens = prev_accept_lens.cpu()
            # Worker-level staging: written here at draft prep, consumed by
            # _update_ngram_corpus after verify within the same forward call.
            self.prev_token_ids = prev_token_ids.tolist()
            self.prev_accept_lens = [
                n if p else 0 for n, p in zip(prev_accept_lens.tolist(), pending)
            ]
            assert bs == len(self.prev_accept_lens)
        else:
            # _update_ngram_corpus still reads the staging; fill it empty.
            self.prev_token_ids = []
            self.prev_accept_lens = [0] * bs

        self.ngram_corpus.synchronize()
        batch_tokens = []
        total_lens = []
        for i in range(bs):
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            check_token = self._efficient_concat_last_n(
                input_tails[i],
                output_tails[i] + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(check_token)
            total_lens.append(base_lens[i] + len(prev_tokens))
        req_drafts, mask = self.ngram_corpus.batch_get(
            req_ids, batch_tokens, total_lens
        )
        total_draft_token_num = len(req_drafts)

        # Check if speculative decoding is needed; here we always enforce it
        assert total_draft_token_num == bs * self.draft_token_num, (
            f"{total_draft_token_num=}, {bs=}, {self.draft_token_num=}"
        )
        return req_drafts, mask

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        # Decode-only: extend goes through the plain target forward, and an
        # IDLE batch must keep its forward_mode instead of being rewritten to
        # TARGET_VERIFY below (relevant once DP attention support lands).
        if not batch.forward_mode.is_decode():
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        bs = len(batch.reqs)

        retrieve_index = self.retrieve_indexes_batch[bs]
        retrieve_next_token = self.retrieve_next_token_batch[bs]
        retrieve_next_sibling = self.retrieve_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        tree_mask = self.tree_mask_batch[bs]
        draft_tokens = self.draft_tokens_batch[bs]

        # Pre-sync: only needs seq_lens_cpu, so build before the blocking
        # accept sync inside _prepare_draft_tokens.
        ones_masks = None
        if USE_FULL_MASK and not _is_cpu:
            ones_masks = [
                torch.ones(
                    (self.draft_token_num, batch.seq_lens_cpu[i]), device=self.device
                )
                for i in range(bs)
            ]

        # Try to use precomputed drafts from the previous precompute_draft_tokens call
        precomputed_result = self._try_use_precomputed_drafts(batch)
        if precomputed_result is not None:
            req_drafts, mask = precomputed_result
        else:
            req_drafts, mask = self._prepare_draft_tokens(batch)

        # Save for precompute_draft_tokens and _try_use_precomputed_drafts
        self._precomputed_draft_tokens_np = req_drafts.copy()
        self._precomputed_tree_mask_np = mask.copy()

        tree_mask.copy_(torch.from_numpy(mask), non_blocking=True)
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        # Staged for the grammar bitmask and the uncommitted output ids, derived
        # after the verify launch below.
        self.staged_tree_parts = (mask, req_drafts)

        # generate positions and some indices using tree_mask
        reconstruct_indices_from_tree_mask_func(
            tree_mask,
            batch.seq_lens,
            positions,  # mutable
            retrieve_index,  # mutable
            retrieve_next_token,  # mutable
            retrieve_next_sibling,  # mutable
            bs,
            self.draft_token_num,
        )

        # NOTE: QLEN_MASK is faster than FULL_MASK, but requires corresponding changes in flashinfer.
        # Testing shows about 8% performance improvement (the effect is roughly proportional to batch size).
        if USE_FULL_MASK and not _is_cpu:
            tree_mask = []
            mask = mask.reshape(bs, self.draft_token_num, self.draft_token_num)
            # TODO(siyuan): the for loop here leads to significant overhead in large batch size. Can be written into a kernel.
            for i in range(bs):
                req_mask = torch.cat(
                    (
                        ones_masks[i],
                        torch.from_numpy(mask[i]).to(
                            device=self.device, non_blocking=True
                        ),
                    ),
                    dim=1,
                ).to(torch.bool)
                tree_mask.append(req_mask.flatten())
            tree_mask = torch.cat(tree_mask, dim=0)

        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.input_ids = draft_tokens
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + self.draft_token_num,
            batch_size=bs,
            draft_token_num=self.draft_token_num,
            device=self.device,
        )

        prepare_mamba_track_for_verify(batch)

        batch.spec_info = NgramVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            draft_token_num=self.draft_token_num,
        )

    def insert_prompt_tails(self, batch: ScheduleBatch) -> None:
        """Seed the trie with each request's context once its prefill finishes.

        Also called by PD decode on a prebuilt batch, which never runs an extend.
        """
        batch_tokens = []
        for req in batch.reqs:
            # A middle chunk would re-insert the same tail on every chunk.
            if req is batch.chunked_req:
                continue
            # Unpadded: multimodal pad values are cache identities, not tokens.
            tail = list(req.output_ids[-NGRAM_EXTEND_PROMPT_WINDOW:])
            need = NGRAM_EXTEND_PROMPT_WINDOW - len(tail)
            if need > 0:
                tail = list(req.origin_input_ids_unpadded[-need:]) + tail
            if tail:
                batch_tokens.append(tail)
        if batch_tokens:
            self.ngram_corpus.batch_put(batch_tokens)

    def _update_ngram_corpus(self, batch: ScheduleBatch):
        # Prompt context is inserted by insert_prompt_tails.
        batch_tokens = []
        i, stride = 0, self.draft_token_num
        for req in batch.reqs:
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            put_ids = self._efficient_concat_last_n(
                list(req.origin_input_ids_unpadded[-self.max_trie_depth :]),
                list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(put_ids)
            i += 1
        self.ngram_corpus.batch_put(batch_tokens)

    def precompute_draft_tokens(self, batch: ScheduleBatch):
        """Precompute draft tokens for the next batch by enumerating all possible
        verify outcomes of the current batch.

        Timing context (overlap scheduling):
        - At precompute time: req.output_ids includes up to batch_{K-2}'s tokens
        - At next batch's _prepare_draft_tokens: req.output_ids includes batch_{K-1}'s
        - So we include prev_tokens (batch_{K-1}'s verified tokens) in the context.

        The approach (two-phase temporary batch_get):
        1. From the current batch's tree mask, extract all valid paths (root to each node)
        2. For each (request, path), construct the ngram check context:
           context = last_n(output_ids + prev_tokens + generated_path_draft_tokens)
           The root/echo node is part of path_cols for matching, but is not appended.
        3. Phase 1 root-candidate lookup enumerates possible bonus tokens.
           Tokens already covered by current tree children are skipped, because
           if target emits one of them the accepted path extends to that child.
        4. Phase 2 batch_get: append predicted bonus to each context and get actual draft
           tokens for batch N+1.
        5. Store results indexed by (req.rid, path_cols, predicted_bonus).
        6. At next _prepare_for_speculative_decoding, check if predicted_bonus matches
           the actual bonus token from verification.
        """
        if (
            not batch.forward_mode.is_decode()
            and not batch.forward_mode.is_target_verify()
        ) or batch.has_grammar:
            # spec v2 currently doesn't support grammar, so directly return.
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        bs = len(batch.reqs)
        d = self.draft_token_num

        cur_draft_tokens = self._precomputed_draft_tokens_np  # shape (bs * d,)
        cur_tree_mask = self._precomputed_tree_mask_np  # shape (bs * d * d,)

        if cur_draft_tokens is None or cur_tree_mask is None:
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        if not hasattr(self, "prev_token_ids") or self.prev_token_ids is None:
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        cur_draft_tokens_2d = cur_draft_tokens.reshape(bs, d)
        cur_tree_mask_3d = cur_tree_mask.reshape(bs, d, d)

        bonus_check_tokens = []
        bonus_total_lens = []
        path_metadata = []  # [(req.rid, path_cols_tuple, current_child_tokens), ...]
        stride = d
        for req_idx in range(bs):
            req = batch.reqs[req_idx]
            req_draft = cur_draft_tokens_2d[req_idx]  # shape (d,)
            req_mask = cur_tree_mask_3d[req_idx]  # shape (d, d)

            # batch_{K-1}'s verified tokens (will be added to output_ids by scheduler)
            if not batch.has_grammar:
                prev_tokens = self.prev_token_ids[
                    req_idx * stride : req_idx * stride + self.prev_accept_lens[req_idx]
                ]
            else:
                prev_tokens = []

            # Simulate the context before the current batch's verify result.
            base_output = list(req.output_ids[-self.max_trie_depth :]) + prev_tokens
            base_total_len = (
                len(req.origin_input_ids) + len(req.output_ids) + len(prev_tokens)
            )

            for node_j in range(d):
                # Skip invalid/padding nodes
                if req_mask[node_j, node_j] == 0:
                    continue

                # Extract the path: columns where mask[node_j][c] == 1
                path_cols = np.nonzero(req_mask[node_j])[0]
                if len(path_cols) == 0 or path_cols[0] != 0:
                    continue
                path_cols_tuple = tuple(path_cols.tolist())
                generated_path_cols = path_cols[path_cols != 0]
                path_draft_tokens = req_draft[generated_path_cols].tolist()

                check_token = self._efficient_concat_last_n(
                    list(req.origin_input_ids),
                    base_output + path_draft_tokens,
                    self.max_trie_depth,
                )
                bonus_check_tokens.append(check_token)
                bonus_total_lens.append(base_total_len + len(path_draft_tokens))
                path_metadata.append(
                    (
                        req.rid,
                        path_cols_tuple,
                        set(
                            self.ngram_corpus.direct_child_tokens(
                                req_draft, req_mask, node_j
                            )
                        ),
                    )
                )

        if not bonus_check_tokens:
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        self.ngram_corpus.synchronize()
        # Phase 1: predict next-token candidates via root children only.
        bonus_candidates_per_path = (
            self.ngram_corpus.batch_get_root_candidates_temporary(
                bonus_check_tokens,
                bonus_total_lens,
                self.precompute_bonus_topk + self.draft_token_num,
            )
        )

        # Phase 2: for each path, use residual root candidates as predicted bonuses,
        # append each to context, and batch_get the actual draft tokens.
        draft_check_tokens = []
        draft_total_lens = []
        # (req_id, path_cols, predicted_bonus) for each Phase 2 entry
        phase2_metadata = []
        precomputed_bonus_candidates = {}
        for idx, bonus_candidates in enumerate(bonus_candidates_per_path):
            req_id, path_cols_tuple, current_child_tokens = path_metadata[idx]
            path_key = (req_id, path_cols_tuple)
            path_bonus_candidates = []
            path_seen_bonus = set()
            num_residual_bonus = 0
            for predicted_bonus in bonus_candidates:
                if predicted_bonus in current_child_tokens:
                    continue
                if predicted_bonus in path_seen_bonus:
                    continue
                path_seen_bonus.add(predicted_bonus)
                path_bonus_candidates.append(predicted_bonus)
                check_token_with_bonus = (bonus_check_tokens[idx] + [predicted_bonus])[
                    -self.max_trie_depth :
                ]
                draft_check_tokens.append(check_token_with_bonus)
                draft_total_lens.append(bonus_total_lens[idx] + 1)
                phase2_metadata.append((req_id, path_cols_tuple, predicted_bonus))
                num_residual_bonus += 1
                if num_residual_bonus >= self.precompute_bonus_topk:
                    break
            if path_bonus_candidates:
                precomputed_bonus_candidates[path_key] = tuple(path_bonus_candidates)

        if not draft_check_tokens:
            self._precomputed_cache = None
            self._precomputed_bonus_candidates = None
            return

        all_drafts, all_masks = self.ngram_corpus.batch_get_temporary(
            draft_check_tokens, draft_total_lens
        )
        n_phase2 = len(draft_check_tokens)
        all_drafts_2d = all_drafts.reshape(n_phase2, d)
        all_masks_3d = all_masks.reshape(n_phase2, d, d)

        # Build the precomputed cache:
        # (req.rid, path_cols, predicted_bonus) -> (drafts, mask)
        precomputed = {}
        for p2_idx, (req_id, path_cols_tuple, predicted_bonus) in enumerate(
            phase2_metadata
        ):
            key = (req_id, path_cols_tuple, predicted_bonus)
            # If same (req, node, bonus) appears multiple times, keep the first
            if key not in precomputed:
                precomputed[key] = (
                    all_drafts_2d[p2_idx],
                    all_masks_3d[p2_idx],
                )

        self._precomputed_cache = precomputed
        self._precomputed_bonus_candidates = precomputed_bonus_candidates

        logger.info(
            f"Precomputed {len(precomputed)} draft combos from "
            f"{n_phase2} phase2 contexts (2-phase) for {bs} requests"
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
            # NGRAM watermark contexts use the full-mask layout.
            verify = self.model_runner.sampling_pipeline.bind_verify(
                batch, VerifyRows.tree(verify_input, full_mask=True)
            )
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )

            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            host_tree = None
            if verify.needs_host_tree:
                # From the host tree rather than the device output: no readback to
                # wait on, and deriving here keeps it under the verify forward.
                mask, req_drafts = self.staged_tree_parts
                retrieve_next_token_cpu, retrieve_next_sibling_cpu = _derive_tree_links(
                    mask, bs, self.draft_token_num
                )
                host_tree = HostVerifyTree.from_host(
                    retrieve_next_token_cpu,
                    retrieve_next_sibling_cpu,
                    torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                )
            logits, sampling_info = verify.adjust(
                logits_output,
                host_tree=host_tree,
                # Host corpus lookup, so NGRAM stays synchronous: nothing pending.
                barrier=None,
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

            # The KV mover expects drafts-only counts. NGRAM's
            # accept_lens includes the bonus token, matching scheduler output.
            num_correct_drafts_per_req = accept_lens - 1
            move_accept_tokens_to_target_kvcache(
                batch,
                accept_index,
                num_correct_drafts_per_req,
                self.token_to_kv_pool_allocator,
            )
            if on_publish is not None:
                on_publish(new_seq_lens)

            self._update_ngram_corpus(batch)
            # Precompute draft tokens for the NEXT batch while GPU is running verify
            self.precompute_draft_tokens(batch)
            # Erase match state of requests that left the decode batch.
            # req.finished() is unusable here: under overlap it flips at result
            # processing, one iteration after the request left the batch.
            # The last batch's entries persist while idle (bounded, small).
            cur_rids = {req.rid for req in batch.reqs}
            departed_rids = self._prev_decode_rids - cur_rids
            if departed_rids:
                self.ngram_corpus.erase_match_state(list(departed_rids))
            self._prev_decode_rids = cur_rids
            batch.forward_mode = ForwardMode.DECODE

        else:
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
            if batch.forward_mode.is_extend():
                self.insert_prompt_tails(batch)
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
            accept_index = torch.full(
                (bs, self.draft_token_num), -1, dtype=torch.int32, device=self.device
            )
            accept_index[:, 0] = torch.arange(
                0,
                bs * self.draft_token_num,
                self.draft_token_num,
                dtype=torch.int32,
                device=self.device,
            )

            if on_publish is not None:
                on_publish(new_seq_lens)

        # Construct the next draft input
        next_draft_input = NgramVerifyInput(
            draft_token_num=self.draft_token_num,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
            accept_index=accept_index,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            # Consumed by the non-overlap V2 scheduler branch to advance
            # batch.seq_lens after the isolation restore; overlap mode relays
            # it via on_publish instead.
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )
