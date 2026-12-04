# Copyright 2026 SGLang Team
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
"""Scheduler wiring for beam search (columnar member-row architecture).

A beam_width=k request runs as one leader Req plus k-1 bare member rows:
physical req_to_token rows tracked columnarly on the group, with no Req
object behind them. The member rows are appended to the decode batch's row
tensors just before allocation (batch_tail.append_beam_tail) and sliced
off the logits before sampling (tp_worker), so the reqs-aligned world never
sees them. Hooks: admission (validate_and_init), selection at the forward's
relay point, and lifecycle (member spawn at the leader's prefill relay,
finalize at group finish).

All rows decode in lockstep over [prompt_len, leader_allocated), but
share-on-fork lets several of them reference the same slot, so the group --
not the individual row -- owns that region: it is freed once, deduped, at
group finish.

Every tick splits in two, and the whole file follows the naming. select_* is
the launch half (tensor-side, no D2H) and must run before the next forward
resolves its inputs, so the relayed tokens and reparented KV are the selected
ones. commit_* is the deferred half (DAG build, finish/abort); under overlap it
lags one forward and discards overshoot steps. Sync callers run both within one
tick. Commits are tick-gated; BeamGroup.commit_pending documents why.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Sequence

import msgspec
import torch

from sglang.srt.beam_search.beam_group import BeamGroup, BeamGroupState
from sglang.srt.beam_search.fork import (
    MEMBER_LENGTH_MARGIN,
    StagedOrphans,
    alias_members_prompt_kv,
    collect_orphan_slots,
    free_member_rows,
    neutral_member_sampling_params,
    plan_state_forks,
    remap_kv_mapping,
    remap_paged_kv,
)
from sglang.srt.beam_search.joint_select import joint_select, select_final_topk
from sglang.srt.beam_search.recurrent import (
    PackedTokBeamReplay,
    plan_packed_beam_replay,
)
from sglang.srt.beam_search.trie_config import get_beam_trie_config
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_TOKEN,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.beam_search.batch_tail import BeamTail
    from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
    from sglang.srt.beam_search.selection_cuda_graph import TrieSelectionGraphCache
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

# FP32 scores plus int64 token ids: cap the merged candidate payload at 48 MiB.
_MAX_BATCHED_TOPK_CANDIDATES = 1 << 22


_StateFork = tuple[torch.Tensor, torch.Tensor]


def _streamed_topk_logprobs(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.layers.logsumexp import (
        FUSED_TOPK_MAX_K,
        row_logsumexp,
        row_logsumexp_topk,
    )

    if k <= FUSED_TOPK_MAX_K:
        row_max, log_sum, vals, tokens = row_logsumexp_topk(logits, k)
    else:
        row_max, log_sum = row_logsumexp(logits)
        vals, tokens = torch.topk(logits, k, dim=-1)
    return (vals.float() - row_max[:, None]) - log_sum[:, None], tokens


def _rows_topk_logprobs(
    pieces: Sequence[torch.Tensor], num_candidates: int, *, stream_normalizer: bool
):
    # One logsumexp per piece: it is not batch-invariant on CUDA, and folding
    # pieces shifts the leader's lse by an ulp, flipping near-equal beams.
    vals, toks = [], []
    for piece in pieces:
        if piece.shape[0] == 0:
            continue
        if stream_normalizer and piece.is_cuda:
            # Avoid a full-vocabulary fp32 temporary on wide fixed-length beams.
            v, t = _streamed_topk_logprobs(piece, num_candidates)
            vals.append(v)
        else:
            x = piece.float()
            lse = torch.logsumexp(x, dim=-1, keepdim=True)
            v, t = torch.topk(x, num_candidates, dim=-1)
            vals.append(v - lse)
        toks.append(t)
    return torch.cat(vals), torch.cat(toks)


class BeamCoordinator(msgspec.Struct, kw_only=True):
    model_config: ModelConfig
    spec_algorithm: SpeculativeAlgorithm
    dllm_enabled: bool
    max_req_len: int
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    tree_cache: BasePrefixCache
    future_map: FutureMap

    read_only_terminal_state: bool = False
    use_packed_beam_replay: bool = False
    trie_constraint: Optional[BeamTrieConstraint] = None
    # Live (non-retired) groups; the O(1) gate for the per-forward relay hook.
    _num_live_groups: int = 0
    _trie_selection_graph_cache: Optional[TrieSelectionGraphCache] = None

    def __post_init__(self) -> None:
        config = get_beam_trie_config(self.model_config)
        if config is not None:
            self.trie_constraint = BeamTrieConstraint.load(
                config, self.req_to_token_pool.device
            )
            if envs.SGLANG_ENABLE_BEAM_TRIE_SELECTION_GRAPH.get():
                from sglang.srt.beam_search.selection_cuda_graph import (
                    TrieSelectionGraphCache,
                )

                self._trie_selection_graph_cache = TrieSelectionGraphCache()

    def _storage(self):
        """Where member rows and their token ids are taken and given back."""
        return kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)

    @staticmethod
    def request_beam_width(recv_req) -> int:
        """beam_width of an incoming request (1 = not a beam request)."""
        return getattr(recv_req.sampling_params, "beam_width", None) or 1

    def _validate_paged_request(
        self, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        allocator = self.token_to_kv_pool_allocator
        if not isinstance(allocator.get_kvcache(), QSATokenToKVPool):
            return "Beam search currently requires --page-size 1 outside QSA."
        if (
            type(allocator) is not PagedTokenToKVPoolAllocator
            or allocator.storage is not None
            or allocator.state is None
            or not get_platform().is_cuda
            or not get_memory().disable_radix_cache
            or get_parallel().attn_cp_size > 1
            or get_parallel().dcp_enabled
            or get_schedule().launches_before_result
        ):
            return (
                "QSA beam search requires a static CUDA KV pool without context "
                "parallelism, --disable-radix-cache and --disable-overlap-schedule."
            )
        if recv_req.mm_inputs is not None or recv_req.input_embeds is not None:
            return "QSA beam search currently supports text-only requests."
        return None

    def validate_and_init(
        self, req: Req, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        """Validate a beam request and attach its group; returns an error or
        None. On success the leader's row params are neutralized."""
        user_params = req.sampling_params
        beam_width = user_params.beam_width

        if not self.spec_algorithm.is_none():
            return "Beam search is not supported with speculative decoding."
        if get_disagg().disaggregation_mode != "null":
            return "Beam search is not supported with PD disaggregation."
        allocator = self.token_to_kv_pool_allocator
        page_size = allocator.page_size
        paged = page_size > 1
        if paged and (error := self._validate_paged_request(recv_req)) is not None:
            return error
        if self.dllm_enabled:
            return "Beam search is not supported with diffusion LLM."
        if get_memory().enable_hisparse:
            return "Beam search is not supported with hisparse."
        if get_parallel().pp_size > 1:
            return "Beam search is not supported with pipeline parallelism."
        if is_dp_attention_enabled():
            # The cross-rank token sync reads batch_size() (== len(reqs)), which
            # excludes the member rows the forward actually runs.
            return "Beam search is not supported with dp attention."
        if get_memory().enable_hierarchical_cache:
            return "Beam search is not supported with hierarchical cache."
        if self.model_config.is_encoder_decoder:
            return "Beam search is not supported with encoder-decoder models."
        if self.tree_cache.supports_swa():
            return "Beam search requires --disable-hybrid-swa-memory for sliding-window models."
        state = self.token_to_kv_pool_allocator.state
        if state is not None and (
            not isinstance(self.req_to_token_pool, HybridReqToTokenPool)
            or state.own_state is not None
        ):
            return "Recurrent beam search requires a static, slot-backed state pool."
        conv_only = state is not None and state.pool.mamba_cache.temporal.numel() == 0
        if conv_only and (
            self.token_to_kv_pool_allocator.storage is not None
            or not get_memory().disable_radix_cache
            or state.short_conv_pool.enabled
            or state.ngram_pool.enabled
        ):
            return "Conv-only beam search requires a static pool without radix caching or sibling state pools."
        if state is None and self.tree_cache.supports_mamba():
            return "Beam search requires slot-backed state for recurrent models."

        if req.session_id is not None or recv_req.session_params is not None:
            return "Beam search is not supported for session requests."
        if req.lora_id is not None:
            return "Beam search is not supported with LoRA."
        if recv_req.return_logprob:
            return "Beam search does not support return_logprob."
        if recv_req.return_hidden_states:
            return "Beam search does not support return_hidden_states."
        if recv_req.return_sampling_mask or recv_req.return_routed_experts:
            return "Beam search does not support sampling-mask/routed-experts returns."
        if any(
            x is not None
            for x in (
                user_params.json_schema,
                user_params.regex,
                user_params.ebnf,
                user_params.structural_tag,
            )
        ):
            return "Beam search is not supported with constrained decoding."
        if user_params.stop_strs or user_params.stop_regex_strs:
            return "Beam search does not support stop strings/regex yet; use stop_token_ids."
        if user_params.min_new_tokens > 0:
            return "Beam search does not support min_new_tokens yet."
        if user_params.n > beam_width:
            return f"n ({user_params.n}) cannot exceed beam_width ({beam_width})."
        if (
            self.trie_constraint is None
            and 2 * beam_width > self.model_config.vocab_size
        ):
            return f"beam_width ({beam_width}) is too large for the vocabulary."
        if beam_width > self.req_to_token_pool.size:
            return (
                f"beam_width ({beam_width}) needs {beam_width} req-to-token slots "
                f"but the pool holds only {self.req_to_token_pool.size}. Reduce "
                f"beam_width or raise --max-running-requests."
            )

        # Effective generation budget: keep budget + member margin within the
        # scheduler's context clamp so member-side length can never truncate first.
        prompt_len = len(req.origin_input_ids)
        max_new_tokens = min(
            (
                user_params.max_new_tokens
                if user_params.max_new_tokens is not None
                else 1 << 30
            ),
            self.max_req_len - prompt_len - MEMBER_LENGTH_MARGIN,
        )
        if max_new_tokens < 1:
            return (
                f"Beam search needs at least 1 generated token within the "
                f"context budget (prompt_len={prompt_len}, max_req_len={self.max_req_len})."
            )
        stop_token_ids = self._collect_stop_token_ids(
            req, user_params, vocab_size=self.model_config.vocab_size
        )
        fixed_length = self.trie_constraint is not None or (
            state is not None and not conv_only and not stop_token_ids
        )
        read_only_terminal_state = (
            self.read_only_terminal_state
            and not paged
            and state is not None
            and not conv_only
            and not stop_token_ids
            and self.trie_constraint is None
        )
        packed_plan = None
        member_slots = 0
        required_slots = 0
        if state is not None:
            fresh_slots = state.fresh_request_slots(self.req_to_token_pool)
            if self.use_packed_beam_replay and read_only_terminal_state:
                packed_plan = plan_packed_beam_replay(
                    width=beam_width,
                    max_new_tokens=max_new_tokens,
                    state=state,
                    fresh_slots=fresh_slots,
                )
            if packed_plan is not None:
                member_slots = packed_plan.member_slots
            else:
                member_slots = (
                    0
                    if max_new_tokens <= 1
                    or (read_only_terminal_state and max_new_tokens == 2)
                    else (beam_width - 1)
                )
            required_slots = member_slots + fresh_slots
            if required_slots > state.slots.size:
                return (
                    f"beam_width ({beam_width}) needs {required_slots} recurrent state "
                    f"slots but the pool holds only {state.slots.size}. Increase "
                    "--max-mamba-cache-size or reduce beam_width."
                )
        # A short, fixed-length suffix is budgeted in full and can skip orphan compaction.
        defer_kv_reclaim = (
            1 < max_new_tokens <= 4
            and not paged
            and not stop_token_ids
            and (state is None or conv_only)
            and get_memory().disable_radix_cache
            and self.token_to_kv_pool_allocator.storage is None
        )
        if paged or fixed_length or conv_only or defer_kv_reclaim:
            if paged:
                required_kv_slots = ceil_align(
                    prompt_len, page_size
                ) + BeamGroup.paged_decode_budget(
                    prompt_len=prompt_len,
                    allocated_len=prompt_len,
                    max_new_tokens=max_new_tokens,
                    width=beam_width,
                    page_size=page_size,
                )
            else:
                required_kv_slots = prompt_len + beam_width * (max_new_tokens - 1)
            if required_kv_slots + self.token_to_kv_pool_allocator.page_size >= (
                self.token_to_kv_pool_allocator.size
            ):
                return (
                    f"beam_width ({beam_width}) with prompt length {prompt_len} and "
                    f"max_new_tokens {max_new_tokens} needs up to {required_kv_slots} "
                    f"KV slots, but the pool holds only "
                    f"{self.token_to_kv_pool_allocator.size}."
                )
        if self.trie_constraint is not None:
            config = self.trie_constraint.config
            if max_new_tokens != config.num_codebooks:
                return (
                    "Trie-conditioned beam output requires max_new_tokens == "
                    f"{config.num_codebooks}; got {max_new_tokens}."
                )
            expandable_capacity = min(self.trie_constraint.level_cardinalities[1:])
            if beam_width > expandable_capacity:
                return (
                    f"beam_width ({beam_width}) exceeds the trie frontier "
                    f"capacity ({expandable_capacity})."
                )
            if any(
                config.token_start <= token < config.token_end
                for token in stop_token_ids
            ):
                return (
                    "Trie-conditioned beam output does not support stop tokens "
                    "inside the configured SID codebooks."
                )
        group = BeamGroup(
            beam_width=beam_width,
            stop_token_ids=stop_token_ids,
            max_new_tokens=max_new_tokens,
            num_return=user_params.n,
            # Frontier state lives on device: selection consumes device top-2k
            # tensors in place; only k-sized results ever reach the host.
            device=self.req_to_token_pool.device,
            device_history=fixed_length,
            read_only_terminal_state=read_only_terminal_state,
            packed_replay_plan=packed_plan,
            defer_kv_reclaim=defer_kv_reclaim,
            page_size=page_size,
        )
        if self.trie_constraint is not None:
            group.trie_prefix_codes = torch.empty(
                (1, 0),
                dtype=torch.int64,
                device=self.req_to_token_pool.device,
            )
        group.leader = req
        group.prompt_len = prompt_len

        # Neutralize the leader's row params (raw log_softmax scoring, no
        # self-finish path); the user's semantics now live on the group.
        neutral = neutral_member_sampling_params(user_params)
        neutral.max_new_tokens = max_new_tokens + MEMBER_LENGTH_MARGIN
        neutral.no_stop_trim = user_params.no_stop_trim
        req.sampling_params = neutral
        req.beam_group = group
        if state is not None:
            req.kv.beam_mamba_slot_count = member_slots
        # The leader's decode suffix is a beam path, never a tree entry; this
        # also skips the prefill-time unfinished insert.
        req.skip_radix_cache_insert = True
        self._num_live_groups += 1
        return None

    def pending_member_rows(self, batch: ScheduleBatch) -> int:
        """Rows admitted-but-not-yet-spawned groups will claim; the admission
        gate subtracts this so it never over-commits the req slot pool."""
        return self.pending_member_rows_of(batch.reqs)

    def pending_member_rows_of(self, reqs: Sequence[Req]) -> int:
        """pending_member_rows over a request list, e.g. the prefill being built."""
        if self._num_live_groups == 0:
            return 0
        return sum(
            r.beam_group.beam_width - 1
            for r in reqs
            if r.beam_group is not None
            and r.beam_group.member_rows is None
            and not r.beam_group.retired
            and not r.finished()
        )

    @staticmethod
    def _collect_stop_token_ids(req: Req, user_params, *, vocab_size: int) -> List[int]:
        if user_params.ignore_eos:
            return []
        stop_ids = set(user_params.stop_token_ids or ())
        stop_ids |= set(req.eos_token_ids or ())
        tokenizer = req.tokenizer
        if tokenizer is not None:
            if getattr(tokenizer, "eos_token_id", None) is not None:
                stop_ids.add(tokenizer.eos_token_id)
            stop_ids |= set(getattr(tokenizer, "additional_stop_token_ids", None) or ())
        # Out-of-vocab ids never match; past int64 they would break BeamGroup's tensor.
        return sorted(t for t in stop_ids if 0 <= t < vocab_size)

    def maybe_select_and_relay(
        self, batch: ScheduleBatch, batch_result, chunked_req: Optional[Req] = None
    ) -> None:
        """Per-forward relay hook: overwrite beam rows' relayed tokens with
        joint-selected ones. O(1) when no beam group is live."""
        if self._num_live_groups == 0:
            return
        if not batch.spec_algorithm.is_none():
            return
        logits_output = batch_result.logits_output
        if logits_output is None or logits_output.next_token_logits is None:
            return
        if batch.forward_mode.is_decode():
            self.select_and_relay_decode(batch, logits_output)
        elif batch.forward_mode.is_extend():
            capture = logits_output.beam
            leader_pos = {
                row: pos
                for pos, row in enumerate(
                    capture.leader_rows if capture is not None else ()
                )
            }
            state_forks: list[_StateFork] = []
            for i, req in enumerate(batch.reqs):
                group = req.beam_group
                if (
                    group is None
                    or group.state != BeamGroupState.DECODING
                    or group.num_generated > 0
                    or req is chunked_req  # mid-chunk leader: no selection yet
                    or req.is_retracted
                    or req.finished()
                ):
                    continue
                assert i in leader_pos, (
                    "beam leader prefill logits were not captured pre-sample "
                    "(worker capture_pre_sample_logits wiring)"
                )
                state_fork = self.select_leader_prefill(
                    req, leader_pos[i], logits_output, tick=batch.forward_iter
                )
                if state_fork is not None:
                    state_forks.append(state_fork)
            self._copy_state_forks(state_forks)

    def select_leader_prefill(
        self,
        req: Req,
        pos: int,
        logits_output: LogitsProcessorOutput,
        tick: int = 0,
    ) -> Optional[_StateFork]:
        """Launch half of the leader's prefill tick: first selection, member-row
        spawn, and the relay overwrite (the sampled token is void)."""
        group: BeamGroup = req.beam_group
        top_logprobs, top_tokens = self.group_topk_logprobs(
            group,
            [logits_output.beam.leader_logits[pos : pos + 1]],
            self._capture_normalizers(
                logits_output.beam,
                leader_slice=slice(pos, pos + 1),
            ),
        )
        final = group.next_step_is_final()
        next_tokens, _ = self.select_group(group, top_logprobs, top_tokens, tick)
        if final:
            # Prefill-terminated (max_new_tokens == 1): no spawn, but the relay
            # slot still needs a token so an overshoot step has a valid input.
            rows = async_h2d(
                [req.kv.req_pool_idx],
                dtype=torch.int64,
                device=self.req_to_token_pool.device,
            )
            self._stash_next_tokens(rows, next_tokens[:1])
            return None
        state_fork = self._spawn_member_rows(group, req)
        req.output_ids.append(0)  # length placeholder; DAG owns history
        self._stash_next_tokens(group.all_rows, next_tokens)
        return state_fork

    def commit_prefill(self, req: Req, up_to_tick: Optional[int] = None) -> None:
        """Deferred half of the leader's prefill tick: fold the staged selection
        into the DAG (the designated D2H point) and apply finish/abort."""
        group: BeamGroup = req.beam_group
        if req.to_finish is not None:
            self._abort_group(group)
            return
        self._reclaim_orphans(group, up_to_tick)
        if group.commit_pending(up_to_tick):
            self._finish_group(group)

    def _spawn_member_rows(self, group: BeamGroup, leader: Req) -> Optional[_StateFork]:
        rows = self._storage().take_rows(group.beam_width - 1)
        assert rows is not None, (
            f"Beam member spawn needs {group.beam_width - 1} req-to-token slots "
            f"but only {self.req_to_token_pool.available_size()} are free; the "
            f"admission gate (get_num_allocatable_reqs) must reserve them."
        )
        device = self.req_to_token_pool.device
        member_rows_cpu = torch.tensor(
            rows, dtype=torch.int64, pin_memory=torch.device(device).type == "cuda"
        )
        member_rows = member_rows_cpu.to(device, non_blocking=True)
        alias_members_prompt_kv(
            self.req_to_token_pool.req_to_token,
            member_rows,
            leader.kv.req_pool_idx,
            group.prompt_len,
        )
        group.member_rows = member_rows
        group.member_rows_cpu = member_rows_cpu
        leader_row = async_h2d(
            [leader.kv.req_pool_idx], dtype=torch.int64, device=device
        )
        group.all_rows = torch.cat([leader_row, member_rows])
        if group.page_size > 1:
            self._qsa_pool().fork_beam_indexer_rows(
                src=leader_row.expand_as(member_rows),
                dst=member_rows,
                seq_len=group.prompt_len,
            )
        state = self.token_to_kv_pool_allocator.state
        if state is not None:
            pool = self.req_to_token_pool
            assert isinstance(pool, HybridReqToTokenPool)
            member_slots = leader.kv.beam_mamba_slots
            leader_slot = leader.kv.mamba_pool_idx
            assert leader_slot is not None
            mapping = pool.req_index_to_mamba_index_mapping
            if (plan := group.packed_replay_plan) is not None:
                assert member_slots is not None
                ckpt_members, ssm_arena, conv_arena = member_slots.split(
                    (plan.checkpoint_slots, plan.ssm_slots, plan.conv_slots)
                )
                checkpoints = leader_slot.view(1)
                if plan.checkpoint_slots:
                    checkpoints = torch.cat((checkpoints, ckpt_members))
                group.packed_tok_replay = PackedTokBeamReplay(
                    checkpoints,
                    ssm_arena,
                    plan.ssm_per_slot,
                    conv_arena,
                    plan.conv_per_slot,
                    group.beam_width,
                    plan.steps,
                )
                mapping[member_rows] = leader_slot.to(torch.int32)
                return None
            if group.terminal_state_is_read_only():
                mapping[member_rows] = leader_slot.to(torch.int32)
                return None
            assert member_slots is not None
            mapping[member_rows] = member_slots.to(torch.int32)
            return leader_slot.expand_as(member_slots), member_slots
        return None

    def select_and_relay_decode(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        """Launch half: joint-select every group in this decode batch on device,
        reparent KV, and overwrite the relayed next tokens."""
        tail = batch.beam_tail
        if tail is None:
            return
        capture = logits_output.beam
        batch_topk = self._uniform_decode_topk(tail, capture)
        state_forks: list[_StateFork] = []
        for gi, entry in enumerate(tail.entries):
            group = entry.group
            if group.retired or group.state != BeamGroupState.DECODING:
                continue
            selected = None
            if batch_topk is not None:
                leaders, members = batch_topk
                top_logprobs, top_tokens = (
                    torch.cat((leader[gi : gi + 1], member[entry.start : entry.end]))
                    for leader, member in zip(leaders, members, strict=True)
                )
            else:
                pieces = [
                    capture.leader_logits[gi : gi + 1],
                    capture.tail_logits[entry.start : entry.end],
                ]
                normalizers = self._capture_normalizers(
                    capture,
                    leader_slice=slice(gi, gi + 1),
                    tail_slice=slice(entry.start, entry.end),
                )
                if self._trie_selection_graph_cache is not None:
                    selected = self._trie_selection_graph_cache.select(
                        self, group, pieces, normalizers, batch.forward_iter
                    )
                if selected is None:
                    top_logprobs, top_tokens = self.group_topk_logprobs(
                        group, pieces, normalizers
                    )
            if selected is None:
                selected = self.select_group(
                    group, top_logprobs, top_tokens, batch.forward_iter
                )
            next_tokens, parent_idx = selected
            state_fork = self._apply_survivors(
                group, next_tokens, parent_idx, batch.forward_iter
            )
            if state_fork is not None:
                state_forks.append(state_fork)
        self._copy_state_forks(state_forks)

    def _uniform_decode_topk(
        self, tail: BeamTail, capture: BeamLogitsCapture
    ) -> Optional[
        tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    ]:
        if (
            self.trie_constraint is not None
            or len(tail.entries) < 2
            or not capture.tail_logits.is_cuda
        ):
            return None
        width = tail.entries[0].group.beam_width
        if width * (
            len(tail.entries) + capture.tail_logits.shape[0]
        ) > _MAX_BATCHED_TOPK_CANDIDATES or any(
            not entry.group.use_streamed_selection or entry.group.beam_width != width
            for entry in tail.entries
        ):
            return None
        candidates = max(
            self._dense_candidate_count(entry.group) for entry in tail.entries
        )
        return (
            _streamed_topk_logprobs(capture.leader_logits, candidates),
            _streamed_topk_logprobs(capture.tail_logits, candidates),
        )

    def commit_decode(self, reqs: List[Req], forward_iter: int) -> None:
        """Deferred half: fold staged selections into the DAG and apply
        finish/abort, on ``reqs``, the requests the step at ``forward_iter``
        commits on."""
        if self._num_live_groups == 0:
            return
        for req in reqs:
            group = req.beam_group
            if group is None:
                continue
            # Reclaim even if the DAG commit is discarded: the launch path
            # already mutated req_to_token, so the orphans are real either way.
            self._reclaim_orphans(group, forward_iter)
            if req.to_finish is not None:
                self._abort_group(group)
                continue
            if group.commit_pending(forward_iter):
                self._finish_group(group)

    def select_group(
        self,
        group: BeamGroup,
        top_logprobs: torch.Tensor,
        top_tokens: torch.Tensor,
        tick: int,
    ):
        k = group.beam_width
        if group.next_step_is_final():
            # parent_idx is None on a final step: every selection finishes, so
            # no row moves onto another's slots.
            fsel = select_final_topk(
                group.frontier_cum_logprobs,
                top_logprobs,
                top_tokens,
                group.num_return
                if group.use_streamed_selection and self.trie_constraint is None
                else k,
            )
            group.advance_final_frontier(fsel, tick)
            return fsel.tokens, None
        sel = joint_select(
            group.frontier_cum_logprobs,
            top_logprobs,
            top_tokens,
            group.stop_token_ids,
            k,
            num_output_candidates=k
            if group.use_streamed_selection
            else group.num_candidates,
        )
        group.advance_frontier(sel, tick)
        if self.trie_constraint is not None:
            group.trie_prefix_codes = self.trie_constraint.advance_prefixes(
                group.trie_prefix_codes,
                sel.parent_idx,
                sel.next_tokens,
                group.num_generated - 1,
            )
        return sel.next_tokens[:k], sel.parent_idx[:k]

    @staticmethod
    def _capture_normalizers(
        capture,
        *,
        leader_slice: slice,
        tail_slice: Optional[slice] = None,
    ):
        if capture.leader_normalizer is None:
            return None
        normalizers = [capture.leader_normalizer[leader_slice]]
        if tail_slice is not None:
            assert capture.tail_normalizer is not None
            normalizers.append(capture.tail_normalizer[tail_slice])
        return normalizers

    def group_topk_logprobs(
        self,
        group: BeamGroup,
        pieces: Sequence[torch.Tensor],
        normalizers=None,
    ):
        if self.trie_constraint is None:
            return _rows_topk_logprobs(
                pieces,
                self._dense_candidate_count(group),
                stream_normalizer=group.use_streamed_selection,
            )
        # Admission pins max_new_tokens to num_codebooks, and launch-complete
        # groups leave the batch, so selection depth is always a valid codebook.
        assert group.num_generated < self.trie_constraint.config.num_codebooks
        return self.trie_constraint.topk_logprobs(
            pieces,
            group.trie_prefix_codes,
            group.num_generated,
            group.beam_width,
            normalizers,
        )

    @staticmethod
    def _dense_candidate_count(group: BeamGroup) -> int:
        if not group.use_streamed_selection:
            return group.num_candidates
        # At termination no extra candidate is needed for the next frontier.
        return group.num_return if group.next_step_is_final() else group.beam_width

    def _apply_survivors(
        self,
        group: BeamGroup,
        next_tokens: torch.Tensor,
        parent_idx: Optional[torch.Tensor],
        tick: int,
    ) -> Optional[_StateFork]:
        rows = group.all_rows
        state_fork = None
        if parent_idx is not None:
            # Final steps skip this: their KV is never read again. Orphans are
            # staged, not freed here -- the set difference must not block launch.
            table = self.req_to_token_pool.req_to_token
            seq_len = group.leader.kv.kv_committed_len
            if group.page_size > 1:
                pool = self._qsa_pool()
                old_map, new_map = remap_paged_kv(
                    group=group,
                    req_to_token=table,
                    pool=pool,
                    parents=parent_idx,
                    seq_len=seq_len,
                )
                pool.fork_beam_indexer_rows(
                    src=rows[parent_idx], dst=rows, seq_len=seq_len
                )
            else:
                old_map, new_map = remap_kv_mapping(
                    table,
                    rows=rows,
                    parent_idx=parent_idx,
                    prefix_len=group.prompt_len,
                    seq_len=seq_len,
                )
            retained = group.retained_kv_columns
            if retained is None:
                group.pending_orphans.append(StagedOrphans(tick, old_map, new_map))
            else:
                assert len(retained) + 1 == old_map.shape[1]
                retained.append(old_map[:, -1])
            state = self.token_to_kv_pool_allocator.state
            if state is not None:
                pool = self.req_to_token_pool
                assert isinstance(pool, HybridReqToTokenPool)
                mapping = pool.req_index_to_mamba_index_mapping
                if group.packed_tok_replay is not None:
                    state_fork = group.packed_tok_replay.advance(group, parent_idx)
                else:
                    if group.terminal_state_is_read_only():
                        # The upcoming decode reads shared parents without updating them.
                        slots = mapping[rows[parent_idx]]
                    else:
                        slots, src, dst = plan_state_forks(
                            slots=mapping[rows], parents=parent_idx
                        )
                        state_fork = src, dst
                    # The leader's original slot remains its allocation for teardown;
                    # only the working row-to-slot bindings follow the new frontier.
                    mapping[rows] = slots
            # Length placeholder only; the DAG owns history and member rows
            # have no host state.
            group.leader.output_ids.append(0)
        self._stash_next_tokens(rows[: next_tokens.numel()], next_tokens)
        return state_fork

    def _qsa_pool(self) -> QSATokenToKVPool:
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        assert isinstance(pool, QSATokenToKVPool)
        return pool

    def _copy_state_forks(self, forks: list[_StateFork]) -> None:
        if not forks:
            return
        state = self.token_to_kv_pool_allocator.state
        assert state is not None
        # Distinct groups own disjoint slots, so one copy can precede the next forward.
        src, dst = zip(*forks, strict=True)
        state.pool.copy_beam_slots(
            src=src[0] if len(src) == 1 else torch.cat(src),
            dst=dst[0] if len(dst) == 1 else torch.cat(dst),
        )

    def _reclaim_orphans(
        self, group: BeamGroup, up_to_tick: Optional[int] = None
    ) -> None:
        # Callers must be past the tick's copy_done sync: collect_orphan_slots
        # synchronizes, which would stall the launch path.
        if not group.pending_orphans:
            return
        if up_to_tick is None:
            # Teardown drains every staged tick.
            staged, group.pending_orphans = group.pending_orphans, []
        else:
            staged = [e for e in group.pending_orphans if e.tick <= up_to_tick]
            group.pending_orphans = [
                e for e in group.pending_orphans if e.tick > up_to_tick
            ]
        if not staged:
            return
        # Plain free(), never a nested free_group: an inner begin/end pair
        # inside the decode path's group double-frees.
        storage = self._storage()
        for entry in staged:
            orphans = collect_orphan_slots(entry.old_mapping, entry.new_mapping)
            if orphans.numel():
                group.slots_freed += orphans.numel() * group.page_size
                storage.free_tokens(orphans)

    def _finish_group(self, group: BeamGroup) -> None:
        # The leader carries the best sequence's finish reason.
        group.final_results = group.finalize()
        top = group.final_results[0]
        leader = group.leader
        if top.matched_token is not None:
            leader.finish_outside_step(FINISH_MATCHED_TOKEN(matched=top.matched_token))
        else:
            leader.finish_outside_step(FINISH_LENGTH(length=group.num_committed))
        self._free_member_rows(group)
        self._retire_group(group)

    def _abort_group(self, group: BeamGroup) -> None:
        group.state = BeamGroupState.FINISHED
        group.final_results = []
        leader = group.leader
        # The group takes over the leader's requested finish as its reason.
        reason = leader.to_finish or FINISH_ABORT("Beam group aborted.")
        leader.clear_requested_finish()
        leader.finish_outside_step(reason)
        self._free_member_rows(group)
        self._retire_group(group)

    def retire_group(self, req: Req) -> None:
        """Leader ended outside the commit path -- retracted, or aborted while
        still queued. Member rows, if any, were released by the caller."""
        group = req.beam_group
        if group is None or group.retired:
            return
        group.state = BeamGroupState.FINISHED
        group.final_results = []
        self._retire_group(group)

    def _free_member_rows(self, group: BeamGroup) -> None:
        # Staged orphans are unreachable from every row, so the group-wide
        # dedup free below would miss them.
        self._reclaim_orphans(group)
        free_member_rows(group, self._storage())

    def _retire_group(self, group: BeamGroup) -> None:
        # Exactly once per group, so the O(1) live gate stays accurate.
        if not group.retired:
            # Staged orphans are referenced by no row, so the retract-abort
            # path's direct fork.free_member_rows cannot see them.
            self._reclaim_orphans(group)
            group.retired = True
            # Drops overshoot selections staged after the terminal commit.
            group.clear_staged()
            self._num_live_groups -= 1

    def _stash_next_tokens(self, rows: torch.Tensor, tokens: torch.Tensor) -> None:
        self.future_map.stash(rows, RelayPayload(bonus_tokens=tokens))
