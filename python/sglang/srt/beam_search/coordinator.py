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

The group owns the decode suffix. Ordinary groups reparent slots in
req_to_token and deduplicate them at release. Paged GR groups reserve the
suffix up front and track ancestry separately from the leader's prompt.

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
from sglang.srt.beam_search.catalog import DeviceItemCatalog, get_catalog
from sglang.srt.beam_search.fork import (
    MEMBER_LENGTH_MARGIN,
    StagedOrphans,
    alias_members_prompt_kv,
    collect_orphan_slots,
    free_member_rows,
    neutral_member_sampling_params,
    remap_kv_mapping,
)
from sglang.srt.beam_search.joint_select import (
    FinalSelect,
    joint_select,
    select_final_topk,
)
from sglang.srt.beam_search.paged_kv import GRPagedKVState
from sglang.srt.beam_search.trie_config import get_beam_trie_config
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logprob_processor import compute_row_log_normalizer
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_TOKEN,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
    get_schedule,
    get_serving,
)
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.beam_search.selection_cuda_graph import TrieSelectionGraphCache
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


def _rows_topk_logprobs(
    pieces: Sequence[torch.Tensor],
    num_candidates: int,
    *,
    use_row_logsumexp_kernel: bool = False,
    use_gr_logsumexp: bool = False,
):
    """Rank GR candidates in FP32 with PyTorch's reduction order. The fast
    vocabulary path for ordinary beams selects in the original logits dtype."""
    # One logsumexp per piece: it is not batch-invariant on CUDA, and folding
    # pieces shifts the leader's lse by an ulp, flipping near-equal beams.
    vals, toks = [], []
    for piece in pieces:
        if piece.shape[0] == 0:
            continue
        if use_row_logsumexp_kernel:
            # One program per row, so a row's normalizer does not depend on its piece.
            row_max, row_log_sum = compute_row_log_normalizer(piece)
            v, t = torch.topk(piece, num_candidates, dim=-1)
            vals.append((v.float() - row_max[:, None]) - row_log_sum[:, None])
        else:
            x = piece.float()
            # lse instead of a full [rows, vocab] log_softmax; topk order on raw
            # logits is identical under the monotone shift.
            if use_gr_logsumexp and x.is_cuda:
                from sglang.kernels.ops.sampling.beam_selection import beam_logsumexp

                lse = beam_logsumexp(x)
            else:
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

    trie_constraint: Optional[BeamTrieConstraint] = None
    gr_paged_enabled: bool = False
    _catalogs: dict[str, DeviceItemCatalog] = msgspec.field(default_factory=dict)
    # Live (non-retired) groups; the O(1) gate for the per-forward relay hook.
    _num_live_groups: int = 0
    _trie_selection_graph_cache: Optional[TrieSelectionGraphCache] = None
    # Read from SGLANG_USE_BEAM_FAST_VOCAB_SELECTION in __post_init__.
    _use_fast_vocab_selection: bool = False

    def __post_init__(self) -> None:
        self._use_fast_vocab_selection = envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.get()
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

    def _validate_beam_request(
        self, req: Req, recv_req, *, num_candidates: int, gr_paged: bool
    ) -> Optional[str]:
        user_params = req.sampling_params
        beam_width = user_params.beam_width
        if not self.spec_algorithm.is_none():
            return "Beam search is not supported with speculative decoding."
        if get_disagg().disaggregation_mode != "null":
            return "Beam search is not supported with PD disaggregation."
        if get_schedule().page_size > 1 and not gr_paged:
            return (
                "Beam search currently requires --page-size 1 unless GR uses gr_paged."
            )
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
        if self.tree_cache.supports_swa() or self.tree_cache.supports_mamba():
            return "Beam search is not supported with SWA/mamba hybrid caches."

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
            and num_candidates > self.model_config.vocab_size
        ):
            return f"beam_width ({beam_width}) is too large for the vocabulary."
        if beam_width > self.req_to_token_pool.size:
            return (
                f"beam_width ({beam_width}) needs {beam_width} req-to-token slots "
                f"but the pool holds only {self.req_to_token_pool.size}. Reduce "
                f"beam_width or raise --max-running-requests."
            )
        return None

    def _init_gr_paged_kv(
        self, *, prompt_len: int, beam_width: int, max_new_tokens: int
    ) -> GRPagedKVState:
        schedule = get_schedule()
        page_size = schedule.page_size
        state = GRPagedKVState(
            context_len=prompt_len,
            beam_width=beam_width,
            output_len=max_new_tokens,
            page_size=page_size,
        )
        context_slots = (prompt_len + page_size - 1) // page_size * page_size
        capacity = self.token_to_kv_pool_allocator.size // page_size * page_size
        required = context_slots + state.arena_slots
        if required > capacity:
            raise ValueError(
                f"GR paged beam request needs {required} KV slots "
                f"(context {context_slots}, beam arena {state.arena_slots}) "
                f"but the pool holds {capacity}."
            )
        if prompt_len > schedule.max_prefill_tokens:
            raise ValueError(
                "GR paged attention requires the full prompt to fit --max-prefill-tokens."
            )
        return state

    def validate_and_init(self, req: Req, recv_req) -> Optional[str]:
        """Validate a beam request and attach its group; returns an error or
        None. On success the leader's row params are neutralized."""
        user_params = req.sampling_params
        beam_width = user_params.beam_width
        serving = get_serving()
        enable_gr = serving.enable_gr
        gr_paged = enable_gr and self.gr_paged_enabled
        if enable_gr:
            # Also enforce policy for requests delivered directly to the scheduler.
            try:
                user_params.apply_gr_policy()
            except ValueError as exc:
                return str(exc)
        # Fixed-length GR never needs replacements for stopped candidates.
        num_candidates = beam_width if enable_gr else 2 * beam_width
        if self.trie_constraint is not None and user_params.gr_catalog is not None:
            return "gr_catalog cannot be combined with a model-native trie."

        error = self._validate_beam_request(
            req, recv_req, num_candidates=num_candidates, gr_paged=gr_paged
        )
        if error is not None:
            return error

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

        catalog = None
        if user_params.gr_catalog is not None:
            if not enable_gr:
                return "gr_catalog requires --enable-gr."
            try:
                user_params.verify(self.model_config.vocab_size)
                catalog = get_catalog(
                    serving.gr_catalog_manifest,
                    user_params.gr_catalog,
                    self.model_config.vocab_size,
                )
                catalog.validate_budget(user_params.max_new_tokens)
            except ValueError as exc:
                return str(exc)
            # SID's continuous executor reduces initial width to root fanout;
            # without a width policy, subsequent steps retain that active width.
            beam_width = min(beam_width, catalog.root_width)
            num_candidates = beam_width

        paged_state = None
        if gr_paged:
            try:
                paged_state = self._init_gr_paged_kv(
                    prompt_len=prompt_len,
                    beam_width=beam_width,
                    max_new_tokens=max_new_tokens,
                )
            except ValueError as exc:
                return str(exc)

        stop_token_ids = self._collect_stop_token_ids(
            req, user_params, vocab_size=self.model_config.vocab_size
        )
        if self.trie_constraint is not None:
            config = self.trie_constraint.config
            if max_new_tokens != config.num_codebooks:
                return (
                    "Trie-conditioned beam output requires max_new_tokens == "
                    f"{config.num_codebooks}; got {max_new_tokens}."
                )
            # Trie groups always decode max_new_tokens steps, so this bound is exact.
            required_kv_slots = (
                prompt_len
                + beam_width * max(max_new_tokens - 1, 0)
                + self.token_to_kv_pool_allocator.page_size
            )
            if (
                paged_state is None
                and required_kv_slots >= self.token_to_kv_pool_allocator.size
            ):
                return (
                    f"beam_width ({beam_width}) with prompt length {prompt_len} and "
                    f"max_new_tokens {max_new_tokens} needs up to {required_kv_slots} "
                    f"KV slots, but the pool holds only "
                    f"{self.token_to_kv_pool_allocator.size}."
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
            # Fixed-length GR returns the cumulative SID log-probability.
            length_penalty=0.0 if enable_gr else 1.0,
            stop_token_ids=stop_token_ids,
            max_new_tokens=max_new_tokens,
            num_return=user_params.n,
            num_candidates=num_candidates,
            device=self.req_to_token_pool.device,
            device_history=self.trie_constraint is not None or gr_paged,
        )
        if self.trie_constraint is not None:
            group.trie_prefix_codes = torch.empty(
                (1, 0),
                dtype=torch.int64,
                device=self.req_to_token_pool.device,
            )
        group.leader = req
        group.prompt_len = prompt_len
        group.gr_enabled = enable_gr
        group.gr_paged_kv = paged_state
        if catalog is not None:
            name = user_params.gr_catalog
            if name not in self._catalogs:
                self._catalogs[name] = DeviceItemCatalog(
                    catalog, self.req_to_token_pool.device
                )
            group.catalog = self._catalogs[name]
            group.catalog_id = name
            group.catalog_nodes = group.catalog.initial_nodes()

        # Neutralize the leader's row params (raw log_softmax scoring, no
        # self-finish path); the user's semantics now live on the group.
        neutral = neutral_member_sampling_params(user_params)
        neutral.max_new_tokens = max_new_tokens + MEMBER_LENGTH_MARGIN
        neutral.no_stop_trim = user_params.no_stop_trim
        req.sampling_params = neutral
        req.beam_group = group
        # Only paged GR keeps Req.kv prompt-only. Preserve the request's
        # prefix-cache policy there, including exclusions for embed overrides.
        if not gr_paged:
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
        if not getattr(user_params, "stop_token_ids_only", False):
            stop_ids |= set(req.eos_token_ids or ())
            tokenizer = req.tokenizer
            if tokenizer is not None:
                if getattr(tokenizer, "eos_token_id", None) is not None:
                    stop_ids.add(tokenizer.eos_token_id)
                stop_ids |= set(
                    getattr(tokenizer, "additional_stop_token_ids", None) or ()
                )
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
                self.select_leader_prefill(
                    req, leader_pos[i], logits_output, tick=batch.forward_iter
                )

    def select_leader_prefill(
        self,
        req: Req,
        pos: int,
        logits_output: LogitsProcessorOutput,
        tick: int = 0,
    ) -> None:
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
        next_tokens, _ = self.select_group(
            group, top_logprobs, top_tokens, tick, preserve_prefill_order=True
        )
        if final:
            # Prefill-terminated (max_new_tokens == 1): no spawn, but the relay
            # slot still needs a token so an overshoot step has a valid input.
            rows = async_h2d(
                [req.kv.req_pool_idx],
                dtype=torch.int64,
                device=self.req_to_token_pool.device,
            )
            self._stash_next_tokens(rows, next_tokens[:1])
        else:
            self._spawn_member_rows(group, req)
            req.output_ids.append(0)  # length placeholder; DAG owns history
            self._stash_next_tokens(group.all_rows, next_tokens)
        if group.gr_paged_kv is not None:
            group.gr_paged_kv.record_selection_ready()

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

    def _spawn_member_rows(self, group: BeamGroup, leader: Req) -> None:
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

    def select_and_relay_decode(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        """Launch half: joint-select every group in this decode batch on device,
        reparent KV, and overwrite the relayed next tokens."""
        tail = batch.beam_tail
        if tail is None:
            return
        capture = logits_output.beam
        for gi, entry in enumerate(tail.entries):
            group = entry.group
            if group.retired or group.state != BeamGroupState.DECODING:
                continue
            pieces = [
                capture.leader_logits[gi : gi + 1],
                capture.tail_logits[entry.start : entry.end],
            ]
            normalizers = self._capture_normalizers(
                capture,
                leader_slice=slice(gi, gi + 1),
                tail_slice=slice(entry.start, entry.end),
            )
            selected = None
            if self._trie_selection_graph_cache is not None:
                selected = self._trie_selection_graph_cache.select(
                    self, group, pieces, normalizers, batch.forward_iter
                )
            if selected is None:
                top_logprobs, top_tokens = self.group_topk_logprobs(
                    group, pieces, normalizers
                )
                selected = self.select_group(
                    group, top_logprobs, top_tokens, batch.forward_iter
                )
            next_tokens, parent_idx = selected
            self._apply_survivors(group, next_tokens, parent_idx, batch.forward_iter)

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
        *,
        preserve_prefill_order: bool = False,
    ):
        k = group.beam_width
        preserve_prefill_order = (
            preserve_prefill_order
            and group.num_candidates == k
            and group.stop_token_ids.numel() == 0
        )
        if group.next_step_is_final():
            # parent_idx is None on a final step: every selection finishes, so
            # no row moves onto another's slots.
            fsel = select_final_topk(
                group.frontier_cum_logprobs,
                top_logprobs,
                top_tokens,
                k,
                preserve_prefill_order=preserve_prefill_order,
            )
            group.advance_final_frontier(fsel, tick)
            return fsel.tokens, None
        sel = joint_select(
            group.frontier_cum_logprobs,
            top_logprobs,
            top_tokens,
            group.stop_token_ids,
            k,
            preserve_prefill_order=preserve_prefill_order,
            num_output_candidates=(
                k if self.trie_constraint is not None else group.num_candidates
            ),
        )
        if group.catalog is not None:
            group.catalog_nodes = group.catalog.advance(
                group.catalog_nodes, sel.parent_idx[:k], sel.next_tokens[:k]
            )
        group.advance_frontier(sel, tick)
        if (
            group.catalog is not None
            and group.gr_paged_kv is not None
            and not preserve_prefill_order
            and group.next_step_is_final()
            and group.max_new_tokens == group.catalog.catalog.depth
            and get_parallel().tp_size == 1
            and self._try_finish_catalog(group, tick)
        ):
            # FutureMap still consumes one token per beam on the current tick.
            return sel.next_tokens[:k], None
        if self.trie_constraint is not None:
            group.trie_prefix_codes = self.trie_constraint.advance_prefixes(
                group.trie_prefix_codes,
                sel.parent_idx,
                sel.next_tokens,
                group.num_generated - 1,
            )
        return sel.next_tokens[:k], sel.parent_idx[:k]

    def _try_finish_catalog(self, group: BeamGroup, tick: int) -> bool:
        n = min(group.num_return, group.beam_width)
        catalog = group.catalog
        nodes = group.catalog_nodes[:n]
        starts = catalog.offsets[nodes]
        forced = catalog.offsets[nodes + 1] == starts + 1
        scores = group.frontier_cum_logprobs[: n + 1]
        # A sole legal child adds zero log probability. Preserve topk's tie order
        # by falling back on any tie inside or at the edge of the returned set.
        can_finish = forced.all() & (scores[:-1] > scores[1:]).all()
        if nodes.is_cuda and group.device_history:
            group.stage_catalog_finish(
                tick,
                can_finish,
                FinalSelect(
                    tokens=catalog.tokens[starts.clamp_max(catalog.tokens.numel() - 1)],
                    parent_idx=torch.arange(n, device=nodes.device),
                    cum_logprobs=scores[:n],
                ),
            )
            return False
        if not bool(can_finish):
            return False
        group.advance_final_frontier(
            FinalSelect(
                tokens=catalog.tokens[starts],
                parent_idx=torch.arange(n, device=nodes.device),
                cum_logprobs=scores[:n],
            ),
            tick,
        )
        return True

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
        if group.catalog is not None:
            if (
                group.gr_paged_kv is not None
                and group.num_generated
                and pieces[0].is_cuda
                and torch.version.hip is None
            ):
                from sglang.kernels.ops.sampling.beam_selection import (
                    catalog_topk_logprobs,
                )

                return catalog_topk_logprobs(
                    pieces,
                    group.catalog_nodes,
                    group.catalog.offsets,
                    group.catalog.tokens,
                    group.catalog.max_children,
                    group.num_candidates,
                )
            logits = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
            return group.catalog.topk(
                logits,
                group.catalog_nodes,
                group.num_candidates,
                prefill=group.num_generated == 0,
            )
        if self.trie_constraint is None:
            return _rows_topk_logprobs(
                pieces,
                group.num_candidates,
                use_row_logsumexp_kernel=self._use_fast_vocab_selection
                and not group.gr_enabled,
                use_gr_logsumexp=group.gr_enabled,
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

    def _apply_survivors(
        self,
        group: BeamGroup,
        next_tokens: torch.Tensor,
        parent_idx: Optional[torch.Tensor],
        tick: int,
    ) -> None:
        rows = group.all_rows
        if parent_idx is not None:
            # Final steps skip this: their KV is never read again. Orphans are
            # staged, not freed here -- the set difference must not block launch.
            if group.gr_paged_kv is not None:
                group.gr_paged_kv.advance(parent_idx)
            else:
                old_map, new_map = remap_kv_mapping(
                    self.req_to_token_pool.req_to_token,
                    rows=rows,
                    parent_idx=parent_idx,
                    prefix_len=group.prompt_len,
                    # Ordinary beams keep their history in the request map.
                    seq_len=group.leader.kv.kv_committed_len,
                )
                group.pending_orphans.append(StagedOrphans(tick, old_map, new_map))
            # Length placeholder only; the DAG owns history and member rows
            # have no host state.
            if group._catalog_finish is None:
                group.leader.output_ids.append(0)
        self._stash_next_tokens(rows, next_tokens)
        if group.gr_paged_kv is not None:
            group.gr_paged_kv.record_selection_ready()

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
                group.slots_freed += orphans.numel()
                storage.free_tokens(orphans)

    def _finish_group(self, group: BeamGroup) -> None:
        leader = group.leader
        if group.catalog is not None and leader.to_finish is not None:
            self._abort_group(group)
            return
        # Catalog results need the sequence path to attach per-item metadata.
        if group.device_history and group.catalog is None:
            group.final_results = group.finalize_packed(
                ranked=(
                    self.trie_constraint is not None
                    and group.gr_paged_kv is not None
                    and group.num_committed > 1
                    and group.num_committed == group.max_new_tokens
                ),
            )
            leader.finish_outside_step(FINISH_LENGTH(length=group.num_committed))
        else:
            group.final_results = group.finalize()
            top = group.final_results[0]
            if top.matched_token is not None:
                leader.finish_outside_step(
                    FINISH_MATCHED_TOKEN(matched=top.matched_token)
                )
            else:
                leader.finish_outside_step(FINISH_LENGTH(length=group.num_committed))
        self._free_member_rows(group)
        self._retire_group(group)

    def _abort_group(self, group: BeamGroup) -> None:
        group.state = BeamGroupState.FINISHED
        group.final_results = None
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
        group.final_results = None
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
            state = group.gr_paged_kv
            if state is not None and not state.released:
                state.release(self._storage().free_tokens)
            group.retired = True
            # Drops overshoot selections staged after the terminal commit.
            group.clear_staged()
            self._num_live_groups -= 1

    def _stash_next_tokens(self, rows: torch.Tensor, tokens: torch.Tensor) -> None:
        self.future_map.stash(rows, RelayPayload(bonus_tokens=tokens))
