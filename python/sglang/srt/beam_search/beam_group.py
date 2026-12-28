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
"""Per-request beam search state: frontier, completed pool, lifecycle.

BeamGroup holds search state and consumes joint_select results. Members are
not requests: the group tracks them columnarly as req_to_token rows
(member_rows) that decode in lockstep with the leader row.

advance_*_frontier / commit_pending are this class's halves of the overlap
split documented in coordinator.py.
"""

from __future__ import annotations

import enum
import weakref
from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import msgspec
import numpy as np
import torch

from sglang.srt.beam_search.fork import StagedOrphans
from sglang.srt.beam_search.history import BeamNode, materialize_tokens
from sglang.srt.beam_search.joint_select import FinalSelect, SelectResult
from sglang.srt.beam_search.types import (
    PACKED_SCORE_DTYPE,
    PACKED_TOKEN_DTYPE,
    PackedBeamOutput,
)
from sglang.srt.utils.device import async_d2h

if TYPE_CHECKING:
    from sglang.srt.beam_search.catalog import DeviceItemCatalog
    from sglang.srt.beam_search.paged_kv import GRPagedKVState
    from sglang.srt.managers.req import Req


class BeamGroupState(enum.Enum):
    DECODING = enum.auto()
    FINISHED = enum.auto()


class CompletedBeam(msgspec.Struct):
    """A finished candidate: leaf node + score inputs + finish reason."""

    leaf: Optional[BeamNode]
    cum_logprob: float
    num_tokens: int
    matched_token: Optional[int]  # stop token that ended it; None = length / cutoff


class BeamResult(msgspec.Struct):
    """One output sequence of a finished group."""

    tokens: List[int]
    cum_logprob: float
    beam_score: float
    matched_token: Optional[int]


class BeamGroup:
    """State machine: one prefill selection, then decode selections, then
    finalize. The frontier starts as one pseudo-row (the prompt, cum_logprob 0)."""

    def __init__(
        self,
        *,
        beam_width: int,
        length_penalty: float = 1.0,
        stop_token_ids: Sequence[int] = (),
        max_new_tokens: int,
        num_return: Optional[int] = None,
        num_candidates: Optional[int] = None,
        device: torch.device | str = "cpu",
        device_history: bool = False,
    ):
        self.beam_width = beam_width
        self.num_candidates = (
            num_candidates if num_candidates is not None else 2 * beam_width
        )
        if self.num_candidates < beam_width:
            raise ValueError("num_candidates must be at least beam_width.")
        self.length_penalty = length_penalty
        self.max_new_tokens = max_new_tokens
        self.num_return = num_return if num_return is not None else beam_width
        self.stop_token_ids = torch.tensor(
            sorted(stop_token_ids), dtype=torch.int64, device=device
        )

        self.frontier_cum_logprobs = torch.zeros(1, dtype=torch.float32, device=device)
        self.trie_prefix_codes: Optional[torch.Tensor] = None
        self.leaves: List[Optional[BeamNode]] = [None]  # parents of the next tokens
        # num_generated is the launch half's count, num_committed the deferred
        # half's (the true length); generated may lead by one under overlap.
        self.num_generated = 0
        self.num_committed = 0
        self.completed: List[CompletedBeam] = []
        self.final_results: Optional[Union[List[BeamResult], PackedBeamOutput]] = None
        self.state = BeamGroupState.DECODING
        self.device_history = device_history
        self._device_tokens: List[torch.Tensor] = []
        self._device_parents: List[torch.Tensor] = []
        self._device_final_tokens: Optional[torch.Tensor] = None
        self._device_final_cum_logprobs: Optional[torch.Tensor] = None
        # Pending selections and their optional score checks, in commit order.
        self._pending_steps: List[tuple] = []
        self._catalog_finish = None
        # Set once by the coordinator when the group leaves the live set
        # (finish / abort / dead-leader); guards double bookkeeping.
        self.retired = False

        # Scheduler wiring, filled in from outside the search core. Members have
        # no Req, so their seq len and KV lengths are implied by the leader's.
        self._leader: Optional[weakref.ref] = None
        self.gr_enabled = False
        # Optional request-owned compact beam arena. Context stays on Req.kv.
        self.gr_paged_kv: Optional[GRPagedKVState] = None
        # Immutable catalog storage is shared by groups; frontier nodes belong
        # to this group and advance in the launch half alongside the KV map.
        self.catalog: Optional[DeviceItemCatalog] = None
        self.catalog_id: Optional[str] = None
        self.catalog_nodes: Optional[torch.Tensor] = None
        # Device [k-1] member row indices, and the same rows on host (for
        # row-slot free). None until the post-prefill spawn / after free.
        self.member_rows: Optional[torch.Tensor] = None
        self.member_rows_cpu: Optional[torch.Tensor] = None
        # Device [k]: leader row first, then member_rows (frontier-row order).
        self.all_rows: Optional[torch.Tensor] = None
        # Staged by the launch half; the deferred half frees them, gated on the
        # tick whose copy_done sync already happened.
        self.pending_orphans: List[StagedOrphans] = []
        # Running total the GC has returned, so held KV is a host-side
        # arithmetic (allocated - freed) rather than a tensor read.
        self.slots_freed = 0

    @property
    def leader(self) -> Optional[Req]:
        """Held weakly: the Req owns its group, and a strong back-reference would
        make finished requests cyclic garbage."""
        return None if self._leader is None else self._leader()

    @leader.setter
    def leader(self, req: Optional[Req]) -> None:
        self._leader = None if req is None else weakref.ref(req)

    @property
    def num_member_rows(self) -> int:
        return 0 if self.member_rows is None else self.member_rows.shape[0]

    def extra_uncached_tokens(self) -> int:
        """Uncached KV the group holds beyond the leader's own window, which the
        generic per-req sum already counts."""
        if self.gr_paged_kv is not None:
            return self.gr_paged_kv.reserved_slots
        if self.all_rows is None:
            return 0
        end = self.leader.kv.kv_allocated_len
        start = self.prompt_len
        # Host-side arithmetic, not distinct slots off req_to_token: that would
        # read the launch half's staged tensors, unsafe on the checker's stream.
        held = self.beam_width * (end - start) - self.slots_freed
        return held - (end - start)

    def decode_slot_budget(self) -> Optional[int]:
        """Unallocated decode slots for fixed-length groups, or None for an estimate."""
        if self.retired:
            return None
        if self.gr_paged_kv is not None:
            state = self.gr_paged_kv
            return 0 if state.has_reservation else state.arena_slots
        if not self.device_history or self.trie_prefix_codes is None:
            return None
        generated_floor = max(self.num_committed, 1)
        remaining_steps = max(self.max_new_tokens - generated_floor, 0)
        return self.beam_width * remaining_steps

    def next_step_is_final(self) -> bool:
        """The upcoming selection hits max_new_tokens (decided host-side)."""
        return self.num_generated + 1 >= self.max_new_tokens

    def launch_complete(self) -> bool:
        """Whether the launch half has already staged the terminal selection."""
        if self._catalog_finish is not None:
            self._resolve_catalog_finish()
        return self.num_generated >= self.max_new_tokens

    def stage_catalog_finish(self, tick: int, forced: torch.Tensor, sel: FinalSelect):
        # Prepare the optional final token on the selection stream. Wait only
        # when filtering the next batch or committing this tick.
        flag = async_d2h(forced)
        output = self._stage_catalog_output(sel)
        ready = torch.cuda.current_stream(forced.device).record_event()
        self._catalog_finish = (tick, flag, ready, sel, output)

    def _resolve_catalog_finish(self):
        tick, flag, ready, sel, output = self._catalog_finish
        self._catalog_finish = None
        ready.synchronize()
        if bool(flag):
            # The preceding selection already checks every score in this prefix.
            self.num_generated += 1
            self._pending_steps.append((tick, sel, None, None, output))
        elif self.leader is not None:
            self.leader.output_ids.append(0)

    def advance_frontier(self, sel: SelectResult, tick: int = 0) -> None:
        """Launch half of one selection step: evolve the frontier tensor and
        stage the result for commit, stamped with its forward tick."""
        assert self.state == BeamGroupState.DECODING
        self.frontier_cum_logprobs = sel.new_cum_logprobs
        self.num_generated += 1
        self._stage_selection(tick, sel)

    def advance_final_frontier(self, sel: FinalSelect, tick: int = 0) -> None:
        """Launch half of a length-terminated step: stage only (the final step
        needs no next frontier)."""
        assert self.state == BeamGroupState.DECODING
        self.num_generated += 1
        self._stage_selection(tick, sel)

    def _stage_selection(self, tick: int, sel: SelectResult | FinalSelect) -> None:
        finite = ready = output = None
        if self.catalog is not None:
            scores = (
                sel.cum_logprobs
                if isinstance(sel, FinalSelect)
                else sel.new_cum_logprobs
            )
            finite = torch.isfinite(scores).all()
            if scores.is_cuda:
                # Queue the check before a later batch can occupy the forward stream.
                finite = async_d2h(finite)
                if (
                    self.device_history
                    and isinstance(sel, FinalSelect)
                    and self.num_generated == self.max_new_tokens
                ):
                    output = self._stage_catalog_output(sel)
                ready = torch.cuda.current_stream(scores.device).record_event()
        self._pending_steps.append((tick, sel, finite, ready, output))

    def _stage_catalog_output(self, sel: FinalSelect):
        # A preceding selection can still be pending, including a forced
        # terminal token's parent on the same tick.
        history = list(zip(self._device_tokens, self._device_parents))
        for _, step, *_ in self._pending_steps:
            history.append((step.next_tokens, step.parent_idx))
        n = self.num_return
        path = [sel.tokens[:n]]
        indices = sel.parent_idx[:n]
        for i in reversed(range(len(history))):
            tokens, parents = history[i]
            path.append(tokens[indices])
            if i:
                indices = parents[indices]
        tokens = torch.stack(path[::-1], dim=1)
        return async_d2h(tokens), async_d2h(sel.cum_logprobs[:n])

    def last_staged_selection(self):
        """The most recently staged selection (SelectResult or FinalSelect)."""
        return self._pending_steps[-1][1]

    def clear_staged(self) -> None:
        """Drop every staged selection without committing it."""
        self._catalog_finish = None
        self._pending_steps.clear()

    def commit_pending(self, up_to_tick: Optional[int] = None) -> bool:
        """Deferred half: consume staged selections into the DAG (the D2H sync
        point). Returns True when this commit finishes the group."""
        if self.state == BeamGroupState.FINISHED:
            self.clear_staged()
            return False
        if self._catalog_finish is not None and (
            up_to_tick is None or self._catalog_finish[0] <= up_to_tick
        ):
            self._resolve_catalog_finish()
        while self._pending_steps:
            tick, sel, finite, ready, output = self._pending_steps[0]
            # Tick gate: copy_done covers only kernels enqueued up to that
            # forward, so a later-staged step may not be readable yet.
            if up_to_tick is not None and tick > up_to_tick:
                break
            self._pending_steps.pop(0)
            if ready is not None:
                ready.synchronize()
            if finite is not None and not bool(finite):
                from sglang.srt.managers.req_types import FINISH_ABORT

                self.leader.request_finish(
                    FINISH_ABORT("Catalog selection produced non-finite scores.")
                )
                self.clear_staged()
                return True
            finished = (
                self._commit_final(sel, output)
                if isinstance(sel, FinalSelect)
                else self._commit_step(sel)
            )
            if finished:
                self._pending_steps.clear()
                return True
        return False

    def _commit_step(self, sel: SelectResult) -> bool:
        if self.device_history:
            self._device_tokens.append(sel.next_tokens[: self.beam_width])
            self._device_parents.append(sel.parent_idx[: self.beam_width])
            self.num_committed += 1
            return False

        num_survivors = int(sel.num_survivors)
        num_finished = int(sel.num_finished)
        new_len = self.num_committed + 1

        fin_tokens = sel.fin_tokens[:num_finished].tolist()
        fin_parents = sel.fin_parent_idx[:num_finished].tolist()
        fin_cums = sel.fin_cum_logprobs[:num_finished].tolist()
        for token, parent, cum in zip(fin_tokens, fin_parents, fin_cums):
            leaf = BeamNode(token, self.leaves[parent])
            self.completed.append(
                CompletedBeam(leaf, cum, new_len, matched_token=token)
            )

        surv_tokens = sel.next_tokens[:num_survivors].tolist()
        surv_parents = sel.parent_idx[:num_survivors].tolist()
        self.leaves = [
            BeamNode(token, self.leaves[parent])
            for token, parent in zip(surv_tokens, surv_parents)
        ]
        self.num_committed = new_len

        if num_survivors < self.beam_width:
            # Not enough live beams to continue: fold the partial frontier into
            # the pool (unfinished, scored at current length) and finish.
            surv_cums = sel.new_cum_logprobs[:num_survivors].tolist()
            for leaf, cum in zip(self.leaves, surv_cums):
                self.completed.append(
                    CompletedBeam(leaf, cum, new_len, matched_token=None)
                )
            self.leaves = []
            self.state = BeamGroupState.FINISHED
            return True
        return False

    def _commit_final(self, sel: FinalSelect, output=None) -> bool:
        new_len = self.num_committed + 1
        if self.device_history:
            if output is None:
                parent_idx = sel.parent_idx
                reversed_tokens = [sel.tokens]
                for tokens, parents in zip(
                    reversed(self._device_tokens),
                    reversed(self._device_parents),
                ):
                    reversed_tokens.append(tokens[parent_idx])
                    parent_idx = parents[parent_idx]
                output = torch.stack(reversed_tokens[::-1], dim=1), sel.cum_logprobs
            self._device_final_tokens, self._device_final_cum_logprobs = output
            self._device_tokens.clear()
            self._device_parents.clear()
            self.num_committed = new_len
            self.state = BeamGroupState.FINISHED
            return True

        tokens = sel.tokens.tolist()
        parents = sel.parent_idx.tolist()
        cums = sel.cum_logprobs.tolist()
        # A parent outside the committed frontier means a tick-gating bug let an
        # unsynchronized step through; fail rather than build a corrupt DAG.
        assert not parents or max(parents) < len(self.leaves), (
            "beam commit consumed an unsynced or misordered step"
        )
        for token, parent, cum in zip(tokens, parents, cums):
            leaf = BeamNode(token, self.leaves[parent])
            self.completed.append(CompletedBeam(leaf, cum, new_len, matched_token=None))
        self.leaves = []
        self.num_committed = new_len
        self.state = BeamGroupState.FINISHED
        return True

    # Sync wrappers: both halves back-to-back. UT-only -- the scheduler path
    # drives the two halves separately so they can straddle a forward.

    def advance(self, sel: SelectResult) -> bool:
        """Consume one joint_select result; returns True if the group finished."""
        self.advance_frontier(sel)
        return self.commit_pending()

    def advance_final(self, sel: FinalSelect) -> bool:
        """Consume a length-terminated select_final_topk result; always finishes."""
        self.advance_final_frontier(sel)
        return self.commit_pending()

    def beam_score(self, cum_logprob: float, num_tokens: int) -> float:
        """Length-normalized score: cum_logprob / num_tokens ** length_penalty."""
        return cum_logprob / (num_tokens**self.length_penalty)

    def finalize_packed(self, *, ranked: bool = False) -> Optional[PackedBeamOutput]:
        """Materialize top num_return device-history sequences as flat bytes."""
        assert self.state == BeamGroupState.FINISHED and self.device_history
        assert self._device_final_tokens is not None
        assert self._device_final_cum_logprobs is not None
        total = self._device_final_tokens.shape[0]
        # In serving total == beam_width and 1 <= num_return <= beam_width;
        # clamp and guard k <= 0 defensively for direct callers / custom
        # FinalSelect tensors (and to avoid negative Python slice indexing).
        k = min(self.num_return, self.beam_width, total)
        if k <= 0:
            return None
        denom = float(self.num_committed**self.length_penalty)
        # A sorted final top-k permits slicing before both D2H transfers.
        device_scores = self._device_final_cum_logprobs
        if ranked:
            device_scores = device_scores[:k]
        scores = (
            np.ascontiguousarray(device_scores.cpu().numpy(), dtype=PACKED_SCORE_DTYPE)
            / denom
        )
        if not ranked and total > 1 and bool(np.any(scores[:-1] < scores[1:])):
            order = np.argsort(-scores, kind="stable")[:k]
            toks = self._device_final_tokens.to(dtype=torch.int32).cpu().numpy()[order]
            scores = scores[order]
        else:
            toks = self._device_final_tokens[:k].to(dtype=torch.int32).cpu().numpy()
            scores = scores[:k]
        toks = np.ascontiguousarray(toks, dtype=PACKED_TOKEN_DTYPE)
        scores = np.ascontiguousarray(scores, dtype=PACKED_SCORE_DTYPE)
        # Raw cum_logprob is unused downstream (only length-normalized score is
        # exposed as sequence_score), and device-history groups never end on
        # stop tokens (matched_token is always None, so pack_beam_search_output
        # attaches one shared FINISH_LENGTH for all beams).
        return PackedBeamOutput(
            tokens_bytes=toks.tobytes(),
            scores_bytes=scores.tobytes(),
            num_beams=int(k),
            seq_len=int(toks.shape[1]),
        )

    def finalize(self) -> List[BeamResult]:
        """Materialize the top beam_width sequences, best score first."""
        assert self.state == BeamGroupState.FINISHED
        if self.device_history:
            assert self._device_final_tokens is not None
            assert self._device_final_cum_logprobs is not None
            # Both regular and forced catalog finals are ranked on device.
            limit = self.num_return if self.catalog is not None else None
            token_rows = self._device_final_tokens[:limit].tolist()
            cum_logprobs = self._device_final_cum_logprobs[:limit].tolist()
            results = [
                BeamResult(
                    tokens=tokens,
                    cum_logprob=cum_logprob,
                    beam_score=self.beam_score(cum_logprob, self.num_committed),
                    matched_token=None,
                )
                for tokens, cum_logprob in zip(token_rows, cum_logprobs)
            ]
            results.sort(key=lambda r: r.beam_score, reverse=True)
            return results[: self.beam_width]

        results = [
            BeamResult(
                tokens=materialize_tokens(beam.leaf),
                cum_logprob=beam.cum_logprob,
                beam_score=self.beam_score(beam.cum_logprob, beam.num_tokens),
                matched_token=beam.matched_token,
            )
            for beam in self.completed
        ]
        results.sort(key=lambda r: r.beam_score, reverse=True)
        return results[: self.beam_width]
