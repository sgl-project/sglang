"""Routed-experts forcing.

For a request with ``routed_experts_session_key``, every token below
``routed_experts_start_len`` that the engine recomputes reuses the experts the
engine first computed for it; a request whose routes the engine no longer holds
is refused before it runs. This keeps R3 (rollout routing replay) exact when
a session's tokens are recomputed: the trainer replays the experts that sampled
each token. Held routes live in routed_experts_store.py; the gates replay them as
they replay a retracted request's (routed_experts_replay.py).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.runtime_context import get_exec, get_parallel, get_resources
from sglang.srt.state_capturer.routed_experts_store import (
    Admission,
    HeldRoutesStore,
    unforced_recompute_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.state_capturer.base import PinnableHostCache

logger = logging.getLogger(__name__)

_CAPABILITY_VERSION = 1
# Refusal reason codes: a refusal's message is "<code>: <detail>", and
# meta_info["routed_experts_forcing"]["refused"] carries the code.
REFUSED_DISABLED = "routed_experts_forcing_disabled"
REFUSED_NO_RETURN_ROUTED_EXPERTS = (
    "routed_experts_forcing_requires_return_routed_experts"
)
REFUSED_ROUTES_MISSING = "routed_experts_missing"


class ForcingState(msgspec.Struct, kw_only=True):
    """A request's admission and forcing counters, kept across retracts.

    ``admission`` is None for a request refused before the store was consulted.
    """

    key: str
    force_len: int
    admission: Optional[Admission] = None
    forced_tokens: int = 0
    unforced_tokens: int = 0
    # Rows of this request taken from its routed_experts_input.
    supplied_tokens: int = 0
    refused: Optional[str] = None

    def meta_info(self, *, retractions: int) -> dict:
        info = {
            "held_tokens": 0 if self.admission is None else len(self.admission.row_ids),
            "forced_tokens": self.forced_tokens,
            "unforced_tokens": self.unforced_tokens,
            "supplied_tokens": self.supplied_tokens,
            "retract_snapshots": retractions,
        }
        if self.refused is not None:
            info["refused"] = self.refused
        return info


class RoutedExpertsForcing:
    """The process's held-routes store and the scheduler steps that fill and read it."""

    def __init__(self, *, max_tokens: int, host_cache: PinnableHostCache):
        self.store = HeldRoutesStore(max_tokens, host_cache=host_cache)
        self.refused_requests = 0
        self.dropped_commits = 0
        self._host_cache = host_cache

    @staticmethod
    def create(*, host_cache: PinnableHostCache) -> RoutedExpertsForcing:
        return RoutedExpertsForcing(
            max_tokens=get_exec().features.routed_experts_forcing_max_tokens,
            host_cache=host_cache,
        )

    def capability(self) -> dict:
        return {
            "version": _CAPABILITY_VERSION,
            "max_tokens": self.store.max_tokens,
        }

    def admit(
        self, req: Req, *, key: str, supplied_rows: Optional[np.ndarray] = None
    ) -> Optional[str]:
        """Attach the request's held rows, or refuse it with the returned message.

        Where the store holds fewer rows than the request forces, the rest come from
        ``supplied_rows``, the request's decoded routed_experts_input, if it has one.
        """
        force_len = req.routed_experts_start_len
        if not req.return_routed_experts:
            req.routed_experts_forcing_state = ForcingState(
                key=key, force_len=force_len
            )
            return self._refuse(
                req, REFUSED_NO_RETURN_ROUTED_EXPERTS, "set return_routed_experts"
            )
        admission = self.store.admit(
            key, token_ids=req.origin_input_ids, force_len=force_len
        )
        req.routed_experts_forcing_state = ForcingState(
            key=key, force_len=force_len, admission=admission
        )
        held = admission.row_ids
        supplied = None
        if len(held) < force_len and supplied_rows is not None:
            supplied = self._store_supplied(supplied_rows[len(held) : force_len])
        if len(held) + (0 if supplied is None else len(supplied)) < force_len:
            return self._refuse(
                req,
                REFUSED_ROUTES_MISSING,
                f"held={len(held)} requested={force_len}",
            )
        if force_len:
            # The request's own pins: the key's next commit or eviction drops the store's.
            self._host_cache.pin_rows(held)
            if supplied is not None:
                state = req.routed_experts_forcing_state
                state.supplied_tokens = len(supplied)
                held = torch.cat([held, supplied])
            req.routed_experts_replay_row_ids = held
        # A radix hit on another session's KV would attend KV routed for that session.
        namespace = f"routed_experts_session:{key}"
        req.extra_key = f"{req.extra_key}|{namespace}" if req.extra_key else namespace
        return None

    def _store_supplied(self, rows: np.ndarray) -> Optional[torch.Tensor]:
        """Pin client-supplied rows in the host cache; None when it has no room or
        the rows do not fit its layout."""
        buffer = self._host_cache.buffer
        if rows.shape[1:] != buffer.shape[1:]:
            return None
        if rows.size and (rows.min() < 0 or rows.max() > torch.iinfo(buffer.dtype).max):
            return None
        return self._host_cache.store(torch.from_numpy(rows).to(buffer.dtype))

    def count_extend(
        self,
        *,
        reqs: Sequence[Req],
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
    ) -> None:
        """Count the rows of each keyed request this extend recomputes."""
        for req, prefix_len, extend_len in zip(
            reqs, prefix_lens, extend_lens, strict=True
        ):
            state = req.routed_experts_forcing_state
            if state is None:
                continue
            row_ids = req.routed_experts_replay_row_ids
            end = 0 if row_ids is None else len(row_ids)
            state.forced_tokens += max(
                0, min(prefix_len + extend_len, end) - prefix_len
            )
            state.unforced_tokens += unforced_recompute_tokens(
                prefix_len=prefix_len,
                extend_len=extend_len,
                held_end=end,
                force_len=state.force_len,
            )

    def commit_on_finish(self, req: Req, *, req_to_token_pool: ReqToTokenPool) -> None:
        """Commit the session's rows: the rows the request holds, then the rows of
        the positions it computed since. Call while the request still holds its KV.

        A commit that cannot apply drops the key's rows instead of raising in the
        result loop, so the session's next turn is refused.
        """
        state = req.routed_experts_forcing_state
        if state is None or state.admission is None or state.refused is not None:
            return
        tokens = np.concatenate(
            [
                np.asarray(req.origin_input_ids, dtype=np.int64),
                np.asarray(req.output_ids_through_stop, dtype=np.int64),
            ]
        )
        num_rows = len(tokens) - 1
        if num_rows < state.force_len:
            return
        held = req.routed_experts_replay_row_ids
        held = torch.zeros(0, dtype=torch.int32) if held is None else held[:num_rows]
        slots = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, len(held) : num_rows
        ].cpu()
        computed = self._host_cache.pin(slots)
        if computed is None:
            self.store.invalidate(state.key)
            reason = "the host cache has no spare rows to pin"
        else:
            self._host_cache.pin_rows(held)
            if self.store.commit(
                state.key,
                token_ids=tokens,
                row_ids=torch.cat([held, computed]),
                admission=state.admission,
            ):
                return
            reason = "the key's rows changed after it was admitted"
        self.dropped_commits += 1
        if get_parallel().tp_rank == 0:
            logger.warning(
                "Routed-experts forcing dropped the rows of key %s at the commit of "
                "request %s (%s); the key's next turn is refused (%d dropped).",
                state.key,
                req.rid,
                reason,
                self.dropped_commits,
            )

    def _refuse(self, req: Req, code: str, detail: str) -> str:
        """Record the refusal's reason code on the request; returns its message."""
        req.routed_experts_forcing_state.refused = code
        message = f"{code}: {detail}"
        self.refused_requests += 1
        if get_parallel().tp_rank == 0:
            logger.warning(
                "Routed-experts forcing refused request %s for key %s: %s "
                "(%d refused).",
                req.rid,
                req.routed_experts_forcing_state.key,
                message,
                self.refused_requests,
            )
        return message


def get_global_routed_experts_forcing() -> Optional[RoutedExpertsForcing]:
    return get_resources().routed_experts_forcing


def set_global_routed_experts_forcing(
    forcing: Optional[RoutedExpertsForcing],
) -> None:
    get_resources().routed_experts_forcing = forcing


def admit_forcing_request(
    req: Req, *, key: str, supplied_rows: Optional[np.ndarray] = None
) -> Optional[str]:
    """Attach a routed_experts_session_key request's held rows, or return why it
    must not run."""
    if (forcing := get_global_routed_experts_forcing()) is None:
        return (
            f"{REFUSED_DISABLED}: start the server with --enable-routed-experts-forcing"
        )
    return forcing.admit(req, key=key, supplied_rows=supplied_rows)
