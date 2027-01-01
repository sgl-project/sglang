# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from copy import copy
from typing import TYPE_CHECKING, Any

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics

logger = init_logger(__name__)


def resident_tensor_bytes(roots) -> int:
    storages = {}
    visited = set()

    def visit(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor):
            if value.device.type not in ("cpu", "meta"):
                storage = value.untyped_storage()
                storages[(value.device, storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(roots)
    return sum(storages.values())


class BaseRealtimeState:
    """per-session state owned by pipeline stages"""

    def tensor_roots(self):
        return vars(self)

    def fork(self):
        """Action policies replace retained tensors and fork mutable containers."""
        return copy(self)

    def dispose(self) -> None:
        pass


class RealtimeSession:
    """reusable state container across realtime request chunks"""

    def __init__(self) -> None:
        self._states: dict[type[BaseRealtimeState], BaseRealtimeState] = {}

    @staticmethod
    def resolve_session_id(req: Any) -> str | None:
        session_id = req.realtime_session_id
        if isinstance(session_id, str) and session_id:
            return session_id
        return None

    def get_or_create_state(
        self, state_cls: type[BaseRealtimeState]
    ) -> BaseRealtimeState:
        """returns the BaseRealtimeState instance hold by the current RealtimeSession"""
        state = self._states.get(state_cls)
        if state is None:
            state = state_cls()
            self._states[state_cls] = state
        return state

    def get_state(self, state_cls: type[BaseRealtimeState]) -> BaseRealtimeState | None:
        return self._states.get(state_cls)

    def fork(self):
        session = RealtimeSession()
        session._states = {kind: state.fork() for kind, state in self._states.items()}
        return session

    def resident_bytes(self):
        roots = [state.tensor_roots() for state in self._states.values()]
        return resident_tensor_bytes(roots)

    def dispose(self) -> None:
        for state in list(self._states.values()):
            state.dispose()
        self._states.clear()


class RealtimeSessionCache:
    """lru cache that binds incoming chunks to persistent realtime sessions"""

    def __init__(
        self,
        max_sessions: int = 64,
        max_bytes: int | None = None,
        *,
        metrics: DiffusionMetrics | None = None,
    ) -> None:
        if max_sessions < 1 or (max_bytes is not None and max_bytes <= 0):
            raise ValueError("Session limits must be positive")
        self._metrics = metrics
        self.max_bytes = max_bytes
        self._sizes = {}
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, RealtimeSession] = OrderedDict()

    def _action_size(self, session: RealtimeSession) -> int | float:
        if self.max_bytes is not None:
            return session.resident_bytes()
        if self._metrics is None:
            return 0
        try:
            return session.resident_bytes()
        except Exception:
            # Optional measurement must not reject a valid batch or report a false zero.
            logger.warning("Failed to measure action session storage", exc_info=True)
            return float("nan")

    def _publish(self, *, eviction: str | None = None, rejection: str | None = None):
        if self._metrics is None:
            return
        try:
            if eviction:
                self._metrics.record_action_eviction(eviction)
            else:
                self._metrics.update_action_sessions(
                    len(self._sizes),
                    sum(self._sizes.values()),
                    self.max_bytes,
                    rejection=rejection,
                )
        except Exception:
            logger.warning("Failed to publish action session metrics", exc_info=True)

    def _limit_reason(self, count: int, sizes: Iterable[float]) -> str | None:
        capacity = count > self.max_sessions
        if self.max_bytes is not None and sum(sizes) > self.max_bytes:
            return "capacity_and_budget" if capacity else "budget"
        return "capacity" if capacity else None

    def _dispose_session(
        self, session_id: str, session: RealtimeSession | None
    ) -> None:
        if session is None:
            return
        try:
            session.dispose()
        except Exception as e:
            logger.warning(
                "Failed to dispose realtime session cache entry %s: %s",
                session_id,
                e,
            )

    def release(self, session_id: str) -> bool:
        session = self._sessions.pop(session_id, None)
        released = session is not None
        self._dispose_session(session_id, session)
        if self._sizes.pop(session_id, None) is not None:
            self._publish()
        logger.info(
            "Realtime session release: session_id=%s released=%s",
            session_id,
            released,
        )
        return released

    def attach(self, req: Any) -> None:
        session_id = RealtimeSession.resolve_session_id(req)
        if session_id is None:
            return

        if session_id.startswith("action/") and req.extra.get("action_session"):
            # keep the live entry untouched until the worker finalizes the result
            old = self._sessions.get(session_id)
            req.session = old.fork() if old is not None else RealtimeSession()
            return

        if session_id not in self._sessions:
            if req.block_idx > 0:
                raise ValueError(
                    "Missing realtime session state for "
                    f"session_id={session_id} block_idx={req.block_idx}."
                )
            self._sessions[session_id] = req.session or RealtimeSession()
        elif req.block_idx == 0:
            old_session = self._sessions[session_id]
            new_session = req.session or RealtimeSession()
            if old_session is not new_session:
                self._dispose_session(session_id, old_session)
            self._sessions[session_id] = new_session
            logger.info("Realtime session reset: session_id=%s", session_id)

        req.session = self._sessions[session_id]
        self._sessions.move_to_end(session_id)
        self._evict_stale_sessions()

    def commit_actions(self, requests):
        """Admit the entire batch before replacing any session or evicting a peer."""
        entries = {}
        for req in requests:
            session_id = req.realtime_session_id
            if not session_id or not req.extra.get("action_session"):
                continue
            if session_id in entries:
                raise ValueError("Duplicate action session in batch")
            entries[session_id] = (req.session, self._action_size(req.session))
        if not entries:
            return
        reason = self._limit_reason(
            len(entries), (size for _, size in entries.values())
        )
        if reason:
            self._publish(rejection=reason)
            raise ValueError("Action batch exceeds the retained session budget")

        for session_id, (session, size) in entries.items():
            self._sessions[session_id] = session
            self._sizes[session_id] = size
            self._sessions.move_to_end(session_id)
        self._evict_stale_sessions(actions_changed=True)

    def _evict_stale_sessions(self, *, actions_changed: bool = False) -> None:
        while reason := self._limit_reason(len(self._sessions), self._sizes.values()):
            stale_session_id, stale_session = self._sessions.popitem(last=False)
            if self._sizes.pop(stale_session_id, None) is not None:
                actions_changed = True
                self._publish(eviction=reason)
            self._dispose_session(stale_session_id, stale_session)
            logger.debug("Evicted stale realtime session cache: %s", stale_session_id)
        if actions_changed:
            self._publish()
