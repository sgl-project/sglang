# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import OrderedDict
from copy import copy
from typing import Any

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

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
        action_idle_timeout_s: float | None = None,
    ) -> None:
        if max_sessions < 1 or (max_bytes is not None and max_bytes <= 0):
            raise ValueError("Session limits must be positive")
        self.max_bytes = max_bytes
        self._action_idle_timeout_s = action_idle_timeout_s
        self._expires_at: dict[str, float] = {}
        self._sizes = {}
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, RealtimeSession] = OrderedDict()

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

    def _remove_session(self, session_id: str) -> bool:
        self._expires_at.pop(session_id, None)
        self._sizes.pop(session_id, None)
        session = self._sessions.pop(session_id, None)
        self._dispose_session(session_id, session)
        return session is not None

    def expire_actions(self, ids: list[str]) -> int:
        """Apply the leader's eviction list without logging each ID on every rank."""
        return sum(self._remove_session(key) for key in ids)

    def release(self, session_id: str) -> bool:
        released = self._remove_session(session_id)
        logger.info(
            "Realtime session release: session_id=%s released=%s",
            session_id,
            released,
        )
        return released

    def next_action_expiry(self) -> float | None:
        return min(self._expires_at.values(), default=None)

    def expired_actions(self, now: float, queued: set[str]) -> list[str]:
        return [
            key
            for key, due in self._expires_at.items()
            if due <= now and key not in queued
        ]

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
            size = req.session.resident_bytes() if self.max_bytes is not None else 0
            entries[session_id] = (req.session, size)
        if len(entries) > self.max_sessions or (
            self.max_bytes is not None
            and sum(size for _, size in entries.values()) > self.max_bytes
        ):
            raise ValueError("Action batch exceeds the retained session budget")

        timeout = self._action_idle_timeout_s
        if timeout is not None:
            deadline = time.monotonic() + timeout
            self._expires_at.update(dict.fromkeys(entries, deadline))
        for session_id, (session, size) in entries.items():
            self._sessions[session_id] = session
            self._sizes[session_id] = size
            self._sessions.move_to_end(session_id)
        self._evict_stale_sessions()

    def _evict_stale_sessions(self) -> None:
        while len(self._sessions) > self.max_sessions or (
            self.max_bytes is not None and sum(self._sizes.values()) > self.max_bytes
        ):
            stale_session_id, stale_session = self._sessions.popitem(last=False)
            self._expires_at.pop(stale_session_id, None)
            self._sizes.pop(stale_session_id, None)
            self._dispose_session(stale_session_id, stale_session)
            logger.debug("Evicted stale realtime session cache: %s", stale_session_id)
