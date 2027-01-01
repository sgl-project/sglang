"""Which DP worker holds each native session (`/open_session` + `session_params`).

Every worker opens the session, but only the one that ran the earlier turns has their
tokens and KV. The first turn is placed by the load balancer and later turns follow it.
"""

from http import HTTPStatus

import msgspec

# Arbitrary; longer than any expected generation. The scheduler counts the timeout
# from the end of a turn, which the DP controller does not see.
EXPIRY_GRACE_S = 3600.0
_SWEEP_INTERVAL_S = 60.0


class DPRoutingUnavailable(RuntimeError):
    """No DP worker can take this request; the only failure the event loop absorbs."""

    def __init__(self, message: str, status_code: HTTPStatus | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SessionPlacement(msgspec.Struct, kw_only=True):
    # Slots whose scheduler received the open; a slot added later has no such session.
    slots: set[int]
    streaming: bool
    timeout: float | None
    last_used: float
    # None until the first turn is dispatched.
    owner: int | None = None

    def is_expired(self, now: float) -> bool:
        return (
            self.timeout is not None
            and now - self.last_used > self.timeout + EXPIRY_GRACE_S
        )


class SessionAffinity:
    def __init__(self) -> None:
        self._placements: dict[str, SessionPlacement] = {}
        self._next_sweep = 0.0

    def __len__(self) -> int:
        return len(self._placements)

    def open(
        self,
        *,
        session_id: str,
        slots: list[int],
        streaming: bool,
        timeout: float | None,
        now: float,
    ) -> None:
        self._sweep(now=now)
        placement = self._placements.get(session_id)
        if placement is None:
            self._placements[session_id] = SessionPlacement(
                slots=set(slots), streaming=streaming, timeout=timeout, last_used=now
            )
            return
        # The schedulers refuse to reopen a live session, so its history stays where
        # it is; keep the owner, and the longer of the two lifetimes.
        placement.last_used = now
        if placement.timeout is not None:
            placement.timeout = (
                None if timeout is None else max(timeout, placement.timeout)
            )

    def close(self, *, session_id: str) -> None:
        self._placements.pop(session_id, None)

    def candidates(self, *, session_id: str, routable: list[int]) -> list[int] | None:
        """The slots that can serve the session's next turn; None means any of them."""
        placement = self._placements.get(session_id)
        if placement is None:
            # Never opened, closed or expired: any scheduler rejects the turn.
            return None
        if placement.owner is None:
            if placement.slots.issuperset(routable):
                return None
            slots = [slot for slot in routable if slot in placement.slots]
        elif placement.owner not in placement.slots:
            raise DPRoutingUnavailable(
                f"The DP rank that held session {session_id} was removed. "
                "Close the session and open a new one.",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        else:
            slots = [slot for slot in routable if slot == placement.owner]
        if not slots:
            raise DPRoutingUnavailable(
                f"No active DP rank holds session {session_id}.",
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return slots

    def claim(self, *, session_id: str, slot: int, now: float) -> None:
        """Record that a turn runs on `slot`, or refuse one that would lose history."""
        placement = self._placements.get(session_id)
        if placement is None or slot not in placement.slots:
            # The scheduler on this slot has no such session and rejects the turn.
            return
        if placement.owner is None:
            placement.owner = slot
        elif placement.owner != slot and placement.streaming:
            # A streaming session answers from whatever turns the worker has; a
            # non-streaming one names its previous turn, so the scheduler checks it.
            raise DPRoutingUnavailable(
                f"Session {session_id} is on DP rank {placement.owner}, but the "
                f"request selects DP rank {slot} (routed_dp_rank or bootstrap_room).",
                status_code=HTTPStatus.BAD_REQUEST,
            )
        placement.last_used = now

    def remove_slots(self, slots: range) -> None:
        """Forget retired workers; a worker regrown in the same slot starts empty."""
        for placement in self._placements.values():
            placement.slots.difference_update(slots)

    def _sweep(self, *, now: float) -> None:
        if now < self._next_sweep:
            return
        self._next_sweep = now + _SWEEP_INTERVAL_S
        self._placements = {
            session_id: placement
            for session_id, placement in self._placements.items()
            if not placement.is_expired(now)
        }
