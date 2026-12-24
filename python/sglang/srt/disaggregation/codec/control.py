"""Control-plane adapters for the codec data plane.

The codec only needs two things from the control plane: where each pack may
write (grants) and when a request's frames are complete.

The stock bootstrap handshake delivers per-request grants through
KVArgs/TransferInfo (``NativeControlPlane``). This is the only control
plane; the registration protocol (``RegistrationControlPlane``) was removed.
CodecService stays decoupled from it through the ``ControlPlane`` interface.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class GrantUnavailable(RuntimeError):
    """The decode side cannot grant this chunk right now.

    Raised before any grant is attached, so the caller can wait and retry
    without leaving a half-attached chunk behind. ``short_rank`` is the
    first rank that came up short.
    """

    def __init__(self, room: int, short_rank: int, granted: int, wanted: int):
        super().__init__(
            f"decode rank {short_rank} granted {granted} slots for {wanted} "
            f"packs (room={room})"
        )
        self.room = int(room)
        self.short_rank = int(short_rank)
        self.granted = int(granted)
        self.wanted = int(wanted)


def grants_with_wait(
    control,
    room: int,
    request_id: str,
    packs_by_rank: dict,
    *,
    timeout_s: float,
    should_abort=None,
) -> bool:
    """Attach this chunk's grants, waiting out a transient slot shortage.

    Grant exhaustion is a flow-control event, not a failure: the decode side
    frees staging slots as it imports, so a short grant is retried with
    backoff until ``timeout_s``. Only a permanent shortage (D's ring is too
    small) reaches the timeout and fails the room. ``should_abort`` is
    polled between attempts so a cancelled request or a stopping service
    exits promptly.
    """
    deadline = time.monotonic() + max(0.0, timeout_s)
    delay = 0.05
    while True:
        try:
            control.grants(room, request_id, packs_by_rank)
            return True
        except GrantUnavailable as exc:
            if should_abort is not None and should_abort():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning_once(
                    "codec grants unavailable for room %s after %.1fs (%s) "
                    "-- decode staging slots are not being freed fast enough; "
                    "raise the decode ring_slots/staging slot count or reduce "
                    "--chunked-prefill-size",
                    room, timeout_s, exc,
                )
                return False
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)


class ControlPlane:
    """One deployment's grant/completion source."""

    def grants(self, room: int, request_id: str, packs_by_rank: dict) -> None:
        """Attach this chunk's sink grants, per destination rank."""
        raise NotImplementedError

    def complete(self, job, ok: bool) -> None:
        """Run once the final chunk's job has finished (ok or failed)."""
        raise NotImplementedError


class NativeControlPlane(ControlPlane):
    """Stock bootstrap: grants arrive through KVArgs/TransferInfo.

    The bootstrap hook attaches the per-request grants, so ``grants`` is a
    no-op here. Completion waits for the sink to drain (the worker hands
    messages over asynchronously, before the bytes land) and then invokes the
    scheduler callback that notifies decode.
    """

    def __init__(self, sink_getter, completion_cb):
        self._sink_getter = sink_getter
        self._completion_cb = completion_cb

    def grants(self, room, request_id, packs_by_rank):
        return

    def complete(self, job, ok):
        if not ok or self._completion_cb is None:
            return
        threading.Thread(
            target=self._notify,
            args=(job,),
            daemon=True,
            name=f"codec-native-done-{job.request_id}",
        ).start()

    def _notify(self, job):
        deadline = time.time() + 60
        sink = self._sink_getter()
        while sink is not None and time.time() < deadline:
            if sink.stats()["inflight"] == 0:
                break
            time.sleep(0.05)
        if sink is not None and sink.stats()["inflight"] != 0:
            logger.error(
                "codec completion: transfers still in flight after 60s "
                "rid=%s", job.request_id,
            )
        try:
            self._completion_cb(job)
        except Exception:  # noqa: BLE001
            logger.exception(
                "codec completion callback failed: rid=%s", job.request_id
            )
