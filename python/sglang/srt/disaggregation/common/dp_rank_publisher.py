from __future__ import annotations

import logging
import queue
import threading
from typing import Optional, Tuple

import requests

logger = logging.getLogger(__name__)

# Holds a 10 s bootstrap server stall at 400 requests/s per rank. A full queue
# blocks the publishing thread instead of dropping a registration.
MAX_PENDING_REGISTRATIONS = 4096


class PrefillDpRankPublisher:
    """Tells the bootstrap server which prefill DP rank owns a room, off the
    scheduler thread. Decode polls until the room appears, so it may land late,
    but not after the room is released: another rank may register it then."""

    def __init__(self, dp_rank: int):
        self._dp_rank = dp_rank
        self._pending: queue.Queue[Optional[Tuple[str, int, threading.Event]]] = (
            queue.Queue(maxsize=MAX_PENDING_REGISTRATIONS)
        )
        # Daemon: a stalled bootstrap server must not hold up process exit.
        self._thread = threading.Thread(
            target=self._run, name="prefill-dp-rank-publisher", daemon=True
        )
        self._thread.start()

    def publish(self, bootstrap_addr: str, bootstrap_room: int) -> threading.Event:
        """The returned event is set once the registration landed or failed."""
        done = threading.Event()
        self._pending.put((bootstrap_addr, bootstrap_room, done))
        return done

    def close(self) -> None:
        """End the thread after what is still pending."""
        self._pending.put(None)

    def _run(self) -> None:
        # Decode waits for the room. A fresh connection per room would release the
        # GIL several more times, and get it back only when the scheduler lets go.
        with requests.Session() as session:
            while (item := self._pending.get()) is not None:
                bootstrap_addr, bootstrap_room, done = item
                try:
                    self._register(session, bootstrap_addr, bootstrap_room)
                except Exception as e:
                    logger.error(f"Failed to register prefill dp_rank: {e}")
                finally:
                    done.set()

    def _register(
        self, session: requests.Session, bootstrap_addr: str, bootstrap_room: int
    ) -> None:
        url = f"http://{bootstrap_addr}/register_dp_rank"
        payload = {"bootstrap_room": bootstrap_room, "dp_rank": self._dp_rank}
        try:
            response = session.post(url, json=payload, timeout=5)
        except requests.Timeout:
            raise
        except requests.ConnectionError:
            # The server may close an idle connection just as it is reused.
            response = session.post(url, json=payload, timeout=5)
        if response.status_code != 200:
            logger.error(
                f"Failed to register prefill dp_rank: {response.status_code}, {response.text}"
            )
