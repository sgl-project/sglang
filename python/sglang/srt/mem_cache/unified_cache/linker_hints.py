"""Authenticated, out-of-band storage hints for external cache linkers."""

from __future__ import annotations

import hmac
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable

import msgspec
import zmq

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolTransfer
from sglang.srt.utils.network import zmq_connect

logger = logging.getLogger(__name__)
_MAX_RECEIPTS = 1024
_PAGE = re.compile("[0-9a-f]{64}")


class HintCapabilities(msgspec.Struct, kw_only=True):
    """Advertise a stable physical layout ID and trailing page count per pool."""

    backend: str
    tenant: str
    layout_id: str
    page_size: int
    windows: dict[str, int]
    actions: list[str]
    tiers: dict[str, str]


class StorageHint(msgspec.Struct, kw_only=True):
    """Pages are ordered SHA-256 storage hashes. Deadlines are Unix milliseconds."""

    id: str
    domain: dict
    action: str
    session_id: str
    pages: list[str]
    max_objects: int
    deadline_ms: int
    deadlines: dict[str, list[int]] | None = None

    def expired(self) -> bool:
        return time.time_ns() // 1_000_000 >= self.deadline_ms


def restorable_prefixes(transfer: PoolTransfer, page_exists: list[bool]) -> list[int]:
    """Return every valid prefix length in pages, in increasing order.

    Sliding windows can leave gaps, so consumers must intersect the candidate
    lengths across pools and ranks before choosing the longest prefix.
    """
    if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
        end = page_exists.index(False) if False in page_exists else len(page_exists)
        return list(range(1, end + 1))
    if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
        window = max(1, len(transfer.keys or ()))
        run = 0
        ends = []
        for end, present in enumerate(page_exists, start=1):
            run = run + 1 if present else 0
            if run >= min(end, window):
                ends.append(end)
        return ends
    if transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
        # A compressed block has one key at its final page.
        block = max(1, int(transfer.block_pages))
        ends = []
        for end in range(block, len(page_exists) + 1, block):
            if not page_exists[end - 1]:
                break
            ends.append(end)
        return ends
    raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")


def select_hint_keys(
    hint: StorageHint,
    widths: dict[str, int],
    build_keys: Callable[[str, list[str]], list[str]],
    *,
    probe: Callable[[list[str]], list[int]] | None,
    batch_size: int,
) -> tuple[list[str], bool]:
    """Select objects at the longest common restore point, reporting truncation.

    Charge all writers before probing, including candidate window pages.
    Each pool lists the objects of a page together, in page order.
    """
    if not widths or min(widths.values()) <= 0 or batch_size <= 0:
        raise ValueError("Invalid hint pool width or batch size")
    pages = hint.pages[: hint.max_objects // sum(widths.values())]
    if not pages:
        return [], True
    ends = set(range(1, len(pages) + 1))
    groups = []
    for name, width in widths.items():
        keys = build_keys(name, pages)
        if len(keys) != len(pages) * width:
            raise ValueError(f"Unexpected object count for pool {name}")
        window = hint.domain["windows"][name]
        groups.append((keys, width, window))
        if probe is None:
            continue
        hits = []
        for start in range(0, len(keys), batch_size):
            if hint.expired():
                return [], True
            batch = keys[start : start + batch_size]
            codes = probe(batch)
            if len(codes) != len(batch) or any(code not in (0, 1) for code in codes):
                raise ValueError("Invalid storage probe result")
            hits.extend(codes)
        exists = [all(hits[i : i + width]) for i in range(0, len(keys), width)]
        transfer = PoolTransfer(name=name)
        if window:
            transfer.hit_policy = PoolHitPolicy.TRAILING_PAGES
            transfer.keys = pages[-window:]
        ends.intersection_update(restorable_prefixes(transfer, exists))
        if not ends:
            return [], False

    end = max(ends)
    selected = []
    for keys, width, window in groups:
        start = max(0, end - window) if window else 0
        selected.extend(keys[start * width : end * width])
    return selected, len(pages) < len(hint.pages)


class HintResult(msgspec.Struct, omit_defaults=True):
    status: str
    code: str | None = None
    submitted: int = 0
    missing: int = 0
    pinned: bool | None = None


class HintReceiver:
    """One DEALER per participating linker. Only this thread calls the handler."""

    def __init__(
        self,
        config_path: str,
        capabilities: HintCapabilities,
        handler: Callable[[StorageHint], HintResult],
    ):
        with open(config_path, "rb") as config_file:
            config = msgspec.json.decode(config_file.read())
        self.endpoint = config["endpoint"]
        self.secret = config["secret"].encode()
        self.limit = int(config.get("max_objects", 65536))
        if not self.endpoint.startswith("tcp://") or not self.secret or self.limit <= 0:
            raise ValueError("Invalid session hint endpoint, secret or object limit")
        actions = capabilities.actions
        if "actions" in config:
            actions = [action for action in actions if action in config["actions"]]
        if not actions or not config["workers"]:
            raise ValueError("Session hints require supported actions and workers")
        self.domain = {
            "pool": config["pool"],
            "tenant": capabilities.tenant,
            "namespace": config["namespace"],
            "layout_id": capabilities.layout_id,
            "page_size": capabilities.page_size,
            "windows": capabilities.windows,
        }
        self.registration = {
            "kind": "register",
            "backend": capabilities.backend,
            "role": "linker",
            "workers": config["workers"],
            "domain": self.domain,
            "tiers": capabilities.tiers,
            "actions": actions,
        }
        self.handler = handler
        self.stop = threading.Event()
        self._active: StorageHint | None = None
        self.thread = threading.Thread(
            target=self._run, name="linker-hints", daemon=True
        )

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        # Stop between storage batches, before the linker releases its client.
        active = self._active
        if active is not None:
            active.deadline_ms = 0
        self.thread.join()

    def _execute(self, hint: StorageHint) -> HintResult:
        if (
            hint.domain != self.domain
            or hint.action not in self.registration["actions"]
        ):
            return HintResult("unsupported")
        if hint.expired():
            return HintResult("deferred", "expired")
        if hint.action in ("prefetch", "attach", "pin") and not hint.pages:
            return HintResult("failed", "invalid_pages")
        if not all(_PAGE.fullmatch(page) for page in hint.pages):
            return HintResult("failed", "invalid_pages")
        hint.max_objects = min(self.limit, hint.max_objects)
        if hint.max_objects <= 0:
            return HintResult("deferred", "budget")
        self._active = hint
        try:
            if self.stop.is_set():
                return HintResult("deferred", "expired")
            return self.handler(hint)
        except Exception:
            logger.warning("Storage hint failed", exc_info=True)
            return HintResult("unknown", "storage_error")
        finally:
            self._active = None

    def _run(self):
        identity = uuid.uuid4().hex.encode()
        replies = OrderedDict()

        def sign(payload):
            return hmac.digest(self.secret, identity + payload, "sha256")

        def send(message):
            payload = msgspec.json.encode(message)
            socket.send_multipart([sign(payload), payload])

        with zmq.Context.instance().socket(zmq.DEALER) as socket:
            socket.identity = identity
            socket.linger = 0
            socket.immediate = 1
            socket.sndtimeo = 100
            socket.sndhwm = socket.rcvhwm = 32
            socket.maxmsgsize = 8 << 20
            zmq_connect(socket, self.endpoint)
            next_register = 0
            while not self.stop.is_set():
                try:
                    if time.monotonic() >= next_register:
                        next_register = time.monotonic() + 1
                        send(self.registration)
                    if not socket.poll(100):
                        continue
                    signature, payload = socket.recv_multipart()
                    if not hmac.compare_digest(signature, sign(payload)):
                        continue
                    hint = msgspec.json.decode(payload, type=StorageHint)
                    if hint.id not in replies:
                        replies[hint.id] = self._execute(hint)
                        if len(replies) > _MAX_RECEIPTS:
                            replies.popitem(last=False)
                    send({"kind": "reply", "id": hint.id, "update": replies[hint.id]})
                except zmq.Again:
                    continue
                except (ValueError, TypeError):
                    logger.warning("Invalid Router hint", exc_info=True)
