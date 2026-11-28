"""Send a ledger-owned turn to Prefill while Decode produces the result."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import aclosing
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

import aiohttp

from sglang.srt.session.durable_types import (
    PD_CACHE_MISS,
    CheckpointAttempt,
    StoreUnavailable,
)


class DurablePDCacheMiss(StoreUnavailable):
    """An optional Decode prefix failed after it was promised to Prefill."""


class DurablePrefillUnavailable(StoreUnavailable):
    """The Prefill HTTP handoff failed."""


def prefill_room(attempt: CheckpointAttempt) -> int:
    """Give each writer attempt a separate nonzero signed-int64 PD room."""
    digest = hashlib.sha256(attempt.attempt_id.encode()).digest()
    return (int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)) or 1


def pd_cache_salt(attempt: CheckpointAttempt, *, replay_without_cache: bool) -> str:
    if replay_without_cache:
        return f"durable-pd-replay:{attempt.attempt_id}"
    return attempt.key.tenant_id


@dataclass(frozen=True)
class DurablePrefillPeer:
    endpoint: str
    host: str
    bootstrap_port: int
    api_key: str | None

    @classmethod
    def from_config(cls, serving, disagg):
        base = serving.durable_session_prefill_url
        address = urlsplit(base)
        if (
            address.scheme not in ("http", "https")
            or not address.hostname
            or address.username is not None
            or address.password is not None
            or address.query
            or address.fragment
        ):
            raise ValueError("Durable Prefill requires an HTTP(S) worker base URL")
        return cls(
            base.rstrip("/") + "/v1/durable/prefill",
            address.hostname,
            disagg.disaggregation_bootstrap_port,
            serving.admin_api_key or serving.api_key,
        )

    async def _prefill(self, session, attempt, replay_without_cache):
        payload = asdict(attempt)
        key = payload.pop("key")
        payload.update(key)
        payload["replay_without_cache"] = replay_without_cache
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with session.post(
                self.endpoint, json=payload, headers=headers, allow_redirects=False
            ) as response:
                if response.status != 204:
                    raise DurablePrefillUnavailable(
                        f"Durable Prefill did not complete (HTTP {response.status})"
                    )
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise DurablePrefillUnavailable(
                "Durable Prefill could not be reached"
            ) from exc

    async def generate(self, decode_outputs, attempt, *, replay_without_cache: bool):
        """Close both request generators if either worker or the caller exits."""
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=5.0)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            aclosing(decode_outputs) as decode,
        ):
            prefill = asyncio.create_task(
                self._prefill(session, attempt, replay_without_cache)
            )
            read = None
            try:
                while True:
                    read = asyncio.create_task(anext(decode))
                    if not prefill.done():
                        await asyncio.wait(
                            (read, prefill), return_when=asyncio.FIRST_COMPLETED
                        )
                    if prefill.done():
                        await prefill
                    try:
                        output = await read
                    except StopAsyncIteration:
                        return
                    finish = output["meta_info"].get("finish_reason")
                    if finish:
                        if finish.get("err_type") == PD_CACHE_MISS:
                            raise DurablePDCacheMiss(
                                "Decode could not restore the promised prefix"
                            )
                        if finish["type"] in ("stop", "length"):
                            await prefill
                    yield output
            finally:
                pending = (prefill,) if read is None else (prefill, read)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
