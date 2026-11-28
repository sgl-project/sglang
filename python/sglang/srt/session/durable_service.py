"""One SQLite owner behind a versioned, JSON-only local RPC boundary.

Usage: python -m sglang.srt.session.durable_service --database PATH --socket PATH
The socket directory and database directory must already exist. Socket access
is restricted to the service's user; never expose this protocol over a network.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import os
import signal
import stat
from contextlib import ExitStack, nullcontext, suppress
from dataclasses import fields, is_dataclass
from math import isfinite
from pathlib import Path
from time import time

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef, Dsv41PageObject
from sglang.srt.session import durable_types as dt
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts
from sglang.srt.session.retention_gc import RetentionPolicy
from sglang.srt.session.sqlite_store import SQLiteSessionStore

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 32 * 1024 * 1024
logger = logging.getLogger(__name__)

_RECORDS = {
    cls.__name__: cls
    for cls in (
        dt.SessionKey,
        dt.SessionManifest,
        dt.BranchHead,
        dt.WriterLease,
        dt.TurnRequest,
        dt.TurnResult,
        dt.TurnAdmission,
        dt.CheckpointAttempt,
        dt.BranchCommit,
        dt.CommitReceipt,
        dt.SessionEvent,
        dt.ArtifactRef,
        dt.BoundaryCheckpoint,
        dt.RestoreCheckpointSource,
        Dsv41PageBundleRef,
        Dsv41PageObject,
    )
}
_ERRORS = {
    cls.__name__: cls
    for cls in (
        dt.SessionNotFound,
        dt.SessionClosed,
        dt.VersionConflict,
        dt.LeaseConflict,
        dt.IdempotencyConflict,
        dt.HistoryCorrupted,
        dt.RequiredHistoryQuotaExceeded,
        dt.CheckpointQuotaExceeded,
        dt.UnsupportedSchema,
        dt.StoreUnavailable,
        ValueError,
        TypeError,
    )
}
_METHODS = {
    name: method
    for name, method in (
        ("create_session", SQLiteSessionStore.create_session),
        ("get_session", SQLiteSessionStore.get_session),
        ("get_current_session", SQLiteSessionStore.get_current_session),
        ("create_branch", SQLiteSessionStore.create_branch),
        ("get_head", SQLiteSessionStore.get_head),
        ("acquire_writer", SQLiteSessionStore.acquire_writer),
        ("renew_writer", SQLiteSessionStore.renew_writer),
        ("release_writer", SQLiteSessionStore.release_writer),
        ("begin_turn", SQLiteSessionStore.begin_turn),
        ("commit_turn", SQLiteSessionStore.commit_turn),
        ("get_turn", SQLiteSessionStore.get_turn),
        ("validate_restore_attempt", SQLiteSessionStore.validate_restore_attempt),
        ("read_prefill_input", SQLiteSessionStore.read_prefill_input),
        ("lookup_restore_checkpoint", SQLiteSessionStore.lookup_restore_checkpoint),
        ("read_turn_input", SQLiteSessionStore.read_turn_input),
        ("get_commit", SQLiteSessionStore.get_commit),
        ("read_history", SQLiteSessionStore.read_history),
        ("append_event", SQLiteSessionStore.append_event),
        ("read_events", SQLiteSessionStore.read_events),
        ("close_branch", SQLiteSessionStore.close_branch),
        ("close_session", SQLiteSessionStore.close_session),
        ("check_checkpoint_quota", SQLiteSessionStore.check_checkpoint_quota),
        ("read_checkpoints", SQLiteSessionStore.read_checkpoints),
    )
}


def _encode(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, dt.ResumeMode):
        return value.value
    if is_dataclass(value):
        return {
            "record": type(value).__name__,
            "fields": {
                field.name: _encode(getattr(value, field.name))
                for field in fields(value)
            },
        }
    if isinstance(value, tuple):
        return {"tuple": [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {"dict": [[key, _encode(item)] for key, item in value.items()]}
    raise ValueError(f"Unsupported durable RPC value: {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"tuple"}:
        return tuple(_decode(item) for item in value["tuple"])
    if set(value) == {"dict"}:
        return {key: _decode(item) for key, item in value["dict"]}
    if set(value) == {"record", "fields"} and value["record"] in _RECORDS:
        cls = _RECORDS[value["record"]]
        if set(value["fields"]) != {field.name for field in fields(cls)}:
            raise ValueError("Durable RPC record fields do not match its schema")
        return cls(**{key: _decode(item) for key, item in value["fields"].items()})
    raise ValueError("Unknown durable RPC record")


def _message(payload):
    data = dt.canonical_json(payload).encode() + b"\n"
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Durable RPC message exceeds the size limit")
    return data


class DurableStoreClient:
    """Nonblocking client; an ambiguous result is never interpreted as success."""

    def __init__(self, socket_path: str, *, timeout: float = 30):
        self.socket_path = socket_path
        self.timeout = timeout

    async def call(self, method: str, *args, **kwargs):
        payload = _message(
            {
                "version": PROTOCOL_VERSION,
                "method": method,
                "args": _encode(args),
                "kwargs": _encode(kwargs),
            }
        )
        try:
            async with asyncio.timeout(self.timeout):
                reader, writer = await asyncio.open_unix_connection(
                    self.socket_path, limit=MAX_MESSAGE_BYTES
                )
                try:
                    writer.write(payload)
                    await writer.drain()
                    data = await reader.readline()
                finally:
                    writer.close()
                    await writer.wait_closed()
                response = json.loads(data)
                if response.get("version") != PROTOCOL_VERSION:
                    raise dt.StoreUnavailable(
                        "Unsupported durable RPC response version"
                    )
                if "error" in response:
                    error = response["error"]
                    cls = _ERRORS.get(error["type"], dt.StoreUnavailable)
                    raise cls(error["message"])
                return _decode(response["result"])
        except (OSError, TimeoutError, EOFError, json.JSONDecodeError, KeyError) as exc:
            raise dt.StoreUnavailable(
                "Durable ledger did not confirm the operation; retry with the same idempotency key"
            ) from exc


def _collect(database, retention, artifacts):
    with SQLiteSessionStore(database, retention=retention) as store:
        store.collect_retention()
        if artifacts is not None:
            candidates = artifacts.sweep_candidates(store.boundary_state_roots())
            if not candidates:
                return {"orphan_bytes": 0, "staging_bytes": 0}
            with artifacts.maintenance() as acquired:
                if acquired:
                    # Recheck references while uploads and publication are
                    # excluded. Files made unreachable since the scan can
                    # wait for the next collection.
                    return artifacts.sweep(
                        candidates,
                        store.boundary_state_roots(),
                        now=time(),
                        grace=retention.grace_seconds,
                    )
    return None


def _publish_checkpoint(store, artifacts, key, checkpoint, *, attempt_id):
    lease = nullcontext(True) if artifacts is None else artifacts.read_lease()
    with lease as acquired:
        if not acquired:
            raise dt.StoreUnavailable("Checkpoint collection is in progress")
        if artifacts is not None and not all(
            artifacts.contains(
                checkpoint.prefix_identity, checkpoint.compatibility_fingerprint, ref
            )
            for ref in checkpoint.component_refs
        ):
            raise dt.StoreUnavailable("Private checkpoint objects are unavailable")
        store.publish_checkpoint(
            key,
            checkpoint,
            attempt_id=attempt_id,
            hold_rank_publication=artifacts is not None,
        )


async def serve(
    database: str,
    socket_path: str,
    *,
    stop: asyncio.Event | None = None,
    retention: RetentionPolicy = RetentionPolicy(),
    checkpoint_dir: str | None = None,
    gc_interval: float = 60,
):
    if not isfinite(gc_interval) or gc_interval <= 0:
        raise ValueError("Retention collection interval must be finite and positive")
    socket_file = Path(socket_path)
    artifacts = FileBoundaryArtifacts(checkpoint_dir) if checkpoint_dir else None
    file_usage = {"orphan_bytes": 0, "staging_bytes": 0}
    # Keep the lock inode after exit: unlinking it could let two owners acquire
    # different inodes for the same socket/database on a concurrent restart.
    with ExitStack() as locks:
        # Lock both identities: a second socket must not create another owner
        # for the same database, nor replace a live service's socket.
        for path in (
            str(Path(database).resolve()) + ".service.lock",
            str(socket_file) + ".lock",
        ):
            lock = locks.enter_context(open(path, "a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if artifacts is not None:
            locks.enter_context(artifacts.own_catalog(database))
        if socket_file.exists() or socket_file.is_symlink():
            if not stat.S_ISSOCK(socket_file.lstat().st_mode):
                raise ValueError("Refusing to replace a non-socket IPC path")
            socket_file.unlink()
        with SQLiteSessionStore(database, retention=retention) as store:

            async def handle(reader, writer):
                try:
                    async with asyncio.timeout(30):
                        payload = json.loads(await reader.readline())
                    if (
                        set(payload) != {"version", "method", "args", "kwargs"}
                        or payload["version"] != PROTOCOL_VERSION
                    ):
                        raise ValueError("Unsupported durable RPC envelope")
                    method = payload["method"]
                    if method == "health":
                        result = {
                            "pid": os.getpid(),
                            "schema_version": store.SCHEMA_VERSION,
                        }
                    elif method == "retention_usage":
                        result = {**store.retention_usage(), **file_usage}
                    elif method == "publish_checkpoint":
                        result = _publish_checkpoint(
                            store,
                            artifacts,
                            *_decode(payload["args"]),
                            **_decode(payload["kwargs"]),
                        )
                    elif method in _METHODS:
                        # Intentionally synchronous in this dedicated process.
                        # No await can interleave another call within a transaction.
                        result = _METHODS[method](
                            store,
                            *_decode(payload["args"]),
                            **_decode(payload["kwargs"]),
                        )
                    else:
                        raise ValueError("Unknown durable RPC operation")
                    response = {"version": PROTOCOL_VERSION, "result": _encode(result)}
                except Exception as exc:
                    known = type(exc).__name__ in _ERRORS
                    response = {
                        "version": PROTOCOL_VERSION,
                        "error": {
                            "type": type(exc).__name__ if known else "StoreUnavailable",
                            "message": str(exc)
                            if known
                            else "Durable ledger operation failed",
                        },
                    }
                try:
                    writer.write(_message(response))
                    await writer.drain()
                except (OSError, ValueError):
                    pass  # A disconnected caller must resolve the outcome by its stable key.
                finally:
                    writer.close()
                    with suppress(OSError):
                        await writer.wait_closed()

            server = await asyncio.start_unix_server(
                handle, path=socket_path, limit=MAX_MESSAGE_BYTES
            )
            os.chmod(socket_path, 0o600)
            stopping = stop if stop is not None else asyncio.Event()
            loop = asyncio.get_running_loop()
            if stop is None:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    loop.add_signal_handler(sig, stopping.set)

            async def collect_periodically():
                while not stopping.is_set():
                    try:
                        result = await asyncio.to_thread(
                            _collect, database, retention, artifacts
                        )
                        if result is not None:
                            file_usage.update(result)
                    except Exception:
                        logger.exception("Durable session retention collection failed")
                    with suppress(TimeoutError):
                        await asyncio.wait_for(stopping.wait(), gc_interval)

            maintenance = asyncio.create_task(collect_periodically())
            try:
                async with server:
                    await stopping.wait()
            finally:
                stopping.set()
                server.close()
                await server.wait_closed()
                await maintenance
                socket_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--required-history-max-bytes", type=int)
    parser.add_argument("--metadata-max-branches", type=int)
    parser.add_argument("--checkpoint-max-bytes", type=int)
    parser.add_argument("--checkpoint-max-count", type=int)
    parser.add_argument("--checkpoint-ttl-seconds", type=float)
    parser.add_argument("--retention-grace-seconds", type=float, default=300)
    parser.add_argument("--gc-interval-seconds", type=float, default=60)
    args = parser.parse_args()
    retention = RetentionPolicy(
        required_history_max_bytes=args.required_history_max_bytes,
        metadata_max_branches=args.metadata_max_branches,
        checkpoint_max_bytes=args.checkpoint_max_bytes,
        checkpoint_max_count=args.checkpoint_max_count,
        checkpoint_ttl_seconds=args.checkpoint_ttl_seconds,
        grace_seconds=args.retention_grace_seconds,
    )
    asyncio.run(
        serve(
            args.database,
            args.socket,
            retention=retention,
            checkpoint_dir=args.checkpoint_dir,
            gc_interval=args.gc_interval_seconds,
        )
    )


if __name__ == "__main__":
    main()
