"""Several Mooncake pools behind the interface of one client."""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

# Lookups, loads and offloads run at once. A thread starts only when none is idle.
_MAX_THREADS_PER_SHARD = 8


@dataclass(frozen=True)
class MooncakeShard:
    """One pool: a master, its metadata server and the NICs that reach it."""

    master_server_address: str
    metadata_server: str
    device_name: str = ""

    def __post_init__(self):
        for name in ("master_server_address", "metadata_server"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Mooncake shard {name} must be a non-empty string")
        if not isinstance(self.device_name, str):
            raise ValueError("Mooncake shard device_name must be a string")


def parse_shards(value: Any) -> tuple[MooncakeShard, ...]:
    if value is None:
        return ()
    if (
        not isinstance(value, (list, tuple))
        or not value
        or not all(isinstance(shard, Mapping) for shard in value)
    ):
        raise ValueError("Mooncake shards must be a non-empty list of objects")
    try:
        shards = tuple(MooncakeShard(**shard) for shard in value)
    except TypeError as error:
        raise ValueError(f"Invalid Mooncake shard: {error}") from error
    masters = {shard.master_server_address for shard in shards}
    if len(masters) != len(shards):
        raise ValueError("Mooncake shards must have different masters")
    return shards


class ShardedMooncakeClient:
    """Spreads keys over independent Mooncake clients.

    A segment takes page-table entries on every NIC it is registered with, and NICs
    of different rails may not reach each other. With one pool per NIC, a segment is
    registered once and every rank still reads all of it.

    The shard follows from the key alone, so all ranks need the same shard order.
    """

    def __init__(self, clients: Sequence[Any]):
        self.clients = list(clients)
        self._executor = ThreadPoolExecutor(
            _MAX_THREADS_PER_SHARD * len(self.clients),
            thread_name_prefix="mooncake-shard",
        )

    def _shard_of(self, key: str) -> int:
        return zlib.crc32(key.encode()) % len(self.clients)

    def _batch(self, method: str, keys, *columns, config=None):
        """Call ``method`` on every shard that owns some of ``keys``, all at once.

        ``columns`` hold one entry per key, as does the returned list. A shard that
        fails as a whole (no list) fails the batch.
        """
        rows_by_shard: list[list[int]] = [[] for _ in self.clients]
        for row, key in enumerate(keys):
            rows_by_shard[self._shard_of(key)].append(row)

        def call(client, rows):
            args = [[column[row] for row in rows] for column in (keys, *columns)]
            if config is not None:
                args.append(_config_for_rows(config, rows))
            return getattr(client, method)(*args)

        parts = [part for part in zip(self.clients, rows_by_shard) if part[1]]
        futures = [self._executor.submit(call, *part) for part in parts]
        # The buffers stay in use until every shard is done, also after an error.
        wait(futures)
        merged: list = [None] * len(keys)
        for future, (_, rows) in zip(futures, parts):
            results = future.result()
            if results is None or isinstance(results, int):
                return results
            for row, result in zip(rows, results, strict=True):
                merged[row] = result
        return merged

    def register_buffer(self, ptr: int, size: int) -> int:
        for client in self.clients:
            result = client.register_buffer(ptr, size)
            if result:
                return result
        return 0

    def remove_all(self) -> None:
        for client in self.clients:
            client.remove_all()

    def batch_is_exist(self, keys):
        return self._batch("batch_is_exist", keys)

    def batch_probe_key(self, keys):
        return self._batch("batch_probe_key", keys)

    def batch_get_into(self, keys, ptrs, sizes):
        return self._batch("batch_get_into", keys, ptrs, sizes)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        return self._batch("batch_get_into_multi_buffers", keys, ptrs, sizes)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        return self._batch(
            "batch_get_into_multi_buffer_ranges", keys, ptrs, sizes, offsets
        )

    def batch_get_session_start(self, keys):
        return self._batch("batch_get_session_start", keys)

    def batch_get_session_end(self, keys):
        return self._batch("batch_get_session_end", keys)

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        return self._batch("batch_put_from", keys, ptrs, sizes, config=config)

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config=None):
        return self._batch(
            "batch_put_from_multi_buffers", keys, ptrs, sizes, config=config
        )


def _config_for_rows(config, rows: list[int]):
    """``config``, with its session id per key cut down to the keys of ``rows``."""
    session_ids = getattr(config, "session_ids", None)
    if not session_ids:
        return config
    shard_config = type(config)()
    for name in ("replica_num", "dfs_replica_num"):
        if hasattr(config, name):
            setattr(shard_config, name, getattr(config, name))
    shard_config.session_ids = [session_ids[row] for row in rows]
    return shard_config
