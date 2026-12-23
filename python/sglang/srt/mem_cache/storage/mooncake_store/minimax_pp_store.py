"""Per-stage RDMA data paths, with parallel metadata probes on the PP head.

The head has no DSpark pool. A local-only existence check would silently
accept a target prefix after the last stage had evicted its draft state.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

logger = logging.getLogger(__name__)


class PipelineWaits:
    """Aggregate exposed scheduler waits without logging request contents."""

    def __init__(self, rank):
        self.rank = rank
        self.totals = {}

    def record(self, phase, seconds):
        count, total = self.totals.get(phase, (0, 0.0))
        self.totals[phase] = count + 1, total + seconds
        if count == 0 or (count + 1) % 128 == 0:
            self._log(phase)

    def _log(self, phase):
        n, total = self.totals[phase]
        logger.info(
            "M31_PP_WAIT stage=%d phase=%s n=%d cumulative_ms=%.3f mean_ms=%.3f",
            self.rank, phase, n, total * 1000, total * 1000 / n,
        )

    def report(self):
        for phase in self.totals:
            self._log(phase)


def configure_stage(config, *, pp_rank, pp_size, tp_size):
    """Select the data master by pipeline stage, not TP rank (always zero)."""
    pools = config.pop("m31_pp_store_pools", None)
    if pools is None:
        return None
    if (pp_size, tp_size) != (4, 1) or not 0 <= pp_rank < 4:
        raise ValueError("m31_pp_store_pools requires PP4 x TP1 prefill")
    if not isinstance(pools, list) or len(pools) != pp_size:
        raise ValueError("One Mooncake pool per PP stage is required")
    for pool in pools:
        if not isinstance(pool, dict) or set(pool) != {"master", "metadata", "device"}:
            raise ValueError("Each stage needs master, metadata and device")
        if not all(isinstance(x, str) and x.strip() for x in pool.values()):
            raise ValueError("Empty Mooncake endpoint or device")
    for key in ("master", "metadata", "device"):
        if len({p[key] for p in pools}) != pp_size:
            raise ValueError(f"Duplicate Mooncake stage {key}")
    local = pools[pp_rank]
    config.update(
        master_server_address=local["master"],
        metadata_server=local["metadata"],
        device_name=local["device"],
        global_segment_size=0,
        protocol="rdma",
    )
    logger.info("M3.1 PP stage %d Store %s on %s", pp_rank, local["master"], local["device"])
    return pools


class PipelineStores:
    """PP0 owns the local data client plus lightweight remote metadata clients."""

    def __init__(
        self, storage, pools, suffixes, *, make_client=None, draft_ring=False, waits=None
    ):
        if len(pools) != 4 or len(suffixes) != len(pools):
            raise ValueError("Missing stage suffixes for four-pool lookup")
        if make_client is None:
            from mooncake.store import MooncakeDistributedStore

            make_client = MooncakeDistributedStore
        self._storage = storage
        self._waits = waits
        self._probes = [storage._batch_exist]
        self._suffixes = []
        for stage, mapping in enumerate(suffixes):
            names = {str(k) for k in mapping}
            required = {"kv", "indexer"}
            if stage == len(suffixes) - 1 and not draft_ring:
                required.add("draft")
            if names != required:
                raise ValueError(f"Invalid MiniMax pool layout on PP{stage}: {names}")
            # Same naming as MooncakeStore._get_hybrid_page_component_keys
            # for DevicePoolEntry, one packed object per page and component.
            self._suffixes.append(tuple(
                f"_{suffix}_{'k' if name == 'kv' else name}"
                for name, suffix in mapping.items()
            ))
        with ExitStack() as stack:
            for pool in pools[1:]:
                client = make_client()
                stack.callback(client.close)
                rc = client.setup(
                    storage.config.local_hostname, pool["metadata"], 0, 0,
                    "tcp", "", pool["master"],
                )
                if rc != 0:
                    raise RuntimeError(f"Failed to connect to PP metadata master: {rc}")
                self._probes.append(client.batch_is_exist)
            self._workers = stack.enter_context(
                ThreadPoolExecutor(max_workers=len(pools), thread_name_prefix="pp-store")
            )
            self._stack = stack.pop_all()

    def probe_draft(self, keys):
        # Acquire the last stage's lease before PP0 freezes the hit.
        if self._waits is None:
            return self._probes[-1](self._storage._tag_keys(keys))
        start = time.perf_counter()
        try:
            return self._probes[-1](self._storage._tag_keys(keys))
        finally:
            self._waits.record("draft_probe", time.perf_counter() - start)

    def _probe(self, stage, pages):
        # Bound the RPC size even when many million-token requests arrive together.
        present = bytearray([1]) * len(pages)
        for offset in range(0, len(pages), 2048):
            batch = pages[offset:offset + 2048]
            keys = self._storage._tag_keys([
                page + suffix for suffix in self._suffixes[stage] for page in batch
            ])
            flags = self._probes[stage](keys)
            if len(flags) != len(keys):
                raise RuntimeError("Truncated Mooncake PP lookup")
            for i, flag in enumerate(flags):
                if flag != 1:
                    present[offset + i % len(batch)] = 0
        return present

    def lookup(self, page_batches):
        """A hole ends only its own request's contiguous prefix."""
        pages = [p for group in page_batches for p in group]
        if not pages:
            return [[] for _ in page_batches]
        if self._waits is not None:
            start = time.perf_counter()
        futures = [self._workers.submit(self._probe, stage, pages)
                   for stage in range(len(self._probes))]
        try:
            hits = [f.result() for f in futures]
        except Exception:
            # Never restore a page without consensus. Do not accumulate pending
            # work against a slow master when a different master is unavailable.
            for f in futures:
                f.exception()
            logger.exception("Mooncake PP lookup failed, recomputing the prefix")
            return [[] for _ in page_batches]
        finally:
            if self._waits is not None:
                self._waits.record("target_probe", time.perf_counter() - start)
        output = []
        offset = 0
        for group in page_batches:
            end = offset + len(group)
            for stage_hits in hits:
                hole = stage_hits.find(b"\x00", offset, end)
                if hole >= 0:
                    end = hole
            output.append(list(range(1, end - offset + 1)))
            offset += len(group)
        return output

    def close(self):
        self._stack.close()
