"""Per-stage RDMA data paths, with parallel metadata probes on the PP head.

The head has no DSpark pool. A local-only existence check would silently
accept a target prefix after the last stage had evicted its draft state.
"""

import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

logger = logging.getLogger(__name__)


class StoreObserver:
    """Scheduler-side totals with sampled host latency. No additional RPCs."""

    @classmethod
    def configure(cls, config, rank, pools, mode):
        every = config.pop("m31_pp_sample_every", 0)
        if type(every) is not int or every < 0:
            raise ValueError("m31_pp_sample_every must be a nonnegative integer")
        if not every:
            return None
        if pools is None or mode != "layer_wise":
            raise ValueError("Store observation requires four layer-wise stores")
        return cls(rank, every)

    def __init__(self, rank, every):
        self.rank = rank
        self.every = every
        self.totals = {}

    def start(self, phase):
        n = self.totals.get(phase, {}).get("calls", 0)
        return time.perf_counter_ns() if n % self.every == 0 else None

    def record(self, phase, start=None, **counts):
        if phase not in self.totals:
            self.totals[phase] = Counter()
        total = self.totals[phase]
        total.update(counts)
        if start is not None:
            elapsed = (time.perf_counter_ns() - start) // 1000
            total["samples"] += 1
            total["sample_us"] += elapsed
            total["max_us"] = max(total["max_us"], elapsed)
        total["calls"] += 1
        if (total["calls"] - 1) % self.every == 0:
            self._log(phase, total)

    def _log(self, phase, total):
        logger.info(
            "M31_PP_STORE stage=%d phase=%s %s",
            self.rank,
            phase,
            " ".join(f"{k}={v}" for k, v in total.items()),
        )

    def report(self):
        for phase, total in self.totals.items():
            self._log(phase, total)

    def admission(self, req):
        # First admissions only. Continuation chunks retain their own slots.
        frozen = req.external_cache_hit_length or 0
        start = req.external_cache_store_start
        admitted = req.prefix_len
        loaded = req.host_loaded_length
        lost = max(0, frozen - admitted)
        # A draft cap can reduce the frozen prefix to or below the old device
        # anchor. In that case none of the frozen tokens relied on the Store.
        has_tail = start is not None and frozen > start
        anchor_lost = has_tail and admitted - loaded < start and lost > 0
        tail_lost = min(lost, frozen - start) if anchor_lost else 0
        # Loaded in place of a device prefix that was evicted since arrival.
        resident = min(frozen if start is None else start, admitted)
        reloaded = max(0, resident - (admitted - loaded))
        self.record(
            "admit",
            frozen=frozen,
            admitted=admitted,
            loaded=loaded,
            lost=lost,
            lost_device=lost if not has_tail else 0,
            lost_anchor=lost if anchor_lost else 0,
            lost_anchor_tail=tail_lost,
            anchor_losses=int(anchor_lost),
            reloaded=reloaded,
            reloads=int(reloaded > 0),
            checkpoint=int(bool(req.m31_draft_restore_tokens)),
        )
        sample = getattr(req, "_m31_boundary_sample", None)
        if sample is not None and sample.target is not None:
            req._m31_boundary_sample = None
            self._boundary(sample, frozen, admitted, start, tail_lost)

    def _boundary(self, sample, frozen, admitted, start, tail_lost):
        # Earlier images are known from the same lease probe. They overlap the
        # observed target at arrival, but may expire before actual admission.
        target = sample.target
        latest = sample.images[-1] if sample.images else 0
        usable = max((end for end in sample.images if end <= target), default=0)
        earlier = max(0, usable - frozen)
        selected_earlier = latest > target and usable == frozen > sample.safe
        # No image means the target probe stopped at safe. Beyond that we
        # cannot distinguish a resident prefix from a miss without another RPC.
        upper = (
            max(0, sample.ceiling - sample.safe)
            if not latest and target == sample.safe
            else 0
        )
        self.record(
            "boundary",
            absent=int(not latest),
            absent_capped=int(upper > 0),
            absent_cap_upper=upper,
            beyond_target=int(latest > target),
            clipped=max(0, target - frozen),
            earlier=int(earlier > 0),
            earlier_tokens=earlier,
            selected_earlier=int(selected_earlier),
            selected_tokens=frozen - sample.safe if selected_earlier else 0,
        )
        if (self.totals["boundary"]["calls"] - 1) % self.every == 0:
            logger.info(
                "M31_PP_BOUNDARY ceiling=%d safe=%d latest=%d target=%d usable=%d "
                "frozen=%d admitted=%d anchor=%s tail_lost=%d absent_cap_upper=%d",
                sample.ceiling, sample.safe, latest, target, usable,
                frozen, admitted, start, tail_lost, upper,
            )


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
        self,
        storage,
        pools,
        suffixes,
        *,
        make_client=None,
        draft_ring=False,
        waits=None,
        observer=None,
    ):
        if len(pools) != 4 or len(suffixes) != len(pools):
            raise ValueError("Missing stage suffixes for four-pool lookup")
        if make_client is None:
            from mooncake.store import MooncakeDistributedStore

            make_client = MooncakeDistributedStore
        self._storage = storage
        self._waits = waits
        self._observer = observer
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
        observer = self._observer
        if self._waits is None and observer is None:
            return self._probes[-1](self._storage._tag_keys(keys))
        stamp = observer.start("draft") if observer is not None else None
        if self._waits is not None:
            start = time.perf_counter()
        found = None
        try:
            found = self._probes[-1](self._storage._tag_keys(keys))
            return found
        finally:
            if self._waits is not None:
                self._waits.record("draft_probe", time.perf_counter() - start)
            if observer is not None:
                valid = (
                    found is not None
                    and len(found) == len(keys)
                    and all(flag in (0, 1) for flag in found)
                )
                hit = valid and any(flag == 1 for flag in found)
                observer.record(
                    "draft",
                    stamp,
                    hit=int(hit),
                    miss=int(valid and not hit),
                    error=int(not valid),
                )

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
        observer = self._observer
        stamp = observer.start("target") if observer is not None else None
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
            if observer is not None:
                observer.record("target", stamp, errors=1, error_pages=len(pages))
            return [[] for _ in page_batches]
        finally:
            if self._waits is not None:
                self._waits.record("target_probe", time.perf_counter() - start)
        output = []
        offset = 0
        if observer is not None:
            counts = Counter()
        for group in page_batches:
            end = offset + len(group)
            for stage_hits in hits:
                hole = stage_hits.find(b"\x00", offset, end)
                if hole >= 0:
                    end = hole
            output.append(list(range(1, end - offset + 1)))
            if observer is not None and len(group):
                counts["requests"] += 1
                counts["hit_pages"] += end - offset
                if end == offset + len(group):
                    counts["full"] += 1
                else:
                    counts["zero" if end == offset else "partial"] += 1
                    # One boundary can be missing on several stages.
                    for rank, present in enumerate(hits):
                        counts[f"gap{rank}"] += int(not present[end])
            offset += len(group)
        if observer is not None:
            observer.record("target", stamp, pages=len(pages), **counts)
        return output

    def close(self):
        self._stack.close()
