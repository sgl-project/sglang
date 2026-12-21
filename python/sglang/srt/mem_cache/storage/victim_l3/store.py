"""HiCache storage backend "victim_l3": host KV pages kept in decode-node DRAM.

Prefill side. HiCache writes host pages here through its normal storage backup:
batch_set_v1 for KV pages, and batch_set_v2 for sidecar pools such as Mamba state.
With ``--hicache-storage-backup-policy on_host_evict``,
that write covers the host leaves host eviction takes next,
so the tier holds what host memory drops rather than a second copy of it.
HiCache keeps those host pages locked until the write returns.
A write copies the objects into pinned staging,
writes them with RDMA into this rank's blocks of lender memory,
and then publishes them in an in-process index.
When the blocks run out, the least recently used writes are dropped.

Reads go through HiCache's prefetch path:
``batch_exists_v2``, then ``batch_get_v1`` / ``batch_get_v2`` into host pages.
A transfer error or a fingerprint mismatch reads as a miss,
so the prefix is recomputed.

Decode side: lender processes (``lender.py``) allocate host memory on each socket,
register it with their RDMA devices,
and publish themselves in a registry directory that the prefill ranks read.
"""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import logging
import os
import socket
import threading
import time
from typing import List, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.storage.victim_l3.config import VictimL3Config
from sglang.srt.mem_cache.storage.victim_l3.index import (
    BLOCK_BYTES,
    BlockArena,
    OpIndex,
    Pacer,
    Segment,
)
from sglang.srt.mem_cache.storage.victim_l3.registry import (
    LenderInfo,
    claim_slot,
    read_lenders,
    release_slot,
    route_ip,
)
from sglang.srt.mem_cache.storage.victim_l3.transport import (
    MooncakeVictimTransport,
    VictimTransport,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_KV = str(PoolName.KV)

_FP_EDGE = 64
_FP_W = np.random.default_rng(0x5EED1E55).integers(
    1, 1 << 63, size=2 * _FP_EDGE, dtype=np.uint64
) | np.uint64(1)


def _key_hashes(keys, salt: int) -> np.ndarray:
    h = np.fromiter((hash(k) for k in keys), dtype=np.int64, count=len(keys))
    return h.view(np.uint64) ^ np.uint64(salt & 0xFFFF_FFFF_FFFF_FFFF)


def _fingerprints(
    buf: np.ndarray, offs: np.ndarray, size: int, key_hashes: np.ndarray
) -> np.ndarray:
    """uint32 identity check of the objects buf[off : off + size]:
    their first and last bytes mixed with their key and size.
    The writer and the reader of an object are the same process, so hash() agrees."""
    k = min(_FP_EDGE, size)
    cols = np.arange(k, dtype=np.int64)
    head = buf[offs[:, None] + cols].astype(np.uint64)
    tail = buf[offs[:, None] + (size - k) + cols].astype(np.uint64)
    h = (head * _FP_W[:k]).sum(axis=1) + (tail * _FP_W[_FP_EDGE : _FP_EDGE + k]).sum(
        axis=1
    )
    h ^= key_hashes ^ np.uint64(size)
    h ^= h >> np.uint64(29)
    return (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _coalesce(comps) -> list:
    """(ptr, size) runs with adjacent ones merged."""
    out = []
    for p, z in comps:
        p, z = int(p), int(z)
        if out and out[-1][0] + out[-1][1] == p:
            out[-1][1] += z
        else:
            out.append([p, z])
    return out


def _parallel_copy(pairs, executor, nworkers: int, min_split: int = 8 << 20) -> None:
    """memmove every (dst, src, nbytes); ctypes releases the GIL,
    so large batches are split across the executor's threads."""
    total = sum(n for _, _, n in pairs)
    if executor is None or total < min_split:
        for dst, src, n in pairs:
            ctypes.memmove(dst, src, n)
        return
    target = max(min_split, total // nworkers)
    chunks, cur, cur_b = [], [], 0
    for dst, src, n in pairs:
        off = 0
        while off < n:  # split single large objects (states) too
            take = min(n - off, target - cur_b)
            cur.append((dst + off, src + off, take))
            cur_b += take
            off += take
            if cur_b >= target:
                chunks.append(cur)
                cur, cur_b = [], 0
    if cur:
        chunks.append(cur)

    def run(chunk):
        for d, s, k in chunk:
            ctypes.memmove(d, s, k)

    list(executor.map(run, chunks))


def _server_rank_count() -> int:
    # The storage config's tp_size is the attention TP size under DP attention,
    # so count from the server's widths; attention CP ranks are among the TP ranks.
    parallel = get_parallel()
    return parallel.dp_size * parallel.tp_size * parallel.pp_size


def _alloc_staging(nbytes: int) -> torch.Tensor:
    pin = torch.cuda.is_available()
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)


class VictimL3Storage(HiCacheStorage):
    """HiCache storage backend for the decode-node DRAM tier.

    Each rank writes into its own slice of every lender and keeps its own index,
    so every rank backs up its pages, MLA ranks included.
    """

    requires_rank_local_backup = True
    rank_keyed_mha_drafts = True

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        *,
        transport: Optional[VictimTransport] = None,
        lenders: Optional[list[LenderInfo]] = None,
        slot: Optional[int] = None,
    ):
        self.cfg = storage_config
        self.conf = c = VictimL3Config.from_extra_config(storage_config.extra_config)
        self.pacer = Pacer(rate_bps=c.put_mbps_cap * 1e6, burst_s=c.pace_burst_s)
        self.chunk_bytes = max(BLOCK_BYTES, c.chunk_mib << 20)

        # The index and arena are shared by the backup and prefetch threads.
        self._ix_lock = threading.Lock()
        self._put_lock = threading.Lock()
        self._ix: Optional[OpIndex] = None
        self.arena: Optional[BlockArena] = None
        self.registered_pools: dict = {}
        self._obj_bytes: dict[str, int] = {}
        self._stats: collections.Counter = collections.Counter()
        self._errors_logged = 0
        self._disabled_reason: Optional[str] = None
        self._get_threads = max(1, c.copy_threads)
        self._get_executor = (
            concurrent.futures.ThreadPoolExecutor(
                self._get_threads, thread_name_prefix="victim-l3-get"
            )
            if c.copy_threads > 1
            else None
        )
        self.segments: list[Segment] = []
        self._seg_ok = np.zeros(0, dtype=bool)
        self._next_revive = 0.0
        self.transport = transport
        self.capacity = 0
        self.path_split = "off"
        self.slot: Optional[int] = None
        self.sharers = 0
        # Set only when this rank claimed its slot in the registry itself.
        self._claim_ident: Optional[str] = None

        try:
            self._connect(lenders=lenders, slot=slot)
        except Exception as e:  # noqa: BLE001  (fail soft: no tier)
            self._disabled_reason = f"connect failed: {e!r}"
        if self._disabled_reason is None:
            self.path_split = self._check_path_split()
            if self.path_split.startswith("SHARED"):
                self._disabled_reason = (
                    f"P->D and L3 would share a path ({self.path_split})"
                )
        self._setup_staging()
        if self._disabled_reason is None:
            self.arena = BlockArena(self.segments)
            self._seg_ok = np.ones(max(s.idx for s in self.segments) + 1, dtype=bool)
            self._ix = OpIndex(self.arena.n)
        else:
            logger.error(
                "victim_l3 disabled (%s); prefill runs without it",
                self._disabled_reason,
            )

    @property
    def enabled(self) -> bool:
        return self._disabled_reason is None

    # Setup

    def _setup_staging(self) -> None:
        on = self._disabled_reason is None
        self._put_stage = _alloc_staging(
            (self.conf.put_staging_mib << 20) if on else 4096
        )
        self._get_stage = _alloc_staging(
            (self.conf.get_staging_mib << 20) if on else 4096
        )
        self._put_np = self._put_stage.numpy()
        self._get_np = self._get_stage.numpy()
        self._get_lock = threading.Lock()
        if not on:
            return
        try:
            for t in (self._put_stage, self._get_stage):
                self.transport.register(ptr=t.data_ptr(), size=t.numel())
        except Exception as e:  # noqa: BLE001
            self._disabled_reason = f"staging registration failed: {e!r}"

    def _check_path_split(self) -> str:
        """Describe the P->D and L3 paths;
        "SHARED ..." when the L3 device is one of the named P->D devices,
        and the tier then stays off unless allowed.
        With no P->D devices named there is nothing to compare:
        a server without PD disaggregation has no P->D transfer,
        and a prefill server that wants the check names its devices in pd_devices."""
        dev = self.transport.device
        if os.environ.get("MC_FORCE_MNNVL", "0") == "1":
            return f"pd=mnnvl l3=rdma:{dev}"
        pd = list(self.conf.pd_devices)
        if not pd:
            return f"pd=unnamed l3=rdma:{dev}"
        why = f"pd=rdma:{','.join(pd)} l3=rdma:{dev}"
        if dev not in pd:
            return why
        if self.conf.allow_shared_path:
            return f"{why} (shared, allowed)"
        return f"SHARED {why}"

    def _rank_ident(self) -> str:
        c = self.cfg
        return (
            f"{socket.gethostname()} pid={os.getpid()} tp={c.tp_rank}/{c.tp_size} "
            f"pp={c.pp_rank}/{c.pp_size} dp={c.dp_rank} cp={c.attn_cp_rank}"
        )

    def _wait_for_lenders(self) -> list[LenderInfo]:
        c = self.conf
        deadline = time.time() + c.wait_s
        lenders = read_lenders(c.registry)
        while len(lenders) < c.lenders and time.time() < deadline:
            time.sleep(5)
            lenders = read_lenders(c.registry)
        if len(lenders) < c.lenders:
            logger.warning(
                "victim_l3: %d of %d lenders registered after %.0f s; using those",
                len(lenders),
                c.lenders,
                c.wait_s,
            )
        if not lenders:
            raise RuntimeError("no lender registered")
        return lenders

    def _connect(
        self, lenders: Optional[list[LenderInfo]], slot: Optional[int]
    ) -> None:
        c = self.conf
        sharers = c.sharers or _server_rank_count()
        if lenders is None:
            if not c.registry:
                raise RuntimeError("victim_l3.registry is not set")
            lenders = self._wait_for_lenders()
        if slot is None:
            self._claim_ident = self._rank_ident()
            slot = claim_slot(
                registry=c.registry, sharers=sharers, ident=self._claim_ident
            )
        self.slot, self.sharers = slot, sharers
        if self.transport is None:
            gpu = torch.cuda.current_device() if torch.cuda.is_available() else 0
            device = self._pick_device(local_gpu=gpu, lenders=lenders)
            local_ip = c.local_ip or route_ip(lenders[0].ip)
            self.transport = MooncakeVictimTransport(local_ip=local_ip, device=device)
        device = self.transport.device
        for lender in lenders:
            session = lender.engines.get(device)
            if session is None:
                logger.warning(
                    "victim_l3: lender %s/%s has no engine on %s; skipped",
                    lender.host,
                    lender.socket,
                    device,
                )
                continue
            per = ((lender.size - lender.reserved) // sharers) & ~4095
            start = lender.base + lender.reserved + slot * per
            self.segments.append(
                Segment(
                    idx=len(self.segments),
                    lender=f"{lender.host}:{lender.socket}",
                    session=session,
                    base=start,
                    length=per,
                    token_addr=lender.base,
                    token=bytes.fromhex(lender.token),
                )
            )
        if not self.segments:
            raise RuntimeError(f"no lender reachable on device {device}")
        self.capacity = sum(s.length for s in self.segments)

    def _pick_device(self, local_gpu: int, lenders: list[LenderInfo]) -> str:
        if self.conf.rank_devices:
            devs = self.conf.rank_devices
            return devs[local_gpu % len(devs)]
        gpus = self.conf.gpus_per_node or max(1, torch.cuda.device_count())
        if not 0 <= local_gpu < gpus:
            raise ValueError(
                f"victim_l3: GPU {local_gpu} is outside gpus_per_node={gpus}; "
                "set gpus_per_node to the GPUs on this node, or set rank_devices"
            )
        devs = sorted(lenders[0].engines)
        return devs[(local_gpu * len(devs)) // gpus]

    # Host pools

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        self.registered_pools.setdefault(_KV, mem_pool_host)

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        name = str(host_pool_name)
        if name != _KV or name not in self.registered_pools:
            self.registered_pools[name] = host_pool

    def on_host_pools_registered(self) -> None:
        logger.info(
            "victim_l3 engaged: tp=%d/%d pp=%d/%d slot=%s/%s device=%s segments=%d "
            "capacity=%.1f GiB pools=%s paths=%s%s",
            self.cfg.tp_rank,
            self.cfg.tp_size,
            self.cfg.pp_rank,
            self.cfg.pp_size,
            self.slot,
            self.sharers,
            self.transport.device if self.transport is not None else None,
            len(self.segments),
            self.capacity / 2**30,
            sorted(self.registered_pools),
            self.path_split,
            f" DISABLED: {self._disabled_reason}" if self._disabled_reason else "",
        )

    # Writes (HiCache's backup thread; the host pages stay locked meanwhile)

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self._put(pool_name=_KV, keys=list(keys), host_indices=host_indices)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        out = {}
        for t in transfers:
            keys = list(t.keys or [])
            if t.host_indices is None or not keys:
                out[t.name] = [False] * len(keys)
                continue
            out[t.name] = self._put(
                pool_name=str(t.name), keys=keys, host_indices=t.host_indices
            )
        return out

    def _put(
        self, pool_name: str, keys: List[str], host_indices: torch.Tensor
    ) -> List[bool]:
        """Store each key's object of this pool;
        True for keys the tier holds afterwards.
        Keys it already holds are not written again."""
        result = [False] * len(keys)
        pool = self.registered_pools.get(pool_name)
        if self._disabled_reason is not None or pool is None or not keys:
            return result
        self._maybe_revive()
        try:
            with self._put_lock:
                self._put_locked(
                    pool_name=pool_name,
                    pool=pool,
                    keys=keys,
                    host_indices=host_indices,
                    result=result,
                )
        except Exception:  # noqa: BLE001
            self._note_error("put")
        return result

    def _put_locked(self, pool_name, pool, keys, host_indices, result) -> None:
        idx = host_indices.reshape(-1)
        span = int(idx.numel()) // len(keys)
        if span == 0 or span * len(keys) != idx.numel() or len(set(keys)) != len(keys):
            self._stats["put_bad_shape"] += 1
            return
        objs = [(pool_name, k) for k in keys]
        new = []
        with self._ix_lock:
            for i, obj in enumerate(objs):
                o = self._ix.find(obj)
                if o < 0:
                    new.append(i)
                else:
                    self._ix.touch_hot(o)  # offered again: keep it, do not rewrite
                    result[i] = True
        if not new:
            return
        if len(new) < len(keys):
            idx = torch.cat([idx[i * span : (i + 1) * span] for i in new])
        ptrs, sizes = pool.get_page_buffer_meta(idx)
        per = len(ptrs) // len(new)
        size = sum(int(z) for z in sizes[:per])
        if per == 0 or per * len(new) != len(ptrs) or size <= 0:
            self._stats["put_bad_shape"] += 1
            return
        if self._obj_bytes.setdefault(pool_name, size) != size:
            self._stats["put_bad_shape"] += 1
            return
        blocks = self._reserve_blocks(size * len(new))
        if blocks is None:
            self._stats["put_no_room"] += 1
            return
        new_keys = [keys[i] for i in new]
        committed = False
        try:
            fps = self._stage_and_write(
                pool_name=pool_name,
                keys=new_keys,
                ptrs=ptrs,
                sizes=sizes,
                per=per,
                blocks=blocks,
            )
            if fps is not None:
                committed = self._commit(
                    objs=[objs[i] for i in new], size=size, blocks=blocks, fps=fps
                )
        finally:
            if not committed:
                with self._ix_lock:
                    self.arena.release(blocks)
        if committed:
            for i in new:
                result[i] = True

    def _reserve_blocks(self, nbytes: int) -> Optional[np.ndarray]:
        need = -(-nbytes // BLOCK_BYTES)
        if need > self.arena.n:
            return None
        now = time.monotonic()
        with self._ix_lock:
            for _ in range(self._ix.n_live + 2):
                blocks = self.arena.alloc(count=need, seg_ok=self._seg_ok)
                if blocks is not None:
                    return blocks
                o, why = self._ix.pick_victim(now=now, scan=self.conf.evict_scan)
                if o < 0:
                    return None
                self._evict_locked(o=o, why=why)
        return None

    def _evict_locked(self, o: int, why: str) -> None:
        self._stats["l3_evict"] += 1
        self._stats[f"l3_evict_{why}"] += 1
        self.arena.release(self._ix.evict(o))

    def _stage_and_write(
        self, pool_name, keys, ptrs, sizes, per, blocks
    ) -> Optional[np.ndarray]:
        """Copy the objects through the put staging,
        into op-stream offsets [i * size, (i + 1) * size) of blocks;
        returns their fingerprints,
        or None when an object does not fit or a write fails."""
        size = self._obj_bytes[pool_name]
        if size > self._put_stage.numel():
            self._stats["put_bad_shape"] += 1  # one object larger than the staging
            return None
        # An object larger than chunk_mib goes in a write of its own.
        per_chunk = max(1, min(self.chunk_bytes, self._put_stage.numel()) // size)
        fps = np.zeros(len(keys), np.uint32)
        salt = hash(pool_name)
        for a in range(0, len(keys), per_chunk):
            b = min(len(keys), a + per_chunk)
            moves = []
            for m in range(a, b):
                comps = list(
                    zip(ptrs[m * per : (m + 1) * per], sizes[m * per : (m + 1) * per])
                )
                if sum(int(z) for _, z in comps) != size:
                    self._stats["put_bad_shape"] += 1
                    return None
                dst = (m - a) * size
                for p, z in _coalesce(comps):
                    moves.append((dst, p, z))
                    dst += z
            if not self._gather_into_stage(moves=moves, size=(b - a) * size):
                self._stats["put_bad_shape"] += 1
                return None
            offs = np.arange(b - a, dtype=np.int64) * size
            fps[a:b] = _fingerprints(
                buf=self._put_np,
                offs=offs,
                size=size,
                key_hashes=_key_hashes(keys=keys[a:b], salt=salt),
            )
            delay = self.pacer.delay((b - a) * size)
            if delay > 0:
                time.sleep(delay)
            if not self._write_range(blocks=blocks, off=a * size, n=(b - a) * size):
                return None
        return fps

    def _gather_into_stage(self, moves: list, size: int) -> bool:
        """One torch.cat into the staging: a single GIL release per chunk."""
        moves.sort()
        views, at = [], 0
        for d, s, z in moves:
            if d != at:
                return False  # the objects must tile the chunk exactly
            views.append(
                torch.frombuffer(
                    (ctypes.c_uint8 * z).from_address(s), dtype=torch.uint8
                )
            )
            at += z
        if at != size:
            return False
        torch.cat(views, out=self._put_stage[:size])
        return True

    def _write_range(self, blocks: np.ndarray, off: int, n: int) -> bool:
        """Write the first n staged bytes to op-stream bytes [off, off + n)."""
        by_seg: dict = {}
        local = self._put_stage.data_ptr()
        for seg, raddr, take in self.arena.extents(blocks=blocks, off=off, n=n):
            lp, rp, zz = by_seg.setdefault(seg, ([], [], []))
            lp.append(local)
            rp.append(raddr)
            zz.append(take)
            local += take
        for seg, (lp, rp, zz) in by_seg.items():
            rc = self._transfer(seg=seg, lp=lp, rp=rp, zz=zz, write=True)
            if rc != 0:
                self._stats["write_fail"] += 1
                self._segment_error(seg=seg, what=f"write rc={rc}")
                return False
        self._stats["put_bytes"] += n
        return True

    def _transfer(self, seg: int, lp, rp, zz, write: bool) -> int:
        if not self._seg_ok[seg]:
            return -9
        session = self.segments[seg].session
        try:
            if write:
                return self.transport.write(
                    session=session, local_ptrs=lp, remote_ptrs=rp, sizes=zz
                )
            return self.transport.read(
                session=session, local_ptrs=lp, remote_ptrs=rp, sizes=zz
            )
        except Exception:  # noqa: BLE001
            self._note_error("write" if write else "read")
            return -8

    def _commit(self, objs: list, size: int, blocks: np.ndarray, fps) -> bool:
        with self._ix_lock:
            if not self._seg_ok[self.arena.seg[blocks]].all():
                self._stats["commit_seg_down"] += 1
                return False
            self._ix.commit(
                blocks=blocks,
                keys=tuple(objs),
                offs=np.arange(len(objs), dtype=np.int64) * size,
                fps=fps,
            )
        self._stats["commits"] += 1
        self._stats["commit_objects"] += len(objs)
        return True

    # Lender health

    def _segment_error(self, seg: int, what: str) -> None:
        """A lender that errors is taken out with every op that has a block on it,
        since a restarted lender must never serve stale bytes;
        it is probed again after seg_retry_s."""
        with self._ix_lock:
            self.segments[seg].errors += 1
            self._stats["seg_errors"] += 1
            if not self._seg_ok[seg]:
                return
            self._seg_ok[seg] = False
            self.segments[seg].healthy, self.segments[seg].down_t = False, time.time()
            dropped = 0
            for o in self._ix.lru_order():
                if (self.arena.seg[self._ix.blocks[o]] == seg).any():
                    if self._ix.pins[o]:
                        self._ix.bad[o] = 1  # its reader fails; evicted first later
                    else:
                        self._evict_locked(o=o, why="seg_down")
                    dropped += 1
        logger.warning(
            "victim_l3: lender %s down (%s); %d ops dropped",
            self.segments[seg].lender,
            what,
            dropped,
        )

    def _maybe_revive(self) -> None:
        now = time.monotonic()
        if now < self._next_revive:
            return
        self._next_revive = now + 1.0
        try:
            self._revive_segments()
        except Exception:  # noqa: BLE001
            self._note_error("revive")

    def _revive_segments(self) -> None:
        now = time.time()
        for seg in self.segments:
            if seg.healthy or now - seg.down_t < self.conf.seg_retry_s or not seg.token:
                continue
            seg.down_t = now
            with self._get_lock:
                dst = self._get_stage.data_ptr()
                rc = self.transport.read(
                    session=seg.session,
                    local_ptrs=[dst],
                    remote_ptrs=[seg.token_addr],
                    sizes=[len(seg.token)],
                )
                ok = rc == 0 and ctypes.string_at(dst, len(seg.token)) == seg.token
            if ok:
                with self._ix_lock:
                    seg.healthy = True
                    self._seg_ok[seg.idx] = True
                    self.arena.unpark(seg.idx)
                logger.warning("victim_l3: lender %s back (token verified)", seg.lender)

    # Lookups and reads (prefetch threads)

    def _held(self, pool_name: str, keys: List[str]) -> int:
        """Leading keys whose object of this pool the tier holds."""
        if self._ix is None:
            return 0
        n = 0
        with self._ix_lock:
            for k in keys:
                if self._ix.find((pool_name, k)) < 0:
                    break
                n += 1
        return n

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        return self._held(pool_name=_KV, keys=keys)

    def exists(self, key: str) -> bool:
        return self._held(pool_name=_KV, keys=[key]) == 1

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        kv_pages = self._held(pool_name=_KV, keys=keys)
        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))
        for transfer in pool_transfers or []:
            if not restorable:
                break
            restorable = self._restorable_for_pool(
                transfer=transfer,
                keys=keys,
                kv_pages=kv_pages,
                restorable=restorable,
                hit_count=hit_count,
            )
        if not restorable:
            return PoolTransferResult(
                kv_hit_pages=0,
                extra_pool_hit_pages=hit_count,
                restorable_prefix_pages=[],
            )
        return PoolTransferResult(
            kv_hit_pages=restorable[-1],
            extra_pool_hit_pages=hit_count,
            restorable_prefix_pages=restorable,
        )

    def _restorable_for_pool(
        self, transfer, keys, kv_pages, restorable, hit_count
    ) -> list:
        """The prefix lengths in ``restorable`` that this pool can also serve."""
        name = str(transfer.name)
        with self._ix_lock:
            page_exists = [self._ix.find((name, k)) >= 0 for k in keys[:kv_pages]]
        boundary, pool_restorable = 0, []
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            boundary = page_exists.index(False) if False in page_exists else kv_pages
            pool_restorable = list(range(1, boundary + 1))
        elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
            trailing = max(1, len(transfer.keys) if transfer.keys else 1)
            for prefix_len in range(kv_pages, 0, -1):
                window = range(max(0, prefix_len - trailing), prefix_len)
                if all(page_exists[i] for i in window):
                    pool_restorable.append(prefix_len)
                    boundary = boundary or prefix_len
        if boundary:
            hit_count[transfer.name] = boundary
        allowed = set(pool_restorable)  # an unknown policy restores nothing
        return [p for p in restorable if p in allowed]

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        return self._get_into(pool_name=_KV, keys=keys, host_indices=host_indices)

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        out = {}
        for t in transfers:
            keys = list(t.keys or [])
            if t.host_indices is None or not keys:
                out[t.name] = [False] * len(keys)
                continue
            out[t.name] = self._get_into(
                pool_name=str(t.name), keys=keys, host_indices=t.host_indices
            )
        return out

    def _locate(self, pool_name: str, keys: List[str]) -> list:
        """For the leading run of held keys,
        (key, op, stream offset, bytes, fingerprint) of each;
        pins each op (caller holds the index lock)."""
        ix, plan = self._ix, []
        size = self._obj_bytes.get(pool_name, 0)
        for k in keys:
            o = ix.find((pool_name, k))
            if o < 0:
                break
            r = ix.obj[(pool_name, k)]
            plan.append((k, o, int(ix.rows.off[r]), size, int(ix.rows.fp[r])))
        for _, o, _, _, _ in plan:
            ix.pins[o] += 1
        return plan

    def _get_into(
        self, pool_name: str, keys: List[str], host_indices: torch.Tensor
    ) -> List[bool]:
        """Fill the given host pages with the leading run of keys held in L3.
        Any failure reads as a miss for that key and every key after it."""
        result = [False] * len(keys)
        pool = self.registered_pools.get(pool_name)
        if self._disabled_reason or self._ix is None or not keys or pool is None:
            return result
        with self._ix_lock:
            plan = self._locate(pool_name=pool_name, keys=keys)
        if not plan:
            return result
        ok = [False] * len(plan)
        bad_ops: set = set()
        try:
            span = int(host_indices.numel()) // len(keys)
            idx = host_indices.reshape(-1)[: span * len(plan)]
            ptrs, sizes = pool.get_page_buffer_meta(idx)
            self._read_plan(
                plan=plan,
                ptrs=ptrs,
                sizes=sizes,
                per=len(ptrs) // len(plan),
                pool_name=pool_name,
                ok=ok,
                bad_ops=bad_ops,
            )
        except Exception:  # noqa: BLE001
            self._note_error("get")
        ok_n = 0
        while ok_n < len(plan) and ok[ok_n]:
            ok_n += 1
        self._finish_read(plan=plan, ok_n=ok_n, bad_ops=bad_ops)
        for i in range(ok_n):
            result[i] = True
        self._stats["hits"] += ok_n
        return result

    def _finish_read(self, plan: list, ok_n: int, bad_ops: set) -> None:
        """Unpin the ops that served a read;
        they move to the cold end after a short keep window,
        since in exclusive tiering what was read is back in the host tier."""
        now = time.monotonic()
        with self._ix_lock:
            ix = self._ix
            for _, o, _, _, _ in plan:
                ix.pins[o] -= 1
            for o in {p[1] for p in plan[:ok_n]}:
                if ix.live[o]:
                    ix.reads[o] += 1
                    ix.demote(o=o, keep_until=now + self.conf.read_keep_s)
            for o in bad_ops:
                if ix.live[o]:
                    ix.bad[o] = 1  # never served again; evicted first

    def _read_failed(self, seg: int, rc: int) -> None:
        """Hold the staging before it is reused:
        a failed batch can return while sibling transfers still land in it."""
        self._stats["get_fail"] += 1
        self._segment_error(seg=seg, what=f"read rc={rc}")
        if self.conf.read_fail_hold_s > 0:
            time.sleep(self.conf.read_fail_hold_s)

    def _read_plan(self, plan, ptrs, sizes, per, pool_name, ok, bad_ops) -> None:
        stage_n, base = self._get_stage.numel(), self._get_stage.data_ptr()
        salt = hash(pool_name)
        with self._get_lock:
            pos = 0
            while pos < len(plan):
                j, used = pos, 0
                while j < len(plan) and used + plan[j][3] <= stage_n:
                    used += plan[j][3]
                    j += 1
                if j == pos:
                    return  # an object larger than the staging: miss
                if not self._read_into_stage(items=plan[pos:j], base=base):
                    return
                off, pairs = 0, []
                for i in range(pos, j):
                    k, o, _, size, fp = plan[i]
                    comps = zip(
                        ptrs[i * per : (i + 1) * per], sizes[i * per : (i + 1) * per]
                    )
                    d = [(int(p), int(z)) for p, z in comps]
                    got = _fingerprints(
                        buf=self._get_np,
                        offs=np.array([off], np.int64),
                        size=size,
                        key_hashes=_key_hashes(keys=[k], salt=salt),
                    )
                    if sum(z for _, z in d) != size or int(got[0]) != fp:
                        self._stats["get_fp_mismatch"] += 1
                        bad_ops.add(o)
                        break
                    src = base + off
                    for dp, z in d:
                        pairs.append((dp, src, z))
                        src += z
                    off += size
                    ok[i] = True
                _parallel_copy(
                    pairs=pairs, executor=self._get_executor, nworkers=self._get_threads
                )
                if not all(ok[pos:j]):
                    return
                pos = j

    def _read_into_stage(self, items: list, base: int) -> bool:
        by_seg: dict = {}
        off = 0
        for _, o, soff, size, _ in items:
            for seg, raddr, take in self.arena.extents(
                blocks=self._ix.blocks[o], off=soff, n=size
            ):
                lp, rp, zz = by_seg.setdefault(seg, ([], [], []))
                lp.append(base + off)
                rp.append(raddr)
                zz.append(take)
                off += take
        for seg, (lp, rp, zz) in by_seg.items():
            rc = self._transfer(seg=seg, lp=lp, rp=rp, zz=zz, write=False)
            if rc != 0:
                self._read_failed(seg=seg, rc=rc)
                return False
        return True

    # The legacy object interface is not supported.

    def get(self, key, target_location=None, target_sizes=None):
        return None

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        return [None] * len(keys)

    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool:
        return False

    def batch_set(
        self, keys, values=None, target_locations=None, target_sizes=None
    ) -> bool:
        return False

    def clear(self) -> None:
        if self._ix is None:
            return
        with self._ix_lock:
            for o in self._ix.lru_order():
                if not self._ix.pins[o]:
                    self._evict_locked(o=o, why="clear")

    def close(self) -> None:
        if self._get_executor is not None:
            self._get_executor.shutdown(wait=False)
        if self._claim_ident is not None and self.slot is not None:
            release_slot(
                registry=self.conf.registry, slot=self.slot, ident=self._claim_ident
            )
            self._claim_ident = None

    def _note_error(self, where: str) -> None:
        self._stats[f"err_{where}"] += 1
        if self._errors_logged < 20:
            self._errors_logged += 1
            logger.exception(
                "victim_l3: %s error (counted; the tier fails soft)", where
            )
