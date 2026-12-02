# SPDX-License-Identifier: Apache-2.0
"""One Mooncake object per HiCache page, with one K/V span per TP rank."""

import ctypes
import hashlib
import json
import logging
import mmap
import re
import time
import uuid
from pathlib import Path

import torch.distributed as dist

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.runtime_context import get_model, get_parallel, get_spec

logger = logging.getLogger(__name__)


class PiecePutPages:
    """Rank-major layout. Build once, after registering all host pools."""

    def __init__(self, backend):
        from mooncake.store import PieceTarget, PutItem

        cfg, pool, options = (
            backend.storage_config,
            backend.mem_pool_host,
            backend.config,
        )
        if (
            options.standalone_storage
            or options.enable_ssd_offload
            or options.enable_egm_store_pool
            or options.protocol not in ("tcp", "rdma")
            or backend.enable_group_semantics
        ):
            raise ValueError("incompatible Mooncake storage policy")
        if (
            cfg.is_rank_replicated
            or cfg.is_mla_model
            or cfg.kv_sharded_store
            or not cfg.is_storage_writer
            or cfg.should_split_heads
            or cfg.unified_suffixes is not None
            or cfg.dcp_size != 1
            or cfg.attn_cp_size != 1
            or get_spec().speculative_algorithm
        ):
            raise ValueError("requires all attention TP ranks to write each page")
        if (
            not isinstance(pool, MHATokenToKVPoolHost)
            or pool.layout not in ("page_first", "page_first_direct")
            or pool.head_dim != pool.v_head_dim
            or pool.has_kv_scales
        ):
            raise ValueError("requires equal contiguous K/V without scale buffers")

        self.store = backend.store
        for name in (
            "batch_piece_put",
            "prepare_get_into_ranges_snapshot",
            "get_into_ranges_from_snapshot",
            "register_buffer",
            "unregister_buffer",
            "remove",
        ):
            if not callable(getattr(self.store, name, None)):
                raise ValueError(f"Mooncake binding lacks {name}")
        self.pool = pool
        self.PutItem, self.PieceTarget = PutItem, PieceTarget
        self.k_bytes = pool.get_ksize_per_token() * pool.page_size
        self.rank_bytes = 2 * self.k_bytes
        self.total_bytes = cfg.tp_size * self.rank_bytes
        self.offset = cfg.tp_rank * self.rank_bytes
        layout = (
            _model_identity(cfg.model_revision, backend.registered_pools),
            backend.config_prefix,
            cfg.tp_size,
            pool.layout,
            str(pool.dtype),
            pool.page_size,
            pool.layer_num,
            pool.head_num,
            pool.head_dim,
        )
        digest = hashlib.sha256(json.dumps(layout).encode()).hexdigest()
        self.prefix = f"sglang-piece-v1:{digest}:"
        self.epoch = uuid.uuid4().hex if cfg.tp_rank == 0 else None

    def keys(self, hashes):
        return [self.prefix + key for key in hashes]

    def _buffers(self, indices, count):
        pointers, sizes = self.pool.get_page_buffer_meta(indices)
        if (
            len(pointers) != 2 * count
            or len(sizes) != len(pointers)
            or any(size != self.k_bytes for size in sizes)
        ):
            raise ValueError("Expected two equal, contiguous K/V buffers per page")
        return pointers

    def put(self, keys, indices, backup_id):
        if backup_id is None:
            raise ValueError("Missing TP backup ID")
        hits = self.store.batch_is_exist(keys)
        if len(hits) != len(keys):
            raise RuntimeError("Unexpected Mooncake existence result length")
        ok = [hit == 1 for hit in hits]
        missing = [i for i, hit in enumerate(hits) if hit == 0]
        if not missing:
            return ok, 0, 0.0

        pointers = self._buffers(indices, len(keys))
        target = self.PieceTarget(
            self.offset, self.total_bytes, f"{self.epoch}:{backup_id}"
        )
        items = [
            self.PutItem(
                keys[i], pointers[2 * i : 2 * i + 2], self.k_bytes, target=target
            )
            for i in missing
        ]
        start = time.perf_counter()
        results = self.store.batch_piece_put(items)
        elapsed = time.perf_counter() - start
        failed = []
        for i, result in zip(missing, results, strict=True):
            ok[i] = result == 0
            if not ok[i]:
                failed.append(i)
        # Another TP group may have published a page after the initial lookup.
        if failed:
            hits = self.store.batch_is_exist([keys[i] for i in failed])
            for i, hit in zip(failed, hits, strict=True):
                ok[i] = hit == 1
        return ok, len(missing) - len(failed), elapsed

    def get(self, keys, indices):
        pointers = self._buffers(indices, len(keys))
        # K and V are registered separately. Both reads use the same publication.
        bases = [self.pool.k_buffer.data_ptr(), self.pool.v_buffer.data_ptr()]
        offsets = [
            [[ptr - base] for ptr in pointers[part::2]]
            for part, base in enumerate(bases)
        ]
        sources = [
            [[self.offset + part * self.k_bytes]] * len(keys) for part in range(2)
        ]
        lengths = [[self.k_bytes]] * len(keys)
        start = time.perf_counter()
        snapshot = self.store.prepare_get_into_ranges_snapshot(keys)
        k_result, v_result = self.store.get_into_ranges_from_snapshot(
            snapshot, bases, [keys, keys], offsets, sources, [lengths, lengths]
        )
        elapsed = time.perf_counter() - start
        ok = [
            k == v == size
            for k, v, size in zip(k_result, v_result, lengths, strict=True)
        ]
        return ok, sum(ok), elapsed


def _model_identity(revision, pools):
    if set(pools) - {PoolName.MAMBA}:
        raise ValueError("unverified auxiliary cache format")
    if not revision:
        model = get_model()
        revision = model.revision
        path = Path(model.model_path)
        if (
            path.parent.name == "snapshots"
            and re.fullmatch(r"[0-9a-f]{40}", path.name)
            and (path / "config.json").is_file()
        ):
            revision = path.name
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unknown model revision")
    state = pools.get(PoolName.MAMBA)
    layout = None
    if state is not None:
        info = state.buffer_info
        layout = (
            state.layout,
            state.num_mamba_layers,
            [(str(t.dtype), list(t.shape[2:])) for t in (info.temporal, *info.conv)],
        )
    return json.dumps(["auto-tp-v1", revision, layout], separators=(",", ":"))


def _agree(value, group):
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def _probe(pages, group, rank, size):
    """Exercise registered writes and snapshot reads once, outside the I/O path."""
    store = pages.store
    key = "sglang-probe:" + pages.epoch
    with mmap.mmap(-1, mmap.PAGESIZE) as scratch:
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(scratch))
        registered = False
        try:
            try:
                registered = store.register_buffer(ptr, mmap.PAGESIZE) == 0
                scratch[0] = rank + 1
                target = pages.PieceTarget(rank, size, key)
                item = pages.PutItem(key, [ptr], 1, target=target)
                wrote = registered and store.batch_piece_put([item]) == [0]
            except Exception:
                logger.debug("Mooncake PiecePut probe failed", exc_info=True)
                wrote = False
            if not all(_agree(wrote, group)):
                return False
            try:
                snapshot = store.prepare_get_into_ranges_snapshot([key])
                result = store.get_into_ranges_from_snapshot(
                    snapshot, [ptr], [[key]], [[[1]]], [[[rank]]], [[[1]]]
                )
                read = (
                    result == [[[1]]]
                    and scratch[1] == rank + 1
                    and store.batch_is_exist([key]) == [1]
                )
            except Exception:
                logger.debug("Mooncake range read probe failed", exc_info=True)
                read = False
            return all(_agree(read, group))
        finally:
            if rank == 0:
                try:
                    store.remove(key, force=True)
                except Exception:
                    logger.warning("Could not remove Mooncake probe %s", key)
            if registered:
                store.unregister_buffer(ptr)


def select_tp_pages(backend):
    cfg = backend.storage_config
    if not 2 <= cfg.tp_size <= 128 or cfg.pp_size != 1 or not dist.is_initialized():
        return None
    group = getattr(get_parallel().attn_tp_group, "cpu_group", None)
    if group is None or dist.get_world_size(group) != cfg.tp_size:
        return None

    # A local rejection must still participate in the group decision.
    pages = None
    try:
        pages = PiecePutPages(backend)
        offer = (cfg.tp_rank, pages.prefix, pages.epoch)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.info("Mooncake primary KV route=native reason=%s", exc)
        offer = (cfg.tp_rank, None, None)
    offers = _agree(offer, group)
    _, prefix, epoch = offers[0]
    if (
        pages is None
        or not epoch
        or any(rank != i or key != prefix for i, (rank, key, _) in enumerate(offers))
    ):
        return None
    pages.epoch = epoch
    if not _probe(pages, group, cfg.tp_rank, cfg.tp_size):
        logger.info("Mooncake primary KV route=native reason=probe failed")
        return None
    logger.info("Mooncake primary KV route=pieceput writers=%d", cfg.tp_size)
    return pages
