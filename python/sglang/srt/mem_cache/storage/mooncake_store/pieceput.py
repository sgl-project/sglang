# SPDX-License-Identifier: Apache-2.0
"""One Mooncake object per HiCache page, with one K/V span per TP rank."""

import ctypes
import hashlib
import itertools
import json
import logging
import mmap
import re
import time
import uuid
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo, PoolName
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.runtime_context import (
    get_model,
    get_spec,
    process_model_config,
)

logger = logging.getLogger(__name__)


# Mooncake Store ErrorCode values returned per item by batch_piece_put.
_OBJECT_ALREADY_EXISTS = -705
_UNAVAILABLE_IN_CURRENT_STATUS = -1010


def _model_identity():
    """Use the same resolved configuration for prefill and decode offload."""
    model = process_model_config()
    args = get_model()
    if (
        args.load_format == "dummy"
        or args.custom_weight_loader
        or args.modelopt_quant
        or args.rl_quant_profile
        or model.pointer_head is not None
    ):
        raise ValueError("weights are not identified by the checkpoint")
    hf = model.hf_config
    # A Hub alias and a local path can load the same snapshot. The default
    # loader opens local directories directly, regardless of --revision.
    from sglang.srt.model_loader.loader import loaded_checkpoint_files

    loaded = loaded_checkpoint_files(model.model_path, model.revision)
    folder = Path(loaded[0] if loaded else model.model_path).resolve()
    revision = folder.name
    if not (
        folder.parent.name == "snapshots"
        and re.fullmatch(r"[0-9a-f]{40}", revision)
        and (loaded or (folder / "config.json").is_file())
    ):
        raise ValueError("unknown checkpoint revision")
    for ref in (model.revision, getattr(hf, "_commit_hash", None)):
        if ref and re.fullmatch(r"[0-9a-fA-F]{40}", ref) and ref.lower() != revision:
            raise ValueError("checkpoint revision conflicts with loaded snapshot")

    def strip_metadata(fields):
        for key in ("_name_or_path", "name_or_path", "transformers_version"):
            fields.pop(key, None)
        return fields

    config = json.loads(hf.to_json_string(use_diff=False), object_hook=strip_metadata)
    # These are launch settings stamped onto the top-level config by ModelConfig.
    for key in ("context_len", "encoder_only", "language_only", "language_model_only"):
        config.pop(key, None)
    scales = None
    if args.kv_cache_dtype == "fp8_e4m3" and args.quantization_param_path:
        with open(args.quantization_param_path, encoding="utf-8") as f:
            scales = json.load(f)
    return (
        revision,
        config,
        str(model.dtype),
        model.quantization,
        model.sliding_window_size,
        args.training_free_loop,
        scales,
    )


class PiecePutBackup(HiCacheStorageExtraInfo):
    """One write target and one contiguous acknowledgement per queued backup."""

    def __init__(self, target):
        super().__init__()
        self.target = target
        self.contiguous = True

    def submit(self, write, keys, indices) -> int:
        # Keep submitting after a local error: peers may be writing later pages.
        try:
            if not write(keys, indices, self):
                self.contiguous = False
        except Exception:
            logger.exception("Mooncake PiecePut batch failed")
            self.contiguous = False
        return len(indices) if self.contiguous else 0


class PiecePutPages:
    """Rank-major layout. Build once, after registering all host pools."""

    def __init__(self, backend):
        cfg, pool, options = (
            backend.storage_config,
            backend.mem_pool_host,
            backend.config,
        )
        if (
            options.standalone_storage
            or options.enable_ssd_offload
            or options.protocol not in ("tcp", "rdma")
            or backend.enable_group_semantics
            or backend._use_custom_replica_config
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
        # Subclasses may carry scales or use a different physical layout.
        if (
            type(pool) is not MHATokenToKVPoolHost
            or pool.layout not in ("page_first", "page_first_direct")
            or pool.head_dim != pool.v_head_dim
            or pool.layer_num != pool.target_layer_num
            or not isinstance(cfg.kv_cache_dtype, torch.dtype)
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
        sdk = import_module("mooncake.store")
        self.PutItem, self.PieceTarget = sdk.PutItem, sdk.PieceTarget
        self.k_bytes = pool.layout_dim * pool.page_size
        self.rank_bytes = 2 * self.k_bytes
        self.total_bytes = cfg.tp_size * self.rank_bytes
        self.offset = cfg.tp_rank * self.rank_bytes
        self.bases = [pool.k_buffer.data_ptr(), pool.v_buffer.data_ptr()]
        layout = (
            _model_identity(),
            _recurrent_layout(backend.registered_pools),
            pool.storage_format_tag,
            str(cfg.kv_cache_dtype),
            cfg.tp_size,
            pool.layout,
            str(pool.dtype),
            pool.page_size,
            pool.layer_num,
            pool.head_num,
            pool.head_dim,
        )
        encoded = json.dumps(
            layout, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        tag = (cfg.extra_config or {}).get("extra_backend_tag")
        prefix = f"{tag}_" if tag is not None else ""
        self.prefix = f"{prefix}sglang-piece-v1:{digest}:"
        self.epoch = uuid.uuid4().hex if cfg.tp_rank == 0 else None
        self._backups = itertools.count()

    def begin_backup(self) -> PiecePutBackup:
        write_id = f"{self.epoch}:{next(self._backups)}"
        return PiecePutBackup(self.PieceTarget(self.offset, self.total_bytes, write_id))

    def keys(self, hashes):
        return [self.prefix + key for key in hashes]

    def _page_offsets(self, indices):
        # Both supported layouts store whole pages contiguously. K and V
        # have the same offset relative to their respective registered bases.
        page_size = self.pool.page_size
        starts = indices[::page_size].tolist()
        if min(starts) < 0 or max(starts) + page_size > self.pool.size:
            raise ValueError("KV page outside the registered host pool")
        stride = self.pool.layout_dim
        return [start * stride for start in starts]

    def put(self, keys, indices, target):
        if target is None:
            raise ValueError("Missing TP backup target")
        k, v = self.bases
        items = [
            self.PutItem(key, [k + off, v + off], self.k_bytes, target=target)
            for key, off in zip(keys, self._page_offsets(indices), strict=True)
        ]
        start = time.perf_counter()
        results = self.store.batch_piece_put(items)
        elapsed = time.perf_counter() - start
        # A zero acknowledges our range. An existing complete page needs no I/O.
        if len(results) != len(keys):
            raise RuntimeError("Unexpected Mooncake PiecePut result length")
        written = results.count(0)
        if written == len(keys):
            return [True] * written, written, elapsed
        ok = [code in (0, _OBJECT_ALREADY_EXISTS) for code in results]
        if not all(ok):
            self._check_conflicts(keys, results, ok)
            failures = Counter(code for code, done in zip(results, ok) if not done)
            if failures:
                logger.warning(
                    "Mooncake PiecePut failed for %d/%d pages (error counts: %s)",
                    failures.total(),
                    len(keys),
                    dict(failures),
                )
        return ok, written, elapsed

    def _check_conflicts(self, keys, results, ok):
        pending = [
            i
            for i, code in enumerate(results)
            if code == _UNAVAILABLE_IN_CURRENT_STATUS
        ]
        # A competing group may still be publishing these pages. Poll only
        # conflicts, with at most two sleeps and no repeat data transfers.
        for delay in (0, 0.001, 0.002):
            if not pending:
                return
            if delay:
                time.sleep(delay)
            hits = self.store.batch_is_exist([keys[i] for i in pending])
            for i, hit in zip(pending, hits, strict=True):
                ok[i] = hit == 1
            pending = [i for i in pending if not ok[i]]

    def get(self, keys, indices):
        offsets = [[off] for off in self._page_offsets(indices)]
        sources = [
            [[src]] * len(keys) for src in (self.offset, self.offset + self.k_bytes)
        ]
        lengths = [[self.k_bytes]] * len(keys)
        start = time.perf_counter()
        snapshot = self.store.prepare_get_into_ranges_snapshot(keys)
        k_result, v_result = self.store.get_into_ranges_from_snapshot(
            snapshot,
            self.bases,
            [keys, keys],
            [offsets, offsets],
            sources,
            [lengths, lengths],
        )
        elapsed = time.perf_counter() - start
        ok = [
            k == v == size
            for k, v, size in zip(k_result, v_result, lengths, strict=True)
        ]
        return ok, sum(ok), elapsed


def _recurrent_layout(pools):
    if set(pools) - {PoolName.MAMBA}:
        raise ValueError("unverified auxiliary cache format")
    state = pools.get(PoolName.MAMBA)
    if state is None:
        return None
    info = state.buffer_info
    return (
        state.layout,
        state.num_mamba_layers,
        [(str(t.dtype), list(t.shape[2:])) for t in (info.temporal, *info.conv)],
    )


def _all_ready(group, ready: bool) -> bool:
    """Agree on a local setup result before entering the next TP phase."""
    if group is None or dist.get_world_size(group) == 1:
        return ready
    flag = torch.tensor([int(ready)], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def attach(initialize, group, pools):
    """Every rank votes once, even if setup fails before the store exists."""
    voted = False

    def register(backend):
        nonlocal voted
        for entry in pools:
            backend.register_mem_host_pool_v2(entry.host_pool, entry.name)
        voted = True
        if not _all_ready(group, True):
            raise RuntimeError("Mooncake registration failed on another TP rank")
        backend.on_host_pools_registered(tp_group=group)

    try:
        initialize(register)
    finally:
        if not voted:
            _all_ready(group, False)


def _probe(pages, group, rank):
    """Check that the allocator accepts a full TP page before the first backup."""
    store = pages.store
    key = "sglang-probe:" + pages.epoch
    scratch = None
    registered = wrote = False
    try:
        try:
            scratch = mmap.mmap(-1, max(mmap.PAGESIZE, pages.rank_bytes))
            ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(scratch))
            registered = store.register_buffer(ptr, len(scratch)) == 0
            scratch[0] = rank + 1
            target = pages.PieceTarget(pages.offset, pages.total_bytes, key)
            item = pages.PutItem(
                key, [ptr, ptr + pages.k_bytes], pages.k_bytes, target=target
            )
            wrote = registered and store.batch_piece_put([item]) == [0]
        except Exception:
            logger.debug("Mooncake PiecePut probe failed", exc_info=True)
        if not _all_ready(group, wrote):
            return False
        try:
            snapshot = store.prepare_get_into_ranges_snapshot([key])
            result = store.get_into_ranges_from_snapshot(
                snapshot, [ptr], [[key]], [[[1]]], [[[pages.offset]]], [[[1]]]
            )
            read = (
                result == [[[1]]]
                and scratch[1] == rank + 1
                and store.batch_is_exist([key]) == [1]
            )
        except Exception:
            logger.debug("Mooncake range read probe failed", exc_info=True)
            read = False
        return _all_ready(group, read)
    finally:
        if rank == 0:
            try:
                store.remove(key, force=True)
            except Exception:
                logger.warning("Could not remove Mooncake probe key", exc_info=True)
        if registered:
            try:
                store.unregister_buffer(ptr)
            except Exception:
                logger.warning(
                    "Could not unregister Mooncake probe buffer", exc_info=True
                )
        if scratch is not None:
            scratch.close()


def select_tp_pages(backend, group):
    if group is None:
        return None
    size = dist.get_world_size(group)
    if not 2 <= size <= 128:
        return None
    cfg = backend.storage_config
    # A local rejection must still participate in the group decision.
    pages = None
    offer = None
    try:
        enabled = (cfg.extra_config or {}).get("enable_pieceput", True)
        if not isinstance(enabled, bool):
            logger.warning(
                "Mooncake primary KV route=native reason=enable_pieceput must be a boolean"
            )
        elif not enabled:
            logger.info(
                "Mooncake primary KV route=native reason=enable_pieceput is false"
            )
        elif (
            cfg.pp_size == 1
            and cfg.tp_size == size
            and cfg.tp_rank == dist.get_rank(group)
        ):
            pages = PiecePutPages(backend)
            offer = (pages.prefix, pages.epoch)
    except Exception as exc:
        logger.info("Mooncake primary KV route=native reason=%s", exc)
    offers = [None] * size
    dist.all_gather_object(offers, offer, group=group)
    if pages is None or any(not peer or peer[0] != pages.prefix for peer in offers):
        return None
    pages.epoch = offers[0][1]
    if not _probe(pages, group, cfg.tp_rank):
        logger.info("Mooncake primary KV route=native reason=probe failed")
        return None
    logger.info("Mooncake primary KV route=pieceput writers=%d", cfg.tp_size)
    return pages
