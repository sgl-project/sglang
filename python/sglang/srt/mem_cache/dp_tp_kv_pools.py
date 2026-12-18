"""Extract KV sub-pool buffers and page sizes for cross-rank replication.

Sub-pools can have different page granularities (for example 256/64/2/64), so
page sizes are tracked per sub-pool. Token-indexed pools such as EB5's
``full_kv_pool`` are normalized to one row per page by ``_as_page_indexed``.
"""

from __future__ import annotations

__all__ = ["KvPoolError", "SUBPOOL_NAMES", "extract_kv_pools", "extract_kv_regions"]

# Known KV sub-pool attribute names.
SUBPOOL_NAMES = (
    "swa_kv_pool",
    "c4_kv_pool",
    "c128_kv_pool",
    "c4_indexer_kv_pool",
    # EB5's MLA+HCA hybrid keeps its 6 full-MLA layers in a separate pool.
    "full_kv_pool",
)


class KvPoolError(RuntimeError):
    """KV pool structure does not match expectations."""


_BUFFER_ATTRS = (
    "kv_buffer",
    "index_k_with_scale_buffer",
    "k_with_scale_buffer",
    "buffers",
    "data",
)


def _layer_buffers(obj):
    """Flatten a sub-pool page-buffer container into a list of tensors."""
    if not isinstance(obj, (list, tuple)):
        return None
    out = []
    for item in obj:
        if isinstance(item, (list, tuple)):
            out.extend(x for x in item if x is not None)
        elif item is not None:
            out.append(item)
    return out


def _describe_buffers(sp):
    parts = []
    for name in dir(sp):
        if "buf" not in name.lower():
            continue
        try:
            val = getattr(sp, name)
        except Exception:
            continue
        if isinstance(val, (list, tuple)):
            parts.append("%s=%s[%d]" % (name, type(val).__name__, len(val)))
        elif val is None:
            parts.append("%s=None" % name)
    return ", ".join(parts) or "<none>"


def _as_page_indexed(bufs, sp, page_size: int):
    """Normalize a sub-pool's buffers to one row per page.

    Most pools already store one row per page. Token-indexed pools such as
    ``MLATokenToKVPool`` store one row per token; reshape them into page rows
    as a view so the broadcaster can use uniform page arithmetic.
    """
    size = int(getattr(sp, "size", 0) or 0)
    if not size or not bufs or page_size <= 1:
        return bufs, page_size
    if any(int(t.shape[0]) < size for t in bufs):
        return bufs, page_size
    # Rows >= size means token-indexed; page-indexed pools have size/page rows.
    n_pages = size // page_size
    if n_pages <= 0:
        return bufs, page_size
    out = []
    for t in bufs:
        n = n_pages * page_size
        if int(t.shape[0]) < n:
            return bufs, page_size
        out.append(t[:n].reshape(n_pages, -1))
    return out, page_size


def extract_kv_pools(model_runner, *, auto_discover: bool = False):
    """Return ``(pools, page_sizes)``.

    Missing a sub-pool that attention reads would leave stale KV on non-owner
    ranks after a switch, so extraction fails unless
    ``SGLANG_DP_TP_KV_POOLS_ALLOW_SKIP=1`` explicitly allows skipping.
    """
    import logging
    import os

    logger = logging.getLogger(__name__)
    allow_skip = os.getenv("SGLANG_DP_TP_KV_POOLS_ALLOW_SKIP", "0") == "1"
    pool = getattr(model_runner, "token_to_kv_pool", None)
    if pool is None:
        raise KvPoolError("model_runner has no token_to_kv_pool")

    pools = {}
    page_sizes = {}
    missing = []
    names = list(SUBPOOL_NAMES)
    if auto_discover:
        # The speculative draft owns its own pool object whose sub-pools are not
        # guaranteed to carry the target's four names. Discover anything that
        # looks like a KV sub-pool; the buffer/page_size check below still
        # rejects non-pool attributes.
        for attr in vars(pool):
            if attr.startswith("_") or attr in names:
                continue
            if not (attr.endswith("_kv_pool") or attr.endswith("_pool")):
                continue
            # Flags such as `enable_custom_mem_pool` also end in "_pool"; only a
            # real object/container can be a sub-pool.
            val = getattr(pool, attr, None)
            if not (hasattr(val, "__dict__") or isinstance(val, (list, tuple))):
                continue
            names.append(attr)
    for name in names:
        sp = getattr(pool, name, None)
        if sp is None:
            logger.info("KV sub-pool %s not present, skipping", name)
            continue
        bufs, used = None, None
        for attr in _BUFFER_ATTRS:
            cand = _layer_buffers(getattr(sp, attr, None))
            # ``is not None`` (not truthiness): an *empty* list is a real answer
            # ("this sub-pool was never allocated") and must reach the skip
            # branch below, not fall through as "attribute missing".
            if cand is not None:
                bufs, used = cand, attr
                break
        ps = getattr(sp, "page_size", None)
        if bufs is not None and not bufs:
            # Empty container is legitimate: with online compress disabled
            # (SGLANG_OPT_USE_ONLINE_COMPRESS=0) c4/c128 are never allocated.
            # Nothing to replicate, so skipping is safe. A missing/unknown
            # container is still an error.
            logger.info("KV sub-pool %s is empty (unallocated), skipping", name)
            continue
        if not bufs or not ps:
            missing.append(name)
            msg = (
                "KV sub-pool %s has no extractable page buffers (page_size=%s; %s); "
                "switching would leave stale KV on non-owner ranks. Set "
                "SGLANG_DP_TP_KV_POOLS_ALLOW_SKIP=1 to allow skipping for debugging."
                % (name, ps, _describe_buffers(sp))
            )
            if allow_skip:
                logger.warning(msg)
                continue
            raise KvPoolError(msg)
        if used not in ("kv_buffer", "index_k_with_scale_buffer"):
            logger.info("KV sub-pool %s uses buffer attribute %s", name, used)
        bufs, pages = _as_page_indexed(bufs, sp, int(ps))
        pools[name] = bufs
        page_sizes[name] = pages
        # DSATokenToKVPool carries both `kv_buffer` and `index_k_with_scale_buffer`;
        # don't drop the indexer K-cache when `kv_buffer` matched first.
        if used == "kv_buffer":
            idx_bufs = _layer_buffers(getattr(sp, "index_k_with_scale_buffer", None))
            if idx_bufs:
                idx_bufs, idx_pages = _as_page_indexed(idx_bufs, sp, int(ps))
                pools[f"{name}::index_k_with_scale_buffer"] = idx_bufs
                page_sizes[f"{name}::index_k_with_scale_buffer"] = idx_pages

    if not pools:
        raise KvPoolError(
            "no KV sub-pools extracted (pool type=%s); refusing to continue"
            % type(pool).__name__
        )
    if missing:
        logger.warning("[enter_tp] sub-pools skipped by explicit override: %s", missing)
    return pools, page_sizes


def extract_kv_regions(model_runner):
    """Extract authoritative ``KVRegion`` descriptors when the pool provides them.

    Pools like ``DeepSeekV4TokenToKVPool`` / ``EB5MLAHCATokenToKVPool`` implement
    ``iter_kv_regions()``, which carries the exact addressing for every buffer
    (``SwaMapped`` through ``full_to_swa_index_mapping``, compressed strides
    ``ratio * pool_page_size``, DSA ``full_index_k``, and ``ReqScoped`` C128
    compress states). Returns ``None`` when the pool does not implement
    ``iter_kv_regions()`` so callers can fall back to ``extract_kv_pools``.
    """
    pool = getattr(model_runner, "token_to_kv_pool", None)
    if pool is None:
        raise KvPoolError("model_runner has no token_to_kv_pool")
    iter_fn = getattr(pool, "iter_kv_regions", None)
    if not callable(iter_fn):
        return None
    regions = {r.name: r for r in iter_fn() if getattr(r, "tensors", None)}
    if not regions:
        raise KvPoolError(
            f"iter_kv_regions() returned empty (pool type={type(pool).__name__})"
        )
    return regions
