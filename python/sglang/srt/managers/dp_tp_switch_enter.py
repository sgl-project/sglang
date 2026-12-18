"""Runtime DP->TP decode-view switch protocol.

Enter sequence:
  1. quiesce all ranks (pause + barrier)
  2. collect live requests and owner ranks
  3. gather owner slot metadata and common free slots
  4. assign globally unique req_pool_idx values
  5. allocate per-rank shadow pages
  6. install shared slot mappings
  7. replicate KV pages/rows
  8. flip the attention view
  9. adopt shadow requests into the running batch
 10. resume (always, in ``finally``)

Any failure after flipping the view rolls back to DP. Shadows are skipped by
result/output paths and released only by ``exit_tp``/``flush_shadow_release``
after they leave ``last_batch``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict

__all__ = ["enter_tp", "exit_tp", "EnterTpError"]

logger = logging.getLogger(__name__)


class EnterTpError(RuntimeError):
    """Switch precondition failed or protocol error."""


def _step(msg: str) -> None:
    """Progress marker for the per-subpool KV broadcasts (debug level only)."""
    logger.debug("[enter_tp] %s", msg)


# Skip reasons are bit flags so one all-reduce can carry all of them.
_SKIP_SHADOW = 1 << 0
_SKIP_POOLS = 1 << 1
_SKIP_NO_COMMON_SLOTS = 1 << 2
_SKIP_UNALLOCATED_SLOT = 1 << 3
_SKIP_ALLOC = 1 << 4
_SKIP_SAMPLING = 1 << 5

_SKIP_REASONS = {
    _SKIP_SHADOW: "shadow_release_pending",
    _SKIP_POOLS: "kv_pools_unavailable",
    _SKIP_NO_COMMON_SLOTS: "insufficient_common_free_slots",
    _SKIP_UNALLOCATED_SLOT: "live_req_token_without_slot",
    _SKIP_ALLOC: "shadow_slot_alloc_failed",
    _SKIP_SAMPLING: "unseeded_random_sampling",
}


def _coordinated_max(scheduler, flag: int) -> int:
    """All-rank MAX of a locally computed skip flag.

    Every skip branch in ``enter_tp`` must take a globally identical decision;
    otherwise one rank can return while the others block in a barrier.
    """
    import torch
    import torch.distributed as dist

    group = getattr(scheduler.tp_group, "cpu_group", None)
    if group is None:
        if (getattr(scheduler.tp_group, "world_size", 1) or 1) > 1:
            raise RuntimeError(
                "DP->TP switch needs a CPU process group: every skip decision "
                "must be taken identically on all ranks"
            )
        return int(flag)
    try:
        world = dist.get_world_size(group)
    except Exception:  # noqa: BLE001 - single-rank / group not ready
        return int(flag)
    if world <= 1:
        return int(flag)
    t = torch.tensor([int(flag)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return int(t.item())


def _skip_summary(flag: int, **extra) -> Dict:
    reason = next((r for bit, r in _SKIP_REASONS.items() if flag & bit), "unknown")
    out = {"steps": [], "skipped": reason, "skip_flags": int(flag)}
    out.update(extra)
    return out


def _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank) -> None:
    """Return this rank's freshly allocated shadow slots after a failed switch.

    Only non-owner rows own those slots; the owner's rows are the request's real
    KV and must not be touched.
    """
    import torch

    allocator = scheduler.token_to_kv_pool_allocator
    for rid, slots in (local_slots or {}).items():
        if not slots or owner_by_req.get(rid) == my_rank:
            continue
        try:
            allocator.free(
                torch.tensor(slots, dtype=torch.int64, device=allocator.device)
            )
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp] failed to roll back shadow slots rid=%s", rid)


def _release_reserved_idx(scheduler, installed) -> None:
    """Undo exactly the ``req_pool_idx`` reservations made by ``install_shared_mapping``."""
    pool = scheduler.tp_worker.model_runner.req_to_token_pool
    free = getattr(pool, "free_slots", None)
    gen = getattr(pool, "req_generation", None)
    req_to_token = getattr(pool, "req_to_token", None)
    have = {int(x) for x in free} if free is not None else set()
    for _rid, idx, n in installed or []:
        idx = int(idx)
        if req_to_token is not None and n > 0:
            try:
                req_to_token[idx, : int(n)].zero_()
            except Exception:  # noqa: BLE001
                logger.exception("[enter_tp] failed to clear req_to_token idx=%d", idx)
        if gen is not None:
            gen[idx] = max(0, int(gen[idx]) - 1)
        if free is not None and idx not in have:
            free.append(idx)
            have.add(idx)


def _sync_cuda_for_kv_copy(pools) -> None:
    """Wait for any in-flight forward stream KV writes before reading/broadcasting."""
    import torch

    if not torch.cuda.is_available():
        return
    for val in (pools or {}).values():
        tensors = getattr(val, "tensors", None) if not isinstance(val, (list, tuple)) else val
        if tensors and any(getattr(t, "is_cuda", False) for t in tensors):
            torch.cuda.synchronize()
            return


def _has_unready_live_work(scheduler) -> bool:
    """True when a live request cannot be represented in the shared snapshot.

    ``_live_reqs`` deliberately skips requests without ``output_ids`` (it cannot
    build a decode row for them). Such a request would be silently dropped from
    the adopted batch on its owner rank and then never finish. The same holds
    for an in-flight extend/prefill batch that is about to be merged into
    ``running_batch``, and for a request whose KV does not yet cover the shared
    prefix ``seqlen - 1`` (the last token is re-fed, see ``owner_slots_meta``).

    The bound is ``seqlen - 1``: at the non-overlap loop boundary the last
    token's slot is not allocated yet.
    """
    def _note(why, req=None, batch=None):
        if os.environ.get("SGLANG_DP_TP_PROFILE", "0") != "1":
            return
        now = time.time()
        if now - getattr(scheduler, "_dp_tp_unready_log_ts", 0.0) < 0.5:
            return
        scheduler._dp_tp_unready_log_ts = now
        logger.info(
            "[enter_tp] unready live work: %s batch_mode=%s rid=%s output_len=%s "
            "seqlen=%s kv_alloc=%s kv_committed=%s",
            why,
            getattr(getattr(batch, "forward_mode", None), "name", None),
            getattr(req, "rid", None),
            len(getattr(req, "output_ids", []) or []) if req is not None else None,
            getattr(req, "seqlen", None),
            getattr(getattr(req, "kv", None), "kv_allocated_len", None),
            getattr(getattr(req, "kv", None), "kv_committed_len", None),
        )

    if getattr(scheduler, "chunked_req", None) is not None:
        _note("chunked_req", scheduler.chunked_req)
        return True
    for batch in (scheduler.running_batch, scheduler.last_batch):
        if batch is None:
            continue
        mode = getattr(batch, "forward_mode", None)
        if mode is not None and mode.is_extend():
            # An idle rank can retain the last prefill batch as last_batch
            # (e.g. a one-token HEALTH_CHECK); only live unfinished requests in
            # that batch actually block the shared snapshot.
            if any(
                not r.finished() for r in (getattr(batch, "reqs", None) or [])
            ):
                _note("extend_batch", batch=batch)
                return True
        for req in getattr(batch, "reqs", None) or []:
            if req.finished():
                continue
            if not getattr(req, "output_ids", None):
                _note("no_output_ids", req, batch)
                return True
            kv = getattr(req, "kv", None)
            if kv is not None and int(kv.kv_allocated_len) < int(req.seqlen) - 1:
                _note("kv_short", req, batch)
                return True
    return False


def _has_unsynced_sampling(scheduler) -> bool:
    """True when owner and shadows could sample different tokens in the TP view.

    Every rank samples each shared row on its own. Greedy rows agree because the
    logits agree; seeded sampling (``--enable-deterministic-inference``) agrees
    because the seed is per request. Anything else draws from each rank's own
    RNG, the next input ids diverge, and the sliced o_proj all-reduce mixes
    different tokens from then on.
    """
    from sglang.srt.runtime_context import get_exec

    if get_exec().deterministic.enable_deterministic_inference:
        return False
    for batch in (scheduler.running_batch, scheduler.last_batch):
        for req in getattr(batch, "reqs", None) or []:
            if req.finished():
                continue
            sp = getattr(req, "sampling_params", None)
            if sp is not None and getattr(sp, "top_k", 1) > 1:
                return True
    return False


def enter_tp(scheduler, pools, page_sizes, *, recapture=False, pools_fn=None) -> Dict:
    """Run the synchronous DP->TP switch and return a summary dict."""
    from sglang.srt.layers.cp.cp_decode_attn_tp import (
        dp_decode_attn_tp_requested,
        switch_dp_decode_attn_tp,
    )
    from sglang.srt.managers.dp_tp_batch_share import (
        BatchShareError,
        _alloc_own_prefix_slots,
        adopt_into_running_batch,
        gather_live_slots_and_free,
        install_shared_mapping,
        plan_req_pool_indices,
    )
    from sglang.srt.managers.dp_tp_switch_scheduler import (
        make_quiesce,
        make_resume,
    )
    from sglang.srt.mem_cache.dp_tp_kv_broadcast import (
        broadcast_pages_map,
        broadcast_region_rows_batched,
    )
    from sglang.srt.mem_cache.dp_tp_slot_transfer import pages_of_slot_list
    from sglang.srt.mem_cache.kv_region import KVRegion, RequestCtx

    if dp_decode_attn_tp_requested():
        # Idempotent like exit_tp: a repeated control message must not adopt the
        # same requests twice (second shadow set + second slot allocation).
        return {"changed": False, "reason": "already_in_tp_view"}

    group = scheduler.tp_group.device_group
    quiesce, resume = make_quiesce(scheduler), make_resume(scheduler)
    steps, moved, req_slots = [], 0, {}
    _pt = [time.perf_counter(), {}]

    def _pm(name):
        if os.environ.get("SGLANG_DP_TP_PROFILE", "0") != "1":
            return
        _now = time.perf_counter()
        _pt[1][name] = round((_now - _pt[0]) * 1000.0, 2)
        _pt[0] = _now

    quiesce()
    _pm("quiesce")
    try:
        # A previous exit_tp may have left shadows waiting for `last_batch` to
        # drain. They are not user requests; the live set below must not see
        # them, and entering with them half-released corrupts the batch.
        flush_shadow_release(scheduler)
        # Resolve KV pools after every rank is quiesced so a slow/failing rank
        # cannot return while the others wait at the barrier.
        if pools_fn is not None:
            try:
                pools, page_sizes = pools_fn()
            except Exception as exc:  # noqa: BLE001
                logger.error("[enter_tp] failed to extract KV sub-pools: %s", exc)
                pools = page_sizes = None
        # Rank-local preconditions are reconciled BEFORE any further collective,
        # otherwise one rank returns while the others block in barrier() below.
        local_skip = 0
        if getattr(scheduler, "_dp_tp_shadow_pending", None):
            local_skip |= _SKIP_SHADOW
        if pools is None or page_sizes is None:
            local_skip |= _SKIP_POOLS
        # A request whose KV does not cover its seqlen (prefill -> first decode
        # boundary) or that has no output token yet cannot be snapshotted: its
        # last `req_to_token` entry is uninitialised / it is invisible to
        # `_live_reqs`. Snapshotting one iteration later is always safe.
        try:
            if _has_unready_live_work(scheduler):
                local_skip |= _SKIP_UNALLOCATED_SLOT
        except Exception:  # noqa: BLE001 - never let the probe itself break a switch
            logger.exception("[enter_tp] live-work readiness check failed")
            local_skip |= _SKIP_UNALLOCATED_SLOT
        try:
            if _has_unsynced_sampling(scheduler):
                local_skip |= _SKIP_SAMPLING
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp] sampling determinism check failed")
            local_skip |= _SKIP_SAMPLING
        skip = _coordinated_max(scheduler, local_skip)
        if skip:
            pending = len(getattr(scheduler, "_dp_tp_shadow_pending", None) or [])
            logger.warning(
                "[enter_tp] skipping switch on all ranks: flags=%s pending_shadow=%d pools=%s",
                skip,
                pending,
                pools is not None,
            )
            return _skip_summary(skip, pending=pending)
        owner_by_req, req_slots, common = gather_live_slots_and_free(scheduler)
        steps.append("collect_live")
        steps.append("gather_slots")
        _pm("precheck+collect_live+gather_slots+free")

        # Assign globally unique req_pool_idx values; per-rank allocators can
        # otherwise pick the same slot on different ranks.
        pool = scheduler.tp_worker.model_runner.req_to_token_pool
        plan_err = None
        try:
            global_idx = plan_req_pool_indices(list(req_slots), common)
        except Exception as exc:  # noqa: BLE001
            global_idx = None
            plan_err = exc
        # Only some ranks can fail to place a request (local free lists differ),
        # so reconcile before moving on: a lone early return here leaves the
        # others deadlocked in the broadcast/barrier below.
        if _coordinated_max(
            scheduler, 0 if plan_err is None else _SKIP_NO_COMMON_SLOTS
        ):
            logger.warning(
                "[enter_tp] skipping switch on all ranks: %s (live=%d common_free=%d)",
                plan_err,
                len(req_slots),
                len(common),
            )
            return _skip_summary(
                _SKIP_NO_COMMON_SLOTS,
                live=len(req_slots),
                common_free=len(common),
            )
        logger.info(
            "[enter_tp] assigned global req_pool_idx: %d requests (common_free=%d)",
            len(global_idx),
            len(common),
        )
        _pm("plan_slots")

        # Each rank allocates its own shadow slots; sharing owner slot ids
        # would make shadow tokens share partially owned pages with the copied
        # prefix and break allocator accounting.
        import torch

        my_rank = getattr(scheduler.tp_group, "rank", None)
        local_slots = {}
        installed = []
        legacy_plan = []
        region_save_rows = {}
        local_region_meta = {}
        region_keys = [k for k in sorted(pools) if isinstance(pools[k], KVRegion)]
        legacy_keys = [k for k in sorted(pools) if not isinstance(pools[k], KVRegion)]
        alloc_err = None
        try:
            # Shadows own their prefix pages (allocated from THIS rank's
            # allocator); reusing the owner's slot numbers would make two
            # requests share a page and corrupt the KV on release.
            for rid in sorted(req_slots):
                if owner_by_req[rid] == my_rank:
                    local_slots[rid] = [int(x) for x in req_slots[rid]["slots"]]
                else:
                    local_slots[rid] = _alloc_own_prefix_slots(
                        scheduler, len(req_slots[rid]["slots"])
                    )
            steps.append("alloc_own_slots")
            _pm("alloc_slots")

            # Owner rows are skipped inside the helper: they already own their
            # req_pool_idx.
            install_shared_mapping(
                scheduler,
                req_slots,
                global_idx=global_idx,
                check_free=True,
                local_slots=local_slots,
                owner_by_req=owner_by_req,
                installed_out=installed,
            )
            steps.append("install_mapping")
            _pm("install_mapping")

            # Wait for any in-flight forward_stream writes (and alloc_extend
            # full->swa mapping writes) before inspecting/broadcasting KV.
            _sync_cuda_for_kv_copy(pools)

            # Validate owner save plans and legacy transfer plans BEFORE any
            # collective.
            for rname in region_keys:
                region = pools[rname]
                dev = region.tensors[0].device
                n_rows = int(region.tensors[0].shape[0])
                for rid in sorted(req_slots):
                    if owner_by_req[rid] != my_rank:
                        continue
                    src_ctx = RequestCtx(
                        token_indices=torch.tensor(
                            req_slots[rid]["slots"], dtype=torch.int64, device=dev
                        ),
                        req_pool_idx=int(req_slots[rid]["req_pool_idx"]),
                    )
                    src_rows, side = region.addressing.save_plan(src_ctx)
                    if src_rows.numel() > 0 and (
                        int(src_rows.min().item()) < 0
                        or int(src_rows.max().item()) >= n_rows
                    ):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: source rows out of range (num_rows={n_rows})"
                        )
                    region_save_rows[(rname, rid)] = src_rows
                    local_region_meta[(rname, rid)] = (
                        int(src_rows.numel()),
                        None if side is None else side.tolist(),
                    )

            for subpool in legacy_keys:
                page_size = int(page_sizes[subpool])
                layers = pools[subpool]
                n_pages = int(layers[0].shape[0])
                for rid in sorted(req_slots):
                    src_pages = pages_of_slot_list(req_slots[rid]["slots"], page_size)
                    dst_pages = pages_of_slot_list(local_slots[rid], page_size)
                    if len(src_pages) != len(dst_pages):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: source pages {len(src_pages)}"
                            f" != destination pages {len(dst_pages)}"
                        )
                    if any(p < 0 or p >= n_pages for p in (*src_pages, *dst_pages)):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: page out of range (num_pages={n_pages})"
                        )
                    legacy_plan.append((subpool, rid, src_pages, dst_pages))
        except Exception as exc:  # noqa: BLE001
            logger.exception("[enter_tp] shadow slot/KV planning failed")
            alloc_err = exc
            # Keep local_slots and installed so the rollback below releases
            # everything allocated before the failure.
            legacy_plan = []

        if _coordinated_max(scheduler, 0 if alloc_err is None else _SKIP_ALLOC):
            _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
            _release_reserved_idx(scheduler, installed)
            logger.warning(
                "[enter_tp] skipping switch on all ranks: shadow slot/KV planning failed: %s",
                alloc_err,
            )
            return _skip_summary(_SKIP_ALLOC, live=len(req_slots))

        region_plan = []
        if region_keys:
            gathered_meta = scheduler.tp_group.all_gather_object(local_region_meta)
            merged_meta = {}
            for d in gathered_meta:
                merged_meta.update(d)
            load_err = None
            try:
                for rname in region_keys:
                    region = pools[rname]
                    dev = region.tensors[0].device
                    n_rows = int(region.tensors[0].shape[0])
                    for rid in sorted(req_slots):
                        n_src, side_list = merged_meta[(rname, rid)]
                        if owner_by_req[rid] == my_rank:
                            src_rows = region_save_rows[(rname, rid)]
                            dst_rows = None
                            src_pos = None
                        else:
                            src_rows = None
                            dst_ctx = RequestCtx(
                                token_indices=torch.tensor(
                                    local_slots[rid], dtype=torch.int64, device=dev
                                ),
                                req_pool_idx=int(global_idx[rid]),
                            )
                            side_t = (
                                None
                                if side_list is None
                                else torch.tensor(side_list, dtype=torch.bool)
                            )
                            dst_rows, src_pos = region.addressing.load_plan(
                                dst_ctx, side_t
                            )
                            if dst_rows.numel() > 0 and (
                                int(dst_rows.min().item()) < 0
                                or int(dst_rows.max().item()) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: destination rows out of range (num_rows={n_rows})"
                                )
                        region_plan.append(
                            (rname, rid, src_rows, dst_rows, src_pos, n_src)
                        )
            except Exception as exc:  # noqa: BLE001
                logger.exception("[enter_tp] KVRegion load_plan failed")
                load_err = exc
                region_plan = []

            if _coordinated_max(scheduler, 0 if load_err is None else _SKIP_ALLOC):
                _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
                _release_reserved_idx(scheduler, installed)
                logger.warning(
                    "[enter_tp] skipping switch on all ranks: KVRegion load_plan failed: %s",
                    load_err,
                )
                return _skip_summary(_SKIP_ALLOC, live=len(req_slots))

        # Keep every rank in phase before the first NCCL broadcast.
        scheduler.tp_group.barrier()
        _pm("kv_plan")
        _kv_calls, _kv_bytes = 0, 0
        region_jobs = []
        for rname, rid, src_rows, dst_rows, src_pos, n_src in region_plan:
            region = pools[rname]
            if owner_by_req[rid] != my_rank and region.reset_before_load is not None:
                region.reset_before_load(int(global_idx[rid]))
            _step(f"queue region {rname} {rid} ({n_src} rows)")
            region_jobs.append(
                (
                    region.tensors,
                    src_rows,
                    dst_rows,
                    src_pos,
                    n_src,
                    owner_by_req[rid],
                )
            )
            moved += n_src
        if region_jobs:
            calls, nbytes = broadcast_region_rows_batched(
                region_jobs, group=group
            )
            _kv_calls += calls
            _kv_bytes += nbytes
        for subpool, rid, src_pages, dst_pages in legacy_plan:
            _step(f"broadcast {subpool} {rid}")
            broadcast_pages_map(
                pools[subpool], src_pages, dst_pages, owner_by_req[rid], group=group
            )
            moved += len(src_pages)
            _kv_calls += 1
            _layers = pools[subpool]
            _pb = int(_layers[0][0].numel()) * _layers[0].element_size()
            _kv_bytes += len(src_pages) * _pb * len(_layers)
        steps.append("replicate_kv")
        _pm("replicate_kv")

        switch_dp_decode_attn_tp(
            True,
            scheduler.tp_worker.model_runner.init_decode_cuda_graph
            if recapture
            else None,
        )
        steps.append("switch_attn_view")
        _pm("switch_view")

        # Adopt shadow requests into running_batch with a full prefix_indices.
        adopted = adopt_into_running_batch(
            scheduler,
            req_slots,
            global_idx=global_idx,
            owner_by_req=owner_by_req,
            local_slots=local_slots,
        )
        steps.append("adopt_into_batch")
        _pm("adopt_batch")

        # With overlap one batch is always in flight and only the owner receives
        # its result; that result appends one token after this snapshot and
        # would leave every shadow one step short (mismatched collectives).
        # Drop the owner's pending step so all ranks resume from the snapshot.
        rewound = 0
        marked = 0
        for _rid, _info in req_slots.items():
            if owner_by_req.get(_rid) != my_rank:
                continue
            _req = None
            for _b in (scheduler.running_batch, scheduler.last_batch):
                for _r in getattr(_b, "reqs", None) or []:
                    if str(_r.rid) == str(_rid):
                        _req = _r
                        break
                if _req is not None:
                    break
            if _req is None:
                continue
            from sglang.srt.runtime_context import get_schedule

            if not get_schedule().launches_before_result:
                # Without overlap the previous result is already applied; there
                # is nothing pending to drop and the marker would eat a real
                # token on the next step.
                continue
            # The in-flight batch's result has NOT been applied yet, so the owner
            # usually has nothing to trim here; mark it so its one pending step is
            # dropped when it lands (see batch_result_processor).
            _req._dp_tp_drop_next_step = 1
            marked += 1
            # If the discarded in-flight step crossed a page boundary (or
            # page_size==1), next iter's alloc_for_decode will allocate a new
            # page and overwrite req_to_token[owner_idx, seqlen-1]. Record the
            # old slot so batch_result_processor frees it when this dropped step
            # lands (and exit_tp can cancel it if we exit before it lands).
            _req._dp_tp_orphaned_slot = None
            _kv_o = getattr(_req, "kv", None)
            _pos = int(getattr(_req, "seqlen", 0)) - 1
            _alloc = getattr(scheduler, "token_to_kv_pool_allocator", None)
            _ps = int(getattr(_alloc, "page_size", 1) or 1)
            if (
                _kv_o is not None
                and _pos >= 1
                and int(getattr(_kv_o, "kv_allocated_len", 0)) >= _pos + 1
                and (_ps == 1 or _pos % _ps == 0)
            ):
                _old = int(pool.req_to_token[_kv_o.req_pool_idx, _pos].item())
                _prev = int(pool.req_to_token[_kv_o.req_pool_idx, _pos - 1].item())
                if _old > 0 and (_ps == 1 or _old // _ps != _prev // _ps):
                    _req._dp_tp_orphaned_slot = _old
            _snap = len((_info.get("meta") or {}).get("output_ids") or [])
            _cur = len(_req.output_ids)
            if _cur > _snap:
                _drop = _cur - _snap
                del _req.output_ids[_snap:]
                _kv = getattr(_req, "kv", None)
                if _kv is not None and getattr(_kv, "kv_allocated_len", None):
                    _kv.kv_allocated_len = max(0, int(_kv.kv_allocated_len) - _drop)
                rewound += _drop
        if rewound or marked:
            logger.info(
                "[enter_tp] rewind owners: dropped %d tokens, marked %d in-flight results to drop",
                rewound,
                marked,
            )
        steps.append("rewind_owner")
        _pm("rewind_owner")
        if _pt[1]:
            logger.info(
                "[dp_tp_profile] enter_tp phases_ms=%s kv_broadcast_calls=%d "
                "kv_broadcast_mb=%.1f",
                _pt[1],
                _kv_calls,
                _kv_bytes / (1024.0 * 1024.0),
            )
        scheduler._dp_tp_adopted_rids = set(adopted)
        logger.info(
            "[enter_tp] done: steps=%s live=%d adopted=%d pages_moved=%d",
            steps,
            len(req_slots),
            len(adopted),
            moved,
        )
        return {
            "steps": steps,
            "live": len(req_slots),
            "adopted": len(adopted),
            "pages_moved": moved,
        }
    except Exception:
        # Roll back the view on failure after it has been flipped.
        if "switch_attn_view" in steps:
            try:
                switch_dp_decode_attn_tp(False)
                logger.warning("[enter_tp] rolled attention view back to DP after failure")
            except Exception:
                logger.exception("[enter_tp] failed to roll back attention view")
        raise
    finally:
        resume()


_CUDART = None


def _cudart():
    """Lazily load the CUDA runtime for copy-engine host<->device transfers."""
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    import ctypes

    lib = ctypes.CDLL("libcudart.so")
    lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostRegister.restype = ctypes.c_int
    lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
    lib.cudaHostUnregister.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    _CUDART = lib
    return lib


def _coalesce_row_runs(rows):
    """Coalesce row-indices into (position, row_start, length) runs."""
    runs = []
    if not rows:
        return runs
    start_pos = 0
    start_val = int(rows[0])
    length = 1
    for i in range(1, len(rows)):
        val = int(rows[i])
        if val == start_val + length:
            length += 1
        else:
            runs.append((start_pos, start_val, length))
            start_pos = i
            start_val = val
            length = 1
    runs.append((start_pos, start_val, length))
    return runs


def _swa_page_plan(region, slots, reps_cache=None, cache_key=None):
    """Per token-page SWA rows + mapped mask for a SwaMapped region.

    Mirrors ``SwaMapped.save_plan``/``load_plan`` page state but returns CPU
    page-level lists so the prep/finalize can compare pages across ranks.
    """
    import torch

    addr = region.addressing
    ps = int(addr.page_size)
    if not slots:
        return [], []
    dev = region.tensors[0].device
    reps = None
    key = (cache_key, ps, str(dev))
    if reps_cache is not None and cache_key is not None:
        reps = reps_cache.get(key)
    if reps is None:
        idx = torch.tensor([int(x) for x in slots], dtype=torch.int64, device=dev)
        reps = idx[::ps]
        if reps_cache is not None and cache_key is not None:
            reps_cache[key] = reps
    vals = addr.mapping[reps].cpu().tolist()
    rows = [int(v // ps) for v in vals]
    mapped = [bool(v > 0) for v in vals]
    return rows, mapped


def _swa_pairs_to_ops(pairs):
    """Coalesce (staging_pos, dst_row) pairs into contiguous copy runs."""
    ops = []
    if not pairs:
        return ops
    cur_src, cur_dst = int(pairs[0][0]), int(pairs[0][1])
    length = 1
    for src, dst in pairs[1:]:
        src = int(src)
        dst = int(dst)
        if src == cur_src + length and dst == cur_dst + length:
            length += 1
        else:
            ops.append((cur_src, cur_dst, length))
            cur_src, cur_dst, length = src, dst, 1
    ops.append((cur_src, cur_dst, length))
    return ops


def _page_aligned_rows(slots, stride: int):
    """Row indices for a PageAligned region, vectorized on CPU."""
    import numpy as np

    arr = np.asarray(slots, dtype=np.int64)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    return arr[::stride] // stride


def _coalesce_np_runs(rows):
    """Vectorized (position, row_start, length) coalescing of row indices."""
    import numpy as np

    if rows.size == 0:
        return []
    diffs = np.diff(rows)
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.nonzero(diffs != 1)[0] + 1))
    ends = np.concatenate((starts[1:], np.array([rows.size], dtype=np.int64)))
    return [
        (int(s), int(rows[int(s)]), int(e - s)) for s, e in zip(starts, ends)
    ]


def _pages_from_slots(slots, page_size: int):
    """Vectorized equivalent of pages_of_slot_list for long slot lists."""
    import numpy as np

    arr = np.asarray(slots, dtype=np.int64)
    if arr.size == 0:
        return []
    pages = arr // int(page_size)
    keep = np.ones(pages.size, dtype=bool)
    keep[1:] = pages[1:] != pages[:-1]
    return pages[keep].tolist()


class EnterTpPrepare:
    """In-flight preparation for an automatic DP->TP enter.

    While the DP view keeps decoding, a worker thread stages the static prefix
    of every PageAligned KV region through a shared host buffer registered with
    the CUDA runtime and copies it with the copy engine (D2H on the owner,
    H2D on the mirrors). No GPU SM kernels or NCCL collectives run in the
    background, so this cannot starve or deadlock the cross-rank megamoe /
    DeepGEMM persistent kernels still executing the DP forward.
    ``finish_enter_tp_prepare`` then only copies the tail rows that appeared or
    changed while decoding continued and performs the view flip/adopt/rewind
    under quiesce.
    """

    def __init__(self) -> None:
        self.owner_by_req = {}
        self.req_slots = {}
        self.global_idx = {}
        self.local_slots = {}
        self.installed = []
        self.pools = {}
        self.page_sizes = {}
        self.prep_regions = []
        self.swa_snapshot = {}
        self.copied_rows = {}
        self.rows_copied = 0
        self.prep_ms = {}
        self.thread = None
        self.copy_stream = None
        self.finish_event = None
        self.abort_event = None
        self.copy_result = {}
        self.copy_error = []
        self.host_path = None
        self.flag_path = None
        self.host_fd = None
        self.flag_fd = None
        self.host_mmap = None
        self.host_view = None
        self.host_ptr = None
        self.host_registered = False
        self.host_persistent = False

    def error(self):
        return self.copy_error[0] if self.copy_error else None

    def done(self) -> bool:
        if self.copy_error:
            return True
        # An unrecorded CUDA event queries as complete, so wait for the worker
        # to actually record it before polling the event.
        if not self.copy_result.get("finished", False):
            return False
        if self.finish_event is None:
            return True
        try:
            return bool(self.finish_event.query())
        except Exception:  # noqa: BLE001
            return False


def _alloc_own_continue_slots(scheduler, prefix_len: int, seq_len: int, local_slots):
    """Allocate shadow slots for positions [prefix_len, seq_len), continuing the
    existing page layout from ``local_slots[-1]``.

    Allocating the delta with a fresh prefix-0 allocation would start a new page
    at an arbitrary row position; release_kv_cache frees pages sampled at
    page-aligned row positions, so those pages would leak. Continuing the
    request's last page keeps the row's page alignment intact.
    """
    import torch

    n = int(seq_len) - int(prefix_len)
    if n <= 0:
        return []
    allocator = scheduler.token_to_kv_pool_allocator
    if getattr(allocator, "page_size", 1) == 1 and hasattr(allocator, "alloc"):
        locs = allocator.alloc(n)
    else:
        dev = allocator.device if hasattr(allocator, "device") else "cuda"
        prefix = torch.tensor([int(prefix_len)], dtype=torch.int32, device=dev)
        prefix_cpu = torch.tensor([int(prefix_len)], dtype=torch.int32)
        seq = torch.tensor([int(seq_len)], dtype=torch.int32, device=dev)
        seq_cpu = torch.tensor([int(seq_len)], dtype=torch.int32)
        last_val = (
            int(local_slots[-1]) if int(prefix_len) > 0 and local_slots else 0
        )
        last_loc = torch.tensor([last_val], dtype=torch.int64, device=dev)
        locs = allocator.alloc_extend(
            prefix, prefix_cpu, seq, seq_cpu, last_loc, n
        )
    if locs is None:
        raise RuntimeError(
            f"shadow delta slot allocation failed: prefix={prefix_len} seq={seq_len}"
        )
    return [int(x) for x in locs]


def _cleanup_prep_host(prep: EnterTpPrepare, *, synchronize: bool = False) -> None:
    """Unregister/unmap the shared staged host buffer and remove its files."""
    import ctypes

    if prep.copy_stream is not None and synchronize:
        try:
            prep.copy_stream.synchronize()
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp_prep] cleanup copy_stream synchronize failed")
    if prep.host_persistent:
        # The persistent pool owns the mmap/fds and stays registered for the
        # process lifetime; just drop this switch's references.
        prep.host_view = None
        prep.host_mmap = None
        prep.host_fd = None
        prep.flag_fd = None
        prep.host_path = None
        prep.flag_path = None
        prep.host_ptr = None
        prep.host_registered = False
        return
    if prep.host_registered and prep.host_ptr:
        try:
            rc = _cudart().cudaHostUnregister(ctypes.c_void_p(prep.host_ptr))
            if rc:
                logger.warning("[enter_tp_prep] cudaHostUnregister rc=%s", rc)
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp_prep] cudaHostUnregister failed")
        prep.host_registered = False
    prep.host_view = None
    if prep.host_mmap is not None:
        try:
            prep.host_mmap.close()
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp_prep] host mmap close failed")
        prep.host_mmap = None
    if prep.host_fd is not None:
        try:
            os.close(prep.host_fd)
        except Exception:  # noqa: BLE001
            pass
        prep.host_fd = None
    if prep.flag_fd is not None:
        try:
            os.close(prep.flag_fd)
        except Exception:  # noqa: BLE001
            pass
        prep.flag_fd = None
    for attr in ("host_path", "flag_path"):
        path = getattr(prep, attr)
        if path:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except Exception:  # noqa: BLE001
                logger.exception("[enter_tp_prep] unlink %s failed", path)
            setattr(prep, attr, None)
    prep.host_ptr = None


def init_prep_host_pool(scheduler, pools, max_tokens: int):
    """Allocate + pin a reusable /dev/shm host staging buffer at idle.

    cudaHostRegister on the ~1.5GB buffer blocks concurrent CUDA launches for
    ~177ms; paying it once while the scheduler is idle keeps it out of the
    switch hot path.  All ranks map the same file (deterministic per port) and
    register their own mapping.  Returns None on failure (callers fall back to
    the per-switch temporary buffer).
    """
    import ctypes
    import mmap

    import torch

    from sglang.srt.mem_cache.kv_region import KVRegion, PageAligned, SwaMapped

    if not torch.cuda.is_available():
        return None
    if getattr(scheduler, "_dp_tp_prep_host_pool", None) is not None:
        return scheduler._dp_tp_prep_host_pool
    if not pools:
        return None
    bytes_per_token = 0.0
    for val in pools.values():
        if not isinstance(val, KVRegion):
            continue
        if val.reset_before_load is not None:
            continue
        layers = getattr(val, "tensors", None)
        if not layers:
            continue
        row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
        total_row = row_bytes * len(layers)
        addr = val.addressing
        if isinstance(addr, PageAligned):
            stride = int(getattr(addr, "stride", 0) or 0)
            if stride > 0:
                bytes_per_token += total_row / stride
        elif isinstance(addr, SwaMapped):
            ps = int(
                getattr(addr, "page_size", 0)
                or getattr(addr, "swa_page_size", 0)
                or 1
            )
            bytes_per_token += total_row / max(1, ps)
    if bytes_per_token <= 0:
        return None
    env_mb = os.environ.get("SGLANG_DP_TP_PREP_POOL_MB", "").strip()
    if env_mb:
        try:
            capacity = int(float(env_mb) * 1024 * 1024)
        except ValueError:
            capacity = 0
    else:
        capacity = 0
    if capacity <= 0:
        # max context + slack for several short live requests / page rounding
        capacity = int((int(max_tokens) + 4096) * bytes_per_token * 1.15 + 64 * 1024 * 1024)
    align = 2 * 1024 * 1024
    capacity = ((capacity + align - 1) // align) * align
    if capacity < 64 * 1024 * 1024:
        capacity = 64 * 1024 * 1024

    server_args = getattr(scheduler, "server_args", None)
    port = int(getattr(server_args, "port", 0) or 0)
    world = int(getattr(scheduler.tp_group, "world_size", 1) or 1)
    my_rank = int(getattr(scheduler.tp_group, "rank", 0) or 0)
    base = f"/dev/shm/sgl_dp_tp_prep_pool_{port}_{world}"
    host_path = base + ".buf"
    flag_path = base + ".flag"

    try:
        if my_rank == 0:
            host_fd = os.open(host_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.fstat(host_fd).st_size < capacity:
                    os.ftruncate(host_fd, capacity)
            except Exception:
                os.close(host_fd)
                raise
            flag_fd = os.open(flag_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.fstat(flag_fd).st_size < world:
                    os.ftruncate(flag_fd, world)
                os.pwrite(flag_fd, b"\x00" * world, 0)
            except Exception:
                os.close(flag_fd)
                os.close(host_fd)
                raise
        else:
            deadline = time.time() + 30.0
            while True:
                try:
                    if (
                        os.path.getsize(host_path) >= capacity
                        and os.path.getsize(flag_path) >= world
                    ):
                        break
                except OSError:
                    pass
                if time.time() > deadline:
                    return None
                time.sleep(0.005)
            host_fd = os.open(host_path, os.O_RDWR)
            flag_fd = os.open(flag_path, os.O_RDWR)
        host_mmap = mmap.mmap(host_fd, capacity, access=mmap.ACCESS_WRITE)
        host_view = ctypes.c_char.from_buffer(host_mmap)
        host_ptr = ctypes.addressof(host_view)
        rc = _cudart().cudaHostRegister(
            ctypes.c_void_p(host_ptr), ctypes.c_size_t(capacity), 0
        )
        if rc:
            logger.warning(
                "[enter_tp_prep] persistent host pool cudaHostRegister failed rc=%s bytes=%d",
                rc,
                capacity,
            )
            host_mmap.close()
            os.close(host_fd)
            os.close(flag_fd)
            return None
        pool = {
            "capacity": capacity,
            "path": host_path,
            "flag_path": flag_path,
            "fd": host_fd,
            "flag_fd": flag_fd,
            "mmap": host_mmap,
            "view": host_view,
            "ptr": host_ptr,
            "world": world,
            "rank": my_rank,
            "bytes_per_token": bytes_per_token,
        }
        scheduler._dp_tp_prep_host_pool = pool
        return pool
    except Exception:
        logger.exception("[enter_tp_prep] failed to initialize persistent host staging buffer")
        return None


def start_enter_tp_prepare(scheduler, pools, page_sizes, *, pools_fn=None):
    """Snapshot/allocate/plan an enter_tp and copy the static KV prefix async.

    Returns ``(prep, summary)``; ``prep`` is None when the switch was skipped.
    The DP view keeps running after this returns. ``recapture`` is intentionally
    unsupported here (auto switch uses the pre-captured alt graphs).
    """
    import threading

    from sglang.srt.layers.cp.cp_decode_attn_tp import dp_decode_attn_tp_requested
    from sglang.srt.managers.dp_tp_batch_share import (
        BatchShareError,
        _alloc_own_prefix_slots,
        gather_live_slots_and_free,
        install_shared_mapping,
        plan_req_pool_indices,
    )
    from sglang.srt.managers.dp_tp_switch_scheduler import make_quiesce, make_resume
    from sglang.srt.mem_cache.kv_region import KVRegion, PageAligned, SwaMapped

    if dp_decode_attn_tp_requested():
        return None, {"changed": False, "reason": "already_in_tp_view"}

    quiesce, resume = make_quiesce(scheduler), make_resume(scheduler)
    prep = EnterTpPrepare()
    steps = []
    pt_t0 = time.perf_counter()
    pt = {}

    def _pm(name):
        nonlocal pt_t0
        if os.environ.get("SGLANG_DP_TP_PROFILE", "0") != "1":
            return
        now = time.perf_counter()
        pt[name] = round((now - pt_t0) * 1000.0, 2)
        pt_t0 = now

    quiesce()
    _pm("quiesce")
    try:
        flush_shadow_release(scheduler)
        if pools_fn is not None:
            try:
                pools, page_sizes = pools_fn()
            except Exception as exc:  # noqa: BLE001
                logger.error("[enter_tp_prep] failed to extract KV sub-pools: %s", exc)
                pools = page_sizes = None
        local_skip = 0
        if getattr(scheduler, "_dp_tp_shadow_pending", None):
            local_skip |= _SKIP_SHADOW
        if pools is None or page_sizes is None:
            local_skip |= _SKIP_POOLS
        try:
            if _has_unready_live_work(scheduler):
                local_skip |= _SKIP_UNALLOCATED_SLOT
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp_prep] live-work readiness check failed")
            local_skip |= _SKIP_UNALLOCATED_SLOT
        try:
            if _has_unsynced_sampling(scheduler):
                local_skip |= _SKIP_SAMPLING
        except Exception:  # noqa: BLE001
            logger.exception("[enter_tp_prep] sampling determinism check failed")
            local_skip |= _SKIP_SAMPLING
        skip = _coordinated_max(scheduler, local_skip)
        if skip:
            pending = len(getattr(scheduler, "_dp_tp_shadow_pending", None) or [])
            logger.warning(
                "[enter_tp_prep] skipping switch on all ranks: flags=%s pending_shadow=%d pools=%s",
                skip,
                pending,
                pools is not None,
            )
            return None, _skip_summary(skip, pending=pending)

        owner_by_req, req_slots, common = gather_live_slots_and_free(scheduler)
        steps.extend(("collect_live", "gather_slots"))
        _pm("collect_live+gather_slots")

        pool = scheduler.tp_worker.model_runner.req_to_token_pool
        try:
            global_idx = plan_req_pool_indices(list(req_slots), common)
            plan_err = None
        except Exception as exc:  # noqa: BLE001
            global_idx = None
            plan_err = exc
        if _coordinated_max(
            scheduler, 0 if plan_err is None else _SKIP_NO_COMMON_SLOTS
        ):
            logger.warning(
                "[enter_tp_prep] skipping switch on all ranks: %s (live=%d common_free=%d)",
                plan_err,
                len(req_slots),
                len(common),
            )
            return None, _skip_summary(
                _SKIP_NO_COMMON_SLOTS,
                live=len(req_slots),
                common_free=len(common),
            )
        _pm("plan_slots")
        import ctypes
        import mmap
        import uuid

        import torch

        my_rank = getattr(scheduler.tp_group, "rank", None)
        local_slots = {}
        installed = []
        region_keys = [k for k in sorted(pools) if isinstance(pools[k], KVRegion)]
        legacy_keys = [k for k in sorted(pools) if not isinstance(pools[k], KVRegion)]
        prep_regions = [
            rname
            for rname in region_keys
            if isinstance(pools[rname].addressing, PageAligned)
            and pools[rname].reset_before_load is None
        ]
        swa_regions = [
            rname
            for rname in region_keys
            if isinstance(pools[rname].addressing, SwaMapped)
            and pools[rname].reset_before_load is None
        ]

        alloc_err = None
        owner_runs_cpu = {}
        local_prep_meta = {}
        local_swa_owner_meta = {}
        swa_reps_cache = {}
        try:
            for rid in sorted(req_slots):
                if owner_by_req[rid] == my_rank:
                    local_slots[rid] = [int(x) for x in req_slots[rid]["slots"]]
                else:
                    local_slots[rid] = _alloc_own_prefix_slots(
                        scheduler, len(req_slots[rid]["slots"])
                    )
            steps.append("alloc_own_slots")
            _pm("alloc_slots")

            install_shared_mapping(
                scheduler,
                req_slots,
                global_idx=global_idx,
                check_free=True,
                local_slots=local_slots,
                owner_by_req=owner_by_req,
                installed_out=installed,
            )
            steps.append("install_mapping")
            _pm("install_mapping")

            _sync_cuda_for_kv_copy(pools)
            _pm("sync_cuda")

            # PageAligned rows are positional: row k corresponds to token index
            # k * stride and row number slot // stride. Compute the whole plan
            # on CPU so no GPU tensor / .item() sync stalls the quiesced window.
            # Skip each request/region's last row (it may still be updated as
            # the page fills) and prepare the rest in the background.
            for rname in prep_regions:
                region = pools[rname]
                layers = region.tensors
                n_rows = int(layers[0].shape[0])
                stride = int(region.addressing.stride)
                if stride <= 0:
                    raise BatchShareError(
                        f"region {rname} PageAligned invalid stride {stride}"
                    )
                row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
                for layer in layers[1:]:
                    if int(layer[0].numel()) * layer.element_size() != row_bytes:
                        raise BatchShareError(
                            f"region {rname} layers have mismatched row bytes"
                        )
                for rid in sorted(req_slots):
                    if owner_by_req[rid] != my_rank:
                        continue
                    rows = _page_aligned_rows(req_slots[rid]["slots"], stride)
                    if rows.size and (
                        int(rows.min()) < 0 or int(rows.max()) >= n_rows
                    ):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: source rows out of range (num_rows={n_rows})"
                        )
                    ncopy = max(0, int(rows.size) - 1)
                    owner_runs_cpu[(rname, rid)] = _coalesce_np_runs(rows[:ncopy])
                    local_prep_meta[(rname, rid)] = ncopy

            # SwaMapped (SWA page ring): stage every mapped token page except
            # the last (possibly still filling) page. Finish compares page-level
            # owner/shadow row mappings and copies only changed/new pages.
            for rname in swa_regions:
                region = pools[rname]
                layers = region.tensors
                n_rows = int(layers[0].shape[0])
                row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
                for layer in layers[1:]:
                    if int(layer[0].numel()) * layer.element_size() != row_bytes:
                        raise BatchShareError(
                            f"region {rname} layers have mismatched row bytes"
                        )
                for rid in sorted(req_slots):
                    if owner_by_req[rid] != my_rank:
                        continue
                    rows, mapped = _swa_page_plan(
                        region,
                        req_slots[rid]["slots"],
                        swa_reps_cache,
                        ("prep_own", rid),
                    )
                    if rows and (min(rows) < 0 or max(rows) >= n_rows):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: SwaMapped source rows out of range"
                            f" (num_rows={n_rows})"
                        )
                    last_idx = len(rows) - 1
                    side = [
                        bool(mapped[i] and i != last_idx) for i in range(len(rows))
                    ]
                    saved = [rows[i] for i in range(len(rows)) if side[i]]
                    local_swa_owner_meta[(rname, rid)] = {
                        "side": side,
                        "owner_rows": rows,
                        "owner_mapped": mapped,
                    }
                    local_prep_meta[(rname, rid)] = len(saved)

            for subpool in legacy_keys:
                # Legacy subpools are copied at finish time (their page layout
                # can be ring-like); validate now only to fail early.
                page_size = int(page_sizes[subpool])
                layers = pools[subpool]
                n_pages = int(layers[0].shape[0])
                for rid in sorted(req_slots):
                    src_pages = _pages_from_slots(req_slots[rid]["slots"], page_size)
                    dst_pages = _pages_from_slots(local_slots[rid], page_size)
                    if len(src_pages) != len(dst_pages):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: source pages {len(src_pages)}"
                            f" != destination pages {len(dst_pages)}"
                        )
                    if any(p < 0 or p >= n_pages for p in (*src_pages, *dst_pages)):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: page out of range (num_pages={n_pages})"
                        )
        except Exception as exc:  # noqa: BLE001
            logger.exception("[enter_tp_prep] shadow slot/KV planning failed")
            alloc_err = exc
            owner_runs_cpu = {}
            local_prep_meta = {}
            local_swa_owner_meta = {}

        if _coordinated_max(scheduler, 0 if alloc_err is None else _SKIP_ALLOC):
            _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
            _release_reserved_idx(scheduler, installed)
            logger.warning(
                "[enter_tp_prep] skipping switch on all ranks: shadow slot/KV planning failed: %s",
                alloc_err,
            )
            return None, _skip_summary(_SKIP_ALLOC, live=len(req_slots))

        # Share owner row counts so every rank builds the same job list.
        gathered_meta = scheduler.tp_group.all_gather_object(local_prep_meta)
        merged_copy = {}
        for d in gathered_meta:
            merged_copy.update(d)
        if prep_regions:
            missing = [
                (rname, rid)
                for rname in prep_regions
                for rid in sorted(req_slots)
                if (rname, rid) not in merged_copy
            ]
            if missing:
                _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
                _release_reserved_idx(scheduler, installed)
                raise BatchShareError(
                    f"prep KV plan missing owner metadata: {missing[:4]}"
                )
        merged_swa_owner = {}
        if swa_regions:
            gathered_swa_owner = scheduler.tp_group.all_gather_object(
                local_swa_owner_meta
            )
            for d in gathered_swa_owner:
                merged_swa_owner.update(d)
            missing = [
                (rname, rid)
                for rname in swa_regions
                for rid in sorted(req_slots)
                if (rname, rid) not in merged_swa_owner
            ]
            if missing:
                _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
                _release_reserved_idx(scheduler, installed)
                raise BatchShareError(
                    f"prep SwaMapped plan missing owner metadata: {missing[:4]}"
                )

        jobs_cpu = []
        copied_rows = {}
        rows_copied = 0
        stage_bytes = 0
        region_rows = {}
        region_bytes = {}
        for rname in prep_regions:
            region = pools[rname]
            layers = region.tensors
            n_rows = int(layers[0].shape[0])
            row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
            stride = int(region.addressing.stride)
            for rid in sorted(req_slots):
                ncopy = int(merged_copy.get((rname, rid), 0))
                copied_rows[(rname, rid)] = ncopy
                if ncopy <= 0:
                    continue
                if owner_by_req[rid] == my_rank:
                    src_runs = owner_runs_cpu[(rname, rid)]
                    run_rows = sum(r[2] for r in src_runs)
                    if run_rows != ncopy:
                        raise BatchShareError(
                            f"request  {rid} region {rname}: prep source rows {run_rows} != {ncopy}"
                        )
                    dst_runs = None
                else:
                    rows = _page_aligned_rows(local_slots[rid], stride)
                    if rows.size and (
                        int(rows.min()) < 0 or int(rows.max()) >= n_rows
                    ):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: destination rows out of range (num_rows={n_rows})"
                        )
                    if int(rows.size) < ncopy:
                        raise BatchShareError(
                            f"request  {rid} region {rname}: dst rows {rows.size} < {ncopy}"
                        )
                    src_runs = None
                    dst_runs = _coalesce_np_runs(rows[:ncopy])
                nbytes_job = len(layers) * ncopy * row_bytes
                jobs_cpu.append(
                    {
                        "layers": layers,
                        "src_rank": int(owner_by_req[rid]),
                        "n_src": ncopy,
                        "row_bytes": row_bytes,
                        "src_runs": src_runs,
                        "dst_runs": dst_runs,
                        "offset": stage_bytes,
                        "layer_stride": ncopy * row_bytes,
                        "rname": rname,
                        "rid": rid,
                    }
                )
                stage_bytes += nbytes_job
                region_rows[rname] = region_rows.get(rname, 0) + ncopy
                region_bytes[rname] = region_bytes.get(rname, 0) + nbytes_job
                rows_copied += ncopy

        swa_snapshot = {}
        swa_reps_build_cache = {}
        for rname in swa_regions:
            region = pools[rname]
            layers = region.tensors
            n_rows = int(layers[0].shape[0])
            row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
            for rid in sorted(req_slots):
                meta = merged_swa_owner[(rname, rid)]
                side = meta["side"]
                owner_rows = meta["owner_rows"]
                owner_mapped = meta["owner_mapped"]
                saved_rows = [
                    owner_rows[i] for i in range(len(owner_rows)) if side[i]
                ]
                n_src = len(saved_rows)
                if owner_by_req[rid] == my_rank:
                    src_runs = _coalesce_row_runs(saved_rows)
                    dst_runs = None
                    swa_snapshot[(rname, rid)] = {
                        "side": side,
                        "owner_rows": owner_rows,
                        "owner_mapped": owner_mapped,
                        "shadow_rows": None,
                        "shadow_mapped": None,
                    }
                else:
                    srows, smapped = _swa_page_plan(
                        region,
                        local_slots[rid],
                        swa_reps_build_cache,
                        ("prep_loc", rid),
                    )
                    if len(srows) != len(owner_rows):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: SwaMapped page count "
                            f"{len(srows)} != owner {len(owner_rows)}"
                        )
                    if srows and (min(srows) < 0 or max(srows) >= n_rows):
                        raise BatchShareError(
                            f"request  {rid} region {rname}: SwaMapped destination rows out of range"
                            f" (num_rows={n_rows})"
                        )
                    pairs = []
                    pos = 0
                    for p in range(len(side)):
                        if not side[p]:
                            continue
                        if p < len(smapped) and smapped[p]:
                            pairs.append((pos, srows[p]))
                        pos += 1
                    src_runs = None
                    dst_runs = _swa_pairs_to_ops(pairs)
                    swa_snapshot[(rname, rid)] = {
                        "side": side,
                        "owner_rows": owner_rows,
                        "owner_mapped": owner_mapped,
                        "shadow_rows": srows,
                        "shadow_mapped": smapped,
                    }
                nbytes_job = len(layers) * n_src * row_bytes
                if n_src > 0:
                    jobs_cpu.append(
                        {
                            "layers": layers,
                            "src_rank": int(owner_by_req[rid]),
                            "n_src": n_src,
                            "row_bytes": row_bytes,
                            "src_runs": src_runs,
                            "dst_runs": dst_runs,
                            "offset": stage_bytes,
                            "layer_stride": n_src * row_bytes,
                            "rname": rname,
                            "rid": rid,
                        }
                    )
                copied_rows[(rname, rid)] = n_src
                stage_bytes += nbytes_job
                region_rows[rname] = region_rows.get(rname, 0) + n_src
                region_bytes[rname] = region_bytes.get(rname, 0) + nbytes_job
                rows_copied += n_src
        _pm("kv_prep_plan")

        # Whole-rank barrier also guarantees the shared-file creator (rank 0)
        # has finished truncating the file before the other ranks mmap it.
        scheduler.tp_group.barrier()
        prep.owner_by_req = owner_by_req
        prep.req_slots = req_slots
        prep.global_idx = global_idx
        prep.local_slots = local_slots
        prep.installed = installed
        prep.pools = pools
        prep.page_sizes = page_sizes
        prep.prep_regions = prep_regions
        prep.swa_snapshot = swa_snapshot
        prep.copied_rows = copied_rows
        prep.rows_copied = rows_copied
        prep.prep_ms = dict(pt)

        device_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        copy_stream = (
            torch.cuda.Stream(device=device_index) if torch.cuda.is_available() else None
        )
        finish_event = torch.cuda.Event() if torch.cuda.is_available() else None
        worker_done = threading.Event()
        abort_event = threading.Event()
        copy_result = prep.copy_result
        copy_error = prep.copy_error

        rounded = ((stage_bytes + 4095) // 4096) * 4096 if stage_bytes > 0 else 0
        host_ptr = None
        host_fd = None
        flag_fd = None
        host_mmap = None
        host_view = None
        if rounded > 0:
            pool = getattr(scheduler, "_dp_tp_prep_host_pool", None)
            use_pool = bool(
                pool
                and pool.get("ptr")
                and int(pool.get("capacity", 0)) >= rounded
            )
            # All ranks must make the same pool-vs-temp choice.
            if _coordinated_max(scheduler, 0 if use_pool else 1):
                use_pool = False
            import torch.distributed as dist

            world = int(dist.get_world_size())
            if use_pool:
                prep.host_persistent = True
                host_path = pool["path"]
                flag_path = pool["flag_path"]
                host_fd = pool["fd"]
                flag_fd = pool["flag_fd"]
                host_mmap = pool["mmap"]
                host_view = pool["view"]
                host_ptr = pool["ptr"]
                prep.host_path = host_path
                prep.flag_path = flag_path
                prep.host_fd = host_fd
                prep.flag_fd = flag_fd
                prep.host_mmap = host_mmap
                prep.host_view = host_view
                prep.host_ptr = host_ptr
                # Reset the persistent ready flags before any rank's worker starts.
                if my_rank == 0:
                    os.pwrite(flag_fd, b"\x00" * world, 0)
                scheduler.tp_group.barrier()
            else:
                uid = uuid.uuid4().hex if my_rank == 0 else None
                ids = scheduler.tp_group.all_gather_object(uid)
                uid = next((x for x in ids if x), None)
                if uid is None:
                    raise BatchShareError("prep shared buffer uid missing")
                host_path = f"/dev/shm/sgl_dp_tp_prep_{uid}"
                flag_path = host_path + ".flag"
                prep.host_path = host_path
                prep.flag_path = flag_path
                if my_rank == 0:
                    host_fd = os.open(
                        host_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600
                    )
                    os.ftruncate(host_fd, rounded)
                    flag_fd = os.open(
                        flag_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600
                    )
                    os.ftruncate(flag_fd, world)
                scheduler.tp_group.barrier()
                if my_rank != 0:
                    host_fd = os.open(host_path, os.O_RDWR)
                    flag_fd = os.open(flag_path, os.O_RDWR)
                host_mmap = mmap.mmap(host_fd, rounded, access=mmap.ACCESS_WRITE)
                host_view = ctypes.c_char.from_buffer(host_mmap)
                host_ptr = ctypes.addressof(host_view)
                prep.host_fd = host_fd
                prep.flag_fd = flag_fd
                prep.host_mmap = host_mmap
                prep.host_view = host_view
                prep.host_ptr = host_ptr

        owner_jobs = [
            j for j in jobs_cpu if j["src_rank"] == my_rank and j["src_runs"]
        ]
        recv_jobs = [
            j for j in jobs_cpu if j["src_rank"] != my_rank and j["dst_runs"]
        ]
        needed_owners = sorted({j["src_rank"] for j in recv_jobs})

        # Throttle copy-engine bursts so MegaMoE persistent kernels can run in
        # the gaps instead of waiting for the whole transfer (trace shows a
        # continuous H2D/D2H copy blocks MegaMoE on that GPU until completion,
        # which then stalls all ranks at the EP barrier).
        try:
            _chunk_mb = float(os.environ.get("SGLANG_DP_TP_COPY_CHUNK_MB", "16"))
        except ValueError:
            _chunk_mb = 16.0
        try:
            _gap_ms = float(os.environ.get("SGLANG_DP_TP_COPY_GAP_MS", "0.1"))
        except ValueError:
            _gap_ms = 0.1
        copy_chunk_bytes = max(1, int(_chunk_mb * 1024 * 1024)) if _chunk_mb > 0 else 1 << 62
        copy_gap_s = max(0.0, _gap_ms / 1000.0)

        def _worker():
            try:
                if torch.cuda.is_available():
                    torch.cuda.set_device(device_index)
                if rounded > 0:
                    cudart = _cudart()
                    if not prep.host_persistent:
                        rc = cudart.cudaHostRegister(
                            ctypes.c_void_p(host_ptr), ctypes.c_size_t(rounded), 0
                        )
                        if rc:
                            raise RuntimeError(
                                f"cudaHostRegister failed rc={rc} bytes={rounded}"
                            )
                        prep.host_registered = True
                    stream_handle = ctypes.c_void_p(copy_stream.cuda_stream)
                    throttle_event = (
                        torch.cuda.Event()
                        if (copy_gap_s > 0.0 and torch.cuda.is_available())
                        else None
                    )

                    def _copy_async(dst_addr, src_addr, nbytes, kind, label):
                        off = 0
                        while off < nbytes:
                            n = min(copy_chunk_bytes, nbytes - off)
                            rc = cudart.cudaMemcpyAsync(
                                ctypes.c_void_p(dst_addr + off),
                                ctypes.c_void_p(src_addr + off),
                                ctypes.c_size_t(n),
                                kind,
                                stream_handle,
                            )
                            if rc:
                                raise RuntimeError(
                                    f"prep {label} memcpy failed rc={rc} nbytes={n}"
                                )
                            off += n
                            if throttle_event is not None:
                                throttle_event.record(copy_stream)
                                while not throttle_event.query():
                                    if abort_event.is_set():
                                        raise RuntimeError("prep aborted")
                                    time.sleep(0.00005)
                                time.sleep(copy_gap_s)

                    with torch.cuda.stream(copy_stream):
                        for job in owner_jobs:
                            layers = job["layers"]
                            rb = job["row_bytes"]
                            lstride = job["layer_stride"]
                            off = job["offset"]
                            for layer_idx, layer in enumerate(layers):
                                base = off + layer_idx * lstride
                                tptr = int(layer.data_ptr())
                                for k_start, row_start, run_len in job["src_runs"]:
                                    nbytes = run_len * rb
                                    _copy_async(
                                        host_ptr + base + k_start * rb,
                                        tptr + row_start * rb,
                                        nbytes,
                                        2,  # cudaMemcpyDeviceToHost
                                        "D2H",
                                    )
                    if owner_jobs:
                        owner_event = torch.cuda.Event()
                        owner_event.record(copy_stream)
                        while not owner_event.query():
                            if abort_event.is_set():
                                raise RuntimeError("prep aborted")
                            time.sleep(0.0002)
                        os.pwrite(flag_fd, b"\x01", int(my_rank))
                    for owner in needed_owners:
                        while True:
                            if abort_event.is_set():
                                raise RuntimeError("prep aborted")
                            if os.pread(flag_fd, 1, int(owner)) == b"\x01":
                                break
                            time.sleep(0.0002)
                    with torch.cuda.stream(copy_stream):
                        for job in recv_jobs:
                            layers = job["layers"]
                            rb = job["row_bytes"]
                            lstride = job["layer_stride"]
                            off = job["offset"]
                            for layer_idx, layer in enumerate(layers):
                                base = off + layer_idx * lstride
                                tptr = int(layer.data_ptr())
                                for k_start, row_start, run_len in job["dst_runs"]:
                                    nbytes = run_len * rb
                                    _copy_async(
                                        tptr + row_start * rb,
                                        host_ptr + base + k_start * rb,
                                        nbytes,
                                        1,  # cudaMemcpyHostToDevice
                                        "H2D",
                                    )
                    copy_result["calls"] = len(jobs_cpu)
                    copy_result["bytes"] = int(stage_bytes)
                if finish_event is not None:
                    finish_event.record(copy_stream)
                copy_result["finished"] = True
            except BaseException as exc:  # noqa: BLE001
                copy_error.append(exc)
            finally:
                worker_done.set()

        prep.copy_stream = copy_stream
        prep.finish_event = finish_event
        prep.abort_event = abort_event
        thread = threading.Thread(
            target=_worker, name="dp_tp_enter_prep", daemon=True
        )
        prep.thread = thread
        thread.start()
        steps.append("start_async_kv_prep")
        logger.info(
            "[enter_tp_prep] async prep started: live=%d prep_regions=%s rows=%d "
            "pages_moved=%d stage_mb=%.1f region_rows=%s phases_ms=%s",
            len(req_slots),
            prep_regions,
            rows_copied,
            sum(n for n in merged_copy.values()),
            stage_bytes / (1024.0 * 1024.0),
            region_rows,
            prep.prep_ms,
        )
        return prep, {
            "prepared": True,
            "steps": steps,
            "live": len(req_slots),
            "pages_moved": sum(n for n in merged_copy.values()),
            "prep_regions": prep_regions,
            "swa_regions": swa_regions,
            "stage_bytes": stage_bytes,
        }
    finally:
        resume()


def abort_enter_tp_prepare(scheduler, prep: EnterTpPrepare, *, reason: str = "") -> Dict:
    """Roll back a prepared-but-never-finished switch and release its pages."""
    if prep is None:
        return {"aborted": reason or "no_prep"}
    if prep.abort_event is not None:
        prep.abort_event.set()
    if prep.thread is not None:
        prep.thread.join(timeout=5.0)
    if prep.thread is None or not prep.thread.is_alive():
        _cleanup_prep_host(prep, synchronize=True)
    else:
        logger.error("[enter_tp_prep] abort: worker thread still alive, skip host cleanup")
    my_rank = getattr(scheduler.tp_group, "rank", None)
    _release_shadow_slots(scheduler, prep.local_slots, prep.owner_by_req, my_rank)
    _release_reserved_idx(scheduler, prep.installed)
    return {
        "aborted": reason or "aborted",
        "live": len(prep.req_slots),
        "error": None if prep.error() is None else repr(prep.error()),
    }


def finish_enter_tp_prepare(
    scheduler,
    prep: EnterTpPrepare,
    *,
    recapture: bool = False,
    global_idx_override=None,
):
    """Finalize a prepared DP->TP enter: copy the tail, flip view, adopt."""
    from sglang.srt.layers.cp.cp_decode_attn_tp import switch_dp_decode_attn_tp
    from sglang.srt.managers.dp_tp_batch_share import (
        BatchShareError,
        adopt_into_running_batch,
        gather_live_slots_and_free,
    )
    from sglang.srt.managers.dp_tp_switch_scheduler import make_quiesce, make_resume
    from sglang.srt.mem_cache.dp_tp_kv_broadcast import (
        broadcast_pages_map,
        broadcast_region_rows_batched,
    )
    from sglang.srt.mem_cache.kv_region import KVRegion, RequestCtx, SwaMapped

    quiesce, resume = make_quiesce(scheduler), make_resume(scheduler)
    steps = []
    pt_t0 = time.perf_counter()
    pt = {}

    def _pm(name):
        nonlocal pt_t0
        if os.environ.get("SGLANG_DP_TP_PROFILE", "0") != "1":
            return
        now = time.perf_counter()
        pt[name] = round((now - pt_t0) * 1000.0, 2)
        pt_t0 = now

    quiesce()
    _pm("quiesce")
    try:
        flush_shadow_release(scheduler)
        if prep.thread is not None:
            prep.thread.join(timeout=5.0)
        _cleanup_prep_host(prep, synchronize=True)
        if prep.error() is not None:
            erase_pages = prep.local_slots
            my_rank = getattr(scheduler.tp_group, "rank", None)
            _release_shadow_slots(scheduler, erase_pages, prep.owner_by_req, my_rank)
            _release_reserved_idx(scheduler, prep.installed)
            return {
                "aborted": "prep_copy_error",
                "error": repr(prep.error()),
                "live": len(prep.req_slots),
            }
        pools, page_sizes = prep.pools, prep.page_sizes
        if not pools or not page_sizes:
            my_rank = getattr(scheduler.tp_group, "rank", None)
            _release_shadow_slots(scheduler, prep.local_slots, prep.owner_by_req, my_rank)
            _release_reserved_idx(scheduler, prep.installed)
            return {"aborted": "pools_unavailable", "live": len(prep.req_slots)}

        local_skip = 0
        if getattr(scheduler, "_dp_tp_shadow_pending", None):
            local_skip |= _SKIP_SHADOW
        try:
            if _has_unready_live_work(scheduler):
                local_skip |= _SKIP_UNALLOCATED_SLOT
        except Exception:  # noqa: BLE001
            local_skip |= _SKIP_UNALLOCATED_SLOT
        try:
            if _has_unsynced_sampling(scheduler):
                local_skip |= _SKIP_SAMPLING
        except Exception:  # noqa: BLE001
            local_skip |= _SKIP_SAMPLING
        skip = _coordinated_max(scheduler, local_skip)
        if skip:
            my_rank = getattr(scheduler.tp_group, "rank", None)
            _release_shadow_slots(scheduler, prep.local_slots, prep.owner_by_req, my_rank)
            _release_reserved_idx(scheduler, prep.installed)
            return _skip_summary(skip, live=len(prep.req_slots))

        owner_by_req, req_slots_final, _common = gather_live_slots_and_free(scheduler)
        _pm("collect_live+gather_slots")
        live_same = (
            owner_by_req == prep.owner_by_req
            and set(req_slots_final) == set(prep.req_slots)
        )
        prefix_ok = live_same
        if prefix_ok:
            for rid, m_snap in prep.req_slots.items():
                m_final = req_slots_final[rid]
                if len(m_final["slots"]) < len(m_snap["slots"]) or m_final[
                    "slots"
                ][: len(m_snap["slots"])] != list(m_snap["slots"]):
                    prefix_ok = False
                    break
        if not live_same or not prefix_ok:
            logger.warning(
                "[enter_tp_prep] finalize aborted: live_same=%s prefix_ok=%s",
                live_same,
                prefix_ok,
            )
            my_rank = getattr(scheduler.tp_group, "rank", None)
            _release_shadow_slots(scheduler, prep.local_slots, prep.owner_by_req, my_rank)
            _release_reserved_idx(scheduler, prep.installed)
            return {
                "aborted": "live_or_prefix_changed",
                "live_same": live_same,
                "prefix_ok": prefix_ok,
                "live": len(req_slots_final),
            }

        import torch

        my_rank = getattr(scheduler.tp_group, "rank", None)
        pool = scheduler.tp_worker.model_runner.req_to_token_pool
        dev = pool.req_to_token.device
        global_idx = prep.global_idx
        local_slots = {
            rid: list(prep.local_slots[rid]) for rid in req_slots_final
        }
        extended_lens = {}
        delta_slots_added = {}
        alloc_err = None
        try:
            for rid in sorted(req_slots_final):
                if owner_by_req[rid] == my_rank:
                    local_slots[rid] = [
                        int(x) for x in req_slots_final[rid]["slots"]
                    ]
                    continue
                n_snap = len(prep.local_slots[rid])
                n_final = len(req_slots_final[rid]["slots"])
                n_delta = n_final - n_snap
                if n_delta > 0:
                    extra = _alloc_own_continue_slots(
                        scheduler, n_snap, n_final, local_slots[rid]
                    )
                    local_slots[rid].extend(int(x) for x in extra)
                    delta_slots_added[rid] = extra
                    idx = int(global_idx[rid])
                    pool.write(
                        (idx, slice(n_snap, n_final)),
                        torch.tensor(
                            [int(x) for x in extra],
                            dtype=torch.int64,
                            device=dev,
                        ),
                    )
                    extended_lens[rid] = n_final
                else:
                    extended_lens[rid] = n_snap
        except Exception as exc:  # noqa: BLE001
            logger.exception("[enter_tp_prep] failed to allocate delta shadow slots")
            alloc_err = exc
        if _coordinated_max(scheduler, 0 if alloc_err is None else _SKIP_ALLOC):
            installed_n = [
                (rid, idx, extended_lens.get(rid, n))
                for rid, idx, n in prep.installed
            ]
            _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
            _release_reserved_idx(scheduler, installed_n)
            return {"aborted": "delta_alloc_failed", "error": repr(alloc_err)}

        _pm("delta_alloc+mapping")

        region_keys = [k for k in sorted(pools) if isinstance(pools[k], KVRegion)]
        swa_regions = [
            k
            for k in region_keys
            if isinstance(pools[k].addressing, SwaMapped)
        ]
        swa_region_set = set(swa_regions)
        other_regions = [k for k in region_keys if k not in swa_region_set]
        legacy_keys = [k for k in sorted(pools) if not isinstance(pools[k], KVRegion)]
        prep_regions = set(prep.prep_regions)
        swa_snapshot = getattr(prep, "swa_snapshot", {}) or {}
        region_plan = []
        region_jobs = []
        moved = prep.rows_copied
        legacy_plan = []
        local_region_meta = {}
        owner_src_full = {}
        plan_t0 = time.perf_counter()
        try:
            for rname in other_regions:
                region = pools[rname]
                dev_r = region.tensors[0].device
                n_rows = int(region.tensors[0].shape[0])
                is_pag = rname in prep_regions
                stride = int(region.addressing.stride) if is_pag else 0
                for rid in sorted(req_slots_final):
                    if owner_by_req[rid] == my_rank:
                        n_copied = (
                            int(prep.copied_rows.get((rname, rid), 0))
                            if is_pag
                            else 0
                        )
                        if is_pag:
                            rows = _page_aligned_rows(
                                req_slots_final[rid]["slots"], stride
                            )
                            if int(rows.size) < n_copied:
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: final rows "
                                    f"{rows.size} < copied {n_copied}"
                                )
                            rows = rows[n_copied:]
                            if rows.size and (
                                int(rows.min()) < 0 or int(rows.max()) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: source rows out of range"
                                    f" (num_rows={n_rows})"
                                )
                            src_rows = torch.from_numpy(rows)
                            side = None
                        else:
                            slots = [
                                int(x) for x in req_slots_final[rid]["slots"]
                            ]
                            ctx = RequestCtx(
                                token_indices=torch.tensor(
                                    slots, dtype=torch.int64, device=dev_r
                                ),
                                req_pool_idx=int(
                                    req_slots_final[rid]["req_pool_idx"]
                                ),
                            )
                            src_rows, side = region.addressing.save_plan(ctx)
                            if src_rows.numel() > 0 and (
                                int(src_rows.min().item()) < 0
                                or int(src_rows.max().item()) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: source rows out of range"
                                    f" (num_rows={n_rows})"
                                )
                        owner_src_full[(rname, rid)] = src_rows
                        local_region_meta[(rname, rid)] = (
                            int(src_rows.numel()),
                            None if side is None else side.tolist(),
                        )
            now_p = time.perf_counter()
            pt["plan_owner_save"] = round((now_p - plan_t0) * 1000.0, 2)
            plan_t0 = now_p
            gathered_meta = scheduler.tp_group.all_gather_object(local_region_meta)
            merged_meta = {}
            for d in gathered_meta:
                merged_meta.update(d)
            now_p = time.perf_counter()
            pt["plan_gather"] = round((now_p - plan_t0) * 1000.0, 2)
            plan_t0 = now_p
            for rname in other_regions:
                region = pools[rname]
                dev_r = region.tensors[0].device
                n_rows = int(region.tensors[0].shape[0])
                is_pag = rname in prep_regions
                stride = int(region.addressing.stride) if is_pag else 0
                for rid in sorted(req_slots_final):
                    n_src, side_list = merged_meta[(rname, rid)]
                    if owner_by_req[rid] == my_rank:
                        src_rows = owner_src_full[(rname, rid)]
                        if int(src_rows.numel()) != n_src:
                            raise BatchShareError(
                                f"request  {rid} region {rname}: src_rows "
                                f"{src_rows.numel()} != {n_src}"
                            )
                        dst_rows = None
                        src_pos = None
                    else:
                        n_copied = (
                            int(prep.copied_rows.get((rname, rid), 0))
                            if is_pag
                            else 0
                        )
                        if is_pag:
                            rows = _page_aligned_rows(local_slots[rid], stride)
                            if int(rows.size) < n_copied:
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: dst rows "
                                    f"{rows.size} < copied {n_copied}"
                                )
                            rows = rows[n_copied:]
                            if int(rows.size) != n_src:
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: PageAligned "
                                    f"delta {rows.size} != owner {n_src}"
                                )
                            if rows.size and (
                                int(rows.min()) < 0 or int(rows.max()) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: destination rows out of range"
                                    f" (num_rows={n_rows})"
                                )
                            dst_rows = torch.from_numpy(rows)
                            src_pos = None
                        else:
                            dst_ctx = RequestCtx(
                                token_indices=torch.tensor(
                                    local_slots[rid],
                                    dtype=torch.int64,
                                    device=dev_r,
                                ),
                                req_pool_idx=int(global_idx[rid]),
                            )
                            side_t = (
                                None
                                if side_list is None
                                else torch.tensor(side_list, dtype=torch.bool)
                            )
                            dst_rows, src_pos = region.addressing.load_plan(
                                dst_ctx, side_t
                            )
                            if dst_rows.numel() > 0 and (
                                int(dst_rows.min().item()) < 0
                                or int(dst_rows.max().item()) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: destination rows out of range"
                                    f" (num_rows={n_rows})"
                                )
                        src_rows = None
                    region_plan.append(
                        (rname, rid, src_rows, dst_rows, src_pos, n_src)
                    )
            now_p = time.perf_counter()
            pt["plan_load"] = round((now_p - plan_t0) * 1000.0, 2)
            plan_t0 = now_p
            if swa_regions:
                swa_final_cache = {}
                local_swa_final = {}
                for rname in swa_regions:
                    region = pools[rname]
                    n_rows = int(region.tensors[0].shape[0])
                    for rid in sorted(req_slots_final):
                        if owner_by_req[rid] != my_rank:
                            continue
                        rows, mapped = _swa_page_plan(
                            region,
                            req_slots_final[rid]["slots"],
                            swa_final_cache,
                            ("fin_own", rid),
                        )
                        if rows and (min(rows) < 0 or max(rows) >= n_rows):
                            raise BatchShareError(
                                f"request  {rid} region {rname}: SwaMapped source rows out of range"
                            )
                        local_swa_final[(rname, rid)] = {
                            "rows": rows,
                            "mapped": mapped,
                        }
                gathered_swa_final = scheduler.tp_group.all_gather_object(
                    local_swa_final
                )
                merged_swa_final = {}
                for d in gathered_swa_final:
                    merged_swa_final.update(d)
                local_swa_need = {}
                local_swa_shadow = {}
                for rname in swa_regions:
                    region = pools[rname]
                    n_rows = int(region.tensors[0].shape[0])
                    for rid in sorted(req_slots_final):
                        key = (rname, rid)
                        ometa = merged_swa_final[key]
                        orows = ometa["rows"]
                        omapped = ometa["mapped"]
                        if owner_by_req[rid] == my_rank:
                            need = [False] * len(orows)
                        else:
                            srows, smapped = _swa_page_plan(
                                region,
                                local_slots[rid],
                                swa_final_cache,
                                ("fin_loc", rid),
                            )
                            if len(srows) != len(orows):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: SwaMapped "
                                    f"page count {len(srows)} != owner {len(orows)}"
                                )
                            if srows and (
                                min(srows) < 0 or max(srows) >= n_rows
                            ):
                                raise BatchShareError(
                                    f"request  {rid} region {rname}: SwaMapped "
                                    f"destination rows out of range"
                                )
                            snap = swa_snapshot.get(key)
                            p_snap = len(snap["side"]) if snap else 0
                            need = []
                            for p in range(len(orows)):
                                if not omapped[p] or not smapped[p]:
                                    need.append(False)
                                    continue
                                copied = False
                                if (
                                    snap is not None
                                    and p < p_snap
                                    and snap["side"][p]
                                    and snap["owner_mapped"][p]
                                    and snap["shadow_mapped"][p]
                                ):
                                    if (
                                        orows[p] == snap["owner_rows"][p]
                                        and srows[p] == snap["shadow_rows"][p]
                                    ):
                                        copied = True
                                need.append(not copied)
                            local_swa_shadow[key] = (srows, smapped)
                        local_swa_need[key] = need
                gathered_swa_need = scheduler.tp_group.all_gather_object(
                    local_swa_need
                )
                for rname in swa_regions:
                    for rid in sorted(req_slots_final):
                        key = (rname, rid)
                        n_pages = len(merged_swa_final[key]["rows"])
                        need_masks = [d[key] for d in gathered_swa_need]
                        union_need = [
                            any(m[p] for m in need_masks)
                            for p in range(n_pages)
                        ]
                        copy_pages = [p for p, v in enumerate(union_need) if v]
                        n_src = len(copy_pages)
                        orows = merged_swa_final[key]["rows"]
                        if owner_by_req[rid] == my_rank:
                            src_rows = torch.tensor(
                                [orows[p] for p in copy_pages],
                                dtype=torch.int64,
                            )
                            dst_rows = None
                            src_pos = None
                        else:
                            srows, smapped = local_swa_shadow[key]
                            my_need = local_swa_need[key]
                            pos_of = {p: i for i, p in enumerate(copy_pages)}
                            send_pages = [
                                p
                                for p in copy_pages
                                if my_need[p] and smapped[p]
                            ]
                            dst_rows = torch.tensor(
                                [srows[p] for p in send_pages],
                                dtype=torch.int64,
                            )
                            src_pos = torch.tensor(
                                [pos_of[p] for p in send_pages],
                                dtype=torch.int64,
                            )
                            src_rows = None
                        region_plan.append(
                            (rname, rid, src_rows, dst_rows, src_pos, n_src)
                        )
            now_p = time.perf_counter()
            pt["plan_swa"] = round((now_p - plan_t0) * 1000.0, 2)
            plan_t0 = now_p
            for subpool in legacy_keys:
                page_size = int(page_sizes[subpool])
                layers = pools[subpool]
                n_pages = int(layers[0].shape[0])
                for rid in sorted(req_slots_final):
                    src_pages = _pages_from_slots(
                        req_slots_final[rid]["slots"], page_size
                    )
                    dst_pages = _pages_from_slots(local_slots[rid], page_size)
                    if len(src_pages) != len(dst_pages):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: source pages {len(src_pages)}"
                            f" != destination pages {len(dst_pages)}"
                        )
                    if any(p < 0 or p >= n_pages for p in (*src_pages, *dst_pages)):
                        raise BatchShareError(
                            f"request  {rid} subpool  {subpool}: page out of range (num_pages={n_pages})"
                        )
                    legacy_plan.append((subpool, rid, src_pages, dst_pages))
            now_p = time.perf_counter()
            pt["plan_legacy"] = round((now_p - plan_t0) * 1000.0, 2)
            plan_t0 = now_p
        except Exception as exc:  # noqa: BLE001
            logger.exception("[enter_tp_prep] finalize KV plan failed")
            installed_n = [
                (rid, idx, extended_lens.get(rid, n))
                for rid, idx, n in prep.installed
            ]
            _release_shadow_slots(scheduler, local_slots, owner_by_req, my_rank)
            _release_reserved_idx(scheduler, installed_n)
            return {"aborted": "kv_plan_failed", "error": repr(exc)}

        scheduler.tp_group.barrier()
        _pm("kv_plan")
        _kv_calls, _kv_bytes = 0, 0
        region_jobs = []
        reset_done = set()
        finish_region_bytes = {}
        for rname, rid, src_rows, dst_rows, src_pos, n_src in region_plan:
            region = pools[rname]
            _rb = int(region.tensors[0][0].numel()) * region.tensors[0].element_size()
            finish_region_bytes[rname] = (
                finish_region_bytes.get(rname, 0)
                + len(region.tensors) * int(n_src) * _rb
            )
            if owner_by_req[rid] != my_rank and region.reset_before_load is not None:
                key = (rname, rid)
                if key not in reset_done:
                    region.reset_before_load(int(global_idx[rid]))
                    reset_done.add(key)
            _step(f"queue region {rname} {rid} ({n_src} rows)")
            region_jobs.append(
                (
                    region.tensors,
                    src_rows,
                    dst_rows,
                    src_pos,
                    n_src,
                    owner_by_req[rid],
                )
            )
            moved += n_src
        if region_jobs:
            calls, nbytes = broadcast_region_rows_batched(region_jobs, group=scheduler.tp_group.device_group)
            _kv_calls += int(calls)
            _kv_bytes += int(nbytes)
        for subpool, rid, src_pages, dst_pages in legacy_plan:
            _step(f"broadcast {subpool} {rid}")
            broadcast_pages_map(
                pools[subpool],
                src_pages,
                dst_pages,
                owner_by_req[rid],
                group=scheduler.tp_group.device_group,
            )
            moved += len(src_pages)
            _kv_calls += 1
            _layers = pools[subpool]
            _pb = int(_layers[0][0].numel()) * _layers[0].element_size()
            _kv_bytes += len(src_pages) * _pb * len(_layers)
            finish_region_bytes[subpool] = (
                finish_region_bytes.get(subpool, 0)
                + len(src_pages) * _pb * len(_layers)
            )
        steps.append("replicate_kv_delta")
        _pm("replicate_kv_delta")

        switch_dp_decode_attn_tp(
            True,
            scheduler.tp_worker.model_runner.init_decode_cuda_graph
            if recapture
            else None,
        )
        steps.append("switch_attn_view")
        _pm("switch_view")

        adopted = adopt_into_running_batch(
            scheduler,
            req_slots_final,
            global_idx=global_idx,
            owner_by_req=owner_by_req,
            local_slots=local_slots,
        )
        steps.append("adopt_into_batch")
        _pm("adopt_batch")

        rewound = 0
        marked = 0
        for _rid in sorted(req_slots_final):
            if owner_by_req.get(_rid) != my_rank:
                continue
            _req = None
            for _b in (scheduler.running_batch, scheduler.last_batch):
                for _r in getattr(_b, "reqs", None) or []:
                    if str(_r.rid) == str(_rid):
                        _req = _r
                        break
                if _req is not None:
                    break
            if _req is None:
                continue
            from sglang.srt.runtime_context import get_schedule

            if not get_schedule().launches_before_result:
                continue
            _req._dp_tp_drop_next_step = 1
            marked += 1
            _req._dp_tp_orphaned_slot = None
            _kv_o = getattr(_req, "kv", None)
            _pos = int(getattr(_req, "seqlen", 0)) - 1
            _alloc = getattr(scheduler, "token_to_kv_pool_allocator", None)
            _ps = int(getattr(_alloc, "page_size", 1) or 1)
            if (
                _kv_o is not None
                and _pos >= 1
                and int(getattr(_kv_o, "kv_allocated_len", 0)) >= _pos + 1
                and (_ps == 1 or _pos % _ps == 0)
            ):
                _old = int(pool.req_to_token[_kv_o.req_pool_idx, _pos].item())
                _prev = int(pool.req_to_token[_kv_o.req_pool_idx, _pos - 1].item())
                if _old > 0 and (_ps == 1 or _old // _ps != _prev // _ps):
                    _req._dp_tp_orphaned_slot = _old
            _snap = len((req_slots_final[_rid].get("meta") or {}).get("output_ids") or [])
            _cur = len(_req.output_ids)
            if _cur > _snap:
                _drop = _cur - _snap
                del _req.output_ids[_snap:]
                _kv = getattr(_req, "kv", None)
                if _kv is not None and getattr(_kv, "kv_allocated_len", None):
                    _kv.kv_allocated_len = max(0, int(_kv.kv_allocated_len) - _drop)
                rewound += _drop
        if rewound or marked:
            logger.info(
                "[enter_tp_prep] rewind owners: dropped %d tokens, marked %d in-flight results to drop",
                rewound,
                marked,
            )
        steps.append("rewind_owner")
        _pm("rewind_owner")
        if pt or prep.prep_ms:
            logger.info(
                "[dp_tp_profile] enter_tp_prep_finish phases_ms=%s prep_phases_ms=%s "
                "kv_broadcast_calls=%d kv_broadcast_mb=%.1f finish_region_mb=%s",
                pt,
                prep.prep_ms,
                _kv_calls,
                _kv_bytes / (1024.0 * 1024.0),
                {
                    k: round(v / (1024.0 * 1024.0), 2)
                    for k, v in finish_region_bytes.items()
                },
            )
        scheduler._dp_tp_adopted_rids = set(adopted)
        logger.info(
            "[enter_tp_prep] done: steps=%s live=%d adopted=%d pages_moved=%d "
            "prep_rows=%d prep_mb=%.1f",
            steps,
            len(req_slots_final),
            len(adopted),
            moved,
            prep.rows_copied,
            prep.copy_result.get("bytes", 0) / (1024.0 * 1024.0),
        )
        return {
            "steps": steps,
            "live": len(req_slots_final),
            "adopted": len(adopted),
            "pages_moved": moved,
            "prep_rows": prep.rows_copied,
        }
    except Exception:
        if "switch_attn_view" in steps:
            try:
                switch_dp_decode_attn_tp(False)
                logger.warning("[enter_tp_prep] rolled attention view back to DP after failure")
            except Exception:  # noqa: BLE001
                logger.exception("[enter_tp_prep] failed to roll back attention view")
        raise
    finally:
        resume()

def flush_shadow_release(scheduler) -> int:
    """Release pending shadows that have left ``last_batch``.

    This is the only shadow KV release point. Waiting until the shadow leaves
    ``last_batch`` avoids use-after-free under overlap scheduling. Returns the
    number of shadows released.
    """
    pending = getattr(scheduler, "_dp_tp_shadow_pending", None)
    if not pending:
        return 0
    from sglang.srt.mem_cache.common import release_kv_cache

    lb = getattr(scheduler, "last_batch", None)
    in_last = {id(r) for r in (list(lb.reqs) if lb is not None else [])}
    still, freed = [], 0
    for req in pending:
        if id(req) in in_last:
            still.append(req)
            continue
        kv = getattr(req, "kv", None)
        if getattr(kv, "req_pool_idx", None) is not None:
            try:
                from sglang.srt.managers.scheduler_components.request_retirer import (
                    _leave_owner_list,
                )

                _leave_owner_list(req)
                pool = getattr(scheduler, "sampling_params_pool", None)
                if pool is not None:
                    pool.release(req)
                release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
                freed += 1
            except Exception:  # noqa: BLE001
                logger.exception(
                    "[shadow_release] failed to release shadow rid=%s (will retry)",
                    getattr(req, "rid", "?"),
                )
                still.append(req)
        else:
            logger.warning(
                "[shadow_release] shadow rid=%s has no req_pool_idx, skipping",
                getattr(req, "rid", "?"),
            )
    scheduler._dp_tp_shadow_pending = still
    return freed


def exit_tp(scheduler, *, recapture=False) -> Dict:
    """Flip the attention view back to DP and drop adopted shadows.

    Idempotent: returns ``{"changed": False}`` when the DP view is already
    active. Uses the actual view state rather than a cached trigger flag.
    """
    from sglang.srt.layers.cp.cp_decode_attn_tp import (
        dp_decode_attn_tp_requested,
        switch_dp_decode_attn_tp,
    )

    if not dp_decode_attn_tp_requested():
        return {"changed": False, "reason": "not_in_tp_view"}

    _t = [time.perf_counter()]

    def _xm(name):
        if os.environ.get("SGLANG_DP_TP_PROFILE", "0") != "1":
            return
        _now = time.perf_counter()
        _pt = getattr(exit_tp, "_pm", None)
        if _pt is None:
            _pt = exit_tp._pm = {}
        _pt[name] = round((_now - _t[0]) * 1000.0, 2)
        _t[0] = _now

    switch_dp_decode_attn_tp(
        False,
        scheduler.tp_worker.model_runner.init_decode_cuda_graph if recapture else None,
    )
    _xm("switch_view")

    # Shadows are released only via the deferred pending queue.
    adopted = getattr(scheduler, "_dp_tp_adopted_rids", set()) or set()
    shadow_reqs = getattr(scheduler, "_dp_tp_shadow_reqs", None) or []
    pending = getattr(scheduler, "_dp_tp_shadow_pending", None)
    if pending is None:
        pending = []
        scheduler._dp_tp_shadow_pending = pending
    pending.extend(shadow_reqs)
    scheduler._dp_tp_shadow_reqs = []
    _xm("prep")

    # Clear any drop marker left by enter_tp in this same iteration (enter,
    # then the new-work guard exits before the in-flight result lands). When
    # cleared, we must also rebuild running_batch with drop_inflight=False even
    # if this rank adopted 0 shadows (otherwise seq_lens stays at P+L-1 while
    # the in-flight step is kept).
    had_drop_marker = False
    for batch in (scheduler.running_batch, getattr(scheduler, "last_batch", None)):
        for req in getattr(batch, "reqs", None) or []:
            if getattr(req, "_dp_tp_drop_next_step", 0):
                req._dp_tp_drop_next_step = 0
                had_drop_marker = True
            if getattr(req, "_dp_tp_orphaned_slot", None) is not None:
                req._dp_tp_orphaned_slot = None

    # Drop adopted shadows from running_batch; keep local requests.
    dropped = 0
    if adopted or had_drop_marker:
        keep = [r for r in scheduler.running_batch.reqs if r.rid not in adopted]
        dropped = len(scheduler.running_batch.reqs) - len(keep)
        # Build a new batch object and keep the in-flight step
        # (drop_inflight=False).
        from sglang.srt.managers.dp_tp_batch_share import build_decode_batch

        scheduler.running_batch = build_decode_batch(
            scheduler, keep, drop_inflight=False
        )
        scheduler._dp_tp_adopted_rids = set()
    _xm("drop_rebuild")

    # Do NOT release shadow KV in exit_tp's critical section. The next
    # iteration's _maybe_dp_tp_switch flush runs while the newly admitted
    # prefill forward is executing on the GPU, hiding the free/cleanup CPU
    # time (and avoiding a costly tail on the new request's TTFT path).
    pending_n = len(getattr(scheduler, "_dp_tp_shadow_pending", []) or [])
    _xm("flush_shadow")
    logger.info(
        "[exit_tp] dropped %d adopted shadows; %d shadow KV releases deferred",
        dropped,
        pending_n,
    )
    if os.environ.get("SGLANG_DP_TP_PROFILE", "0") == "1":
        logger.info("[dp_tp_profile] exit_tp phases_ms=%s", getattr(exit_tp, "_pm", {}))
    return {"changed": True, "dropped": dropped}
