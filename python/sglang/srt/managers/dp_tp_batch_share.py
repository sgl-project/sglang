"""Shared-batch helpers for the DP<->TP decode switch.

In the sliced TP view every rank must run the same replicated batch so the
o_proj all-reduce combines head shards of the same token. Adopted sequences
receive a full-length ``prefix_indices`` so the scheduler treats their KV as
already cached and resumes directly in decode via ``build_decode_batch`` and
``adopt_into_running_batch``.
"""

from __future__ import annotations

from array import array
from typing import Dict, Optional, Sequence, Set

import torch

__all__ = [
    "BatchShareError",
    "reqs_to_adopt",
    "req_meta",
    "rebuild_req",
    "plan_req_pool_indices",
    "owner_slots_meta",
    "install_shared_mapping",
    "adopt_into_running_batch",
]


class BatchShareError(ValueError):
    """Inconsistent batch-share inputs or state."""


def reqs_to_adopt(local_rids: Sequence[str], all_rids: Sequence[str]) -> Set[str]:
    """Return global request ids missing locally that this rank must adopt."""
    local = set(local_rids)
    missing = set(all_rids) - local
    extra = local - set(all_rids)
    if extra:
        raise BatchShareError(
            f"local requests {sorted(extra)} are not in the global live set"
        )
    return missing


def req_meta(req) -> dict:
    """Return minimal picklable request metadata for cross-rank sharing."""
    tok = getattr(req, "tokenizer", None)
    eos_ids = getattr(req, "eos_token_ids", None)
    add_stop = getattr(tok, "additional_stop_token_ids", None)
    return {
        "rid": req.rid,
        "origin_input_ids": list(req.origin_input_ids),
        "output_ids": list(getattr(req, "output_ids", []) or []),
        "sampling_params": req.sampling_params,
        "return_logprob": bool(getattr(req, "return_logprob", False)),
        "top_logprobs_num": int(getattr(req, "top_logprobs_num", 0) or 0),
        # Stop/EOS ids must match the owner exactly: shadows on ranks without a
        # real tokenizer otherwise miss EOS, keep decoding, and diverge from the
        # owner's batch (collective hang).
        "eos_token_ids": sorted(eos_ids) if eos_ids else None,
        "tokenizer_eos_token_id": getattr(tok, "eos_token_id", None),
        "additional_stop_token_ids": sorted(add_stop) if add_stop else None,
    }


def rebuild_req(meta: dict):
    """Rebuild a ``Req`` from ``req_meta`` for adoption on another rank.

    ``req.kv`` must be populated: the decode allocator reads
    ``req.kv.kv_allocated_len`` on the next step. The adopted KV covers the
    full sequence, so both lengths start at ``seqlen``.
    """
    from sglang.srt.managers.req import Req, ReqKvInfo

    eos_ids = meta.get("eos_token_ids")
    req = Req(
        rid=meta["rid"],
        origin_input_text="",
        origin_input_ids=array("q", meta["origin_input_ids"]),
        sampling_params=meta["sampling_params"],
        return_logprob=meta.get("return_logprob", False),
        top_logprobs_num=meta.get("top_logprobs_num", 0),
        eos_token_ids=set(eos_ids) if eos_ids else None,
    )
    # ``output_ids`` is an append-only ``array``; detokenization adds arrays.
    req.output_ids = array("q", meta.get("output_ids", []) or [])
    seqlen = len(req.origin_input_ids) + len(req.output_ids)
    req.kv = ReqKvInfo(kv_allocated_len=seqlen, kv_committed_len=seqlen)
    req.refresh_fill_ids()
    return req


class _ShadowTokenizer:
    """Stand-in for a real tokenizer when a rank has neither a local request nor
    ``scheduler.tokenizer`` (``--skip-tokenizer-init``).

    Shadow requests never emit results, but every rank still runs
    ``Req.update_finish_state``; stop-token/EOS detection must see the owner's
    ids or shadows keep decoding past EOS and the per-rank batches diverge.
    """

    def __init__(
        self,
        eos_token_id: Optional[int] = None,
        additional_stop_token_ids: Optional[Sequence[int]] = None,
    ):
        self.eos_token_id = eos_token_id
        self.additional_stop_token_ids = (
            set(additional_stop_token_ids)
            if additional_stop_token_ids is not None
            else None
        )

    def decode(self, *_args, **_kwargs):
        return ""


def attach_tokenizer(req, scheduler, meta: Optional[dict] = None):
    """Attach a real tokenizer if possible, else a stub carrying owner stop ids."""
    if getattr(req, "tokenizer", None) is not None:
        return req
    # Every scheduler process initializes the real tokenizer unless
    # --skip-tokenizer-init. Prefer it so decode-based stop-string checks match
    # the owner as well.
    tok = getattr(scheduler, "tokenizer", None)
    if tok is not None:
        req.tokenizer = tok
        return req
    for batch_name in ("running_batch", "last_batch"):
        batch = getattr(scheduler, batch_name, None)
        for other in getattr(batch, "reqs", None) or []:
            tok = getattr(other, "tokenizer", None)
            if tok is not None:
                req.tokenizer = tok
                return req
    meta = meta or {}
    req.tokenizer = _ShadowTokenizer(
        eos_token_id=meta.get("tokenizer_eos_token_id"),
        additional_stop_token_ids=meta.get("additional_stop_token_ids"),
    )
    return req


def plan_req_pool_indices(rids, available_slots) -> Dict[str, int]:
    """Assign globally unique ``req_pool_idx`` values deterministically.

    SWA sub-pool addressing depends on ``req_pool_idx`` itself
    (``req_pool_idx * swa_window + pos % swa_window``), so every rank must
    assign the same slot to the same request. ``available_slots`` is the
    intersection of free slots across ranks.
    """
    rids_sorted = sorted(rids)
    avail = sorted(int(s) for s in available_slots)
    if len(avail) < len(rids_sorted):
        raise BatchShareError(
            f"not enough common free slots: need {len(rids_sorted)}, have {len(avail)}"
        )
    return {rid: avail[i] for i, rid in enumerate(rids_sorted)}


def _live_reqs(scheduler) -> list:
    """Return unfinished user requests at the quiesce point, deduplicated by rid.

    Requests may appear in both ``running_batch`` and ``last_batch`` under
    overlap scheduling; duplicating them would desynchronize the per-rank
    batches and hang collectives.
    """
    reqs, seen = [], set()
    for batch in (scheduler.running_batch, scheduler.last_batch):
        if batch is None:
            continue
        for req in batch.reqs:
            if req.finished() or req.rid in seen:
                continue
            # A request that has not produced a token yet (leftover warmup or a
            # still-prefilling req in last_batch) cannot be rebuilt as a decode
            # batch: `build_decode_batch` reads output_ids[-1].
            if not getattr(req, "output_ids", None):
                continue
            # A leftover shadow from a previous cycle (dropped from running_batch
            # by exit_tp but still in last_batch) is not a user request; counting
            # it in the next switch's live set makes the ranks disagree on
            # owners/batches and hangs the collectives.
            if getattr(req, "is_dp_tp_shadow", False):
                continue
            seen.add(req.rid)
            reqs.append(req)
    return reqs


def owner_slots_meta(scheduler, req) -> dict:
    """Pack one owned request's slot metadata for cross-rank sharing.

    Only the first ``seqlen - 1`` positions are shared: the last output token
    is re-fed as the next input on every rank, so its KV is recomputed.
    """
    pool = scheduler.tp_worker.model_runner.req_to_token_pool
    n = int(req.seqlen) - 1
    slots = pool.req_to_token[req.kv.req_pool_idx, :n].tolist()
    return {
        "rid": req.rid,
        "req_pool_idx": int(req.kv.req_pool_idx),
        # Number of shared (KV-committed) positions, == len(slots).
        "seqlen": n,
        "slots": [int(x) for x in slots],
        "meta": req_meta(req),
    }


def gather_live_slots_and_free(scheduler):
    """One ``all_gather_object`` for live owners + slot metadata + free slots.

    Returns ``(owner_by_req, req_slots, common_free_slots)`` in one gather.
    """
    group = scheduler.tp_group
    pool = scheduler.tp_worker.model_runner.req_to_token_pool
    local_reqs = _live_reqs(scheduler)
    local_slots = {r.rid: owner_slots_meta(scheduler, r) for r in local_reqs}
    local_free = {int(s) for s in getattr(pool, "free_slots", [])}
    gathered = group.all_gather_object((local_slots, local_free))
    owner_by_req: Dict[str, int] = {}
    merged: Dict[str, dict] = {}
    free_sets = []
    for i, payload in enumerate(gathered):
        slots_d, free_set = payload
        owner = group.ranks[i]
        for rid, meta in slots_d.items():
            if rid in owner_by_req and owner_by_req[rid] != owner:
                raise BatchShareError(
                    f"request {rid} claimed by both rank {owner_by_req[rid]} and {owner}"
                )
            if rid in merged and merged[rid] != meta:
                raise BatchShareError(
                    f"request {rid} has conflicting slot metadata across ranks"
                )
            owner_by_req[rid] = owner
            merged[rid] = meta
        free_sets.append({int(x) for x in free_set})
    if free_sets:
        common = set.intersection(*free_sets)
    else:
        common = set()
    return owner_by_req, merged, common


def _alloc_own_prefix_slots(scheduler, n: int) -> list:
    """Allocate ``n`` token slots for an adopted prefix on this rank.

    Each rank owns its shadow pages; reusing the owner's slot ids would share
    partially owned pages with new tokens, breaking free accounting and risking
    KV overwrites. Uses ``alloc_extend`` for page_size > 1 and returns token-level
    locations.
    """
    import torch

    allocator = scheduler.token_to_kv_pool_allocator
    if int(n) == 0:
        return []
    if getattr(allocator, "page_size", 1) == 1 and hasattr(allocator, "alloc"):
        locs = allocator.alloc(int(n))
    else:
        dev = allocator.device if hasattr(allocator, "device") else "cuda"
        z = torch.zeros(1, dtype=torch.int32, device=dev)
        zc = torch.zeros(1, dtype=torch.int32)
        seq = torch.tensor([int(n)], dtype=torch.int32, device=dev)
        seqc = torch.tensor([int(n)], dtype=torch.int32)
        last_loc = torch.zeros(1, dtype=torch.int64, device=dev)
        locs = allocator.alloc_extend(z, zc, seq, seqc, last_loc, int(n))
    if locs is None:
        raise BatchShareError(
            f"failed to allocate {n} prefix slots on this rank (allocator full)"
        )
    out = [int(x) for x in locs.reshape(-1).tolist()]
    if len(out) != n:
        raise BatchShareError(f"alloc_extend returned {len(out)} locs, expected {n}")
    return out


def build_decode_batch(scheduler, reqs, *, drop_inflight=False):
    """Build a decode-ready ``running_batch`` from ``reqs``.

    Uses ``ScheduleBatch.init_new`` and populates the decode tensors
    (``sampling_info``, ``seq_lens``, ``req_pool_indices``, ``input_ids``).

    ``drop_inflight=True`` (enter_tp) discards the in-flight result and re-feeds
    ``output_ids[-1]`` at ``seq_lens = P+L-1``. ``drop_inflight=False`` (exit_tp)
    keeps the in-flight step: under overlap its token is relayed via FutureMap,
    so the batch uses ``seq_lens = P+L`` and ``input_ids=None``.
    """
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=scheduler.req_to_token_pool,
        token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
        tree_cache=scheduler.tree_cache,
        model_config=scheduler.model_config,
        spec_algorithm=scheduler.spec_algorithm,
    )
    old_batch = getattr(scheduler, "running_batch", None)
    hisparse = getattr(old_batch, "hisparse_coordinator", None)
    if hisparse is not None:
        batch.hisparse_coordinator = hisparse
    if not reqs:
        return batch

    # Adopted rows never go through prepare_for_extend, so kv_committed_len
    # would stay 0 while kv_allocated_len grows; release_kv_cache asserts the
    # two match. The installed KV is exactly the committed prefix -- align them.
    #
    # A shadow re-feeds the last token too (drop_inflight), so its KV length must
    # equal the next write index P+L-1. rebuild_req set it to P+L, which left the
    # shadow one entry ahead of its req_to_token row. Owners are not touched:
    # their in-flight step is rewound by `_dp_tp_drop_next_step` when it lands.
    for r in reqs:
        kv = getattr(r, "kv", None)
        if kv is None:
            continue
        if drop_inflight and getattr(r, "is_dp_tp_shadow", False):
            kv.kv_allocated_len = len(r.origin_input_ids) + len(r.output_ids) - 1
        if int(kv.kv_committed_len) != int(kv.kv_allocated_len):
            kv.kv_committed_len = int(kv.kv_allocated_len)

    from sglang.srt.utils.device import async_h2d

    device = batch.device
    rpi = [int(r.kv.req_pool_idx) for r in reqs]
    # ``seq_lens`` is the next KV write index. enter_tp recomputes the dropped
    # in-flight token at P+L-1; exit_tp keeps the in-flight step (P+L) under
    # overlap and otherwise uses P+L-1.
    from sglang.srt.runtime_context import get_schedule

    keep_inflight = not drop_inflight and bool(get_schedule().launches_before_result)
    _off = 1 if keep_inflight else 0
    seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 + _off for r in reqs]
    # Stage the tiny host lists through pinned memory so these copies enqueue
    # on the schedule stream instead of syncing a pageable H2D copy while the
    # previous decode forward is still in flight on the hot exit_tp path.
    batch.req_pool_indices = async_h2d(rpi, dtype=torch.int64, device=device)
    batch.req_pool_indices_cpu = torch.tensor(rpi, dtype=torch.int64)
    batch.seq_lens = async_h2d(seq_lens, dtype=torch.int64, device=device)
    batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
    batch.orig_seq_lens = async_h2d(seq_lens, dtype=torch.int32, device=device)
    batch.seq_lens_sum = int(sum(seq_lens))
    # Next-step input. enter_tp re-feeds the last sampled token explicitly (its
    # in-flight result was dropped). exit_tp leaves it to `resolve_forward_inputs`
    # (the kept in-flight result relays the token via the overlap FutureMap);
    # feeding `output_ids[-1]` again there writes the same token one slot further.
    if not keep_inflight:
        batch.input_ids = async_h2d(
            [int(r.output_ids[-1]) for r in reqs],
            dtype=torch.int64,
            device=device,
        )
    else:
        batch.input_ids = None
    if batch.return_logprob:
        batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
        batch.token_ids_logprobs = [r.logprob.token_ids_logprob for r in reqs]
    batch.sampling_info = SamplingBatchInfo(
        vocab_size=scheduler.model_config.vocab_size, device=device
    )
    # A speculative engine keeps the per-batch draft state on `spec_info`. The
    # rebuilt batch starts without it, and the scheduler's next
    # prepare_for_decode() dereferences it (`spec_prepare_for_decode` ->
    # `batch.spec_info.prepare_for_decode`) -> AttributeError on None. Start a
    # fresh draft cycle from the last sampled token, exactly like the
    # post-prefill path does.
    spec_algo = getattr(scheduler, "spec_algorithm", None)
    if (
        spec_algo is not None
        and not spec_algo.is_none()
        and spec_algo.is_dflash_family()
        and getattr(batch, "spec_info", None) is None
    ):
        from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

        if keep_inflight:
            # Under overlap exit_tp the in-flight verify step is kept and relays
            # bonus_tokens / seq_lens via FutureMap; copy any per-row spec state
            # (nxt_kv_lens_cpu, future_dsa_topk_indices_available) from old_batch.
            bonus = torch.zeros(len(reqs), dtype=torch.int64, device=device)
            batch.spec_info = make_draft_input_v2(
                bonus_tokens=bonus, new_seq_lens=batch.seq_lens
            )
            batch.spec_info.future_indices = batch.req_pool_indices
            old_si = getattr(old_batch, "spec_info", None)
            if old_si is not None:
                batch.spec_info.future_dsa_topk_indices_available = getattr(
                    old_si, "future_dsa_topk_indices_available", False
                )
                old_reqs = getattr(old_batch, "reqs", None) or []
                id_to_pos = {id(r): i for i, r in enumerate(old_reqs)}
                if all(id(r) in id_to_pos for r in reqs):
                    keep_idx = [id_to_pos[id(r)] for r in reqs]
                    if getattr(old_si, "nxt_kv_lens_cpu", None) is not None:
                        batch.spec_info.nxt_kv_lens_cpu = old_si.nxt_kv_lens_cpu[
                            keep_idx
                        ]
                        batch.spec_info.nxt_kv_lens_sum = int(
                            batch.spec_info.nxt_kv_lens_cpu.sum().item()
                        )
                    if getattr(old_batch, "seq_lens_cpu", None) is not None:
                        kept_sl = old_batch.seq_lens_cpu[keep_idx]
                        batch.seq_lens_cpu = kept_sl
                        batch.seq_lens = kept_sl.to(device=device, dtype=torch.int64)
                        batch.orig_seq_lens = kept_sl.to(device=device, dtype=torch.int32)
                        batch.seq_lens_sum = int(kept_sl.sum().item())
        else:
            batch.spec_info = make_draft_input_v2(
                bonus_tokens=batch.input_ids, new_seq_lens=batch.seq_lens
            )
    return batch


def adopt_into_running_batch(
    scheduler,
    req_slots: Dict[str, dict],
    *,
    global_idx: Optional[Dict[str, int]] = None,
    owner_by_req: Optional[Dict[str, int]] = None,
    local_slots: Optional[Dict[str, list]] = None,
):
    """Adopt missing global requests into this rank's ``running_batch``.

    Returns the actual adopted rids. Local requests are left untouched. On
    non-owner ranks the adopted copy becomes a shadow with a distinct rid so
    its output is ignored by the tokenizer; the owner still emits the result.
    """
    local = _live_reqs(scheduler)
    local_rids = {r.rid for r in local}
    to_adopt = reqs_to_adopt(local_rids, list(req_slots))

    my_rank = getattr(getattr(scheduler, "tp_group", None), "rank", None)
    # Key by original rid so row i is the same request on every rank.
    by_rid = {r.rid: r for r in local}
    # Return actual (possibly renamed) rids so exit_tp can drop shadows.
    adopted_final = set()
    shadow_reqs = getattr(scheduler, "_dp_tp_shadow_reqs", None)
    if shadow_reqs is None:
        shadow_reqs = []
        scheduler._dp_tp_shadow_reqs = shadow_reqs
    for rid in sorted(to_adopt):
        info = req_slots[rid]
        req = attach_tokenizer(rebuild_req(info["meta"]), scheduler, info["meta"])
        req.kv.req_pool_idx = (
            int(global_idx[rid])
            if global_idx is not None
            else int(info["req_pool_idx"])
        )
        dev = scheduler.tp_worker.model_runner.req_to_token_pool.req_to_token.device
        my_slots = local_slots[rid] if local_slots else info["slots"]
        req.prefix_indices = torch.tensor(my_slots, dtype=torch.int64, device=dev)
        if owner_by_req is not None and owner_by_req.get(rid) != my_rank:
            req.rid = f"__dp_tp_shadow__{rid}"
            req.skip_radix_cache_insert = True
            req.is_dp_tp_shadow = True
            req.kv.cache_protected_len = 0
        adopted_final.add(str(req.rid))
        if getattr(req, "is_dp_tp_shadow", False):
            # exit_tp is the only release point for shadows (see exit_tp).
            shadow_reqs.append(req)
        by_rid[rid] = req
    reqs = [by_rid[rid] for rid in sorted(by_rid)]

    # Build a new batch object: the old running_batch may still be aliased in
    # result_queue under overlap scheduling.
    new_batch = build_decode_batch(scheduler, reqs, drop_inflight=True)
    # Community main addresses per-request sampling state by req_pool_idx in
    # sampling_params_pool. Shadows get a fresh global req_pool_idx, so their
    # rows must be admitted/written there before the next launch gathers them.
    pool = getattr(scheduler, "sampling_params_pool", None)
    if pool is not None:
        shadow_reqs = [r for r in reqs if getattr(r, "is_dp_tp_shadow", False)]
        if shadow_reqs:
            pool.admit(shadow_reqs)
            pool.write(shadow_reqs)
    # Community main tracks live requests in explicit ReqLists; a step's result
    # only commits rows whose req is in `running_reqs` (`still_in_batch`). The
    # adopted shadow objs are new, so they must join the list too.
    rl = getattr(scheduler, "running_reqs", None)
    if rl is not None:
        shadow_reqs = [r for r in reqs if getattr(r, "is_dp_tp_shadow", False)]
        if shadow_reqs:
            from sglang.srt.managers.scheduler_components.request_list import move

            move(shadow_reqs, rl)
    scheduler.running_batch = new_batch
    return adopted_final


def install_shared_mapping(
    scheduler,
    req_slots: Dict[str, dict],
    *,
    check_free: bool = True,
    owner_by_req=None,
    global_idx: Optional[Dict[str, int]] = None,
    local_slots: Optional[Dict[str, list]] = None,
    installed_out: Optional[list] = None,
):
    """Install shared slot mappings for all live requests on this rank.

    Uses globally unique ``req_pool_idx`` assignments and per-rank shadow slots
    when provided. When ``check_free`` is true, verifies the target slot is free
    before consuming it.
    """
    pool = scheduler.tp_worker.model_runner.req_to_token_pool
    installed = installed_out if installed_out is not None else []
    for rid in sorted(req_slots):
        meta = req_slots[rid]
        idx = (
            int(global_idx[rid])
            if global_idx is not None
            else int(meta["req_pool_idx"])
        )
        slots = [int(x) for x in (local_slots[rid] if local_slots else meta["slots"])]
        n = int(meta["seqlen"])
        if len(slots) != n:
            raise BatchShareError(f"request {rid}: slot count {len(slots)} != seqlen {n}")
        rank = getattr(getattr(scheduler, "tp_group", None), "rank", None)
        if owner_by_req is not None and owner_by_req.get(rid) == rank:
            continue
        skip_free = (
            global_idx is None
            and owner_by_req is not None
            and owner_by_req.get(rid) == rank
        )
        if check_free and not skip_free:
            free = getattr(pool, "free_slots", None)
            if free is None:
                raise BatchShareError("pool has no free_slots to validate")
            if idx not in free:
                raise BatchShareError(
                    f"request {rid} req_pool_idx={idx} is not free on this rank"
                )
            free.remove(idx)
            gen = getattr(pool, "req_generation", None)
            if gen is not None:
                gen[idx] += 1
        dev = pool.req_to_token.device
        pool.write(
            (idx, slice(0, n)), torch.tensor(slots, dtype=torch.int64, device=dev)
        )
        installed.append((rid, idx, n))
    return installed
