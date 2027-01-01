"""Global cross-request and cross-layer exact-LRU buffer for HiSparse."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

_WAYS = tl.constexpr(8)
_KEY_HOST_BITS = 32
_KEY_LAYER_BITS = 10
_KEY_GEN_SHIFT = tl.constexpr(_KEY_HOST_BITS + _KEY_LAYER_BITS)
_KEY_HOST_MASK = tl.constexpr((1 << _KEY_HOST_BITS) - 1)
_KEY_LAYER_MASK = (1 << _KEY_LAYER_BITS) - 1
_HASH_MULT = tl.constexpr(11400714819323198485)
# Sentinel in occ_keys marking a resident token copied into unified_cross_layer_pool.
_UNIFIED_RESIDENT_KEY = tl.constexpr(-2)


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


@triton.jit
def _directory_base(key, BUCKET_MASK: tl.constexpr):
    hashed = key.to(tl.uint64) * _HASH_MULT
    return ((hashed >> 32).to(tl.int64) & BUCKET_MASK) * _WAYS


@triton.jit
def _prepare_plan_kernel(
    cur_epoch_ptr, cur_call_ptr, miss_count_ptr, BUMP_EPOCH: tl.constexpr
):
    if BUMP_EPOCH:
        tl.atomic_add(cur_epoch_ptr, 1)
    tl.atomic_add(cur_call_ptr, 1)
    tl.store(miss_count_ptr, 0)


@triton.jit
def _probe_hits_8way_kernel(
    req_pool_indices_ptr,
    top_k_tokens_ptr,
    req_to_token_ptr,
    host_locs_ptr,
    host_gen_ptr,
    num_real_reqs_ptr,
    cur_epoch_ptr,
    cur_call_ptr,
    req_stride,
    top_k,
    layer_key_bits,
    UNIFIED_MODE: tl.constexpr,
    dir_keys_ptr,
    dir_slots_ptr,
    dir_call_ptr,
    BUCKET_MASK: tl.constexpr,
    slot_epoch_ptr,
    slot_call_ptr,
    occ_keys_ptr,
    occ_resident_ptr,
    occ_hit_slot_ptr,
    N_OCC,
    BLOCK_SIZE: tl.constexpr,
):
    """Probe hits and stamp cur_epoch/cur_call before any CTA inserts or evicts."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N_OCC

    num_real = tl.load(num_real_reqs_ptr)
    cur_epoch = tl.load(cur_epoch_ptr)
    cur_call = tl.load(cur_call_ptr)

    b_idx = idx // top_k
    in_batch = mask & (b_idx < num_real)
    rid = tl.load(req_pool_indices_ptr + b_idx, mask=in_batch, other=0).to(tl.int64)
    tok = tl.load(top_k_tokens_ptr + idx, mask=in_batch, other=-1).to(tl.int64)
    valid_tok = in_batch & (tok >= 0)

    flat_req_pos = rid * req_stride + tok
    dev_loc = tl.load(req_to_token_ptr + flat_req_pos, mask=valid_tok, other=-1)
    is_resident = valid_tok & (dev_loc >= 0)

    tl.store(
        occ_resident_ptr + idx,
        tl.where(is_resident, dev_loc, -1),
        mask=mask,
    )

    need_host = valid_tok & (~is_resident)
    h_loc = tl.load(host_locs_ptr + flat_req_pos, mask=need_host, other=-1)
    need_lookup = need_host & (h_loc >= 0)

    h_gen = tl.load(
        host_gen_ptr + tl.where(need_lookup, h_loc, 0), mask=need_lookup, other=0
    ).to(tl.int64)
    # Pack the generation above the optional local layer and physical host row.
    key = (
        (h_gen << _KEY_GEN_SHIFT)
        | layer_key_bits.to(tl.int64)
        | (h_loc & _KEY_HOST_MASK)
    )
    occ_key = tl.where(need_lookup, key, -1)
    if UNIFIED_MODE:
        occ_key = tl.where(is_resident, _UNIFIED_RESIDENT_KEY, occ_key)
    tl.store(occ_keys_ptr + idx, occ_key, mask=mask)

    hit_slot = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
    if tl.sum(need_lookup.to(tl.int32)) > 0:
        base_dir = _directory_base(key, BUCKET_MASK)
        found = ~need_lookup
        for w in tl.static_range(_WAYS):
            pos = base_dir + w
            active = ~found
            ck = tl.load(dir_keys_ptr + pos, mask=active, other=-2)
            hit = active & (ck == key)
            if tl.sum(hit.to(tl.int32)) > 0:
                s = tl.load(dir_slots_ptr + pos, mask=hit, other=-1)
                valid_s = hit & (s >= 0)
                tl.store(
                    slot_epoch_ptr + tl.where(valid_s, s, 0),
                    cur_epoch,
                    mask=valid_s,
                )
                tl.store(
                    slot_call_ptr + tl.where(valid_s, s, 0),
                    cur_call,
                    mask=valid_s,
                )
                tl.store(
                    dir_call_ptr + tl.where(valid_s, pos, 0),
                    cur_call,
                    mask=valid_s,
                )
                hit_slot = tl.where(valid_s, s, hit_slot)
                found = found | valid_s

    tl.store(occ_hit_slot_ptr + idx, hit_slot, mask=mask)


@triton.jit
def _claim_misses_8way_kernel(
    occ_keys_ptr,
    occ_resident_ptr,
    occ_hit_slot_ptr,
    cur_epoch_ptr,
    cur_call_ptr,
    dir_keys_ptr,
    dir_slots_ptr,
    dir_call_ptr,
    BUCKET_MASK: tl.constexpr,
    slot_dir_idx_ptr,
    slot_key_ptr,
    slot_epoch_ptr,
    slot_call_ptr,
    ring_head_ptr,
    pool_phys_locs_ptr,
    NUM_SLOTS: tl.constexpr,
    GUARD_EPOCHS: tl.constexpr,
    miss_src_loc_ptr,
    miss_dst_phys_ptr,
    miss_count_ptr,
    MAX_MISS: tl.constexpr,
    N_OCC,
    BLOCK_SIZE: tl.constexpr,
):
    """Deduplicate misses via atomicCAS, claim cold slots, and emit copy descriptors."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N_OCC

    key = tl.load(occ_keys_ptr + idx, mask=mask, other=-1)
    hit_slot = tl.load(occ_hit_slot_ptr + idx, mask=mask, other=-1)
    need_host_insert = mask & (key >= 0) & (hit_slot < 0)
    need_res_copy = mask & (key == _UNIFIED_RESIDENT_KEY)

    if tl.sum((need_host_insert | need_res_copy).to(tl.int32)) == 0:
        return

    cur_epoch = tl.load(cur_epoch_ptr)
    cur_call = tl.load(cur_call_ptr)
    dummy_base = (BUCKET_MASK + 1) * _WAYS
    dummy_pos = dummy_base + (idx & 1023)

    is_host_miss = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    need_overflow = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    assigned_dir = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)

    if tl.sum(need_host_insert.to(tl.int32)) > 0:
        base_dir = _directory_base(key, BUCKET_MASK)
        found = ~need_host_insert

        # Pass A: deduplicate against concurrent inserters or claim an empty way.
        for w in tl.static_range(_WAYS):
            still = ~found
            if tl.sum(still.to(tl.int32)) > 0:
                pos = base_dir + w
                ck = tl.load(dir_keys_ptr + pos, mask=still, other=-2)
                found = found | (still & (ck == key))
                can_try = still & (ck == -1)
                if tl.sum(can_try.to(tl.int32)) > 0:
                    cas_pos = tl.where(can_try, pos, dummy_pos)
                    cas_cmp = tl.where(can_try, -1, -3).to(tl.int64)
                    cas_val = tl.where(can_try, key, -3).to(tl.int64)
                    prev = tl.atomic_cas(dir_keys_ptr + cas_pos, cas_cmp, cas_val)
                    won = can_try & (prev == -1)
                    is_host_miss = is_host_miss | won
                    assigned_dir = tl.where(won, pos.to(tl.int32), assigned_dir)
                    found = found | won | (can_try & (prev == key))

        # Pass B: bucket full; take a cold way only when slot_key[vs] still matches ck
        # so a way Pass A just filled in this call (whose dir_slots is stale) is skipped.
        for w in tl.static_range(_WAYS):
            still = ~found
            if tl.sum(still.to(tl.int32)) > 0:
                pos = base_dir + w
                ck = tl.load(dir_keys_ptr + pos, mask=still, other=-2)
                found = found | (still & (ck == key))
                cand = still & (ck >= 0) & (ck != key)
                if tl.sum(cand.to(tl.int32)) > 0:
                    vs = tl.load(dir_slots_ptr + pos, mask=cand, other=-1)
                    dc = tl.load(dir_call_ptr + pos, mask=cand, other=cur_call)
                    has_s = cand & (vs >= 0) & (dc < cur_call)
                    vk = tl.load(
                        slot_key_ptr + tl.where(has_s, vs, 0),
                        mask=has_s,
                        other=-2,
                    )
                    vc = tl.load(
                        slot_call_ptr + tl.where(has_s, vs, 0),
                        mask=has_s,
                        other=cur_call,
                    )
                    can_take = has_s & (vk == ck) & (vc < cur_call)
                    if tl.sum(can_take.to(tl.int32)) > 0:
                        ep_pos = tl.where(can_take, pos, dummy_pos)
                        ep_cmp = tl.where(can_take, dc, -3).to(tl.int64)
                        ep_val = tl.where(can_take, cur_call, -3).to(tl.int64)
                        ep_prev = tl.atomic_cas(dir_call_ptr + ep_pos, ep_cmp, ep_val)
                        locked_way = can_take & (ep_prev == dc)
                        if tl.sum(locked_way.to(tl.int32)) > 0:
                            cas_pos = tl.where(locked_way, pos, dummy_pos)
                            cas_cmp = tl.where(locked_way, ck, -3).to(tl.int64)
                            cas_val = tl.where(locked_way, key, -3).to(tl.int64)
                            prev = tl.atomic_cas(
                                dir_keys_ptr + cas_pos, cas_cmp, cas_val
                            )
                            won = locked_way & (prev == ck)
                            cleared = locked_way & (prev == -1)
                            if tl.sum(cleared.to(tl.int32)) > 0:
                                c2_pos = tl.where(cleared, pos, dummy_pos)
                                c2_cmp = tl.where(cleared, -1, -3).to(tl.int64)
                                c2_val = tl.where(cleared, key, -3).to(tl.int64)
                                prev2 = tl.atomic_cas(
                                    dir_keys_ptr + c2_pos, c2_cmp, c2_val
                                )
                                won = won | (cleared & (prev2 == -1))
                                found = found | (cleared & (prev2 == key))
                            # A later reinsertion of ck can reuse this very way.
                            # Retire its old back-pointer unless the ring already
                            # replaced it. Inactive lanes compare an impossible key.
                            tl.atomic_cas(
                                slot_key_ptr + tl.where(won, vs, 0),
                                tl.where(won, ck, -3).to(tl.int64),
                                tl.full((BLOCK_SIZE,), -1, tl.int64),
                            )
                            is_host_miss = is_host_miss | won
                            assigned_dir = tl.where(won, pos.to(tl.int32), assigned_dir)
                            found = found | won | (locked_way & (prev == key))

        # Spill into an ephemeral slot when every way is active in this call.
        need_overflow = ~found

    need_ephemeral = need_res_copy | need_overflow
    need_claim = is_host_miss | need_ephemeral
    claim_i32 = need_claim.to(tl.int32)
    n_claim = tl.sum(claim_i32)
    if n_claim == 0:
        return

    base_ring = tl.atomic_add(ring_head_ptr, n_claim)
    local_off = tl.cumsum(claim_i32, axis=0) - 1
    cand_slot = ((base_ring + local_off) % NUM_SLOTS).to(tl.int32)

    # Soft recency pass: prefer slots untouched within GUARD_EPOCHS decode steps.
    need_slot = need_claim
    for _ in tl.static_range(4):
        ep = tl.load(slot_epoch_ptr + cand_slot, mask=need_slot, other=-999999)
        too_hot = need_slot & (ep >= cur_epoch - GUARD_EPOCHS)
        n_hot = tl.sum(too_hot.to(tl.int32))
        if n_hot > 0:
            b2 = tl.atomic_add(ring_head_ptr, n_hot)
            o2 = tl.cumsum(too_hot.to(tl.int32), axis=0) - 1
            next_slot = ((b2 + o2) % NUM_SLOTS).to(tl.int32)
            cand_slot = tl.where(too_hot, next_slot, cand_slot)
        need_slot = too_hot

    # Probe hits are already stamped. Claim atomically since the soft pass can
    # wrap onto another lane's candidate, even within a single CTA.
    prev_call = tl.atomic_max(slot_call_ptr + cand_slot, cur_call, mask=need_claim)
    retry = need_claim & (prev_call >= cur_call)
    n_retry = tl.sum(retry.to(tl.int32))
    # Scan consecutive slots locally so other CTAs cannot skip any for us.
    # One full sweep suffices: stamps persist and hits + claims <= NUM_SLOTS.
    scanned = 0
    while n_retry > 0 and scanned < NUM_SLOTS:
        offset = tl.cumsum(retry.to(tl.int32), axis=0) - 1
        next_slot = ((base_ring + n_claim + scanned + offset) % NUM_SLOTS).to(tl.int32)
        cand_slot = tl.where(retry, next_slot, cand_slot)
        prev_call = tl.atomic_max(slot_call_ptr + cand_slot, cur_call, mask=retry)
        scanned += n_retry
        retry = retry & (prev_call >= cur_call)
        n_retry = tl.sum(retry.to(tl.int32))

    # CAS-guarded eviction avoids clearing a way already taken over in Pass B.
    old_dir = tl.load(
        slot_dir_idx_ptr + tl.where(need_claim, cand_slot, 0),
        mask=need_claim,
        other=-1,
    )
    old_key = tl.load(
        slot_key_ptr + tl.where(need_claim, cand_slot, 0),
        mask=need_claim,
        other=-1,
    )
    has_old = need_claim & (old_dir >= 0) & (old_key >= 0) & (old_dir != assigned_dir)
    if tl.sum(has_old.to(tl.int32)) > 0:
        tl.store(
            dir_call_ptr + tl.where(has_old, old_dir, 0),
            cur_call,
            mask=has_old,
        )
        ev_pos = tl.where(has_old, old_dir.to(tl.int64), dummy_pos)
        ev_cmp = tl.where(has_old, old_key, -3).to(tl.int64)
        ev_val = tl.where(has_old, -1, -3).to(tl.int64)
        tl.atomic_cas(dir_keys_ptr + ev_pos, ev_cmp, ev_val)

    tl.store(
        slot_epoch_ptr + tl.where(need_claim, cand_slot, 0),
        cur_epoch,
        mask=need_claim,
    )
    tl.store(
        dir_call_ptr + tl.where(is_host_miss, assigned_dir, 0),
        cur_call,
        mask=is_host_miss,
    )
    tl.store(
        dir_slots_ptr + tl.where(is_host_miss, assigned_dir, 0),
        cand_slot,
        mask=is_host_miss,
    )
    tl.store(
        slot_dir_idx_ptr + tl.where(need_claim, cand_slot, 0),
        tl.where(is_host_miss, assigned_dir, -1),
        mask=need_claim,
    )
    tl.store(
        slot_key_ptr + tl.where(need_claim, cand_slot, 0),
        tl.where(is_host_miss, key, -1),
        mask=need_claim,
    )
    tl.store(occ_hit_slot_ptr + idx, cand_slot, mask=need_ephemeral)

    # Encode copy source: >= 0 is pinned host row; <= -2 is device kv_buffer row -(v + 2).
    res_dev = tl.load(occ_resident_ptr + idx, mask=need_res_copy, other=-1).to(tl.int64)
    src_loc = tl.where(need_res_copy, -(res_dev + 2), key & _KEY_HOST_MASK)
    dst_phys = tl.load(
        pool_phys_locs_ptr + tl.where(need_claim, cand_slot, 0),
        mask=need_claim,
        other=-1,
    )
    base_m = tl.atomic_add(miss_count_ptr, n_claim)
    m_idx = base_m + local_off
    valid_m = need_claim & (m_idx < MAX_MISS)
    tl.store(miss_src_loc_ptr + tl.where(valid_m, m_idx, 0), src_loc, mask=valid_m)
    tl.store(miss_dst_phys_ptr + tl.where(valid_m, m_idx, 0), dst_phys, mask=valid_m)


@triton.jit
def _emit_global_locs_kernel(
    occ_keys_ptr,
    occ_resident_ptr,
    occ_hit_slot_ptr,
    dir_keys_ptr,
    dir_slots_ptr,
    pool_phys_locs_ptr,
    out_locs_ptr,
    BUCKET_MASK: tl.constexpr,
    UNIFIED_MODE: tl.constexpr,
    N_OCC,
    BLOCK_SIZE: tl.constexpr,
):
    """Resolve final device locations after the claim barrier."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N_OCC

    res = tl.load(occ_resident_ptr + idx, mask=mask, other=-1)
    key = tl.load(occ_keys_ptr + idx, mask=mask, other=-1)
    hit_s = tl.load(occ_hit_slot_ptr + idx, mask=mask, other=-1)

    has_direct_slot = mask & (hit_s >= 0)
    out_phys = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
    if not UNIFIED_MODE:
        out_phys = tl.where(mask & (res >= 0), res, out_phys)
    if tl.sum(has_direct_slot.to(tl.int32)) > 0:
        direct_phys = tl.load(
            pool_phys_locs_ptr + tl.where(has_direct_slot, hit_s, 0),
            mask=has_direct_slot,
            other=-1,
        )
        out_phys = tl.where(has_direct_slot, direct_phys, out_phys)

    need_dir = mask & (~has_direct_slot) & (key >= 0)
    if not UNIFIED_MODE:
        need_dir = need_dir & (res < 0)

    if tl.sum(need_dir.to(tl.int32)) > 0:
        base_dir = _directory_base(key, BUCKET_MASK)
        found = ~need_dir
        slot = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        for w in tl.static_range(_WAYS):
            pos = base_dir + w
            active = ~found
            ck = tl.load(dir_keys_ptr + pos, mask=active, other=-2)
            hit = active & (ck == key)
            if tl.sum(hit.to(tl.int32)) > 0:
                s = tl.load(dir_slots_ptr + pos, mask=hit, other=-1)
                slot = tl.where(hit, s, slot)
                found = found | hit
        phys = tl.load(
            pool_phys_locs_ptr + tl.where(need_dir & (slot >= 0), slot, 0),
            mask=need_dir & (slot >= 0),
            other=-1,
        )
        out_phys = tl.where(need_dir, phys, out_phys)

    tl.store(out_locs_ptr + idx, out_phys, mask=mask)


@triton.jit
def _copy_planned_misses_u8_kernel(
    miss_src_loc_ptr,
    miss_dst_phys_ptr,
    miss_count_ptr,
    host_binding_ptr,
    dev_src_base_ptr,
    dev_src_row_stride,
    dst_base_ptr,
    dst_row_stride,
    item_bytes: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    """Copy planned miss rows from pinned host or device kv_buffer into dst_base_ptr."""
    miss_id = tl.program_id(0)
    n_miss = tl.load(miss_count_ptr)
    if miss_id >= n_miss:
        return

    src_loc = tl.load(miss_src_loc_ptr + miss_id).to(tl.int64)
    d_loc = tl.load(miss_dst_phys_ptr + miss_id).to(tl.int64)
    if src_loc == -1 or d_loc < 0:
        return

    if src_loc >= 0:
        host_base_addr = tl.load(host_binding_ptr + 0).to(tl.uint64)
        host_row_stride = tl.load(host_binding_ptr + 1).to(tl.int64)
        src_ptr = (host_base_addr + (src_loc * host_row_stride).to(tl.uint64)).to(
            tl.pointer_type(tl.uint8)
        )
    else:
        dev_row = -(src_loc + 2)
        src_ptr = dev_src_base_ptr + dev_row * dev_src_row_stride
    dst_ptr = dst_base_ptr + d_loc * dst_row_stride

    for off in range(0, item_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        m = offs < item_bytes
        vals = tl.load(src_ptr + offs, mask=m, eviction_policy="evict_first")
        tl.store(dst_ptr + offs, vals, mask=m)


@triton.jit
def _copy_planned_misses_kv_u8_kernel(
    miss_src_loc_ptr,
    miss_dst_phys_ptr,
    miss_count_ptr,
    k_host_binding_ptr,
    v_host_binding_ptr,
    dev_k_base_ptr,
    dev_k_row_stride,
    dev_v_base_ptr,
    dev_v_row_stride,
    dst_k_base_ptr,
    dst_k_row_stride,
    dst_v_base_ptr,
    dst_v_row_stride,
    PAGE_SIZE: tl.constexpr,
    k_item_bytes: tl.constexpr,
    v_item_bytes: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    """Copy planned K and V miss rows from pinned host or device pool into dst buffers."""
    miss_id = tl.program_id(0)
    n_miss = tl.load(miss_count_ptr)
    if miss_id >= n_miss:
        return

    src_loc = tl.load(miss_src_loc_ptr + miss_id).to(tl.int64)
    d_loc = tl.load(miss_dst_phys_ptr + miss_id).to(tl.int64)
    if src_loc == -1 or d_loc < 0:
        return

    if src_loc >= 0:
        page_id = src_loc // PAGE_SIZE
        tok_in_page = src_loc % PAGE_SIZE
        k_base = tl.load(k_host_binding_ptr + 0).to(tl.uint64)
        k_page_stride = tl.load(k_host_binding_ptr + 1).to(tl.int64)
        k_tok_stride = tl.load(k_host_binding_ptr + 2).to(tl.int64)
        v_base = tl.load(v_host_binding_ptr + 0).to(tl.uint64)
        v_page_stride = tl.load(v_host_binding_ptr + 1).to(tl.int64)
        v_tok_stride = tl.load(v_host_binding_ptr + 2).to(tl.int64)
        k_src_ptr = (
            k_base
            + (page_id * k_page_stride + tok_in_page * k_tok_stride).to(tl.uint64)
        ).to(tl.pointer_type(tl.uint8))
        v_src_ptr = (
            v_base
            + (page_id * v_page_stride + tok_in_page * v_tok_stride).to(tl.uint64)
        ).to(tl.pointer_type(tl.uint8))
    else:
        dev_row = -(src_loc + 2)
        k_src_ptr = dev_k_base_ptr + dev_row * dev_k_row_stride
        v_src_ptr = dev_v_base_ptr + dev_row * dev_v_row_stride

    k_dst_ptr = dst_k_base_ptr + d_loc * dst_k_row_stride
    for off in range(0, k_item_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        m = offs < k_item_bytes
        vals = tl.load(k_src_ptr + offs, mask=m, eviction_policy="evict_first")
        tl.store(k_dst_ptr + offs, vals, mask=m)

    v_dst_ptr = dst_v_base_ptr + d_loc * dst_v_row_stride
    for off in range(0, v_item_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        m = offs < v_item_bytes
        vals = tl.load(v_src_ptr + offs, mask=m, eviction_policy="evict_first")
        tl.store(v_dst_ptr + offs, vals, mask=m)


def _host_ref_strides_bytes(
    ref: torch.Tensor, *, page_size: int, min_row_bytes: int
) -> tuple[int, int, int]:
    """Return (base_ptr, page_stride_bytes, tok_stride_bytes) for 2D/3D/4D host refs."""
    if not ref.is_pinned():
        raise ValueError(
            "HiSparse global LRU needs pinned host rows covering device KV"
        )
    elem_bytes = ref.element_size()
    if ref.stride(-1) != 1:
        raise ValueError(
            "HiSparse global LRU requires contiguous inner dimension on host"
        )
    if ref.ndim == 4:
        if ref.shape[1] != page_size:
            raise ValueError(
                f"Expected 4D host page dimension {page_size}, got {ref.shape[1]}"
            )
        if ref.stride(2) != ref.shape[3]:
            raise ValueError(
                "HiSparse global LRU requires contiguous head/dim host rows"
            )
        page_stride_bytes = ref.stride(0) * elem_bytes
        tok_stride_bytes = ref.stride(1) * elem_bytes
    elif ref.ndim == 3:
        if ref.stride(1) != ref.shape[2]:
            raise ValueError(
                "HiSparse global LRU requires contiguous head/dim host rows"
            )
        tok_stride_bytes = ref.stride(0) * elem_bytes
        page_stride_bytes = tok_stride_bytes * page_size
    elif ref.ndim == 2:
        tok_stride_bytes = ref.stride(0) * elem_bytes
        page_stride_bytes = tok_stride_bytes * page_size
    else:
        raise ValueError(f"Unsupported host ref ndim={ref.ndim}")
    if tok_stride_bytes < min_row_bytes:
        raise ValueError(
            "HiSparse global LRU needs pinned host rows covering device KV"
        )
    return ref.data_ptr(), page_stride_bytes, tok_stride_bytes


class HiSparseGlobalLRUBuffer:
    """Global cross-request (and optionally cross-layer) exact-LRU HiSparse buffer.

    Request release only drops that request's mappings. Cached host rows can
    still serve other requests sharing the prefix. The host pool owner must
    call ``invalidate_host_slots`` on every attached buffer before freed rows
    are reused, ordered before the next lookup of those rows.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        *,
        req_to_token_pool,
        token_to_kv_pool,
        top_k: int,
        pool_slots: torch.Tensor,
        max_host_slots: int,
        device: str = "cuda",
        guard_epochs: int = 2,
        unified_cross_layer_pool: Optional[
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]
        ] = None,
        max_rows: Optional[int] = None,
    ):
        self.pool = token_to_kv_pool
        self.req_to_token = req_to_token_pool.req_to_token
        self.page_size = self.pool.page_size
        self.top_k = int(top_k)
        self.device = device
        self.guard_epochs = int(guard_epochs)
        if self.guard_epochs < 0:
            raise ValueError(f"guard_epochs must be non-negative, got {guard_epochs}")

        self.is_qsa = isinstance(token_to_kv_pool, QSATokenToKVPool)
        self.unified_cross_layer_pool = None
        self.unified_k_pool: Optional[torch.Tensor] = None
        self.unified_v_pool: Optional[torch.Tensor] = None
        if unified_cross_layer_pool is not None:
            if self.is_qsa:
                if (
                    not isinstance(unified_cross_layer_pool, tuple)
                    or len(unified_cross_layer_pool) != 2
                ):
                    raise ValueError(
                        "QSA unified_cross_layer_pool must be a (unified_k, unified_v) tuple"
                    )
                self.unified_k_pool, self.unified_v_pool = unified_cross_layer_pool
                full_pool = self.pool.full_kv_pool
                if self.unified_k_pool.dtype != self.unified_v_pool.dtype or (
                    self.unified_k_pool.dtype
                    not in (full_pool.dtype, full_pool.store_dtype)
                ):
                    raise ValueError(
                        "QSA unified K and V must share the KV pool dtype "
                        f"({full_pool.dtype}) or its storage dtype ({full_pool.store_dtype})"
                    )
                if (
                    not self.unified_k_pool.is_contiguous()
                    or not self.unified_v_pool.is_contiguous()
                ):
                    raise ValueError(
                        "QSA unified_cross_layer_pool tensors must be contiguous"
                    )
            else:
                self.unified_cross_layer_pool = unified_cross_layer_pool

        rows, context = self.req_to_token.shape
        self.max_reqs = rows
        self.max_rows = rows if max_rows is None else max(rows, int(max_rows))

        if self.is_qsa:
            layers = len(self.pool.full_attention_layer_id_mapping)
            self.k_buffers = self.pool.full_kv_pool.k_buffer
            self.v_buffers = self.pool.full_kv_pool.v_buffer
            self.index_buffers = self.pool.qsa_compressed_k_buffer_pool
            self.qsa_compressed_page_size = self.pool.qsa_compressed_page_size
            self.base_pages = self.pool.qsa_base_pages
            self.index_pages = self.pool.qsa_index_pages
        else:
            layers = self.pool.layer_num
            self.k_buffers = ()
            self.v_buffers = ()
            self.index_buffers = [
                b for b in self.pool.index_k_with_scale_buffer if b.shape[0] > 0
            ]
            self.qsa_compressed_page_size = 1
            self.base_pages = self.pool.size // self.page_size + 1
            self.index_pages = (
                self.index_buffers[0].shape[0]
                if self.index_buffers
                else self.base_pages
            )
        self.layer_num = layers

        self.host_locs = torch.full(
            (rows, context), -1, dtype=torch.int64, device=device
        )
        self.protected_lens = torch.zeros(rows, dtype=torch.int64, device=device)
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)
        self.host_bindings = torch.zeros((layers, 2), dtype=torch.int64, device=device)
        self.k_host_bindings = torch.zeros(
            (layers, 3), dtype=torch.int64, device=device
        )
        self.v_host_bindings = torch.zeros(
            (layers, 3), dtype=torch.int64, device=device
        )
        self.host_pool = None
        self.host_gen = torch.zeros(max_host_slots, dtype=torch.int32, device=device)

        self.pool_phys_locs = pool_slots.to(
            dtype=torch.int32, device=device
        ).contiguous()
        self.num_slots = int(self.pool_phys_locs.numel())
        if self.num_slots < self.top_k or self.num_slots <= 0:
            raise ValueError(
                f"HiSparseGlobalLRUBuffer needs at least top_k ({self.top_k}) slots, "
                f"got {self.num_slots}"
            )

        # The extra tail holds dummy CAS targets for inactive lanes.
        self.num_buckets = _next_pow2(max(4, (self.num_slots + 1) // 2))
        self.bucket_mask = self.num_buckets - 1
        num_entries = self.num_buckets * _WAYS.value
        dir_width = num_entries + 1024

        unified = self._is_unified()
        self.num_dirs = 1 if unified else layers
        self.dir_keys = torch.full(
            (self.num_dirs, dir_width), -1, dtype=torch.int64, device=device
        )
        self.dir_keys[:, num_entries:] = -4
        self.dir_slots = torch.full(
            (self.num_dirs, num_entries),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.dir_call = torch.zeros(
            (self.num_dirs, dir_width), dtype=torch.int64, device=device
        )
        self.dir_call[:, num_entries:] = -4
        self.slot_dir_idx = torch.full(
            (self.num_dirs, self.num_slots), -1, dtype=torch.int32, device=device
        )
        self.slot_key = torch.full(
            (self.num_dirs, self.num_slots), -1, dtype=torch.int64, device=device
        )
        self.slot_epoch = torch.full(
            (self.num_dirs, self.num_slots), -999999, dtype=torch.int64, device=device
        )
        self.slot_call = torch.zeros(
            (self.num_dirs, self.num_slots), dtype=torch.int64, device=device
        )
        self.ring_head = torch.zeros(
            (self.num_dirs, 1), dtype=torch.int64, device=device
        )
        self.cur_epoch = torch.ones(
            (self.num_dirs, 1), dtype=torch.int64, device=device
        )
        self.cur_call = torch.ones((self.num_dirs, 1), dtype=torch.int64, device=device)

        max_occ = self.max_rows * self.top_k
        self.max_miss = max_occ
        self.occ_keys = torch.empty((max_occ,), dtype=torch.int64, device=device)
        self.occ_resident = torch.empty((max_occ,), dtype=torch.int32, device=device)
        self.occ_hit_slot = torch.empty((max_occ,), dtype=torch.int32, device=device)
        self.miss_src_loc = torch.empty(
            (self.max_miss,), dtype=torch.int64, device=device
        )
        self.miss_dst_phys = torch.empty(
            (self.max_miss,), dtype=torch.int32, device=device
        )
        self.miss_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self.result = torch.full(
            (self.max_rows, self.top_k), -1, dtype=torch.int32, device=device
        )

    def _is_unified(self) -> bool:
        return (
            self.unified_k_pool is not None
            if self.is_qsa
            else self.unified_cross_layer_pool is not None
        )

    def _local_layer_id(self, layer_id: int) -> int:
        if self.is_qsa:
            return self.pool._transfer_full_attention_id(layer_id)
        return layer_id - self.pool.start_layer

    def decode_kv_buffers(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (k_buf, v_buf) indexed by swap_in_selected_pages for a QSA layer."""
        if not self.is_qsa:
            raise RuntimeError("decode_kv_buffers is only supported for QSA pools")
        if self.unified_k_pool is not None and self.unified_v_pool is not None:
            k, v = self.unified_k_pool, self.unified_v_pool
        else:
            local_layer = self._local_layer_id(layer_id)
            k, v = self.k_buffers[local_layer], self.v_buffers[local_layer]
        # FP8 pools use uint8 storage. Attention consumes the logical KV dtype.
        dtype = self.pool.full_kv_pool.dtype
        return k.view(dtype), v.view(dtype)

    def attach_host_pool(self, host_pool, *, layer_offset: int = 0) -> None:
        if self.index_buffers:
            required = self.base_pages + triton.cdiv(host_pool.size, self.page_size)
            if required > self.index_pages:
                raise ValueError(
                    f"HiSparse global LRU index expansion needs {required} pages "
                    f"to cover the host pool, got {self.index_pages}"
                )
        if self.is_qsa:
            if host_pool.layout not in (
                "layer_first",
                "page_first",
                "page_first_direct",
            ):
                raise ValueError(
                    f"Unsupported QSA HiSparse host layout {host_pool.layout!r}. "
                    "Expected layer_first, page_first, or page_first_direct."
                )
            k_refs = host_pool.k_data_refs[layer_offset : layer_offset + self.layer_num]
            v_refs = host_pool.v_data_refs[layer_offset : layer_offset + self.layer_num]
            if len(k_refs) != self.layer_num or len(v_refs) != self.layer_num:
                raise ValueError("HiSparse global LRU host/device layer counts differ")
            k_bindings = []
            v_bindings = []
            for idx, (k_ref, v_ref) in enumerate(zip(k_refs, v_refs)):
                dst_k = (
                    self.unified_k_pool
                    if self.unified_k_pool is not None
                    else self.k_buffers[idx]
                )
                dst_v = (
                    self.unified_v_pool
                    if self.unified_v_pool is not None
                    else self.v_buffers[idx]
                )
                k_row_bytes = dst_k[0].numel() * dst_k.element_size()
                v_row_bytes = dst_v[0].numel() * dst_v.element_size()
                k_bindings.append(
                    _host_ref_strides_bytes(
                        k_ref, page_size=self.page_size, min_row_bytes=k_row_bytes
                    )
                )
                v_bindings.append(
                    _host_ref_strides_bytes(
                        v_ref, page_size=self.page_size, min_row_bytes=v_row_bytes
                    )
                )
            self.k_host_bindings.copy_(
                torch.tensor(k_bindings, dtype=torch.int64, device=self.device)
            )
            self.v_host_bindings.copy_(
                torch.tensor(v_bindings, dtype=torch.int64, device=self.device)
            )
            self.host_pool = host_pool
            return

        refs = host_pool.data_refs[layer_offset : layer_offset + self.layer_num]
        if len(refs) != self.layer_num:
            raise ValueError("HiSparse global LRU host/device layer counts differ")
        bindings = []
        for idx, host in enumerate(refs):
            host_u8 = host.view(torch.uint8)
            dst_u8 = (
                self.unified_cross_layer_pool
                if self.unified_cross_layer_pool is not None
                else self.pool.kv_buffer[idx].view(torch.uint8)
            )
            if not host.is_pinned() or host_u8.stride(0) < dst_u8.stride(0):
                raise ValueError(
                    "HiSparse global LRU needs pinned host rows covering device KV"
                )
            bindings.append((host_u8.data_ptr(), host_u8.stride(0)))
        self.host_bindings.copy_(
            torch.tensor(bindings, dtype=torch.int64, device=self.device)
        )
        self.host_pool = host_pool

    def prepare_decode_rows(self, num_rows: int) -> None:
        if self.num_real_reqs.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        self.num_real_reqs.fill_(max(0, int(num_rows)))

    def prepare_forward(self, forward_batch) -> None:
        self.prepare_decode_rows(
            0 if forward_batch.forward_mode.is_idle() else forward_batch.batch_size
        )

    def preserve_index(self, device_tokens: torch.Tensor, host_tokens: torch.Tensor):
        source = device_tokens[:: self.page_size] // self.page_size
        destination = self.base_pages + host_tokens[:: self.page_size] // self.page_size
        if self.is_qsa:
            cps = self.qsa_compressed_page_size
            offsets = torch.arange(cps, device=source.device)
            src_rows = (source[:, None] * cps + offsets[None, :]).reshape(-1)
            dst_rows = (destination[:, None] * cps + offsets[None, :]).reshape(-1)
            for buffer in self.index_buffers:
                # FP8 advanced indexing is unavailable on some backends.
                rows = buffer.view(torch.uint8)
                rows[dst_rows] = rows[src_rows]
            return
        for buffer in self.index_buffers:
            buffer[destination] = buffer[source]

    def invalidate_host_slots(self, host_slots: torch.Tensor) -> None:
        """Retire physical host token rows across all requests and layers."""
        if host_slots.numel() > 0:
            self.host_gen[host_slots.to(device=self.device, dtype=torch.long)] += 1

    def release(self, req_id: int) -> None:
        self.protected_lens[req_id] = 0
        self.host_locs[req_id].fill_(-1)

    def indexer_page_table(
        self, *, req_pool_indices: torch.Tensor, num_pages: int
    ) -> torch.Tensor:
        req_ids = req_pool_indices.long()
        tokens = self.req_to_token[
            req_ids, : num_pages * self.page_size : self.page_size
        ]
        hosts = self.host_locs[req_ids, : num_pages * self.page_size : self.page_size]
        host_pages = torch.where(
            hosts >= 0, self.base_pages + hosts // self.page_size, -1
        )
        pages = torch.where(tokens < 0, host_pages, tokens // self.page_size)
        starts = torch.arange(num_pages, device=self.device) * self.page_size
        protected = starts[None, :] < self.protected_lens[req_ids, None]
        valid = (pages >= 0) & (pages < self.index_pages)
        torch._assert_async(
            (~protected | valid).all(),
            "HiSparse global LRU backend lost an active index page",
        )
        return torch.where(valid, pages, 0).to(torch.int32)

    def swap_in_selected_pages(
        self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id
    ) -> torch.Tensor:
        del compressed_seq_lens
        num_reqs = req_pool_indices.shape[0]
        if top_k_result.shape != (num_reqs, self.top_k):
            raise ValueError(
                f"Expected top_k_result shape {(num_reqs, self.top_k)}, "
                f"got {tuple(top_k_result.shape)}"
            )
        n_occ = num_reqs * self.top_k
        if n_occ > self.num_slots:
            raise ValueError(
                f"Batch selections ({num_reqs} * {self.top_k} = {n_occ}) exceed "
                f"pool capacity ({self.num_slots} slots)"
            )

        local_layer = self._local_layer_id(layer_id)
        unified = self._is_unified()
        dir_id = 0 if unified else local_layer
        if num_reqs > self.max_rows:
            raise ValueError(f"Batch rows {num_reqs} exceeds max_rows {self.max_rows}")
        result = self.result[:num_reqs]

        # In unified mode, bump the shared step epoch once per decode step (layer 0),
        # while cur_call always increments per call for hard same-call protection.
        _prepare_plan_kernel[(1,)](
            self.cur_epoch[dir_id],
            self.cur_call[dir_id],
            self.miss_count,
            BUMP_EPOCH=(not unified) or (local_layer == 0),
        )

        grid_occ = (triton.cdiv(n_occ, 256),)
        layer_key_bits = (
            ((local_layer & _KEY_LAYER_MASK) << _KEY_HOST_BITS) if unified else 0
        )
        _probe_hits_8way_kernel[grid_occ](
            req_pool_indices,
            top_k_result.reshape(-1),
            self.req_to_token,
            self.host_locs,
            self.host_gen,
            self.num_real_reqs,
            self.cur_epoch[dir_id],
            self.cur_call[dir_id],
            self.req_to_token.stride(0),
            self.top_k,
            layer_key_bits,
            UNIFIED_MODE=unified,
            dir_keys_ptr=self.dir_keys[dir_id],
            dir_slots_ptr=self.dir_slots[dir_id],
            dir_call_ptr=self.dir_call[dir_id],
            BUCKET_MASK=self.bucket_mask,
            slot_epoch_ptr=self.slot_epoch[dir_id],
            slot_call_ptr=self.slot_call[dir_id],
            occ_keys_ptr=self.occ_keys,
            occ_resident_ptr=self.occ_resident,
            occ_hit_slot_ptr=self.occ_hit_slot,
            N_OCC=n_occ,
            BLOCK_SIZE=256,
        )

        _claim_misses_8way_kernel[grid_occ](
            self.occ_keys,
            self.occ_resident,
            self.occ_hit_slot,
            self.cur_epoch[dir_id],
            self.cur_call[dir_id],
            self.dir_keys[dir_id],
            self.dir_slots[dir_id],
            self.dir_call[dir_id],
            BUCKET_MASK=self.bucket_mask,
            slot_dir_idx_ptr=self.slot_dir_idx[dir_id],
            slot_key_ptr=self.slot_key[dir_id],
            slot_epoch_ptr=self.slot_epoch[dir_id],
            slot_call_ptr=self.slot_call[dir_id],
            ring_head_ptr=self.ring_head[dir_id],
            pool_phys_locs_ptr=self.pool_phys_locs,
            NUM_SLOTS=self.num_slots,
            GUARD_EPOCHS=self.guard_epochs,
            miss_src_loc_ptr=self.miss_src_loc,
            miss_dst_phys_ptr=self.miss_dst_phys,
            miss_count_ptr=self.miss_count,
            MAX_MISS=self.max_miss,
            N_OCC=n_occ,
            BLOCK_SIZE=256,
        )

        _emit_global_locs_kernel[grid_occ](
            self.occ_keys,
            self.occ_resident,
            self.occ_hit_slot,
            self.dir_keys[dir_id],
            self.dir_slots[dir_id],
            self.pool_phys_locs,
            result.reshape(-1),
            BUCKET_MASK=self.bucket_mask,
            UNIFIED_MODE=unified,
            N_OCC=n_occ,
            BLOCK_SIZE=256,
        )

        if self.is_qsa:
            dev_k = self.k_buffers[local_layer]
            dev_v = self.v_buffers[local_layer]
            dst_k, dst_v = self.decode_kv_buffers(layer_id)
            dev_k_u8 = dev_k.view(torch.uint8)
            dev_v_u8 = dev_v.view(torch.uint8)
            dst_k_u8 = dst_k.view(torch.uint8)
            dst_v_u8 = dst_v.view(torch.uint8)
            k_item_bytes = dst_k[0].numel() * dst_k.element_size()
            v_item_bytes = dst_v[0].numel() * dst_v.element_size()
            _copy_planned_misses_kv_u8_kernel[(n_occ,)](
                self.miss_src_loc,
                self.miss_dst_phys,
                self.miss_count,
                self.k_host_bindings[local_layer],
                self.v_host_bindings[local_layer],
                dev_k_u8,
                int(dev_k_u8.stride(0)),
                dev_v_u8,
                int(dev_v_u8.stride(0)),
                dst_k_u8,
                int(dst_k_u8.stride(0)),
                dst_v_u8,
                int(dst_v_u8.stride(0)),
                PAGE_SIZE=self.page_size,
                k_item_bytes=k_item_bytes,
                v_item_bytes=v_item_bytes,
                BLOCK_BYTES=1024,
            )
            return result

        dev_src_u8 = self.pool.kv_buffer[local_layer].view(torch.uint8)
        dst_u8 = self.unified_cross_layer_pool if unified else dev_src_u8
        item_bytes = int(dst_u8.stride(0))
        _copy_planned_misses_u8_kernel[(n_occ,)](
            self.miss_src_loc,
            self.miss_dst_phys,
            self.miss_count,
            self.host_bindings[local_layer],
            dev_src_u8,
            int(dev_src_u8.stride(0)),
            dst_u8,
            item_bytes,
            item_bytes=item_bytes,
            BLOCK_BYTES=1024,
        )
        return result
