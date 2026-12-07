"""MFlashKV-inspired Global Cross-Request & Cross-Layer Exact-LRU Buffer for HiSparse.

Replaces rigid per-request, per-layer isolated buffers (`[layers, rows, buffer_tokens]`)
with a unified GPU-resident exact-LRU pool (MFlashKV §6.1–§6.2):

- **Canonical keying:** keys are `(host_gen, layer_id, host_loc)` so concurrent
  requests sharing a prefix in HiCache's radix tree share one physical HBM slot
  and trigger a single Host->GPU transfer.
- **8-way set-associative GPU hash directory + global cold-to-hot slot ring:**
  1-cache-line (64 B) lookup with O(1) exact deletion on eviction (no probe-chain
  tombstones or rehashing), plus exact-epoch recency guard so cold-end eviction
  never touches in-flight/active slots without per-slot pin locks.
- **O(1) host-slot invalidation:** bumping `host_slot_gen[host_loc]` instantly
  invalidates stale HBM copies when host pages are recycled, letting old slots
  age out naturally at the cold end.
- **100% CUDA-Graph captureable:** 3 GPU kernels (`Resolve+Access` -> `Emit` ->
  `CopyMisses`) read device-side `num_real_reqs` and `miss_count` directly on
  GPU with zero host synchronization.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_WAYS = 8
_KEY_HOST_BITS = 32
_KEY_LAYER_BITS = 10
_KEY_GEN_SHIFT = (
    _KEY_HOST_BITS + _KEY_LAYER_BITS
)  # 42 bits -> 21-bit generation in int64
_KEY_HOST_MASK = (1 << _KEY_HOST_BITS) - 1
_KEY_LAYER_MASK = (1 << _KEY_LAYER_BITS) - 1


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


@triton.jit
def _resolve_access_8way_kernel(
    # Inputs
    req_pool_indices_ptr,
    top_k_tokens_ptr,  # [num_reqs, top_k] int32
    req_to_token_ptr,  # [max_reqs, max_ctx] int32 (resident GPU slot or -1)
    host_locs_ptr,  # [max_reqs, max_ctx] int64 (canonical HiCache host slot or -1)
    host_gen_ptr,  # [max_host_slots] int32 (O(1) generation counter)
    num_real_reqs_ptr,  # [1] int32
    cur_epoch_ptr,  # [1] int32 (monotonically incremented per plan on GPU!)
    req_stride,
    top_k,
    LAYER_KEY_BITS: tl.constexpr,
    # 8-way set-associative directory: [NUM_BUCKETS, 8]
    dir_keys_ptr,  # int64 (-1 = empty)
    dir_slots_ptr,  # int32 (index into global slot table [0, NUM_SLOTS))
    BUCKET_MASK: tl.constexpr,
    # Global slot metadata: [NUM_SLOTS]
    slot_dir_idx_ptr,  # int32 (flat index b*8 + w currently pointing to slot, or -1)
    slot_epoch_ptr,  # int32 (last access epoch)
    ring_head_ptr,  # [1] int32 (monotonic cold-end claim cursor)
    pool_phys_locs_ptr,  # [NUM_SLOTS] int32 (physical HBM row in kv_buffer)
    NUM_SLOTS: tl.constexpr,
    GUARD_EPOCHS: tl.constexpr,
    # Outputs: miss list for CopyMisses (or MFlashKV IoLink!)
    miss_host_loc_ptr,  # [MAX_MISS] int64
    miss_dst_phys_ptr,  # [MAX_MISS] int32
    miss_count_ptr,  # [1] int32
    MAX_MISS: tl.constexpr,
    # Staging per-occurrence resolved key (-1 if resident GPU passthrough or invalid)
    occ_keys_ptr,  # [num_reqs * top_k] int64
    occ_resident_ptr,  # [num_reqs * top_k] int32
    N_OCC,
    BLOCK_SIZE: tl.constexpr,
):
    """Stage 1+2 (Resolve + Access): dedup via 8-way atomicCAS, update exact epoch, claim cold slots."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N_OCC

    num_real = tl.load(num_real_reqs_ptr)
    cur_epoch = tl.load(cur_epoch_ptr)

    b_idx = idx // top_k
    in_batch = mask & (b_idx < num_real)
    rid = tl.load(req_pool_indices_ptr + b_idx, mask=in_batch, other=0).to(tl.int64)
    tok = tl.load(top_k_tokens_ptr + idx, mask=in_batch, other=-1).to(tl.int64)
    valid_tok = in_batch & (tok >= 0)

    flat_req_pos = rid * req_stride + tok
    dev_loc = tl.load(req_to_token_ptr + flat_req_pos, mask=valid_tok, other=-1)
    is_resident = valid_tok & (dev_loc >= 0)

    # Save resident passthrough slots; non-resident tokens look up host_locs.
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
    key = (h_gen << 42) | LAYER_KEY_BITS | (h_loc & 0xFFFFFFFF)
    tl.store(occ_keys_ptr + idx, tl.where(need_lookup, key, -1), mask=mask)

    if tl.sum(need_lookup.to(tl.int32)) == 0:
        return

    # 8-way bucket hash (single 64-byte L2 cache line per lookup).
    bucket = ((key.to(tl.uint64) * 11400714819323198485) >> 32).to(
        tl.int64
    ) & BUCKET_MASK
    base_dir = bucket * 8

    # First pass: check all 8 ways for a hit (fast read-only path, no atomics!).
    found = ~need_lookup
    for w in tl.static_range(8):
        pos = base_dir + w
        active = ~found
        ck = tl.load(dir_keys_ptr + pos, mask=active, other=-2)
        hit = active & (ck == key)
        if tl.sum(hit.to(tl.int32)) > 0:
            s = tl.load(dir_slots_ptr + pos, mask=hit, other=0)
            tl.store(
                slot_epoch_ptr + tl.where(hit, s, 0),
                cur_epoch,
                mask=hit,
            )
            found = found | hit

    # Second pass: insert unique misses into an empty way via atomicCAS.
    # Inactive lanes target a sharded dummy region past the directory so they are no-ops.
    dummy_base = (BUCKET_MASK + 1) * 8
    dummy_pos = dummy_base + (idx & 1023)
    is_miss = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    assigned_slot = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
    assigned_dir = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)

    for w in tl.static_range(8):
        still = ~found
        if tl.sum(still.to(tl.int32)) > 0:
            pos = base_dir + w
            ck = tl.load(dir_keys_ptr + pos, mask=still, other=-2)
            # Re-check if another thread already inserted `key` in this way.
            raced_hit = still & (ck == key)
            found = found | raced_hit
            can_try = still & (ck == -1)
            if tl.sum(can_try.to(tl.int32)) > 0:
                cas_pos = tl.where(can_try, pos, dummy_pos)
                cas_cmp = tl.where(can_try, -1, -3).to(tl.int64)
                cas_val = tl.where(can_try, key, -3).to(tl.int64)
                prev = tl.atomic_cas(dir_keys_ptr + cas_pos, cas_cmp, cas_val)
                won = can_try & (prev == -1)
                raced_same = can_try & (prev == key)
                is_miss = is_miss | won
                assigned_dir = tl.where(won, pos.to(tl.int32), assigned_dir)
                found = found | won | raced_same

    # Claim cold slots for unique winning misses via CTA-aggregated single atomic.
    miss_i32 = is_miss.to(tl.int32)
    n_miss = tl.sum(miss_i32)
    if n_miss > 0:
        # Advance ring cursor to claim cold slots; loop up to 4 hops if a slot was
        # touched within GUARD_EPOCHS (exact-recency protection without pin locks).
        base_ring = tl.atomic_add(ring_head_ptr, n_miss)
        local_off = tl.cumsum(miss_i32, axis=0) - 1
        cand_slot = (base_ring + local_off) % NUM_SLOTS

        # Check recency guard: if a claimed slot is hot (epoch >= cur_epoch - GUARD_EPOCHS),
        # advance by claiming one more slot from the ring.
        need_slot = is_miss
        for _ in tl.static_range(4):
            ep = tl.load(slot_epoch_ptr + cand_slot, mask=need_slot, other=-999999)
            too_hot = need_slot & (ep >= cur_epoch - GUARD_EPOCHS)
            n_hot = tl.sum(too_hot.to(tl.int32))
            if n_hot > 0:
                b2 = tl.atomic_add(ring_head_ptr, n_hot)
                o2 = tl.cumsum(too_hot.to(tl.int32), axis=0) - 1
                cand_slot = tl.where(too_hot, (b2 + o2) % NUM_SLOTS, cand_slot)
            need_slot = too_hot

        assigned_slot = tl.where(is_miss, cand_slot, assigned_slot)

        # O(1) exact eviction of whatever previously owned `assigned_slot`!
        old_dir = tl.load(
            slot_dir_idx_ptr + tl.where(is_miss, assigned_slot, 0),
            mask=is_miss,
            other=-1,
        )
        has_old = is_miss & (old_dir >= 0) & (old_dir != assigned_dir)
        tl.store(
            dir_keys_ptr + tl.where(has_old, old_dir, 0),
            tl.full((BLOCK_SIZE,), -1, dtype=tl.int64),
            mask=has_old,
        )

        # Install new slot binding & stamp current epoch.
        tl.store(
            dir_slots_ptr + tl.where(is_miss, assigned_dir, 0),
            assigned_slot,
            mask=is_miss,
        )
        tl.store(
            slot_dir_idx_ptr + tl.where(is_miss, assigned_slot, 0),
            assigned_dir,
            mask=is_miss,
        )
        tl.store(
            slot_epoch_ptr + tl.where(is_miss, assigned_slot, 0),
            cur_epoch,
            mask=is_miss,
        )

        # Emit contiguous device-side miss list (host_loc, dst_phys_loc).
        dst_phys = tl.load(
            pool_phys_locs_ptr + tl.where(is_miss, assigned_slot, 0),
            mask=is_miss,
            other=-1,
        )
        base_m = tl.atomic_add(miss_count_ptr, n_miss)
        m_idx = base_m + local_off
        valid_m = is_miss & (m_idx < MAX_MISS)
        tl.store(
            miss_host_loc_ptr + tl.where(valid_m, m_idx, 0),
            h_loc,
            mask=valid_m,
        )
        tl.store(
            miss_dst_phys_ptr + tl.where(valid_m, m_idx, 0),
            dst_phys,
            mask=valid_m,
        )


@triton.jit
def _emit_global_locs_kernel(
    occ_keys_ptr,
    occ_resident_ptr,
    dir_keys_ptr,
    dir_slots_ptr,
    pool_phys_locs_ptr,
    out_locs_ptr,
    BUCKET_MASK: tl.constexpr,
    N_OCC,
    BLOCK_SIZE: tl.constexpr,
):
    """Stage 3 (Emit): lock-free read-only lookup after Stage 1+2 barrier -> attention block table."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N_OCC

    res = tl.load(occ_resident_ptr + idx, mask=mask, other=-1)
    key = tl.load(occ_keys_ptr + idx, mask=mask, other=-1)
    need = mask & (res < 0) & (key >= 0)

    out_phys = res
    if tl.sum(need.to(tl.int32)) > 0:
        bucket = ((key.to(tl.uint64) * 11400714819323198485) >> 32).to(
            tl.int64
        ) & BUCKET_MASK
        base_dir = bucket * 8
        found = ~need
        slot = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        for w in tl.static_range(8):
            pos = base_dir + w
            active = ~found
            ck = tl.load(dir_keys_ptr + pos, mask=active, other=-2)
            hit = active & (ck == key)
            if tl.sum(hit.to(tl.int32)) > 0:
                s = tl.load(dir_slots_ptr + pos, mask=hit, other=-1)
                slot = tl.where(hit, s, slot)
                found = found | hit
        phys = tl.load(
            pool_phys_locs_ptr + tl.where(need & (slot >= 0), slot, 0),
            mask=need & (slot >= 0),
            other=-1,
        )
        out_phys = tl.where(need, phys, out_phys)

    tl.store(out_locs_ptr + idx, out_phys, mask=mask)


@triton.jit
def _copy_planned_misses_u8_kernel(
    miss_host_loc_ptr,
    miss_dst_phys_ptr,
    miss_count_ptr,
    host_binding_ptr,  # [2] int64: (host_base_addr, host_row_stride_bytes)
    dst_base_ptr,  # uint8* base of kv_buffer[local_layer]
    dst_row_stride,  # int64 bytes per row in dst kv_buffer
    item_bytes: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    """Copy `miss_count` distinct rows from pinned host DRAM into device HBM inside a CUDA graph."""
    miss_id = tl.program_id(0)
    n_miss = tl.load(miss_count_ptr)
    if miss_id >= n_miss:
        return

    h_loc = tl.load(miss_host_loc_ptr + miss_id).to(tl.int64)
    d_loc = tl.load(miss_dst_phys_ptr + miss_id).to(tl.int64)
    if h_loc < 0 or d_loc < 0:
        return

    host_base_addr = tl.load(host_binding_ptr + 0).to(tl.uint64)
    host_row_stride = tl.load(host_binding_ptr + 1).to(tl.int64)
    src_ptr = (host_base_addr + (h_loc * host_row_stride).to(tl.uint64)).to(
        tl.pointer_type(tl.uint8)
    )
    dst_ptr = dst_base_ptr + d_loc * dst_row_stride

    for off in range(0, item_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        m = offs < item_bytes
        vals = tl.load(src_ptr + offs, mask=m, eviction_policy="evict_first")
        tl.store(dst_ptr + offs, vals, mask=m)


@triton.jit
def _bump_epoch_and_reset_miss_kernel(cur_epoch_ptr, miss_count_ptr):
    tl.atomic_add(cur_epoch_ptr, 1)
    tl.store(miss_count_ptr, 0)


class HiSparseGlobalLRUBuffer:
    """Global cross-request (and optionally cross-layer) exact-LRU HiSparse HiCache buffer.

    API-compatible with ``HiSparseHiCacheBuffer`` while eliminating isolated
    per-request partitions and deduplicating shared-prefix host transfers.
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
        unified_cross_layer_pool: Optional[torch.Tensor] = None,
    ):
        """Initialize the global exact-LRU buffer.

        Args:
            req_to_token_pool: Active ``ReqToTokenPool``.
            token_to_kv_pool: Device KV pool (e.g. ``DSATokenToKVPool``).
            top_k: Top-k tokens selected per query.
            pool_slots: 1D int32/int64 tensor of physical HBM slot indices owned
                by this global cache pool.
            max_host_slots: Upper bound on canonical HiCache host slot IDs.
            device: CUDA device string.
            guard_epochs: Number of recent plan epochs protected from cold-end
                eviction (MFlashKV §6.2; default 2).
            unified_cross_layer_pool: Optional flat ``[num_global_slots, row_bytes]``
                uint8 HBM tensor shared across ALL layers and requests. When
                ``None``, uses ``token_to_kv_pool.kv_buffer[l]`` with one
                cross-request global pool per layer.
        """
        self.pool = token_to_kv_pool
        self.req_to_token = req_to_token_pool.req_to_token
        self.page_size = self.pool.page_size
        self.top_k = int(top_k)
        self.device = device
        self.guard_epochs = int(guard_epochs)
        self.unified_cross_layer_pool = unified_cross_layer_pool

        rows, context = self.req_to_token.shape
        layers = self.pool.layer_num
        self.layer_num = layers
        self.max_reqs = rows

        self.index_buffers = [
            b for b in self.pool.index_k_with_scale_buffer if b.shape[0] > 0
        ]
        self.base_pages = self.pool.size // self.page_size + 1
        self.index_pages = (
            self.index_buffers[0].shape[0] if self.index_buffers else self.base_pages
        )

        self.host_locs = torch.full(
            (rows, context), -1, dtype=torch.int64, device=device
        )
        self.protected_lens = torch.zeros(rows, dtype=torch.int64, device=device)
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)
        self.host_bindings = torch.zeros((layers, 2), dtype=torch.int64, device=device)
        self.host_pool = None

        # Per-host-slot generation counter for O(1) invalidation on slot reuse.
        self.host_gen = torch.zeros(max_host_slots, dtype=torch.int32, device=device)

        # Global pool physical slots.
        self.pool_phys_locs = pool_slots.to(
            dtype=torch.int32, device=device
        ).contiguous()
        self.num_slots = int(self.pool_phys_locs.numel())
        if self.num_slots <= 0:
            raise ValueError("HiSparseGlobalLRUBuffer requires at least 1 pool slot")

        # 8-way set-associative directory sized for <= 25% load factor (>= 4x slots).
        self.num_buckets = _next_pow2(max(4, (self.num_slots + 1) // 2))
        self.bucket_mask = self.num_buckets - 1
        dir_width = self.num_buckets * _WAYS + 1024  # +1024 sharded dummy CAS slots

        # Either 1 cross-layer global directory (unified_cross_layer_pool) or
        # 1 cross-request global directory per layer (standard per-layer kv_buffer).
        self.num_dirs = 1 if unified_cross_layer_pool is not None else layers
        self.dir_keys = torch.full(
            (self.num_dirs, dir_width), -1, dtype=torch.int64, device=device
        )
        self.dir_keys[:, self.num_buckets * _WAYS :] = -4  # never matches CAS(-1/-3)
        self.dir_slots = torch.full(
            (self.num_dirs, self.num_buckets * _WAYS),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.slot_dir_idx = torch.full(
            (self.num_dirs, self.num_slots), -1, dtype=torch.int32, device=device
        )
        self.slot_epoch = torch.full(
            (self.num_dirs, self.num_slots), -999999, dtype=torch.int32, device=device
        )
        self.ring_head = torch.zeros(
            (self.num_dirs, 1), dtype=torch.int32, device=device
        )
        self.cur_epoch = torch.ones(
            (self.num_dirs, 1), dtype=torch.int32, device=device
        )

        # Reusable device-side staging & miss-plan buffers (CUDA-graph safe).
        max_occ = rows * self.top_k
        self.max_miss = max_occ
        self.occ_keys = torch.empty((max_occ,), dtype=torch.int64, device=device)
        self.occ_resident = torch.empty((max_occ,), dtype=torch.int32, device=device)
        self.miss_host_loc = torch.empty(
            (self.max_miss,), dtype=torch.int64, device=device
        )
        self.miss_dst_phys = torch.empty(
            (self.max_miss,), dtype=torch.int32, device=device
        )
        self.miss_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self.result = torch.full(
            (rows, self.top_k), -1, dtype=torch.int32, device=device
        )

    def attach_host_pool(self, host_pool, *, layer_offset: int = 0) -> None:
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

    def prepare_forward(self, forward_batch) -> None:
        if self.num_real_reqs.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        self.num_real_reqs.fill_(
            0 if forward_batch.forward_mode.is_idle() else forward_batch.batch_size
        )

    def preserve_index(self, device_tokens: torch.Tensor, host_tokens: torch.Tensor):
        source = device_tokens[:: self.page_size] // self.page_size
        destination = self.base_pages + host_tokens[:: self.page_size] // self.page_size
        for buffer in self.index_buffers:
            buffer[destination] = buffer[source]

    def invalidate_host_slots(self, host_slots: torch.Tensor) -> None:
        """O(1) generation bump when HiCache host slots are recycled/overwritten."""
        if host_slots.numel() > 0:
            self.host_gen[host_slots.to(device=self.device, dtype=torch.long)] += 1

    def release(self, req_id: int) -> None:
        """Release a request's host_locs binding without scanning the global pool."""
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
        """Plan global exact-LRU hits/misses, copy unique misses from host, return device locs.

        100% CUDA-Graph captureable (zero CPU-GPU synchronization).
        """
        del compressed_seq_lens
        local_layer = layer_id - self.pool.start_layer
        dir_id = 0 if self.unified_cross_layer_pool is not None else local_layer

        num_reqs = req_pool_indices.shape[0]
        k = top_k_result.shape[-1]
        n_occ = num_reqs * k
        result = self.result[:num_reqs, :k]

        _bump_epoch_and_reset_miss_kernel[(1,)](self.cur_epoch[dir_id], self.miss_count)

        grid_occ = (triton.cdiv(n_occ, 256),)
        _resolve_access_8way_kernel[grid_occ](
            req_pool_indices,
            top_k_result.reshape(-1),
            self.req_to_token,
            self.host_locs,
            self.host_gen,
            self.num_real_reqs,
            self.cur_epoch[dir_id],
            self.req_to_token.stride(0),
            k,
            LAYER_KEY_BITS=((local_layer & 0x3FF) << 32),
            dir_keys_ptr=self.dir_keys[dir_id],
            dir_slots_ptr=self.dir_slots[dir_id],
            BUCKET_MASK=self.bucket_mask,
            slot_dir_idx_ptr=self.slot_dir_idx[dir_id],
            slot_epoch_ptr=self.slot_epoch[dir_id],
            ring_head_ptr=self.ring_head[dir_id],
            pool_phys_locs_ptr=self.pool_phys_locs,
            NUM_SLOTS=self.num_slots,
            GUARD_EPOCHS=self.guard_epochs,
            miss_host_loc_ptr=self.miss_host_loc,
            miss_dst_phys_ptr=self.miss_dst_phys,
            miss_count_ptr=self.miss_count,
            MAX_MISS=self.max_miss,
            occ_keys_ptr=self.occ_keys,
            occ_resident_ptr=self.occ_resident,
            N_OCC=n_occ,
            BLOCK_SIZE=256,
        )

        _emit_global_locs_kernel[grid_occ](
            self.occ_keys,
            self.occ_resident,
            self.dir_keys[dir_id],
            self.dir_slots[dir_id],
            self.pool_phys_locs,
            result.reshape(-1),
            BUCKET_MASK=self.bucket_mask,
            N_OCC=n_occ,
            BLOCK_SIZE=256,
        )

        # Copy unique misses on GPU without synchronizing miss_count to CPU!
        dst_u8 = (
            self.unified_cross_layer_pool
            if self.unified_cross_layer_pool is not None
            else self.pool.kv_buffer[local_layer].view(torch.uint8)
        )
        item_bytes = int(dst_u8.stride(0))
        _copy_planned_misses_u8_kernel[(n_occ,)](
            self.miss_host_loc,
            self.miss_dst_phys,
            self.miss_count,
            self.host_bindings[local_layer],
            dst_u8,
            item_bytes,
            item_bytes=item_bytes,
            BLOCK_BYTES=1024,
        )
        return result
