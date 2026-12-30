# SPDX-License-Identifier: Apache-2.0
"""Graph-safe 64-token exact BF16 recent-token tail ring for ManifoldKV v4/v5.

Supports symmetric and asymmetric presets (including `manifold_4b_s4d2b`),
16-shape S4D-2b++ encode, online Value-coherence `c_b*`, Dual-Band DC stripping,
weight-absorbed `R_v`, on-demand `PagedTailPool`, and CUDA-graph-safe eviction
flushes (`manifold_tail_flush_evicted`).
"""

from __future__ import annotations

import struct

import torch
from sglang.srt.layers.attention.manifold.format import (
    ManifoldPreset,
    dc_subblock_size,
    is_dual_band_active,
    rotate_kv_pair,
    subblock_layout,
    subtract_fast_carrier_post_rope,
)
from sglang.srt.layers.attention.manifold.triton_store import (
    HAVE_TRITON,
    _get_encode_cb_thr,
    _get_unpack_cb_f32_side,
    as_planar_subblocks,
)

TAIL_SUB_BLK = 64
MAX_TAIL_SLOTS = 256
TAIL_CHUNK_SLOTS = 8
TAIL_CHUNK_SHIFT = 3
MAX_TAIL_CHUNKS = MAX_TAIL_SLOTS // TAIL_CHUNK_SLOTS


def compute_bp_tail_layout(
    block_size: int, slot_bytes: int, head_dim: int
) -> tuple[int, int]:
    """Compute `(k_tail, toks_per_blk)` for storing a 64-token exact BF16 tail inside
    `kv_cache` blocks. Each BF16 token (K + V) takes `4 * Hk * D` bytes; one block
    provides `block_size * Hk * slot_bytes` bytes."""
    toks_per_blk = (block_size * slot_bytes) // (4 * head_dim)
    if toks_per_blk <= 0:
        return 0, 0
    k_tail = (TAIL_SUB_BLK + toks_per_blk - 1) // toks_per_blk
    return k_tail, toks_per_blk


def bp_tail_write_slice(
    kv_cache: torch.Tensor,
    tail_blk_ids: list[int],
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    start_off: int,
) -> bool:
    """Copy rotated BF16 `(k_rot, v_rot)` `[n, Hk, D]` into BlockPool tail blocks at
    `[start_off, start_off + n)`."""
    n, Hk, D = k_rot.shape
    if n <= 0 or not tail_blk_ids:
        return False
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    if k_tail <= 0 or len(tail_blk_ids) < k_tail:
        return False
    kv_bf16 = kv_cache.view(torch.bfloat16)
    blk_bf16 = (block_size * Hk * ss) // 2
    kv_blocks = kv_bf16.view(kv_cache.shape[0], blk_bf16)
    tok_bf16 = 2 * Hk * D
    cur = 0
    while cur < n:
        off = start_off + cur
        bi = off // toks_per_blk
        bo = off - bi * toks_per_blk
        if bi >= len(tail_blk_ids):
            break
        phys = int(tail_blk_ids[bi])
        if phys <= 0 or phys >= kv_cache.shape[0]:
            return False
        take = min(n - cur, toks_per_blk - bo)
        dst = kv_blocks[phys, bo * tok_bf16 : (bo + take) * tok_bf16].view(
            take, 2, Hk, D
        )
        dst[:, 0].copy_(k_rot[cur : cur + take].to(torch.bfloat16))
        dst[:, 1].copy_(v_rot[cur : cur + take].to(torch.bfloat16))
        cur += take
    return True


def bp_tail_read_slice(
    kv_cache: torch.Tensor,
    tail_blk_ids: list[int],
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    start_off: int,
    count: int,
) -> bool:
    """Copy `count` rotated BF16 tokens from BlockPool tail blocks `[start_off,
    start_off + count)` into `(k_dst, v_dst)`."""
    if count <= 0 or not tail_blk_ids:
        return False
    Hk, D = k_dst.shape[1], k_dst.shape[2]
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    if k_tail <= 0 or len(tail_blk_ids) < k_tail:
        return False
    kv_bf16 = kv_cache.view(torch.bfloat16)
    blk_bf16 = (block_size * Hk * ss) // 2
    kv_blocks = kv_bf16.view(kv_cache.shape[0], blk_bf16)
    tok_bf16 = 2 * Hk * D
    cur = 0
    while cur < count:
        off = start_off + cur
        bi = off // toks_per_blk
        bo = off - bi * toks_per_blk
        if bi >= len(tail_blk_ids):
            break
        phys = int(tail_blk_ids[bi])
        if phys <= 0 or phys >= kv_cache.shape[0]:
            return False
        take = min(count - cur, toks_per_blk - bo)
        src = kv_blocks[phys, bo * tok_bf16 : (bo + take) * tok_bf16].view(
            take, 2, Hk, D
        )
        k_dst[cur : cur + take].copy_(src[:, 0])
        v_dst[cur : cur + take].copy_(src[:, 1])
        cur += take
    return True


class PagedTailPool:
    """CUDA/XPU-graph-safe on-demand paged 64-token BF16 tail pool.

    Allocates only `init_slots` upfront and grows lazily in 8-slot chunks as
    active concurrency increases. Fixed GPU pointer tables (`k_ptrs`/`v_ptrs`)
    and tag arrays (`owner_blk`/`valid_sub`) keep captured CUDA graphs valid
    without recapture.
    """

    def __init__(
        self,
        max_slots: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str,
        init_slots: int = 8,
    ) -> None:
        self.device = torch.device(device)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.max_chunks = min(
            MAX_TAIL_CHUNKS,
            max(1, (int(max_slots) + TAIL_CHUNK_SLOTS - 1) // TAIL_CHUNK_SLOTS),
        )
        self.max_slots = self.max_chunks * TAIL_CHUNK_SLOTS
        self.k_ptrs = torch.zeros(
            (self.max_chunks,), device=self.device, dtype=torch.uint64
        )
        self.v_ptrs = torch.zeros(
            (self.max_chunks,), device=self.device, dtype=torch.uint64
        )
        self.owner_blk = torch.full(
            (self.max_slots,), -1, device=self.device, dtype=torch.int32
        )
        self.valid_sub = torch.full(
            (self.max_slots,), -1, device=self.device, dtype=torch.int32
        )
        self.k_chunks: list[torch.Tensor] = []
        self.v_chunks: list[torch.Tensor] = []
        self.ensure_slots(min(self.max_slots, max(TAIL_CHUNK_SLOTS, int(init_slots))))

    @property
    def allocated_slots(self) -> int:
        return len(self.k_chunks) * TAIL_CHUNK_SLOTS

    def ensure_slots(self, needed_slots: int) -> int:
        target = min(self.max_slots, int(needed_slots))
        need_chunks = (target + TAIL_CHUNK_SLOTS - 1) // TAIL_CHUNK_SLOTS
        while len(self.k_chunks) < need_chunks:
            try:
                kc = torch.zeros(
                    (TAIL_CHUNK_SLOTS, TAIL_SUB_BLK, self.num_kv_heads, self.head_dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                vc = torch.zeros(
                    (TAIL_CHUNK_SLOTS, TAIL_SUB_BLK, self.num_kv_heads, self.head_dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
            except RuntimeError:
                break
            cid = len(self.k_chunks)
            self.k_chunks.append(kc)
            self.v_chunks.append(vc)
            k_u64 = torch.frombuffer(
                bytearray(struct.pack("<Q", kc.data_ptr())), dtype=torch.uint64
            )
            v_u64 = torch.frombuffer(
                bytearray(struct.pack("<Q", vc.data_ptr())), dtype=torch.uint64
            )
            self.k_ptrs[cid : cid + 1].copy_(k_u64)
            self.v_ptrs[cid : cid + 1].copy_(v_u64)
        return self.allocated_slots

    def slot_views(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        if slot >= self.allocated_slots:
            self.ensure_slots(slot + 1)
        cid = slot >> TAIL_CHUNK_SHIFT
        coff = slot & (TAIL_CHUNK_SLOTS - 1)
        return self.k_chunks[cid][coff], self.v_chunks[cid][coff]


if HAVE_TRITON:
    import triton
    import triton.language as tl
    from sglang.srt.layers.attention.manifold.triton_store import (
        _apply_online_v_coherence_subblock,
        _quant_pack_2d,
    )

    @triton.jit
    def _manifold_tail_append_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        tail_slot_ids_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        num_sink_blks,
        num_sink_slots,
        BLOCK_SIZE: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_SLOT_IDS: tl.constexpr,
        HAS_PAGED_TAIL: tl.constexpr = False,
        HAS_BP_TAIL: tl.constexpr = False,
        TOKS_PER_BLK: tl.constexpr = 1,
        STRIDE_TBT: tl.constexpr = 8,
        HK_CONST: tl.constexpr = 1,
    ):
        """Graph-safe 1-token append into 64-token exact BF16 tail."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + pid_b)
        if seq_len <= 0:
            return
        pos = seq_len - 1
        sub_idx = pos // 64
        off = pos - sub_idx * 64
        blk_idx = pos // BLOCK_SIZE
        cur_phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
        if cur_phys_blk < 0:
            return

        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.load(k_rot_ptr + pid_b * stride_kb + pid_h * stride_kh + offs_d).to(
            tl.bfloat16
        )
        vv = tl.load(v_rot_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_d).to(
            tl.bfloat16
        )

        if HAS_EXACT_SINKS and pos < 4:
            blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
            if (blk0 >= 0) and (blk0 < num_sink_blks):
                s_slot = tl.load(blk_to_sink_ptr + blk0)
                if (s_slot >= 0) and (s_slot < num_sink_slots):
                    sk_off = s_slot * stride_sks + pos * stride_skt + pid_h * stride_skh
                    tl.store(sink_k_ptr + sk_off + offs_d, kv)
                    tl.store(sink_v_ptr + sk_off + offs_d, vv)

        if HAS_BP_TAIL:
            tb_i = off // TOKS_PER_BLK
            tb_off = off - tb_i * TOKS_PER_BLK
            t_phys = tl.load(tail_v_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
            if t_phys <= 0:
                return
            kt = (
                tail_k_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
            )
            vt = kt + HK_CONST * HEAD_DIM
            tl.store(kt + offs_d, kv)
            tl.store(vt + offs_d, vv)
            return

        if HAS_SLOT_IDS:
            t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
            if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                return
            t_slot = t_slot_i32.to(tl.int64)
        else:
            t_slot = (cur_phys_blk % TAIL_SLOTS).to(tl.int64)

        if HAS_PAGED_TAIL:
            tk_slab = tl.load(tail_k_ptr + (t_slot >> 3))
            tv_slab = tl.load(tail_v_ptr + (t_slot >> 3))
            if (tk_slab == 0) or (tv_slab == 0):
                return
            tk_slot_base = (
                tk_slab.to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts
            )
            tv_slot_base = (
                tv_slab.to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts
            )
        else:
            tk_slot_base = tail_k_ptr + t_slot * stride_ts
            tv_slot_base = tail_v_ptr + t_slot * stride_ts
        t_off = off * stride_tt + pid_h * stride_th
        if off == 0:
            tl.store(tk_slot_base + t_off + offs_d, kv)
            tl.store(tv_slot_base + t_off + offs_d, vv)
            if pid_h == 0:
                tl.store(tail_owner_blk_ptr + t_slot, cur_phys_blk)
                tl.store(tail_valid_sub_ptr + t_slot, sub_idx)
        else:
            owner = tl.load(tail_owner_blk_ptr + t_slot)
            vsub = tl.load(tail_valid_sub_ptr + t_slot)
            if owner == cur_phys_blk and vsub == sub_idx:
                tl.store(tk_slot_base + t_off + offs_d, kv)
                tl.store(tv_slot_base + t_off + offs_d, vv)

    @triton.jit
    def _manifold_tail_flush_kernel(
        block_table_ptr,
        seq_lens_ptr,
        tail_slot_ids_ptr,
        tail_k_ptr,
        tail_v_ptr,
        tail_owner_blk_ptr,
        tail_valid_sub_ptr,
        kv_sub_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        cb_v_unpack_ptr,
        stride_btb,
        stride_ts,
        stride_tt,
        stride_th,
        stride_cb,
        stride_cs,
        stride_ch,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TAIL_SLOTS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        V_USE_COHERENCE: tl.constexpr = False,
        HAS_SLOT_IDS: tl.constexpr = True,
        IS_PARTIAL: tl.constexpr = False,
        HAS_PAGED_TAIL: tl.constexpr = False,
    ):
        """Unified asymmetric/symmetric 64-token tail flush kernel (full & partial
        eviction)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        if IS_PARTIAL:
            em_base = block_table_ptr + pid_b * 5
            t_slot_i32 = tl.load(em_base + 0)
            phys_blk = tl.load(em_base + 1)
            sub_in_blk = tl.load(em_base + 2)
            sub_idx = tl.load(em_base + 3)
            valid_len = tl.load(em_base + 4)
            if (
                (valid_len <= 0)
                or (t_slot_i32 < 0)
                or (t_slot_i32 >= TAIL_SLOTS)
                or (phys_blk < 0)
            ):
                return
            t_slot = t_slot_i32.to(tl.int64)
            owner = tl.load(tail_owner_blk_ptr + t_slot)
            vsub = tl.load(tail_valid_sub_ptr + t_slot)
            if owner != phys_blk or vsub != sub_idx:
                return
        else:
            seq_len = tl.load(seq_lens_ptr + pid_b)
            if (seq_len <= 0) or ((seq_len & 63) != 0):
                return
            pos = seq_len - 1
            sub_idx = pos // 64
            blk_idx = pos // BLOCK_SIZE
            sub_in_blk = (pos - blk_idx * BLOCK_SIZE) // 64
            phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx)
            if phys_blk < 0:
                return
            valid_len = 64
            if HAS_SLOT_IDS:
                t_slot_i32 = tl.load(tail_slot_ids_ptr + pid_b)
                if t_slot_i32 < 0 or t_slot_i32 >= TAIL_SLOTS:
                    return
                t_slot = t_slot_i32.to(tl.int64)
            else:
                t_slot = (phys_blk % TAIL_SLOTS).to(tl.int64)
            owner = tl.load(tail_owner_blk_ptr + t_slot)
            vsub = tl.load(tail_valid_sub_ptr + t_slot)
            if owner != phys_blk or vsub != sub_idx:
                return

        if HAS_PAGED_TAIL:
            tk_slab = tl.load(tail_k_ptr + (t_slot >> 3))
            tv_slab = tl.load(tail_v_ptr + (t_slot >> 3))
            if (tk_slab == 0) or (tv_slab == 0):
                return
            tk_base = (
                tk_slab.to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts
            )
            tv_base = (
                tv_slab.to(tl.pointer_type(tl.bfloat16)) + (t_slot & 7) * stride_ts
            )
        else:
            tk_base = tail_k_ptr + t_slot * stride_ts
            tv_base = tail_v_ptr + t_slot * stride_ts

        sub_base = (
            kv_sub_ptr
            + phys_blk.to(tl.int64) * stride_cb
            + sub_in_blk.to(tl.int64) * stride_cs
            + pid_h * stride_ch
        )
        offs_d = tl.arange(0, HEAD_DIM)
        TILE_M: tl.constexpr = 8 if HEAD_DIM >= 256 else 16

        if IS_PARTIAL:
            # Partial sub-block flush: zero DC means so future readers never see NaN
            k_mu_f16 = tl.zeros((HEAD_DIM,), dtype=tl.float16)
            v_mu_f16 = tl.zeros((HEAD_DIM,), dtype=tl.float16)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
            )
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
            )
        else:
            # Full 64-token sub-block: compute outlier-trimmed FP16 rotated DC means
            k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            cnt_sum = 0.0
            kn_sum = 0.0
            if sub_idx > 0:
                for tb in range(0, 64, TILE_M):
                    tt = tb + tl.arange(0, TILE_M)
                    kt = tl.load(
                        tk_base
                        + tt[:, None] * stride_tt
                        + pid_h * stride_th
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn_sum += tl.sum(
                        tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    )
            thr0 = 2.0 * tl.maximum(kn_sum / 64.0, 1e-6)
            w0_sum = 0.0
            kn0_sum = 0.0
            if sub_idx > 0:
                for tb in range(0, 64, TILE_M):
                    tt = tb + tl.arange(0, TILE_M)
                    kt = tl.load(
                        tk_base
                        + tt[:, None] * stride_tt
                        + pid_h * stride_th
                        + offs_d[None, :]
                    ).to(tl.float32)
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m0 = kn <= thr0
                    w0_sum += tl.sum(m0.to(tl.float32))
                    kn0_sum += tl.sum(tl.where(m0, kn, 0.0))
            thr1 = 3.0 * tl.maximum(kn0_sum / tl.maximum(w0_sum, 1.0), 1e-6)
            for tb in range(0, 64, TILE_M):
                tt = tb + tl.arange(0, TILE_M)
                kt = tl.load(
                    tk_base
                    + tt[:, None] * stride_tt
                    + pid_h * stride_th
                    + offs_d[None, :]
                ).to(tl.float32)
                vt = tl.load(
                    tv_base
                    + tt[:, None] * stride_tt
                    + pid_h * stride_th
                    + offs_d[None, :]
                ).to(tl.float32)
                if sub_idx == 0:
                    m = tt >= 4
                else:
                    kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                    m = kn <= thr1
                cnt_sum += tl.sum(m.to(tl.float32))
                k_sum += tl.sum(tl.where(m[:, None], kt, 0.0), axis=0)
                v_sum += tl.sum(tl.where(m[:, None], vt, 0.0), axis=0)
            cnt = tl.maximum(cnt_sum, 1.0)
            km = k_sum / cnt
            vm = v_sum / cnt
            k_mu_f16 = tl.where(
                km == km, tl.maximum(tl.minimum(km, 65504.0), -65504.0), 0.0
            ).to(tl.float16)
            v_mu_f16 = tl.where(
                vm == vm, tl.maximum(tl.minimum(vm, 65504.0), -65504.0), 0.0
            ).to(tl.float16)
            tl.store(
                (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
            )
            tl.store(
                (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
            )

        TILE_T: tl.constexpr = 4 if HEAD_DIM >= 512 else (8 if HEAD_DIM >= 256 else 16)
        for tb in range(0, 64, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = offs_t.to(tl.int64)
            if IS_PARTIAL:
                vm = offs_t < valid_len
                _quant_pack_2d(
                    tk_base,
                    tok_idx,
                    stride_tt,
                    pid_h,
                    stride_th,
                    k_mu_f16,
                    sub_base,
                    offs_t,
                    cb_k_ptr,
                    thr_k_ptr,
                    K_OFF,
                    KSC_OFF,
                    TILE_T,
                    HEAD_DIM,
                    K_BITS,
                    USE_PROJ_EXACT,
                    IS_S4D=IS_S4D_K,
                    HAS_VALID_MASK=True,
                    valid_mask=vm,
                )
                _quant_pack_2d(
                    tv_base,
                    tok_idx,
                    stride_tt,
                    pid_h,
                    stride_th,
                    v_mu_f16,
                    sub_base,
                    offs_t,
                    cb_v_ptr,
                    thr_v_ptr,
                    V_OFF,
                    VSC_OFF,
                    TILE_T,
                    HEAD_DIM,
                    V_BITS,
                    V_USE_PROJ_EXACT,
                    IS_S4D=IS_S4D_V,
                    HAS_VALID_MASK=True,
                    valid_mask=vm,
                )
            else:
                _quant_pack_2d(
                    tk_base,
                    tok_idx,
                    stride_tt,
                    pid_h,
                    stride_th,
                    k_mu_f16,
                    sub_base,
                    offs_t,
                    cb_k_ptr,
                    thr_k_ptr,
                    K_OFF,
                    KSC_OFF,
                    TILE_T,
                    HEAD_DIM,
                    K_BITS,
                    USE_PROJ_EXACT,
                    IS_S4D=IS_S4D_K,
                )
                _quant_pack_2d(
                    tv_base,
                    tok_idx,
                    stride_tt,
                    pid_h,
                    stride_th,
                    v_mu_f16,
                    sub_base,
                    offs_t,
                    cb_v_ptr,
                    thr_v_ptr,
                    V_OFF,
                    VSC_OFF,
                    TILE_T,
                    HEAD_DIM,
                    V_BITS,
                    V_USE_PROJ_EXACT,
                    IS_S4D=IS_S4D_V,
                )

        if (not IS_PARTIAL) and V_USE_COHERENCE:
            _apply_online_v_coherence_subblock(
                tv_base,
                0,
                stride_tt,
                stride_th,
                pid_h,
                sub_base,
                v_mu_f16,
                cb_v_unpack_ptr,
                V_OFF,
                VSC_OFF,
                64,
                HEAD_DIM,
                V_BITS,
                IS_S4D_V,
            )


def manifold_tail_update_and_flush(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    preset: ManifoldPreset,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_slot_ids: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
) -> None:
    """Graph-safe decode step update: append rotated BF16 (K, V) to the 64-token tail
    and atomically DC-flush complete 64-token sub-blocks into `kv_cache`."""
    B, Hk, D = key.shape
    block_size = kv_cache.shape[1]
    ss = kv_cache.shape[3]
    has_bp_tail = tail_blk_table is not None
    if has_bp_tail:
        k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
        has_paged_tail = False
        tail_slots = 1
        if k_tail <= 0 or toks_per_blk <= 0:
            return
    else:
        if (
            tail_k is None
            or tail_v is None
            or tail_owner_blk is None
            or tail_valid_sub is None
        ):
            return
        toks_per_blk = 1
        has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
        tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        B == 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or tail_slots <= 0
    ):
        return
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if not (HAVE_TRITON and on_gpu and (D & (D - 1)) == 0):
        return

    key_eff = (
        subtract_fast_carrier_post_rope(key, positions, dual_band_carrier).to(key.dtype)  # type: ignore[arg-type]
        if (is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    k_rot, v_rot = rotate_kv_pair(
        key_eff, value, R_k, R_v, torch.float32, absorbed_rv=absorbed_rv
    )
    bt = block_table.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    has_slot_ids = (not has_bp_tail) and (tail_slot_ids is not None)
    ts_ptr = (
        tail_slot_ids.to(torch.int32).contiguous()
        if (not has_bp_tail and tail_slot_ids is not None)
        else sl
    )

    has_exact_sinks = (
        blk_to_sink is not None and sink_k is not None and sink_v is not None
    )
    b2s_ptr = blk_to_sink if blk_to_sink is not None and has_exact_sinks else sl
    sk_ptr = sink_k if sink_k is not None and has_exact_sinks else k_rot
    sv_ptr = sink_v if sink_v is not None and has_exact_sinks else v_rot
    if tail_blk_table is not None:
        tk_arg = kv_cache.view(torch.bfloat16)
        tv_arg = tail_blk_table.to(torch.int32).contiguous()
        tob_arg = sl
        tvs_arg = sl
        t_stride_s = (block_size * Hk * ss) // 2
        t_stride_t = 2 * Hk * D
        t_stride_h = D
        stride_tbt = tv_arg.stride(0)
    else:
        assert (
            tail_k is not None
            and tail_v is not None
            and tail_owner_blk is not None
            and tail_valid_sub is not None
        )
        tk_arg = tail_k
        tv_arg = tail_v
        tob_arg = tail_owner_blk
        tvs_arg = tail_valid_sub
        t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
        t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
        t_stride_h = D if has_paged_tail else tail_k.stride(2)
        stride_tbt = 8

    _manifold_tail_append_kernel[(B, Hk)](
        k_rot,
        v_rot,
        bt,
        sl,
        ts_ptr,
        b2s_ptr,
        sk_ptr,
        sv_ptr,
        tk_arg,
        tv_arg,
        tob_arg,
        tvs_arg,
        k_rot.stride(0),
        k_rot.stride(1),
        v_rot.stride(0),
        v_rot.stride(1),
        bt.stride(0),
        sk_ptr.stride(0) if has_exact_sinks else 0,
        sk_ptr.stride(1) if has_exact_sinks else 0,
        sk_ptr.stride(2) if has_exact_sinks else 0,
        t_stride_s,
        t_stride_t,
        t_stride_h,
        blk_to_sink.shape[0] if (has_exact_sinks and blk_to_sink is not None) else 0,
        sink_k.shape[0] if (has_exact_sinks and sink_k is not None) else 0,
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        HAS_EXACT_SINKS=has_exact_sinks,
        HAS_SLOT_IDS=has_slot_ids,
        HAS_PAGED_TAIL=has_paged_tail,
        HAS_BP_TAIL=has_bp_tail,
        TOKS_PER_BLK=toks_per_blk,
        STRIDE_TBT=stride_tbt,
        HK_CONST=Hk,
    )

    if has_bp_tail:
        return

    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
    cb_v_unp = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)

    _manifold_tail_flush_kernel[(B, Hk)](
        bt,
        sl,
        ts_ptr,
        tk_arg,
        tv_arg,
        tob_arg,
        tvs_arg,
        kv_sub4d,
        cb_k,
        thr_k,
        cb_v,
        thr_v,
        cb_v_unp,
        bt.stride(0),
        t_stride_s,
        t_stride_t,
        t_stride_h,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=layout["k_mu"][0],
        VMU_OFF=layout["v_mu"][0],
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        V_USE_COHERENCE=preset.v_use_coherence,
        HAS_SLOT_IDS=has_slot_ids,
        IS_PARTIAL=False,
        HAS_PAGED_TAIL=has_paged_tail,
        num_warps=4,
    )


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_owner_blk: torch.Tensor | None,
    tail_valid_sub: torch.Tensor | None,
    preset: ManifoldPreset,
    tail_slot_id: int | None = None,
    head_dim: int | None = None,
    tail_blk_row: torch.Tensor | None = None,
) -> None:
    """Flush a single completed 64-token tail sub-block (continuation prefill)."""
    del tail_blk_row
    block_size, Hk = kv_cache.shape[1], kv_cache.shape[2]
    if (
        tail_k is None
        or tail_v is None
        or tail_owner_blk is None
        or tail_valid_sub is None
    ):
        return
    has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
    D = int(head_dim) if head_dim is not None else tail_k.shape[3]
    tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        completed_seq_len <= 0
        or (completed_seq_len & 63) != 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (D & (D - 1)) != 0
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, kv_cache.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    cb_v_unp = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    bt = block_table_row.unsqueeze(0).to(torch.int32).contiguous()
    sl = torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32)
    has_slot_ids = tail_slot_id is not None
    ts_ptr = (
        torch.tensor([int(tail_slot_id)], device=kv_cache.device, dtype=torch.int32)
        if tail_slot_id is not None
        else sl
    )
    t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
    t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
    t_stride_h = D if has_paged_tail else tail_k.stride(2)
    _manifold_tail_flush_kernel[(1, Hk)](
        bt,
        sl,
        ts_ptr,
        tail_k,
        tail_v,
        tail_owner_blk,
        tail_valid_sub,
        kv_sub4d,
        cb_k,
        thr_k,
        cb_v,
        thr_v,
        cb_v_unp,
        bt.stride(0),
        t_stride_s,
        t_stride_t,
        t_stride_h,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=layout["k_mu"][0],
        VMU_OFF=layout["v_mu"][0],
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        V_USE_COHERENCE=preset.v_use_coherence,
        HAS_SLOT_IDS=has_slot_ids,
        IS_PARTIAL=False,
        HAS_PAGED_TAIL=has_paged_tail,
        num_warps=4,
    )


def manifold_tail_flush_evicted(
    kv_cache: torch.Tensor,
    evict_meta: torch.Tensor,
    tail_k: torch.Tensor,
    tail_v: torch.Tensor,
    tail_owner_blk: torch.Tensor,
    tail_valid_sub: torch.Tensor,
    preset: ManifoldPreset,
    head_dim: int | None = None,
) -> None:
    """Graph-safe partial-block flush on request completion, preemption, or slot
    eviction.

    Each row of `evict_meta` encodes `(slot, phys_blk, sub_in_blk, sub_idx,
    valid_len)`. Rows with `valid_len <= 0` exit immediately on the first
    instruction (~2 us overhead), keeping CUDA-graph capture (`in_capture=True`)
    100% safe and deterministic.
    """
    M = evict_meta.shape[0]
    block_size, Hk = kv_cache.shape[1], kv_cache.shape[2]
    has_paged_tail = tail_k.ndim == 1 and tail_k.dtype == torch.uint64
    D = int(head_dim) if head_dim is not None else tail_k.shape[3]
    tail_slots = tail_owner_blk.shape[0] if has_paged_tail else tail_k.shape[0]
    if (
        M <= 0
        or block_size < TAIL_SUB_BLK
        or dc_subblock_size(block_size) != TAIL_SUB_BLK
        or not HAVE_TRITON
        or not (kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False))
        or (D & (D - 1)) != 0
        or tail_slots <= 0
    ):
        return
    kv_sub4d = as_planar_subblocks(kv_cache, TAIL_SUB_BLK)
    layout = subblock_layout(D, preset, sub_blk=TAIL_SUB_BLK)
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, kv_cache.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    cb_v_unp = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    em = evict_meta.to(torch.int32).contiguous()
    t_stride_s = (64 * Hk * D) if has_paged_tail else tail_k.stride(0)
    t_stride_t = (Hk * D) if has_paged_tail else tail_k.stride(1)
    t_stride_h = D if has_paged_tail else tail_k.stride(2)
    _manifold_tail_flush_kernel[(M, Hk)](
        em,
        em,
        em,
        tail_k,
        tail_v,
        tail_owner_blk,
        tail_valid_sub,
        kv_sub4d,
        cb_k,
        thr_k,
        cb_v,
        thr_v,
        cb_v_unp,
        5,
        t_stride_s,
        t_stride_t,
        t_stride_h,
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        K_OFF=layout["k_codes"][0],
        V_OFF=layout["v_codes"][0],
        KSC_OFF=layout["k_sc"][0],
        VSC_OFF=layout["v_sc"][0],
        KMU_OFF=layout["k_mu"][0],
        VMU_OFF=layout["v_mu"][0],
        BLOCK_SIZE=block_size,
        TAIL_SLOTS=tail_slots,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        USE_PROJ_EXACT=preset.use_proj_exact,
        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        V_USE_COHERENCE=False,
        HAS_SLOT_IDS=True,
        IS_PARTIAL=True,
        HAS_PAGED_TAIL=has_paged_tail,
        num_warps=4,
    )
