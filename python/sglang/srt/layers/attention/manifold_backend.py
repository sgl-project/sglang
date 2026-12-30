# SPDX-License-Identifier: Apache-2.0
"""ManifoldKV 2–5 bit paged attention backend for SGLang."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.manifold.format import (
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    attach_manifold_qk_norm_weights,
    build_rht_matrix,
    compute_postrope_cs_precond,
    dc_subblock_size,
    get_manifold_preset,
)
from sglang.srt.layers.attention.manifold.tail_ring import (
    MAX_TAIL_SLOTS as _MAX_TAIL_SLOTS,
)
from sglang.srt.layers.attention.manifold.tail_ring import (
    TAIL_SUB_BLK as _TAIL_SUB_BLK,
)
from sglang.srt.layers.attention.manifold.tail_ring import (
    PagedTailPool,
    manifold_tail_flush_evicted,
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
)
from sglang.srt.layers.attention.manifold.triton_decode import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
)
from sglang.srt.layers.attention.manifold.triton_decode import (
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from sglang.srt.layers.attention.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.manifold_kv_pool import MHATokenToKVPoolManifold
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_MAX_EVICT_FLUSH = 16
_SCRATCH_KV: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_FA2_CAP_CACHE: dict[int, bool] = {}


def _supports_fa2(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(
        torch.ops.aten, "_scaled_dot_product_flash_attention"
    ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _FA2_CAP_CACHE.get(idx)
    if cap is None:
        major, _ = torch.cuda.get_device_capability(idx)
        cap = major >= 8
        _FA2_CAP_CACHE[idx] = cap
    return cap


def _get_scratch_kv(
    device: torch.device, kv_len: int, num_kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), num_kv_heads, head_dim)
    pair = _SCRATCH_KV.get(key)
    if pair is None or pair[0].shape[0] < kv_len:
        alloc_len = ((max(kv_len, 8192) + 8191) // 8192) * 8192
        k_buf = torch.empty(
            (alloc_len, num_kv_heads, head_dim), device=device, dtype=torch.bfloat16
        )
        v_buf = torch.empty(
            (alloc_len, num_kv_heads, head_dim), device=device, dtype=torch.bfloat16
        )
        pair = (k_buf, v_buf)
        _SCRATCH_KV[key] = pair
    return pair[0][:kv_len], pair[1][:kv_len]


class _TailSlotAllocator:
    """Collision-free slot allocator for the 64-token exact BF16 recent-token tail."""

    def __init__(self, num_slots: int) -> None:
        self.num_slots = max(1, int(num_slots))
        self.blk_to_slot: dict[int, int] = {}
        self.slot_to_blk: list[int] = [-1] * self.num_slots
        self.free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        self._evict_cursor: int = 0
        self.blk_state: dict[int, tuple[int, int, int, int]] = {}

    def lookup(self, phys_blk: int) -> int:
        return self.blk_to_slot.get(int(phys_blk), -1)

    def acquire(self, phys_blk: int, protected: set[int]) -> int:
        pb = int(phys_blk)
        existing = self.blk_to_slot.get(pb)
        if existing is not None:
            return existing
        if self.free_slots:
            slot = self.free_slots.pop()
        else:
            slot = -1
            # Prefer evicting an unprotected slot that is already flushed (not in
            # blk_state) before falling back to any unprotected slot.
            for prefer_clean in (True, False):
                for _ in range(self.num_slots):
                    cand = self._evict_cursor
                    self._evict_cursor = (self._evict_cursor + 1) % self.num_slots
                    owner = self.slot_to_blk[cand]
                    if owner not in protected and (
                        not prefer_clean or owner not in self.blk_state
                    ):
                        if owner >= 0:
                            self.blk_to_slot.pop(owner, None)
                            self.blk_state.pop(owner, None)
                        slot = cand
                        break
                if slot >= 0:
                    break
            if slot < 0:
                return -1
        self.blk_to_slot[pb] = slot
        self.slot_to_blk[slot] = pb
        return slot

    def release(self, phys_blk: int) -> None:
        pb = int(phys_blk)
        slot = self.blk_to_slot.pop(pb, None)
        self.blk_state.pop(pb, None)
        if slot is not None:
            self.slot_to_blk[slot] = -1
            self.free_slots.append(slot)

    def assign_and_collect_evicts(
        self,
        cur_phys_blks: list[int],
        cur_sub_in_blks: list[int],
        cur_sub_idxs: list[int],
        cur_valid_lens: list[int],
        overwritten_blks: set[int] | None = None,
        extra_protected: set[int] | None = None,
        max_evicts: int = _MAX_EVICT_FLUSH,
    ) -> tuple[list[int], list[tuple[int, int, int, int, int]]]:
        protected: set[int] = {pb for pb in cur_phys_blks if pb >= 0}
        if extra_protected:
            protected.update(pb for pb in extra_protected if pb >= 0)
        reused = overwritten_blks or set()

        evicts: list[tuple[int, int, int, int, int]] = []
        stale_blks: list[int] = []
        for pb, (sl, sub_in_blk, sub_idx, vlen) in self.blk_state.items():
            if pb in reused and pb not in protected:
                stale_blks.append(pb)
            elif pb not in protected:
                if 0 < vlen < 64 and len(evicts) < max_evicts:
                    evicts.append((sl, pb, sub_in_blk, sub_idx, vlen))
                    stale_blks.append(pb)
                elif vlen == 0:
                    stale_blks.append(pb)
        for pb in stale_blks:
            self.blk_state.pop(pb, None)
            if pb in reused and pb not in protected:
                self.release(pb)

        out: list[int] = []
        for pb, sib, sidx, vlen in zip(
            cur_phys_blks, cur_sub_in_blks, cur_sub_idxs, cur_valid_lens
        ):
            if pb < 0:
                out.append(-1)
                continue
            slot = self.acquire(pb, protected)
            out.append(slot)
            if slot >= 0:
                self.blk_state[pb] = (slot, sib, sidx, vlen)
        return out, evicts


@dataclass
class ManifoldForwardMetadata:
    """Per-step attention metadata for ManifoldAttnBackend."""

    block_table: torch.Tensor  # (B, max_pages) int32
    seq_lens: torch.Tensor  # (B,) int32
    max_seq_len: int
    tail_slot_ids: torch.Tensor | None = None  # (B,) int32
    evict_meta: torch.Tensor | None = None  # (_MAX_EVICT_FLUSH, 5) int32
    has_pending_evicts: bool = False
    in_capture: bool = False
    is_decode: bool = False
    block_table_cpu: torch.Tensor | None = None
    tail_slot_ids_cpu: list[int] | None = None
    extend_seq_lens_cpu: list[int] | None = None
    extend_prefix_lens_cpu: list[int] | None = None
    extend_contig_sub_ids: torch.Tensor | None = None


class ManifoldAttnBackend(AttentionBackend):
    """Training-free 2–5 bit ManifoldKV attention backend for SGLang."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        self.device = torch.device(model_runner.device)
        self.data_type = model_runner.dtype
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.kv_cache_dtype_str = model_runner.kv_cache_dtype_str
        if self.kv_cache_dtype_str not in MANIFOLD_PRESETS:
            raise ValueError(
                f"ManifoldAttnBackend requires kv_cache_dtype in "
                f"{list(MANIFOLD_PRESETS)}, got {self.kv_cache_dtype_str!r}."
            )
        self.page_size = int(model_runner.page_size)
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.max_context_len = int(model_runner.model_config.context_len)
        self.max_pages = (
            self.max_context_len + self.page_size - 1
        ) // self.page_size + 1

        max_bs = max(1, int(self.req_to_token_pool.size))
        self._tail_slots = min(max_bs + 4, _MAX_TAIL_SLOTS)
        self._tail_alloc = _TailSlotAllocator(self._tail_slots)
        self._block_table_buf = torch.zeros(
            (max_bs + 16, self.max_pages), dtype=torch.int32, device=self.device
        )
        self._seq_lens_buf = torch.zeros(
            (max_bs + 16,), dtype=torch.int32, device=self.device
        )
        self._tail_slot_ids_buf = torch.zeros(
            (max_bs + 16,), dtype=torch.int32, device=self.device
        )
        self._evict_meta_buf = torch.zeros(
            (_MAX_EVICT_FLUSH, 5), dtype=torch.int32, device=self.device
        )
        self._evict_meta_cpu = torch.zeros((_MAX_EVICT_FLUSH, 5), dtype=torch.int32)
        self._layer_tail_pools: list[PagedTailPool] = []
        self._layers: list[Any] = []
        self._cg_max_bs: int = 0
        self.forward_metadata: ManifoldForwardMetadata | None = None

        # Attach 0-byte post-RoPE Cauchy-Schwarz QK-norm weights & hybrid flags
        model = getattr(model_runner, "model", None)
        if model is not None:
            n_qk = attach_manifold_qk_norm_weights(model)
            if n_qk > 0:
                logger.info(
                    "ManifoldKV attached 0-byte post-RoPE Cauchy-Schwarz "
                    "preconditioning to %d QK-norm attention layers.",
                    n_qk,
                )

    def _get_kv_buffer(self, layer_id: int) -> torch.Tensor:
        pool = self.token_to_kv_pool
        if isinstance(pool, MHATokenToKVPoolManifold):
            return pool.get_manifold_buffer(layer_id)
        if hasattr(pool, "get_manifold_buffer"):
            return pool.get_manifold_buffer(layer_id)
        raise TypeError(
            f"ManifoldAttnBackend requires MHATokenToKVPoolManifold, "
            f"got {type(pool).__name__}."
        )

    def _ensure_layer_state(self, layer: Any, device: torch.device) -> None:
        if getattr(layer, "_mkv_initialized", False):
            return
        D = int(layer.qk_head_dim)
        Hk = int(layer.tp_k_head_num)
        is_hybrid = bool(getattr(layer, "_mkv_is_hybrid", False))
        layer._mkv_preset = get_manifold_preset(
            self.kv_cache_dtype_str, is_hybrid=is_hybrid
        )
        R = build_rht_matrix(D, device)
        layer._mkv_R = R
        low_dtype = (
            self.data_type
            if self.data_type in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        qk_norm = getattr(layer, "_mkv_qk_norm", None)
        if qk_norm is not None:
            is_neox = bool(getattr(layer, "_mkv_qk_norm_neox", True))
            if len(qk_norm) >= 4:
                kw, qw, rotary_dim, is_neox = qk_norm[:4]
            else:
                kw, qw, rotary_dim = qk_norm
            d_q, d_k_inv = compute_postrope_cs_precond(
                kw.to(device), qw.to(device), rotary_dim, is_neox_style=bool(is_neox)
            )
            layer._mkv_R_k = (d_k_inv.unsqueeze(1) * R).contiguous()
            layer._mkv_R_q = (d_q.unsqueeze(1) * R).contiguous()
        else:
            layer._mkv_R_k = R
            layer._mkv_R_q = R
        layer._mkv_R_low = R.to(low_dtype).contiguous()
        layer._mkv_R_T_low = R.T.to(low_dtype).contiguous()
        layer._mkv_R_k_low = layer._mkv_R_k.to(low_dtype).contiguous()
        layer._mkv_R_q_low = layer._mkv_R_q.to(low_dtype).contiguous()

        # Exact BF16 sink table (positions 0..3) when no learned sink logit is present
        sinks = getattr(layer, "sinks", None)
        if sinks is None:
            n_sink = max(16, min(1024, self._tail_slots))
            layer._mkv_sink_slots = n_sink
            layer._mkv_sink_k = torch.zeros(
                (n_sink, NUM_EXACT_SINKS, Hk, D), device=device, dtype=torch.bfloat16
            )
            layer._mkv_sink_v = torch.zeros(
                (n_sink, NUM_EXACT_SINKS, Hk, D), device=device, dtype=torch.bfloat16
            )
            layer._mkv_sink_owner = [-1] * n_sink
            layer._mkv_sink_cursor = 0
            layer._mkv_blk_to_sink = None
            layer._mkv_blk_to_sink_cpu = {}
            self._ensure_sink_map(
                layer, self._get_kv_buffer(layer.layer_id).shape[0], device
            )
        else:
            layer._mkv_sink_slots = 0
            layer._mkv_sink_k = None
            layer._mkv_sink_v = None
            layer._mkv_blk_to_sink = None
            layer._mkv_blk_to_sink_cpu = {}

        # On-demand slab-backed 64-token exact BF16 recent-token tail pool
        if self.page_size >= _TAIL_SUB_BLK:
            init_tail = min(self._tail_slots, max(16, self._cg_max_bs + 4))
            pool = PagedTailPool(
                max_slots=self._tail_slots,
                num_kv_heads=Hk,
                head_dim=D,
                device=device,
                init_slots=init_tail,
            )
            layer._mkv_tail_pool = pool
            self._layer_tail_pools.append(pool)
            layer._mkv_tail_k = pool.k_ptrs
            layer._mkv_tail_v = pool.v_ptrs
            layer._mkv_tail_owner_blk = pool.owner_blk
            layer._mkv_tail_valid_sub = pool.valid_sub
        else:
            layer._mkv_tail_pool = None
            layer._mkv_tail_k = None
            layer._mkv_tail_v = None
            layer._mkv_tail_owner_blk = None
            layer._mkv_tail_valid_sub = None
        self._layers.append(layer)
        layer._mkv_initialized = True

    def _ensure_sink_map(
        self, layer: Any, num_pages: int, device: torch.device
    ) -> None:
        if getattr(layer, "sinks", None) is not None:
            return
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        if b2s is None or b2s.shape[0] < num_pages:
            new_b2s = torch.full((num_pages,), -1, device=device, dtype=torch.int32)
            if b2s is not None:
                new_b2s[: b2s.shape[0]].copy_(b2s)
            layer._mkv_blk_to_sink = new_b2s

    def _save_exact_sinks(
        self,
        layer: Any,
        phys_blk0: int,
        k_sinks: torch.Tensor,
        v_sinks: torch.Tensor,
        num_pages: int,
        already_rotated: bool = False,
        sink_start: int = 0,
    ) -> None:
        if (
            getattr(layer, "sinks", None) is not None
            or k_sinks.shape[0] == 0
            or phys_blk0 < 0
            or phys_blk0 >= num_pages
            or sink_start < 0
            or sink_start >= NUM_EXACT_SINKS
        ):
            return
        self._ensure_sink_map(layer, num_pages, k_sinks.device)
        b2s = layer._mkv_blk_to_sink
        if b2s is None or phys_blk0 >= b2s.shape[0]:
            return
        b2s_cpu: dict[int, int] = layer._mkv_blk_to_sink_cpu
        s_slot = b2s_cpu.get(phys_blk0, -1)
        if s_slot < 0:
            if sink_start > 0:
                return
            n_sink = int(layer._mkv_sink_slots)
            s_slot = layer._mkv_sink_cursor
            layer._mkv_sink_cursor = (s_slot + 1) % n_sink
            old_blk = layer._mkv_sink_owner[s_slot]
            if 0 <= old_blk < b2s.shape[0]:
                b2s[old_blk] = -1
                b2s_cpu.pop(old_blk, None)
            layer._mkv_sink_owner[s_slot] = phys_blk0
            b2s[phys_blk0] = s_slot
            b2s_cpu[phys_blk0] = s_slot
        ns = min(NUM_EXACT_SINKS - sink_start, k_sinks.shape[0])
        if sink_start == 0 and ns < NUM_EXACT_SINKS:
            layer._mkv_sink_k[s_slot, ns:].zero_()
            layer._mkv_sink_v[s_slot, ns:].zero_()
        if already_rotated:
            layer._mkv_sink_k[s_slot, sink_start : sink_start + ns].copy_(
                k_sinks[:ns].to(torch.bfloat16)
            )
            layer._mkv_sink_v[s_slot, sink_start : sink_start + ns].copy_(
                v_sinks[:ns].to(torch.bfloat16)
            )
        else:
            k_rot = torch.matmul(k_sinks[:ns].float(), layer._mkv_R_k).to(
                torch.bfloat16
            )
            v_rot = torch.matmul(v_sinks[:ns].float(), layer._mkv_R).to(torch.bfloat16)
            layer._mkv_sink_k[s_slot, sink_start : sink_start + ns].copy_(k_rot)
            layer._mkv_sink_v[s_slot, sink_start : sink_start + ns].copy_(v_rot)

    def _reseed_decode_tail_slot(
        self,
        phys_blk: int,
        slot: int,
        sub_idx: int,
        sub_in_blk: int,
        off: int,
    ) -> None:
        """Repopulate a freshly assigned mid-subblock tail slot from kv_cache.

        Prevents silent token drops in ``_manifold_tail_append_kernel`` when a
        decode request resumes mid-subblock (``off > 0``) after its previous tail
        slot was evicted during a prefill burst or preemption.
        """
        if phys_blk < 0 or slot < 0 or off <= 0 or off >= _TAIL_SUB_BLK:
            return
        if not self._layers:
            return
        bt_row = torch.tensor([phys_blk], device=self.device, dtype=torch.int32)
        kv_len_local = sub_in_blk * _TAIL_SUB_BLK + off
        t0 = sub_in_blk * _TAIL_SUB_BLK
        for layer in self._layers:
            pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)
            if pool is None or slot >= pool.max_slots:
                continue
            pool.ensure_slots(slot + 1)
            if slot >= pool.allocated_slots:
                continue
            kv_cache = self._get_kv_buffer(layer.layer_id)
            if phys_blk >= kv_cache.shape[0]:
                continue
            D = int(layer.qk_head_dim)
            Hk = int(layer.tp_k_head_num)
            preset = layer._mkv_preset
            sinks = getattr(layer, "sinks", None)
            use_exact_sinks = sub_idx == 0 and sinks is None
            sink_k = layer._mkv_sink_k if use_exact_sinks else None
            sink_v = layer._mkv_sink_v if use_exact_sinks else None
            blk_to_sink = layer._mkv_blk_to_sink if use_exact_sinks else None
            k_tmp, v_tmp = _get_scratch_kv(self.device, kv_len_local, Hk, D)
            on_gpu = kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False)
            if (
                _HAVE_MANIFOLD_TRITON
                and on_gpu
                and (D & (D - 1)) == 0
                and preset.k_bits == preset.v_bits
                and (self.page_size % 16 == 0)
            ):
                s_slot = (
                    layer._mkv_blk_to_sink_cpu.get(phys_blk, -1)
                    if use_exact_sinks
                    else -1
                )
                manifold_unpack_paged_to_bf16(
                    kv_cache=kv_cache,
                    block_table_row=bt_row,
                    kv_len=kv_len_local,
                    head_dim=D,
                    preset=preset,
                    k_out=k_tmp,
                    v_out=v_tmp,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    sink_slot=s_slot,
                )
            else:
                ks_p, vs_p = manifold_dequant_kv(
                    kv_cache,
                    bt_row.unsqueeze(0),
                    torch.tensor([kv_len_local], device=self.device, dtype=torch.int32),
                    D,
                    layer._mkv_R,
                    preset,
                    out_dtype=torch.bfloat16,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    rotated_space=True,
                )
                k_tmp.copy_(ks_p[0])
                v_tmp.copy_(vs_p[0])
            tk_slot, tv_slot = pool.slot_views(slot)
            tk_slot[:off].copy_(k_tmp[t0:kv_len_local])
            tv_slot[:off].copy_(v_tmp[t0:kv_len_local])
            layer._mkv_tail_owner_blk[slot] = phys_blk
            layer._mkv_tail_valid_sub[slot] = sub_idx

    def _build_page_table(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
    ) -> torch.Tensor:
        bs = req_pool_indices.shape[0]
        n_pages = max(1, (max_seq_len + self.page_size - 1) // self.page_size)
        req_to_token = self.req_to_token_pool.req_to_token
        max_cols = min(n_pages * self.page_size, req_to_token.shape[1])
        tok_starts = req_to_token[req_pool_indices, : max_cols : self.page_size]
        pages = torch.div(tok_starts, self.page_size, rounding_mode="floor").to(
            torch.int32
        )
        if pages.shape[1] < n_pages:
            padded = self._block_table_buf[:bs, :n_pages]
            padded.zero_()
            padded[:, : pages.shape[1]].copy_(pages)
            return padded
        self._block_table_buf[:bs, :n_pages].copy_(pages)
        return self._block_table_buf[:bs, :n_pages]

    @property
    def requires_eager_metadata(self) -> bool:
        return True

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._cg_max_bs = max(self._cg_max_bs, int(max_bs))
        if max_bs > self._block_table_buf.shape[0]:
            self._block_table_buf = torch.zeros(
                (max_bs + 16, self.max_pages), dtype=torch.int32, device=self.device
            )
            self._seq_lens_buf = torch.zeros(
                (max_bs + 16,), dtype=torch.int32, device=self.device
            )
            self._tail_slot_ids_buf = torch.zeros(
                (max_bs + 16,), dtype=torch.int32, device=self.device
            )
        pool_cap = (
            min(p.max_slots for p in self._layer_tail_pools)
            if self._layer_tail_pools
            else _MAX_TAIL_SLOTS
        )
        desired_slots = min(max_bs + 4, _MAX_TAIL_SLOTS, pool_cap)
        if desired_slots > self._tail_slots:
            self._tail_slots = desired_slots
            self._tail_alloc = _TailSlotAllocator(self._tail_slots)
        self._block_table_buf[:max_bs].zero_()
        ar = torch.arange(max_bs, dtype=torch.int32, device=self.device)
        self._tail_slot_ids_buf[:max_bs].copy_(
            torch.where(ar < self._tail_slots, ar, torch.full_like(ar, -1))
        )
        self._evict_meta_buf.fill_(-1)
        needed = min(self._tail_slots, max_bs + 4)
        for pool in self._layer_tail_pools:
            pool.ensure_slots(needed)

    def on_after_cuda_graph_warmup(self) -> None:
        self._tail_alloc = _TailSlotAllocator(self._tail_slots)
        self._evict_meta_buf.fill_(-1)
        for pool in self._layer_tail_pools:
            pool.owner_blk.fill_(-1)
            pool.valid_sub.fill_(-1)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        bs = forward_batch.batch_size
        if not in_capture and bs > self._block_table_buf.shape[0]:
            self._block_table_buf = torch.zeros(
                (bs + 16, self.max_pages), dtype=torch.int32, device=self.device
            )
            self._seq_lens_buf = torch.zeros(
                (bs + 16,), dtype=torch.int32, device=self.device
            )
            self._tail_slot_ids_buf = torch.zeros(
                (bs + 16,), dtype=torch.int32, device=self.device
            )
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        is_decode = forward_batch.forward_mode.is_decode_or_idle()
        if in_capture:
            self._seq_lens_buf[:bs].copy_(seq_lens)
            seq_lens_view = self._seq_lens_buf[:bs]
            max_seq_len = self.max_context_len
            self._block_table_buf[:bs, : self.max_pages].zero_()
            block_table = self._block_table_buf[:bs, : self.max_pages]
            ar = torch.arange(bs, dtype=torch.int32, device=self.device)
            self._tail_slot_ids_buf[:bs].copy_(
                torch.where(ar < self._tail_slots, ar, torch.full_like(ar, -1))
            )
            tail_slot_ids = self._tail_slot_ids_buf[:bs]
            self._evict_meta_buf.fill_(-1)
            for pool in self._layer_tail_pools:
                pool.ensure_slots(min(self._tail_slots, bs + 4))
            self.forward_metadata = ManifoldForwardMetadata(
                block_table=block_table,
                seq_lens=seq_lens_view,
                max_seq_len=max_seq_len,
                tail_slot_ids=tail_slot_ids,
                evict_meta=self._evict_meta_buf,
                has_pending_evicts=False,
                in_capture=True,
                is_decode=is_decode,
            )
            return

        # Zero out CUDA-graph padded rows and IDLE replays so they never alias
        # req_pool_indices[0] and overwrite request 0's exact sinks or tail ring.
        num_padding = int(getattr(forward_batch, "num_padding", 0) or 0)
        actual_mode = getattr(
            forward_batch, "actual_forward_mode", forward_batch.forward_mode
        )
        raw_bs = 0 if actual_mode.is_idle() else max(0, min(bs, bs - num_padding))
        if raw_bs > 0:
            self._seq_lens_buf[:raw_bs].copy_(seq_lens[:raw_bs])
        if raw_bs < bs:
            self._seq_lens_buf[raw_bs:bs].zero_()
        seq_lens_view = self._seq_lens_buf[:bs]

        seq_lens_cpu = (seq_lens[:raw_bs].tolist() if raw_bs > 0 else []) + [0] * (
            bs - raw_bs
        )
        max_seq_len = max(seq_lens_cpu) if seq_lens_cpu else 1
        max_seq_len = max(1, max_seq_len)
        if raw_bs > 0:
            block_table_real = self._build_page_table(
                forward_batch.req_pool_indices[:raw_bs],
                self._seq_lens_buf[:raw_bs],
                max_seq_len,
            )
            n_pages = block_table_real.shape[1]
            if raw_bs < bs:
                self._block_table_buf[raw_bs:bs, :n_pages].zero_()
            block_table = self._block_table_buf[:bs, :n_pages]
        else:
            self._block_table_buf[:bs, :1].zero_()
            block_table = self._block_table_buf[:bs, :1]

        extend_seq_lens_cpu: list[int] | None = None
        extend_prefix_lens_cpu: list[int] | None = None
        extend_contig_sub_ids: torch.Tensor | None = None
        if not is_decode:
            if getattr(forward_batch, "extend_seq_lens", None) is not None:
                extend_seq_lens_cpu = forward_batch.extend_seq_lens.tolist()
            if getattr(forward_batch, "extend_prefix_lens", None) is not None:
                extend_prefix_lens_cpu = forward_batch.extend_prefix_lens.tolist()

        tail_slot_ids: torch.Tensor | None = None
        tail_slot_ids_cpu: list[int] | None = None
        bt_cpu: torch.Tensor | None = None
        has_pending_evicts = False
        if (self.page_size >= _TAIL_SUB_BLK or not is_decode) and bs > 0:
            bt_cpu = block_table.cpu()
        if self.page_size >= _TAIL_SUB_BLK and bs > 0:
            assert bt_cpu is not None
            cur_blks: list[int] = []
            cur_sibs: list[int] = []
            cur_sidxs: list[int] = []
            cur_vlens: list[int] = []
            for i, sl in enumerate(seq_lens_cpu):
                if sl <= 0:
                    cur_blks.append(-1)
                    cur_sibs.append(0)
                    cur_sidxs.append(0)
                    cur_vlens.append(0)
                else:
                    pos_last = sl - 1
                    blk_idx = pos_last // self.page_size
                    pb = int(bt_cpu[i, blk_idx].item())
                    cur_blks.append(pb)
                    cur_sibs.append((pos_last % self.page_size) // 64)
                    cur_sidxs.append(pos_last // 64)
                    cur_vlens.append(sl & 63)

            prefix_tail_blks: set[int] = set()
            if (
                not is_decode
                and extend_prefix_lens_cpu is not None
                and extend_seq_lens_cpu is not None
            ):
                for r, (pl, ql) in enumerate(
                    zip(extend_prefix_lens_cpu, extend_seq_lens_cpu)
                ):
                    if ql > 0 and pl > 0 and (pl & 63) != 0 and r < bt_cpu.shape[0]:
                        c_col = (pl - 1) // self.page_size
                        if c_col < bt_cpu.shape[1]:
                            c_pb = int(bt_cpu[r, c_col].item())
                            if c_pb >= 0:
                                prefix_tail_blks.add(c_pb)

            overwritten: set[int] = set()
            if not is_decode and forward_batch.out_cache_loc is not None:
                oc = forward_batch.out_cache_loc
                if oc.numel() > 0:
                    overwritten = set(
                        torch.div(oc, self.page_size, rounding_mode="floor")
                        .unique()
                        .tolist()
                    )
                    if prefix_tail_blks:
                        overwritten.difference_update(prefix_tail_blks)

            had_live_tail = (
                {
                    pb
                    for pb in cur_blks
                    if pb >= 0 and pb in self._tail_alloc.blk_to_slot
                }
                if is_decode
                else set()
            )
            slot_ids_list, evicts = self._tail_alloc.assign_and_collect_evicts(
                cur_blks,
                cur_sibs,
                cur_sidxs,
                cur_vlens,
                overwritten_blks=overwritten,
                extra_protected=prefix_tail_blks,
            )
            tail_slot_ids_cpu = slot_ids_list
            self._tail_slot_ids_buf[:bs].copy_(
                torch.tensor(slot_ids_list, dtype=torch.int32), non_blocking=False
            )
            tail_slot_ids = self._tail_slot_ids_buf[:bs]

            self._evict_meta_cpu.fill_(-1)
            needed_slots = max((s + 1 for s in slot_ids_list), default=0)
            if evicts:
                for row_i, row in enumerate(evicts[:_MAX_EVICT_FLUSH]):
                    needed_slots = max(needed_slots, int(row[0]) + 1)
                    for col_j, val in enumerate(row):
                        self._evict_meta_cpu[row_i, col_j] = val
                has_pending_evicts = True
            if needed_slots > 0:
                for layer_pool in self._layer_tail_pools:
                    layer_pool.ensure_slots(needed_slots)
            self._evict_meta_buf.copy_(self._evict_meta_cpu, non_blocking=False)

            if is_decode:
                reseed_items: list[tuple[int, int, int, int, int]] = []
                for i in range(raw_bs):
                    sl = seq_lens_cpu[i]
                    pb = cur_blks[i]
                    slot = slot_ids_list[i]
                    if sl > 0 and pb >= 0 and slot >= 0 and pb not in had_live_tail:
                        off = (sl - 1) & 63
                        if off > 0:
                            reseed_items.append(
                                (pb, slot, cur_sidxs[i], cur_sibs[i], off)
                            )
                if reseed_items:
                    # Flush any pending partial evictions before overwriting tail
                    # slots during reseed so an evicted owner's tokens are never lost.
                    if has_pending_evicts:
                        for layer in self._layers:
                            if getattr(layer, "_mkv_tail_k", None) is not None:
                                manifold_tail_flush_evicted(
                                    kv_cache=self._get_kv_buffer(layer.layer_id),
                                    evict_meta=self._evict_meta_buf,
                                    tail_k=layer._mkv_tail_k,
                                    tail_v=layer._mkv_tail_v,
                                    tail_owner_blk=layer._mkv_tail_owner_blk,
                                    tail_valid_sub=layer._mkv_tail_valid_sub,
                                    preset=layer._mkv_preset,
                                    head_dim=int(layer.qk_head_dim),
                                )
                        self._evict_meta_buf.fill_(-1)
                        has_pending_evicts = False
                    for pb, slot, sidx, sib, off in reseed_items:
                        self._reseed_decode_tail_slot(pb, slot, sidx, sib, off)

        if not is_decode:
            oc = forward_batch.out_cache_loc
            sub_blk = dc_subblock_size(self.page_size)
            if (
                oc is not None
                and sub_blk > 0
                and (sub_blk & (sub_blk - 1)) == 0
                and oc.numel() >= sub_blk
            ):
                n_tok = int(oc.numel())
                m_fast = n_tok // sub_blk
                n_full = m_fast * sub_blk
                sm_2d = oc[:n_full].to(torch.int64).view(m_fast, sub_blk)
                first = sm_2d[:, 0]
                ar = torch.arange(sub_blk, device=oc.device, dtype=torch.int64)
                if bool(
                    (
                        (first >= 0)
                        & ((first % sub_blk) == 0)
                        & ((sm_2d - first.unsqueeze(1)) == ar.unsqueeze(0)).all(dim=1)
                    ).all()
                ):
                    extend_contig_sub_ids = (first // sub_blk).contiguous()

        self.forward_metadata = ManifoldForwardMetadata(
            block_table=block_table,
            seq_lens=seq_lens_view,
            max_seq_len=max_seq_len,
            tail_slot_ids=tail_slot_ids,
            evict_meta=self._evict_meta_buf,
            has_pending_evicts=has_pending_evicts,
            is_decode=is_decode,
            block_table_cpu=bt_cpu,
            tail_slot_ids_cpu=tail_slot_ids_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_contig_sub_ids=extend_contig_sub_ids,
        )

    def _update_extend_tail(
        self,
        layer: Any,
        k_3d: torch.Tensor,
        v_3d: torch.Tensor,
        kv_cache: torch.Tensor,
        meta: ManifoldForwardMetadata,
        extend_prefix_lens: list[int],
        extend_seq_lens: list[int],
        k_rot_all: torch.Tensor | None = None,
        v_rot_all: torch.Tensor | None = None,
        prefix_tail_seeds: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)
        if pool is None or self.page_size < _TAIL_SUB_BLK:
            return
        pool.ensure_slots(self._tail_slots)
        R = layer._mkv_R
        R_k = layer._mkv_R_k
        n_tail = pool.max_slots
        bt_cpu = meta.block_table_cpu
        ts_cpu = meta.tail_slot_ids_cpu
        offset = 0
        for r, (prefix_len, q_len) in enumerate(
            zip(extend_prefix_lens, extend_seq_lens)
        ):
            s, e = offset, offset + q_len
            offset = e
            if q_len <= 0:
                continue
            kv_len = prefix_len + q_len
            flushed_prefix_blk = -1
            if prefix_len > 0 and (prefix_len & 63) != 0:
                c_sub = (prefix_len - 1) // 64
                c_rem = prefix_len & 63
                c_col = (prefix_len - 1) // self.page_size
                c_phys_blk = int(
                    (
                        bt_cpu[r, c_col]
                        if bt_cpu is not None
                        else meta.block_table[r, c_col]
                    ).item()
                )
                c_slot = self._tail_alloc.lookup(c_phys_blk)
                if (
                    0 <= c_slot < n_tail
                    and c_slot < pool.allocated_slots
                    and int(layer._mkv_tail_owner_blk[c_slot].item()) == c_phys_blk
                    and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                ):
                    need = 64 - c_rem
                    take = min(need, q_len)
                    if k_rot_all is not None and v_rot_all is not None:
                        k_add = k_rot_all[s : s + take].to(torch.bfloat16)
                        v_add = v_rot_all[s : s + take].to(torch.bfloat16)
                    else:
                        k_add = torch.matmul(k_3d[s : s + take].float(), R_k).to(
                            torch.bfloat16
                        )
                        v_add = torch.matmul(v_3d[s : s + take].float(), R).to(
                            torch.bfloat16
                        )
                    tk_slot, tv_slot = pool.slot_views(c_slot)
                    tk_slot[c_rem : c_rem + take].copy_(k_add)
                    tv_slot[c_rem : c_rem + take].copy_(v_add)
                    if take == need:
                        manifold_tail_flush_subblock(
                            kv_cache=kv_cache,
                            block_table_row=meta.block_table[r],
                            completed_seq_len=(c_sub + 1) * 64,
                            tail_k=layer._mkv_tail_k,
                            tail_v=layer._mkv_tail_v,
                            tail_owner_blk=layer._mkv_tail_owner_blk,
                            tail_valid_sub=layer._mkv_tail_valid_sub,
                            preset=layer._mkv_preset,
                            tail_slot_id=c_slot,
                            head_dim=int(layer.qk_head_dim),
                        )
                        flushed_prefix_blk = c_phys_blk
                    else:
                        continue

            rem = kv_len & 63
            t_phys_blk = -1
            if rem > 0:
                t_sub = (kv_len - 1) // 64
                t_col = (kv_len - 1) // self.page_size
                t_phys_blk = int(
                    (
                        bt_cpu[r, t_col]
                        if bt_cpu is not None
                        else meta.block_table[r, t_col]
                    ).item()
                )
                if ts_cpu is not None:
                    t_slot = ts_cpu[r]
                elif meta.tail_slot_ids is not None:
                    t_slot = int(meta.tail_slot_ids[r].item())
                else:
                    t_slot = self._tail_alloc.lookup(t_phys_blk)
                if 0 <= t_slot < n_tail and t_slot < pool.allocated_slots:
                    if q_len >= rem:
                        if k_rot_all is not None and v_rot_all is not None:
                            k_tail = k_rot_all[e - rem : e].to(torch.bfloat16)
                            v_tail = v_rot_all[e - rem : e].to(torch.bfloat16)
                        else:
                            k_tail = torch.matmul(k_3d[e - rem : e].float(), R_k).to(
                                torch.bfloat16
                            )
                            v_tail = torch.matmul(v_3d[e - rem : e].float(), R).to(
                                torch.bfloat16
                            )
                        tk_slot, tv_slot = pool.slot_views(t_slot)
                        tk_slot[:rem].copy_(k_tail)
                        tv_slot[:rem].copy_(v_tail)
                        layer._mkv_tail_owner_blk[t_slot] = t_phys_blk
                        layer._mkv_tail_valid_sub[t_slot] = t_sub
                    elif prefix_tail_seeds is not None and r in prefix_tail_seeds:
                        # Continuation / radix-cache hit whose prior partial tail
                        # slot was evicted: seed [0:c_rem] from unpacked prefix and
                        # [c_rem:rem] from current chunk so decode never drops tokens.
                        k_seed, v_seed = prefix_tail_seeds[r]
                        c_rem = int(k_seed.shape[0])
                        if c_rem + q_len == rem:
                            if k_rot_all is not None and v_rot_all is not None:
                                k_cur = k_rot_all[s:e].to(torch.bfloat16)
                                v_cur = v_rot_all[s:e].to(torch.bfloat16)
                            else:
                                k_cur = torch.matmul(k_3d[s:e].float(), R_k).to(
                                    torch.bfloat16
                                )
                                v_cur = torch.matmul(v_3d[s:e].float(), R).to(
                                    torch.bfloat16
                                )
                            tk_slot, tv_slot = pool.slot_views(t_slot)
                            tk_slot[:c_rem].copy_(k_seed)
                            tv_slot[:c_rem].copy_(v_seed)
                            tk_slot[c_rem:rem].copy_(k_cur)
                            tv_slot[c_rem:rem].copy_(v_cur)
                            layer._mkv_tail_owner_blk[t_slot] = t_phys_blk
                            layer._mkv_tail_valid_sub[t_slot] = t_sub
            if flushed_prefix_blk >= 0 and flushed_prefix_blk != t_phys_blk:
                self._tail_alloc.blk_state.pop(flushed_prefix_blk, None)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        self._ensure_layer_state(layer, q.device)
        meta = self.forward_metadata
        assert meta is not None, "init_forward_metadata must be called first"

        Hq = int(layer.tp_q_head_num)
        Hk = int(layer.tp_k_head_num)
        D = int(layer.qk_head_dim)
        q_3d = q.view(-1, Hq, D)
        k_3d = k.view(-1, Hk, D)
        v_3d = v.view(-1, Hk, D)
        kv_cache = self._get_kv_buffer(layer.layer_id)
        preset = layer._mkv_preset
        R = layer._mkv_R
        R_k = layer._mkv_R_k
        R_q = layer._mkv_R_q
        use_lowp = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
        R_q_low = layer._mkv_R_q_low if use_lowp else R_q
        R_T_low = layer._mkv_R_T_low if use_lowp else R.T.contiguous()
        sinks = getattr(layer, "sinks", None)
        sw = (
            int(layer.sliding_window_size)
            if layer.sliding_window_size is not None and layer.sliding_window_size > 0
            else None
        )

        # Flush any evicted partial tails before storing new prefill tokens
        if (
            meta.has_pending_evicts
            and meta.evict_meta is not None
            and layer._mkv_tail_k is not None
            and self.page_size >= _TAIL_SUB_BLK
        ):
            manifold_tail_flush_evicted(
                kv_cache=kv_cache,
                evict_meta=meta.evict_meta,
                tail_k=layer._mkv_tail_k,
                tail_v=layer._mkv_tail_v,
                tail_owner_blk=layer._mkv_tail_owner_blk,
                tail_valid_sub=layer._mkv_tail_valid_sub,
                preset=preset,
                head_dim=D,
            )

        extend_seq_lens = (
            meta.extend_seq_lens_cpu
            if meta.extend_seq_lens_cpu is not None
            else forward_batch.extend_seq_lens.tolist()
        )
        extend_prefix_lens = (
            meta.extend_prefix_lens_cpu
            if meta.extend_prefix_lens_cpu is not None
            else forward_batch.extend_prefix_lens.tolist()
        )
        bt_cpu = meta.block_table_cpu

        k_rot_cur: torch.Tensor | None = None
        v_rot_cur: torch.Tensor | None = None
        if save_kv_cache and forward_batch.out_cache_loc is not None:
            rot_pair = manifold_store(
                key=k_3d,
                value=v_3d,
                kv_cache=kv_cache,
                slot_mapping=forward_batch.out_cache_loc,
                R_mat=R,
                preset=preset,
                R_k_mat=R_k,
                contig_sub_ids=meta.extend_contig_sub_ids,
                return_rotated=True,
            )
            if rot_pair is not None:
                k_rot_cur, v_rot_cur = rot_pair

        num_pages = kv_cache.shape[0]

        # Save exact BF16 sinks (positions 0..3) for requests covering positions < 4
        if save_kv_cache and sinks is None:
            offset = 0
            for r, (prefix_len, q_len) in enumerate(
                zip(extend_prefix_lens, extend_seq_lens)
            ):
                if q_len > 0 and prefix_len < NUM_EXACT_SINKS:
                    ns = min(NUM_EXACT_SINKS - prefix_len, q_len)
                    blk0 = int(
                        (
                            bt_cpu[r, 0]
                            if bt_cpu is not None
                            else meta.block_table[r, 0]
                        ).item()
                    )
                    if k_rot_cur is not None and v_rot_cur is not None:
                        self._save_exact_sinks(
                            layer,
                            blk0,
                            k_rot_cur[offset : offset + ns],
                            v_rot_cur[offset : offset + ns],
                            num_pages,
                            already_rotated=True,
                            sink_start=prefix_len,
                        )
                    else:
                        self._save_exact_sinks(
                            layer,
                            blk0,
                            k_3d[offset : offset + ns],
                            v_3d[offset : offset + ns],
                            num_pages,
                            sink_start=prefix_len,
                        )
                offset += q_len

        out = torch.empty_like(q_3d)
        on_gpu = q.is_cuda or getattr(q, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and preset.k_bits == preset.v_bits
            and (self.page_size % 16 == 0)
        )
        causal = (
            not layer.is_cross_attention
            and layer.attn_type != AttentionType.ENCODER_ONLY
        )
        sink_k = layer._mkv_sink_k
        sink_v = layer._mkv_sink_v
        blk_to_sink = layer._mkv_blk_to_sink
        b2s_cpu: dict[int, int] = layer._mkv_blk_to_sink_cpu
        can_fa2_split = (
            _supports_fa2(q.device)
            and causal
            and sw is None
            and q.dtype in (torch.bfloat16, torch.float16)
            and D <= 256
            and (D % 8 == 0)
        )
        sdpa_dtype = (
            q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        )
        prefix_tail_seeds: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        offset = 0
        for r, (prefix_len, q_len) in enumerate(
            zip(extend_prefix_lens, extend_seq_lens)
        ):
            s, e = offset, offset + q_len
            offset = e
            if q_len <= 0:
                continue
            kv_len = prefix_len + q_len
            if prefix_len == 0 and sinks is None and sw is None:
                out_r = (
                    F.scaled_dot_product_attention(
                        q_3d[s:e].transpose(0, 1).unsqueeze(0),
                        k_3d[s:e].transpose(0, 1).unsqueeze(0),
                        v_3d[s:e].transpose(0, 1).unsqueeze(0),
                        is_causal=causal,
                        scale=layer.scaling,
                        enable_gqa=(Hk < Hq),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(q.dtype)
                )
            elif (
                can_triton
                and causal
                and save_kv_cache
                and q_len <= 16
                and prefix_len > 0
                and (prefix_len & 63) == 0
            ):
                out_r = manifold_paged_verify_attention(
                    query=q_3d[s:e],
                    kv_cache=kv_cache,
                    block_table_row=meta.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=preset,
                    scale=layer.scaling,
                    sliding_window=sw,
                    sinks=sinks,
                    seq_len_tensor=meta.seq_lens[r : r + 1],
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                )
            else:
                # Continuation prefill: unpack cached prefix in rotated BF16 space,
                # overlay exact BF16 tail + current chunk, run FA2, unrotate once.
                k_rot, v_rot = _get_scratch_kv(q.device, kv_len, Hk, D)
                if prefix_len > 0:
                    blk0 = int(
                        (
                            bt_cpu[r, 0]
                            if bt_cpu is not None
                            else meta.block_table[r, 0]
                        ).item()
                    )
                    s_slot = b2s_cpu.get(blk0, -1) if blk_to_sink is not None else -1
                    if can_triton:
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=meta.block_table[r],
                            kv_len=prefix_len,
                            head_dim=D,
                            preset=preset,
                            k_out=k_rot[:prefix_len],
                            v_out=v_rot[:prefix_len],
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            sink_slot=s_slot,
                        )
                    else:
                        ks_p, vs_p = manifold_dequant_kv(
                            kv_cache,
                            meta.block_table[r : r + 1],
                            torch.tensor(
                                [prefix_len], device=q.device, dtype=torch.int32
                            ),
                            D,
                            R,
                            preset,
                            out_dtype=torch.bfloat16,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                        k_rot[:prefix_len].copy_(ks_p[0])
                        v_rot[:prefix_len].copy_(vs_p[0])

                    pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)
                    if (
                        pool is not None
                        and self.page_size >= _TAIL_SUB_BLK
                        and (prefix_len & 63) != 0
                    ):
                        c_sub = (prefix_len - 1) // 64
                        c_rem = prefix_len & 63
                        c_col = (prefix_len - 1) // self.page_size
                        c_phys_blk = int(
                            (
                                bt_cpu[r, c_col]
                                if bt_cpu is not None
                                else meta.block_table[r, c_col]
                            ).item()
                        )
                        c_slot = self._tail_alloc.lookup(c_phys_blk)
                        t_start = c_sub * 64
                        if (
                            0 <= c_slot < pool.max_slots
                            and c_slot < pool.allocated_slots
                            and int(layer._mkv_tail_owner_blk[c_slot].item())
                            == c_phys_blk
                            and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                        ):
                            has_valid_sink = (
                                c_sub == 0
                                and sinks is None
                                and sink_k is not None
                                and 0 <= s_slot < sink_k.shape[0]
                            )
                            c0 = 4 if has_valid_sink else 0
                            if c_rem > c0:
                                tk_slot, tv_slot = pool.slot_views(c_slot)
                                k_rot[t_start + c0 : prefix_len].copy_(
                                    tk_slot[c0:c_rem]
                                )
                                v_rot[t_start + c0 : prefix_len].copy_(
                                    tv_slot[c0:c_rem]
                                )
                        elif save_kv_cache and (kv_len & 63) > 0 and q_len < (kv_len & 63):
                            prefix_tail_seeds[r] = (
                                k_rot[t_start:prefix_len].clone(),
                                v_rot[t_start:prefix_len].clone(),
                            )

                if use_lowp:
                    q_rot = torch.matmul(q_3d[s:e], R_q_low)
                else:
                    q_rot = torch.matmul(q_3d[s:e].float(), R_q).to(sdpa_dtype)

                if k_rot_cur is not None and v_rot_cur is not None:
                    k_loc = k_rot_cur[s:e]
                    v_loc = v_rot_cur[s:e]
                elif use_lowp:
                    k_loc = torch.matmul(k_3d[s:e], layer._mkv_R_k_low)
                    v_loc = torch.matmul(v_3d[s:e], layer._mkv_R_low)
                else:
                    k_loc = torch.matmul(k_3d[s:e].float(), R_k).to(sdpa_dtype)
                    v_loc = torch.matmul(v_3d[s:e].float(), R).to(sdpa_dtype)

                if can_fa2_split and prefix_len > 0:
                    # 2-stage FA2 (non-causal prefix + causal local) + online-softmax
                    # merge avoids explicit (q_len, kv_len) mask fallback.
                    q_b = q_rot.transpose(0, 1).unsqueeze(0)
                    kp_b = (
                        k_rot[:prefix_len].to(q_rot.dtype).transpose(0, 1).unsqueeze(0)
                    )
                    vp_b = (
                        v_rot[:prefix_len].to(q_rot.dtype).transpose(0, 1).unsqueeze(0)
                    )
                    kl_b = k_loc.to(q_rot.dtype).transpose(0, 1).unsqueeze(0)
                    vl_b = v_loc.to(q_rot.dtype).transpose(0, 1).unsqueeze(0)
                    o_pre, lse_pre = torch.ops.aten._scaled_dot_product_flash_attention(
                        q_b, kp_b, vp_b, 0.0, False, scale=layer.scaling
                    )[:2]
                    o_loc, lse_loc = torch.ops.aten._scaled_dot_product_flash_attention(
                        q_b, kl_b, vl_b, 0.0, True, scale=layer.scaling
                    )[:2]
                    if sinks is not None:
                        s_lse = sinks.to(device=q.device, dtype=torch.float32).view(
                            1, Hq, 1
                        )
                        m_all = torch.maximum(torch.maximum(lse_pre, lse_loc), s_lse)
                        e_pre = torch.exp(lse_pre - m_all)
                        e_loc = torch.exp(lse_loc - m_all)
                        e_snk = torch.exp(s_lse - m_all)
                        inv_z = 1.0 / (e_pre + e_loc + e_snk).clamp_min(1e-30)
                        out_rot = (
                            (
                                o_pre.float() * (e_pre * inv_z).unsqueeze(-1)
                                + o_loc.float() * (e_loc * inv_z).unsqueeze(-1)
                            )
                            .to(q_rot.dtype)
                            .squeeze(0)
                            .transpose(0, 1)
                        )
                    else:
                        w_pre = torch.sigmoid(lse_pre - lse_loc).unsqueeze(-1)
                        out_rot = (
                            (o_pre * w_pre + o_loc * (1.0 - w_pre))
                            .to(q_rot.dtype)
                            .squeeze(0)
                            .transpose(0, 1)
                        )
                else:
                    k_rot[prefix_len:kv_len].copy_(k_loc.to(torch.bfloat16))
                    v_rot[prefix_len:kv_len].copy_(v_loc.to(torch.bfloat16))
                    q_pos = torch.arange(prefix_len, kv_len, device=q.device).unsqueeze(
                        1
                    )
                    k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
                    attn_mask = (
                        k_pos <= q_pos
                        if causal
                        else torch.ones(
                            (q_len, kv_len), device=q.device, dtype=torch.bool
                        )
                    )
                    if sw is not None:
                        attn_mask = attn_mask & (k_pos >= q_pos - sw + 1)
                    if sinks is not None:
                        qf = q_rot.float().transpose(0, 1)  # (Hq, q_len, D)
                        kf = (
                            k_rot[:kv_len]
                            .float()
                            .transpose(0, 1)
                            .repeat_interleave(Hq // Hk, dim=0)
                        )
                        vf = (
                            v_rot[:kv_len]
                            .float()
                            .transpose(0, 1)
                            .repeat_interleave(Hq // Hk, dim=0)
                        )
                        scores = torch.bmm(qf, kf.transpose(1, 2)) * layer.scaling
                        scores = scores.masked_fill(~attn_mask.unsqueeze(0), -float("inf"))
                        sink_col = (
                            sinks.to(device=q.device, dtype=torch.float32)
                            .view(Hq, 1, 1)
                            .expand(Hq, q_len, 1)
                        )
                        probs = F.softmax(
                            torch.cat([scores, sink_col], dim=-1), dim=-1
                        )[..., :kv_len]
                        out_rot = torch.bmm(probs, vf).transpose(0, 1).to(sdpa_dtype)
                    else:
                        out_rot = (
                            F.scaled_dot_product_attention(
                                q_rot.to(sdpa_dtype).transpose(0, 1).unsqueeze(0),
                                k_rot[:kv_len]
                                .to(sdpa_dtype)
                                .transpose(0, 1)
                                .unsqueeze(0),
                                v_rot[:kv_len]
                                .to(sdpa_dtype)
                                .transpose(0, 1)
                                .unsqueeze(0),
                                attn_mask=attn_mask.unsqueeze(0).unsqueeze(0),
                                scale=layer.scaling,
                                enable_gqa=(Hk < Hq),
                            )
                            .squeeze(0)
                            .transpose(0, 1)
                        )
                if use_lowp:
                    out_r = torch.matmul(out_rot.to(R_T_low.dtype), R_T_low).to(q.dtype)
                else:
                    out_r = torch.matmul(out_rot.float(), R.T.contiguous()).to(q.dtype)
            out[s:e] = out_r

        if save_kv_cache:
            self._update_extend_tail(
                layer,
                k_3d,
                v_3d,
                kv_cache,
                meta,
                extend_prefix_lens,
                extend_seq_lens,
                k_rot_all=k_rot_cur,
                v_rot_all=v_rot_cur,
                prefix_tail_seeds=prefix_tail_seeds,
            )
        return out.reshape(q.shape)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        self._ensure_layer_state(layer, q.device)
        meta = self.forward_metadata
        assert meta is not None, "init_forward_metadata must be called first"

        Hq = int(layer.tp_q_head_num)
        Hk = int(layer.tp_k_head_num)
        D = int(layer.qk_head_dim)
        q_3d = q.reshape(-1, Hq, D)
        k_3d = k.reshape(-1, Hk, D)
        v_3d = v.reshape(-1, Hk, D)
        kv_cache = self._get_kv_buffer(layer.layer_id)
        preset = layer._mkv_preset
        R = layer._mkv_R
        R_k = layer._mkv_R_k
        R_q = layer._mkv_R_q
        sinks = getattr(layer, "sinks", None)
        sw = (
            int(layer.sliding_window_size)
            if layer.sliding_window_size is not None and layer.sliding_window_size > 0
            else None
        )

        pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)
        if pool is not None and not meta.in_capture:
            pool.ensure_slots(self._tail_slots)

        has_tail = (
            layer._mkv_tail_k is not None
            and layer._mkv_tail_v is not None
            and layer._mkv_tail_owner_blk is not None
            and layer._mkv_tail_valid_sub is not None
            and self.page_size >= _TAIL_SUB_BLK
        )

        if (
            has_tail
            and meta.evict_meta is not None
            and (meta.has_pending_evicts or meta.in_capture)
        ):
            manifold_tail_flush_evicted(
                kv_cache=kv_cache,
                evict_meta=meta.evict_meta,
                tail_k=layer._mkv_tail_k,
                tail_v=layer._mkv_tail_v,
                tail_owner_blk=layer._mkv_tail_owner_blk,
                tail_valid_sub=layer._mkv_tail_valid_sub,
                preset=preset,
                head_dim=D,
            )

        if save_kv_cache:
            if has_tail:
                manifold_tail_update_and_flush(
                    key=k_3d,
                    value=v_3d,
                    kv_cache=kv_cache,
                    block_table=meta.block_table,
                    seq_lens=meta.seq_lens,
                    tail_k=layer._mkv_tail_k,
                    tail_v=layer._mkv_tail_v,
                    tail_owner_blk=layer._mkv_tail_owner_blk,
                    tail_valid_sub=layer._mkv_tail_valid_sub,
                    R_v=R,
                    R_k=R_k,
                    preset=preset,
                    blk_to_sink=layer._mkv_blk_to_sink,
                    sink_k=layer._mkv_sink_k,
                    sink_v=layer._mkv_sink_v,
                    tail_slot_ids=meta.tail_slot_ids,
                )
            elif forward_batch.out_cache_loc is not None:
                manifold_store(
                    key=k_3d,
                    value=v_3d,
                    kv_cache=kv_cache,
                    slot_mapping=forward_batch.out_cache_loc.to(torch.int64),
                    R_mat=R,
                    preset=preset,
                    R_k_mat=R_k,
                )

        out = manifold_paged_decode_attention(
            query=q_3d,
            kv_cache=kv_cache,
            block_table=meta.block_table,
            seq_lens=meta.seq_lens,
            R_mat=R,
            preset=preset,
            scale=layer.scaling,
            sliding_window=sw,
            sinks=sinks,
            max_seq_len=meta.max_seq_len,
            R_q_mat=R_q,
            exact_sink_k=layer._mkv_sink_k,
            exact_sink_v=layer._mkv_sink_v,
            blk_to_sink=layer._mkv_blk_to_sink,
            exact_tail_k=layer._mkv_tail_k if has_tail else None,
            exact_tail_v=layer._mkv_tail_v if has_tail else None,
            tail_owner_blk=layer._mkv_tail_owner_blk if has_tail else None,
            tail_valid_sub=layer._mkv_tail_valid_sub if has_tail else None,
            tail_slot_ids=meta.tail_slot_ids if has_tail else None,
        )
        return out.reshape(q.shape)
