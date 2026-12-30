# SPDX-License-Identifier: Apache-2.0
"""ManifoldKV v4/v5 2–5 bit paged attention backend for SGLang."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.manifold.format import (
    ANCHOR_MACRO_PERIOD,
    ANCHOR_PAGE_SIZE,
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    ManifoldNestedDemotionController,
    NoPEHighGainPolicy,
    _is_graph_capturing,
    attach_manifold_dual_band_carriers,
    attach_manifold_qk_norm_weights,
    build_rht_matrix,
    cast_r,
    cast_r_t,
    compute_postrope_cs_precond,
    dc_subblock_size,
    detect_nope_high_gain_sensitivity,
    estimate_fast_carrier_from_bias,
    estimate_fast_carrier_from_block0,
    get_auto_demote_config,
    get_manifold_preset,
    is_absorbed_rv_enabled,
    is_anchor_page_16_enabled,
    is_auto_demote_enabled,
    is_dual_band_active,
    is_dual_band_dc_enabled,
    is_scratch_prefill_enabled,
    prewarm_dual_band_carrier,
    prewarm_manifold_device_caches,
    resolve_dequant_slab_bytes,
    resolve_dequant_slab_tokens,
    resolve_local_tail_enabled,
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
    manifold_paged_compressed_prefill_attention,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from sglang.srt.layers.attention.manifold.triton_store import (
    manifold_anchor_page_store_batch,
    manifold_anchor_page_store_prefill_batch,
    manifold_dequant_kv,
    manifold_online_softmax_merge,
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
# Single shared flat BF16 scratch slab per canonicalized device (reused across ALL
# layers and ALL `(Hk, D)` shapes). Strictly bounded `<= 16 MiB` default / `<= 32 MiB`
# hard ceiling (NEVER `O(max_context_len)`).
_SCRATCH_KV: dict[str, torch.Tensor] = {}
_FA2_CAP_CACHE: dict[int, bool] = {}


def _scratch_device_key(device: torch.device | str) -> str:
    """Canonicalize `cuda` -> `cuda:<idx>` so all callers share one slab per GPU."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    if (
        dev.type == "xpu"
        and dev.index is None
        and hasattr(torch, "xpu")
        and torch.xpu.is_available()
    ):
        return f"xpu:{torch.xpu.current_device()}"
    return str(dev)


def clear_scratch_kv() -> None:
    """Release all cached shared prefill dequant scratch slab(s)."""
    _SCRATCH_KV.clear()


def scratch_kv_bytes(device: torch.device | str | None = None) -> int:
    """Total BF16 bytes currently allocated across the shared `_SCRATCH_KV` slab(s)."""
    target = torch.device(device) if device is not None else None
    total = 0
    for k_dev, buf in _SCRATCH_KV.items():
        kd = torch.device(k_dev)
        if target is None or (
            kd.type == target.type
            and (target.index is None or kd.index == target.index)
        ):
            total += buf.numel() * buf.element_size()
    return total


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


def reserve_scratch_kv(
    device: torch.device | str,
    num_kv_heads: int,
    head_dim: int,
    *,
    max_num_batched_tokens: int | None = None,
    block_size: int = 64,
    max_context_len: int = 0,
    max_slab_bytes: int | None = None,
) -> int:
    """Pre-allocate (or reuse) the single shared bounded flat BF16 slab on `device`.

    Charged in `DefaultPoolConfigurator._fixed_overhead_bytes` BEFORE KV-pool sizing
    and pre-allocated alongside `MHATokenToKVPoolManifold._create_buffers()` so
    `mem_fraction_static >= 0.95` never OOMs on first chunked prefill. Shared across
    all layers and heterogeneous `(Hk, D)` shapes. Returns reserved token capacity.
    """
    if (
        not is_scratch_prefill_enabled()
        or int(num_kv_heads) <= 0
        or int(head_dim) <= 0
        or int(head_dim) > 256
    ):
        return 0
    dev = torch.device(device)
    slab_cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        max_slab_bytes=max_slab_bytes,
    )
    bs = max(1, int(block_size))
    alloc_len = (
        min(((int(max_context_len) + bs - 1) // bs) * bs, slab_cap)
        if int(max_context_len) > 0
        else slab_cap
    )
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2  # BF16 = 2 B/elem
    need_elems = min(max_elems, 2 * alloc_len * int(num_kv_heads) * int(head_dim))
    if need_elems <= 0:
        return 0
    key = _scratch_device_key(dev)
    buf = _SCRATCH_KV.get(key)
    if buf is None or buf.numel() < need_elems or buf.numel() > max_elems:
        if _is_graph_capturing(dev):
            return slab_cap
        _SCRATCH_KV[key] = torch.empty((need_elems,), device=dev, dtype=torch.bfloat16)
    return alloc_len


def _get_scratch_kv(
    device: torch.device,
    kv_len: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    max_slab_tokens: int | None = None,
    max_slab_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return strictly bounded BF16 `(k_slab, v_slab)` views from the single shared slab.

    NEVER sizes to `max_context_len`: strictly capped to `<= 4096` tokens AND
    `<= 16 MiB` default / `<= 32 MiB` hard ceiling. Callers with `kv_len > cap`
    MUST chunk-and-merge over bounded slabs.
    """
    cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_slab_tokens,
        block_size=1,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        max_slab_bytes=max_slab_bytes,
    )
    if kv_len > cap:
        raise ValueError(
            f"ManifoldKV scratch slab request kv_len={kv_len} exceeds bounded slab "
            f"cap={cap}; chunk-and-merge over bounded slabs <= {cap} tokens and <= 32 MiB."
        )
    dev = torch.device(device)
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2
    side_elems = int(kv_len) * int(num_kv_heads) * int(head_dim)
    need_elems = 2 * side_elems
    if need_elems > max_elems:
        raise ValueError(
            f"ManifoldKV scratch slab request ({need_elems * 2} B) exceeds bounded "
            f"byte cap ({byte_cap} B)."
        )
    key = _scratch_device_key(dev)
    buf = _SCRATCH_KV.get(key)
    if buf is None or buf.numel() < need_elems or buf.numel() > max_elems:
        alloc_len = min(cap, max(kv_len, ((max(kv_len, 256) + 255) // 256) * 256))
        alloc_elems = min(
            max_elems, max(need_elems, 2 * alloc_len * int(num_kv_heads) * int(head_dim))
        )
        buf = torch.empty((alloc_elems,), device=dev, dtype=torch.bfloat16)
        if not _is_graph_capturing(dev):
            _SCRATCH_KV[key] = buf
    k_view = buf[:side_elems].view(kv_len, num_kv_heads, head_dim)
    v_view = buf[side_elems : 2 * side_elems].view(kv_len, num_kv_heads, head_dim)
    return k_view, v_view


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
    """Training-free 2–5 bit ManifoldKV v4/v5 attention backend for SGLang."""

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

        self._use_anchor_page_16 = (self.page_size == ANCHOR_PAGE_SIZE) or (
            is_anchor_page_16_enabled() and self.page_size % ANCHOR_PAGE_SIZE == 0
        )
        has_spec = getattr(
            getattr(model_runner, "server_args", None), "speculative_algorithm", None
        ) is not None
        self._use_local_tail = (
            (self.page_size >= _TAIL_SUB_BLK)
            and (not self._use_anchor_page_16)
            and resolve_local_tail_enabled(
                self.kv_cache_dtype_str,
                has_spec_decode=has_spec,
                auto_demote=is_auto_demote_enabled(),
            )
        )

        max_bs = max(1, int(self.req_to_token_pool.size))
        slots_override = os.environ.get("SGLANG_MANIFOLD_LOCAL_TAIL_SLOTS", "").strip()
        if slots_override.isdigit() and int(slots_override) > 0:
            self._tail_slots = min(int(slots_override), _MAX_TAIL_SLOTS)
        else:
            slack = min(max_bs, 4)
            self._tail_slots = min(max(2, max_bs + slack), _MAX_TAIL_SLOTS)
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

        model = getattr(model_runner, "model", None)
        if model is not None:
            n_qk = attach_manifold_qk_norm_weights(model)
            if n_qk > 0:
                logger.info(
                    "ManifoldKV attached 0-byte post-RoPE Cauchy-Schwarz "
                    "preconditioning to %d QK-norm attention layers.",
                    n_qk,
                )
            attach_manifold_dual_band_carriers(
                model, block_size=dc_subblock_size(self.page_size)
            )

        # Pre-reserve single shared bounded BF16 prefill slab (<= 16 MiB default,
        # <= 32 MiB ceiling — NEVER O(max_context_len)). Idempotent when already
        # reserved by MHATokenToKVPoolManifold._create_buffers(); skipped only when
        # SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0 opts into 0 B direct Triton prefill.
        if is_scratch_prefill_enabled():
            self._reserve_scratch_workspace(model_runner)

    def _reserve_scratch_workspace(self, model_runner: Any) -> None:
        mc = getattr(model_runner, "model_config", None)
        D = int(getattr(mc, "head_dim", 0) or 0)
        Hk = int(
            getattr(self.token_to_kv_pool, "head_num", 0)
            or getattr(mc, "num_key_value_heads", 0)
            or 0
        )
        if D > 0 and Hk > 0 and D <= 256:
            reserve_scratch_kv(
                self.device,
                Hk,
                D,
                block_size=self.page_size,
                max_context_len=self.max_context_len,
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

    def attach_nested_demotion_controller(self, layer: Any, controller: Any) -> None:
        """Attach a `ManifoldNestedDemotionController` to `layer`."""
        layer._mkv_nested_controller = controller

    def attach_dual_band_carrier(self, layer: Any, carrier: Any) -> None:
        """Attach a precomputed `DualBandCarrier` (`c_fast`) to `layer`."""
        layer._mkv_dual_band_carrier = carrier

    def attach_nope_high_gain_policy(
        self,
        layer: Any,
        *,
        rope_theta: float | None = None,
        qk_scale_factor: float = 1.0,
        gqa_ratio: float | None = None,
    ) -> NoPEHighGainPolicy:
        """Attach a ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing Guard policy."""
        Hq = int(getattr(layer, "tp_q_head_num", 8))
        Hk = max(1, int(getattr(layer, "tp_k_head_num", 1)))
        D = int(getattr(layer, "qk_head_dim", 128))
        gqa = float(Hq // Hk) if gqa_ratio is None else float(gqa_ratio)
        policy = detect_nope_high_gain_sensitivity(
            rope_theta=rope_theta,
            qk_scale_factor=qk_scale_factor,
            gqa_ratio=gqa,
            head_dim=D,
        )
        layer._mkv_nope_high_gain_policy = policy
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is not None and policy.max_demote_tier < ctrl.max_demote_tier:
            ctrl.max_demote_tier = policy.max_demote_tier
        return policy

    def demote_kv_pages(
        self,
        layer: Any,
        page_indices: list[int],
        target_tier: int,
        *,
        emergency_oom: bool = False,
    ) -> list[int]:
        """In-place O(1) demotion of `Manifold-Nested` pages on `layer`."""
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None:
            return []
        return ctrl.demote_pages(
            page_indices, target_tier, emergency_oom=emergency_oom
        )

    def _dual_band_explicitly_disabled(self) -> bool:
        raw = os.environ.get("SGLANG_MANIFOLD_DUAL_BAND_DC", "").strip().lower()
        return raw in ("0", "false", "no")

    def _resolve_dual_band_carrier(
        self,
        layer: Any,
        *,
        key: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        sub_blk: int = 64,
    ) -> Any:
        """Return active `DualBandCarrier` for `layer` (skipped on NoPE layers)."""
        if layer is None or self._dual_band_explicitly_disabled():
            return None
        nope_pol = getattr(layer, "_mkv_nope_high_gain_policy", None)
        if nope_pol is not None and getattr(nope_pol, "skip_fast_band_phase_alu", False):
            return None
        rot_params = getattr(layer, "_mkv_rope_params", None)
        if (
            rot_params is not None
            and len(rot_params) >= 2
            and float(rot_params[1]) == 0.0
        ):
            return None
        carrier = getattr(layer, "_mkv_dual_band_carrier", None)
        if carrier is None and is_dual_band_dc_enabled():
            D = int(layer.qk_head_dim)
            rot_dim, rope_base, is_neox = getattr(
                layer, "_mkv_rope_params", (D, 10000.0, True)
            )
            k_bias = getattr(layer, "_mkv_k_proj_bias", None)
            if k_bias is None:
                kp = getattr(layer, "k_proj", None)
                if kp is not None:
                    k_bias = getattr(kp, "bias", None)
            if k_bias is not None and k_bias.numel() % D == 0:
                carrier = estimate_fast_carrier_from_bias(
                    k_bias.detach().reshape(k_bias.numel() // D, D),
                    rotary_dim=rot_dim,
                    block_size=sub_blk,
                    base=rope_base,
                    is_neox_style=is_neox,
                )
                layer._mkv_dual_band_carrier = carrier
                layer._mkv_dual_band_source = "bias"
            elif (
                key is not None
                and positions is not None
                and key.shape[0] >= max(NUM_EXACT_SINKS + 4, 16)
                and not _is_graph_capturing(key.device)
            ):
                p0_min = int(positions.min().item())
                blk0_mask = (positions >= p0_min) & (
                    positions < p0_min + max(sub_blk, 16)
                )
                if int(blk0_mask.sum().item()) >= max(NUM_EXACT_SINKS + 4, 16):
                    carrier = estimate_fast_carrier_from_block0(
                        key[blk0_mask][: max(sub_blk, 16)],
                        positions0=positions[blk0_mask][: max(sub_blk, 16)],
                        rotary_dim=rot_dim,
                        block_size=sub_blk,
                        base=rope_base,
                        is_neox_style=is_neox,
                    )
                    layer._mkv_dual_band_carrier = carrier
                    layer._mkv_dual_band_source = "block0"
        if carrier is not None and is_dual_band_active(carrier):
            return carrier
        return None

    def _ensure_layer_state(self, layer: Any, device: torch.device) -> None:
        if getattr(layer, "_mkv_initialized", False):
            if not _is_graph_capturing(device):
                c = getattr(layer, "_mkv_dual_band_carrier", None)
                if c is not None:
                    prewarm_dual_band_carrier(c, device, int(layer.tp_q_head_num))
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

        # Active-dtype-only device cache prewarm (avoids unused FP16/BF16 duplicates)
        prewarm_manifold_device_caches(
            device,
            layer._mkv_preset,
            R,
            layer._mkv_R_k,
            layer._mkv_R_q,
            active_dtype=low_dtype,
        )
        layer._mkv_active_dtype = low_dtype
        layer._mkv_R_low = cast_r(R, device, low_dtype)
        layer._mkv_R_T_low = cast_r_t(R, device, low_dtype)
        layer._mkv_R_k_low = cast_r(layer._mkv_R_k, device, low_dtype)
        layer._mkv_R_q_low = cast_r(layer._mkv_R_q, device, low_dtype)

        num_pages = int(self._get_kv_buffer(layer.layer_id).shape[0])

        # P=16, M=4 Causal Anchor-Page DC sideband slab
        if self._use_anchor_page_16:
            layer._mkv_anchor_dc_slab = torch.zeros(
                (num_pages, Hk, 2, D), device=device, dtype=torch.float16
            )
        else:
            layer._mkv_anchor_dc_slab = None

        # Physical 2-plane Manifold-Nested auto-demotion controller (K4V4->K4V2 default)
        if getattr(layer, "_mkv_nested_controller", None) is None and is_auto_demote_enabled():
            cfg_d = get_auto_demote_config()
            layer._mkv_nested_controller = ManifoldNestedDemotionController(
                max_pages=max(num_pages, 64),
                device=device,
                high_water_mark=float(cfg_d["high_water_mark"]),
                critical_water_mark=float(cfg_d["critical_water_mark"]),
                protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                max_demote_tier=int(cfg_d["max_demote_tier"]),
            )
        elif not hasattr(layer, "_mkv_nested_controller"):
            layer._mkv_nested_controller = None

        if not hasattr(layer, "_mkv_dual_band_carrier"):
            layer._mkv_dual_band_carrier = None
        elif layer._mkv_dual_band_carrier is not None and not _is_graph_capturing(device):
            prewarm_dual_band_carrier(
                layer._mkv_dual_band_carrier, device, int(layer.tp_q_head_num)
            )
        if not hasattr(layer, "_mkv_rope_params"):
            layer._mkv_rope_params = (D, 10000.0, True)

        # Scaled exact BF16 sink table (positions 0..3) when no learned sink logit
        sinks = getattr(layer, "sinks", None)
        if sinks is None:
            sink_override = os.environ.get("SGLANG_MANIFOLD_SINK_SLOTS", "").strip()
            if sink_override.isdigit() and int(sink_override) > 0:
                n_sink = int(sink_override)
            else:
                n_sink = max(8, min(1024, self._tail_slots * 2))
            layer._mkv_sink_slots = n_sink
            layer._mkv_sink_k = torch.zeros(
                (n_sink, NUM_EXACT_SINKS, Hk, D), device=device, dtype=low_dtype
            )
            layer._mkv_sink_v = torch.zeros(
                (n_sink, NUM_EXACT_SINKS, Hk, D), device=device, dtype=low_dtype
            )
            layer._mkv_sink_owner = [-1] * n_sink
            layer._mkv_sink_cursor = 0
            layer._mkv_blk_to_sink = None
            layer._mkv_blk_to_sink_cpu = {}
            self._ensure_sink_map(layer, num_pages, device)
        else:
            layer._mkv_sink_slots = 0
            layer._mkv_sink_k = None
            layer._mkv_sink_v = None
            layer._mkv_blk_to_sink = None
            layer._mkv_blk_to_sink_cpu = {}

        # On-demand slab-backed 64-token exact BF16 tail pool (respects LOCAL_TAIL=auto)
        if self._use_local_tail and self.page_size >= _TAIL_SUB_BLK:
            init_tail = min(self._tail_slots, max(8, self._cg_max_bs + 4))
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
        absorbed_rv: bool = False,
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
        dst_dt = layer._mkv_sink_k.dtype
        if already_rotated:
            layer._mkv_sink_k[s_slot, sink_start : sink_start + ns].copy_(
                k_sinks[:ns].to(dst_dt)
            )
            layer._mkv_sink_v[s_slot, sink_start : sink_start + ns].copy_(
                v_sinks[:ns].to(dst_dt)
            )
        else:
            k_rot = torch.matmul(k_sinks[:ns].float(), layer._mkv_R_k).to(dst_dt)
            v_rot = (
                v_sinks[:ns].to(dst_dt)
                if absorbed_rv
                else torch.matmul(v_sinks[:ns].float(), layer._mkv_R).to(dst_dt)
            )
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
        """Repopulate a freshly assigned mid-subblock tail slot from kv_cache."""
        if phys_blk < 0 or slot < 0 or off <= 0 or off >= _TAIL_SUB_BLK:
            return
        if not self._layers:
            return
        bt_row = torch.tensor([phys_blk], device=self.device, dtype=torch.int32)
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
            k_tmp = torch.empty((off, Hk, D), device=self.device, dtype=torch.bfloat16)
            v_tmp = torch.empty((off, Hk, D), device=self.device, dtype=torch.bfloat16)
            s_slot = (
                layer._mkv_blk_to_sink_cpu.get(phys_blk, -1) if use_exact_sinks else -1
            )
            manifold_unpack_paged_to_bf16(
                kv_cache=kv_cache,
                block_table_row=bt_row,
                kv_len=off,
                head_dim=D,
                preset=preset,
                k_out=k_tmp,
                v_out=v_tmp,
                sink_k=sink_k,
                sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                sink_slot=s_slot,
                start_pos=t0,
            )
            tk_slot, tv_slot = pool.slot_views(slot)
            tk_slot[:off].copy_(k_tmp)
            tv_slot[:off].copy_(v_tmp)
            layer._mkv_tail_owner_blk[slot] = phys_blk
            layer._mkv_tail_valid_sub[slot] = sub_idx

    def _build_page_table(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
    ) -> torch.Tensor:
        del seq_lens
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
        del max_num_tokens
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
        max_seq_len = max(1, max(seq_lens_cpu) if seq_lens_cpu else 1)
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
        if (self._use_local_tail or not is_decode) and bs > 0:
            bt_cpu = block_table.cpu()
        if self._use_local_tail and self.page_size >= _TAIL_SUB_BLK and bs > 0:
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

        if not is_decode and not self._use_anchor_page_16:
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
        absorbed_rv: bool = False,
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
                        v_add = (
                            v_3d[s : s + take].to(torch.bfloat16)
                            if absorbed_rv
                            else torch.matmul(v_3d[s : s + take].float(), R).to(
                                torch.bfloat16
                            )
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
                            v_tail = (
                                v_3d[e - rem : e].to(torch.bfloat16)
                                if absorbed_rv
                                else torch.matmul(v_3d[e - rem : e].float(), R).to(
                                    torch.bfloat16
                                )
                            )
                        tk_slot, tv_slot = pool.slot_views(t_slot)
                        tk_slot[:rem].copy_(k_tail)
                        tv_slot[:rem].copy_(v_tail)
                        layer._mkv_tail_owner_blk[t_slot] = t_phys_blk
                        layer._mkv_tail_valid_sub[t_slot] = t_sub
                    elif prefix_tail_seeds is not None and r in prefix_tail_seeds:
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
                                v_cur = (
                                    v_3d[s:e].to(torch.bfloat16)
                                    if absorbed_rv
                                    else torch.matmul(v_3d[s:e].float(), R).to(
                                        torch.bfloat16
                                    )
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

    def _build_extend_positions(
        self,
        extend_prefix_lens: list[int],
        extend_seq_lens: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        chunks = [
            torch.arange(pl, pl + ql, device=device, dtype=torch.int64)
            for pl, ql in zip(extend_prefix_lens, extend_seq_lens)
            if ql > 0
        ]
        if not chunks:
            return torch.empty((0,), device=device, dtype=torch.int64)
        return torch.cat(chunks, dim=0)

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
        absorbed_rv = is_absorbed_rv_enabled(layer)
        use_lowp = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
        R_q_low = layer._mkv_R_q_low if use_lowp else R_q
        R_T_low = layer._mkv_R_T_low if use_lowp else R.T.contiguous()
        sinks = getattr(layer, "sinks", None)
        sw = (
            int(layer.sliding_window_size)
            if layer.sliding_window_size is not None and layer.sliding_window_size > 0
            else None
        )
        anchor_dc_slab = getattr(layer, "_mkv_anchor_dc_slab", None)
        is_anchor16 = self._use_anchor_page_16 and anchor_dc_slab is not None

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
        ext_positions = (
            self._build_extend_positions(extend_prefix_lens, extend_seq_lens, q.device)
            if (is_dual_band_dc_enabled() or getattr(layer, "_mkv_dual_band_carrier", None) is not None)
            else None
        )
        carrier = self._resolve_dual_band_carrier(
            layer,
            key=k_3d,
            positions=ext_positions,
            sub_blk=dc_subblock_size(self.page_size),
        )

        k_rot_cur: torch.Tensor | None = None
        v_rot_cur: torch.Tensor | None = None
        if save_kv_cache and forward_batch.out_cache_loc is not None:
            if is_anchor16 and anchor_dc_slab is not None:
                P = self.page_size
                phys_ancs_list: list[int] = []
                full_anc_starts_l: list[int] = []
                full_anc_phys_l: list[int] = []
                full_anc_skip4_l: list[bool] = []
                bt_src = bt_cpu if bt_cpu is not None else meta.block_table.cpu()
                off = 0
                for r, (pl, ql) in enumerate(zip(extend_prefix_lens, extend_seq_lens)):
                    for j in range(ql):
                        abs_p = pl + j
                        blk_idx = abs_p // P
                        anc_idx = (blk_idx // ANCHOR_MACRO_PERIOD) * ANCHOR_MACRO_PERIOD
                        p_anc = (
                            int(bt_src[r, anc_idx].item())
                            if anc_idx < bt_src.shape[1]
                            else 0
                        )
                        phys_ancs_list.append(p_anc)
                        if (
                            (blk_idx % ANCHOR_MACRO_PERIOD) == 0
                            and (abs_p % P) == 0
                            and (j + P) <= ql
                        ):
                            full_anc_starts_l.append(off + j)
                            full_anc_phys_l.append(p_anc)
                            full_anc_skip4_l.append(blk_idx == 0)
                    off += ql
                pa_t = torch.tensor(phys_ancs_list, device=q.device, dtype=torch.int64)
                fas_t = (
                    torch.tensor(full_anc_starts_l, device=q.device, dtype=torch.int64)
                    if full_anc_starts_l
                    else None
                )
                fap_t = (
                    torch.tensor(full_anc_phys_l, device=q.device, dtype=torch.int64)
                    if full_anc_phys_l
                    else None
                )
                fask_t = (
                    torch.tensor(full_anc_skip4_l, device=q.device, dtype=torch.bool)
                    if full_anc_skip4_l
                    else None
                )
                k_rot_cur, v_rot_cur = manifold_anchor_page_store_prefill_batch(
                    key=k_3d,
                    value=v_3d,
                    kv_cache=kv_cache,
                    slot_mapping=forward_batch.out_cache_loc,
                    phys_ancs=pa_t,
                    full_anc_starts=fas_t,
                    full_anc_phys=fap_t,
                    full_anc_skip4=fask_t,
                    R_mat=R,
                    preset=preset,
                    anchor_dc_slab=anchor_dc_slab,
                    R_k_mat=R_k,
                    dual_band_carrier=carrier,
                    positions=ext_positions,
                    absorbed_rv=absorbed_rv,
                )
            else:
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
                    dual_band_carrier=carrier,
                    positions=ext_positions,
                    absorbed_rv=absorbed_rv,
                )
                if rot_pair is not None:
                    k_rot_cur, v_rot_cur = rot_pair

        num_pages = kv_cache.shape[0]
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
                            absorbed_rv=absorbed_rv,
                        )
                    else:
                        self._save_exact_sinks(
                            layer,
                            blk0,
                            k_3d[offset : offset + ns],
                            v_3d[offset : offset + ns],
                            num_pages,
                            sink_start=prefix_len,
                            absorbed_rv=absorbed_rv,
                        )
                offset += q_len

        out = torch.empty_like(q_3d)
        on_gpu = q.is_cuda or getattr(q, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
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
        use_scratch_prefill = is_scratch_prefill_enabled()
        can_fa2_split = (
            _supports_fa2(q.device)
            and causal
            and sw is None
            and q.dtype in (torch.bfloat16, torch.float16)
            and D <= 256
            and (D % 8 == 0)
            and not is_dual_band_active(carrier)
        )
        use_fast_fa2_slab = use_scratch_prefill and can_fa2_split
        sdpa_dtype = (
            q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        )
        prefix_tail_seeds: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)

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
                and (is_anchor16 or (prefix_len & 63) == 0)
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
                    anchor_dc_slab=anchor_dc_slab,
                    dual_band_carrier=carrier,
                    absorbed_rv=absorbed_rv,
                )
            elif (
                can_triton
                and causal
                and not use_fast_fa2_slab
                and prefix_len > 0
            ):
                # Direct compressed-history prefill (0 B BF16 scratch): active when
                # SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0, D > 256 (e.g. Gemma-4),
                # sliding window, or Dual-Band DC.
                tk_slot_r: torch.Tensor | None = None
                tv_slot_r: torch.Tensor | None = None
                if (
                    pool is not None
                    and self.page_size >= _TAIL_SUB_BLK
                    and (prefix_len & 63) != 0
                ):
                    c_sub = (prefix_len - 1) // 64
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
                        0 <= c_slot < pool.max_slots
                        and c_slot < pool.allocated_slots
                        and int(layer._mkv_tail_owner_blk[c_slot].item()) == c_phys_blk
                        and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                    ):
                        tk_slot_r, tv_slot_r = pool.slot_views(c_slot)
                    elif save_kv_cache and (kv_len & 63) > 0 and q_len < (kv_len & 63):
                        t_start = c_sub * 64
                        c_rem = prefix_len - t_start
                        ks_seed = torch.empty(
                            (c_rem, Hk, D), device=q.device, dtype=torch.bfloat16
                        )
                        vs_seed = torch.empty(
                            (c_rem, Hk, D), device=q.device, dtype=torch.bfloat16
                        )
                        blk0 = int(
                            (
                                bt_cpu[r, 0]
                                if bt_cpu is not None
                                else meta.block_table[r, 0]
                            ).item()
                        )
                        s_slot = (
                            b2s_cpu.get(blk0, -1) if blk_to_sink is not None else -1
                        )
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=meta.block_table[r],
                            kv_len=c_rem,
                            head_dim=D,
                            preset=preset,
                            k_out=ks_seed,
                            v_out=vs_seed,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            sink_slot=s_slot,
                            start_pos=t_start,
                            anchor_dc_slab=anchor_dc_slab,
                        )
                        prefix_tail_seeds[r] = (ks_seed, vs_seed)

                cur_rot = (
                    (k_rot_cur[s:e], v_rot_cur[s:e])
                    if (k_rot_cur is not None and v_rot_cur is not None)
                    else None
                )
                out_r = manifold_paged_compressed_prefill_attention(
                    query=q_3d[s:e],
                    key_cur=k_3d[s:e],
                    value_cur=v_3d[s:e],
                    kv_cache=kv_cache,
                    block_table_row=meta.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=preset,
                    scale=layer.scaling,
                    sliding_window=sw,
                    sinks=sinks,
                    R_q_mat=R_q,
                    R_k_mat=R_k,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_k_slot=tk_slot_r,
                    tail_v_slot=tv_slot_r,
                    anchor_dc_slab=anchor_dc_slab,
                    prefill_rot=cur_rot,
                    dual_band_carrier=carrier,
                    absorbed_rv=absorbed_rv,
                )
            else:
                # Default fast continuation-prefill path: strictly bounded single shared
                # BF16 slab (<= 16 MiB default / <= 32 MiB ceiling, <= 4096 tokens) with
                # 1x Triton unpack + Tensor-Core FlashAttention-2 + fused LSE merge.
                slab_cap = resolve_dequant_slab_tokens(
                    block_size=self.page_size,
                    num_kv_heads=Hk,
                    head_size=D,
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
                    v_loc = (
                        v_3d[s:e].to(layer._mkv_R_low.dtype)
                        if absorbed_rv
                        else torch.matmul(v_3d[s:e], layer._mkv_R_low)
                    )
                else:
                    k_loc = torch.matmul(k_3d[s:e].float(), R_k).to(sdpa_dtype)
                    v_loc = (
                        v_3d[s:e].to(sdpa_dtype)
                        if absorbed_rv
                        else torch.matmul(v_3d[s:e].float(), R).to(sdpa_dtype)
                    )

                blk0 = (
                    int(
                        (
                            bt_cpu[r, 0]
                            if bt_cpu is not None
                            else meta.block_table[r, 0]
                        ).item()
                    )
                    if prefix_len > 0
                    else -1
                )
                s_slot = b2s_cpu.get(blk0, -1) if blk_to_sink is not None else -1

                # Lookup active partial tail for prefix overlay
                t_overlay_start = -1
                t_overlay_c0 = 0
                t_overlay_rem = 0
                tk_ov: torch.Tensor | None = None
                tv_ov: torch.Tensor | None = None
                if (
                    prefix_len > 0
                    and pool is not None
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
                    if (
                        0 <= c_slot < pool.max_slots
                        and c_slot < pool.allocated_slots
                        and int(layer._mkv_tail_owner_blk[c_slot].item()) == c_phys_blk
                        and int(layer._mkv_tail_valid_sub[c_slot].item()) == c_sub
                    ):
                        has_valid_sink = (
                            c_sub == 0
                            and sinks is None
                            and sink_k is not None
                            and 0 <= s_slot < sink_k.shape[0]
                        )
                        t_overlay_start = c_sub * 64
                        t_overlay_c0 = 4 if has_valid_sink else 0
                        t_overlay_rem = c_rem
                        tk_ov, tv_ov = pool.slot_views(c_slot)

                if can_fa2_split and prefix_len > 0:
                    q_b = q_rot.transpose(0, 1).unsqueeze(0)
                    out_acc = torch.empty(
                        (q_len, Hq, D), device=q.device, dtype=torch.float32
                    )
                    lse_acc = torch.empty(
                        (q_len, Hq), device=q.device, dtype=torch.float32
                    )
                    is_first_slab = True

                    for s0 in range(0, prefix_len, slab_cap):
                        s1 = min(s0 + slab_cap, prefix_len)
                        slen = s1 - s0
                        k_slab, v_slab = _get_scratch_kv(
                            q.device, slen, Hk, D, max_slab_tokens=slab_cap
                        )
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=meta.block_table[r],
                            kv_len=slen,
                            head_dim=D,
                            preset=preset,
                            k_out=k_slab,
                            v_out=v_slab,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            sink_slot=s_slot,
                            start_pos=s0,
                            anchor_dc_slab=anchor_dc_slab,
                        )
                        if (
                            tk_ov is not None
                            and tv_ov is not None
                            and t_overlay_rem > t_overlay_c0
                        ):
                            ov_lo = max(s0, t_overlay_start + t_overlay_c0)
                            ov_hi = min(s1, t_overlay_start + t_overlay_rem)
                            if ov_hi > ov_lo:
                                k_slab[ov_lo - s0 : ov_hi - s0].copy_(
                                    tk_ov[
                                        ov_lo - t_overlay_start : ov_hi - t_overlay_start
                                    ]
                                )
                                v_slab[ov_lo - s0 : ov_hi - s0].copy_(
                                    tv_ov[
                                        ov_lo - t_overlay_start : ov_hi - t_overlay_start
                                    ]
                                )
                        elif (
                            save_kv_cache
                            and (prefix_len & 63) != 0
                            and (kv_len & 63) > 0
                            and q_len < (kv_len & 63)
                        ):
                            t_st = ((prefix_len - 1) // 64) * 64
                            if t_st >= s0 and prefix_len <= s1:
                                prefix_tail_seeds[r] = (
                                    k_slab[t_st - s0 : prefix_len - s0].clone(),
                                    v_slab[t_st - s0 : prefix_len - s0].clone(),
                                )
                        o_pre, lse_pre = (
                            torch.ops.aten._scaled_dot_product_flash_attention(
                                q_b,
                                k_slab.to(q_rot.dtype).transpose(0, 1).unsqueeze(0),
                                v_slab.to(q_rot.dtype).transpose(0, 1).unsqueeze(0),
                                0.0,
                                False,
                                scale=layer.scaling,
                            )[:2]
                        )
                        manifold_online_softmax_merge(
                            out_acc,
                            lse_acc,
                            o_pre[0].transpose(0, 1),
                            lse_pre[0],
                            is_first=is_first_slab,
                        )
                        is_first_slab = False

                    o_loc, lse_loc = (
                        torch.ops.aten._scaled_dot_product_flash_attention(
                            q_b,
                            k_loc.to(q_rot.dtype).transpose(0, 1).unsqueeze(0),
                            v_loc.to(q_rot.dtype).transpose(0, 1).unsqueeze(0),
                            0.0,
                            True,
                            scale=layer.scaling,
                        )[:2]
                    )
                    manifold_online_softmax_merge(
                        out_acc,
                        lse_acc,
                        o_loc[0].transpose(0, 1),
                        lse_loc[0],
                        is_first=is_first_slab,
                    )
                    if sinks is not None:
                        s_lse = sinks.to(device=q.device, dtype=torch.float32).view(
                            1, Hq
                        )
                        m_all = torch.maximum(lse_acc, s_lse)
                        e_kv = torch.exp(lse_acc - m_all)
                        e_snk = torch.exp(s_lse - m_all)
                        out_acc = out_acc * (
                            e_kv / (e_kv + e_snk).clamp_min(1e-30)
                        ).unsqueeze(-1)
                    out_rot = out_acc.to(q_rot.dtype)
                else:
                    # Pure PyTorch bounded-slab online-softmax fallback
                    out_rot = manifold_paged_compressed_prefill_attention(
                        query=q_3d[s:e],
                        key_cur=k_3d[s:e],
                        value_cur=v_3d[s:e],
                        kv_cache=kv_cache,
                        block_table_row=meta.block_table[r],
                        kv_len=kv_len,
                        R_mat=R,
                        preset=preset,
                        scale=layer.scaling,
                        sliding_window=sw,
                        sinks=sinks,
                        R_q_mat=R_q,
                        R_k_mat=R_k,
                        exact_sink_k=sink_k,
                        exact_sink_v=sink_v,
                        blk_to_sink=blk_to_sink,
                        tail_k_slot=tk_ov,
                        tail_v_slot=tv_ov,
                        anchor_dc_slab=anchor_dc_slab,
                        prefill_rot=(k_loc, v_loc),
                        dual_band_carrier=carrier,
                        absorbed_rv=True,
                    )
                if absorbed_rv:
                    out_r = out_rot.to(q.dtype)
                elif use_lowp:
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
                absorbed_rv=absorbed_rv,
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
        absorbed_rv = is_absorbed_rv_enabled(layer)
        sinks = getattr(layer, "sinks", None)
        sw = (
            int(layer.sliding_window_size)
            if layer.sliding_window_size is not None and layer.sliding_window_size > 0
            else None
        )
        anchor_dc_slab = getattr(layer, "_mkv_anchor_dc_slab", None)
        is_anchor16 = self._use_anchor_page_16 and anchor_dc_slab is not None
        carrier = self._resolve_dual_band_carrier(
            layer, sub_blk=dc_subblock_size(self.page_size)
        )
        dec_positions = (
            (meta.seq_lens.to(torch.int64) - 1).clamp_min(0)
            if is_dual_band_active(carrier)
            else None
        )

        pool: PagedTailPool | None = getattr(layer, "_mkv_tail_pool", None)
        if pool is not None and not meta.in_capture:
            pool.ensure_slots(self._tail_slots)

        has_tail = (
            (not is_anchor16)
            and layer._mkv_tail_k is not None
            and layer._mkv_tail_v is not None
            and layer._mkv_tail_owner_blk is not None
            and layer._mkv_tail_valid_sub is not None
            and self.page_size >= _TAIL_SUB_BLK
        )

        # Preserve wutaosang's in_capture CUDA-graph flush fix (always record during
        # capture so live replays with pending evicts execute the flush kernel).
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
            if is_anchor16 and anchor_dc_slab is not None:
                sm_dec = forward_batch.out_cache_loc
                if sm_dec is None:
                    pos_d = (meta.seq_lens.to(torch.int64) - 1).clamp_min(0)
                    blk_c = (pos_d // self.page_size).clamp(
                        0, meta.block_table.shape[1] - 1
                    )
                    p_blk = meta.block_table.gather(1, blk_c.unsqueeze(1)).squeeze(1)
                    sm_dec = p_blk.to(torch.int64) * self.page_size + (
                        pos_d % self.page_size
                    )
                manifold_anchor_page_store_batch(
                    key=k_3d,
                    value=v_3d,
                    kv_cache=kv_cache,
                    slot_mapping=sm_dec.to(torch.int64),
                    phys_ancs=None,
                    R_mat=R,
                    preset=preset,
                    anchor_dc_slab=anchor_dc_slab,
                    R_k_mat=R_k,
                    dual_band_carrier=carrier,
                    positions=dec_positions,
                    absorbed_rv=absorbed_rv,
                    block_table=meta.block_table,
                    seq_lens=meta.seq_lens,
                    q_len=1,
                    macro_period=ANCHOR_MACRO_PERIOD,
                )
            elif has_tail:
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
                    dual_band_carrier=carrier,
                    positions=dec_positions,
                    absorbed_rv=absorbed_rv,
                )
            else:
                sm_dec = forward_batch.out_cache_loc
                if sm_dec is None:
                    pos_d = (meta.seq_lens.to(torch.int64) - 1).clamp_min(0)
                    blk_c = (pos_d // self.page_size).clamp(
                        0, meta.block_table.shape[1] - 1
                    )
                    p_blk = meta.block_table.gather(1, blk_c.unsqueeze(1)).squeeze(1)
                    sm_dec = torch.where(
                        meta.seq_lens > 0,
                        p_blk.to(torch.int64) * self.page_size
                        + (pos_d % self.page_size),
                        torch.full_like(pos_d, -1),
                    )
                manifold_store(
                    key=k_3d,
                    value=v_3d,
                    kv_cache=kv_cache,
                    slot_mapping=sm_dec.to(torch.int64),
                    R_mat=R,
                    preset=preset,
                    R_k_mat=R_k,
                    dual_band_carrier=carrier,
                    positions=dec_positions,
                    absorbed_rv=absorbed_rv,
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
            anchor_dc_slab=anchor_dc_slab,
            dual_band_carrier=carrier,
            absorbed_rv=absorbed_rv,
        )
        return out.reshape(q.shape)
