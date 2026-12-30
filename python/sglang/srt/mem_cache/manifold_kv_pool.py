# SPDX-License-Identifier: Apache-2.0
"""Packed planar paged KV-cache pool for ManifoldKV (2-, 4-, and 5-bit)."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Optional

import torch
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.layers.attention.manifold.format import (
    ANCHOR_PAGE_SIZE,
    anchor_page_slot_size,
    get_manifold_preset,
    slot_size,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
from sglang.srt.utils.async_probe import maybe_detect_oob

logger = logging.getLogger(__name__)


class MHATokenToKVPoolManifold(MHATokenToKVPool):
    """MHA paged KV cache pool storing ManifoldKV planar sub-blocks in uint8.

    Each layer owns one contiguous tensor ``kv_buffer[l]`` of shape
    ``(num_pages, page_size, head_num, slot_size)`` (``uint8``), viewed
    zero-copy as planar ``(num_pages, n_sub, head_num, sub_bytes)`` sub-blocks
    by the fused ManifoldKV Triton store and L1-LUT split-K decode kernels.
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        manifold_dtype: str = "manifold_4b4b",
        v_head_dim: Optional[int] = None,
        swa_head_num: Optional[int] = None,
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        enable_alt_stream: bool = True,
        enable_kv_cache_copy: bool = False,
        kv_cache_layout: Optional[str] = None,
        quant_method=None,
        post_capture_active: bool = False,
        allocation_label: Optional[str] = None,
    ):
        self.manifold_dtype = manifold_dtype
        self.manifold_preset = get_manifold_preset(manifold_dtype)
        eff_head_dim = swa_head_dim if swa_head_dim is not None else head_dim
        self.is_anchor_page_16 = int(page_size) == ANCHOR_PAGE_SIZE
        if self.is_anchor_page_16:
            self.slot_bytes = anchor_page_slot_size(
                eff_head_dim, self.manifold_preset, page_size=ANCHOR_PAGE_SIZE
            )
        else:
            self.slot_bytes = slot_size(
                eff_head_dim, self.manifold_preset, block_size=page_size
            )
        self.kv_buffer: list[torch.Tensor] = []
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=torch.uint8,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            v_head_dim=v_head_dim,
            swa_head_num=swa_head_num,
            swa_head_dim=swa_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            start_layer=start_layer,
            end_layer=end_layer,
            enable_alt_stream=enable_alt_stream,
            enable_kv_cache_copy=enable_kv_cache_copy,
            kv_cache_layout=kv_cache_layout,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
            allocation_label=allocation_label or f"ManifoldKV ({manifold_dtype})",
        )

    def _create_buffers(self):
        if self.head_dim not in (64, 128, 256, 512):
            raise ValueError(
                f"ManifoldKV requires head_dim in (64, 128, 256, 512), "
                f"got {self.head_dim}."
            )
        if self.v_head_dim != self.head_dim:
            raise ValueError(
                f"ManifoldKV requires v_head_dim == head_dim, got "
                f"v_head_dim={self.v_head_dim}, head_dim={self.head_dim}."
            )
        if self.page_size % 16 != 0:
            raise ValueError(
                f"ManifoldKV requires page_size divisible by 16 (64 recommended), "
                f"got {self.page_size}."
            )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ):
                total_tokens = self.size + self.page_size
                self.num_pages = (total_tokens + self.page_size - 1) // self.page_size
                self.store_dtype = torch.uint8
                self.kv_buffer = [
                    torch.zeros(
                        (
                            self.num_pages,
                            self.page_size,
                            self.head_num,
                            self.slot_bytes,
                        ),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    for _ in range(self.layer_num)
                ]
                # Expose flat (num_pages * page_size, head_num, slot_bytes) views
                # on k_buffer / v_buffer for generic pool inspection utilities.
                self.k_buffer = [
                    buf.view(-1, self.head_num, self.slot_bytes)
                    for buf in self.kv_buffer
                ]
                self.v_buffer = self.k_buffer
                self.k_data_ptrs = [buf.data_ptr() for buf in self.kv_buffer]
                self.v_data_ptrs = self.k_data_ptrs
        # Pre-allocate the single shared bounded BF16 prefill scratch slab
        # (<= 16 MiB default, <= 32 MiB ceiling — already charged in
        # DefaultPoolConfigurator._fixed_overhead_bytes) so first chunked prefill
        # performs zero extra VRAM allocations even at mem_fraction_static >= 0.95.
        if self.head_dim <= 256:
            from sglang.srt.layers.attention.manifold_backend import (
                reserve_scratch_kv,
            )

            reserve_scratch_kv(
                self.device,
                self.head_num,
                self.head_dim,
                block_size=self.page_size,
            )

    def _clear_buffers(self):
        self.kv_buffer = []
        self.k_buffer = None
        self.v_buffer = None

    def get_manifold_buffer(self, layer_id: int) -> torch.Tensor:
        """Return the 4D packed buffer ``(num_pages, page_size, Hk, slot_bytes)``."""
        return self.kv_buffer[layer_id - self.start_layer]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        """Quantize and store K/V into the packed ManifoldKV planar cache.

        Note: ``ManifoldAttnBackend`` invokes ``manifold_store`` / tail-ring
        updates directly with per-layer fused RHT + Cauchy-Schwarz matrices;
        this method provides a safe fallback for callers writing via the pool.
        """
        from sglang.srt.layers.attention.manifold.format import build_rht_matrix
        from sglang.srt.layers.attention.manifold.triton_store import manifold_store

        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(
            loc, 0, self.num_pages * self.page_size, "set_kv_buffer (MHA-ManifoldKV)"
        )
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        kv_cache = self.get_manifold_buffer(layer_id)
        R = getattr(layer, "_mkv_R", None)
        if R is None:
            R = build_rht_matrix(self.head_dim, cache_k.device)
            layer._mkv_R = R
        R_k = getattr(layer, "_mkv_R_k", R)
        manifold_store(
            key=cache_k,
            value=cache_v,
            kv_cache=kv_cache,
            slot_mapping=loc.to(torch.int64),
            R_mat=R,
            preset=self.manifold_preset,
            R_k_mat=R_k,
        )
