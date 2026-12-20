"""KV pool for ``--kv-cache-dtype nvfp4`` on Hopper (SM90): page-major NVFP4 pages.

Per layer one uint8 tensor ``[num_pages, num_kv_heads, 9216]``: per page and KV head K codes 4096 | K scales 512 |
V codes 4096 | V scales 512 bytes (144 bytes per token and KV head, the budget of the in-tree NVFP4 pool), in the
write-time order the sm90_nvfp4 decode kernel reads (``sglang.kernels.ops.kvcache.sm90_nvfp4_pages``). Token slot
``s`` is page ``s // 64``, row ``s % 64``, as the paged allocator hands them out; page 0 holds the padding slots.

Numbers are standard NVFP4 with the layer's global K / V scales from the NVFP4 quantization method
(``NVFP4KVCacheMethod.load_scales_from_model``; 1.0 without checkpoint scales). With ``--kv-cache-k-mean-path`` the pages
hold K minus a static per-layer, per-KV-head channel mean (``set_k_mean``); attention reads the shifted keys, which
leaves softmax unchanged. ``k_buffer`` / ``v_buffer`` are the
two halves of each page tensor, so byte accounting and data pointers see the real allocation; slot moves and host
copies assume token rows and are refused (the server arguments reject the features that need them).
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.kvcache import sm90_nvfp4_pages
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc

PAGE_SIZE = sm90_nvfp4_pages.PAGE_SIZE
PAGE_BYTES = sm90_nvfp4_pages.PAGE_BYTES
_HALF = PAGE_BYTES // 2


class SM90NVFP4TokenToKVPool(MHATokenToKVPool):
    def _create_buffers(self):
        if (
            self.page_size != PAGE_SIZE
            or self.head_dim != 128
            or self.v_head_dim != 128
        ):
            raise ValueError(
                f"--kv-cache-dtype=nvfp4 on SM90 needs page size {PAGE_SIZE} and K/V head_dim "
                f"128; got page size {self.page_size}, K head_dim "
                f"{self.head_dim}, V head_dim {self.v_head_dim}"
            )
        if getattr(self, "post_capture_active", False):
            raise NotImplementedError(
                "nvfp4 on SM90 does not support post-capture KV backing"
            )
        total = self.size + self.page_size
        if total % PAGE_SIZE:
            raise ValueError(
                f"nvfp4 on SM90: pool size {self.size} + page {PAGE_SIZE} is not a whole number of pages"
            )
        self.store_dtype = torch.uint8
        self.kv_cache_layout = "sm90_nvfp4_pages"
        self.num_pages = total // PAGE_SIZE
        self.k_scale_buffer = self.v_scale_buffer = None
        self.native_k_scale_buffer = self.native_v_scale_buffer = None
        self.dq_k_buffer = self.dq_v_buffer = None
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.kv_pages = [
                torch.zeros(
                    sm90_nvfp4_pages.kv_cache_shape(self.num_pages, self.head_num),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self.layer_num)
            ]
        self.k_buffer = [p[:, :, :_HALF] for p in self.kv_pages]
        self.v_buffer = [p[:, :, _HALF:] for p in self.kv_pages]
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _mha_buffers(self):
        """Host pools and PD transfer are refused for this pool (server-argument checks); this answers the startup
        query for per-token scales (none) with the closest buffer layout, HND (page-leading, head second)."""
        from sglang.srt.mem_cache.device_pool_info import KVBufferLayout, KVBuffers

        return KVBuffers(
            k=tuple(self.k_buffer),
            v=tuple(self.v_buffer),
            k_data_ptrs=self.k_data_ptrs,
            v_data_ptrs=self.v_data_ptrs,
            layout=KVBufferLayout.HND,
        )

    def get_pages(self, layer_id: int) -> torch.Tensor:
        """``[num_pages, num_kv_heads, 9216]`` uint8 pages of one layer (global layer id)."""
        return self.kv_pages[layer_id - self.start_layer]

    def set_k_mean(self, means: list) -> None:
        """Static K mean per pool layer (``[num_kv_heads, 128]`` fp32 on the device), subtracted before quantization
        (``--kv-cache-k-mean-path``)."""
        if len(means) != self.layer_num or any(
            tuple(m.shape) != (self.head_num, self.head_dim) or m.dtype != torch.float32
            for m in means
        ):
            raise ValueError(
                f"nvfp4 on SM90: K mean must be {self.layer_num} fp32 tensors of shape "
                f"({self.head_num}, {self.head_dim})"
            )
        self.k_mean = means

    def get_k_mean(self, layer_id: int):
        """The layer's static K mean, or None (global layer id)."""
        means = getattr(self, "k_mean", None)
        return None if means is None else means[layer_id - self.start_layer]

    def get_global_scales(self, layer_id: int) -> tuple[float, float]:
        """The layer's fp32 global K / V scales (dequantized value = code * block scale * global scale)."""
        qm = self.quant_method
        ks = getattr(qm, "k_scales_float", None)
        if ks is None or layer_id >= len(ks):
            return 1.0, 1.0
        return float(ks[layer_id]), float(qm.v_scales_float[layer_id])

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        if dcp_kv_mask is not None:
            raise NotImplementedError(
                "nvfp4 on SM90 does not support decode context parallelism"
            )
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        if window_locs is not None:
            raise NotImplementedError(
                "nvfp4 on SM90 does not support sliding-window sub-pools"
            )
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        ks, vs = self.get_global_scales(layer_id)
        k = cache_k.view(-1, self.head_num, self.head_dim)
        v = cache_v.view(-1, self.head_num, self.head_dim)
        if k.dtype != torch.bfloat16:
            k, v = k.to(torch.bfloat16), v.to(torch.bfloat16)
        sm90_nvfp4_pages.store_pages(
            k,
            v,
            loc,
            self.get_pages(layer_id),
            ks,
            vs,
            k_mean=self.get_k_mean(layer_id),
        )

    def move_kv_cache(self, tgt_loc, src_loc):
        raise NotImplementedError(
            "nvfp4 on SM90 does not support KV slot moves (speculative decoding)"
        )

    def get_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("nvfp4 on SM90 does not support host KV copies")

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("nvfp4 on SM90 does not support host KV copies")

    def _clear_buffers(self):
        super()._clear_buffers()
        self.kv_pages = None
