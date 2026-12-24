"""Paged HND KV storage for Cambricon attention kernels."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.kernels.ops.kvcache.mla_buffer_mlu import get_mla_kv_buffer_mlu
from sglang.srt.environ import envs
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.device import get_device_core_count
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc


class MLUMHATokenToKVPool(MHATokenToKVPool):
    """MLU paged HND storage with shared allocation and slot movement."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("kv_cache_layout") not in (None, "hnd") or (
            envs.SGLANG_USE_HND_KVCACHE.is_set()
            and not envs.SGLANG_USE_HND_KVCACHE.get()
        ):
            raise NotImplementedError("MLU MHA cache requires HND layout.")
        kwargs["kv_cache_layout"] = "hnd"
        super().__init__(*args, **kwargs)

    def _create_buffers(self) -> None:
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError(
                "MLU MHA cache currently supports only torch.float16 "
                f"and torch.bfloat16, got dtype={self.dtype}."
            )

        if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
            print_warning_once(
                "MLU KV-write OOB checks are skipped despite "
                "SGLANG_ENABLE_ASYNC_ASSERT=1: torch._assert_async falls back "
                "to CPU on MLU."
            )

        super()._create_buffers()

    def set_kv_buffer(
        self,
        layer: "RadixAttention",
        loc_info: "torch.Tensor | KVWriteLoc",
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: float | None = None,
        v_scale: float | None = None,
        layer_id_override: int | None = None,
        dcp_kv_mask: torch.Tensor | None = None,
    ) -> None:
        """Write MHA key/value tokens into the MLU paged cache."""
        if dcp_kv_mask is not None:
            raise NotImplementedError("dcp_kv_mask is not supported for MLU MHA cache.")

        loc, _, _ = unwrap_write_loc(loc_info)
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id

        if cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k.div_(k_scale)
            if v_scale is not None:
                cache_v.div_(v_scale)
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        # kv cache shape: (block_num, head_num, block_size, head_size)
        torch_mlu_ops.reshape_paged_cache(
            k=cache_k,
            v=cache_v,
            k_cache=self.k_buffer[layer_id - self.start_layer].view(
                -1, self.head_num, self.page_size, self.head_dim
            ),
            v_cache=self.v_buffer[layer_id - self.start_layer].view(
                -1, self.head_num, self.page_size, self.v_head_dim
            ),
            slot_mapping=loc.to(torch.int32),
        )


class MLUMLATokenToKVPool(MLATokenToKVPool):
    """Token-linear latent storage; TMO consumes a zero-copy paged view."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device_index = torch.device(self.device).index
        if device_index is None:
            device_index = torch.mlu.current_device()
        self.device_core_count = get_device_core_count(device_index)

    def _create_buffers(self) -> None:
        if self.dtype != torch.bfloat16 or self.use_dsa:
            raise NotImplementedError("MLU MLA requires BF16 dense latent KV cache.")
        super()._create_buffers()

    def set_kv_buffer(
        self,
        layer: "RadixAttention",
        loc_info: "torch.Tensor | KVWriteLoc",
        cache_k: torch.Tensor,
        cache_v: torch.Tensor | None,
        layer_id_override: int | None = None,
    ) -> None:
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_physical_write_loc(loc_info, "set_kv_buffer (MLA)")
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (MLA)")
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        assert not self.dsa_kv_cache_store_fp8
        # No DCP-aware variant is possible: the two backends reaching this door
        # disagree on the loc space (flashinfer-MLA widened, Triton collapsed).
        assert (
            self.write_loc_is_dcp_resolved
            or self.dcp_replicated
            or not get_parallel().dcp_enabled
        ), (
            "MLATokenToKVPool.set_kv_buffer has no DCP-aware write path. Under "
            "--dcp-size > 1 the MLA write must go through set_mla_kv_buffer, "
            "whose kernel resolves the owner rule; reaching the combined-row "
            "door means an attention backend took a write path that never "
            "declared which loc space it emits."
        )
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)

        torch_mlu_ops.reshape_paged_cache(
            k=cache_k,
            v=None,
            k_cache=self.kv_buffer[layer_id - self.start_layer].view(
                -1, 1, self.page_size, self.kv_cache_dim
            ),
            v_cache=None,
            slot_mapping=loc.to(torch.int32),
        )

    def get_mla_kv_buffer(
        self,
        layer: "RadixAttention",
        loc: torch.Tensor,
        dst_dtype: torch.dtype | None = None,
        layer_id_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # get k nope and k rope from the kv buffer, and optionally cast them to dst_dtype.
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        kv_buffer = self.get_key_buffer(layer_id)
        dst_dtype = dst_dtype or self.dtype
        cache_k_nope = torch.empty(
            (loc.shape[0], 1, self.kv_lora_rank),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        if self.qk_rope_head_dim == 0:
            cache_k_rope = None
        else:
            cache_k_rope = torch.empty(
                (loc.shape[0], 1, self.qk_rope_head_dim),
                dtype=dst_dtype,
                device=kv_buffer.device,
            )
        get_mla_kv_buffer_mlu(
            kv_buffer,
            loc,
            cache_k_nope,
            cache_k_rope,
            core_count=self.device_core_count,
        )
        return cache_k_nope, cache_k_rope


class MLUDSATokenToKVPool(MLUMLATokenToKVPool, DSATokenToKVPool):
    """BF16 latent KV and BF16 index keys with shared slot/page allocation."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("dtype") != torch.bfloat16:
            raise NotImplementedError("MLU DSA requires BF16 KV cache.")
        if kwargs.get("index_kpool", 1) != 1:
            raise NotImplementedError("MLU DSA requires index_kpool=1.")
        super().__init__(*args, **kwargs)
        # Prepare the normalized rotation once, before any Indexer graph capture.
        matrix = torch.ones((1, 1), dtype=torch.bfloat16, device="cpu")
        while matrix.shape[0] < self.index_head_dim:
            matrix = torch.cat(
                (
                    torch.cat((matrix, matrix), dim=1),
                    torch.cat((matrix, -matrix), dim=1),
                ),
                dim=0,
            )
        matrix.mul_(self.index_head_dim**-0.5)
        self.indexer_hadamard_matrix = matrix.to(device=self.device).contiguous()

    @staticmethod
    def index_bytes_per_token_for(index_head_dim, use_fp4_indexer=False):
        if use_fp4_indexer:
            raise NotImplementedError("MLU DSA does not support FP4 index keys.")
        return index_head_dim * torch.bfloat16.itemsize

    def _create_buffers(self):
        # Bypass the dense-only MLU guard. The MLA constructor calls this once;
        # DSATokenToKVPool allocates index storage afterward.
        DSATokenToKVPool._create_buffers(self)

    def _create_index_key_cache(self):
        return MLUDSAIndexKeyCache(pool=self, index_buf_size=self.index_buf_size)

    def get_index_k_buffer(self, layer_id):
        return self.index_key_cache.get_local_buffer(layer_id).view(
            -1, 1, self.page_size, self.index_head_dim
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor | None,
    ) -> None:
        """Store unquantized BF16 index keys; no scale buffer is needed."""
        # Negative slots skip graph padding rows.
        torch_mlu_ops.reshape_paged_cache(
            k=index_k.unsqueeze(1).contiguous(),
            v=None,
            k_cache=self.get_index_k_buffer(layer_id),
            v_cache=None,
            slot_mapping=loc,
        )

    def get_device_pool_infos(self):
        # The shared descriptor currently labels DSA index pages as quantized.
        raise NotImplementedError("MLU BF16 DSA pool transfer is not supported yet.")


class MLUDSAIndexKeyCache(IndexKeyCache):
    """Reuse shared index-page ownership with the TMO BF16 storage ABI."""

    def get_local_buffer(self, layer_id):
        return super().get_local_buffer(layer_id).view(torch.bfloat16)

    def get_k_and_scale(
        self, layer_id, seq_lens, page_indices, seq_len_sum, max_seq_len
    ):
        lengths = seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else seq_lens
        if sum(lengths) != seq_len_sum or max(lengths, default=0) > max_seq_len:
            raise ValueError(
                "MLU indexer sequence lengths do not match cache metadata."
            )
        requests = self.prepare_gather(lengths, page_indices)
        return self.gather(layer_id, requests), None

    def prepare_gather(
        self, lengths: list[int], page_indices: torch.Tensor
    ) -> list[tuple[int, torch.Tensor]]:
        if len(page_indices) != len(lengths) or any(length < 0 for length in lengths):
            raise ValueError("MLU indexer page tables must cover every request.")
        page_size = self.pool.index_page_size
        requests = []
        for length, pages in zip(lengths, page_indices):
            count = (length + page_size - 1) // page_size
            if count > pages.numel():
                raise ValueError("MLU indexer page table is shorter than the sequence.")
            requests.append((length, pages[:count].long()))
        return requests

    def gather(
        self, layer_id: int, requests: list[tuple[int, torch.Tensor]]
    ) -> torch.Tensor:
        cache = self.pool.get_index_k_buffer(layer_id)
        head_dim = self.pool.index_head_dim
        if len(requests) == 1:
            length, pages = requests[0]
            return cache.index_select(0, pages).view(-1, head_dim)[:length]

        # Gather whole pages directly into packed K. The next request overwrites
        # the unused tail of the previous request's last page.
        page_size = self.pool.index_page_size
        total = sum(length for length, _ in requests)
        packed = cache.new_empty((total + page_size - 1, head_dim))
        offset = 0
        for length, pages in requests:
            out = packed.narrow(0, offset, pages.numel() * page_size)
            torch.index_select(cache, 0, pages, out=out.view(-1, *cache.shape[1:]))
            offset += length
        return packed[:total]

    def store_quantized(self, layer_id, loc, index_k, index_k_scale):
        raise NotImplementedError("MLU DSA stores unquantized BF16 index keys.")

    def move(self, tgt_loc, src_loc):
        for index, skip in enumerate(self.pool.skip_topk_layers):
            if not skip:
                cache = self.get_local_buffer(index + self.pool.start_layer).reshape(
                    -1, self.pool.index_head_dim
                )
                cache[tgt_loc.long()] = cache[src_loc.long()]
