"""Paged HND KV storage for Cambricon attention kernels."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.kernels.ops.kvcache.mla_buffer_mlu import get_mla_kv_buffer_mlu
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import KVScaleBuffers, KVScaleLayout
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import ceil_div
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.device import get_device_core_count
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc


class MLUMHATokenToKVPool(MHATokenToKVPool):
    """MLU paged HND storage with per-head INT8 data and scales."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("kv_cache_layout") not in (None, "hnd") or (
            envs.SGLANG_USE_HND_KVCACHE.is_set()
            and not envs.SGLANG_USE_HND_KVCACHE.get()
        ):
            raise NotImplementedError("MLU MHA cache requires HND layout.")
        kwargs["kv_cache_layout"] = "hnd"
        super().__init__(*args, **kwargs)

    def _create_buffers(self) -> None:
        if self.dtype not in (torch.float16, torch.bfloat16, torch.int8):
            raise NotImplementedError(
                "MLU MHA cache currently supports only torch.float16, "
                f"torch.bfloat16 and torch.int8, got dtype={self.dtype}."
            )
        if self.dtype == torch.int8 and self.head_dim != self.v_head_dim:
            raise NotImplementedError(
                "MLU int8 kv cache requires equal K and V head dimensions, "
                f"got head_dim={self.head_dim}, v_head_dim={self.v_head_dim}."
            )

        if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
            print_warning_once(
                "MLU KV-write OOB checks are skipped despite "
                "SGLANG_ENABLE_ASYNC_ASSERT=1: torch._assert_async falls back "
                "to CPU on MLU."
            )

        super()._create_buffers()

    def _create_buffers_normal(self) -> None:
        if self.dtype != torch.int8 or not self.layer_num:
            return super()._create_buffers_normal()

        self.k_buffer, self.v_buffer = [], []
        self.k_scale_buffer, self.v_scale_buffer = [], []
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # Each head packs K and its scales, then V and its scales.
            data_bytes, page_bytes = _int8_page_bytes(
                page_size=self.page_size, width=self.head_dim
            )
            shape = (self.num_pages, self.head_num, 2, page_bytes)
            for buffer in self._allocate_layer_buffers([shape] * self.layer_num):
                kv = buffer[..., :data_bytes].unflatten(
                    -1, (self.page_size, self.head_dim)
                )
                scales = buffer[..., data_bytes:].view(torch.float32)
                self.k_buffer.append(kv[:, :, 0])
                self.v_buffer.append(kv[:, :, 1])
                self.k_scale_buffer.append(scales[:, :, 0])
                self.v_scale_buffer.append(scales[:, :, 1])
            self.dq_k_buffer = torch.empty(
                (self.size, self.head_num, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.dq_v_buffer = torch.empty_like(self.dq_k_buffer)

    def _mha_scale_buffers(self) -> KVScaleBuffers | None:
        if self.k_scale_buffer is None:
            return None
        return KVScaleBuffers(
            k=tuple(self.k_scale_buffer),
            v=tuple(self.v_scale_buffer),
            layout=KVScaleLayout.PAGED_PER_TOKEN_HEAD,
        )

    def get_kv_scale_buf_infos(self):
        if self.dtype == torch.int8:
            raise NotImplementedError(
                "MLU packed INT8 KV scales cannot be exported as contiguous buffers."
            )
        return super().get_kv_scale_buf_infos()

    def get_kv_scale_buffer(self, layer_id: int):
        index = layer_id - self.start_layer
        return self.k_scale_buffer[index], self.v_scale_buffer[index]

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        if self.dtype != torch.int8 or not self.layer_num:
            return super().move_kv_cache(tgt_loc, src_loc)
        _move_int8_kv_cache(
            tgt_loc=tgt_loc,
            src_loc=src_loc,
            size_limit=self.size + self.page_size,
            k_buffer=self.k_buffer,
            k_scales=self.k_scale_buffer,
            v_buffer=self.v_buffer,
            v_scales=self.v_scale_buffer,
        )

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
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        index = layer_id - self.start_layer
        k_cache = self.k_buffer[index]
        v_cache = self.v_buffer[index]

        if self.dtype == torch.int8:
            torch_mlu_ops.quant_to_paged_cache(
                k=cache_k,
                v=cache_v,
                k_cache=k_cache,
                v_cache=v_cache,
                k_cache_quant_scale=self.k_scale_buffer[index],
                v_cache_quant_scale=self.v_scale_buffer[index],
                slot_mapping=loc.reshape(-1).to(torch.int32),
            )
            return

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

        torch_mlu_ops.reshape_paged_cache(
            k=cache_k,
            v=cache_v,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=loc.to(torch.int32),
        )


class MLUMLATokenToKVPool(MLATokenToKVPool):
    """Dense MLA storage with token-linear BF16 rows or packed INT8 pages."""

    def __init__(self, *args, **kwargs):
        self.dq_kv_buffer = None
        super().__init__(*args, **kwargs)
        device_index = torch.device(self.device).index
        if device_index is None:
            device_index = torch.mlu.current_device()
        self.device_core_count = get_device_core_count(device_index)

    def _create_buffers(self) -> None:
        if self.dtype not in (torch.bfloat16, torch.int8) or self.use_dsa:
            raise NotImplementedError(
                "MLU MLA requires a dense latent kv cache in bf16 or int8."
            )
        if self.dtype != torch.int8 or not self.layer_num:
            return super()._create_buffers()

        self.kv_buffer, self.kv_scale_buffer = [], []
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            data_bytes, page_bytes = _int8_page_bytes(
                page_size=self.page_size, width=self.kv_cache_dim
            )
            for i in range(self.layer_num):
                num_pages = ceil_div(self.layer_buffer_rows(i), self.page_size)
                buffer = torch.zeros(
                    (num_pages, 1, page_bytes),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                kv = buffer[..., :data_bytes].unflatten(
                    -1, (self.page_size, self.kv_cache_dim)
                )
                scales = buffer[..., data_bytes:].view(torch.float32)
                self.kv_buffer.append(kv)
                self.kv_scale_buffer.append(scales)
            self.dq_kv_buffer = torch.empty(
                (self.size, 1, self.kv_cache_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )

    def get_dequant_workspace(self) -> tuple[torch.Tensor, None]:
        if self.dq_kv_buffer is None:
            raise RuntimeError(
                "Dequant workspace requested from an MLA pool without dequant buffers."
            )
        return self.dq_kv_buffer, None

    def get_kv_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.kv_scale_buffer[layer_id - self.start_layer]

    def _require_token_linear_cache(self, operation: str) -> None:
        if self.kv_scale_buffer is not None:
            raise NotImplementedError(
                f"MLU MLA {operation} does not support packed INT8 KV pages."
            )

    def get_contiguous_buf_infos(self):
        self._require_token_linear_cache("PD transfer")
        return super().get_contiguous_buf_infos()

    def get_device_pool_infos(self):
        self._require_token_linear_cache("get_device_pool_infos")
        return super().get_device_pool_infos()

    def get_cpu_copy(self, *args, **kwargs):
        self._require_token_linear_cache("CPU backup")
        return super().get_cpu_copy(*args, **kwargs)

    def load_cpu_copy(self, *args, **kwargs):
        self._require_token_linear_cache("CPU restore")
        return super().load_cpu_copy(*args, **kwargs)

    def gather_kv_latent(
        self, layer_id: int, loc: torch.Tensor, dst_dtype: torch.dtype
    ):
        self._require_token_linear_cache("gather_kv_latent")
        return super().gather_kv_latent(layer_id=layer_id, loc=loc, dst_dtype=dst_dtype)

    def get_kv_size_bytes(self) -> int:
        size = super().get_kv_size_bytes()
        if self.kv_scale_buffer is not None:
            size += sum(scale.nbytes for scale in self.kv_scale_buffer)
            size += self.dq_kv_buffer.nbytes
        return size

    def _clear_buffers(self) -> None:
        super()._clear_buffers()
        self.kv_scale_buffer = None
        self.dq_kv_buffer = None

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        if self.kv_scale_buffer is None:
            return super().move_kv_cache(tgt_loc, src_loc)
        _move_int8_kv_cache(
            tgt_loc=tgt_loc,
            src_loc=src_loc,
            size_limit=self.size + self.page_size,
            k_buffer=self.kv_buffer,
            k_scales=self.kv_scale_buffer,
        )

    def set_mla_kv_buffer(
        self,
        layer: "RadixAttention",
        loc_info: "torch.Tensor | KVWriteLoc",
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor | None,
        layer_id_override: int | None = None,
    ) -> None:
        if self.dtype != torch.int8:
            return super().set_mla_kv_buffer(
                layer, loc_info, cache_k_nope, cache_k_rope, layer_id_override
            )
        latent = cache_k_nope
        if self.qk_rope_head_dim:
            latent = torch.cat((cache_k_nope, cache_k_rope), dim=-1)
        self.set_kv_buffer(layer, loc_info, latent, None, layer_id_override)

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
        cache = self.kv_buffer[layer_id - self.start_layer].view(
            -1, 1, self.page_size, self.kv_cache_dim
        )
        if self.dtype == torch.int8:
            torch_mlu_ops.quant_to_paged_cache(
                k=cache_k.reshape(-1, 1, self.kv_cache_dim),
                v=None,
                k_cache=cache,
                v_cache=None,
                k_cache_quant_scale=self.get_kv_scale_buffer(layer_id),
                v_cache_quant_scale=None,
                slot_mapping=loc.reshape(-1).to(torch.int32),
            )
            return
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)

        torch_mlu_ops.reshape_paged_cache(
            k=cache_k,
            v=None,
            k_cache=cache,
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
        """Gather latent KV and RoPE in the requested dtype.

        For an int8 cache, FP16 and BF16 outputs share the pool's workspace
        and are overwritten by the next dequantization.
        """
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        kv_buffer = self.get_key_buffer(layer_id)
        dst_dtype = dst_dtype or torch.bfloat16
        loc = loc.reshape(-1).contiguous()
        num_tokens = loc.numel()
        cache_k_rope = None
        workspace = self.dq_kv_buffer
        if workspace is not None and dst_dtype in (torch.float16, torch.bfloat16):
            if num_tokens > self.size:
                raise ValueError(
                    f"MLA gather needs {num_tokens} rows, but the dequantization "
                    f"workspace holds {self.size}."
                )
            # Split flat storage so both projection inputs are contiguous.
            workspace = workspace[:num_tokens].view(dst_dtype).flatten()
            split = num_tokens * self.kv_lora_rank
            cache_k_nope = workspace[:split].view(num_tokens, 1, self.kv_lora_rank)
            if self.qk_rope_head_dim:
                cache_k_rope = workspace[split:].view(
                    num_tokens, 1, self.qk_rope_head_dim
                )
        else:
            cache_k_nope = kv_buffer.new_empty(
                (num_tokens, 1, self.kv_lora_rank), dtype=dst_dtype
            )
            if self.qk_rope_head_dim:
                cache_k_rope = kv_buffer.new_empty(
                    (num_tokens, 1, self.qk_rope_head_dim), dtype=dst_dtype
                )
        scale = None
        if self.kv_scale_buffer is not None:
            scale = self.kv_scale_buffer[layer_id - self.start_layer]
        get_mla_kv_buffer_mlu(
            kv_buffer,
            loc,
            cache_k_nope,
            cache_k_rope,
            core_count=self.device_core_count,
            scale=scale,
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


def _int8_page_bytes(page_size: int, width: int) -> tuple[int, int]:
    """Return the FP32 scale offset and total bytes per head for K, V, or latent KV."""
    data_bytes = page_size * width
    if data_bytes % torch.float32.itemsize:
        raise ValueError(
            "MLU INT8 KV cache requires page_size * width to be divisible "
            f"by {torch.float32.itemsize} for FP32 scales, got {data_bytes}."
        )
    return data_bytes, data_bytes + page_size * torch.float32.itemsize


def _move_int8_kv_cache(
    tgt_loc: torch.Tensor,
    src_loc: torch.Tensor,
    *,
    size_limit: int,
    k_buffer: list[torch.Tensor],
    k_scales: list[torch.Tensor],
    v_buffer: list[torch.Tensor] | None = None,
    v_scales: list[torch.Tensor] | None = None,
) -> None:
    if tgt_loc.numel() == 0:
        return

    maybe_detect_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc")
    maybe_detect_oob(src_loc, 0, size_limit, "move_kv_cache src_loc")
    device = k_buffer[0].device
    src = src_loc.reshape(-1).to(device=device, dtype=torch.int32).contiguous()
    dst = tgt_loc.reshape(-1).to(device=device, dtype=torch.int32).contiguous()

    for keys, values, width in (
        (k_buffer, v_buffer, k_buffer[0].shape[-1]),
        (k_scales, v_scales, 1),
    ):
        k = keys[0].new_empty((src.numel(), keys[0].shape[1], width))
        v = torch.empty_like(k) if values is not None else None
        for i, k_cache in enumerate(keys):
            if k_cache.shape[0] == 0:
                continue
            v_cache = values[i] if values is not None else None
            if k_cache.ndim == 3:  # One FP32 scale per token and head.
                k_cache = k_cache.unsqueeze(-1)
                if v_cache is not None:
                    v_cache = v_cache.unsqueeze(-1)

            # Gather first so overlapping destinations cannot overwrite unread rows.
            torch_mlu_ops.reshape_paged_cache(
                k=k,
                v=v,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_mapping=src,
                direction=True,
            )
            torch_mlu_ops.reshape_paged_cache(
                k=k,
                v=v,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_mapping=dst,
                direction=False,
            )
