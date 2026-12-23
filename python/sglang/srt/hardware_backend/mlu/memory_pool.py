"""Paged HND KV storage for Cambricon attention kernels."""

from typing import TYPE_CHECKING

import torch
import torch_mlu_ops

from sglang.kernels.ops.kvcache.mla_buffer_mlu import get_mla_kv_buffer_mlu
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import KVScaleBuffers, KVScaleLayout
from sglang.srt.mem_cache.memory_pool import (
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
        if self.dtype == torch.int8 and self.layer_num:
            with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                self.k_scale_buffer = [
                    buf.new_zeros(buf.shape[:-1], dtype=torch.float32)
                    for buf in self.k_buffer
                ]
                self.v_scale_buffer = [torch.zeros_like(s) for s in self.k_scale_buffer]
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
        buffers = self.k_scale_buffer + self.v_scale_buffer
        return (
            [buf.data_ptr() for buf in buffers],
            [buf.nbytes for buf in buffers],
            [buf[0].nbytes for buf in buffers],
        )

    def get_kv_scale_buffer(self, layer_id: int):
        index = layer_id - self.start_layer
        return self.k_scale_buffer[index], self.v_scale_buffer[index]

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        super().move_kv_cache(tgt_loc, src_loc)
        if self.dtype == torch.int8 and self.layer_num:
            pages_t, offs_t = tgt_loc // self.page_size, tgt_loc % self.page_size
            pages_s, offs_s = src_loc // self.page_size, src_loc % self.page_size
            for scale in self.k_scale_buffer + self.v_scale_buffer:
                scale[pages_t, :, offs_t] = scale[pages_s, :, offs_s]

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
    """Token-linear latent storage with a zero-copy paged view."""

    def __init__(self, *args, **kwargs):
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
        super()._create_buffers()
        self.dq_kv_buffer = None
        if self.dtype == torch.int8 and self.layer_num:
            with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                self.kv_scale_buffer = [
                    buf.new_zeros(buf.shape[0], dtype=torch.float32)
                    for buf in self.kv_buffer
                ]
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
        return self.kv_scale_buffer[layer_id - self.start_layer].view(
            -1, 1, self.page_size
        )

    def get_contiguous_buf_infos(self):
        if self.kv_scale_buffer is not None:
            raise NotImplementedError(
                "MLU MLA PD transfer does not support separate KV scales."
            )
        return super().get_contiguous_buf_infos()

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
        super().move_kv_cache(tgt_loc, src_loc)
        if self.kv_scale_buffer is not None:
            tgt_loc, src_loc = tgt_loc.view(-1), src_loc.view(-1)
            for scale in self.kv_scale_buffer:
                scale[tgt_loc] = scale[src_loc]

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
