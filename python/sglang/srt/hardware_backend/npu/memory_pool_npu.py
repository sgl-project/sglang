import logging
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.kv_capability import (
    DSA_KV_QUANT_BLOCK_SIZE,
    DSA_MXFP4_BLOCK_SIZE,
    PackedQuantKvCapability,
    mxfp4_dsa_row_bytes,
    resolve_npu_kv_capability,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.dcp.layout import localize_dcp_indices
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
    QUANT_MODE_TOKEN_INT8,
)
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKOnlyPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
    get_tensor_size_bytes,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils import get_bool_env_var
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.device import is_npu

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_pool import (
        HostKVPool,
    )
    from sglang.srt.layers.radix_attention import RadixAttention

if is_npu():
    import torch_npu
    from sgl_kernel_npu.operators import mem_cache
    from sgl_kernel_npu.operators.mem_cache import (
        reshape_and_cache,
        scatter_nd_update_,
        scatter_pa_kv_cache,
    )
    from sgl_kernel_npu.operators.quant import dynamic_quant

    store_kv_cache_prefix_valid = getattr(
        mem_cache, "store_kv_cache_prefix_valid", None
    )
else:
    store_kv_cache_prefix_valid = None


def pack_dsa_quant_kv_cache(
    cache_k,
    cache_v,
    *,
    kv_lora_rank,
    qk_rope_head_dim,
    quant_block_size,
    dtype,
    is_mxfp4=False,
):
    latent = cache_k.reshape(-1, kv_lora_rank)
    rows = latent.shape[0]
    rope = (
        cache_v.to(torch.bfloat16)
        .reshape(rows, qk_rope_head_dim)
        .contiguous()
        .view(torch.uint8)
    )
    if is_mxfp4:
        # C4: packed E2M1 latent | E8M0 scales | BF16 RoPE.
        data, scales = torch_npu.npu_dynamic_mx_quant(
            latent.contiguous(),
            dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=quant_block_size,
        )
        return torch.cat(
            (
                data.view(torch.uint8),
                scales.view(torch.uint8).reshape(
                    rows, kv_lora_rank // quant_block_size
                ),
                rope,
            ),
            dim=-1,
        )

    quantized, scale = dynamic_quant(
        latent.reshape(-1, quant_block_size), dst_type=dtype
    )
    # Opaque record: quantized latent | rope BF16 bytes | per-tile FP32 scales.
    packed = torch.cat(
        (
            quantized.reshape(rows, kv_lora_rank).view(torch.uint8),
            rope,
            scale.to(torch.float32)
            .reshape(rows, kv_lora_rank // quant_block_size)
            .contiguous()
            .view(torch.uint8),
        ),
        dim=-1,
    )
    return packed.view(dtype)


def _mla_fia_nz_scatter_indices(
    loc: torch.Tensor, head_dim: int, page_size: int, tile_size: int = 16
) -> torch.Tensor:
    """Return physical rows for token-wise writes into an MLA NZ cache.

    The storage allocation remains page-major ``[page, slot, 1, D]`` for
    transfer and bookkeeping compatibility. FIA reads that storage as
    ``[page, 1, D / tile_size, page_size, tile_size]``. A token-major scatter would therefore
    write the wrong physical rows, so every logical token expands to its
    ``D / tile_size`` NZ tiles.
    """
    if head_dim % tile_size:
        raise ValueError(
            f"FIA NZ MLA cache requires a head dimension divisible by {tile_size}, "
            f"got {head_dim}."
        )
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}.")

    num_tiles = head_dim // tile_size
    page = torch.div(loc, page_size, rounding_mode="floor")
    slot = torch.remainder(loc, page_size)
    tiles = torch.arange(num_tiles, dtype=loc.dtype, device=loc.device)
    # Flatten [token, tile] in the same order as source.view(T, tiles, tile_size).
    rows = ((page[:, None] * num_tiles + tiles) * page_size) + slot[:, None]
    return rows.reshape(-1, 1)


def _init_npu_conv_state(
    conv_state_in,
    conv_state_shape,
    speculative_num_draft_tokens: Optional[int] = None,
    is_kda: bool = False,
):
    extra_conv_len = 0
    if speculative_num_draft_tokens is not None:
        extra_conv_len = speculative_num_draft_tokens - 1

    # Both KDA and Mamba/GDN NPU conv states use the unified
    # [layers, pool, window, channels] layout. KDA shapes arrive as
    # (window, channels) while Mamba/GDN shapes arrive as (channels, window);
    # resolve the correct axis ordering and extend the window by
    # speculative_num_draft_tokens - 1 so that verify can write all draft
    # token conv states directly into conv_states (GDN rollback scheme).
    conv_state = [
        torch.zeros(
            size=(
                conv_state_in.shape[0],
                conv_state_in.shape[1],
                (conv_shape[0] if is_kda else conv_shape[1]) + extra_conv_len,
                conv_shape[1] if is_kda else conv_shape[0],
            ),
            dtype=conv_state_in.dtype,
            device=conv_state_in.device,
        )
        for conv_shape in conv_state_shape
    ]
    return conv_state


def _prefix_kv_rows(x: torch.Tensor, rows: int, heads: int, dim: int) -> torch.Tensor:
    # Triton accepts strided rows, but each head must be packed within a row.
    x = x.reshape(rows, heads, dim)
    if x.stride()[-2:] != (dim, 1):
        return x.clone(memory_format=torch.contiguous_format)
    return x


class NPUMHATokenToKVPool(MHATokenToKVPool):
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
        v_head_dim: Optional[int] = None,
        swa_head_num: Optional[int] = None,
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        enable_alt_stream: bool = True,
        enable_kv_cache_copy: bool = False,
        modelslim_cache_layout=None,
        is_draft_worker: bool = False,
        **kwargs,
    ):
        self.is_modelslim_mxfp8 = (
            modelslim_cache_layout is not None
            and modelslim_cache_layout.layout == "gqa_mxfp8"
        )
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")
        if self.is_modelslim_mxfp8:
            head_num = modelslim_cache_layout.local_kv_heads
            head_dim = modelslim_cache_layout.key_head_dim
            v_head_dim = modelslim_cache_layout.value_head_dim
        self.use_scatter_pa_kv_cache = envs.SGLANG_NPU_USE_SCATTER_PA_KV_CACHE.get()
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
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
            **kwargs,
        )

    def _create_buffers(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # [size, head_num, head_dim] for each layer
            # The padded slot 0 is used for writing dummy outputs from padded tokens.
            # Continuous memory improves the efficiency of Ascend`s transmission backend,
            # while other backends remain unchanged.
            # FIA exposes the KV cache as per-layer Python views so graph
            # capture does not retain the full multi-layer tensor. HiCache's
            # NPU exchange operator still requires the original contiguous
            # [layer, page, token, head, dim] allocation.
            self._hicache_k_buffer = torch.zeros(
                (
                    self.layer_num,
                    self.size // self.page_size + 1,
                    self.page_size,
                    self.head_num,
                    self.head_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )
            self._hicache_v_buffer = torch.zeros(
                (
                    self.layer_num,
                    self.size // self.page_size + 1,
                    self.page_size,
                    self.head_num,
                    self.v_head_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )
            # Keep a reference to the contiguous tensor for HiCache
            # D2H/H2D transfers (transfer_kv_dim_exchange expects a
            # tensor, not the per-layer list used in FIA mode below).
            self.k_buffer_tensor = self._hicache_k_buffer
            self.v_buffer_tensor = self._hicache_v_buffer

            self.k_buffer = self._hicache_k_buffer
            self.v_buffer = self._hicache_v_buffer

            if self.use_fia:
                # Use per-layer Python lists to avoid torch.compile capturing
                # the entire multi-layer tensor (OOM during graph capture).
                # Each layer view: [P*ps, 1, H, D], sharing the contiguous
                # storage allocated above.
                self.k_buffer = [
                    self._hicache_k_buffer[i].view(-1, 1, self.head_num, self.head_dim)
                    for i in range(self.layer_num)
                ]
                self.v_buffer = [
                    self._hicache_v_buffer[i].view(
                        -1, 1, self.head_num, self.v_head_dim
                    )
                    for i in range(self.layer_num)
                ]

            if self.is_modelslim_mxfp8:
                self._mxfp8_scales_initialized = False
                if not self.use_fia:
                    self.k_buffer = list(self.k_buffer.unbind(0))
                    self.v_buffer = list(self.v_buffer.unbind(0))
                pages = self.size // self.page_size + 1
                shape = (self.layer_num, pages, self.page_size, self.head_num)
                # QFA uses PA_BBND, with pairs of per-32 UE8M0 scales.
                self._hicache_k_scale_buffer = torch.full(
                    (*shape, self.head_dim // 64, 2),
                    127,
                    dtype=torch.uint8,
                    device=self.device,
                )
                self.k_scale_buffer = list(self._hicache_k_scale_buffer.unbind(0))
                # With None, HiCache falls back to get_kv_size_bytes(), counting NPU-only static V scales.
                self.host_capacity_bytes = (
                    self._hicache_k_buffer.nbytes
                    + self._hicache_v_buffer.nbytes
                    + self._hicache_k_scale_buffer.nbytes
                )
                self.v_scale_buffer = list(
                    torch.empty(
                        (
                            self.layer_num,
                            pages,
                            self.page_size // 64,
                            self.head_num,
                            self.v_head_dim,
                            2,
                        ),
                        dtype=torch.uint8,
                        device=self.device,
                    ).unbind(0)
                )

    def get_hicache_transfer_buffers(self):
        """Return contiguous all-layer KV tensors for NPU HiCache IO."""
        return self._hicache_k_buffer, self._hicache_v_buffer

    def _mha_buffer_info(self):
        from sglang.srt.mem_cache.device_pool_info import (
            KVBufferLayout,
            KVBuffers,
            KVScaleBuffers,
            KVScaleLayout,
            MHABufferInfo,
        )

        scales = None
        if self.is_modelslim_mxfp8:
            scales = KVScaleBuffers(
                k=self._hicache_k_scale_buffer,
                v=tuple(self.v_scale_buffer),
                layout=KVScaleLayout.MXFP8_MODELSLIM_K_DYNAMIC_V_PER_CHANNEL,
            )
        return MHABufferInfo(
            buffers=KVBuffers(
                k=tuple(self.k_buffer),
                v=tuple(self.v_buffer),
                k_data_ptrs=None,
                v_data_ptrs=None,
                layout=KVBufferLayout.PAGED_NHD,
            ),
            page_size=self.page_size,
            head_num=self.row_dim // self.head_dim
            if self.head_dim == self.v_head_dim
            else self.head_num,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            dtype=self.store_dtype,
            # self.device is the bare backend name; tensors carry the rank index.
            device=self._hicache_k_buffer.device,
            scales=scales,
            transfer_buffers=self.get_hicache_transfer_buffers,
        )

    def _init_kv_copy_and_warmup(self):
        # implementation relies on self.data_strides / self.data_ptrs, which the
        # NPU paged buffer layout never builds.
        self._kv_copy_config = None

    def _move_kv_cache_impl(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Compact accepted tree nodes in the NPU page-major allocation.

        Snapshot sources before writing: a branch can move into slots occupied
        by other source nodes. The CUDA pointer-copy kernel cannot address this
        layout, and token indices must span page and slot axes together.
        """
        if self._hicache_k_buffer.dtype in (torch.float16, torch.bfloat16):
            from sgl_kernel_npu.operators.mem_cache import move_kv_cache_rows

            move_kv_cache_rows(
                self._hicache_k_buffer, self._hicache_v_buffer, tgt_loc, src_loc
            )
            return
        if tgt_loc.numel() == 0:
            return
        keys = self._hicache_k_buffer.flatten(1, 2)
        values = self._hicache_v_buffer.flatten(1, 2)
        keys.index_copy_(1, tgt_loc, keys.index_select(1, src_loc))
        values.index_copy_(1, tgt_loc, values.index_select(1, src_loc))

    def get_kv_scale_buffer(self, layer_id: int):
        local_layer = layer_id - self.start_layer
        return self.k_scale_buffer[local_layer], self.v_scale_buffer[local_layer]

    # for disagg
    def get_contiguous_buf_infos(self):
        # layer_num x [seq_len, head_num, head_dim]
        # layer_num x [page_num, page_size, head_num, head_dim]
        kv_data_ptrs = [
            self.get_key_buffer(i).data_ptr()
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ] + [
            self.get_value_buffer(i).data_ptr()
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ]
        kv_data_lens = [
            self.get_key_buffer(i).nbytes
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ] + [
            self.get_value_buffer(i).nbytes
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ]
        if self.use_fia:
            kv_item_lens = [
                self.get_key_buffer(i)[0].nbytes * self.page_size
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ] + [
                self.get_value_buffer(i)[0].nbytes * self.page_size
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ]
        else:
            kv_item_lens = [
                self.get_key_buffer(i)[0].nbytes
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ] + [
                self.get_value_buffer(i)[0].nbytes
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ]
        return kv_data_ptrs, kv_data_lens, kv_item_lens

    def get_kv_scale_buf_infos(self):
        """Expose dynamic K scales for PD; V scales are initialized from weights."""
        buffers = self.k_scale_buffer
        return (
            [buffer.data_ptr() for buffer in buffers],
            [buffer.nbytes for buffer in buffers],
            [buffer[0].nbytes for buffer in buffers],
        )

    def set_kv_buffer(
        self,
        layer: "RadixAttention",
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id
        if self.is_modelslim_mxfp8:
            cache_k, cache_v, k_scale = layer.scheme.quantize_cache(cache_k, cache_v)
        elif cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k.div_(k_scale)
            if v_scale is not None:
                cache_v.div_(v_scale)
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        # Both FIA and paged-attention buffers share the same physical layout.
        # Opt in at pool initialization, keeping environment reads outside graph
        # capture. Otherwise retain the original writers and their memory usage.
        from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

        use_scatter_pa = (
            self.use_scatter_pa_kv_cache
            and callable(getattr(torch_npu, "npu_scatter_pa_kv_cache", None))
            and is_npu_op_supported(scatter_pa_kv_cache)
            and self.store_dtype in (torch.float16, torch.bfloat16, torch.int8)
        )
        if self.use_fia or use_scatter_pa or self.is_modelslim_mxfp8:
            k_buffer_layer = self.k_buffer[layer_id - self.start_layer]
            v_buffer_layer = self.v_buffer[layer_id - self.start_layer]
            num_rows = loc.numel()
            expected_k_numel = num_rows * self.head_num * self.head_dim
            expected_v_numel = num_rows * self.head_num * self.v_head_dim
            if (
                cache_k.numel() != expected_k_numel
                or cache_v.numel() != expected_v_numel
            ):
                raise ValueError(
                    "NPU KV scatter row mismatch: "
                    f"loc_rows={num_rows}, cache_k_shape={tuple(cache_k.shape)}, "
                    f"cache_v_shape={tuple(cache_v.shape)}, "
                    f"head_num={self.head_num}, head_dim={self.head_dim}, "
                    f"v_head_dim={self.v_head_dim}."
                )

            if num_rows == 0:
                return

            if use_scatter_pa:
                scatter_pa_kv_cache(
                    cache_k.contiguous().view(num_rows, self.head_num, self.head_dim),
                    cache_v.contiguous().view(num_rows, self.head_num, self.v_head_dim),
                    k_buffer_layer.view(
                        -1, self.page_size, self.head_num, self.head_dim
                    ),
                    v_buffer_layer.view(
                        -1, self.page_size, self.head_num, self.v_head_dim
                    ),
                    loc.reshape(-1).to(torch.int32).contiguous(),
                    cache_mode="Norm",
                )
            elif (
                not self.is_modelslim_mxfp8
                and self.head_dim == self.v_head_dim
                and self.store_dtype in (torch.float16, torch.bfloat16)
                and hasattr(torch_npu, "_npu_reshape_and_cache")
            ):
                # FIA exposes per-layer [P*ps, 1, H, D] views over the same
                # [P, ps, H, D] physical storage as paged attention. Route
                # symmetric FP16/BF16 writes through fused _npu_reshape_and_cache
                # instead of two separate npu_scatter_nd_update_ launches.
                loc_i32 = (
                    loc.reshape(-1)
                    if loc.dtype == torch.int32
                    else loc.reshape(-1).to(torch.int32)
                )
                torch_npu._npu_reshape_and_cache(
                    key=cache_k.contiguous().view(
                        num_rows, self.head_num, self.head_dim
                    ),
                    value=cache_v.contiguous().view(
                        num_rows, self.head_num, self.v_head_dim
                    ),
                    key_cache=k_buffer_layer.view(
                        -1, self.page_size, self.head_num, self.head_dim
                    ),
                    value_cache=v_buffer_layer.view(
                        -1, self.page_size, self.head_num, self.v_head_dim
                    ),
                    slot_indices=loc_i32.contiguous(),
                )
            else:
                # aclnnScatterNdUpdate on the deployed CANN rejects the otherwise
                # valid 4-D [slot, 1, head, dim] update during tiling. Flatten only
                # the singleton FIA layout axis and scatter through an equivalent
                # 3-D view; the underlying KV storage and attention layout stay
                # unchanged.
                loc_indices = loc.contiguous().view(-1, 1)
                scatter_nd_update_(
                    k_buffer_layer.view(-1, self.head_num, self.head_dim),
                    loc_indices,
                    cache_k.contiguous().view(num_rows, self.head_num, self.head_dim),
                )
                scatter_nd_update_(
                    v_buffer_layer.view(-1, self.head_num, self.v_head_dim),
                    loc_indices,
                    cache_v.contiguous().view(num_rows, self.head_num, self.v_head_dim),
                )
                if self.is_modelslim_mxfp8:
                    scatter_nd_update_(
                        self.k_scale_buffer[layer_id - self.start_layer].view(
                            -1, self.head_num, self.head_dim // 32
                        ),
                        loc_indices,
                        k_scale.contiguous().view(
                            num_rows, self.head_num, self.head_dim // 32
                        ),
                    )
        else:
            loc = loc.to(torch.int32)
            reshape_and_cache(
                key=cache_k,
                value=cache_v,
                key_cache=self.k_buffer[layer_id - self.start_layer].view(
                    -1, self.page_size, self.head_num, self.head_dim
                ),
                value_cache=self.v_buffer[layer_id - self.start_layer].view(
                    -1, self.page_size, self.head_num, self.v_head_dim
                ),
                slot_indices=loc,
            )

    def set_kv_buffer_prefix_valid(
        self,
        layer: "RadixAttention",
        loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        # ModelSlim MXFP8 also writes a dynamic K scale for every group.
        if self.is_modelslim_mxfp8 or store_kv_cache_prefix_valid is None:
            return super().set_kv_buffer_prefix_valid(
                layer,
                loc_2d,
                commit_lens,
                cache_k,
                cache_v,
                k_scale,
                v_scale,
                layer_id_override,
            )

        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id
        if loc_2d.ndim != 2:
            raise ValueError(f"loc_2d must be rank-2, got {tuple(loc_2d.shape)}")

        num_rows = loc_2d.numel()
        if (
            cache_k.numel() != num_rows * self.head_num * self.head_dim
            or cache_v.numel() != num_rows * self.head_num * self.v_head_dim
        ):
            raise ValueError(
                "dense NPU KV rows must match loc_2d size: "
                f"cache_k={tuple(cache_k.shape)}, cache_v={tuple(cache_v.shape)}, "
                f"loc_2d={tuple(loc_2d.shape)}"
            )

        if cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k = cache_k / k_scale
            if v_scale is not None:
                cache_v = cache_v / v_scale
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k = cache_k.contiguous().view(self.store_dtype)
            cache_v = cache_v.contiguous().view(self.store_dtype)

        k_buffer_layer = self.k_buffer[layer_id - self.start_layer]
        v_buffer_layer = self.v_buffer[layer_id - self.start_layer]
        if loc_2d.device != k_buffer_layer.device:
            loc_2d = loc_2d.to(device=k_buffer_layer.device, non_blocking=True)
        if commit_lens.device != k_buffer_layer.device:
            commit_lens = commit_lens.to(
                device=k_buffer_layer.device, non_blocking=True
            )

        store_kv_cache_prefix_valid(
            k_buffer_layer.view(-1, self.head_num, self.head_dim),
            v_buffer_layer.view(-1, self.head_num, self.v_head_dim),
            _prefix_kv_rows(cache_k, num_rows, self.head_num, self.head_dim),
            _prefix_kv_rows(cache_v, num_rows, self.head_num, self.v_head_dim),
            loc_2d,
            commit_lens,
        )

    def _chunk_copy_npu_to_cpu(self, buf_of_layers, indices):
        chunk_size = self.cpu_offloading_chunk_size
        out = []
        for tensors_per_layer in buf_of_layers:  # [k_buf, v_buf]
            layer_chunks = []
            for i in range(0, len(indices), chunk_size):
                ci = indices[i : i + chunk_size]
                layer_chunks.append(
                    [
                        t[ci].to("cpu", non_blocking=True)
                        for t in tensors_per_layer
                        if t is not None
                    ]
                )
            out.append(layer_chunks)
        return out

    # Parent MHATokenToKVPool.get_cpu_copy / load_cpu_copy use
    # `self.k_buffer[layer_id][chunk_indices]` which indexes the first dim.
    # NPUMHATokenToKVPool stores buffers as
    #   (num_pages, page_size, head_num, head_dim)            # use_fia=False
    #   (num_pages*page_size, 1, head_num, head_dim)          # use_fia=True
    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        torch.npu.synchronize()
        buf_of_layers = []
        for local_layer_id in range(self.layer_num):
            k_layer = self.k_buffer[local_layer_id].view(
                -1, self.head_num, self.head_dim
            )
            v_layer = self.v_buffer[local_layer_id].view(
                -1, self.head_num, self.head_dim
            )
            buf_of_layers.append([k_layer, v_layer])
        kv_cache_cpu = self._chunk_copy_npu_to_cpu(buf_of_layers, indices)
        torch.npu.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        torch.npu.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):
            k_layer = self.k_buffer[local_layer_id].view(
                -1, self.head_num, self.head_dim
            )
            v_layer = self.v_buffer[local_layer_id].view(
                -1, self.head_num, self.head_dim
            )
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                k_cpu, v_cpu = (
                    kv_cache_cpu[local_layer_id][i // chunk_size][0],
                    kv_cache_cpu[local_layer_id][i // chunk_size][1],
                )
                assert k_cpu.shape[0] == v_cpu.shape[0] == len(chunk_indices)
                k_layer[chunk_indices] = k_cpu.to(k_layer.device, non_blocking=True)
                v_layer[chunk_indices] = v_cpu.to(v_layer.device, non_blocking=True)
        torch.npu.synchronize()


class NPUMHATokenToKOnlyPool(MHATokenToKOnlyPool):
    """NPU paged K-only cache used by MiniMax sparse index-only layers."""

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
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
    ):
        self.use_fia = get_bool_env_var("ASCEND_USE_FIA", "False")
        super(MHATokenToKOnlyPool, self).__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            start_layer=start_layer,
            end_layer=end_layer,
        )
        self.model_layer_ids = tuple(
            range(self.start_layer, self.start_layer + self.layer_num)
        )
        self.head_num = head_num
        self.head_dim = head_dim

        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.k_buffer = torch.zeros(
                (
                    self.layer_num,
                    self.size // self.page_size + 1,
                    self.page_size,
                    self.head_num,
                    self.head_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )
            # Keep a reference to the contiguous tensor for HiCache
            # D2H/H2D transfers (transfer_kv_dim_exchange expects a
            # tensor, not the per-layer list used in FIA mode below).
            self.k_buffer_tensor = self.k_buffer
            if self.use_fia:
                self.k_buffer = [
                    self.k_buffer[i].view(-1, 1, self.head_num, self.head_dim)
                    for i in range(self.layer_num)
                ]

        self._finalize_allocation_log(size)

    def _get_key_buffer(self, layer_id: int):
        k_buffer = self.k_buffer[layer_id - self.start_layer]
        if self.store_dtype != self.dtype:
            return k_buffer.view(self.dtype)
        return k_buffer

    def set_k_buffer(
        self,
        layer_id: int,
        loc_info,
        cache_k: torch.Tensor,
    ) -> None:
        loc, _, _ = unwrap_write_loc(loc_info)
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)

        k_buffer_layer = self.k_buffer[layer_id - self.start_layer].view(
            -1, self.head_num, self.head_dim
        )
        loc = loc.to(device=cache_k.device, dtype=torch.int32).contiguous()
        scatter_nd_update_(
            k_buffer_layer,
            loc.view(-1, 1),
            cache_k.contiguous().view(-1, self.head_num, self.head_dim),
        )

    def move_k_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Move token rows in the page-major K buffer by flattened page/slot."""
        if self.layer_num == 0 or tgt_loc.numel() == 0:
            return
        size_limit = self.size + self.page_size
        maybe_detect_oob(tgt_loc, 0, size_limit, "move_k_cache tgt_loc")
        maybe_detect_oob(src_loc, 0, size_limit, "move_k_cache src_loc")
        tgt = tgt_loc.reshape(-1).long()
        src = src_loc.reshape(-1).long()
        rows = self.k_buffer_tensor.flatten(1, 2)
        rows.index_copy_(1, tgt, rows.index_select(1, src))

    def get_contiguous_buf_infos(self):
        data_ptrs = [
            self.get_key_buffer(i).data_ptr()
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ]
        data_lens = [
            self.get_key_buffer(i).nbytes
            for i in range(self.start_layer, self.start_layer + self.layer_num)
        ]
        if self.use_fia:
            item_lens = [
                self.get_key_buffer(i)[0].nbytes * self.page_size
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ]
        else:
            item_lens = [
                self.get_key_buffer(i)[0].nbytes
                for i in range(self.start_layer, self.start_layer + self.layer_num)
            ]
        return data_ptrs, data_lens, item_lens

    def get_kv_size_bytes(self):
        return get_tensor_size_bytes(self.k_buffer), 0


class NPUMiniMaxSparseKVPool(MiniMaxSparseKVPool):
    """MiniMax sparse wrapper backed by NPU paged MHA/index pools."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            main_pool_cls=NPUMHATokenToKVPool,
            index_kv_pool_cls=NPUMHATokenToKVPool,
            index_k_pool_cls=NPUMHATokenToKOnlyPool,
            **kwargs,
        )

    def get_index_k_state_buf_infos(self):
        pool = self.index_k_pool
        n = pool.layer_num
        data_ptrs = [pool.get_key_buffer(i).data_ptr() for i in range(n)]
        data_lens = [pool.get_key_buffer(i).nbytes for i in range(n)]
        if pool.use_fia:
            item_lens = [
                pool.get_key_buffer(i)[0].nbytes * pool.page_size for i in range(n)
            ]
        else:
            item_lens = [pool.get_key_buffer(i)[0].nbytes for i in range(n)]
        return data_ptrs, data_lens, item_lens


class NPUMLATokenToKVPool(MLATokenToKVPool):
    rows_are_dcp_collapsed = False
    pd_host_pool: Optional["HostKVPool"] = None
    pd_index_k_with_kv = False
    shard_index_k = False

    # Quantization tile of the packed one-byte DSA record, under the name the
    # CUDA DSATokenToKVPool exposes (pool wrappers forward it). The packer,
    # the record-width check, MLAProlog's tile_size and the packed sparse read
    # derive from it (the DCP read passes no tile_size); 128 is the only value
    # the NPU operators validate today.
    quant_block_size: int = DSA_KV_QUANT_BLOCK_SIZE

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Relocate accepted latent/RoPE rows, preserving overlapping sources."""
        if tgt_loc.numel() == 0:
            return
        self._raise_if_native_kv_cache_disabled()
        if self.index_k_buffer is None and self.k_buffer.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            from sgl_kernel_npu.operators.mem_cache import move_mla_kv_cache

            move_mla_kv_cache(
                self.k_buffer,
                self.v_buffer,
                tgt_loc,
                src_loc,
                self.page_size,
                self.use_fia_nz,
            )
            return
        tgt_loc = tgt_loc.flatten().long()
        src_loc = src_loc.flatten().long()
        for cache in (self.k_buffer, self.v_buffer):
            if cache.numel() == 0:
                continue
            if self.use_fia_nz and not self.dsa_kv_cache_store_fp8:
                head_dim = cache.shape[-1]
                src_rows = _mla_fia_nz_scatter_indices(
                    src_loc, head_dim, self.page_size
                ).flatten()
                tgt_rows = _mla_fia_nz_scatter_indices(
                    tgt_loc, head_dim, self.page_size
                ).flatten()
                rows = cache.view(self.layer_num, -1, 16)
            else:
                src_rows, tgt_rows = src_loc, tgt_loc
                rows = cache.flatten(1, 2)
            rows.index_copy_(1, tgt_rows, rows.index_select(1, src_rows))
        for cache in (self.index_k_buffer, self.index_k_scale_buffer):
            if cache is not None:
                rows = cache.flatten(1, 2)
                rows.index_copy_(1, tgt_loc, rows.index_select(1, src_loc))

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        index_head_dim: Optional[int] = None,
        index_size: Optional[int] = None,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        index_page_size: Optional[int] = None,
        indexer_layer_ids: Optional[Sequence[int]] = None,
        kv_cache_dim: Optional[int] = None,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        tail_extra_slots: int = 0,
        max_running_requests: Optional[int] = None,
        skip_topk_layers: Optional[
            List[bool]
        ] = None,  # True leaves a zero-row compressed tail
        is_draft_worker: bool = False,
        indexer_quant_mode: Optional[int] = None,
        use_combined_kv_buffer: bool = False,
        # Accepted to stay compatible with the generic hybrid DSA pool
        # contract; all three are inert on NPU (no Kimi-K3.1 fp8 scales /
        # fp4 indexer; fp8 casts are gated on CUDA in the in-tree DSA pool).
        kv_scale_ue8m0: bool = False,
        fp8_cast_on_write: bool = False,
        use_fp4_indexer: bool = False,
        modelslim_cache_layout=None,
        kv_capability: Optional[PackedQuantKvCapability] = None,
    ):
        if use_fp4_indexer:
            raise ValueError("FP4 indexer KV cache is not supported on NPU.")
        self.kv_scale_ue8m0 = kv_scale_ue8m0
        self.kpool_use_compress = index_kpool > 1 and index_kpool_compress
        assert index_kpool <= 1 or self.kpool_use_compress, (
            "NPU KPool requires index_kpool_compress=True when index_kpool > 1"
        )
        # MLAPO historically owned NZ writes. Keep the allocation unchanged and
        # write into the NZ-addressed view below so ordinary MLA (including
        # Kimi-K3 MTP) can use FIA NZ without MLAPO.
        self.use_fia_nz = get_bool_env_var("SGLANG_USE_FIA_NZ")
        super(MLATokenToKVPool, self).__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            start_layer=start_layer,
            end_layer=end_layer,
        )

        self.model_layer_ids = tuple(
            range(self.start_layer, self.start_layer + self.layer_num)
        )
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.index_head_dim = index_head_dim
        self._use_scatter_hp = not is_npu_arch35()
        self.enable_sparsity_driven_kv_offload = (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.get()
        )
        disaggregation_mode = None
        if (
            self.enable_sparsity_driven_kv_offload
            and envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.get()
        ):
            if is_draft_worker:
                self.enable_sparsity_driven_kv_offload = False
            else:
                disaggregation_mode = get_disagg().disaggregation_mode
                self.enable_sparsity_driven_kv_offload = (
                    disaggregation_mode != "prefill"
                )
        if disaggregation_mode == "decode":
            if modelslim_cache_layout is not None or self.use_fia_nz:
                raise ValueError("Ascend PD split KV requires row-major MLA caches.")
            if dtype == torch.float8_e4m3fn:
                from sgl_kernel_npu.operators.attention.fused_quant_scatter_copy_sparse_flash_attention_v2 import (
                    validate_fused_fp8_kv_layout,
                )

                validate_fused_fp8_kv_layout(
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=qk_rope_head_dim,
                    index_head_dim=index_head_dim,
                    page_size=page_size,
                )
            else:
                from sgl_kernel_npu.operators.attention.fused_scatter_copy_sparse_flash_attention_split import (
                    validate_pd_split_copy_sfa_layout,
                )

                validate_pd_split_copy_sfa_layout(
                    kv_lora_rank, qk_rope_head_dim, page_size, dtype
                )
        if self.enable_sparsity_driven_kv_offload and self.index_head_dim is None:
            raise ValueError("Sparsity-driven KV offload requires an index KV cache.")
        if index_head_dim is None:
            self.indexer_layer_ids = ()
        elif indexer_layer_ids is None:
            self.indexer_layer_ids = tuple(
                range(self.start_layer, self.start_layer + self.layer_num)
            )
        else:
            self.indexer_layer_ids = tuple(indexer_layer_ids)
        self.num_indexer_layers = len(self.indexer_layer_ids)
        self.indexer_layer_id_to_slot = {
            layer_id: slot for slot, layer_id in enumerate(self.indexer_layer_ids)
        }
        assert len(self.indexer_layer_id_to_slot) == self.num_indexer_layers
        assert all(
            self.start_layer <= i < self.start_layer + self.layer_num
            for i in self.indexer_layer_ids
        )
        # The capability describes the DSA layout; a pool without an indexer
        # (dense MLA, ModelSlim KV) never uses the packed record.
        self.dsa_kv_cache_store_hif8 = (
            kv_capability is not None and kv_capability.is_hif8
        )
        if self.dsa_kv_cache_store_hif8 and (self.use_fia_nz or index_head_dim is None):
            raise ValueError("HiF8 DSA requires a row-major KPool cache")
        if index_head_dim is None:
            kv_capability = None
        elif kv_capability is None:
            kv_capability = resolve_npu_kv_capability(dtype)
        if kv_capability is not None:
            if not kv_capability.supported:
                raise ValueError(kv_capability.unsupported_reason)
            assert kv_capability.kv_cache_dtype == dtype
        self.kv_capability = kv_capability
        # C4 and C8 share the paged, single-buffer storage and scatter path.
        self.dsa_kv_cache_store_c8 = (
            kv_capability is not None and kv_capability.main_kv_packed
        )
        if self.dsa_kv_cache_store_c8 and kv_capability.is_mxfp4:
            expected = mxfp4_dsa_row_bytes(kv_lora_rank, qk_rope_head_dim)
            if kv_cache_dim != expected:
                raise ValueError(
                    f"MXFP4 KV requires kv_cache_dim={expected}, got {kv_cache_dim}"
                )
            self.quant_block_size = DSA_MXFP4_BLOCK_SIZE
            self.store_dtype = dtype
        elif self.dsa_kv_cache_store_c8:
            assert dtype.itemsize == 1
            assert index_head_dim == 128
            assert kv_lora_rank % self.quant_block_size == 0
            assert kv_cache_dim == (
                kv_lora_rank
                + kv_lora_rank
                // self.quant_block_size
                * kv_capability.main_kv_scale_dtype.itemsize
                + qk_rope_head_dim * 2
            ), f"packed DSA KV cache needs kv_cache_dim, got {kv_cache_dim}"
            self.store_dtype = dtype
        if modelslim_cache_layout is not None:
            self.store_dtype = modelslim_cache_layout.key_dtype
            self.rope_dtype = modelslim_cache_layout.value_dtype
        else:
            self.rope_dtype = self.store_dtype
        self.kv_cache_dim = kv_cache_dim if self.dsa_kv_cache_store_c8 else kv_lora_rank
        self.kr_cache_dim = 0 if self.dsa_kv_cache_store_c8 else qk_rope_head_dim

        if dtype == torch.int8 and indexer_quant_mode is None:
            indexer_quant_mode = QUANT_MODE_TOKEN_INT8
        self.indexer_kv_store_int8 = (
            indexer_quant_mode == QUANT_MODE_TOKEN_INT8
            and index_head_dim is not None
            and not (kv_capability is not None and kv_capability.indexer_quant)
        )
        self.indexer_quant = self.indexer_kv_store_int8 or (
            kv_capability is not None and kv_capability.indexer_quant
        )
        if self.indexer_kv_store_int8:
            self.index_k_store_dtype = torch.int8
            self.index_k_scale_dtype = torch.float16
        elif indexer_quant_mode in (
            QUANT_MODE_TOKEN_FP8,
            QUANT_MODE_MXFP8,
            QUANT_MODE_MXFP4,
        ) and not (kv_capability is not None and kv_capability.indexer_quant):
            # An explicit v2 recipe over a non-quantized main store (BF16):
            # the main KV keeps its own layout while the indexer cache is
            # quantized -- fp8 keys, FP32 scale for mode 1, E8M0 scales for
            # modes 3/5 (allocated in _create_buffers).
            self.indexer_quant = True
            self.index_k_store_dtype = torch.float8_e4m3fn
            self.index_k_scale_dtype = torch.float32
        else:
            index_k_dtype = (
                dtype if kv_capability is None else kv_capability.indexer_kv_dtype
            )
            # A quantized indexer, or one whose dtype differs from the main KV
            # (BF16 under an INT8 main KV), stores its own dtype.
            self.index_k_store_dtype = (
                index_k_dtype
                if self.indexer_quant or index_k_dtype != dtype
                else self.store_dtype
            )
            self.index_k_scale_dtype = (
                kv_capability.indexer_scale_dtype if self.indexer_quant else None
            )
        logger.info(
            "Indexer K Cache logical key dtype %s scale dtype %s "
            "(the resolved quant recipe and physical storage dtype are logged "
            "after buffer allocation in _create_buffers)",
            self.index_k_store_dtype,
            self.index_k_scale_dtype,
        )

        self.index_k_scale_buffer = None
        self.indexer_hadamard_128 = None
        self.index_page_size = (
            page_size // index_kpool if index_page_size is None else index_page_size
        )
        self.index_size = size if index_size is None else index_size
        parallel = get_parallel()
        self.dcp_size = parallel.attn_dcp_size
        self.dcp_rank = parallel.attn_dcp_rank
        self.use_combined_kv_buffer = use_combined_kv_buffer
        global_page_padding = self.dcp_size if self.dcp_size > 1 else 1
        kv_page_padding = global_page_padding if is_draft_worker else 1
        index_page_padding = (
            global_page_padding
            if index_head_dim is not None and not self.shard_index_k
            else 1
        )
        if kv_page_padding < 1 or index_page_padding < 1:
            raise ValueError("NPU MLA page padding must be positive")
        self.kv_page_padding = kv_page_padding
        self.index_page_padding = index_page_padding
        self.is_draft_worker = is_draft_worker
        # quant_lightning_indexer (v2) quant mode of the indexer cache
        # (1 = token-wise FP8 + FP32 scale, 3 = block-32 MXFP8 + E8M0,
        # 5 = block-32 MXFP4 + E8M0); None = quantized indexer disabled.
        self.indexer_quant_mode = None
        # The explicit --indexer-kv-cache-dtype selection, folded into
        # self.indexer_quant_mode by _create_buffers. Held on the instance
        # (not passed as an argument) so subclasses that override
        # _create_buffers keep the base call signature.
        self._requested_indexer_quant_mode = indexer_quant_mode
        self.index_k_view_dtype = None

        self.index_kpool = index_kpool
        self.index_kpool_compress = index_kpool_compress
        self.tail_extra_slots = tail_extra_slots
        self.skip_topk_layers = (
            list(skip_topk_layers)
            if skip_topk_layers is not None
            else [False] * layer_num
        )
        assert len(self.skip_topk_layers) == layer_num
        self.custom_mem_pool = None
        self._create_buffers()
        self._compress_tail_k = None
        self._compress_tail_score = None
        if self.kpool_use_compress and index_head_dim is not None:
            assert max_running_requests is not None, (
                "NPUMLATokenToKVPool with kpool compress requires max_running_requests"
            )
            req_pool_size = max_running_requests + 1
            tail_dtype = torch.bfloat16
            tail_width = index_kpool + tail_extra_slots
            # get [0, tail_width, index_head_dim] tensor if skipped
            self._compress_tail_k: Optional[List[torch.Tensor]] = [
                torch.zeros(
                    req_pool_size if not self.skip_topk_layers[i] else 0,
                    tail_width,
                    index_head_dim,
                    dtype=tail_dtype,
                    device=device,
                )
                for i in range(layer_num)
            ]
            self._compress_tail_score: Optional[List[torch.Tensor]] = [
                torch.zeros(
                    req_pool_size if not self.skip_topk_layers[i] else 0,
                    tail_width,
                    index_head_dim,
                    dtype=tail_dtype,
                    device=device,
                )
                for i in range(layer_num)
            ]
        self._finalize_allocation_log(size)

    @property
    def dsa_kv_cache_store_fp8(self) -> bool:
        """``dsa_kv_cache_store_c8`` under the name the shared DSA pool
        readers (host pool, routed and hybrid pool wrappers, attention
        backends) query on every backend."""
        return self.dsa_kv_cache_store_c8

    def _kv_buffer_layer_num(self) -> int:
        """Rows of the batched KV buffers; CP layer split shrinks this to the
        owned layer count so the base allocation (and its dtypes) is reused."""
        return self.layer_num

    def _create_buffers(self):
        """Allocate the stacked (layer-first) KV / indexer cache buffers."""
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # The padded slot 0 is used for writing dummy outputs from padded tokens.
            if self.enable_sparsity_driven_kv_offload:
                self.k_buffer = None
                self.v_buffer = None
            elif self.use_combined_kv_buffer:
                self.kv_buffer = torch.zeros(
                    (
                        self._kv_buffer_layer_num(),
                        self.size // self.page_size + self.kv_page_padding,
                        self.page_size,
                        1,
                        self.kv_cache_dim + self.kr_cache_dim,
                    ),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                # Split views share the combined cache allocation.
                self.k_buffer = self.kv_buffer[..., : self.kv_cache_dim]
                if self.dsa_kv_cache_store_c8:
                    # The packed record holds the rope, so there is no rope
                    # slice. As in the split layout, MLAProlog gets an empty
                    # BF16 rope cache, not a view of the one-byte record.
                    self.v_buffer = torch.zeros(
                        (*self.kv_buffer.shape[:-1], 0),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                else:
                    self.v_buffer = self.kv_buffer[..., self.kv_cache_dim :]
            else:
                self.k_buffer = torch.zeros(
                    (
                        self._kv_buffer_layer_num(),
                        self.size // self.page_size + self.kv_page_padding,
                        self.page_size,
                        1,
                        self.kv_cache_dim,
                    ),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                self.v_buffer = torch.zeros(
                    (
                        self._kv_buffer_layer_num(),
                        self.size // self.page_size + self.kv_page_padding,
                        self.page_size,
                        1,
                        self.kr_cache_dim,
                    ),
                    dtype=(
                        torch.bfloat16
                        if self.dsa_kv_cache_store_c8
                        else self.rope_dtype
                    ),
                    device=self.device,
                )
            self.index_k_buffer = None
            if self.index_head_dim is not None:
                # The quantized-indexer cache exists on top of the INT8 DSA
                # packed store (mode 0), of the FP8 DSA packed store (v2
                # recipes), or, via an explicit --indexer-kv-cache-dtype, on
                # top of a BF16 main store (v2 recipes); with none of those,
                # the DSA indexer runs the legacy bf16 lightning-indexer
                # path. The INT8 recipe is set first: the A2 INT8 record is
                # also a c8 packed store, so the dsa_kv_cache_store_fp8 flag
                # alone cannot distinguish it.
                if self.indexer_kv_store_int8:
                    # Per-token INT8 keys + FP16 scales, read by the v1
                    # npu_quant_lightning_indexer.
                    mode = QUANT_MODE_TOKEN_INT8
                    self.indexer_quant_mode = mode
                elif (
                    self.dsa_kv_cache_store_fp8
                    or self.dsa_kv_cache_store_hif8
                    or self._requested_indexer_quant_mode
                    in (
                        QUANT_MODE_TOKEN_FP8,
                        QUANT_MODE_MXFP8,
                        QUANT_MODE_MXFP4,
                    )
                ) and self.num_indexer_layers > 0:
                    mode = (
                        self._requested_indexer_quant_mode
                        if self._requested_indexer_quant_mode is not None
                        # The kpool-compressed indexer (pool_key_indexer)
                        # reads only the token-wise recipes.
                        else (
                            QUANT_MODE_TOKEN_FP8
                            if self.index_kpool > 1 and self.index_kpool_compress
                            else QUANT_MODE_MXFP8
                        )
                    )
                    assert mode in (
                        QUANT_MODE_TOKEN_INT8,
                        QUANT_MODE_TOKEN_FP8,
                        QUANT_MODE_MXFP8,
                        QUANT_MODE_MXFP4,
                    ), (
                        f"Unsupported quant_lightning_indexer quant_mode {mode}; "
                        "expected 0 (int8), 1 (fp8_e4m3), 3 (mxfp8) or 5 (fp4_e2m1)."
                    )
                    self.indexer_quant_mode = mode
                else:
                    mode = None
                if mode in (
                    QUANT_MODE_TOKEN_FP8,
                    QUANT_MODE_MXFP8,
                    QUANT_MODE_MXFP4,
                ):
                    # quant_lightning_indexer (v2) PA_BBND layout: block_size ==
                    # index_page_size must lie in [16, 1024] and be a multiple of
                    # 16. Validated once at init; the v1 INT8 op (mode 0) uses a
                    # different kernel/layout and has no such constraint.
                    assert (
                        16 <= self.index_page_size <= 1024
                        and self.index_page_size % 16 == 0
                    ), (
                        "quant_lightning_indexer (v2) PA_BBND layout requires the "
                        f"index-k index_page_size in [16, 1024] and a multiple of "
                        f"16, got {self.index_page_size}. Relaunch with page_size=64 "
                        "(engine kwarg / --page-size 64)."
                    )
                if mode == QUANT_MODE_MXFP4:
                    assert hasattr(torch, "float4_e2m1fn_x2"), (
                        "quant_lightning_indexer quant_mode 5 (fp4_e2m1) "
                        "requires torch.float4_e2m1fn_x2 support "
                        "(PyTorch 2.8.0+)."
                    )
                    # Packed MXFP4: 2 e2m1 values per byte; store raw bytes
                    # so the scatter writer stays on a generic int dtype.
                    # Consumers get the e2m1 view via get_index_k_buffer().
                    self.index_k_buffer = torch.zeros(
                        (
                            self.num_indexer_layers,
                            # index_size (not self.size): under DCP the index KV
                            # is replicated and written at the allocator-global
                            # loc (up to index_size == size * dcp_size).
                            # index_page_size * index_kpool pages of index_page_size:
                            # the writer stores index_size // index_kpool compressed
                            # keys (pool_key_lens) with slots_per_page ==
                            # index_page_size; this is the original layout (the PR
                            # wrongly used self.page_size for both).
                            self.index_size // (self.index_page_size * self.index_kpool)
                            + self.index_page_padding,
                            self.index_page_size,
                            1,
                            self.index_head_dim // 2,
                        ),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    self.index_k_view_dtype = torch.float4_e2m1fn_x2
                else:
                    self.index_k_buffer = torch.zeros(
                        (
                            self.num_indexer_layers,
                            # index_page_size * index_kpool pages of
                            # index_page_size: see the MXFP4 branch above -- the
                            # writer stores index_size // index_kpool compressed
                            # keys with slots_per_page == index_page_size.
                            self.index_size // (self.index_page_size * self.index_kpool)
                            + self.index_page_padding,
                            self.index_page_size,
                            1,
                            self.index_head_dim,
                        ),
                        dtype=self.index_k_store_dtype,
                        device=self.device,
                    )
                    self.index_k_view_dtype = self.dtype

                if mode is not None or self.indexer_quant:
                    from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
                        create_npu_hadamard_128,
                    )

                    if mode in (QUANT_MODE_TOKEN_INT8, QUANT_MODE_TOKEN_FP8):
                        # Token-wise scale, one per token-head: k_descale
                        # (block_num, block_size, k_n, 1); FP16 for the INT8
                        # recipe (mode 0), FP32 for quant_mode 1.
                        self.index_k_scale_buffer = torch.zeros(
                            (*self.index_k_buffer.shape[:-2], 1),
                            dtype=self.index_k_scale_dtype,
                            device=self.device,
                        )
                    else:
                        # Block-32 MX scales (quant_mode 3/5): one E8M0 byte
                        # per 32-element block, per-token tail
                        # (k_n, d/64, 2) == (1, 2, 2). Stored as uint8 so the
                        # scatter writer stays on a generic int dtype;
                        # consumers get the E8M0 view via
                        # get_index_k_scale_buffer().
                        self.index_k_scale_buffer = torch.zeros(
                            (
                                *self.index_k_buffer.shape[:-1],
                                self.index_head_dim // 64,
                                2,
                            ),
                            dtype=torch.uint8,
                            device=self.device,
                        )
                    self.indexer_hadamard_128 = create_npu_hadamard_128(
                        self.index_head_dim, self.device
                    )
                    logger.info(
                        "Indexer K Cache resolved: quant_mode=%s physical key "
                        "dtype=%s scale dtype=%s (page_size=%d index_page_size=%d)",
                        self.indexer_quant_mode,
                        self.index_k_buffer.dtype,
                        self.index_k_scale_buffer.dtype
                        if self.index_k_scale_buffer is not None
                        else None,
                        self.page_size,
                        self.index_page_size,
                    )

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        # Return the index-key cache, which stores compressed keys in KPool mode.
        return self.get_index_k_buffer(layer_id)

    def get_compress_tail_buffers(
        self, layer_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Return references to the per-request tail key and score buffers.
        assert self.kpool_use_compress, (
            "get_compress_tail_buffers called when kpool compress is disabled"
        )
        idx = layer_id - self.start_layer
        return (
            self._compress_tail_k[idx],
            self._compress_tail_score[idx],
        )

    def _mla_buffer_info(self):
        from sglang.srt.mem_cache.device_pool_info import MLABufferInfo

        return MLABufferInfo(
            buffers=(
                tuple(
                    buffer.view(-1, 1, self.kv_cache_dim + self.kr_cache_dim)
                    for buffer in self.kv_buffer
                )
                if self.use_combined_kv_buffer
                else self._mla_native_buffers()
            ),
            native_buffers=(
                None if self.use_combined_kv_buffer else self._mla_native_buffers
            ),
            data_ptrs=None,
            layer_indices=tuple(range(self.layer_num)),
            device_layer_num=self.layer_num,
            page_size=self.page_size,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            kv_cache_dim=self.kv_cache_dim + self.kr_cache_dim,
            dtype=self.store_dtype,
            # self.device is the bare backend name; tensors carry the rank index.
            device=next(
                buffer.device
                for buffer in (self.k_buffer, self.index_k_buffer)
                if buffer is not None
            ),
            packed_fp8=self.dsa_kv_cache_store_c8,
        )

    def _mla_native_buffers(self):
        from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers

        return MLASplitBuffers(
            k=self.k_buffer,
            v=self.v_buffer,
            index_k=self.index_k_buffer,
            index_scales=self.index_k_scale_buffer,
            index_layer_indices=tuple(
                i - self.start_layer for i in self.indexer_layer_ids
            ),
            k_width=self.kv_cache_dim,
            v_width=self.kr_cache_dim,
            index_width=self.index_head_dim or 0,
        )

    def _copy_indices_for_buffer(self, indices, uses_global_slots):
        if uses_global_slots or self.dcp_size <= 1:
            return indices
        local_indices = localize_dcp_indices(
            indices,
            self.dcp_size,
            self.dcp_rank,
        )
        return local_indices[local_indices >= 0]

    def get_kv_size_bytes(self):
        kv_size_bytes = 0

        if getattr(self, "k_buffer", None) is not None:
            for k_cache in self.k_buffer:
                kv_size_bytes += get_tensor_size_bytes(k_cache)
        if getattr(self, "v_buffer", None) is not None:
            for v_cache in self.v_buffer:
                kv_size_bytes += get_tensor_size_bytes(v_cache)
        if getattr(self, "index_k_buffer", None) is not None:
            for index_k_cache in self.index_k_buffer:
                kv_size_bytes += get_tensor_size_bytes(index_k_cache)
        if self.index_k_scale_buffer is not None:
            kv_size_bytes += get_tensor_size_bytes(self.index_k_scale_buffer)
        if self.kpool_use_compress:
            kv_size_bytes += sum(
                get_tensor_size_bytes(buf)
                for buffers in (self._compress_tail_k, self._compress_tail_score)
                for buf in buffers
            )
        return kv_size_bytes

    def _raise_if_native_kv_cache_disabled(self):
        if (
            getattr(self, "k_buffer", None) is None
            or getattr(self, "v_buffer", None) is None
        ):
            raise RuntimeError(
                "Native NPU MLA device KV cache is disabled; "
                "k_buffer/v_buffer are not available. Use the sparse KV manager "
                "path, or re-enable native device KV cache for this code path."
            )

    @property
    def physical_page_size(self):
        return self.page_size // self.index_kpool

    def _kpool_physical_kv_view(self, k: torch.Tensor, v: torch.Tensor):
        """Expose a KPool-compress layer's cache at the original page size.

        Pages are allocated at ``kpool`` times the original page size, so readers
        see ``physical_page_size`` rows per page (layer-split scratch included).
        """
        if not self.kpool_use_compress:
            return k, v
        physical_page_size = self.physical_page_size

        def physical_view(cache):
            return cache.view(
                cache.shape[0] * cache.shape[1] // physical_page_size,
                physical_page_size,
                *cache.shape[2:],
            )

        return physical_view(k), physical_view(v)

    def get_kv_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()
        k = self.k_buffer[self._kv_local_offset(layer_id)]
        v = self.v_buffer[self._kv_local_offset(layer_id)]
        k, v = self._kpool_physical_kv_view(k, v)
        return k, v

    def get_combined_kv_buffer(self, layer_id: int):
        """Return combined MLA latent/RoPE cache: [pages, page_size, 1, dim]."""
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        return self.kv_buffer[layer_id - self.start_layer]

    def _clear_buffers(self):
        if self.use_combined_kv_buffer:
            del self.k_buffer, self.v_buffer
        super()._clear_buffers()

    def get_mla_kv_buffer(
        self,
        layer: "RadixAttention",
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
        layer_id_override: Optional[int] = None,
    ):
        """Gather ``(nope, rope)`` at physical rows ``loc``.

        Overridden because the inherited Triton read assumes one fused buffer
        and this pool keeps the halves apart. ``loc`` is already rank-local and
        physical (the read door's contract), so no owner filter here.
        """
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id
        k = self.get_key_buffer(layer_id).view(-1, self.kv_lora_rank)
        v = self.get_value_buffer(layer_id).view(-1, self.qk_rope_head_dim)
        idx = loc.to(torch.int64)
        cache_k_nope = k.index_select(0, idx).unsqueeze(1)
        cache_k_rope = v.index_select(0, idx).unsqueeze(1)
        if dst_dtype is not None and dst_dtype != cache_k_nope.dtype:
            cache_k_nope = cache_k_nope.to(dst_dtype)
            cache_k_rope = cache_k_rope.to(dst_dtype)
        return cache_k_nope, cache_k_rope

    def get_state_buf_infos(self):
        if self.index_head_dim is None:
            return [], [], []
        buffers = list(self.index_k_buffer)
        if self.index_k_scale_buffer is not None:
            buffers += list(self.index_k_scale_buffer)
        data_ptrs = [buf.data_ptr() for buf in buffers]
        data_lens = [buf.nbytes for buf in buffers]
        item_lens = [buf[0].nbytes for buf in buffers]
        return data_ptrs, data_lens, item_lens

    def get_compress_tail_buf_infos(self):
        """Get ptr/len from [K_tail_0, K_tail_1, …, K_tail_L-1,
        S_tail_0, S_tail_1, …, S_tail_L-1] layout, where some entries may be 0-tensor"""
        if not self.kpool_use_compress:
            return [], [], []
        tail_buffers = list(self._compress_tail_k) + list(self._compress_tail_score)
        data_ptrs = [buf.data_ptr() for buf in tail_buffers]
        data_lens = [buf.nbytes for buf in tail_buffers]
        item_lens = [buf[0].nbytes if buf.shape[0] > 0 else 0 for buf in tail_buffers]
        return data_ptrs, data_lens, item_lens

    def get_key_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()

        buffer = self.k_buffer[self._kv_local_offset(layer_id)]
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def get_value_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        self._raise_if_native_kv_cache_disabled()

        buffer = self.v_buffer[self._kv_local_offset(layer_id)]
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def get_index_k_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        if getattr(self, "index_k_buffer", None) is None:
            raise RuntimeError("NPU MLA index KV cache is not allocated.")

        buf = self.index_k_buffer[self._get_indexer_slot(layer_id)]
        if self.indexer_quant_mode == QUANT_MODE_MXFP4:
            # Packed MXFP4: byte storage viewed as 2 e2m1 values per byte,
            # logical head width index_head_dim.
            return buf.view(self.index_k_view_dtype)
        # Only an indexer that follows the main KV's byte store is viewed back
        # to the KV dtype; one with its own dtype is returned as stored.
        if self.index_k_store_dtype == self.store_dtype != self.dtype:
            return buf.view(self.dtype)
        return buf

    def _get_indexer_slot(self, layer_id: int) -> int:
        return self.indexer_layer_id_to_slot[layer_id]

    def _kv_local_offset(self, layer_id: int) -> int:
        """Row index of ``layer_id`` in the batched k/v buffers.

        Subclasses that reorganize the per-layer buffer layout (e.g. CP layer
        split) override this instead of duplicating every indexing site.
        """
        return layer_id - self.start_layer

    def _kv_buffer_layer_ids(self) -> range:
        """Global layer id of each row of the batched k/v buffers, in row order."""
        return range(self.start_layer, self.start_layer + self.layer_num)

    def get_index_k_scale_buffer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        buf = self.index_k_scale_buffer[self._get_indexer_slot(layer_id)]
        if self.indexer_quant_mode == QUANT_MODE_TOKEN_INT8:
            # v1 op (npu_quant_lightning_indexer): per-token FP16 scale,
            # k_descale (block_num, block_size, k_n, 1) as allocated.
            return buf
        if self.indexer_quant_mode == QUANT_MODE_TOKEN_FP8:
            # v2 op (quant_lightning_indexer, mode 1): per-token FP32 scale,
            # k_descale (block_num, block_size, k_n). The buffer already
            # stores one scale per token-head with the last dim being
            # k_n == 1, so return it as-is (unlike the query descale, whose
            # TND layout has no k_n dim and is squeezed to (q_t, q_n)).
            return buf
        # E8M0 view of the raw byte storage: (block_num, block_size, k_n, d/64, 2),
        # the k_descale layout quant_lightning_indexer (v2) expects with
        # quant_mode 3/5 and layout_k PA_BBND.
        return buf.view(torch.float8_e8m0fnu)

    def _scatter_cache(self, cache, indices, updates):
        impl = "ascendc" if self._use_scatter_hp else "auto"
        scatter_nd_update_(cache, indices, updates, impl=impl)

    def set_index_k_scale_buffer(self, layer_id: int, loc, scale):
        # Scatter whole per-token scale rows so the scales keep the layout
        # the reader expects: one FP16/FP32 per token-head (mode 0 /
        # quant_mode 1) or (k_n, d/64, 2) E8M0 bytes (quant_mode 3/5).
        buf = self.index_k_scale_buffer[self._get_indexer_slot(layer_id)]
        tail = buf.shape[2:]
        if self.indexer_quant_mode in (
            QUANT_MODE_TOKEN_INT8,
            QUANT_MODE_TOKEN_FP8,
        ):
            assert scale.dtype == self.index_k_scale_dtype, (
                f"index_k token-wise scale must be {self.index_k_scale_dtype}, "
                f"got dtype {scale.dtype}"
            )
            row = scale.reshape(-1, *tail)
        else:
            assert scale.element_size() == 1, (
                "index_k scale must be a 1-byte (E8M0) MX scale, "
                f"got dtype {scale.dtype}"
            )
            row = scale.reshape(-1, *tail).view(torch.uint8)
        self._scatter_cache(
            buf.view(-1, *tail),
            loc.view(-1, 1),
            row,
        )

    def _get_disagg_buffer_entries(self):
        """Return (buffer, uses_global_slots, layer_id) entries in PD transfer order."""
        kv_layer_ids = self._kv_buffer_layer_ids()
        if self.pd_host_pool is not None:
            entries = [
                (buffer, True, layer_id)
                for component in self.pd_host_pool.buffers
                for buffer, layer_id in zip(component, kv_layer_ids, strict=True)
            ]
        else:
            self._raise_if_native_kv_cache_disabled()
            global_kv = self.is_draft_worker
            if self.use_combined_kv_buffer:
                return [
                    (buffer, global_kv, layer_id)
                    for buffer, layer_id in zip(
                        self.kv_buffer, kv_layer_ids, strict=True
                    )
                ]
            entries = [
                (buffer, global_kv, layer_id)
                for buffer, layer_id in zip(self.k_buffer, kv_layer_ids, strict=True)
            ]
            if not self.dsa_kv_cache_store_c8:
                entries += [
                    (buffer, global_kv, layer_id)
                    for buffer, layer_id in zip(
                        self.v_buffer, kv_layer_ids, strict=True
                    )
                ]
        if self.pd_index_k_with_kv:
            entries += [
                (buffer, False, layer_id)
                for buffer, layer_id in zip(
                    self.index_k_buffer, self.indexer_layer_ids, strict=True
                )
            ]
        return entries

    # for disagg
    def get_contiguous_buf_infos(self):
        entries = self._get_disagg_buffer_entries()
        return (
            [buffer.data_ptr() for buffer, _, _ in entries],
            [buffer.nbytes for buffer, _, _ in entries],
            [
                buffer[0].nbytes * (self.dcp_size if uses_global_slots else 1)
                for buffer, uses_global_slots, _ in entries
            ],
        )

    def configure_pd_dcp(self, kv_args):
        if self.is_draft_worker:
            return
        kv_args.kv_buf_groups = self._pd_kv_buffer_groups
        # Index-K sent as separate DSA state uses allocator-global slots.
        kv_args.dsa_index_k_replicated_on_decode = self.index_head_dim is not None

    @property
    def _pd_kv_buffer_groups(self):
        if self.pd_host_pool is not None:
            return len(self.pd_host_pool.buffers)
        packed = self.use_combined_kv_buffer or getattr(
            self, "dsa_kv_cache_store_fp8", False
        )
        return 1 if packed else 2

    def get_kv_layer_ids(self):
        """Global layer id per PD entry, aligned with get_contiguous_buf_infos()."""
        return [layer_id for _, _, layer_id in self._get_disagg_buffer_entries()]

    def get_state_layer_ids(self):
        return list(self.indexer_layer_ids) * (
            2 if self.index_k_scale_buffer is not None else 1
        )

    def _pack_dsa_quant_kv_cache(self, cache_k, cache_v):
        return pack_dsa_quant_kv_cache(
            cache_k,
            cache_v,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            quant_block_size=self.quant_block_size,
            dtype=self.dtype,
            is_mxfp4=self.kv_capability.is_mxfp4,
        )

    def set_kv_buffer(
        self,
        layer: "RadixAttention",
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        self._raise_if_native_kv_cache_disabled()
        layer_id = layer.layer_id
        self._set_kv_buffer_npu(layer, layer_id, loc, cache_k, cache_v)

    def _set_kv_buffer_npu(
        self,
        layer: "RadixAttention",
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: Optional[torch.Tensor],
    ):
        """Write a layer's KV on the separated/combined/NZ ascend layouts."""
        if self.dsa_kv_cache_store_c8:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            packed = self._pack_dsa_quant_kv_cache(cache_k, cache_v)
            self._scatter_cache(
                self.k_buffer[self._kv_local_offset(layer_id)].view(
                    -1, 1, self.kv_cache_dim
                ),
                loc.view(-1, 1),
                packed.view(-1, 1, self.kv_cache_dim),
            )
            return

        if cache_v is None:
            cache_k, cache_v = cache_k.split(
                [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
            )

        modelslim_kv_scheme = getattr(layer, "scheme", None)
        if self.dsa_kv_cache_store_hif8 and modelslim_kv_scheme is None:
            raise ValueError(f"Missing HiF8 scales for DSA layer {layer_id}")
        if modelslim_kv_scheme is not None:
            cache_k, cache_v, _ = modelslim_kv_scheme.quantize_cache(cache_k, cache_v)
        elif cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        if self.use_combined_kv_buffer:
            self._scatter_cache(
                self.get_combined_kv_buffer(layer_id).view(
                    -1, 1, self.kv_cache_dim + self.kr_cache_dim
                ),
                loc.view(-1, 1),
                torch.cat((cache_k, cache_v), dim=-1).view(
                    -1, 1, self.kv_cache_dim + self.kr_cache_dim
                ),
            )
            return

        if self.use_fia_nz:
            self._set_fia_nz_kv_buffer(layer_id, loc, cache_k, cache_v)
            return

        self._scatter_cache(
            self.k_buffer[self._kv_local_offset(layer_id)].view(
                -1, 1, self.kv_lora_rank
            ),
            loc.view(-1, 1),
            cache_k.view(-1, 1, self.kv_lora_rank),
        )
        if self.qk_rope_head_dim > 0:
            self._scatter_cache(
                self.v_buffer[self._kv_local_offset(layer_id)].view(
                    -1, 1, self.qk_rope_head_dim
                ),
                loc.view(-1, 1),
                cache_v.view(-1, 1, self.qk_rope_head_dim),
            )

    def set_mla_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        # The GPU base class writes the fused self.kv_buffer, which the ascend
        # separated/combined/NZ layouts do not have; use the ordinary NPU path.
        loc, _, _ = unwrap_write_loc(loc_info)
        self._raise_if_native_kv_cache_disabled()
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        self._set_kv_buffer_npu(layer, layer_id, loc, cache_k_nope, cache_k_rope)

    def _set_fia_nz_kv_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        """Store MLA latent and RoPE KV tensors in FIA's NZ tile order."""

        def scatter(cache: torch.Tensor, values: torch.Tensor, head_dim: int):
            if head_dim == 0:
                return
            tile_size = 32 // cache.element_size()
            num_tiles = head_dim // tile_size
            physical_page_size = self.physical_page_size
            indices = _mla_fia_nz_scatter_indices(
                loc, head_dim, physical_page_size, tile_size
            )
            # Destination rows are ordered [page, tile, slot]. Source rows use
            # the matching [token, tile] order after this reshape.
            dst = cache.view(-1, 1, num_tiles, physical_page_size, tile_size).view(
                -1, tile_size
            )
            src = values.contiguous().view(-1, num_tiles, tile_size).view(-1, tile_size)
            scatter_nd_update_(dst, indices, src)

        offset = self._kv_local_offset(layer_id)
        scatter(self.k_buffer[offset], cache_k, self.kv_lora_rank)
        scatter(self.v_buffer[offset], cache_v, self.qk_rope_head_dim)

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ):
        if self.indexer_quant_mode == QUANT_MODE_MXFP4:
            # Packed MXFP4 payload: scatter the raw bytes (2 e2m1 values per
            # byte) directly.
            index_k = index_k.view(torch.uint8)
            torch_npu.npu_scatter_nd_update_(
                self.index_k_buffer[self._get_indexer_slot(layer_id)].view(
                    -1, 1, self.index_head_dim // 2
                ),
                loc.view(-1, 1),
                index_k.view(-1, 1, self.index_head_dim // 2),
            )
            return

        maybe_detect_oob(
            loc,
            -1 if self.shard_index_k else 0,
            self.index_size + self.index_page_size * self.index_page_padding,
            "set_index_k_buffer (NPU MLA)",
        )

        if self.indexer_kv_store_int8:
            assert index_k.dtype == self.index_k_store_dtype, (
                f"index_k.dtype has to be {self.index_k_store_dtype=} but it is {index_k.dtype=}"
            )
        elif self.index_k_store_dtype != self.store_dtype:
            # The indexer stores its own dtype, not the main KV's (BF16 under
            # an INT8 main KV).
            index_k = index_k.to(self.index_k_store_dtype)
        else:
            if index_k.dtype != self.dtype:
                index_k = index_k.to(self.dtype)

            if self.store_dtype != self.dtype:
                index_k = index_k.view(self.store_dtype)

        self._scatter_cache(
            self.index_k_buffer[self._get_indexer_slot(layer_id)].view(
                -1, 1, self.index_head_dim
            ),
            loc.view(-1, 1),
            index_k.view(-1, 1, self.index_head_dim),
        )

    def _chunk_copy_npu_to_cpu(
        self, buf_of_layers, indices, uses_global_slots_per_layer
    ):
        chunk_size = self.cpu_offloading_chunk_size
        out = []
        for tensors_per_layer, uses_global_slots in zip(
            buf_of_layers, uses_global_slots_per_layer, strict=True
        ):  # [k_buf, v_buf]
            layer_chunks = []
            for i in range(0, len(indices), chunk_size):
                ci = indices[i : i + chunk_size]
                layer_chunks.append(
                    [
                        t[self._copy_indices_for_buffer(ci, uses_global)].to(
                            "cpu", non_blocking=True
                        )
                        for t, uses_global in zip(
                            tensors_per_layer, uses_global_slots, strict=True
                        )
                        if t is not None
                    ]
                )
            out.append(layer_chunks)
        return out

    def _get_cpu_offload_layer_buffers(self, local_layer_id):
        # flatten(page, slot) also works for the zero-width packed V placeholder.
        layer_id = local_layer_id + self.start_layer
        buffers = [
            self.k_buffer[self._kv_local_offset(layer_id)].flatten(0, 1),
            self.v_buffer[self._kv_local_offset(layer_id)].flatten(0, 1),
        ]
        slot = self.indexer_layer_id_to_slot.get(layer_id)
        if slot is not None:
            buffers.append(self.index_k_buffer[slot].flatten(0, 1))
            if self.index_k_scale_buffer is not None:
                buffers.append(self.index_k_scale_buffer[slot].flatten(0, 1))
        if self.dsa_kv_cache_store_c8:
            # Retraction copies opaque records; byte views also avoid FP8
            # advanced-indexing restrictions, without decoding/requantizing.
            buffers = [
                buf.view(torch.uint8) if buf.dtype == torch.float8_e4m3fn else buf
                for buf in buffers
            ]
        return buffers

    # KV cache: [layer_num, num_pages, page_size, 1, kv_lora_rank]
    def _get_kv_cache_layer_buffers(self, local_layer_id):
        # flatten(page, slot) also works for the zero-width packed V placeholder.
        layer_id = local_layer_id + self.start_layer
        buffers = [
            self.k_buffer[self._kv_local_offset(layer_id)].flatten(0, 1),
            self.v_buffer[self._kv_local_offset(layer_id)].flatten(0, 1),
        ]
        if self.dsa_kv_cache_store_c8:
            buffers = [
                buf.view(torch.uint8) if buf.dtype == torch.float8_e4m3fn else buf
                for buf in buffers
            ]
        return buffers

    def _get_kv_cache_cpu_copy(self, indices):
        chunk_size = self.cpu_offloading_chunk_size
        kv_cache_cpu = []
        for local_layer_id in range(self.layer_num):
            buffers = self._get_kv_cache_layer_buffers(local_layer_id)
            layer_chunks = []
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                rows = self._copy_indices_for_buffer(
                    chunk_indices, self.is_draft_worker
                )
                layer_chunks.append(
                    [buffer[rows].to("cpu", non_blocking=True) for buffer in buffers]
                )
            kv_cache_cpu.append(layer_chunks)
        return kv_cache_cpu

    def _load_kv_cache_cpu_copy(self, kv_cpu, indices):
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):  # each layer
            buffers = self._get_kv_cache_layer_buffers(local_layer_id)
            for i in range(0, len(indices), chunk_size):  # a chunk of kv rows
                chunk_indices = indices[i : i + chunk_size]
                chunk = kv_cpu[local_layer_id][i // chunk_size]
                for buffer, cpu in zip(buffers, chunk, strict=True):
                    rows = self._copy_indices_for_buffer(
                        chunk_indices, self.is_draft_worker
                    )
                    assert cpu.shape[0] == len(rows)
                    buffer[rows] = cpu.to(buffer.device, non_blocking=True)

    # Index cache: [layer_num, num_index_pages, index_page_size, 1, index_head_dim]
    def _get_index_cache_layer_buffers(self, local_layer_id):
        slot = self.indexer_layer_id_to_slot.get(local_layer_id + self.start_layer)
        if slot is None:
            return []
        buffers = [self.index_k_buffer[slot].flatten(0, 1)]
        if self.index_k_scale_buffer is not None:
            buffers.append(self.index_k_scale_buffer[slot].flatten(0, 1))
        # Get flattened view (not paged)
        # [[num_index_pages × index_page_size, 1, index_head_dim],[num_index_pages × index_page_size, 1]]
        if (
            self.dsa_kv_cache_store_c8
        ):  # view FP8 as uint8 to avoid FP8 advanced-indexing restrictions
            buffers = [
                buf.view(torch.uint8) if buf.dtype == torch.float8_e4m3fn else buf
                for buf in buffers
            ]
        return buffers

    def _index_cache_copy_rows(self, indices):
        rows = torch.unique_consecutive(indices // self.index_kpool)
        return self._copy_indices_for_buffer(rows, not self.shard_index_k)

    def _get_index_cache_cpu_copy(self, indices):
        index_indices = self._index_cache_copy_rows(indices)
        chunk_size = self.cpu_offloading_chunk_size
        index_cpu = []
        for local_layer_id in range(self.layer_num):  # each layer
            index_cpu.append([])
            buffers = self._get_index_cache_layer_buffers(local_layer_id)
            if not buffers:
                continue
            for i in range(0, len(index_indices), chunk_size):  # a chunk of index rows
                rows = index_indices[i : i + chunk_size]
                index_cpu[-1].append(
                    [buf[rows].to("cpu", non_blocking=True) for buf in buffers]
                )
        return index_cpu

    def _load_index_cache_cpu_copy(self, index_cpu, indices):
        index_indices = self._index_cache_copy_rows(indices)
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):  # each layer
            buffers = self._get_index_cache_layer_buffers(local_layer_id)
            if not buffers:
                continue
            for i in range(0, len(index_indices), chunk_size):
                rows = index_indices[i : i + chunk_size]
                chunk = index_cpu[local_layer_id][i // chunk_size]
                for buf, saved in zip(buffers, chunk, strict=True):
                    assert saved.shape[0] == len(rows)
                    buf[rows] = saved.to(buf.device)

    # Tail: List[Tensor[req_pool_size, index_kpool + tail_extra_slots, index_head_dim]]
    def _kpool_tail_rows(self, req_pool_index):
        return [
            buf[req_pool_index] if buf.shape[0] else None
            for group in (self._compress_tail_k, self._compress_tail_score)
            for buf in group  # each layer
        ]

    def _get_tail_cpu_copy(self, req_pool_index):
        return [
            row.to("cpu") if row is not None else None
            for row in self._kpool_tail_rows(req_pool_index)  # each layer
        ]

    def _load_tail_cpu_copy(self, tail_cpu, req_pool_index):
        for buf, saved in zip(
            self._kpool_tail_rows(req_pool_index), tail_cpu, strict=True
        ):
            if saved is not None:
                buf.copy_(saved)  # H2D copy once

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        torch.npu.synchronize()
        snapshot = {
            "kv": self._get_kv_cache_cpu_copy(indices),
            "index": self._get_index_cache_cpu_copy(indices),
        }
        if self.kpool_use_compress:
            snapshot["tail"] = self._get_tail_cpu_copy(req_pool_index)
        torch.npu.synchronize()
        return snapshot

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        torch.npu.synchronize()
        self._load_kv_cache_cpu_copy(kv_cache_cpu["kv"], indices)
        self._load_index_cache_cpu_copy(kv_cache_cpu["index"], indices)
        if self.kpool_use_compress:
            self._load_tail_cpu_copy(kv_cache_cpu["tail"], req_pool_index)
        torch.npu.synchronize()


class NPUDSATokenToKVPool(NPUMLATokenToKVPool):
    """DSA full-attention leaf for hybrid-linear models (Kimi K3.1) on Ascend.

    Translates the in-tree ``DSATokenToKVPool`` keyword contract that
    ``HybridLinearKVPool`` passes (index_kpool / skip_topk_layers / ...) into
    the NPU DSA buffer layout the Ascend indexer kernels expect.
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        kv_lora_rank: int,
        dtype: torch.dtype,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        index_head_dim: int,
        enable_memory_saver: bool,
        kv_cache_dim: Optional[int] = None,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        tail_extra_slots: int = 0,
        max_running_requests: Optional[int] = None,
        skip_topk_layers: Optional[Sequence[bool]] = None,
        kv_scale_ue8m0: bool = False,
        fp8_cast_on_write: bool = False,
        use_fp4_indexer: bool = False,
        enable_index_k_sharding: bool = False,
    ):
        # Accepted for signature compatibility with the in-tree DSATokenToKVPool
        # contract; the NPU indexer kernels manage fp8 latent + fp32 per-tile
        # scales internally and do not use the GPU-side ue8m0 / fp4 layouts.
        # fp8_cast_on_write is CUDA-only upstream (gated on _is_cuda), so it
        # stays inert here.
        self.kv_scale_ue8m0 = kv_scale_ue8m0
        self.fp8_cast_on_write = False
        self.use_fp4_indexer = use_fp4_indexer
        # index_kpool > 1 follows the NPU MLA pool's KPool-compress layout: the
        # base asserts compress is enabled and allocates the per-request tails
        # (replicated across CP ranks, so layer split needs no tail broadcast).
        unquantized_kv = dtype in (torch.bfloat16, torch.float16)
        self.shard_index_k = (
            enable_index_k_sharding and get_parallel().attn_dcp_size > 1
        )
        self.pd_index_k_with_kv = enable_index_k_sharding and unquantized_kv
        if skip_topk_layers is None:
            # Default (and draft-worker) pools index every full-attention layer.
            indexer_layer_ids = None
        else:
            # Compact full-attention ids that compute their own top-k; layers
            # reusing the previous layer's top-k get no index buffer.
            indexer_layer_ids = [
                i for i, skip in enumerate(skip_topk_layers) if not skip
            ]
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            index_head_dim=index_head_dim,
            index_page_size=page_size // index_kpool,
            indexer_layer_ids=indexer_layer_ids,
            kv_cache_dim=kv_cache_dim,
            index_kpool=index_kpool,
            index_kpool_compress=index_kpool_compress,
            tail_extra_slots=tail_extra_slots,
            max_running_requests=max_running_requests,
            skip_topk_layers=skip_topk_layers,
        )
