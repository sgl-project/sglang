from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import (
    Any,
    FrozenSet,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4 import (
    fused_k_norm_rope_flashmla,
    fused_store_cache,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import (
    KVLayout,
    is_valid_kv_layout_pair,
)
from sglang.kernels.ops.attention.dsv4.kv_norm_rope_store import (
    fused_k_norm_rope_uniform_fp8,
)
from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import layout
from sglang.kernels.ops.kvcache import dsa_index_k_cache, dsv4_main_kv_store
from sglang.kernels.ops.kvcache.dsv4_c128_cleanup import (
    clear_unaccepted_c128_draft_states,
)
from sglang.kernels.ops.kvcache.dsv4_main_kv_store import NopeFp8RopeBf16Pack
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.indexer_quant import use_dsv41_int8_indexer
from sglang.srt.layers.attention.hip_flash_mla import resolve_hip_flashmla_backend
from sglang.srt.mem_cache.base_hisparse_memory_pool import (
    HiSparseDevicePoolMappingMixin,
)
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.deepseek_v4_buffer_info import (
    DSV4CheckpointBufferInfo,
    DSV4CompressedBufferInfo,
    DSV4IndexerBufferInfo,
    DSV4PagedBufferInfo,
)
from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool
from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.srt.runtime_context import get_exec, get_platform, get_spec
from sglang.srt.utils import ceil_div, is_gfx95_supported, is_hip
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)

_is_hip = is_hip()

ONLINE_C128 = not _is_hip and envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()


def get_dsv4_indexer_bytes_per_token(index_head_dim: int, use_fp4_indexer: bool) -> int:
    """Return payload and quant-scale bytes for one compressed indexer token."""
    if use_fp4_indexer:
        return index_head_dim // 2 + index_head_dim // 32
    return index_head_dim + index_head_dim // 128 * 4


def get_compress_state_ring_size(compress_ratio: int, num_draft_tokens: int = 0) -> int:
    """Rows per request ring; num_draft_tokens == 0 means no speculative decoding."""
    assert compress_ratio in [2, 4, 128], f"Unsupported {compress_ratio = }"
    is_speculative = num_draft_tokens > 0
    if compress_ratio == 2:
        # Two positions are one pair, addressed by position % ring_size; a
        # speculative ring must be wider than the draft window: pow2 >= 2 + drafts.
        if not is_speculative:
            return 2
        return 1 << (num_draft_tokens + 1).bit_length()
    # Online c128 keeps one (max, sum, kv) state per index instead of a 128-slot
    # ring of raw tokens, so ring_size collapses to 1.
    if compress_ratio == 128 and ONLINE_C128:
        if is_speculative and not envs.SGLANG_EXPERIMENTAL_ONLINE_C128_MTP.get():
            raise AssertionError("online c128 does not support MTP")
        return 1
    if is_speculative:
        return 16 if compress_ratio == 4 else 256
    else:
        return 8 if compress_ratio == 4 else 128


def resolve_compress_state_ring_size(compress_ratio: int) -> int:
    """Ring size under the published spec config. The pool allocates by this
    and the configurator budgets by it, so both must call the same function."""
    spec = get_spec()
    num_draft_tokens = (
        0
        if spec.speculative_algorithm is None
        else spec.speculative_num_draft_tokens or 0
    )
    return get_compress_state_ring_size(compress_ratio, num_draft_tokens)


def collect_sources_by_ratio(
    compression_ratios: Sequence[int], kv_source_layers: Sequence[int], stage: range
) -> dict[int, List[int]]:
    """Layers owning compressed storage: all of ratios 4/128, kv_sources of 1/2."""
    for idx in stage:
        ratio = compression_ratios[idx]
        if ratio not in (0, 1, 2, 4, 128):
            raise ValueError(f"Unsupported compression ratio: {ratio}")

    sources_by_ratio: dict[int, List[int]] = {}
    for ratio in (4, 128, 1, 2):
        if ratio in (1, 2):
            layers = [
                l
                for l in kv_source_layers
                if l in stage and compression_ratios[l] == ratio
            ]
        else:
            layers = [l for l in stage if compression_ratios[l] == ratio]
        if layers:
            sources_by_ratio[ratio] = layers
    return sources_by_ratio


def get_compress_state_write_pad(compress_ratio: int, ring_size: int) -> int:
    """Largest draft-token count this ring can serve; mirrors `mtp_pad` in
    `c_plan.cuh`, where the bound is derived."""
    window_size = compress_ratio * (2 if compress_ratio == 4 else 1)
    return ring_size - window_size + 2 if ring_size > window_size else 0


def is_dspark_spec() -> bool:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec_algorithm = get_spec().speculative_algorithm
    return (
        spec_algorithm is not None
        and SpeculativeAlgorithm.from_string(spec_algorithm).is_dspark()
    )


def uses_draft_swa_ring() -> bool:
    """Whether the DSpark draft keeps its SWA KV in a per-request ring, so no SWA
    state is tree-owned under encoder replay. The HIP backend still addresses the
    draft SWA through the target's paged full-to-SWA mapping."""
    return get_exec().features.enable_encoder_swa_bounded_replay and not _is_hip


def get_draft_swa_ring_size(
    sliding_window: int, max_draft_tokens: int, page_size: int
) -> int:
    # A draft block and a verify commit write past the committed window; whole
    # pages match the target request window's rows, so PD sends both as one list.
    return ceil_div(sliding_window + max_draft_tokens, page_size) * page_size


def get_swa_ring_size(sliding_window: int, is_speculative: bool = False) -> int:
    # A verify batch writes its draft tokens ahead of the committed position.
    spec_extra = (get_spec().speculative_num_draft_tokens - 1) if is_speculative else 0
    return sliding_window + spec_extra


def resolve_unified_kv_fp8(unified_fp8: Optional[bool] = None) -> bool:
    """Per-pool fp8 layout; None follows SGLANG_DSV4_UNIFIED_KV_FP8. False keeps this
    pool bf16 while target fused-Q still keys off the global switch."""
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_fp8,
    )

    return is_unified_kv_fp8() if unified_fp8 is None else bool(unified_fp8)


def _num_dsv4_physical_kv_pages(
    size: int, physical_page_size: int, logical_page_size: int
) -> int:
    # The paged allocator reserves one page at the logical page size, so the
    # highest token index is size + logical_page_size - 1.
    return ceil_div(size + logical_page_size, physical_page_size)


def resolve_compressed_kv_layout(
    kv_layout: KVLayout, compress_ratio: int, option: Optional[str] = None
) -> KVLayout:
    """Layout of one compress ratio's cache next to a ``kv_layout`` main cache.
    The ratio-1/2 latents are already e2m1 with per-16 e4m3 scales, so ``V41_FP4``
    is lossless for them; ratios 4 / 128 are not fp4-rounded and stay fp8."""
    if option is not None:
        option = option.lower()
        assert option in (
            "auto",
            "fp8",
            "fp4",
        ), f"unknown compressed KV layout {option!r}"
        if option == "auto":
            option = None
    if kv_layout is KVLayout.V4:
        assert option in (None, "fp8"), "the V4 main cache only pairs with V4 caches"
        return KVLayout.V4
    assert kv_layout.encoding is KVLayout.V41, f"{kv_layout} is not a main-cache layout"
    use_fp4 = option == "fp4" or (option is None and compress_ratio in (1, 2))
    encoding = KVLayout.V41_FP4 if use_fp4 else KVLayout.V41
    # The compressed cache must use the same arrangement as the main cache: the
    # decode kernel reads both with one geometry (see KVLayout.row_addressing).
    return encoding.with_interleaved(kv_layout.is_interleaved)


def flashmla_supports_v41_kv_layouts() -> bool:
    """Whether the installed FlashMLA advertises the V4.1 packed KV formats.

    The layouts themselves are just bytes per token, so a FlashMLA build without
    the 528 B (fp8) / 288 B (fp4) decode paths accepts the launch and only fails
    once a request needs attention. Both the standalone package used on PPU and
    the sgl-kernel copy used on CUDA document the formats in the decode entry
    point's docstring, so probe that.
    """

    def advertises(entry) -> bool:
        doc = getattr(entry, "__doc__", None) or ""
        return "528" in doc and "288" in doc

    try:
        import flash_mla  # standalone build (PPU / PYTHONPATH installs)
    except Exception:
        flash_mla = None
    if flash_mla is not None and advertises(
        getattr(flash_mla, "flash_mla_with_kvcache", None)
    ):
        return True
    if is_sail():
        # SAIL dispatches the standalone wheel; NVIDIA capability is irrelevant.
        return False
    try:
        from sgl_kernel.flash_mla import flash_mla_with_kvcache
    except Exception:
        return False
    return advertises(flash_mla_with_kvcache)


def select_dsv4_kv_layout() -> Tuple[KVLayout, Optional[str]]:
    """The (main-cache layout, compressed-cache option) for a new DeepSeek-V4
    family pool; the V4.1 layouts exist only in SM100 / SM103 FlashMLA or gfx950
    AITER attention."""
    mode = envs.SGLANG_DSV4_KV_LAYOUT.get().lower()
    option = envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.get().lower()
    # The PPU MegaAttention reads the interleaved V4.1 rows that SAIL's "auto"
    # already selects; only CUDA MegaAttention needs the block-split layout.
    if (
        get_exec().kernel.dsv4_attn_backend == "flashmla_mega"
        and mode != "v41_new"
        and not is_sail()
    ):
        mode = "v41"
    if get_exec().kernel.dsv4_attn_backend == "trtllm":
        assert mode in ("auto", "v4") and option in ("auto", "fp8"), (
            "trtllm uses uniform FP8 pools, not the packed V4.1 KV layouts"
        )
        return KVLayout.V4, None
    if mode == "v4":
        return KVLayout.V4, None if option == "auto" else option
    assert mode in ("v41", "v41_new", "auto"), f"unknown SGLANG_DSV4_KV_LAYOUT={mode!r}"
    is_sm100 = (
        torch.cuda.is_available()
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability()[0] == 10
    )
    if _is_hip:
        supported = (
            is_gfx95_supported() and resolve_hip_flashmla_backend() == "aiter_sparse"
        )
        if mode == "auto" and not supported:
            return KVLayout.V4, None
        if not supported or mode == "v41_new":
            raise ValueError(
                "V4.1 KV layouts on HIP require gfx950 with aiter_sparse attention, "
                "which reads the block-split v41 layout"
            )
        if mode == "v41_new":
            raise ValueError(
                "the interleaved V4.1 layouts are CUDA/PPU only; gfx950 AITER reads "
                "the block-split v41 layout"
            )
        return KVLayout.V41, option
    # SAIL (PPU) ships the V4.1 packed layouts through its own FlashMLA build;
    # sm89 boards (M890P) run the same kernels for these formats.
    is_sail_sm89 = is_sail() and get_platform().device_sm >= 89
    if mode == "auto" and not (is_sm100 or is_sail_sm89):
        return KVLayout.V4, None
    assert is_sm100 or is_sail_sm89, (
        "the V4.1 KV cache layouts need an SM100 / SM103 GPU, or SAIL (PPU) sm89+"
    )
    assert flashmla_supports_v41_kv_layouts(), (
        "SGLANG_DSV4_KV_LAYOUT selects a V4.1 layout but the installed FlashMLA "
        "does not advertise the 528 B / 288 B KV formats; upgrade flash_mla or "
        "unset SGLANG_DSV4_KV_LAYOUT"
    )
    # The PPU FlashMLA reads a token's scales at the tail of its own row, i.e. the
    # interleaved arrangement, so SAIL defaults to V41_NEW. CUDA defaults to the
    # block-split V41 that pairs with the sgl-kernel FlashMLA build.
    if is_sail_sm89 and mode == "v41":
        raise ValueError(
            "SAIL FlashMLA requires token-interleaved V4.1 caches; use auto or v41_new"
        )
    interleaved = mode == "v41_new" or (mode == "auto" and is_sail_sm89)
    return (KVLayout.V41_NEW if interleaved else KVLayout.V41), option


class DeepSeekV4SingleKVPool(KVCache):
    # Paged FlashMLA main-KV format of this pool's rows.
    kv_layout: KVLayout = KVLayout.V4

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        kv_layout: Union[str, KVLayout] = KVLayout.V4,
        global_page_size: Optional[int] = None,
    ):
        super().__init__(
            size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
        )
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.global_page_size = global_page_size or page_size

        # Paged FlashMLA layout of this pool's pages; see KVLayout.
        self.kv_layout = KVLayout.parse(kv_layout)
        self.scale_pad = 1
        self.quantize_block_size = self.kv_layout.tile_size
        # V4 keeps its 64 RoPE dims in bf16; the V4.1 layouts quantize them too.
        self.rope_storage_dtype = torch.bfloat16
        self.k_with_scale_buffer_dtype = torch.int8
        self._create_buffers()

    def paged_buffer_info(self) -> DSV4PagedBufferInfo:
        return DSV4PagedBufferInfo.from_buffers(
            self.kv_buffer, page_slots=self.page_size, layout=self.kv_layout.value
        )

    def _create_buffers(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                self.kv_buffer = [
                    self.create_buffer(
                        num_pages=_num_dsv4_physical_kv_pages(
                            self.size, self.page_size, self.global_page_size
                        ),
                    )
                    for _ in range(self.layer_num)
                ]

    def get_bytes_per_token(self) -> int:
        if self.kv_layout is not KVLayout.V4:
            assert self.qk_nope_head_dim + self.qk_rope_head_dim == 512
            return self.kv_layout.bytes_per_token
        dim_per_token = (
            self.qk_nope_head_dim
            + self.qk_rope_head_dim * self.rope_storage_dtype.itemsize
            + self.qk_nope_head_dim // self.quantize_block_size
            + self.scale_pad
        )
        return dim_per_token

    def create_buffer(self, *, num_pages: int):
        bytes_per_token = self.get_bytes_per_token()
        self.kv_cache_total_dim = bytes_per_token
        self.bytes_per_page_padded = self.kv_layout.page_bytes(self.page_size)

        if self.kv_layout is KVLayout.V4:
            assert bytes_per_token == 448 + 64 * 2 + 8, (
                "DSV4 KV layout: qk_nope_head_dim FP8 (448) + qk_rope_head_dim BF16 "
                "(64*2) + nope FP8 scales + scale_pad = 584 bytes/token"
            )
            assert (
                self.bytes_per_page_padded
                == ceil_div(self.page_size * bytes_per_token, 576) * 576
            )
        assert self.store_dtype == torch.uint8

        return torch.zeros(
            num_pages,
            self.bytes_per_page_padded,
            dtype=self.store_dtype,
            device=self.device,
        )

    def set_key_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    ):
        assert self.kv_layout is KVLayout.V4, (
            "the (fp8 nope, bf16 rope, 7 scales) pack is the V4 layout; "
            f"a {self.kv_layout.value} pool is written through set_key_buffer_fused"
        )
        dsv4_main_kv_store.SetKAndS.execute(
            pool=self,
            buf=self.kv_buffer[layer_id],
            loc=loc,
            nope_fp8_rope_bf16_pack=cache_nope_fp8_rope_bf16_pack,
        )

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        """Quantize ``cache_k`` ``[n, 512]`` bf16 into this pool's layout at ``loc``.
        ``freqs_cis`` (V4.1 only) rotates the RoPE tail in-kernel, so the input is
        the un-rotated latent and the fp4 / fp8 rounding happens once."""
        return fused_store_cache(
            input=cache_k,
            cache=self.kv_buffer[layer_id],
            indices=loc,
            page_size=self.page_size,
            type="flashmla",
            layout=self.kv_layout,
            freqs_cis=freqs_cis,
        )

    def get_key_buffer(self, layer_id: int):
        if self.store_dtype != self.dtype:
            return self.kv_buffer[layer_id - self.start_layer].view(self.dtype)

        return self.kv_buffer[layer_id]

    def set_kv_buffer(self, *args, **kwargs) -> None:
        raise NotImplementedError()

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError("Use get_key_buffer instead.")

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Use get_key_buffer instead.")

    def _cpu_copy_offsets(self, indices: torch.Tensor) -> torch.Tensor:
        kv_layout = (
            KVLayout.UNIFORM_FP8
            if isinstance(self, DeepSeekV4UniformFP8KVPool)
            else self.kv_layout
        )
        loc = indices.to(self.device, dtype=torch.int64)
        page = loc // self.page_size
        slot = loc % self.page_size
        data_stride, scale_base, scale_stride = kv_layout.row_addressing(self.page_size)
        byte = torch.arange(kv_layout.bytes_per_token, device=self.device)
        return page[:, None] * self.bytes_per_page_padded + torch.where(
            byte < kv_layout.data_bytes,
            slot[:, None] * data_stride + byte,
            scale_base + slot[:, None] * scale_stride + byte - kv_layout.data_bytes,
        )

    def get_cpu_copy(self, indices: torch.Tensor):
        offsets = self._cpu_copy_offsets(indices)
        return [
            buf.view(torch.uint8).flatten()[offsets].to("cpu", copy=True)
            for buf in self.kv_buffer
        ]

    def load_cpu_copy(self, kv_cache_cpu, indices: torch.Tensor):
        offsets = self._cpu_copy_offsets(indices)
        for buf, layer_cpu in zip(self.kv_buffer, kv_cache_cpu):
            buf.view(torch.uint8).flatten()[offsets] = layer_cpu.to(self.device)


class DeepSeekV4UniformFP8KVPool(DeepSeekV4SingleKVPool):
    """Each token is 448 NoPE + 64 RoPE contiguous e4m3 values, without in-cache
    scales or per-page padding; the backend supplies the dequant scale."""

    def get_bytes_per_token(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def paged_buffer_info(self) -> DSV4PagedBufferInfo:
        # kv_layout stays V4 for the attention backend, but the rows are
        # 512-byte uniform FP8 that the V4 token-granular copy cannot split.
        return DSV4PagedBufferInfo.from_buffers(
            self.kv_buffer, page_slots=self.page_size, layout="uniform_fp8"
        )

    def create_buffer(self, *, num_pages: int):
        bytes_per_token = self.get_bytes_per_token()
        assert bytes_per_token == 512, (
            "DSV4 uniform-FP8 KV layout: qk_nope_head_dim (448) + "
            "qk_rope_head_dim (64), all e4m3 = 512 bytes/token"
        )
        self.kv_cache_total_dim = bytes_per_token
        self.bytes_per_page_padded = self.page_size * bytes_per_token

        return torch.zeros(
            num_pages,
            self.page_size * bytes_per_token,
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )

    def get_key_buffer(self, layer_id: int):
        return self.kv_buffer[layer_id]

    def set_key_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    ):
        raise NotImplementedError(
            "The packed NopeFp8RopeBf16Pack store does not apply to the "
            "uniform-FP8 pool; use set_key_buffer_fused."
        )

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        """Store normed/roped rows as e4m3 with the backend's fixed unit scale;
        uint8 views work around index_put not supporting FP8 dtypes."""

        assert freqs_cis is None, "the uniform-FP8 pool takes finished (rotated) rows"
        assert cache_k.dim() == 2 and cache_k.shape[1] == self.kv_cache_total_dim
        self.kv_buffer[layer_id].view(torch.uint8).view(-1, self.kv_cache_total_dim)[
            loc.long()
        ] = cache_k.to(torch.float8_e4m3fn).view(torch.uint8)


class HiSparseC4DevicePool(HiSparseDevicePoolMappingMixin, DeepSeekV4SingleKVPool):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: int | None = None,
        end_layer: int | None = None,
        kv_layout: Union[str, KVLayout] = KVLayout.V4,
        global_page_size: int | None = None,
    ):
        super().__init__(
            size,
            page_size,
            dtype,
            qk_nope_head_dim,
            qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
            global_page_size=global_page_size,
            kv_layout=kv_layout,
        )
        # The HiSparse transfer kernels hardcode the V4 token layout.
        assert self.kv_layout is KVLayout.V4, (
            f"HiSparse C4 pools support the V4 layout only, got {self.kv_layout}"
        )

        self.data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.kv_buffer],
            dtype=torch.uint64,
            device=self.device,
        )
        self.compress_ratio = 4

    def translate_loc_from_full_to_compressed(self, full_indices: torch.Tensor):
        mask = (full_indices + 1) % self.compress_ratio == 0
        compressed_indices = full_indices[mask] // self.compress_ratio
        return compressed_indices

    def translate_loc_to_hisparse_device(self, compressed_indices: torch.Tensor):
        return (
            super().translate_loc_to_hisparse_device(compressed_indices).to(torch.int32)
        )

    def set_key_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack,
    ):
        loc = self.translate_loc_to_hisparse_device(loc)
        super().set_key_buffer(layer_id, loc, cache_nope_fp8_rope_bf16_pack)

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        loc = self.translate_loc_to_hisparse_device(loc)
        return super().set_key_buffer_fused(layer_id, loc, cache_k, freqs_cis)

    def get_cpu_copy(
        self, indices: torch.Tensor, mamba_indices=None, req_pool_index=None
    ):
        # Caller passes compressed indices; this pool stores in hisparse-device coords.
        device_indices = self.translate_loc_to_hisparse_device(indices)
        return super().get_cpu_copy(device_indices)

    def load_cpu_copy(
        self,
        kv_cache_cpu,
        indices: torch.Tensor,
        mamba_indices=None,
        req_pool_index=None,
    ):
        device_indices = self.translate_loc_to_hisparse_device(indices)
        super().load_cpu_copy(kv_cache_cpu, device_indices)


# Low-ratio indexer-K pool page, in compressed slots: the DeepGEMM indexer reads
# K in blocks of at most 128 and sglang's JIT metadata builder asserts 64.
def dsv41_index_page_size() -> int:
    from sglang.srt.layers.deep_gemm_wrapper.configurer import (
        DEEPGEMM_PAGED_SPARSE_MQA_LOGITS,
    )

    if DEEPGEMM_PAGED_SPARSE_MQA_LOGITS:
        return 128
    return 64


DSV41_INDEX_PAGE_SIZE = dsv41_index_page_size()


class DeepSeekV4IndexerPool(KVCache):
    quant_block_size = 128
    index_k_with_scale_buffer_dtype = torch.uint8

    @property
    def index_key_bytes_per_token(self) -> int:
        # GetKAndS uses the physical key width, excluding its four scale bytes.
        return self.index_head_dim // 2 if self.use_fp4_indexer else self.index_head_dim

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        index_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        use_fp4_indexer: Optional[bool] = None,
        global_page_size: Optional[int] = None,
    ):
        super().__init__(
            size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
        )
        self.index_head_dim = index_head_dim
        self.index_page_size = self.page_size
        self.global_page_size = global_page_size or page_size
        if use_fp4_indexer is None:
            use_fp4_indexer = get_exec().kernel.enable_deepseek_v4_fp4_indexer
        self.use_fp4_indexer = use_fp4_indexer
        self.uses_aiter_fp4_layout = _is_hip and self.use_fp4_indexer
        # Low-ratio pools round to nearest even; c4 keeps threshold rounding.
        self.index_k_rne = False
        # aiter's row-group page-8 layout inside each page (pack_kv_cache): page size and shapes
        # are unchanged but the bytes are not, so PD peers must use the same layout and a
        # persisted cache written under the other one must be cleared before switching
        self.index_k_page8 = False

        self._create_buffer()

    def get_bytes_per_token(self) -> int:
        return get_dsv4_indexer_bytes_per_token(
            self.index_head_dim, self.use_fp4_indexer
        )

    @property
    def packed_bytes_per_token(self) -> int:
        """K-side bytes per token in the cache buffer (excludes scales)."""
        return self.index_key_bytes_per_token

    def _create_buffer(self):
        page_bytes = self.page_size * self.get_bytes_per_token()
        # Same page count as the KV pool of this ratio: PD registers both by page.
        num_pages = _num_dsv4_physical_kv_pages(
            self.size, self.page_size, self.global_page_size
        )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                if self.uses_aiter_fp4_layout:
                    self.index_k_payload_buffer = [
                        torch.zeros(
                            (num_pages, 1, 4, self.page_size, 16),
                            dtype=torch.uint8,
                            device=self.device,
                        ).view(torch.float4_e2m1fn_x2)
                        for _ in range(self.layer_num)
                    ]
                    self.index_k_scale_buffer = [
                        torch.zeros(
                            (num_pages, 1, 4, self.page_size),
                            dtype=torch.uint8,
                            device=self.device,
                        )
                        for _ in range(self.layer_num)
                    ]
                    self.index_k_with_scale_buffer = None
                    return

                self.index_k_with_scale_buffer = [
                    torch.zeros(
                        num_pages,
                        page_bytes,
                        dtype=self.index_k_with_scale_buffer_dtype,
                        device=self.device,
                    )
                    for _ in range(self.layer_num)
                ]

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError()

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def set_kv_buffer(self, *args, **kwargs) -> None:
        raise NotImplementedError()

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_k_with_scale_buffer[layer_id]

    def contiguous_page_row_buffers(self) -> List[torch.Tensor]:
        """2D page rows: fused key/scale for CUDA FP8 or FP4; separate payload
        and scale for the HIP FP4 layout."""
        if self.index_k_with_scale_buffer is not None:
            return self.index_k_with_scale_buffer
        return [
            buf.view(torch.uint8).flatten(1)
            for buf in (*self.index_k_payload_buffer, *self.index_k_scale_buffer)
        ]

    def indexer_buffer_info(self) -> DSV4IndexerBufferInfo:
        if self.index_k_with_scale_buffer is not None:
            return DSV4IndexerBufferInfo(
                key=DSV4PagedBufferInfo.from_buffers(
                    self.index_k_with_scale_buffer,
                    page_slots=self.index_page_size,
                    layout="index_fused",
                )
            )
        page_slots = self.index_k_payload_buffer[0].shape[3]
        scale_slots = self.index_k_scale_buffer[0].shape[3]
        if scale_slots != page_slots:
            raise ValueError(
                "FP4 indexer payload and scale must agree on slots per page: "
                f"payload={page_slots}, scale={scale_slots}"
            )
        rows = self.contiguous_page_row_buffers()
        key_layers = len(self.index_k_payload_buffer)
        return DSV4IndexerBufferInfo(
            key=DSV4PagedBufferInfo.from_buffers(
                rows[:key_layers], page_slots=page_slots, layout="index_fp4"
            ),
            scale=DSV4PagedBufferInfo.from_buffers(
                rows[key_layers:], page_slots=page_slots, layout="index_fp4"
            ),
        )

    def get_index_k_fp4_payload_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_k_payload_buffer[layer_id]

    def get_index_k_fp4_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_k_scale_buffer[layer_id]

    def get_index_k_scale_buffer(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        buf = self.index_k_with_scale_buffer[layer_id]
        return dsa_index_k_cache.GetKAndS.execute(
            self,
            buf,
            page_indices=page_indices,
            seq_len_tensor=seq_len_tensor,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        dsa_index_k_cache.SetKAndS.execute(
            pool=self, buf=buf, loc=loc, index_k=index_k, index_k_scale=index_k_scale
        )

    def set_index_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        return fused_store_cache(
            input=cache_k,
            cache=self.index_k_with_scale_buffer[layer_id - self.start_layer],
            indices=loc,
            page_size=self.page_size,
            type="indexer",
        )

    def set_index_fp4(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        if self.uses_aiter_fp4_layout:
            # the FlyDSL kernels read the fp4 payload and the packed ue8m0 scales
            # from two buffers
            from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache_hip import (
                store_fp4_index_k_cache_split,
            )

            return store_fp4_index_k_cache_split(
                cache_k,
                self.index_k_payload_buffer[layer_id - self.start_layer],
                self.index_k_scale_buffer[layer_id - self.start_layer],
                loc,
                page_size=self.page_size,
                rne=self.index_k_rne,
                page8=self.index_k_page8,
            )
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
            store_fp4_index_k_cache,
        )

        return store_fp4_index_k_cache(
            input=cache_k,
            cache=self.index_k_with_scale_buffer[layer_id - self.start_layer],
            loc=loc,
            page_size=self.page_size,
            rne=self.index_k_rne,
        )

    def get_index_k_fp4(
        self, layer_id: int, slots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Packed fp4 rows at `slots`: (payload int8 [n, 64], scales int32 [n]),
        from the page layout [page_size * 64 payload | page_size * 4 scale]."""
        assert self.use_fp4_indexer, "packed readback only applies to the fp4 layout"
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        if buf.is_cuda:
            from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import (
                gather_fp4_index_k,
            )

            return gather_fp4_index_k(buf, slots, page_size=self.page_size)
        slots = slots.to(torch.int64)
        p = self.page_size
        page, off = (slots // p).unsqueeze(-1), slots % p
        payload_cols = (off * 64).unsqueeze(-1) + torch.arange(64, device=buf.device)
        scale_cols = (p * 64 + off * 4).unsqueeze(-1) + torch.arange(
            4, device=buf.device
        )
        payload = buf[page, payload_cols].view(torch.int8)  # [n, 64]
        scales = buf[page, scale_cols].contiguous().view(torch.int32).squeeze(-1)
        return payload, scales

    def get_index_k_int8(
        self, layer_id: int, slots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """INT8 rows at `slots`: (payload int8 [n, 128], fp32 scales [n]),
        from the page layout [page_size * 128 payload | page_size * 4 scale]."""
        from sglang.kernels.ops.attention.dsv4.int8_indexer import gather_int8_index_k

        assert not self.use_fp4_indexer, (
            "int8 readback only applies to the non-fp4 132-byte layout"
        )
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        return gather_int8_index_k(buf, slots, self.page_size)

    def get_index_k_dequant(
        self, layer_id: int, slots: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Dequantized bf16 [n, index_head_dim] index K; `slots` None reads the pool."""
        from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE

        assert self.use_fp4_indexer, "dequant readback only applies to the fp4 layout"
        buf = self.index_k_with_scale_buffer[layer_id - self.start_layer]
        if slots is None:
            slots = torch.arange(self.size, device=buf.device)
        slots = slots.to(torch.int64)
        # Page layout: see get_index_k_fp4.
        p = self.page_size
        page, off = (slots // p).unsqueeze(-1), slots % p
        payload_cols = (off * 64).unsqueeze(-1) + torch.arange(64, device=buf.device)
        scale_cols = (p * 64 + off * 4).unsqueeze(-1) + torch.arange(
            4, device=buf.device
        )
        u = buf[page, payload_cols].view(torch.uint8)  # [n, 64]
        codes = torch.stack([u & 0x0F, (u >> 4) & 0x0F], dim=-1)  # [n, 64, 2]
        vals = DSV4_DEQUANT_FP4_TABLE.to(buf.device)[codes.long()].flatten(
            1
        )  # [n, 128]
        exps = buf[page, scale_cols].to(torch.int32) & 0xFF  # [n, 4]
        scales = torch.exp2(exps.float() - 127).repeat_interleave(32, dim=-1)
        return (vals * scales).to(torch.bfloat16)

    @property
    def _scale_bytes_per_token(self) -> int:
        return self.get_bytes_per_token() - self.packed_bytes_per_token

    def _gather_per_token_index_k_scale(
        self, layer_id: int, loc: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-loc inverse of the indexer store path; returns uint8 (k, scale)."""
        if self.index_k_with_scale_buffer is None:
            raise NotImplementedError(
                "CPU token copy does not support split AITER FP4 index pages"
            )
        buf = self.index_k_with_scale_buffer[layer_id]
        num_tokens = loc.shape[0]
        buf_numel_per_page = buf.shape[1]
        page_size = self.page_size
        k_bytes = self.packed_bytes_per_token
        s_bytes_per_token = self._scale_bytes_per_token
        s_offset_in_page = page_size * k_bytes
        device = buf.device

        loc_i64 = loc.to(torch.int64)
        loc_page = loc_i64 // page_size
        loc_slot = loc_i64 % page_size

        flat_buf = buf.flatten()
        k_offsets = (loc_page * buf_numel_per_page + loc_slot * k_bytes)[
            :, None
        ] + torch.arange(k_bytes, dtype=torch.int64, device=device)[None, :]
        index_k = flat_buf[k_offsets.flatten()].view(num_tokens, k_bytes).contiguous()

        s_offsets = (
            loc_page * buf_numel_per_page
            + s_offset_in_page
            + loc_slot * s_bytes_per_token
        )[:, None] + torch.arange(s_bytes_per_token, dtype=torch.int64, device=device)[
            None, :
        ]
        index_k_scale = (
            flat_buf[s_offsets.flatten()]
            .view(num_tokens, s_bytes_per_token)
            .contiguous()
        )
        return index_k, index_k_scale

    def _scatter_per_token_index_k_scale(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k_bytes: torch.Tensor,
        index_k_scale_bytes: torch.Tensor,
    ):
        if self.index_k_with_scale_buffer is None:
            raise NotImplementedError(
                "CPU token copy does not support split AITER FP4 index pages"
            )
        buf = self.index_k_with_scale_buffer[layer_id]
        buf_numel_per_page = buf.shape[1]
        page_size = self.page_size
        k_bytes = self.packed_bytes_per_token
        s_bytes_per_token = self._scale_bytes_per_token
        s_offset_in_page = page_size * k_bytes
        device = buf.device

        loc_i64 = loc.to(torch.int64)
        loc_page = loc_i64 // page_size
        loc_slot = loc_i64 % page_size

        flat_buf = buf.flatten()
        k_offsets = (loc_page * buf_numel_per_page + loc_slot * k_bytes)[
            :, None
        ] + torch.arange(k_bytes, dtype=torch.int64, device=device)[None, :]
        flat_buf[k_offsets.flatten()] = index_k_bytes.contiguous().view(-1)

        s_offsets = (
            loc_page * buf_numel_per_page
            + s_offset_in_page
            + loc_slot * s_bytes_per_token
        )[:, None] + torch.arange(s_bytes_per_token, dtype=torch.int64, device=device)[
            None, :
        ]
        flat_buf[s_offsets.flatten()] = index_k_scale_bytes.contiguous().view(-1)

    def get_cpu_copy(self, indices: torch.Tensor):
        if indices.numel() == 0:
            return [
                {"index_k": None, "index_k_scale": None} for _ in range(self.layer_num)
            ]

        loc = indices.to(self.device, dtype=torch.int64)
        layers_cpu = []
        for layer_id in range(self.layer_num):
            index_k, index_k_scale = self._gather_per_token_index_k_scale(layer_id, loc)
            layers_cpu.append(
                {
                    "index_k": index_k.to("cpu", copy=True),
                    "index_k_scale": index_k_scale.to("cpu", copy=True),
                }
            )
        return layers_cpu

    def load_cpu_copy(self, kv_cache_cpu, indices: torch.Tensor):
        if indices.numel() == 0:
            return

        loc = indices.to(self.device, dtype=torch.int64)
        for layer_id, layer_cpu in enumerate(kv_cache_cpu):
            if layer_cpu["index_k"] is None:
                continue
            index_k = layer_cpu["index_k"].to(self.device, non_blocking=True)
            index_k_scale = layer_cpu["index_k_scale"].to(
                self.device, non_blocking=True
            )
            self._scatter_per_token_index_k_scale(layer_id, loc, index_k, index_k_scale)


class _CompressedPoolConfig(NamedTuple):
    kv_size: int
    state_size: int
    state_dtype: torch.dtype
    indexer_size: Optional[int] = None


class DeepSeekV4LayerItem(NamedTuple):
    compress_ratio: Literal[0, 1, 2, 4, 128]
    # Layer index inside compress_kv_pool. Ratios 1/2 share a pool layer across the
    # kv_source layer that writes it and the layers that read it.
    compress_layer_id: int
    compress_kv_pool: Optional[DeepSeekV4SingleKVPool] = None


# re-exported: the pool allocates the rows, but the kernels that write them own the
# layout (see unified_kv_kernels/layout.py)
DSV4_FP8_NOPE_ROW_BYTES = layout.DSV4_FP8_NOPE_ROW_BYTES
DSV4_FP8_QUANT_TILE = layout.DSV4_FP8_QUANT_TILE


def dsv4_unified_row_bytes(
    qk_nope_head_dim: int, qk_rope_head_dim: int, fp8: bool
) -> int:
    """Bytes one unified_kv token occupies, summed over both pools."""
    if not fp8:
        return (qk_nope_head_dim + qk_rope_head_dim) * 2
    num_tiles = -(-qk_nope_head_dim // DSV4_FP8_QUANT_TILE)
    scale_bytes = 2 * num_tiles
    # not an assert: sizing runs under -O too, and a silently skipped check here
    # overreports capacity
    if qk_nope_head_dim + scale_bytes > DSV4_FP8_NOPE_ROW_BYTES:
        raise ValueError(
            f"fp8 nope row overflows: {qk_nope_head_dim} latent values at 1 B + "
            f"{scale_bytes} B scales > {DSV4_FP8_NOPE_ROW_BYTES} B stride"
        )
    return DSV4_FP8_NOPE_ROW_BYTES + qk_rope_head_dim * 2


# The following kv pool follows ATOM's unified_kv kernel layout.
class DeepSeekV4UnifiedKVPool:
    """
    Layout (bf16):
    unified_kv[L]: ``[swa_pages + padded_compress_rows, head_dim]`` bf16

    Layout (fp8, ``SGLANG_DSV4_UNIFIED_KV_FP8``) -- two parallel pools with the
    same row count, so a row index addresses both:
    unified_kv[L]      (nope): ``[rows, 512]`` fp8, see DSV4_FP8_NOPE_ROW_BYTES
    unified_kv_rope[L] (rope): ``[rows, qk_rope_head_dim]`` bf16, never quantized

    - rows ``[0, swa_pages)``   = SWA ring (``req_pool_indices * swa_window + pos % swa_window``)
    - rows ``[swa_pages, ...)`` = compressed (``swa_pages + page_index``)
    """

    K_PER_BLOCK = {0: 0, 4: 32, 128: 1}

    def __init__(
        self,
        *,
        stage_ratios: List[int],
        num_slots: int,
        num_blocks: int,
        page_size: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        device: str,
        memory_saver_adapter,
        custom_mem_pool,
        swa_ring_size: int,
        fp8: bool = False,
    ):
        self.swa_ring_size = swa_ring_size
        self.fp8 = fp8
        self.rope_head_dim = qk_rope_head_dim
        self.head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.num_slots = num_slots
        self.swa_pages = num_slots * self.swa_ring_size
        self.num_blocks = num_blocks
        self.page_size = page_size
        self.k_per_block = dict(self.K_PER_BLOCK)

        bufs = []
        rope_bufs = []
        with memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(custom_mem_pool)
                if custom_mem_pool
                else nullcontext()
            ):
                for ratio in stage_ratios:
                    # Pad by one extra page. The KV pool reserves a null slot
                    # (token indices run 1..size).
                    compress_rows = self.num_blocks * self.k_per_block[ratio]
                    rows_per_page = self.page_size // ratio if ratio else 0
                    padded_compress_rows = compress_rows + rows_per_page
                    rows = self.swa_pages + padded_compress_rows
                    if self.fp8:
                        bufs.append(
                            torch.zeros(
                                rows,
                                DSV4_FP8_NOPE_ROW_BYTES,
                                dtype=torch.float8_e4m3fn,
                                device=device,
                            )
                        )
                        rope_bufs.append(
                            torch.zeros(
                                rows,
                                self.rope_head_dim,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                        )
                    else:
                        bufs.append(
                            torch.zeros(
                                rows,
                                self.head_dim,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                        )
                        rope_bufs.append(None)
        self.kv_buffer = bufs
        self.kv_buffer_rope = rope_bufs

    def get_unified_kv(self, local_layer_id: int) -> torch.Tensor:
        return self.kv_buffer[local_layer_id]

    def get_unified_kv_rope(self, local_layer_id: int) -> torch.Tensor:
        assert self.fp8, "rope pool only exists under SGLANG_DSV4_UNIFIED_KV_FP8"
        return self.kv_buffer_rope[local_layer_id]

    def get_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        if self.fp8:
            # one ptr/layer; PD uses get_contiguous_buf_infos / SWA_RING
            raise NotImplementedError(
                "get_buf_infos describes one pool per layer; the fp8 rope pool "
                "would be dropped (SGLANG_DSV4_UNIFIED_KV_FP8=1)."
            )
        data_ptrs = [b.data_ptr() for b in self.kv_buffer]
        data_lens = [b.nbytes for b in self.kv_buffer]
        item_lens = [b[0].nbytes for b in self.kv_buffer]
        return data_ptrs, data_lens, item_lens


# Per compression ratio: KV, RoPE, indexer key and indexer scale region names.
_DSV4_REGION_NAMES = {
    1: (
        PoolName.DEEPSEEK_V4_C1,
        None,
        PoolName.DEEPSEEK_V4_C1_INDEXER,
        PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE,
    ),
    2: (
        PoolName.DEEPSEEK_V4_C2,
        None,
        PoolName.DEEPSEEK_V4_C2_INDEXER,
        PoolName.DEEPSEEK_V4_C2_INDEXER_SCALE,
    ),
    4: (
        PoolName.DEEPSEEK_V4_C4,
        PoolName.DEEPSEEK_V4_C4_ROPE,
        PoolName.DEEPSEEK_V4_C4_INDEXER,
        PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE,
    ),
    128: (PoolName.DEEPSEEK_V4_C128, PoolName.DEEPSEEK_V4_C128_ROPE, None, None),
}


class ExtraHostRegion(msgspec.Struct, frozen=True, kw_only=True):
    """Device buffers a subclass keeps beside the compressed-KV layout, which
    HiCache mirrors page by page, keyed by the main pool's page id."""

    pool_name: PoolName
    device_pool: Any
    # [main pages, bytes per main page] uint8 views, one per owning layer.
    device_buffers: list
    item_bytes: int
    # Stage-local transfer layer id -> index into device_buffers.
    layer_mapping: dict


class DeepSeekV4TokenToKVPool(BaseSWAKVPool):
    # object.__new__ stubs (disagg wire test) skip __init__; False is the env
    # default, so the fp8 PD/HiCache refuses don't AttributeError on them.
    _unified_kv_fp8 = False

    def __init__(
        self,
        max_num_reqs: int,
        swa_size: int,
        c4_size: int,
        c128_size: int,
        c4_state_pool_size: int,
        c128_state_pool_size: int,
        page_size: int,
        swa_page_size: int,
        dtype: torch.dtype,
        c4_state_dtype: torch.dtype,
        c128_state_dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        indexer_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        compression_ratios: List[int],
        sliding_window: int = 128,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        enable_hisparse: bool = False,
        online_mtp_max_draft_tokens: int = 0,
        num_req_slots: Optional[int] = None,
        unified_fp8: Optional[bool] = None,
        kv_source_layers: Sequence[int] = (),
        full_size: Optional[int] = None,
        is_draft_worker: bool = False,
        kv_layout: Union[str, KVLayout] = KVLayout.V4,
        compressed_kv_layout: Optional[str] = None,
    ):
        super().__init__(
            swa_size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
        )
        # Layout of the SWA (main) cache; compressed caches follow
        # resolve_compressed_kv_layout, so valid (main, extra) pairs form only here.
        self.kv_layout = KVLayout.parse(kv_layout)
        assert self.kv_layout in (
            KVLayout.V4,
            KVLayout.V41,
            KVLayout.V41_NEW,
        ), f"{self.kv_layout} is only valid for a compressed (extra) cache"
        self.compressed_kv_layout_option = compressed_kv_layout
        c4_logical_size = c128_size * 32

        self.max_num_reqs = max_num_reqs
        # PD preallocation can exceed max_num_reqs;
        # the SWA ring must cover every addressable req_pool_idx.
        self.num_req_slots = (
            num_req_slots if num_req_slots is not None else max_num_reqs + 1
        )
        self.c4_logical_size = c4_logical_size
        self.c128_size = c128_size
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_fp8,
            is_unified_kv_triton,
        )

        # Resolve the unified-kv gate before any sizing so the two cannot drift.
        self._unified_kv = is_unified_kv_triton()
        self._unified_kv_fp8 = resolve_unified_kv_fp8(unified_fp8)
        logger.info(
            "Initialize DeepSeekV4TokenToKVPool with "
            f"{max_num_reqs=} {swa_size=} {c4_size=} "
            f"{c4_logical_size=} {c128_size=} "
            f"{c4_state_pool_size=} {c128_state_pool_size=} "
            f"unified={self._unified_kv} unified_fp8={self._unified_kv_fp8}"
        )
        if is_unified_kv_fp8() and not self._unified_kv_fp8:
            logger.info(
                "SGLANG_DSV4_UNIFIED_KV_FP8 is on; this pool stays bf16 "
                "(unified_fp8=False)"
            )
        # Uniform 512-dim e4m3 layout for the trtllm attention backend
        self.uniform_fp8 = (
            not self._unified_kv
        ) and get_exec().kernel.dsv4_attn_backend == "trtllm"
        if self.uniform_fp8:
            assert self.kv_layout is KVLayout.V4, (
                "--dsv4-attn-backend trtllm keeps its own uniform 512-byte pages; "
                f"it cannot be combined with SGLANG_DSV4_KV_LAYOUT={self.kv_layout.value}"
            )
        c4_ring_size = self.get_ring_size(4)
        if self._unified_kv:
            # Unified C4 state is request-addressed: one ring per req slot,
            # so the caller-supplied, SWA-scaled size does not apply here.
            c4_state_pool_size = self.num_req_slots * c4_ring_size
        # Non-unified (fp8) keeps the caller-supplied, SWA-addressed size.
        c128_ring_size = self.get_ring_size(128)
        if ONLINE_C128:
            # Request-scoped C128 state must also cover PD preallocation slots.
            c128_state_pool_size = max(c128_state_pool_size, self.num_req_slots)
        else:
            # Offline C128 keeps a per-request raw state ring.
            c128_state_pool_size = max(
                c128_state_pool_size, self.num_req_slots * c128_ring_size
            )
        # Consumers read the registries as "the ratios this model has"; a PP stage
        # missing one keeps its empty pool so the PD wire aligns.
        model_ratios = set(compression_ratios)
        self.compressed_pool_configs = {
            ratio: config
            for ratio, config in {
                4: _CompressedPoolConfig(
                    kv_size=c4_size,
                    state_size=c4_state_pool_size,
                    state_dtype=c4_state_dtype,
                    indexer_size=c4_logical_size,
                ),
                128: _CompressedPoolConfig(
                    kv_size=c128_size,
                    state_size=c128_state_pool_size,
                    state_dtype=c128_state_dtype,
                ),
            }.items()
            if ratio in model_ratios
        }
        self.compression_ratios = compression_ratios
        self.online_mtp_max_draft_tokens = online_mtp_max_draft_tokens
        self.online_c128_state_num_req_slots = c128_state_pool_size
        self.online_c128_mtp_pending_seq_lens: Optional[torch.Tensor] = None
        if ONLINE_C128 and envs.SGLANG_EXPERIMENTAL_ONLINE_C128_MTP.get():
            self.online_c128_mtp_pending_seq_lens = torch.empty(
                self.online_c128_state_num_req_slots, dtype=torch.int64, device=device
            )

        # Determine this PP stage's absolute layer range
        if (
            start_layer is not None
            and end_layer is not None
            and len(compression_ratios) >= end_layer
        ):
            self._stage_start = start_layer
            self._stage_end = end_layer
        else:
            self._stage_start = 0
            self._stage_end = len(compression_ratios)
        self.stage_layer_ids = tuple(range(self._stage_start, self._stage_end))
        stage_ratios = compression_ratios[self._stage_start : self._stage_end]

        assert page_size % swa_page_size == 0
        self.sliding_window = sliding_window

        self.swa_size = swa_size
        self.swa_page_size = swa_page_size
        # The allocator keeps 256-token logical pages; FlashInfer's SM120 DSV4 kernel
        # reads 64-token physical pages, and flat token indices are valid in both.
        swa_kv_page_size = (
            64
            if get_platform().is_sm120 and envs.SGLANG_OPT_SM120_DIRECT_SWA_KV.get()
            else swa_page_size
        )
        assert swa_page_size % swa_kv_page_size == 0
        if swa_kv_page_size != swa_page_size:
            logger.info(
                "DeepSeek-V4 SM120 direct SWA KV layout enabled: "
                "logical_page_size=%d physical_page_size=%d",
                swa_page_size,
                swa_kv_page_size,
            )

        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.indexer_head_dim = indexer_head_dim

        # Layers without SWA (a subclass's full-attention ones) get no buffer.
        swa_layer_num = len(self.swa_layer_ids())
        kv_pool_cls: type = DeepSeekV4SingleKVPool

        self.request_window = None
        self.request_window_memory = None
        self.full_to_swa_index_mapping = None
        # Per req slot, the first position whose draft SWA rows this request
        # wrote: the ring restarts at the cached prefix, and a PD decode receives
        # the prefill's mark as request-row state.
        self.swa_valid_from: Optional[torch.Tensor] = None
        encoder_replay = get_exec().features.enable_encoder_swa_bounded_replay
        # Under encoder replay the target keeps SWA in a per-request window. A
        # draft without its own ring still reads the target's full-to-SWA mapping,
        # so the target then keeps its paged SWA allocator.
        self.needs_paged_swa_allocator = not encoder_replay or (
            not uses_draft_swa_ring() and get_spec().speculative_algorithm is not None
        )
        if encoder_replay and not is_draft_worker:
            from sglang.srt.mem_cache.dsv41_request_window import (
                RequestWindowSpec,
                request_window_workspace_rows,
            )
            from sglang.srt.mem_cache.kv.memory.request_window import (
                RequestWindowMemory,
            )

            self.swa_kv_pool = None
            self.unified_kv_pool = None
            window_spec = RequestWindowSpec.create(
                num_slots=self.num_req_slots,
                layers=swa_layer_num,
                page_size=swa_page_size,
                capacity=self.sliding_window + (online_mtp_max_draft_tokens or 0),
                workspace_rows=request_window_workspace_rows(
                    self.num_req_slots,
                    self.sliding_window,
                    online_mtp_max_draft_tokens or 0,
                ),
                kv_layout=self.kv_layout,
            )
            self.request_window_memory = RequestWindowMemory(
                window_spec,
                dtype=dtype,
                device=device,
                enable_memory_saver=enable_memory_saver,
            )
            self.request_window = self.request_window_memory.view
        elif uses_draft_swa_ring():
            # The DSpark draft writes SWA rows only from target hidden states, never
            # while attending, so it addresses its ring directly with no workspace.
            self.unified_kv_pool = None
            self.swa_req_ring_size = get_draft_swa_ring_size(
                self.sliding_window, online_mtp_max_draft_tokens or 0, swa_page_size
            )
            self.swa_kv_pool = self._make_kv_pool(
                size=self.num_req_slots * self.swa_req_ring_size,
                page_size=swa_kv_page_size,
                dtype=dtype,
                layer_num=swa_layer_num,
                device=device,
                enable_memory_saver=enable_memory_saver,
                global_page_size=swa_page_size,
                kv_layout=self.kv_layout,
                cls=kv_pool_cls,
            )
        elif self._unified_kv:
            assert self.kv_layout is KVLayout.V4, (
                "unified_kv keeps bf16 rows, not a paged FlashMLA layout"
            )
            self.swa_kv_pool = None
            swa_ring_size = get_swa_ring_size(
                self.sliding_window, get_spec().speculative_algorithm is not None
            )
            self.unified_kv_pool = DeepSeekV4UnifiedKVPool(
                stage_ratios=stage_ratios,
                num_slots=self.num_req_slots,
                num_blocks=self.c128_size,
                page_size=page_size,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                device=device,
                memory_saver_adapter=self.memory_saver_adapter,
                custom_mem_pool=self.custom_mem_pool,
                swa_ring_size=swa_ring_size,
                fp8=self._unified_kv_fp8,
            )

            self.unified_swa_window = self.sliding_window
            self.unified_swa_ring_size = swa_ring_size
            self.unified_swa_pages = self.unified_kv_pool.swa_pages
            self.swa_req_ring_size = self.unified_swa_ring_size
        else:
            self.unified_kv_pool = None
            if self.uniform_fp8:
                assert dtype == torch.float8_e4m3fn, (
                    "--dsv4-attn-backend trtllm requires "
                    f"kv_cache_dtype=fp8_e4m3, got {dtype}"
                )
                kv_pool_cls = DeepSeekV4UniformFP8KVPool
            self.swa_kv_pool = self._make_kv_pool(
                size=swa_size,
                page_size=swa_kv_page_size,
                dtype=dtype,
                layer_num=swa_layer_num,
                device=device,
                enable_memory_saver=enable_memory_saver,
                global_page_size=swa_page_size,
                kv_layout=self.kv_layout,
                cls=kv_pool_cls,
            )

        if (
            is_draft_worker
            and not _is_hip
            and self.swa_kv_pool is not None
            and is_dspark_spec()
        ):
            # Kept for the ring and for paged SWA alike, so both PD roles
            # register it; it stays 0 unless the ring restarts or PD writes it.
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                self.swa_valid_from = torch.zeros(
                    self.num_req_slots, dtype=torch.int64, device=device
                )

        if self.request_window is not None:
            swa_storage = "request_window"
        elif self.swa_req_ring_size is not None:
            swa_storage = "ring"
        else:
            swa_storage = "paged"
        logger.info(
            "DSV4 SWA storage: worker=%s, storage=%s, paged_allocator=%s",
            "draft" if is_draft_worker else "target",
            swa_storage,
            self.needs_paged_swa_allocator,
        )
        self.full_size = full_size
        self.kv_source_layers = list(kv_source_layers)
        self.sources_by_ratio = collect_sources_by_ratio(
            self.compression_ratios,
            self.kv_source_layers,
            range(self._stage_start, self._stage_end),
        )
        self._init_compressed_pools(
            stage_ratios=stage_ratios,
            page_size=page_size,
            dtype=dtype,
            device=device,
            enable_memory_saver=enable_memory_saver,
            enable_hisparse=enable_hisparse,
            kv_pool_cls=kv_pool_cls,
        )

        # The distinct compress ratios this stage has, sorted. Registry pools kept
        # for a ratio the model lacks (wire-layout alignment) do not count.
        model_ratios = set(self.compression_ratios)
        self.present_ratios: Tuple[int, ...] = tuple(
            ratio for ratio in sorted(self.kv_pools) if ratio in model_ratios
        )

        self._init_compressed_layer_mapping()

        self._init_paged_compress_states(enable_memory_saver)

    def get_unified_kv(self, layer_id: int) -> torch.Tensor:
        # Under HiCache the compressed region is loaded H->D per layer; wait for this
        # layer's transfer before attention reads it. No-op when HiCache is off.
        self.wait_layer_transfer(layer_id)
        return self.unified_kv_pool.get_unified_kv(layer_id - self._stage_start)

    def get_unified_kv_rope(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        return self.unified_kv_pool.get_unified_kv_rope(layer_id - self._stage_start)

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor):
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def get_ring_size(self, compress_ratio: int) -> int:
        return resolve_compress_state_ring_size(compress_ratio)

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        assert self.full_to_swa_index_mapping is not None
        return self.full_to_swa_index_mapping[kv_indices]

    def set_swa_valid_from(self, slots: torch.Tensor, valid_from: torch.Tensor) -> None:
        """The draft SWA rows of ``slots`` below ``valid_from`` are not this
        request's: the slot's previous owner wrote them, or no one did."""
        self.swa_valid_from[slots] = valid_from

    def get_swa_valid_from_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """The draft SWA valid-from, which PD sends as request-row state."""
        if self.swa_valid_from is None:
            return [], [], []
        mark = self.swa_valid_from
        return [mark.data_ptr()], [mark.nbytes], [mark[0].nbytes]

    def get_contiguous_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        data_ptrs: List[int] = []
        data_lens: List[int] = []
        item_lens: List[int] = []

        def append_page_buffer(buf: torch.Tensor) -> None:
            assert buf.ndim == 2, f"expected 2D buffer, got {buf.ndim}D"
            data_ptrs.append(buf.data_ptr())
            data_lens.append(buf.nbytes)
            item_lens.append(buf[0].nbytes)

        def append_unified_compress(buf: torch.Tensor, ratio: int) -> None:
            # Compressed pages sit after the SWA ring; PD indices are page ids
            # into this region. SWA itself ships as StateType.SWA_RING.
            assert buf is not None, "unified kv buffer not allocated"
            assert buf.ndim == 2, f"expected 2D buffer, got {buf.ndim}D"
            swa_pages = self.unified_kv_pool.swa_pages
            row_bytes = buf[0].nbytes
            rows_per_page = self.page_size // ratio
            compress_rows = buf.shape[0] - swa_pages
            data_ptrs.append(buf.data_ptr() + swa_pages * row_bytes)
            data_lens.append(compress_rows * row_bytes)
            item_lens.append(rows_per_page * row_bytes)

        stage_ratios = self.compression_ratios[self._stage_start : self._stage_end]
        # [C4 KV, C4 indexer, C128 KV], and under fp8 a rope group (128 B/row)
        # after each KV group. Rope keeps the KV page indices -- shift them and
        # decode reads a page whose rope half came from some other page.
        for ratio, kv_pool in self.kv_pools.items():
            if self._unified_kv:
                for local_layer_id, layer_ratio in enumerate(stage_ratios):
                    if layer_ratio != ratio:
                        continue
                    append_unified_compress(
                        self.unified_kv_pool.kv_buffer[local_layer_id], ratio
                    )
                if self._unified_kv_fp8:
                    for local_layer_id, layer_ratio in enumerate(stage_ratios):
                        if layer_ratio != ratio:
                            continue
                        append_unified_compress(
                            self.unified_kv_pool.kv_buffer_rope[local_layer_id], ratio
                        )
            elif kv_pool is not None:
                for buf in kv_pool.kv_buffer:
                    append_page_buffer(buf)

            indexer_pool = self.index_pools.get(ratio)
            if indexer_pool is None:
                continue
            # The transfer addresses buffers by FULL page id; one ratio-1/2 item is the
            # run of DSV41_INDEX_PAGE_SIZE pages holding page_size // ratio slots.
            index_pages_per_full_page = 1
            if ratio in (1, 2):
                slots_per_full_page = self.page_size // ratio
                assert slots_per_full_page % indexer_pool.page_size == 0, (
                    f"ratio-{ratio} index pages of {indexer_pool.page_size} slots do not "
                    f"tile a FULL page of {slots_per_full_page} slots"
                )
                index_pages_per_full_page = (
                    slots_per_full_page // indexer_pool.page_size
                )
            for buf in indexer_pool.contiguous_page_row_buffers():
                assert buf.ndim == 2, f"expected 2D buffer, got {buf.ndim}D"
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes * index_pages_per_full_page)

        if self._unified_kv_fp8 and data_ptrs:
            logger.info(
                f"DSV4 fp8 two-pool registered {len(data_ptrs)} KV regions for "
                "PD; the peer must run with SGLANG_DSV4_UNIFIED_KV_FP8 too"
            )

        return data_ptrs, data_lens, item_lens

    def get_unified_swa_ring_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        # StateType.SWA_RING transfers [0, swa_pages) of each unified_kv layer;
        # its indices address individual ring rows.
        # TODO(billishyahao): validate PP layer-slicing for SWA_RING.
        data_ptrs: List[int] = []
        data_lens: List[int] = []
        item_lens: List[int] = []
        if not self._unified_kv:
            return data_ptrs, data_lens, item_lens

        def append_ring(bufs) -> None:
            swa_pages = self.unified_kv_pool.swa_pages
            for buf in bufs:
                assert buf is not None, "unified kv buffer not allocated"
                assert buf.ndim == 2, f"expected 2D buffer, got {buf.ndim}D"
                row_bytes = buf[0].nbytes
                data_ptrs.append(buf.data_ptr())
                data_lens.append(swa_pages * row_bytes)
                item_lens.append(row_bytes)

        append_ring(self.unified_kv_pool.kv_buffer)
        # all-nope then all-rope, same grouping as kv_data. don't interleave.
        if self._unified_kv_fp8:
            append_ring(self.unified_kv_pool.kv_buffer_rope)
        return data_ptrs, data_lens, item_lens

    def _swa_buffer_info(self) -> DSV4PagedBufferInfo | None:
        if self.swa_kv_pool is None:
            return None
        info = self.swa_kv_pool.paged_buffer_info()
        swa_layer_num = len(self.swa_layer_ids())
        if len(info.buffers) != swa_layer_num:
            raise ValueError(
                "DeepSeek V4 SWA KV pool must be PP-stage-local: "
                f"got {len(info.buffers)} buffers for "
                f"{swa_layer_num} local SWA layers"
            )
        return info

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        """Describe allocated owner stores without consumer transfer policy.

        Empty PP-stage groups are absent even when an empty pool is retained for
        PD wire alignment. Request-window SWA and request-private compressor
        state are rebuilt after prefix restore and have no page description.
        """
        infos = []
        swa = self._swa_buffer_info()
        if swa is not None:
            infos.append(
                DevicePoolInfo(
                    pool_name=PoolName.SWA,
                    indices_from_pool=PoolName.SWA,
                    layer_ids=tuple(self.swa_layer_ids()),
                    buffer_info=swa,
                )
            )
        for ratio, sources in self.sources_by_ratio.items():
            if sources:
                infos.extend(self._compressed_pool_infos(ratio, tuple(sources)))
        return tuple(infos)

    def _compressed_pool_infos(
        self, ratio: int, layer_ids: tuple[int, ...]
    ) -> list[DevicePoolInfo]:
        kv_name, rope_name, index_name, index_scale_name = _DSV4_REGION_NAMES[ratio]
        kv = (
            self.compressed_buffer_info(ratio)
            if ratio in (4, 128)
            else DSV4CompressedBufferInfo(kv=self.kv_pools[ratio].paged_buffer_info())
        )
        regions = [(kv_name, PoolName.KV, kv.kv), (rope_name, PoolName.KV, kv.rope)]
        index_pool = self.index_pools.get(ratio)
        if index_pool is not None:
            indexer = index_pool.indexer_buffer_info()
            regions.append((index_name, PoolName.KV, indexer.key))
            regions.append((index_scale_name, PoolName.KV, indexer.scale))
        if ratio == 4 and not self._unified_kv:
            # Compressor rings advance with the SWA window, not with KV pages.
            for name, state_pools in (
                (PoolName.DEEPSEEK_V4_C4_STATE, self.compress_state_pools),
                (
                    PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
                    self.indexer_compress_state_pools,
                ),
            ):
                states = tuple(
                    state_pools[layer].checkpoint_buffer_info() for layer in layer_ids
                )
                regions.append(
                    (name, PoolName.SWA, DSV4CheckpointBufferInfo(states=states))
                )
        infos = []
        for name, indices_from_pool, region in regions:
            if region is None:
                continue
            if name is None:
                raise ValueError(f"DeepSeek V4 C{ratio} has no pool name for a region")
            count = (
                len(region.states)
                if isinstance(region, DSV4CheckpointBufferInfo)
                else len(region.buffers)
            )
            if count != len(layer_ids):
                raise ValueError(f"DeepSeek V4 C{ratio} owner and buffer counts differ")
            infos.append(
                DevicePoolInfo(
                    pool_name=name,
                    indices_from_pool=indices_from_pool,
                    layer_ids=layer_ids,
                    buffer_info=region,
                )
            )
        return infos

    def compressed_buffer_info(
        self, ratio: Literal[4, 128]
    ) -> DSV4CompressedBufferInfo:
        if ratio not in (4, 128):
            raise ValueError(f"Expected C4 or C128 compressed region, got {ratio}")
        if not self._unified_kv:
            pool = self.c4_kv_pool if ratio == 4 else self.c128_kv_pool
            return DSV4CompressedBufferInfo(kv=pool.paged_buffer_info())
        buffers, item_bytes = self.unified_region_buffers(ratio)
        page_slots = self.page_size // ratio
        rope_region = self.unified_rope_region_buffers(ratio)
        rope = None
        if rope_region is not None:
            rope_buffers, rope_bytes = rope_region
            rope = DSV4PagedBufferInfo(
                buffers=tuple(rope_buffers),
                page_bytes=rope_bytes,
                page_slots=page_slots,
                layout="unified",
            )
        return DSV4CompressedBufferInfo(
            kv=DSV4PagedBufferInfo(
                buffers=tuple(buffers),
                page_bytes=item_bytes,
                page_slots=page_slots,
                layout="unified",
            ),
            rope=rope,
        )

    def _unified_page_views(
        self, buffers: List[torch.Tensor], ratio: int
    ) -> Tuple[List[torch.Tensor], int]:
        # HiCache expects byte rows containing whole pages;
        # the unified pool stores individual token rows after its SWA region.
        # Bf16 kv layout: [rows, 1024B]
        # Fp8 kv layout:  [rows, 512B] fp8 nope, [rows, 128B] bf16 rope
        swa_pages = self.unified_kv_pool.swa_pages
        rows_per_page = self.page_size // ratio
        stage_ratios = self.compression_ratios[self._stage_start : self._stage_end]
        local_layer_ids = [i for i, r in enumerate(stage_ratios) if r == ratio]

        views: List[torch.Tensor] = []
        for local_layer_id in local_layer_ids:
            buf = buffers[local_layer_id]
            compress_rows = buf.shape[0] - swa_pages
            assert compress_rows % rows_per_page == 0, (
                f"compressed rows {compress_rows} not a multiple of "
                f"rows_per_page {rows_per_page} for ratio {ratio}"
            )
            num_pages = compress_rows // rows_per_page
            page_view = (
                buf.narrow(0, swa_pages, compress_rows)
                .reshape(num_pages, rows_per_page * buf.shape[1])
                .view(torch.uint8)
            )
            views.append(page_view)

        item_bytes = rows_per_page * buffers[0].shape[1] * buffers[0].element_size()
        return views, item_bytes

    def unified_region_buffers(self, ratio: int) -> Tuple[List[torch.Tensor], int]:
        """Main compressed region of one stage: bf16 latents, or fp8 nope."""
        assert self._unified_kv, "unified_region_buffers requires unified_kv layout"
        assert ratio in (4, 128), f"unsupported compression ratio: {ratio}"
        return self._unified_page_views(self.unified_kv_pool.kv_buffer, ratio)

    def unified_rope_region_buffers(
        self, ratio: int
    ) -> Optional[Tuple[List[torch.Tensor], int]]:
        """The bf16 rope half of an fp8 two-pool row, or None. It needs its own host
        pool: offloading only the nope half leaves stale rope, i.e. wrong output."""
        if not self._unified_kv_fp8:
            return None
        assert self._unified_kv, "unified_rope_region_buffers requires unified_kv"
        assert ratio in (4, 128), f"unsupported compression ratio: {ratio}"
        return self._unified_page_views(self.unified_kv_pool.kv_buffer_rope, ratio)

    def get_state_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        data_ptrs: List[int] = []
        data_lens: List[int] = []
        item_lens: List[int] = []

        # Under encoder replay the target's SWA lives in the request window, whose
        # pages pair with decode's paged SWA pages (RequestWindow.page_indices).
        swa_pool = (
            self.request_window.state
            if self.request_window is not None
            else self.swa_kv_pool
        )
        if swa_pool is not None:
            physical_pages_per_logical_page = self.swa_page_size // swa_pool.page_size
            for buf in swa_pool.kv_buffer:
                assert buf.ndim == 2, f"expected 2D buffer, got {buf.ndim}D"
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes * physical_pages_per_logical_page)

        for pools in [
            self.compress_state_pools,
            self.indexer_compress_state_pools,
        ]:
            for pool in pools:
                # Request-scoped state ships as C128_STATE, not with the SWA ring.
                if pool is None or pool.request_scoped:
                    continue
                t = pool.kv_score_buffer.kv_score
                assert t.ndim == 2, f"expected 2D buffer, got {t.ndim}D"
                data_ptrs.append(t.data_ptr())
                data_lens.append(t.nbytes)
                item_lens.append(t[0].nbytes * pool.ring_size)

        return data_ptrs, data_lens, item_lens

    def get_request_state_buf_infos(
        self,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Request-scoped state: the c128 raw-token ring (or its single online row)
        and the ratio-2 pending-pair ring. One item is one c128 page / pair ring."""
        data_ptrs: List[int] = []
        data_lens: List[int] = []
        item_lens: List[int] = []
        for pool in self.compress_state_pools:
            if pool is None or not pool.request_scoped:
                continue
            t = pool.kv_score_buffer.kv_score
            assert t.ndim == 2, f"expected 2D buffer, got {t.ndim}D"
            data_ptrs.append(t.data_ptr())
            data_lens.append(t.nbytes)
            if pool.ratio == 2:
                item_lens.append(t[0].nbytes * pool.ring_size)
            else:
                item_lens.append(t[0].nbytes if ONLINE_C128 else t[0].nbytes * 128)
        return data_ptrs, data_lens, item_lens

    def _init_compressed_pools(
        self,
        *,
        stage_ratios: Sequence[int],
        page_size: int,
        dtype: torch.dtype,
        device: str,
        enable_memory_saver: bool,
        enable_hisparse: bool,
        kv_pool_cls: type,
    ) -> None:
        """One KV pool (plus packed indexer-K pool) per compress ratio in this stage:
        slot = full-pool loc // ratio, page = page_size // ratio, so pages line up."""
        configs = self.compressed_pool_configs
        layer_counts = {ratio: stage_ratios.count(ratio) for ratio in configs}
        # Keep empty pools and allocation order for PP stages without a given ratio.
        self.kv_pools: dict[int, Optional[DeepSeekV4SingleKVPool]] = {
            ratio: None for ratio in configs
        }
        # The PD wire order stays C4, C128, then the ratio-1/2 kv_source layers.
        low_ratio_sources = {
            ratio: sources
            for ratio, sources in getattr(self, "sources_by_ratio", {}).items()
            if ratio in (1, 2)
        }
        if low_ratio_sources:
            assert self.full_size is not None, (
                "low compress ratios need the full pool size"
            )
            assert not self._unified_kv, "unified_kv has no low compress ratio layout"

        if not self._unified_kv:
            for ratio, config in configs.items():
                pool_cls = kv_pool_cls
                if ratio == 4 and enable_hisparse:
                    assert not self.uniform_fp8, (
                        "enable_hisparse is not supported with --dsv4-attn-backend trtllm."
                    )
                    pool_cls = HiSparseC4DevicePool
                self.kv_pools[ratio] = self._make_kv_pool(
                    size=config.kv_size,
                    page_size=page_size // ratio,
                    dtype=dtype,
                    layer_num=layer_counts[ratio],
                    device=device,
                    enable_memory_saver=enable_memory_saver,
                    global_page_size=page_size,
                    cls=pool_cls,
                    kv_layout=self.compressed_kv_layout(ratio),
                )
            for ratio, sources in low_ratio_sources.items():
                self.kv_pools[ratio] = self._make_kv_pool(
                    size=self.full_size // ratio,
                    page_size=page_size // ratio,
                    dtype=dtype,
                    layer_num=len(sources),
                    device=device,
                    enable_memory_saver=enable_memory_saver,
                    global_page_size=page_size,
                    cls=kv_pool_cls,
                    kv_layout=self.compressed_kv_layout(ratio),
                )

        index_k_page8 = _is_hip and envs.SGLANG_HIP_DSV41_INDEX_K_PAGE8.get()
        if index_k_page8:
            from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
                aiter_has_fp4_rowgroup,
            )

            if not aiter_has_fp4_rowgroup():
                logger.warning(
                    "SGLANG_HIP_DSV41_INDEX_K_PAGE8 is set but the installed AITER has "
                    "no row-group FP4 MQA logits kernel (#6145); keeping the page-64 "
                    "index-K pool."
                )
                index_k_page8 = False
        self.index_pools: dict[int, DeepSeekV4IndexerPool] = {
            ratio: self._make_indexer_pool(
                config.indexer_size,
                page_size // ratio,
                dtype,
                self.indexer_head_dim,
                layer_counts[ratio],
                device,
                enable_memory_saver,
                global_page_size=page_size,
            )
            for ratio, config in configs.items()
            if config.indexer_size is not None
        }
        for ratio, sources in low_ratio_sources.items():
            # Reserved FULL page 0 pushes real slots past full_size, and one index
            # padding page is too small to cover that gap.
            self.index_pools[ratio] = self._make_indexer_pool(
                (self.full_size + page_size) // ratio,
                DSV41_INDEX_PAGE_SIZE,
                dtype,
                self.indexer_head_dim,
                len(sources),
                device,
                enable_memory_saver,
                force_fp4=True,
                # only the candidate consumers (ratio 1) score a subset of blocks
                index_k_page8=ratio == 1 and index_k_page8,
            )

        # HiCache and hardware backends still read these per-ratio attributes.
        self.c4_kv_pool = self.kv_pools.get(4)
        self.c128_kv_pool = self.kv_pools.get(128)
        self.c4_indexer_kv_pool = self.index_pools.get(4)

    def _make_kv_pool(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        global_page_size: int,
        cls: type = DeepSeekV4SingleKVPool,
        kv_layout: KVLayout = KVLayout.V4,
    ) -> DeepSeekV4SingleKVPool:
        """Build a full / SWA / c4 / c128 single-KV pool. ``global_page_size``
        is the model-wide logical page size. CUDA pools use it to reserve enough
        physical rows for the allocator's dummy logical page.
        Overridden by :class:`DSV4NPUTokenToKVPool` to swap in the NPU bf16
        PA_ND variant, which needs ``global_page_size`` for its kernel view."""
        return cls(
            size,
            page_size,
            dtype,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size=global_page_size,
            kv_layout=kv_layout,
        )

    def compressed_kv_layout(self, compress_ratio: int) -> KVLayout:
        """See :func:`resolve_compressed_kv_layout`."""
        layout = resolve_compressed_kv_layout(
            self.kv_layout, compress_ratio, self.compressed_kv_layout_option
        )
        assert is_valid_kv_layout_pair(self.kv_layout, layout)
        return layout

    def pd_kv_layout(self) -> str:
        """The main and compressed KV layouts, which PD peers must share."""
        if self.uniform_fp8:
            return KVLayout.UNIFORM_FP8.value
        compressed = [
            f"c{ratio}:{self.compressed_kv_layout(ratio).value}"
            for ratio in sorted(set(self.compression_ratios) - {0})
        ]
        return ",".join([self.kv_layout.value, *compressed])

    def _make_indexer_pool(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        index_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        force_fp4: bool = False,
        global_page_size: Optional[int] = None,
        index_k_page8: bool = False,
    ) -> DeepSeekV4IndexerPool:
        """Build the c4 lightning-indexer K pool (packed CUDA layout).
        Overridden by :class:`DSV4NPUTokenToKVPool` to swap in the
        dedicated-buffer NPU variant. ``force_fp4`` selects the low-ratio layout,
        which uses FP4 by default or INT8 on unsupported/opt-in SAIL devices.
        ``global_page_size`` is the model-wide logical page size, as for
        :meth:`_make_kv_pool`."""
        if force_fp4:
            pool = DeepSeekV4IndexerPool(
                size,
                page_size,
                dtype,
                index_head_dim,
                layer_num,
                device,
                enable_memory_saver,
                use_fp4_indexer=not use_dsv41_int8_indexer(),
                global_page_size=global_page_size,
            )
            # The dsv41 low-ratio indexer rounds to nearest even (reference rounding).
            pool.index_k_rne = True
            pool.index_k_page8 = index_k_page8
            return pool
        return DeepSeekV4IndexerPool(
            size,
            page_size,
            dtype,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size=global_page_size,
        )

    def _make_compress_state_pool(
        self, ratio: int, *, head_dim: int, enable_memory_saver: bool
    ) -> CompressStatePool:
        """Build attention or indexer state; hardware backends override this factory."""
        config = self.compressed_pool_configs[ratio]
        return CompressStatePool(
            size=config.state_size,
            ring_size=self.get_ring_size(ratio),
            overlap=ratio == 4,
            head_dim=head_dim,
            dtype=config.state_dtype,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
            ratio=ratio,
            online=(ratio == 128 and ONLINE_C128),
            # Ratio 2 never reaches this factory (_make_pair_state_pool).
            request_scoped=ratio == 128,
            swa_page_size=self.swa_page_size,
            online_mtp_max_draft_tokens=(
                self.online_mtp_max_draft_tokens if ratio == 128 else 0
            ),
        )

    def _make_pair_state_pool(self, enable_memory_saver: bool) -> CompressStatePool:
        """Ratio-2 pending-pair state: one position ring per request slot, holding
        the fp32 (kv, score) of an even token until its odd partner arrives."""
        ring_size = self.get_ring_size(2)
        return CompressStatePool(
            size=self.num_req_slots * ring_size,
            ring_size=ring_size,
            overlap=False,
            head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
            dtype=torch.float32,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
            ratio=2,
            request_scoped=True,
            online=False,
        )

    def _init_paged_compress_states(self, enable_memory_saver: bool):
        total_L = len(self.compression_ratios)
        self.compress_state_pools: List[Optional[CompressStatePool]] = [None] * total_L
        self.indexer_compress_state_pools: List[Optional[CompressStatePool]] = [
            None
        ] * total_L

        for idx in range(self._stage_start, self._stage_end):
            ratio = self.compression_ratios[idx]
            if ratio in (0, 1):
                continue

            if ratio == 2:
                # Only a kv_source layer compresses; later ratio-2 layers read it.
                if idx in self.sources_by_ratio.get(2, []):
                    self.compress_state_pools[idx] = self._make_pair_state_pool(
                        enable_memory_saver
                    )
                continue

            self.compress_state_pools[idx] = self._make_compress_state_pool(
                ratio,
                head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
                enable_memory_saver=enable_memory_saver,
            )

            if ratio in self.index_pools:
                self.indexer_compress_state_pools[idx] = self._make_compress_state_pool(
                    ratio,
                    head_dim=self.indexer_head_dim,
                    enable_memory_saver=enable_memory_saver,
                )

    def source_layer_of(self, layer_id: int) -> int:
        """The layer owning this layer's compressed storage: itself for ratios 4/128,
        the nearest preceding kv_source layer for ratios 1/2."""
        ratio = self.compression_ratios[layer_id]
        sources = [l for l in self.sources_by_ratio[ratio] if l <= layer_id]
        assert sources, f"layer {layer_id} (ratio {ratio}) has no kv_source layer"
        return max(sources)

    def _init_compressed_layer_mapping(self):
        layer_counts = {0: 0, **{ratio: 0 for ratio in self.kv_pools}}
        total_L = len(self.compression_ratios)
        self.layer_mapping: List[Optional[DeepSeekV4LayerItem]] = [None] * total_L

        for idx in range(self._stage_start, self._stage_end):
            ratio = self.compression_ratios[idx]
            if ratio not in layer_counts:
                raise ValueError(f"Unsupported compression ratio: {ratio}")
            if ratio in (1, 2):
                sources = self.sources_by_ratio[ratio]
                compress_layer_id = sources.index(self.source_layer_of(idx))
            else:
                compress_layer_id = layer_counts[ratio]
                layer_counts[ratio] += 1
            self.layer_mapping[idx] = DeepSeekV4LayerItem(
                compress_ratio=ratio,
                compress_layer_id=compress_layer_id,
                compress_kv_pool=self.kv_pools.get(ratio),
            )

    def wait_layer_transfer(self, layer_id: int) -> None:
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

    def get_attention_compress_states(self, layer_id: int) -> CompressStatePool:
        self.wait_layer_transfer(layer_id)
        compress_state_pool = self.compress_state_pools[layer_id]
        assert compress_state_pool is not None, (
            "Only c4/c128 layers and ratio-2 kv_source layers have attention states."
        )
        return compress_state_pool

    def get_online_c128_mtp_state_slot_offset(self) -> int:
        for pool in self.compress_state_pools:
            if pool is not None and pool.ratio == 128:
                return int(pool.online_mtp_state_slot_offset)
        return 0

    def get_online_c128_mtp_max_draft_tokens(self) -> int:
        for pool in self.compress_state_pools:
            if pool is not None and pool.ratio == 128:
                return int(pool.online_mtp_max_draft_tokens)
        return 0

    def get_online_c128_state_num_req_slots(self) -> int:
        return self.online_c128_state_num_req_slots

    def get_online_c128_mtp_pending_seq_lens(self) -> torch.Tensor:
        assert self.online_c128_mtp_pending_seq_lens is not None
        return self.online_c128_mtp_pending_seq_lens

    def clear_c4_req_states(self, req_pool_indices: Sequence[int]) -> None:
        if not self._unified_kv or not req_pool_indices:
            return

        pools = [
            pool
            for pool in self.compress_state_pools + self.indexer_compress_state_pools
            if pool is not None and pool.ratio == 4
        ]
        if not pools:
            return

        ring_size = self.get_ring_size(4)
        device = pools[0].kv_score_buffer.kv_score.device
        req_indices = torch.as_tensor(req_pool_indices, dtype=torch.long, device=device)
        state_locs = (
            req_indices[:, None] * ring_size
            + torch.arange(ring_size, dtype=torch.long, device=device)
        ).flatten()

        for pool in pools:
            state = pool.kv_score_buffer.kv_score
            half = state.shape[-1] // 2
            state[state_locs, :half] = 0
            state[state_locs, half:] = float("-inf")

    def request_state_transfer_indices(self, req_pool_idx: int, seq_len: int):
        """PD transfer indices of the request-state component for one request."""
        pools = [
            p for p in self.compress_state_pools if p is not None and p.request_scoped
        ]
        assert pools, "no request-scoped state pool"
        # One index list addresses every request-state buffer (one per layer), so
        # the request-scoped pools must share a ring layout.
        layout = (pools[0].ratio, pools[0].online, pools[0].ring_size)
        assert all((p.ratio, p.online, p.ring_size) == layout for p in pools), (
            "request-scoped state pools must share one ring layout"
        )
        return pools[0].transfer_indices(req_pool_idx, seq_len)

    def clear_request_scoped_state(self, req_pool_idx: int) -> None:
        """Reset one req slot's C128 ring and ratio-2 pending-pair state."""
        for pool in self.compress_state_pools:
            if pool is None or not pool.request_scoped:
                continue

            if pool.ratio == 128 and ONLINE_C128:
                row = pool.kv_score_buffer.kv_score[req_pool_idx]
                head_dim = row.shape[-1] // 3
                row[:head_dim].fill_(float("-inf"))
                row[head_dim:].zero_()
                continue

            start = req_pool_idx * pool.ring_size
            pool.kv_score_buffer[start : start + pool.ring_size].clear()

    def clear_unaccepted_c128_draft_states(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        accept_lens: torch.Tensor,
        num_draft_tokens: int,
    ) -> None:
        # C128 compression can read rejected draft slots at a boundary;
        # C4 overwrites its draft slots before reading them.
        if ONLINE_C128 or num_draft_tokens <= 1 or req_pool_indices.numel() == 0:
            return

        for pool in self.compress_state_pools:
            if pool is None or pool.ratio != 128:
                continue

            clear_unaccepted_c128_draft_states(
                pool.kv_score_buffer.kv_score,
                req_pool_indices,
                seq_lens,
                accept_lens,
                ring_size=pool.ring_size,
                num_draft_tokens=num_draft_tokens,
            )

    def get_indexer_compress_states(self, layer_id: int) -> CompressStatePool:
        self.wait_layer_transfer(layer_id)
        indexer_compress_state_pool = self.indexer_compress_state_pools[layer_id]
        assert indexer_compress_state_pool is not None, (
            "Only c4 layers have indexer states."
        )
        return indexer_compress_state_pool

    def swa_layer_ids(self) -> list[int]:
        """Global ids of this stage's layers that own an SWA buffer, in buffer order."""
        return list(self.stage_layer_ids)

    def _swa_local_layer_id(self, layer_id: int) -> int:
        """Convert absolute model layer_id to SWA-pool-local (PP-stage-local) index."""
        return layer_id - self._stage_start

    def extra_host_regions(self) -> tuple[ExtraHostRegion, ...]:
        """Regions outside the compressed-KV layout that HiCache mirrors too."""
        return ()

    def get_swa_raw_buffer(self, layer_id: int) -> torch.Tensor:
        if self.request_window is not None:
            return self.request_window.buffer(self._swa_local_layer_id(layer_id))
        return self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]

    def set_swa_key_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    ) -> None:
        assert self.kv_layout is KVLayout.V4, (
            "the (fp8 nope, bf16 rope, 7 scales) pack is the V4 layout; "
            f"a {self.kv_layout.value} pool is written through the fused setters"
        )
        if self.request_window is not None:
            dsv4_main_kv_store.SetKAndS.execute(
                pool=self.request_window.state,
                buf=self.get_swa_raw_buffer(layer_id),
                loc=loc,
                nope_fp8_rope_bf16_pack=cache_nope_fp8_rope_bf16_pack,
            )
        else:
            self.swa_kv_pool.set_key_buffer(
                self._swa_local_layer_id(layer_id), loc, cache_nope_fp8_rope_bf16_pack
            )

    def get_extra_key_page_size(self, layer_id: int) -> int:
        _, _, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.page_size

    def get_extra_key_layout(self, layer_id: int) -> KVLayout:
        _, _, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.kv_layout

    def get_extra_key_bytes_per_token(self, layer_id: int) -> int:
        """Last dim of the ``(pages, page_size, 1, bytes)`` view the attention
        kernel detects the extra cache's format from."""
        _, _, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.kv_cache_total_dim

    def get_swa_key_layout(self) -> KVLayout:
        # swa_kv_pool is None under the request window and unified_kv.
        return self.kv_layout

    def get_swa_key_page_size(self) -> int:
        if self.request_window is not None:
            return self.request_window.page_size
        return self.swa_kv_pool.page_size

    def get_swa_key_bytes_per_token(self) -> int:
        """Last dim of the ``(pages, page_size, 1, bytes)`` view the attention
        kernel detects the SWA cache's format from."""
        if self.uniform_fp8:
            # The trtllm uniform-FP8 pool has no paged FlashMLA layout: 512 B/token.
            return self.swa_kv_pool.kv_cache_total_dim
        return self.kv_layout.bytes_per_token

    def get_extra_key_buffer(self, layer_id: int) -> torch.Tensor | None:
        self.wait_layer_transfer(layer_id)
        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.get_key_buffer(compress_layer_id)

    def set_extra_key_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    ) -> None:
        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        compress_kv_pool.set_key_buffer(
            compress_layer_id, loc, cache_nope_fp8_rope_bf16_pack
        )

    def _indexer_pool(self, compress_ratio: int) -> DeepSeekV4IndexerPool:
        pool = self.index_pools.get(compress_ratio)
        assert pool is not None, (
            f"No indexer pool for compression ratio {compress_ratio}"
        )
        return pool

    def get_low_ratio_index_k_dequant(
        self, layer_id: int, slots: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Index-K rows at `slots` from the layer's latent source."""
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_dequant(
            compress_layer_id, slots
        )

    def get_low_ratio_index_k_fp4(
        self, layer_id: int, slots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Packed fp4 index-K rows at `slots`: (payload int8 [n, 64], ue8m0 scales
        packed int32 [n]), the input layout of quantize_fp4_indexer_tensor."""
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_fp4(
            compress_layer_id, slots
        )

    def get_low_ratio_index_k_int8(
        self, layer_id: int, slots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """INT8 index-K rows at `slots`: (payload int8 [n, 128], fp32 scales [n])."""
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_int8(
            compress_layer_id, slots
        )

    def get_index_k_page_size(self, compress_ratio: int = 4) -> int:
        return self._indexer_pool(compress_ratio).page_size

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_with_scale_buffer(
            compress_layer_id
        )

    def low_ratio_index_k_is_split(self, layer_id: int) -> bool:
        """Whether the layer's index-K pool keeps payload and scale in the split
        FlyDSL layout (ROCm) rather than one fused [.., 68]-byte row."""
        compress_ratio, _, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).uses_aiter_fp4_layout

    def low_ratio_index_k_page8(self, layer_id: int) -> bool:
        """Whether the layer's split index-K pool lays each page out as row-group 8-slot pages."""
        compress_ratio, _, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).index_k_page8

    def low_ratio_index_k_page8_ratios(self) -> FrozenSet[int]:
        """The compression ratios whose index-K pool is in the page-8 layout."""
        return frozenset(
            ratio for ratio, pool in self.index_pools.items() if pool.index_k_page8
        )

    def get_index_k_fp4_payload_buffer(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_fp4_payload_buffer(
            compress_layer_id
        )

    def get_index_k_fp4_scale_buffer(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_fp4_scale_buffer(
            compress_layer_id
        )

    def get_index_k_scale_buffer(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.wait_layer_transfer(layer_id)
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).get_index_k_scale_buffer(
            compress_layer_id,
            seq_len_tensor,
            page_indices,
            seq_len_sum,
            max_seq_len,
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        self._indexer_pool(compress_ratio).set_index_k_scale_buffer(
            compress_layer_id, loc, index_k, index_k_scale
        )

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError()

    def set_kv_buffer(self, *args, **kwargs) -> None:
        raise NotImplementedError()

    def set_swa_key_buffer_radix(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        cache_nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    ) -> None:
        self.set_swa_key_buffer(layer_id, swa_loc, cache_nope_fp8_rope_bf16_pack)

    def get_swa_key_buffer_radix(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        if self.request_window is not None:
            return self.get_swa_raw_buffer(layer_id).view(
                self.request_window.state.dtype
            )
        return self.swa_kv_pool.get_key_buffer(self._swa_local_layer_id(layer_id))

    def set_swa_key_buffer_radix_fused(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        return fused_store_cache(
            input=cache_k,
            cache=self.get_swa_raw_buffer(layer_id),
            indices=swa_loc,
            page_size=self.swa_page_size,
            type="flashmla",
            layout=self.kv_layout,
        )

    def set_swa_key_buffer_radix_fused_norm_rope(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        q: Optional[torch.Tensor] = None,
    ) -> None:
        """q ([B, H, head_dim]): rope its query heads in the same launch."""
        if self.uniform_fp8:
            assert q is None, "uniform FP8 store does not fuse query RoPE"
            fused_k_norm_rope_uniform_fp8(
                kv,
                kv_weight,
                eps,
                freqs_cis,
                positions,
                swa_loc,
                self.swa_kv_pool.get_key_buffer(self._swa_local_layer_id(layer_id)),
            )
            return
        fused_k_norm_rope_flashmla(
            kv=kv,
            kv_weight=kv_weight,
            eps=eps,
            freqs_cis=freqs_cis,
            positions=positions,
            out_loc=swa_loc,
            kvcache=self.get_swa_raw_buffer(layer_id),
            page_size=self.swa_page_size,
            layout=self.kv_layout,
            q=q,
        )

    def set_unified_key_buffer_radix_fused_norm_rope(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """unified_kv counterpart of set_swa_key_buffer_radix_fused_norm_rope; rows
        with swa_loc < 0 (uncommitted verify tokens) are skipped by the scatter."""
        from sglang.kernels.ops.attention.dsv4 import fused_norm_rope_inplace
        from sglang.kernels.ops.kvcache.dsv4_unified_kv_store import (
            scatter_bf16_into_unified,
        )

        fused_norm_rope_inplace(kv, kv_weight, eps, freqs_cis, positions)
        scatter_bf16_into_unified(
            kv=kv,
            loc=swa_loc,
            unified_kv=self.get_unified_kv(layer_id),
        )

    def set_extra_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        """Write ``cache_k`` ``[n, 512]`` bf16 into the layer's compressed cache.
        For an fp4 (``V41_FP4``) cache pass the *un-quantized* latent, plus
        ``freqs_cis`` if it is not rotated yet: the kernel rounds to e2m1 once."""
        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        if freqs_cis is not None:
            assert compress_kv_pool.kv_layout.is_fp4, (
                "in-kernel RoPE is for the fp4 cache; fp8 caches take the finished value"
            )
        return compress_kv_pool.set_key_buffer_fused(
            compress_layer_id, loc, cache_k, freqs_cis
        )

    def set_index_k_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).set_index_fused(
            compress_layer_id, loc, cache_k
        )

    def set_index_k_fp4(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
    ) -> None:
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        return self._indexer_pool(compress_ratio).set_index_fp4(
            compress_layer_id, loc, cache_k
        )

    def _compute_swa_mask_and_locs(
        self, indices: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ):
        # full_to_swa_index_mapping is sparse: positions outside the sliding
        # window or evicted by _evict_swa during decode hit the sentinel 0.
        # The save-time mask must drive the load-side restore — the new
        # alloc would otherwise give fresh slots to positions that originally
        # had no swa data.
        swa_locs_all = self.full_to_swa_index_mapping[indices]
        if valid_mask is None:
            valid_mask = swa_locs_all > 0
        else:
            valid_mask = valid_mask.to(swa_locs_all.device, dtype=torch.bool) & (
                swa_locs_all > 0
            )
        valid_swa_locs = swa_locs_all[valid_mask].to(torch.int64)
        return valid_mask, valid_swa_locs

    def _split_compressed_indices(self, indices: torch.Tensor):
        return {
            ratio: (indices[((indices + 1) % ratio) == 0] // ratio).to(torch.int64)
            for ratio in self.kv_pools.keys() | self.index_pools.keys()
        }

    def _cpu_copy_state_locs(self, pool, swa_locs, req_pool_index):
        if pool.request_scoped:
            assert req_pool_index is not None, (
                "request-scoped state needs req_pool_index"
            )
            req = torch.as_tensor(
                req_pool_index, dtype=torch.int64, device=self.device
            ).reshape(-1)
            return (
                req[:, None] * pool.ring_size
                + torch.arange(pool.ring_size, device=self.device)
            ).flatten()
        swa_pages = swa_locs // self.swa_page_size
        return swa_pages * pool.ring_size + (swa_locs % pool.ring_size)

    def get_cpu_copy(
        self, indices: torch.Tensor, mamba_indices=None, req_pool_index=None
    ):
        del mamba_indices
        if self._unified_kv:
            raise NotImplementedError(
                "DeepSeekV4TokenToKVPool.get_cpu_copy is not implemented for unified_kv"
            )
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
        else:
            indices = indices.to(self.device, dtype=torch.int64)

        valid_swa_mask, valid_swa_locs = self._compute_swa_mask_and_locs(indices)
        compressed_indices = self._split_compressed_indices(indices)

        result = {
            "swa": self.swa_kv_pool.get_cpu_copy(valid_swa_locs),
            "compressed_kv": {
                ratio: pool.get_cpu_copy(compressed_indices[ratio])
                for ratio, pool in self.kv_pools.items()
                if pool is not None
            },
            "indexer": {
                ratio: pool.get_cpu_copy(compressed_indices[ratio])
                for ratio, pool in self.index_pools.items()
            },
            "compress_state": [],
            "indexer_compress_state": [],
            "valid_swa_mask": valid_swa_mask.detach().to("cpu", copy=True),
        }

        for cs_pool, idx_pool in zip(
            self.compress_state_pools, self.indexer_compress_state_pools
        ):
            for name, pool in (
                ("compress_state", cs_pool),
                ("indexer_compress_state", idx_pool),
            ):
                result[name].append(
                    pool.get_cpu_copy(
                        self._cpu_copy_state_locs(pool, valid_swa_locs, req_pool_index)
                    )
                    if pool is not None
                    else None
                )
        return result

    def load_cpu_copy(
        self,
        kv_cache_cpu,
        indices: torch.Tensor,
        mamba_indices=None,
        req_pool_index=None,
    ):
        del mamba_indices
        if self._unified_kv:
            raise NotImplementedError(
                "DeepSeekV4TokenToKVPool.load_cpu_copy is not implemented "
                "for unified_kv"
            )
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
        else:
            indices = indices.to(self.device, dtype=torch.int64)

        saved_swa_mask = kv_cache_cpu["valid_swa_mask"].to(
            indices.device, dtype=torch.bool
        )
        # The allocator owns current SWA occupancy. Restore only old checkpoint
        # rows that still have a live destination, never the reserved zero slot.
        restore_rows = (
            self.full_to_swa_index_mapping[indices][saved_swa_mask] > 0
        ).cpu()
        _, valid_swa_locs = self._compute_swa_mask_and_locs(indices, saved_swa_mask)
        compressed_indices = self._split_compressed_indices(indices)

        swa_cpu = [layer[restore_rows] for layer in kv_cache_cpu["swa"]]
        self.swa_kv_pool.load_cpu_copy(swa_cpu, valid_swa_locs)
        for ratio, data in kv_cache_cpu["compressed_kv"].items():
            self.kv_pools[ratio].load_cpu_copy(data, compressed_indices[ratio])
        for ratio, data in kv_cache_cpu["indexer"].items():
            self.index_pools[ratio].load_cpu_copy(data, compressed_indices[ratio])

        for pools, states in (
            (self.compress_state_pools, kv_cache_cpu["compress_state"]),
            (self.indexer_compress_state_pools, kv_cache_cpu["indexer_compress_state"]),
        ):
            for pool, state in zip(pools, states):
                if pool is not None and state is not None:
                    if not pool.request_scoped:
                        state = state[restore_rows]
                    pool.load_cpu_copy(
                        state,
                        self._cpu_copy_state_locs(pool, valid_swa_locs, req_pool_index),
                    )
