"""Row formats of the NPU DeepSeek-V4-family single-KV / indexer-K pools.

One member per physical row shape, one per (generation, pool role). The shared
kernels ``KVLayout`` is the CUDA/TMA kernel contract and carries no arch22/arch35 row
shapes, so the NPU pools resolve their format into this enum at construction
time. Main KV and index keys have independent dtypes. The planner and both
pools resolve their physical row widths from the same layouts.
"""

import enum

import torch

from sglang.srt.utils.common import ceil_div, round_up

A3_INT8_IMPL = "cann_ops_transformer_a3_int8"


def pa_nd_num_pages(size: int, page_size: int) -> int:
    """Physical pages including the reserved page in a PA_ND pool."""
    return (size + page_size + 1) // page_size


def get_a3_c2_state_bank_count(num_req_slots: int) -> int:
    from sglang.srt.layers.dp_attention import get_eager_max_batch_size

    # CompressorV2 needs a bank even for TP-padded rows. Slot 0 is reserved.
    return max(num_req_slots, get_eager_max_batch_size(num_req_slots - 1))


class NPUDSV4KVLayout(str, enum.Enum):
    # V4_BF16 uses int8 index K on A3. V4_FULL_BF16 also keeps index K in BF16.
    V4_BF16 = "v4_bf16"
    V4_FULL_BF16 = "v4_full_bf16"
    V4_FP8 = "v4_fp8"
    # A3 uses the same main row format for SWA and C1/C2.
    V41_BF16 = "v41_bf16"
    # Signed 608-byte CSA record: BF16 RoPE, INT8 NoPE, BF16 group scales, padding.
    V41_C8 = "v41_c8"
    V41_SWA_FP8 = "v41_fp8"
    V41_CMP_FP4 = "v41_fp4"
    COMPRESSED_RATIOS = enum.nonmember((1, 2))

    @property
    def is_v41(self) -> bool:
        return self in (
            NPUDSV4KVLayout.V41_BF16,
            NPUDSV4KVLayout.V41_C8,
            NPUDSV4KVLayout.V41_SWA_FP8,
            NPUDSV4KVLayout.V41_CMP_FP4,
        )

    @classmethod
    def for_v4(cls, arch35: bool, hf_config) -> "NPUDSV4KVLayout":
        if not uses_full_bf16(hf_config):
            return cls.V4_FP8 if arch35 else cls.V4_BF16
        if not arch35:
            raise ValueError("DeepSeek-V4 NPU BF16 requires Ascend 950")
        return cls.V4_FULL_BF16

    @property
    def is_compressed(self) -> bool:
        # A property of the pool role, not of the layer's compress ratio -- a
        # ratio-1 aggregate is still read as cmp_kv by the ds41 attention op.
        return self is NPUDSV4KVLayout.V41_CMP_FP4

    @property
    def quant_group(self) -> int:
        """Values sharing one quant scale; None = not used by this row."""
        return {
            NPUDSV4KVLayout.V4_BF16: None,
            NPUDSV4KVLayout.V4_FULL_BF16: None,
            NPUDSV4KVLayout.V41_BF16: None,
            NPUDSV4KVLayout.V41_C8: 64,
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: 32,
            NPUDSV4KVLayout.V41_CMP_FP4: 16,
        }[self]

    @property
    def quant_mode(self):
        """Packed V4.1 writer encoding, or None for other layouts.

        The V4 rows go through ``kv_compress_epilog``, whose encoding comes from
        the runtime quant path and changes with the CANN release.
        """
        return {
            NPUDSV4KVLayout.V4_BF16: None,
            NPUDSV4KVLayout.V4_FULL_BF16: None,
            NPUDSV4KVLayout.V41_BF16: None,
            NPUDSV4KVLayout.V41_C8: "int8_bf16",
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: "mxfp8_bf16",
            NPUDSV4KVLayout.V41_CMP_FP4: "mxfp4_bf16",
        }[self]

    @property
    def quant(self) -> tuple:
        """(quant_mode, quant_group_size) for the packed writer."""
        return self.quant_mode, self.quant_group

    @property
    def row_alignment(self) -> int:
        """Row-width alignment; None = not used by this row."""
        return {
            NPUDSV4KVLayout.V4_BF16: None,
            NPUDSV4KVLayout.V4_FULL_BF16: None,
            NPUDSV4KVLayout.V41_BF16: None,
            NPUDSV4KVLayout.V41_C8: 32,
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: 32,
            NPUDSV4KVLayout.V41_CMP_FP4: 32,
        }[self]

    def kv_info(self, nope_dim: int, rope_dim: int) -> tuple:
        """(kv_dim, kv_dtype) of the single-KV PA_ND buffer: last-dim size in
        store-dtype elements plus the store dtype.

        The arch35 V4 encoding belongs to the runtime quant path (608B on CANN
        9.2, 640B on 9.1), so its width is not derived here. On arch35 V4.1,
        kv_compress_epilog_v2 stores one or two values per byte plus BF16 scales.
        """
        if self in (
            NPUDSV4KVLayout.V4_BF16,
            NPUDSV4KVLayout.V4_FULL_BF16,
            NPUDSV4KVLayout.V41_BF16,
        ):
            return nope_dim + rope_dim, torch.bfloat16
        if self is NPUDSV4KVLayout.V41_C8:
            if (nope_dim, rope_dim) != (448, 64):
                raise ValueError(
                    f"A3 INT8 KV requires 448 NoPE + 64 RoPE, got {nope_dim} + {rope_dim}"
                )
            # Only NoPE is quantized; RoPE and the per-group scales stay BF16.
            scale_count = ceil_div(nope_dim, self.quant_group)
            row_bytes = (
                nope_dim * torch.int8.itemsize
                + (rope_dim + scale_count) * torch.bfloat16.itemsize
            )
            return round_up(row_bytes, self.row_alignment), torch.int8
        if self is NPUDSV4KVLayout.V4_FP8:
            from sgl_kernel_npu.operators.mem_cache import get_npu_kv_quant_path

            return (
                get_npu_kv_quant_path().packed_dim(nope_dim, rope_dim),
                torch.float8_e4m3fn,
            )
        head = nope_dim + rope_dim
        assert head > 0, head
        data = head // 2 if self is NPUDSV4KVLayout.V41_CMP_FP4 else head
        raw = data + 2 * -(-head // self.quant_group)
        align = self.row_alignment
        dtype = (
            torch.uint8 if self is NPUDSV4KVLayout.V41_CMP_FP4 else torch.float8_e4m3fn
        )
        return -(-raw // align) * align, dtype

    def page_bytes(self, page_size: int, nope_dim: int, rope_dim: int) -> int:
        """Bytes in one PA_ND page, including any per-row alignment."""
        dim, dtype = self.kv_info(nope_dim, rope_dim)
        return page_size * dim * dtype.itemsize

    def indexer_kv_info(self, head_dim: int) -> tuple:
        """V4 fixes its index format; V4.1 selects it independently."""
        indexer = {
            NPUDSV4KVLayout.V4_BF16: NPUDSV4IndexerLayout.INT8,
            NPUDSV4KVLayout.V4_FULL_BF16: NPUDSV4IndexerLayout.BF16,
            NPUDSV4KVLayout.V4_FP8: NPUDSV4IndexerLayout.FP8,
        }[self]
        return indexer.row_info(head_dim)


class NPUDSV4IndexerLayout(enum.Enum):
    """The index K and scale formats are independent of the main KV rows."""

    BF16 = "bfloat16"
    INT8 = "int8"
    FP4 = "fp4"
    FP8 = "fp8"

    @classmethod
    def for_v41(cls, *, is_arch35: bool, indexer_kv_cache_dtype: str | None):
        if indexer_kv_cache_dtype is None:
            return cls.FP4 if is_arch35 else cls.BF16
        if is_arch35 or indexer_kv_cache_dtype != "int8":
            raise ValueError(
                f"DeepSeek-V4.1 --indexer-kv-cache-dtype={indexer_kv_cache_dtype} is unsupported; "
                "only int8 on Ascend A3 is available."
            )
        return cls.INT8

    def row_info(self, head_dim: int) -> tuple[int, int, torch.dtype, torch.dtype]:
        """Number of K and scale elements, then their storage dtypes."""
        if self is NPUDSV4IndexerLayout.BF16:
            return head_dim, 0, torch.bfloat16, torch.float32
        if self is NPUDSV4IndexerLayout.INT8:
            return head_dim, 1, torch.int8, torch.float16
        if self is NPUDSV4IndexerLayout.FP8:
            return head_dim, 1, torch.float8_e4m3fn, torch.float32
        assert head_dim % 32 == 0, head_dim
        return head_dim // 2, head_dim // 32, torch.uint8, torch.uint8

    def row_bytes(self, head_dim: int) -> int:
        k, scale, k_dtype, scale_dtype = self.row_info(head_dim)
        return k * k_dtype.itemsize + scale * scale_dtype.itemsize


def resolve_v41_kv_layout(
    *, compress_ratio: int, is_arch35: bool, kv_cache_dtype: torch.dtype
) -> NPUDSV4KVLayout:
    """Shared by the V4.1 pool and its memory planner."""
    if compress_ratio not in (0, *NPUDSV4KVLayout.COMPRESSED_RATIOS):
        raise ValueError(f"Unsupported V4.1 compression ratio: {compress_ratio}")
    if not is_arch35:
        return {
            torch.bfloat16: NPUDSV4KVLayout.V41_BF16,
            torch.int8: NPUDSV4KVLayout.V41_C8,
        }[kv_cache_dtype]
    if kv_cache_dtype == torch.int8:
        raise ValueError("DeepSeek-V4.1 --kv-cache-dtype int8 requires Ascend A3.")
    return (
        NPUDSV4KVLayout.V41_CMP_FP4 if compress_ratio else NPUDSV4KVLayout.V41_SWA_FP8
    )


def uses_full_bf16(hf_config) -> bool:
    return getattr(hf_config, "_npu_v4_layout", None) is NPUDSV4KVLayout.V4_FULL_BF16
