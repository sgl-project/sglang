"""Row formats of the NPU DeepSeek-V4-family single-KV / indexer-K pools.

One member per physical row shape, one per (generation, pool role). The shared
kernels ``KVLayout`` is the CUDA/TMA kernel contract and carries no arch22/arch35 row
shapes, so the NPU pools resolve their format into this enum at construction
time: ``_window_kv_layout()`` tags the non-compressed pools and
``compressed_kv_layout()`` the compressed ones, so ``_make_kv_pool`` only ever
sees members of this enum. The ``v41_fp4`` value keeps the shared enum's
spelling (the only one an external consumer could match); the other values
are NPU-only spellings — members are consumed by identity, never by value.
"""

import enum

import torch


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
    # A3 uses the same unquantized row for SWA and C1/C2, with BF16 index K.
    V41_BF16 = "v41_bf16"
    V41_SWA_FP8 = "v41_fp8"
    V41_CMP_FP4 = "v41_fp4"

    @classmethod
    def for_v4(cls, arch35: bool, hf_config) -> "NPUDSV4KVLayout":
        if not uses_full_bf16(hf_config):
            return cls.V4_FP8 if arch35 else cls.V4_BF16
        if not arch35:
            raise ValueError("DeepSeek-V4 NPU BF16 requires Ascend 950")
        return cls.V4_FULL_BF16

    @classmethod
    def resolve(
        cls, *, arch35: bool, is_v41: bool, ratio: int = 0
    ) -> "NPUDSV4KVLayout":
        if is_v41 and ratio == 0:
            return cls.V41_SWA_FP8 if arch35 else cls.V41_BF16
        if is_v41 and ratio in cls.COMPRESSED_RATIOS:
            return cls.V41_CMP_FP4 if arch35 else cls.V41_BF16
        return cls.for_v4(arch35, None)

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
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: 32,
            NPUDSV4KVLayout.V41_CMP_FP4: 16,
        }[self]

    @property
    def quant_mode(self):
        """``kv_compress_epilog_v2`` encoding; None = not written by that op.

        The V4 rows go through ``kv_compress_epilog``, whose encoding comes from
        the runtime quant path and changes with the CANN release.
        """
        return {
            NPUDSV4KVLayout.V4_BF16: None,
            NPUDSV4KVLayout.V4_FULL_BF16: None,
            NPUDSV4KVLayout.V41_BF16: None,
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: "mxfp8_bf16",
            NPUDSV4KVLayout.V41_CMP_FP4: "mxfp4_bf16",
        }[self]

    @property
    def quant(self) -> tuple:
        """(quant_mode, quant_group_size) for kv_compress_epilog_v2."""
        return self.quant_mode, self.quant_group

    @property
    def row_alignment(self) -> int:
        """Row-width alignment; None = not used by this row."""
        return {
            NPUDSV4KVLayout.V4_BF16: None,
            NPUDSV4KVLayout.V4_FULL_BF16: None,
            NPUDSV4KVLayout.V41_BF16: None,
            NPUDSV4KVLayout.V4_FP8: None,
            NPUDSV4KVLayout.V41_SWA_FP8: 32,
            NPUDSV4KVLayout.V41_CMP_FP4: 32,
        }[self]

    @property
    def kv_dtype(self) -> torch.dtype:
        if self in (
            NPUDSV4KVLayout.V4_BF16,
            NPUDSV4KVLayout.V4_FULL_BF16,
            NPUDSV4KVLayout.V41_BF16,
        ):
            return torch.bfloat16
        if self is NPUDSV4KVLayout.V41_CMP_FP4:
            return torch.uint8
        return torch.float8_e4m3fn

    @property
    def bytes_per_token(self) -> int:
        # All DeepSeek-V4/V4.1 models fix head_dim = 448 (nope) + 64 (rope) = 512.
        dim, dtype = self.kv_info(448, 64)
        return dim * dtype.itemsize

    @property
    def data_bytes(self) -> int:
        return self.bytes_per_token

    @property
    def scale_bytes(self) -> int:
        return 0

    def page_bytes(self, page_size: int) -> int:
        """Bytes in one PA_ND page for the fixed 512 head_dim."""
        return page_size * self.bytes_per_token

    def row_addressing(self, page_size: int) -> tuple[int, int, int]:
        return (self.bytes_per_token,) * 3

    def kv_info(self, nope_dim: int, rope_dim: int) -> tuple:
        """(kv_dim, kv_dtype) of the single-KV PA_ND buffer: last-dim size in
        store-dtype elements plus the store dtype.

        The arch35 V4 encoding belongs to the runtime quant path (608B on CANN
        9.2, 640B on 9.1), so its width is not derived here. V4.1 rows are fully
        quantized by kv_compress_epilog_v2 (no bf16 tail): dataCol = head_dim
        (mxfp8) or head_dim // 2 (packed mxfp4, two e2m1 per byte), scales are
        G * bf16.
        """
        if self in (
            NPUDSV4KVLayout.V4_BF16,
            NPUDSV4KVLayout.V4_FULL_BF16,
            NPUDSV4KVLayout.V41_BF16,
        ):
            return nope_dim + rope_dim, torch.bfloat16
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

    def indexer_kv_info(self, head_dim: int) -> tuple:
        """(k_dim, scale_dim, k_dtype, scale_dtype) of the indexer K / K-scale
        PA_ND buffers: last-dim sizes in store-dtype elements plus dtypes.

        The indexer rows follow the generation, not the pool side: ratios 1
        and 2 share the same packed-fp4 row shape. The V4.1 scale is one uint8
        e8m0 per 32 values.
        """
        if self in (NPUDSV4KVLayout.V4_FULL_BF16, NPUDSV4KVLayout.V41_BF16):
            return head_dim, 0, torch.bfloat16, torch.float32
        if self in (NPUDSV4KVLayout.V41_SWA_FP8, NPUDSV4KVLayout.V41_CMP_FP4):
            assert head_dim % 32 == 0, head_dim
            return head_dim // 2, head_dim // 32, torch.uint8, torch.uint8
        if self is NPUDSV4KVLayout.V4_FP8:
            return head_dim, 1, torch.float8_e4m3fn, torch.float32
        return head_dim, 1, torch.int8, torch.float16


# Compress ratios whose pool takes the fp4 row: the V4.1 generation. Attached
# outside the class body — a tuple there would be unpacked into str.__new__
# during member creation.
NPUDSV4KVLayout.COMPRESSED_RATIOS = (1, 2)


def uses_full_bf16(hf_config) -> bool:
    return getattr(hf_config, "_npu_v4_layout", None) is NPUDSV4KVLayout.V4_FULL_BF16
