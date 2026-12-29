"""KV cache storage capability of the DSA KV path on Ascend NPUs.

The configurator, the pool sizer and the device pool read the layout decisions
from here instead of re-deriving them from the dtype and the SoC; the attention
backend follows the device pool.
Pools without a DSA indexer (dense MLA, ModelSlim KV layouts) keep their own
layouts and do not consult it.
"""

import functools
import logging
from typing import Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

# Quantization block ("tile") of the C8 DSA KV record: the latent is
# quantized DSA_KV_QUANT_BLOCK_SIZE elements at a time, one FP32 scale per
# block. It is the tile_size MLAProlog writes with and the sparse-attention
# read takes; 128 is the only value the NPU operators validate today.
DSA_KV_QUANT_BLOCK_SIZE = 128
DSA_MXFP4_BLOCK_SIZE = 32


def mxfp4_dsa_row_bytes(kv_lora_rank: int, rope_dim: int) -> int:
    """Two E2M1 values per byte, one E8M0 scale per block, then BF16 RoPE."""
    # npu_anti_mx_quant reads the block scales in pairs.
    alignment = 2 * DSA_MXFP4_BLOCK_SIZE
    if kv_lora_rank % alignment:
        raise ValueError(
            f"MXFP4 KV requires kv_lora_rank to be a multiple of {alignment}"
        )
    return kv_lora_rank // 2 + kv_lora_rank // DSA_MXFP4_BLOCK_SIZE + 2 * rope_dim


def dsa_kv_cache_dim_override(
    dtype: torch.dtype, kv_lora_rank: int, rope_dim: int
) -> Optional[int]:
    if dtype == torch.uint8:
        return mxfp4_dsa_row_bytes(kv_lora_rank, rope_dim)
    return None


_NPU_NON_ARCH35_KV_CACHE_DTYPES = (
    "bf16, bfloat16, int8, or auto with a non-FP8 checkpoint"
)
_NPU_ARCH35_KV_CACHE_DTYPES = "bf16, bfloat16, fp8_e4m3, mxfp4, or auto"


class PackedQuantKvCapability(msgspec.Struct, frozen=True, kw_only=True):
    kv_cache_dtype: torch.dtype
    # Main MLA KV is stored as one packed record per token:
    # C8 stores scales after RoPE, C4 stores E8M0 scales before RoPE.
    main_kv_packed: bool
    main_kv_scale_dtype: Optional[torch.dtype]
    # Default indexer layout. Explicit MX recipes use their own block scales.
    indexer_quant: bool
    indexer_kv_dtype: torch.dtype
    indexer_scale_dtype: Optional[torch.dtype]
    unsupported_reason: Optional[str] = None

    @property
    def supported(self) -> bool:
        return self.unsupported_reason is None


def resolve_kv_capability(
    *,
    kv_cache_dtype: torch.dtype,
    is_arch35: bool,
    soc_name: str,
) -> PackedQuantKvCapability:
    if kv_cache_dtype in (torch.float8_e4m3fn, torch.uint8):
        # uint8 carries two E2M1 values per byte, with E8M0 block scales.
        c4 = kv_cache_dtype == torch.uint8
        if is_arch35:
            return PackedQuantKvCapability(
                kv_cache_dtype=kv_cache_dtype,
                main_kv_packed=True,
                main_kv_scale_dtype=torch.uint8 if c4 else torch.float32,
                indexer_quant=True,
                indexer_kv_dtype=torch.float8_e4m3fn,
                indexer_scale_dtype=torch.float32,
            )
        return PackedQuantKvCapability(
            kv_cache_dtype=kv_cache_dtype,
            main_kv_packed=False,
            main_kv_scale_dtype=None,
            indexer_quant=False,
            indexer_kv_dtype=kv_cache_dtype,
            indexer_scale_dtype=None,
            unsupported_reason=(
                f"DSA models cannot use a {kv_cache_dtype} KV cache on this NPU "
                f"({soc_name}): the packed FP8/MXFP4 DSA KV record requires an Ascend "
                "arch35 NPU. Supported --kv-cache-dtype values for DSA models on "
                f"this device: {_NPU_NON_ARCH35_KV_CACHE_DTYPES}."
            ),
        )
    if kv_cache_dtype == torch.int8:
        if is_arch35:
            return PackedQuantKvCapability(
                kv_cache_dtype=kv_cache_dtype,
                main_kv_packed=False,
                main_kv_scale_dtype=None,
                indexer_quant=False,
                indexer_kv_dtype=kv_cache_dtype,
                indexer_scale_dtype=None,
                unsupported_reason=(
                    f"DSA models cannot use a {kv_cache_dtype} KV cache on an "
                    f"Ascend arch35 NPU ({soc_name}); use fp8_e4m3 for the packed "
                    "DSA KV record there. Supported --kv-cache-dtype values for "
                    f"DSA models on this device: {_NPU_ARCH35_KV_CACHE_DTYPES}."
                ),
            )
        return PackedQuantKvCapability(
            kv_cache_dtype=kv_cache_dtype,
            main_kv_packed=True,
            main_kv_scale_dtype=torch.float32,
            # Indexer quantization is selected separately by the NPU pool.
            indexer_quant=False,
            indexer_kv_dtype=torch.bfloat16,
            indexer_scale_dtype=None,
        )
    return PackedQuantKvCapability(
        kv_cache_dtype=kv_cache_dtype,
        main_kv_packed=False,
        main_kv_scale_dtype=None,
        indexer_quant=False,
        indexer_kv_dtype=kv_cache_dtype,
        indexer_scale_dtype=None,
    )


@functools.lru_cache(maxsize=1)
def _get_npu_soc_name() -> str:
    try:
        return str(torch.npu.get_device_name())
    except Exception:
        logger.debug("Failed to query the NPU SoC name", exc_info=True)
        return "unknown SoC"


def resolve_npu_kv_capability(kv_cache_dtype: torch.dtype) -> PackedQuantKvCapability:
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return resolve_kv_capability(
        kv_cache_dtype=kv_cache_dtype,
        is_arch35=is_npu_arch35(),
        soc_name=_get_npu_soc_name(),
    )
