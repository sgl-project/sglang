import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.mem_cache.platform_kv_cache_dtype import (
    registered_kv_cache_storage_dtype,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_hip
from sglang.srt.utils.device import get_device_capability

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

logger = logging.getLogger(__name__)

_is_hip = is_hip()

TORCH_DTYPE_TO_KV_CACHE_STR = {
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.float8_e4m3fnuz: "fp8_e4m3",
    torch.float8_e5m2: "fp8_e5m2",
    torch.bfloat16: "bf16",
}

# Quantization recipes of the NPU DSA quantized indexer cache. Unlike the
# quant_lightning_indexer (v2) FP8/MXFP8/FP4 quant modes, the INT8 recipe
# runs the v1 npu_quant_lightning_indexer op, where the quantization is
# implied by the INT8 key dtype (its quant_mode args stay 0).
QUANT_MODE_TOKEN_INT8 = 0
QUANT_MODE_TOKEN_FP8 = 1
QUANT_MODE_MXFP8 = 3
QUANT_MODE_MXFP4 = 5

_INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE = {
    "int8": QUANT_MODE_TOKEN_INT8,
    "fp8_e4m3": QUANT_MODE_TOKEN_FP8,
    "mxfp8": QUANT_MODE_MXFP8,
    "fp4_e2m1": QUANT_MODE_MXFP4,
}


# FA4 on SM90 reads an fp8 e4m3 KV cache with unquantized (fp16/bf16) Q, casting
# K/V in-kernel, but only at these head dims (flash_attn.cute interface rejects others).
FA4_SM90_FP8_KV_HEAD_DIMS = (256, 512)


def current_device_index() -> int:
    """The worker's own CUDA device, which set_device selected before KV cache and
    attention backend init. get_device_capability() alone reads GPU 0, and with
    --base-gpu-id that GPU can be a different architecture."""
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def fa4_casts_fp8_kv(
    *,
    kv_cache_dtype: torch.dtype,
    kv_cache_dtype_str: str,
    use_mla: bool,
    device_capability: tuple,
) -> bool:
    """Whether FA4 reads this KV cache with unquantized Q, casting K/V in-kernel.

    SM90 fp8 e4m3 only (MXFP8 has its own block-scaled path). MHA only: absorbed
    MLA passes qv, which that kernel path does not take. The kernel also needs a
    head_dim in FA4_SM90_FP8_KV_HEAD_DIMS; callers check that against their layers.
    """
    return (
        device_capability[0] == 9
        and kv_cache_dtype == torch.float8_e4m3fn
        and kv_cache_dtype_str != "mxfp8"
        and not use_mla
    )


def _fa4_draft_reads_kv_dtype(
    kv_cache_dtype: torch.dtype,
    kv_cache_dtype_str: str,
    draft_model_config: Optional["ModelConfig"],
) -> bool:
    """Whether an fa4 draft runner of this config can read this quantized KV cache."""
    if _is_hip or draft_model_config is None:
        return False
    from sglang.srt.configs.model_config import AttentionArch

    if getattr(draft_model_config, "head_dim", None) not in FA4_SM90_FP8_KV_HEAD_DIMS:
        return False
    is_mla = getattr(draft_model_config, "attention_arch", None) == AttentionArch.MLA
    return fa4_casts_fp8_kv(
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_dtype_str=kv_cache_dtype_str,
        use_mla=is_mla,
        device_capability=get_device_capability(current_device_index()),
    )


KV_CACHE_DTYPE_SKIP_SLIDING_WINDOW = "sliding_window"


def kv_cache_dtype_skip_layers_swa_dtype(
    *,
    kv_cache_dtype: torch.dtype,
    model_dtype: torch.dtype,
    is_draft_worker: bool,
) -> Optional[torch.dtype]:
    """KV dtype of the sliding-window sub-pool under --kv-cache-dtype-skip-layers.

    The skipped layers keep the model dtype while the full-attention layers use
    ``kv_cache_dtype``. None means the flag does not apply and both sub-pools
    share ``kv_cache_dtype``: the flag is unset, the runner is a draft (the flag
    covers the target model only), or the cache already stores the model dtype.
    """
    from sglang.srt.runtime_context import get_model

    if is_draft_worker or not get_model().kv_cache_dtype_skip_layers:
        return None
    if kv_cache_dtype == model_dtype:
        return None
    return model_dtype


def swa_shares_full_kv_geometry(model_config: "ModelConfig") -> bool:
    """Whether sliding-window layers store K/V rows shaped like the full
    layers'. The hybrid pool allocates both sub-pools with the full geometry."""
    return (
        model_config.get_swa_num_kv_heads(1) == model_config.get_num_kv_heads(1)
        and model_config.swa_head_dim == model_config.head_dim
        and model_config.swa_v_head_dim == model_config.v_head_dim
    )


def check_fp4_hybrid_swa_supported(
    model_config: "ModelConfig", *, native: bool
) -> None:
    """Check the native GenMHA contract before weight loading and pool allocation."""
    if not native:
        # FlashInfer's workspace and page table describe only one pool.
        raise NotImplementedError(
            "Hybrid SWA needs native FP4 attention (--kv-cache-dtype nvfp4 "
            "with trtllm_mha prefill and decode on SM100)."
        )
    text = model_config.hf_text_config
    if model_config.attention_chunk_size:
        raise NotImplementedError(
            "Hybrid SWA NVFP4 does not support chunk-local attention (e.g. Llama 4)."
        )
    if (getattr(text, "attn_logit_softcapping", None) or 0) > 0:
        raise NotImplementedError(
            "Hybrid SWA NVFP4 does not support attention logit softcapping."
        )

    # The native output buffer has one width, even on models with per-layer
    # query heads (Laguna) or a separate sliding-window setting (Step3p5).
    q_heads = {model_config.num_attention_heads}
    q_heads.update(getattr(text, "num_attention_heads_per_layer", None) or ())
    other = getattr(text, "attention_other_setting", None)
    if isinstance(other, dict) and other.get("num_attention_heads") is not None:
        q_heads.add(other["num_attention_heads"])
    if len(q_heads) > 1:
        raise NotImplementedError(
            f"Hybrid SWA NVFP4 does not support different query head counts {q_heads}."
        )

    if model_config.is_hybrid_swa_compress or not swa_shares_full_kv_geometry(
        model_config
    ):
        raise NotImplementedError(
            "Hybrid SWA NVFP4 requires the same KV head layout for full and sliding-window layers."
        )
    if (
        model_config.head_dim != model_config.v_head_dim
        or model_config.head_dim not in (64, 128, 256)
    ):
        raise NotImplementedError(
            "Hybrid SWA NVFP4 needs equal K/V head dimensions of 64, 128 or 256, "
            f"got {model_config.head_dim}/{model_config.v_head_dim}."
        )


def mxfp8_kv_via_bf16(*, platform) -> bool:
    """SM90 and SM120 lack the tcgen05 block-scaled operands of the FA4 MXFP8
    path: prefill reads a BF16 copy of an MXFP8 cache, decode dequantizes inline."""
    return platform.is_sm90 or platform.is_sm120


def configure_kv_cache_dtype(
    *,
    server_args_kv_cache_dtype: str,
    quant_config: Optional["QuantizationConfig"],
    model_dtype: torch.dtype,
    is_draft_worker: bool,
    is_dflash: bool,
    speculative_draft_attention_backend: str,
    speculative_draft_kv_cache_dtype: Optional[str] = None,
    model_config: Optional["ModelConfig"] = None,
) -> tuple[str, torch.dtype]:
    """(label, torch dtype) of a runner's KV cache; a pool in the compute
    dtype is labelled "auto", which backends gate FP8 casts and descales on.

    ``model_config`` is the runner's own model, which decides whether a draft
    can keep an INT8 target's packed DSA record."""
    if is_draft_worker and speculative_draft_kv_cache_dtype is not None:
        server_args_kv_cache_dtype = speculative_draft_kv_cache_dtype
    kv_cache_dtype_str = server_args_kv_cache_dtype
    if server_args_kv_cache_dtype == "auto":
        kv_cache_quant_algo = getattr(quant_config, "kv_cache_quant_algo", None)
        if (
            isinstance(kv_cache_quant_algo, str)
            and kv_cache_quant_algo.upper() == "FP8"
        ):
            kv_cache_dtype = fp8_dtype if _is_hip else torch.float8_e4m3fn
            kv_cache_dtype_str = TORCH_DTYPE_TO_KV_CACHE_STR[kv_cache_dtype]
        else:
            kv_cache_dtype = model_dtype
    elif server_args_kv_cache_dtype == "fp8_e5m2":
        if current_platform.is_cpu():
            raise ValueError("--kv-cache-dtype fp8_e5m2 is not supported on CPU.")
        if _is_hip:  # Using natively supported format
            kv_cache_dtype = fp8_dtype
        else:
            kv_cache_dtype = torch.float8_e5m2
    elif server_args_kv_cache_dtype == "fp8_e4m3":
        if _is_hip:  # Using natively supported format
            kv_cache_dtype = fp8_dtype
        else:
            kv_cache_dtype = torch.float8_e4m3fn
    elif server_args_kv_cache_dtype == "mxfp4":
        kv_cache_dtype = torch.uint8
    elif server_args_kv_cache_dtype == "mxfp8":
        kv_cache_dtype = torch.float8_e4m3fn
    elif server_args_kv_cache_dtype in ("bf16", "bfloat16"):
        kv_cache_dtype = torch.bfloat16
    elif server_args_kv_cache_dtype == "hif8":
        if not current_platform.is_npu():
            raise ValueError("--kv-cache-dtype hif8 requires Ascend 950")
        from sglang.srt.hardware_backend.npu.kv_capability import resolve_hif8_kv_dtype

        kv_cache_dtype = resolve_hif8_kv_dtype(model_config, model_dtype)
    elif server_args_kv_cache_dtype == "int8":
        # Startup and backend checks allow int8 KV caching for DSA on Ascend A2
        # and for MHA, GQA and MLA on Cambricon MLU.
        kv_cache_dtype = torch.int8
    elif server_args_kv_cache_dtype in ("nvfp4", "fp4_mx_block16", "fp4_e4m3_block16"):
        if hasattr(torch, "float4_e2m1fn_x2"):
            kv_cache_dtype = torch.float4_e2m1fn_x2
            logger.warning(
                "%s KV Cache might lead to an accuracy drop!",
                server_args_kv_cache_dtype.upper(),
            )
        else:
            raise ValueError(
                f"--kv-cache-dtype={server_args_kv_cache_dtype} requires "
                "torch.float4_e2m1fn_x2 support. Please use PyTorch 2.8.0+ "
                "with CUDA 12.8+."
            )
    elif (
        storage_dtype := registered_kv_cache_storage_dtype(server_args_kv_cache_dtype)
    ) is not None:
        kv_cache_dtype = storage_dtype
    else:
        raise ValueError(f"Unsupported kv_cache_dtype: {server_args_kv_cache_dtype}.")

    # DFLASH: fa4 draft attention needs K.dtype == Q.dtype except where FA4 casts the
    # cache in-kernel (fa4_casts_fp8_kv, the predicate FlashAttentionBackend runs on),
    # so elsewhere give the fa4 draft its own compute-dtype KV.
    if (
        is_draft_worker
        and is_dflash
        and speculative_draft_attention_backend == "fa4"
        and kv_cache_dtype != model_dtype
        and not _fa4_draft_reads_kv_dtype(
            kv_cache_dtype, kv_cache_dtype_str, model_config
        )
    ):
        logger.info(
            "DFLASH fa4 draft: overriding KV cache dtype %s -> %s "
            "(fa4 needs K.dtype == Q.dtype; cannot read the target's quantized KV).",
            kv_cache_dtype,
            model_dtype,
        )
        kv_cache_dtype = model_dtype
        # "auto" is the tag for an unquantized pool; backends gate descale on it.
        kv_cache_dtype_str = "auto"

    # On Ascend, INT8 is the packed DSA record. A draft with any other layout
    # would cast its K/V to INT8 without scales, so it gets its own
    # compute-dtype KV.
    if (
        is_draft_worker
        and kv_cache_dtype == torch.int8
        and get_platform().is_npu
        and not draft_reads_packed_dsa_kv(
            draft_model_config=model_config,
            draft_attention_backend=speculative_draft_attention_backend,
        )
    ):
        logger.info(
            "Draft cannot read the target's packed INT8 DSA KV record: "
            "overriding its KV cache dtype %s -> %s.",
            kv_cache_dtype,
            model_dtype,
        )
        kv_cache_dtype = model_dtype
        kv_cache_dtype_str = "auto"

    return kv_cache_dtype_str, kv_cache_dtype


def draft_reads_packed_dsa_kv(
    *,
    draft_model_config: Optional["ModelConfig"],
    draft_attention_backend: Optional[str],
) -> bool:
    """Whether a draft's own KV layout is the packed DSA record: a DSA draft
    read by the Ascend backend's sparse attention. An unknown draft model is
    taken as one that cannot read it."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    return (
        draft_model_config is not None
        and is_deepseek_dsa(draft_model_config.hf_config)
        and draft_attention_backend in (None, "ascend")
    )


def resolve_indexer_quant_mode(
    indexer_kv_cache_dtype: Optional[str],
    main_kv_cache_dtype: torch.dtype,
    *,
    main_kv_cache_dtype_str: Optional[str] = None,
    kpool_compressed: bool = False,
) -> Optional[int]:
    """Map --indexer-kv-cache-dtype to a quantized-indexer recipe for the
    NPU DSA indexer cache.

    MXFP4 main KV defaults to token-wise FP8 index keys. FP8 main KV keeps
    the default block-32 MXFP8 indexer (quant_mode 3) -- or the token-wise
    FP8 indexer (quant_mode 1) when kpool_compressed, because the
    kpool-compressed DSA indexer (pool_key_indexer) supports only the
    token-wise recipes. HiF8 KPool also uses token-wise FP8 keys.
    An INT8 main KV cache resolves to the INT8 indexer
    (quant_mode 0) in the pool itself; any other main dtype leaves the
    quantized indexer disabled (the DSA indexer then runs the legacy bf16
    lightning-indexer path).

    Explicit recipes: "int8" is incompatible with FP8 and MXFP4 main KV.
    "fp8_e4m3" / "mxfp8" / "fp4_e2m1" (quant_lightning_indexer v2)
    pair with the FP8 or MXFP4 main KV cache
    and may also be requested over a BF16 main cache, where only the indexer
    cache is quantized (arch35 only; checked at argument-resolution time).
    The MX recipes (mxfp8 / fp4_e2m1) are rejected for kpool_compressed
    models, which the kpool-compressed indexer cannot read.
    """
    is_mxfp4_main = main_kv_cache_dtype_str == "mxfp4"
    if indexer_kv_cache_dtype is None:
        if is_mxfp4_main or (kpool_compressed and main_kv_cache_dtype_str == "hif8"):
            return QUANT_MODE_TOKEN_FP8
        if main_kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return QUANT_MODE_TOKEN_FP8 if kpool_compressed else QUANT_MODE_MXFP8
        return None
    quant_mode = _INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE.get(indexer_kv_cache_dtype)
    if quant_mode is None:
        raise ValueError(
            f"Unsupported indexer_kv_cache_dtype: {indexer_kv_cache_dtype}."
        )
    if kpool_compressed and quant_mode in (QUANT_MODE_MXFP8, QUANT_MODE_MXFP4):
        raise ValueError(
            f"--indexer-kv-cache-dtype={indexer_kv_cache_dtype} "
            "(quant_lightning_indexer v2 MX recipe) is not supported by the "
            "kpool-compressed DSA indexer (pool_key_indexer); use fp8_e4m3 "
            "or int8."
        )
    is_fp8_main = main_kv_cache_dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    )
    if quant_mode == QUANT_MODE_TOKEN_INT8 and is_mxfp4_main:
        raise ValueError("--indexer-kv-cache-dtype int8 is incompatible with MXFP4 KV")
    if quant_mode == QUANT_MODE_TOKEN_INT8 and is_fp8_main:
        raise ValueError(
            f"--indexer-kv-cache-dtype={indexer_kv_cache_dtype} requires a "
            "non-FP8 main KV cache (--kv-cache-dtype auto, bf16 or int8): "
            "the FP8 main cache already stores the indexer quantized. "
            f"Got main KV cache dtype {main_kv_cache_dtype}."
        )
    # The v2 recipes (fp8_e4m3 / mxfp8 / fp4_e2m1) run on the arch35
    # quant_lightning_indexer kernels; over a BF16 main store they quantize
    # the indexer cache independently of the main KV. The arch35 requirement
    # is enforced at argument-resolution time
    # (handle_indexer_kv_cache_compatibility).
    if quant_mode == QUANT_MODE_MXFP4 and not hasattr(torch, "float4_e2m1fn_x2"):
        raise ValueError(
            "--indexer-kv-cache-dtype=fp4_e2m1 requires "
            "torch.float4_e2m1fn_x2 support. Please use PyTorch 2.8.0+."
        )
    return quant_mode
