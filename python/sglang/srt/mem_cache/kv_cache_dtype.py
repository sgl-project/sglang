import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.mem_cache.platform_kv_cache_dtype import (
    registered_kv_cache_storage_dtype,
)
from sglang.srt.platforms import current_platform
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


def kv_cache_dtype_str(dtype: torch.dtype) -> str:
    """The --kv-cache-dtype label of a resolved pool dtype ("bf16", "fp8_e4m3",
    ...); ``str(dtype)`` for dtypes without one."""
    return TORCH_DTYPE_TO_KV_CACHE_STR.get(dtype, str(dtype).removeprefix("torch."))


# kv_cache_dtype_str under a name the resolvers' same-named argument does not shadow.
_dtype_label = kv_cache_dtype_str


def pool_layer_kv_dtype(pool, layer_id: int) -> torch.dtype:
    """KV dtype a layer's K/V live in. A hybrid pool can keep its sliding-window
    sub-pool in another dtype than the full one (SGLANG_OPT_SWA_KV_CACHE_DTYPE),
    so per-layer consumers (FP8 descales, Q dtype, fused K/V stores) ask the
    pool instead of reading one runner-wide dtype."""
    per_layer = getattr(pool, "layer_kv_dtype", None)
    return per_layer(layer_id) if callable(per_layer) else pool.dtype


# Quantization recipes of the NPU DSA quantized indexer cache. Unlike the
# quant_lightning_indexer (v2) FP8/MXFP8/FP4 quant modes, the INT8 recipe
# runs the v1 npu_quant_lightning_indexer op, where the quantization is
# implied by the INT8 key dtype (its quant_mode args stay 0).
QUANT_MODE_TOKEN_INT8 = 0

_INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE = {
    "int8": QUANT_MODE_TOKEN_INT8,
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
    elif server_args_kv_cache_dtype == "mxfp8":
        kv_cache_dtype = torch.float8_e4m3fn
    elif server_args_kv_cache_dtype in ("bf16", "bfloat16"):
        kv_cache_dtype = torch.bfloat16
    elif server_args_kv_cache_dtype == "int8":
        # Startup checks and the NPU capability admit it for DSA on A2 only.
        kv_cache_dtype = torch.int8
    elif server_args_kv_cache_dtype in ("nvfp4", "fp4_mx_block16"):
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

    # INT8 only exists as the packed DSA record. A draft with any other layout
    # would cast its K/V to INT8 without scales, so it gets its own
    # compute-dtype KV.
    if (
        is_draft_worker
        and kv_cache_dtype == torch.int8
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
) -> Optional[int]:
    """Map --indexer-kv-cache-dtype to a quantized-indexer recipe for the
    NPU DSA indexer cache.

    None leaves the pool to select the default: an FP8 main KV uses an FP8
    indexer, an INT8 main KV uses an INT8 indexer, and a BF16 main KV uses
    an unquantized BF16 indexer. The explicit INT8 recipe requires a non-FP8
    main KV; the FP8 main cache already stores the indexer quantized.
    """
    if indexer_kv_cache_dtype is None:
        return None
    quant_mode = _INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE.get(indexer_kv_cache_dtype)
    if quant_mode is None:
        raise ValueError(
            f"Unsupported indexer_kv_cache_dtype: {indexer_kv_cache_dtype}."
        )
    if main_kv_cache_dtype == torch.float8_e4m3fn:
        raise ValueError(
            f"--indexer-kv-cache-dtype={indexer_kv_cache_dtype} requires a "
            "non-FP8 main KV cache (--kv-cache-dtype auto, bf16 or int8), "
            f"got {main_kv_cache_dtype}."
        )
    return quant_mode


# SGLANG_OPT_SWA_KV_CACHE_DTYPE values -> setting. "" / "auto": BF16 window
# sub-pool for the models in BF16_SWA_KV_DEFAULT_ARCHS next to an fp8_e4m3 global
# KV when the attention backends read a per-layer KV dtype, else the global dtype.
# "bf16" / "bfloat16": BF16 window sub-pool, raising where it cannot be served.
_SWA_KV_CACHE_DTYPE_SETTINGS = {
    "": "auto",
    "auto": "auto",
    "bf16": "bf16",
    "bfloat16": "bf16",
}

# Backends that read a layer's KV dtype from its sub-pool (per-layer Q/KV dtype,
# descales, fused K/V stores), i.e. can serve a BF16 window next to an FP8 pool.
BF16_SWA_KV_ATTENTION_BACKENDS = frozenset({"trtllm_mha"})

# Models whose sliding-window KV is BF16 by default next to an fp8_e4m3 global
# KV: Ergo, whose precision policy keeps the SWA KV in BF16.
BF16_SWA_KV_DEFAULT_ARCHS = frozenset({"ErgoForCausalLM"})


def bf16_swa_kv_default(model_config) -> bool:
    """``model_config``'s architecture opts into the BF16-SWA default."""
    hf_config = getattr(model_config, "hf_config", None)
    archs = getattr(hf_config, "architectures", None) or ()
    return any(arch in BF16_SWA_KV_DEFAULT_ARCHS for arch in archs)


def swa_kv_cache_dtype_setting() -> str:
    """SGLANG_OPT_SWA_KV_CACHE_DTYPE canonicalized to "auto" or "bf16"."""
    from sglang.srt.environ import envs

    raw = envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.get().strip().lower()
    if raw not in _SWA_KV_CACHE_DTYPE_SETTINGS:
        allowed = sorted(k for k in _SWA_KV_CACHE_DTYPE_SETTINGS if k)
        msg = f"SGLANG_OPT_SWA_KV_CACHE_DTYPE={raw!r}: expected one of {allowed}"
        raise ValueError(f"{msg} or empty.")
    return _SWA_KV_CACHE_DTYPE_SETTINGS[raw]


def resolve_swa_kv_cache_dtype(
    kv_cache_dtype: torch.dtype,
    *,
    kv_cache_dtype_str: Optional[str] = None,
    is_hybrid_swa: bool = True,
    mha_window_pool: bool = True,
    unified_memory: bool = False,
    attention_backends: Optional[tuple] = None,
    bf16_default: bool = False,
) -> tuple[Optional[torch.dtype], Optional[str]]:
    """The sliding-window sub-pool's KV dtype for a TARGET runner's pool, None
    when it is ``kv_cache_dtype``, and why the BF16 default could not apply to a
    model that opts into it (None otherwise; the start-up warning).

    ``is_hybrid_swa``: the model has a window sub-pool. ``mha_window_pool``: a
    plain MHA one (not MLA, not compressed). ``attention_backends``: the
    ``(prefill, decode)`` pair, None if not known yet. Draft runners must not
    call this: their KV dtype is --speculative-draft-kv-cache-dtype."""
    setting = swa_kv_cache_dtype_setting()
    if not is_hybrid_swa or kv_cache_dtype == torch.bfloat16:
        return None, None
    label = kv_cache_dtype_str or _dtype_label(kv_cache_dtype)
    fp8_global = (
        kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and label == "fp8_e4m3"
    )
    gap = None
    if attention_backends is not None:
        bad = [b for b in attention_backends if b not in BF16_SWA_KV_ATTENTION_BACKENDS]
        if bad:
            gap = f"attention backends {bad} read one KV dtype for every layer"
    if setting == "bf16":
        if not mha_window_pool or unified_memory or not fp8_global or gap:
            raise ValueError(
                "SGLANG_OPT_SWA_KV_CACHE_DTYPE=bf16 needs an MHA hybrid "
                "sliding-window pool, --kv-cache-dtype fp8_e4m3, no "
                f"--enable-unified-memory and trtllm_mha ({gap or label})."
            )
        return torch.bfloat16, None
    if not bf16_default or not mha_window_pool:
        return None, None
    if not fp8_global:
        return None, f"the global KV cache is {label}, not fp8_e4m3"
    if unified_memory:
        return None, "--enable-unified-memory keeps one dtype for every sub-pool"
    if gap is not None:
        return None, gap
    return torch.bfloat16, None
