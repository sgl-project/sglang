from __future__ import annotations

from typing import Any, Optional

import torch

from sglang.srt.environ import envs

EPD_PULL_PROTOCOL_VERSION = 1

EPD_SEG_OWNER_KEY = "epd_seg_owner"
EPD_SEG_HIDDEN_KEY = "epd_seg_hidden"
EPD_SEG_DTYPE_KEY = "epd_seg_dtype"
EPD_SEG_CACHE_KEY = "epd_cache_key"
EPD_SEG_MC_CFG_KEY = "epd_mc_cfg"
EPD_SEG_WEIGHT_VERSION_KEY = "epd_weight_version"
EPD_SEG_CACHE_REF_KEY = "epd_seg_cache_ref"
EPD_SEG_RELEASED_KEY = "_epd_seg_released"

EPD_MODE_NONE = "none"
EPD_MODE_DECODE_MM_METADATA = "decode_mm_metadata"
EPD_MODE_ZMQ_TO_TOKENIZER = "zmq_to_tokenizer"
EPD_MODE_ZMQ_TO_SCHEDULER = "zmq_to_scheduler"
EPD_MODE_MOONCAKE_PUSH = "mooncake_push"
EPD_MODE_MOONCAKE_PULL = "mooncake_pull"

_CANONICAL_DTYPE_TO_TORCH = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_TORCH_TO_CANONICAL_DTYPE = {v: k for k, v in _CANONICAL_DTYPE_TO_TORCH.items()}


def canonical_embedding_dtype(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, torch.dtype):
        name = _TORCH_TO_CANONICAL_DTYPE.get(dtype)
        if name is None:
            raise ValueError(f"Unsupported EPD embedding dtype: {dtype!r}")
        return name
    if isinstance(dtype, str):
        stripped = dtype.strip()
        if stripped.startswith("torch."):
            stripped = stripped[len("torch.") :]
        if stripped in _CANONICAL_DTYPE_TO_TORCH:
            return stripped
    raise ValueError(f"Unsupported EPD embedding dtype: {dtype!r}")


def parse_canonical_embedding_dtype(name: Any) -> torch.dtype:
    if not isinstance(name, str):
        raise ValueError(
            f"Expected canonical embedding_dtype string, got {type(name).__name__}"
        )
    dtype = _CANONICAL_DTYPE_TO_TORCH.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported canonical embedding_dtype: {name!r}")
    return dtype


def processor_supports_epd_pull_cache(processor_or_cls: Any) -> bool:
    if processor_or_cls is None:
        return False
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

    if isinstance(processor_or_cls, type):
        epd_id = (
            processor_or_cls.epd_image_identity
            if issubclass(processor_or_cls, BaseMultimodalProcessor)
            else next(
                (
                    base.__dict__["epd_image_identity"]
                    for base in processor_or_cls.__mro__
                    if "epd_image_identity" in base.__dict__
                ),
                None,
            )
        )
        build_fn = next(
            (
                base.__dict__["build_epd_image_output"]
                for base in processor_or_cls.__mro__
                if "build_epd_image_output" in base.__dict__
            ),
            None,
        )
        return (
            callable(epd_id)
            and epd_id is not BaseMultimodalProcessor.epd_image_identity
            and callable(build_fn)
        )

    proc_cls = type(processor_or_cls)
    inst_dict = (
        processor_or_cls.__dict__ if hasattr(processor_or_cls, "__dict__") else {}
    )
    cls_epd_id = next(
        (
            base.__dict__["epd_image_identity"]
            for base in proc_cls.__mro__
            if "epd_image_identity" in base.__dict__
        ),
        None,
    )
    if (
        cls_epd_id is BaseMultimodalProcessor.epd_image_identity
        and "epd_image_identity" not in inst_dict
    ):
        return False
    inst_epd_id = inst_dict.get("epd_image_identity", cls_epd_id)
    cls_build_fn = next(
        (
            base.__dict__["build_epd_image_output"]
            for base in proc_cls.__mro__
            if "build_epd_image_output" in base.__dict__
        ),
        None,
    )
    build_fn = inst_dict.get("build_epd_image_output", cls_build_fn)
    return callable(inst_epd_id) and callable(build_fn)


def is_epd_pull_cache_opt_in() -> bool:
    return bool(envs.SGLANG_EPD_PULL_CACHE.get())


def is_encoder_pull_cache_enabled(
    *,
    encoder_only: bool = True,
    encoder_transfer_backend: Optional[str],
    transport_mode: Optional[str] = None,
) -> bool:
    if not encoder_only or encoder_transfer_backend != "mooncake":
        return False
    mode = transport_mode or envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get()
    if mode != "http":
        return False
    return is_epd_pull_cache_opt_in()


def read_explicit_mm_global_cache_master(cfg: Any = None) -> str:
    cli_val = ""
    if cfg is not None:
        raw = (
            cfg.mm_global_cache_mooncake_master
            if hasattr(cfg, "mm_global_cache_mooncake_master")
            else None
        )
        if raw is not None:
            cli_val = str(raw).strip()
    if cli_val:
        return cli_val
    return envs.SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER.get().strip()


def validate_active_pull_cache_encoder_mm_store(
    cfg: Any,
    *,
    enable_mm_global_cache: Optional[bool] = None,
    mm_global_cache_backend: Optional[str] = None,
) -> None:
    mm_enabled = (
        bool(enable_mm_global_cache)
        if enable_mm_global_cache is not None
        else bool(cfg is not None and cfg.enable_mm_global_cache)
    )
    if not mm_enabled:
        raise ValueError(
            "Active Mooncake pull-cache encoder (--encoder-only with "
            "--encoder-transfer-backend mooncake and SGLANG_EPD_PULL_CACHE=1) "
            "requires explicit --enable-mm-global-cache."
        )
    backend = (
        mm_global_cache_backend
        if mm_global_cache_backend is not None
        else (cfg.mm_global_cache_backend if cfg is not None else "mooncake")
    )
    if backend != "mooncake":
        raise ValueError(
            "Active Mooncake pull-cache encoder requires "
            f"--mm-global-cache-backend mooncake; got {backend!r}."
        )
    if not read_explicit_mm_global_cache_master(cfg):
        raise ValueError(
            "Active Mooncake pull-cache encoder (--encoder-only with "
            "--encoder-transfer-backend mooncake and SGLANG_EPD_PULL_CACHE=1) "
            "requires an explicit --mm-global-cache-mooncake-master or "
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER (legacy MOONCAKE_MASTER is "
            "not used, even without a Host DRAM donor)."
        )


def resolve_consumer_epd_effective_mode(
    *,
    language_only: bool,
    encoder_transfer_backend: Optional[str],
    disaggregation_mode: str = "null",
    enable_pd_role_switch: bool = False,
    processor_or_cls: Any = None,
    transport_mode: Optional[str] = None,
    skip_decode_mm_receiver: Optional[bool] = None,
    hf_config_present: bool = True,
) -> str:
    if skip_decode_mm_receiver is None:
        if disaggregation_mode == "decode" and not enable_pd_role_switch:
            from sglang.srt.multimodal.processors.base_processor import (
                should_skip_decode_mm_receiver,
            )

            skip_decode_mm_receiver = should_skip_decode_mm_receiver(processor_or_cls)
        else:
            skip_decode_mm_receiver = False

    if skip_decode_mm_receiver:
        return EPD_MODE_DECODE_MM_METADATA

    if not language_only:
        return EPD_MODE_NONE

    if encoder_transfer_backend == "zmq_to_tokenizer":
        return EPD_MODE_ZMQ_TO_TOKENIZER
    if encoder_transfer_backend == "zmq_to_scheduler":
        return EPD_MODE_ZMQ_TO_SCHEDULER
    if encoder_transfer_backend != "mooncake":
        return EPD_MODE_NONE

    mode = transport_mode or envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get()
    if mode != "http" or not is_epd_pull_cache_opt_in():
        return EPD_MODE_MOONCAKE_PUSH

    if disaggregation_mode == "decode" and not enable_pd_role_switch:
        # Pure static PD decode that kept an mm_receiver (e.g. a processor
        # without decode_mm_metadata support, or adaptive dispatch): pull-cache
        # is never active on static pure decode; preserve legacy push when the
        # processor does not support pull-cache, or keep pull-cache off on decode.
        return EPD_MODE_MOONCAKE_PUSH

    supports_pull = (not hf_config_present and processor_or_cls is None) or (
        processor_supports_epd_pull_cache(processor_or_cls)
    )
    if not supports_pull:
        return EPD_MODE_MOONCAKE_PUSH
    return EPD_MODE_MOONCAKE_PULL


def build_epd_mm_processor(
    server_args: Any,
    hf_config: Any,
    *,
    tokenizer_path: Optional[str] = None,
    transport_mode: str = "default",
    skip_mm_pool: bool = True,
    model_config: Any = None,
):
    """Load HF processor and construct SGLang mm_processor for EPD roles."""
    from sglang.srt.hf_transformers import get_processor
    from sglang.srt.managers.multimodal_processor import (
        get_mm_processor,
        import_processors,
    )
    from sglang.srt.multimodal.token_space_mm_process.registry import (
        register_token_space_models,
    )
    from sglang.srt.runtime_context import get_mm, get_model, get_serving

    import_processors("sglang.srt.multimodal.processors")
    register_token_space_models()
    extra_kwargs = (
        {"tokenizer_backend": get_serving().tokenizer_backend}
        if get_serving().tokenizer_backend is not None
        else {}
    )
    processor = get_processor(
        tokenizer_path or get_serving().tokenizer_path or get_model().model_path,
        tokenizer_mode=get_serving().tokenizer_mode,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_model().revision,
        image_processor_backend=get_mm().image_processor_backend,
        **extra_kwargs,
    )
    mm_kwargs = {"model_config": model_config} if model_config is not None else {}
    return get_mm_processor(
        hf_config,
        server_args,
        processor,
        transport_mode,
        skip_mm_pool=skip_mm_pool,
        **mm_kwargs,
    )


def is_epd_segmented_item(item: Any) -> bool:
    if item is None:
        return False
    msd = item.model_specific_data
    return isinstance(msd, dict) and EPD_SEG_OWNER_KEY in msd
