import typing

from sglang_simulator.compat import resolved_server_arg
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import DataType, ModelInfo

if typing.TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs


def _resolve_model_config(server_args: "ServerArgs", model_config=None):
    if model_config is not None:
        return model_config

    get_model_config = getattr(server_args, "get_model_config", None)
    if callable(get_model_config):
        return get_model_config()

    return server_args.model_config


def resolve_scheduler_config(
    server_args: "ServerArgs",
    model_config: typing.Optional["ModelConfig"] = None,
    *,
    ais_overrides: dict | None = None,
) -> SchedulerConfig:
    from sglang.version import __version__

    if ais_overrides is not None:
        model_config = _resolve_model_config(server_args, model_config)
        if getattr(model_config, "is_multimodal", False):
            raise ValueError("AISimulate currently estimates text-only batches")

        def get_arg(name, default=None):
            return resolved_server_arg(server_args, name, default)

        quantized = (
            get_arg("quantization")
            or getattr(model_config, "quantization", None)
            or getattr(model_config, "hf_quant_config", None)
            or getattr(
                getattr(model_config, "hf_config", None), "quantization_config", None
            )
            or getattr(
                getattr(model_config, "hf_config", None), "compression_config", None
            )
            or get_arg("modelopt_quant")
            or get_arg("quantize_and_serve", False)
        )
        if quantized:
            fields = (
                "data_type",
                "kv_cache_data_type",
                "moe_quant_mode_override",
                "fmha_quant_mode_override",
                "comm_quant_mode_override",
            )
            missing = [k for k in fields if not ais_overrides.get(k)]
            if missing:
                raise ValueError(
                    f"Declare the quantized deployment's scheduler fields: {missing}. "
                    "For dense models, use bfloat16 for the unused moe_quant_mode_override."
                )
        kv_dtype = get_arg("kv_cache_dtype", "auto")
        if kv_dtype not in {"auto", "bf16", "bfloat16", "half", "float16"}:
            if not ais_overrides.get("kv_cache_data_type") or not ais_overrides.get(
                "fmha_quant_mode_override"
            ):
                raise ValueError(
                    "Quantized KV requires kv_cache_data_type and fmha_quant_mode_override"
                )

    dtype = resolved_server_arg(server_args, "dtype", "auto")
    if dtype == "auto":
        model_config = _resolve_model_config(server_args, model_config)
        dtype = str(model_config.dtype).removeprefix("torch.")
    data_type = DataType.from_torch_dtype(dtype)
    kv_cache_dtype = resolved_server_arg(server_args, "kv_cache_dtype", "auto")
    return SchedulerConfig(
        server_info=server_args,
        data_type=data_type,
        kv_cache_data_type=DataType.from_torch_dtype(kv_cache_dtype) or data_type,
        backend_version=__version__,
    )


def resolve_model_info(model_config: "ModelConfig") -> ModelInfo:
    from sglang.srt.configs.model_config import AttentionArch

    torch_dtype = str(model_config.dtype).removeprefix("torch.")
    if model_config.attention_arch == AttentionArch.MHA:
        return ModelInfo(
            hf_config=model_config.hf_text_config,
            model_path=model_config.model_path,
            attention_arch="MHA",
            context_len=model_config.context_len,
            hidden_size=model_config.hidden_size,
            head_dim=model_config.head_dim,
            num_attention_heads=model_config.num_attention_heads,
            num_hidden_layers=model_config.num_hidden_layers,
            num_key_value_heads=model_config.num_key_value_heads,
            v_head_dim=model_config.v_head_dim,
            vocab_size=model_config.vocab_size,
            # DSv4-style models (e.g. DSv4-Pro) report attention_arch=MHA because
            # sglang routes them through a custom `attention_backend='dsv4'`, not
            # MLA. But they still carry compress_ratios + indexer + SWA fields on
            # ModelConfig, and is_dsv4() needs them to take the right calculator
            # branch. getattr makes this a no-op for true MHA models.
            compression_ratios=getattr(model_config, "compress_ratios", None),
            indexer_head_dim=getattr(model_config, "index_head_dim", None),
            window_size=getattr(model_config, "window_size", None),
            qk_nope_head_dim=getattr(model_config, "qk_nope_head_dim", None),
            qk_rope_head_dim=getattr(model_config, "qk_rope_head_dim", None),
            torch_dtype=torch_dtype,
        )
    elif model_config.attention_arch == AttentionArch.MLA:
        return ModelInfo(
            hf_config=model_config.hf_text_config,
            model_path=model_config.model_path,
            attention_arch="MLA",
            context_len=model_config.context_len,
            hidden_size=model_config.hidden_size,
            head_dim=model_config.head_dim,
            num_attention_heads=model_config.num_attention_heads,
            num_hidden_layers=model_config.num_hidden_layers,
            num_key_value_heads=model_config.num_key_value_heads,
            v_head_dim=model_config.v_head_dim,
            vocab_size=model_config.vocab_size,
            qk_rope_head_dim=model_config.qk_rope_head_dim,
            qk_nope_head_dim=model_config.qk_nope_head_dim,
            kv_lora_rank=model_config.kv_lora_rank,
            compression_ratios=getattr(model_config, "compress_ratios", None),
            indexer_head_dim=getattr(model_config, "index_head_dim", None),
            window_size=getattr(model_config, "window_size", None),
            torch_dtype=torch_dtype,
        )
    else:
        raise ValueError(
            f"The attention type of `{model_config.attention_arch}` is not supported now."
        )
