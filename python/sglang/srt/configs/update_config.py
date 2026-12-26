from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.utils import (
    log_debug_on_rank0,
    round_up,
)

logger = logging.getLogger(__name__)
DEFAULT_MOE_PADDING_SIZE = 32


if TYPE_CHECKING:
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig


def may_get_weight_block_size(model_config, load_config):
    from sglang.srt.model_loader.loader import _get_quantization_config

    quant_config = _get_quantization_config(model_config, load_config)
    if quant_config is None:
        return None

    # Configs such as AutoRound declare weight_block_size=None alongside a real
    # group_size, so test the value rather than the attribute.
    weight_block_size = getattr(quant_config, "weight_block_size", None)
    if weight_block_size is not None:
        return weight_block_size

    group_size = getattr(quant_config, "group_size", None)
    if group_size is not None and group_size > 0:
        return [group_size]

    return None


def get_moe_padding_size(weight_block_size):
    if weight_block_size is not None:
        # See NOTE(HandH1998): To ensure proper alignment of the block-wise quantization scales, the output_size of the weights for both the gate and up layers must be divisible by block_n.
        assert len(weight_block_size) in [
            1,
            2,
        ], "Only len(weight_block_size) in [1, 2] is supported"
        if len(weight_block_size) == 2:
            assert weight_block_size[0] == weight_block_size[1], (
                "Only weight_block_size[0] == weight_block_size[1] is supported"
            )
        return weight_block_size[0]

    return DEFAULT_MOE_PADDING_SIZE


def get_num_heads_padding_size(tp_size, weight_block_size, head_dim=None):
    if head_dim is None:
        pad_size = (
            tp_size * 2
            if tp_size % 2 == 1 and weight_block_size is not None
            else tp_size
        )
        return pad_size
    pad_size = tp_size

    if weight_block_size is not None and head_dim % weight_block_size[0] != 0:
        import math

        pad_size = tp_size * (
            math.lcm(head_dim, weight_block_size[0]) // weight_block_size[0]
        )

    return pad_size


def resolve_head_dim(cfg, num_heads, is_text_config):
    # default getting head_dim by hidden_size and num_heads
    hidden_size = getattr(cfg, "hidden_size", getattr(cfg, "d_model", None))
    head_dim = hidden_size // num_heads if hidden_size else None
    # update head_dim if specified in model config
    if is_text_config:
        if hasattr(cfg.hf_config, "qk_head_dim"):
            head_dim = cfg.hf_config.qk_head_dim
        elif hasattr(cfg.hf_text_config, "head_dim"):
            head_dim = cfg.hf_text_config.head_dim
        elif hasattr(cfg.hf_config, "head_dim"):
            head_dim = cfg.hf_config.head_dim
    else:
        if hasattr(cfg, "head_dim"):
            head_dim = cfg.head_dim

    return head_dim


def adjust_tp_num_heads_if_necessary(model_config, tp_size, is_post_update):
    # is_post_update: whether to update an existing config
    from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

    # Linear attn check logic
    if hasattr(model_config, "linear_num_key_heads") and hasattr(
        model_config, "linear_num_value_heads"
    ):
        if (
            model_config.linear_num_key_heads % tp_size != 0
            or model_config.linear_num_value_heads % tp_size != 0
        ):
            pad_size = tp_size
            linear_num_key_heads_cpu = pad_vocab_size(
                model_config.linear_num_key_heads, pad_size
            )
            linear_num_value_heads_cpu = (
                linear_num_key_heads_cpu
                * model_config.linear_num_value_heads
                // model_config.linear_num_key_heads
            )
            if is_post_update:
                update_config(
                    model_config, "linear_num_key_heads_cpu", linear_num_key_heads_cpu
                )
                update_config(
                    model_config,
                    "linear_num_value_heads_cpu",
                    linear_num_value_heads_cpu,
                )
            else:
                update_config(
                    model_config, "linear_num_key_heads", linear_num_key_heads_cpu
                )
                update_config(
                    model_config, "linear_num_value_heads", linear_num_value_heads_cpu
                )

        else:
            if is_post_update:
                update_config(
                    model_config,
                    "linear_num_key_heads_cpu",
                    model_config.linear_num_key_heads,
                )
                update_config(
                    model_config,
                    "linear_num_value_heads_cpu",
                    model_config.linear_num_value_heads,
                )


def adjust_swa_num_heads_if_necessary(model_config, tp_size, weight_block_size):
    # Sliding-window layers carry their own head counts, so the padded
    # full-attention num_attention_heads does not describe them
    from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

    text_config = model_config.hf_text_config
    if not hasattr(text_config, "swa_num_key_value_heads"):
        return

    swa_num_key_value_heads = text_config.swa_num_key_value_heads
    swa_num_attention_heads = getattr(
        text_config, "swa_num_attention_heads", model_config.num_attention_heads
    )
    # ModelConfig always materializes swa_head_dim, defaulting it to head_dim.
    swa_pad_size = get_num_heads_padding_size(
        tp_size, weight_block_size, text_config.swa_head_dim
    )
    padded_num_key_value_heads = pad_vocab_size(swa_num_key_value_heads, swa_pad_size)
    padded_num_attention_heads = padded_num_key_value_heads * (
        swa_num_attention_heads // swa_num_key_value_heads
    )

    update_config(text_config, "swa_num_key_value_heads", padded_num_key_value_heads)
    update_config(text_config, "swa_num_attention_heads", padded_num_attention_heads)


def adjust_vision_config_for_cpu_tp(
    vision, *, attn_tp_size, mlp_tp_size, use_dummy_heads=False
):
    heads = vision.num_attention_heads
    padded_heads = round_up(heads, attn_tp_size)
    if padded_heads != heads:
        # Encoders deriving head_dim from hidden_size must keep the original count.
        if use_dummy_heads:
            update_config(vision, "num_dummy_heads", padded_heads - heads)
        else:
            update_config(vision, "num_attention_heads", padded_heads)
            update_config(vision, "num_key_value_heads", padded_heads)

    width = getattr(vision, "intermediate_size", None)
    if width and width % mlp_tp_size:
        update_intermediate_size(
            vision, "intermediate_size", mlp_tp_size * DEFAULT_MOE_PADDING_SIZE
        )


def update_intermediate_size(model_config, attr_name, intermediate_padding_size):
    attr_value = intermediate_padding_size
    if hasattr(getattr(model_config, "hf_text_config", None), attr_name):
        attr_value = getattr(model_config.hf_text_config, attr_name)
    elif hasattr(model_config, "hf_config") and hasattr(
        model_config.hf_config, attr_name
    ):
        attr_value = getattr(model_config.hf_config, attr_name)
    elif hasattr(model_config, attr_name):
        attr_value = getattr(model_config, attr_name)

    if attr_value is not None and attr_value % intermediate_padding_size != 0:
        from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

        origin_value = attr_value
        origin_name = "original_" + attr_name
        attr_value = pad_vocab_size(attr_value, intermediate_padding_size)
        if hasattr(model_config, "hf_config"):
            update_config(model_config.hf_config, attr_name, attr_value)
            update_config(model_config.hf_config, origin_name, origin_value)
            if hasattr(model_config, "hf_text_config"):
                update_config(model_config.hf_text_config, attr_name, attr_value)
                update_config(model_config.hf_text_config, origin_name, origin_value)
            if hasattr(model_config.hf_config, "text_config"):
                update_config(model_config.hf_config.text_config, attr_name, attr_value)
                update_config(
                    model_config.hf_config.text_config, origin_name, origin_value
                )
        else:
            update_config(model_config, attr_name, attr_value)
            update_config(model_config, origin_name, origin_value)

    return model_config


def update_config(model_config, attr_name, new_value):
    # Transformers can reject global reads of per-layer attributes, even in hasattr.
    log_debug_on_rank0(
        logger, f"Setting {type(model_config).__name__}.{attr_name} to {new_value}"
    )
    setattr(model_config, attr_name, new_value)


def adjust_config_with_unaligned_cpu_tp(
    model_config: ModelConfig, load_config: LoadConfig, tp_size: int
) -> ModelConfig:
    # Support the case where the num_attention_heads is not divisible by the TP size.
    weight_block_size = may_get_weight_block_size(model_config, load_config)

    for config in [model_config.hf_config, model_config.hf_text_config]:
        update_config(
            config,
            "original_num_attention_heads",
            model_config.num_attention_heads,
        )
        update_config(
            config,
            "original_total_num_kv_heads",
            model_config.get_total_num_kv_heads(),
        )

    if (
        model_config.num_attention_heads % tp_size != 0
        or model_config.get_total_num_kv_heads() % tp_size != 0
    ):
        if hasattr(model_config.hf_config, "qk_nope_head_dim") and hasattr(
            model_config.hf_config, "qk_rope_head_dim"
        ):
            update_config(
                model_config.hf_config,
                "qk_head_dim",
                model_config.hf_config.qk_nope_head_dim
                + model_config.hf_config.qk_rope_head_dim,
            )

        # gate is on full-attention counts; Gemma 4 has 2 full-attention KV
        # heads, so only TP 1 and 2 clear it and both align the 8 sliding heads
        adjust_swa_num_heads_if_necessary(model_config, tp_size, weight_block_size)

        query_heads_per_kv = (
            model_config.num_attention_heads // model_config.get_total_num_kv_heads()
        )
        total_kv_heads = model_config.get_total_num_kv_heads()
        from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

        head_dim = resolve_head_dim(
            model_config, model_config.num_attention_heads, True
        )

        pad_size = get_num_heads_padding_size(tp_size, weight_block_size, head_dim)
        num_key_value_heads = pad_vocab_size(total_kv_heads, pad_size)

        num_attention_heads = num_key_value_heads * query_heads_per_kv
        for config in [
            model_config,
            model_config.hf_config,
            model_config.hf_text_config,
        ]:
            update_config(config, "num_key_value_heads", num_key_value_heads)
            update_config(config, "num_attention_heads", num_attention_heads)

    adjust_tp_num_heads_if_necessary(model_config.hf_config, tp_size, True)
    if hasattr(model_config.hf_config, "text_config"):
        adjust_tp_num_heads_if_necessary(
            model_config.hf_config.text_config, tp_size, True
        )

    # Mamba2 state and projections must shard the same whole groups.
    text = model_config.hf_text_config
    groups = getattr(text, "mamba_n_groups", None)
    if groups and groups > 1 and groups % tp_size and hasattr(text, "mamba_num_heads"):
        assert text.mamba_num_heads % groups == 0
        padded_groups = round_up(groups, tp_size)
        update_config(
            text, "mamba_num_heads", text.mamba_num_heads // groups * padded_groups
        )
        update_config(text, "mamba_n_groups", padded_groups)
        if getattr(text, "n_groups", None) == groups:
            update_config(text, "n_groups", padded_groups)

    intermediate_padding_size = tp_size * get_moe_padding_size(weight_block_size)
    if model_config.quantization == "mxfp4":
        # For mxfp4 quantization, 2 mxfp4 values are packed to 1 uint8,
        # so we need to double the intermediate padding size to ensure
        # the padded intermediate size is divisible by 2 for proper packing.
        intermediate_padding_size *= 2
    for moe_intermediate_attr in [
        "moe_intermediate_size",
        "intermediate_size",
        "intermediate_size_mlp",
        "shared_expert_intermediate_size",
        "moe_shared_expert_intermediate_size",
    ]:
        model_config = update_intermediate_size(
            model_config, moe_intermediate_attr, intermediate_padding_size
        )

    if hasattr(model_config.hf_config, "auto_map") and isinstance(
        model_config.hf_config.auto_map, dict
    ):
        auto_config_val = model_config.hf_config.auto_map.get("AutoConfig")
        if auto_config_val is not None and "MiMoV2Config" in auto_config_val:
            vision_config = getattr(model_config.hf_config, "vision_config", None)
            if isinstance(vision_config, dict):
                from sglang.srt.models.mimo_vl import MiMoVLVisionConfig

                vision_config = dict(vision_config)
                vision_config.setdefault(
                    "model_type",
                    getattr(model_config.hf_config, "vision_model_type", "mimovl"),
                )
                model_config.hf_config.vision_config = MiMoVLVisionConfig.from_dict(
                    vision_config
                )
    if model_config.hf_config.model_type == "muse_glimmer":
        projector_hidden_size = model_config.hf_config.projector_hidden_size
        padded_projector_hidden_size = projector_hidden_size
        if projector_hidden_size % tp_size != 0:
            padded_projector_hidden_size = round_up(projector_hidden_size, tp_size * 32)
        update_config(
            model_config.hf_config,
            "padded_projector_hidden_size",
            padded_projector_hidden_size,
        )

    multimodal_config = [
        [
            model_config.hf_config,
            "vision_config",
            "siglip_vision_model",
            "num_attention_heads",
        ],
        [model_config.hf_config, "vision_config", "qwen2_5_vl", "num_heads"],
        [model_config.hf_config, "vision_config", "qwen3_vl_moe", "num_heads"],
        [model_config.hf_config, "vision_config", "qwen3_vl", "num_heads"],
        [model_config.hf_config, "vision_config", "qwen3_5_moe", "num_heads"],
        [model_config.hf_config, "vision_config", "qwen3_5", "num_heads"],
        [model_config.hf_config, "vision_config", "qwen4_exp", "num_heads"],
        [model_config.hf_config, "vision_config", "mllama", "attention_heads"],
        [model_config.hf_config, "vision_config", "mimovl", "num_heads"],
        [
            model_config.hf_config,
            "vision_config",
            "muse_glimmer_vision",
            "num_attention_heads",
        ],
        [
            model_config.hf_config,
            "vision_config",
            "llama4_vision_model",
            "num_attention_heads",
        ],
        [model_config.hf_config, "vision_config", "pixtral", "num_attention_heads"],
    ]
    if hasattr(model_config.hf_config, "thinker_config"):
        multimodal_config.append(
            [
                model_config.hf_config.thinker_config,
                "vision_config",
                "qwen3_omni_moe_vision_encoder",
                "num_heads",
            ]
        )
        multimodal_config.append(
            [
                model_config.hf_config.thinker_config,
                "audio_config",
                "qwen3_omni_moe_audio_encoder",
                "encoder_attention_heads",
            ]
        )

    for m_config, config_name, model_type, num_head_str in multimodal_config:
        if (
            hasattr(m_config, config_name)
            and getattr(m_config, config_name) is not None
            and (
                m_config.model_type == model_type
                # Not every sub-config declares model_type.
                or getattr(getattr(m_config, config_name), "model_type", None)
                == model_type
            )
        ):
            num_heads = getattr(getattr(m_config, config_name), num_head_str)

            update_config(
                getattr(m_config, config_name), "original_" + num_head_str, num_heads
            )
            if num_heads % tp_size != 0:
                from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

                multimodal_head_dim = resolve_head_dim(
                    getattr(m_config, config_name), num_heads, False
                )
                pad_size = get_num_heads_padding_size(
                    tp_size, weight_block_size, multimodal_head_dim
                )
                new_num_heads = pad_vocab_size(num_heads, pad_size)
                update_config(
                    getattr(m_config, config_name), num_head_str, new_num_heads
                )
            setattr(
                m_config,
                config_name,
                update_intermediate_size(
                    getattr(m_config, config_name),
                    "intermediate_size",
                    intermediate_padding_size,
                ),
            )

            # Pad projector_input_dim for Llama4 vision if needed
            if model_type == "llama4_vision_model":
                proj_inp_dim = getattr(m_config, config_name).projector_input_dim
                if proj_inp_dim % tp_size != 0:
                    from sglang.srt.layers.vocab_parallel_embedding import (
                        pad_vocab_size,
                    )

                    update_config(
                        getattr(m_config, config_name),
                        "projector_input_dim",
                        pad_vocab_size(proj_inp_dim, tp_size),
                    )

    vision = getattr(model_config.hf_config, "vision_config", None)
    heads = getattr(vision, "num_attention_heads", None)
    if (
        heads
        and getattr(vision, "num_key_value_heads", None) == heads
        and getattr(vision, "head_dim", None)
    ):
        adjust_vision_config_for_cpu_tp(
            vision, attn_tp_size=tp_size, mlp_tp_size=tp_size
        )

    if model_config.hf_config.model_type == "glm_ocr":
        vision_config = model_config.hf_config.vision_config
        model_config.hf_config.vision_config = update_intermediate_size(
            vision_config,
            "intermediate_size",
            intermediate_padding_size,
        )

    return model_config
