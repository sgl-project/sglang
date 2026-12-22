import json
import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, TypedDict

import torch

from sglang.srt.hf_transformers import get_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import get_config_dtype_str
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_file_name,
)
from sglang.srt.utils import is_gfx95_supported, is_hip


class BenchmarkConfig(TypedDict):
    BLOCK_SIZE_M: int
    BLOCK_SIZE_N: int
    BLOCK_SIZE_K: int
    GROUP_SIZE_M: int
    num_warps: int
    num_stages: int


def calculate_shard_intermediate_size(
    intermediate_size: int, tp_size: int, ep_size: int = 1, is_gated: bool = True
) -> int:
    """Rows of w1 per shard: gate and up stacked for gated MoE, up only otherwise."""
    assert tp_size % ep_size == 0
    moe_tp_size = tp_size // ep_size
    assert intermediate_size % moe_tp_size == 0
    return (2 if is_gated else 1) * intermediate_size // moe_tp_size


def get_moe_activation(architecture: str, config) -> Tuple[str, bool]:
    """(activation, is_gated) of the routed experts, as the model builds its MoE layer."""
    if architecture == "NemotronHForCausalLM":
        # NemotronH experts are non-gated: up projection then relu2, no gate.
        return config.mlp_hidden_act, False
    return "silu", True


def get_moe_swiglu_limit(architecture: str, config) -> Optional[float]:
    """`swiglu_limit` of the routed experts, as the model builds its MoE layer."""
    if architecture == "DeepseekV4ForCausalLM":
        return 10.0
    if architecture == "HYV4FlashForConditionalGeneration":
        return config.swiglu_limit
    return None


def _tp_refined_triton_moe_block_sizes(
    block_shape: Optional[List[int]],
    quant_method: Optional[str],
    architecture: str,
    intermediate_size: int,
    tp_size: int,
    ep_size: int,
    hidden_size: int,
) -> Optional[Tuple[List[int], List[int]]]:
    """Match `Fp8MoEMethod._tp_weight_block_sizes` on the Triton runner when a
    TP shard splits serialized block-FP8 weights (e.g. Hy4-Flash-FP8 at TP8)."""
    if (
        quant_method != "fp8"
        or block_shape is None
        or block_shape == [1, 32]
        or block_shape[0] <= 0
        or block_shape[1] <= 0
    ):
        return None
    # BailingMoeV3 enables `allow_fp8_blockwise_tail` on CUDA with ep_size=1,
    # keeping the unrefined checkpoint block grid at runtime.
    if architecture == "BailingMoeV3ForCausalLM" and not is_hip() and ep_size == 1:
        return None
    block_n, block_k = block_shape
    moe_tp_size = tp_size // ep_size
    shard = intermediate_size // moe_tp_size
    if shard % block_n == 0 and (moe_tp_size == 1 or shard % block_k == 0):
        return None
    if any(
        size % block
        for size in (intermediate_size, hidden_size)
        for block in (block_n, block_k)
    ):
        return None
    w13_block_n = math.gcd(block_n, shard)
    w2_block_k = math.gcd(block_k, shard)
    if w2_block_k < 32:
        return None
    return [w13_block_n, block_k], [block_n, w2_block_k]


def get_model_config(
    model_name: str,
    tp_size: int,
    ep_size: int = 1,
    disable_shared_experts_fusion: bool = False,
    topk_ids_dir: str = None,
) -> Dict:
    config = get_config(model_name, trust_remote_code=True)
    architecture = config.architectures[0]
    block_shape = None
    quant_cfg = getattr(config, "quantization_config", None)
    quant_method = (
        quant_cfg.get("quant_method")
        if isinstance(quant_cfg, dict)
        else getattr(quant_cfg, "quant_method", None)
    )
    if (
        hasattr(config, "quantization_config")
        and "weight_block_size" in config.quantization_config
    ):
        block_shape = config.quantization_config["weight_block_size"]
        assert len(block_shape) == 2

    if (
        hasattr(config, "quantization_config")
        and "config_groups" in config.quantization_config
    ):
        config_groups = config.quantization_config["config_groups"]
        # Get group_size from the first group's weights config
        first_group = next(iter(config_groups.values()), {})
        weights_config = first_group.get("weights", {})
        group_size = weights_config.get("group_size")
        block_shape = [0, group_size]
        assert len(block_shape) == 2
    # Replace config with text_config for encoder-decoder models after getting block_shape and architecture
    if hasattr(config, "text_config"):
        text_config = config.get_text_config()
        # Some models (e.g. MiniMax-M3) carry text_config as a plain dict; wrap
        # it so downstream attribute access works uniformly.
        if isinstance(text_config, dict):
            config = SimpleNamespace(**text_config)
        else:
            config = text_config

    hidden_size = config.hidden_size
    if architecture == "DbrxForCausalLM":
        E = config.ffn_config.moe_num_experts // ep_size
        topk = config.ffn_config.moe_top_k
        intermediate_size = config.ffn_config.ffn_hidden_size
    elif architecture == "JambaForCausalLM":
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.intermediate_size
    elif architecture in [
        "BeamForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "MellumForCausalLM",
    ]:
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    elif architecture in [
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    ]:
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    elif architecture in [
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "DeepseekOCRForCausalLM",
        "Glm4MoeForCausalLM",
        "Glm4MoeLiteForCausalLM",
        "GlmMoeDsaForCausalLM",
        "Glm5NextForConditionalGeneration",
        "KimiVLForConditionalGeneration",
        "MistralLarge3ForCausalLM",
    ]:
        E = (config.n_routed_experts // ep_size) + (
            0
            if disable_shared_experts_fusion
            or architecture
            not in [
                "DeepseekV3ForCausalLM",
                "DeepseekV32ForCausalLM",
                "Glm4MoeForCausalLM",
                "Glm4MoeLiteForCausalLM",
                "GlmMoeDsaForCausalLM",
                "MistralLarge3ForCausalLM",
            ]
            else 1
        )
        topk = config.num_experts_per_tok + (
            0 if disable_shared_experts_fusion or topk_ids_dir is None else 1
        )
        intermediate_size = config.moe_intermediate_size
    elif architecture == "Llama4ForConditionalGeneration":
        E = config.num_local_experts // ep_size + (
            0 if disable_shared_experts_fusion else 1
        )
        topk = config.num_experts_per_tok + (
            0 if disable_shared_experts_fusion or topk_ids_dir is None else 1
        )
        intermediate_size = config.intermediate_size
    elif architecture in [
        "Grok1ForCausalLM",
        "Grok1ImgGen",
        "Grok1AForCausalLM",
    ]:
        E = config.num_local_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    elif architecture in [
        "BailingMoEForCausalLM",
        "BailingMoeForCausalLM",
        "BailingMoeV2ForCausalLM",
        "BailingMoeV3ForCausalLM",
    ]:
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    elif architecture == "HYV3ForCausalLM":
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.expert_hidden_dim
    elif architecture == "HYV4FlashForConditionalGeneration":
        E = config.n_routed_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
        hidden_size = config.routed_expert_hidden_size or hidden_size
    elif architecture == "NemotronHForCausalLM":
        E = config.n_routed_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
        hidden_size = getattr(config, "moe_latent_size", None) or hidden_size
    elif architecture == "Gemma4ForConditionalGeneration":
        E = config.num_experts // ep_size
        topk = config.top_k_experts
        intermediate_size = config.moe_intermediate_size
    elif architecture == "Lfm2MoeForCausalLM":
        E = config.num_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    elif architecture == "MiniMaxM3SparseForConditionalGeneration":
        # Serving fuses the shared expert into the routed-expert tensor by
        # default (E = num_local_experts + 1), so tune for that shape unless
        # fusion is explicitly disabled.
        E = config.num_local_experts // ep_size + (
            0 if disable_shared_experts_fusion else 1
        )
        topk = config.num_experts_per_tok + (
            0 if disable_shared_experts_fusion or topk_ids_dir is None else 1
        )
        intermediate_size = config.intermediate_size
    elif architecture == "UnlimitedOCRForCausalLM":
        E = config.n_routed_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
    else:
        # Default: Mixtral
        E = config.num_local_experts // ep_size
        topk = config.num_experts_per_tok
        intermediate_size = config.intermediate_size

    activation, is_gated = get_moe_activation(architecture, config)
    swiglu_limit = get_moe_swiglu_limit(architecture, config)
    shard_intermediate_size = calculate_shard_intermediate_size(
        intermediate_size, tp_size, ep_size, is_gated
    )

    # gfx942 (MI300X) remaps MXFP8 [1,32]->[128,128] at load; tune must match.
    # sm100/gfx95 run native [1,32] and must not remap (mirrors fp8.py).
    if (
        architecture == "MiniMaxM3SparseForConditionalGeneration"
        and is_hip()
        and not is_gfx95_supported()
        and block_shape == [1, 32]
    ):
        block_shape = [128, 128]

    w2_block_shape = None
    refined_blocks = _tp_refined_triton_moe_block_sizes(
        block_shape,
        quant_method,
        architecture,
        intermediate_size,
        tp_size,
        ep_size,
        hidden_size,
    )
    if refined_blocks is not None:
        block_shape, w2_block_shape = refined_blocks

    # text_config may not carry torch_dtype; fall back to bf16.
    torch_dtype = getattr(config, "torch_dtype", None) or torch.bfloat16
    num_layers = getattr(config, "num_hidden_layers", 0)
    # Only the DeepSeek family replaces leading MoE layers with dense ones.
    dense_layers = getattr(config, "first_k_dense_replace", 0)

    return {
        "num_experts": E,
        "topk": topk,
        "hidden_size": hidden_size,
        "shard_intermediate_size": shard_intermediate_size,
        "activation": activation,
        "is_gated": is_gated,
        "swiglu_limit": swiglu_limit,
        "dtype": torch_dtype,
        "block_shape": block_shape,
        "w2_block_shape": w2_block_shape,
        "architecture": architecture,
        "num_layers": num_layers,
        "dense_layers": dense_layers,
    }


def get_rocm_configs_compute_bound() -> List[Dict[str, int]]:
    configs: List[BenchmarkConfig] = []
    waves_per_eu_range = 0
    for num_stages in [2]:
        for block_m in [32, 64, 128, 256]:
            for block_k in [32, 64, 128, 256]:
                for block_n in [16, 32, 64, 128, 256]:
                    for num_warps in [1, 2, 4, 8]:
                        for group_size in [1, 4, 8, 16, 32]:
                            configs.append(
                                {
                                    "BLOCK_SIZE_M": block_m,
                                    "BLOCK_SIZE_N": block_n,
                                    "BLOCK_SIZE_K": block_k,
                                    "GROUP_SIZE_M": group_size,
                                    "num_warps": num_warps,
                                    "num_stages": num_stages,
                                    "waves_per_eu": waves_per_eu_range,
                                }
                            )
    return configs


def get_configs_compute_bound() -> List[Dict[str, int]]:
    configs: List[BenchmarkConfig] = []
    if is_hip():
        configs = get_rocm_configs_compute_bound()
    else:
        for num_stages in [2, 3, 4, 5]:
            for block_m in [16, 32, 64, 128, 256]:
                for block_k in [64, 128, 256]:
                    for block_n in [32, 64, 128, 256]:
                        for num_warps in [4, 8]:
                            for group_size in [1, 16, 32, 64]:
                                configs.append(
                                    {
                                        "BLOCK_SIZE_M": block_m,
                                        "BLOCK_SIZE_N": block_n,
                                        "BLOCK_SIZE_K": block_k,
                                        "GROUP_SIZE_M": group_size,
                                        "num_warps": num_warps,
                                        "num_stages": num_stages,
                                    }
                                )
    return configs


def sort_config(config: BenchmarkConfig) -> BenchmarkConfig:
    return {
        "BLOCK_SIZE_M": config["BLOCK_SIZE_M"],
        "BLOCK_SIZE_N": config["BLOCK_SIZE_N"],
        "BLOCK_SIZE_K": config["BLOCK_SIZE_K"],
        "GROUP_SIZE_M": config["GROUP_SIZE_M"],
        "num_warps": config["num_warps"],
        "num_stages": config["num_stages"],
        **(
            {"waves_per_eu": config["waves_per_eu"]} if "waves_per_eu" in config else {}
        ),
        **({"USE_TMA": config["USE_TMA"]} if "USE_TMA" in config else {}),
    }


def save_configs(
    configs: Dict[int, BenchmarkConfig],
    filename: str,
) -> None:
    print(f"Writing best config to {filename}...")
    with open(filename, "w") as f:
        json.dump(configs, f, indent=4)
        f.write("\n")


def get_config_n(
    shard_intermediate_size: int, is_gated: bool, use_int4_w4a16: bool
) -> int:
    """The N that serving looks MoE configs up by: w2.shape[2], the intermediate
    size after the activation (half of w1's rows when gated), counted in stored
    elements, so int4_w4a16 packs two weights per byte and halves it."""
    n = shard_intermediate_size // 2 if is_gated else shard_intermediate_size
    return n // 2 if use_int4_w4a16 else n


def get_config_filename(
    num_experts: int,
    shard_intermediate_size: int,
    hidden_size: int,
    topk: int,
    dtype: torch.dtype,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: List[int],
    is_gated: bool = True,
) -> str:
    dtype_str = get_config_dtype_str(
        dtype,
        use_int8_w8a16=use_int8_w8a16,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int4_w4a16=use_int4_w4a16,
    )

    filename = get_config_file_name(
        num_experts,
        get_config_n(shard_intermediate_size, is_gated, use_int4_w4a16),
        dtype_str,
        block_shape,
        per_channel_quant,
    )

    return filename


def get_default_batch_sizes() -> List[int]:
    return [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        256,
        512,
        1024,
        1536,
        2048,
        3072,
        4096,
    ]
