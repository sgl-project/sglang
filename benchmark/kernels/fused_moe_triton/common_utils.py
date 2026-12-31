import json
import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict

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
        "dtype": torch_dtype,
        "block_shape": block_shape,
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


def get_key_served_interval(key: int, all_keys: Sequence[int]) -> Tuple[int, int]:
    """Return inclusive ``(low, high)`` batch sizes served by ``key`` at runtime.

    Mirrors ``try_get_optimal_moe_config``'s nearest-key lookup:
    ``min(sorted_keys, key=lambda x: abs(x - M))``, where exact midpoints tie-break
    to the smaller key.
    """
    sorted_keys = sorted(set(int(k) for k in all_keys))
    if key not in sorted_keys:
        raise ValueError(f"key {key} not found in all_keys={sorted_keys}")
    idx = sorted_keys.index(key)
    low = 1 if idx == 0 else ((sorted_keys[idx - 1] + key) // 2) + 1
    high = key if idx == len(sorted_keys) - 1 else (key + sorted_keys[idx + 1]) // 2
    return low, high


def get_interval_validation_points(key: int, all_keys: Sequence[int]) -> List[int]:
    """Return probe batch sizes covering ``key`` and its served interval bounds.

    Always places ``key`` first, followed by distinct upper and lower endpoints of
    ``get_key_served_interval(key, all_keys)``.
    """
    low, high = get_key_served_interval(key, all_keys)
    points = [int(key)]
    for m in (high, low):
        if m not in points:
            points.append(m)
    return points


def select_best_config_over_interval(
    candidates: Sequence[Tuple[BenchmarkConfig, Dict[int, float]]],
    *,
    key: int,
    objective: str = "minimax",
) -> Tuple[BenchmarkConfig, Dict[str, Any]]:
    """Pick the best config across all batch sizes served by ``key``.

    Each candidate is ``(config, {batch_size: latency_us})``. Slowdowns are
    normalized per batch size against the fastest candidate at that batch size so
    larger batch sizes do not dominate purely by absolute latency.

    Objectives:
      - ``"minimax"``: minimize the worst-case relative slowdown across probe
        batch sizes, tie-breaking by geometric-mean slowdown then key latency.
      - ``"geomean"``: minimize the geometric-mean relative slowdown across probe
        batch sizes, tie-breaking by worst-case slowdown then key latency.
    """
    if objective not in ("minimax", "geomean"):
        raise ValueError(
            f"Unsupported interval objective {objective!r}; expected 'minimax' or 'geomean'"
        )
    if not candidates:
        raise ValueError("candidates must be non-empty")

    # Determine common probe batch sizes from the first valid candidate that includes `key`.
    probe_points: Optional[List[int]] = None
    for _, times in candidates:
        if key in times and all(math.isfinite(v) and v > 0 for v in times.values()):
            probe_points = sorted(times.keys())
            break
    if not probe_points:
        raise ValueError(f"No valid candidate timings found for key={key}")

    valid = [
        (cfg, times)
        for cfg, times in candidates
        if all(
            m in times and math.isfinite(times[m]) and times[m] > 0
            for m in probe_points
        )
    ]
    if not valid:
        raise ValueError(
            f"No candidate has finite positive timings across probe points {probe_points}"
        )

    best_per_m = {m: min(times[m] for _, times in valid) for m in probe_points}

    def _metrics(times: Dict[int, float]) -> Tuple[float, float, Dict[int, float]]:
        ratios = {m: times[m] / best_per_m[m] for m in probe_points}
        max_ratio = max(ratios.values())
        geomean_ratio = math.exp(
            sum(math.log(r) for r in ratios.values()) / len(probe_points)
        )
        return max_ratio, geomean_ratio, ratios

    key_only_cfg, key_only_times = min(valid, key=lambda item: item[1][key])
    _, _, key_only_ratios = _metrics(key_only_times)

    def _score(item: Tuple[BenchmarkConfig, Dict[int, float]]):
        _, times = item
        max_r, geo_r, _ = _metrics(times)
        if objective == "minimax":
            return (max_r, geo_r, times[key])
        return (geo_r, max_r, times[key])

    winner_cfg, winner_times = min(valid, key=_score)
    winner_max_r, winner_geo_r, winner_ratios = _metrics(winner_times)

    summary = {
        "key": key,
        "probe_points": probe_points,
        "objective": objective,
        "changed": sort_config(winner_cfg) != sort_config(key_only_cfg),
        "key_only_config": key_only_cfg,
        "winner_config": winner_cfg,
        "key_only_times_us": dict(key_only_times),
        "winner_times_us": dict(winner_times),
        "key_only_ratios": key_only_ratios,
        "winner_ratios": winner_ratios,
        "winner_max_ratio": winner_max_r,
        "winner_geomean_ratio": winner_geo_r,
    }
    return winner_cfg, summary


def validate_interval_candidates(
    ranked_candidates: Sequence[Tuple[BenchmarkConfig, Dict[int, float]]],
    *,
    probe_points: Sequence[int],
    benchmark_fn: Callable[[BenchmarkConfig, int], float],
    top_k: int,
    extra_candidates: Sequence[Tuple[BenchmarkConfig, Dict[int, float]]] = (),
    catch_exceptions: Tuple[type, ...] = (RuntimeError,),
) -> Tuple[List[Tuple[BenchmarkConfig, Dict[int, float]]], int, bool]:
    """Validate ranked candidates across ``probe_points`` with overflow retry.

    First validates the top ``top_k`` deduplicated ``ranked_candidates`` plus any
    unseen ``extra_candidates`` (such as an existing checked-in config). If every
    initial finalist fails at an interval boundary, retries the remaining ranked
    candidates in order until up to ``top_k`` valid candidates are collected (or
    all candidates are exhausted).

    Returns ``(validated, num_tried, retried)``.
    """
    seen_keys = set()
    initial_batch: List[Tuple[BenchmarkConfig, Dict[int, float]]] = []
    overflow_batch: List[Tuple[BenchmarkConfig, Dict[int, float]]] = []

    for cfg, seed_times in ranked_candidates:
        sig = tuple(sorted(sort_config(cfg).items()))
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        entry = (cfg, dict(seed_times))
        if len(initial_batch) < top_k:
            initial_batch.append(entry)
        else:
            overflow_batch.append(entry)

    for cfg, seed_times in extra_candidates:
        sig = tuple(sorted(sort_config(cfg).items()))
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        initial_batch.append((cfg, dict(seed_times)))

    def _validate_one(
        cfg: BenchmarkConfig, times: Dict[int, float]
    ) -> Optional[Dict[int, float]]:
        for m in probe_points:
            if m in times:
                continue
            try:
                times[m] = benchmark_fn(cfg, m)
            except catch_exceptions:
                return None
        return times

    validated: List[Tuple[BenchmarkConfig, Dict[int, float]]] = []
    num_tried = 0
    for cfg, times in initial_batch:
        num_tried += 1
        res = _validate_one(cfg, times)
        if res is not None:
            validated.append((cfg, res))

    retried = False
    if not validated and overflow_batch:
        retried = True
        for cfg, times in overflow_batch:
            num_tried += 1
            res = _validate_one(cfg, times)
            if res is not None:
                validated.append((cfg, res))
                if len(validated) >= top_k:
                    break

    return validated, num_tried, retried
