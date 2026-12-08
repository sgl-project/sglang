"""SAIL MegaMoE precision, graph, and capacity checks after model resolution."""

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    CHANNELWISE_FP8_ARCHS,
    MINIMAX_ARCHS,
)
from sglang.srt.utils.common import ceil_align, parse_connector_type

SAIL_MEGA_MOE_NO_FALLBACK_ARCHS = frozenset(
    {"GlmMoeDsaForCausalLM", "Glm5NextForConditionalGeneration"}
)


def channelwise_fp8_routed_experts(hf_quant_config: dict) -> bool:
    if hf_quant_config.get("quant_method") != "compressed-tensors":
        return False
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    quant_config = CompressedTensorsConfig.from_config(hf_quant_config)
    quant_config._add_fused_moe_to_target_scheme_map()
    projection = object.__new__(FusedMoE)
    for prefix in (
        "model.layers.0.mlp.experts.0.",
        "model.language_model.layers.0.mlp.experts.0.",
    ):
        try:
            schemes = [
                quant_config.get_scheme_dict(projection, prefix + name)
                for name in ("gate_proj", "up_proj", "down_proj")
            ]
        except ValueError:
            continue
        if any(scheme is None for scheme in schemes) or any(
            scheme != schemes[0] for scheme in schemes[1:]
        ):
            continue
        weights = schemes[0].get("weights")
        activations = schemes[0].get("input_activations")
        if (
            weights is not None
            and weights.strategy == "channel"
            and weights.type == "float"
            and weights.num_bits == 8
            and activations is not None
            and activations.strategy == "token"
            and activations.type == "float"
            and activations.num_bits == 8
            and activations.dynamic is True
        ):
            return True
    return False


def validate_remote_loading(cfg, remote_instance):
    from sglang.srt.runtime_context import get_platform

    if get_platform().device_sm == 80 and (
        remote_instance or cfg.load_format == "remote_instance"
    ):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support remote instance loading."
        )


def validate_eager(cfg):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    graph = cfg.cuda_graph_config
    if (
        graph is None
        or graph.prefill.backend != Backend.DISABLED
        or graph.decode.backend != Backend.DISABLED
    ):
        raise ValueError(
            "PPU channelwise FP8 MegaMoE requires eager execution; use --disable-cuda-graph."
        )


def validate_resolved_model(cfg, model_config) -> tuple[bool, bool]:
    from sglang.srt.hardware_backend.sail.moe.mega_moe import (
        _require_ppu_mega_moe_deep_gemm_apis,
        require_precision_apis,
    )
    from sglang.srt.runtime_context import get_platform

    sm80_int8 = get_platform().device_sm == 80
    if sm80_int8:
        if not (
            model_config.hf_config.model_type == "deepseek_v41"
            and model_config.quantization == "w8a8_int8"
            and not model_config.is_fp4_experts
        ):
            raise ValueError(
                "--moe-a2a-backend megamoe on PPU SM80 requires DeepSeek-V4.1 "
                "with INT8 experts and --quantization w8a8_int8."
            )
        require_precision_apis("int8xint8")
        return True, False
    arch = model_config.hf_config.architectures[0]
    fp8 = arch in CHANNELWISE_FP8_ARCHS and channelwise_fp8_routed_experts(
        model_config.hf_quant_config
    )
    if fp8:
        if get_platform().device_sm != 89:
            raise ValueError("PPU FP8 MegaMoE requires SM89.")
        validate_eager(cfg)
        require_precision_apis("fp8xfp8")
    else:
        from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
            mega_moe_precision,
            validate_mega_moe_eplb,
        )

        mma_type = mega_moe_precision()
        if mma_type == "fp8xmxfp4":
            validate_mega_moe_eplb(mma_type, cfg.enable_eplb)
        _require_ppu_mega_moe_deep_gemm_apis()
    return False, fp8


def budget_policy(
    model_label, *, require_eager_decode_bound=False, channelwise_fp8=False
):
    minimax = model_label in MINIMAX_ARCHS
    return (
        require_eager_decode_bound or channelwise_fp8 or minimax,
        channelwise_fp8 or minimax,
    )


def validate_mega_moe_token_budget_for_model(server_args, cfg) -> None:
    from sglang.srt.arg_groups.mega_moe_hook import mega_moe_needs_token_budget

    remote_instance = parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE
    validate_remote_loading(cfg, remote_instance)
    if remote_instance:
        return
    model_config = model_config_of(server_args)
    model_arch = model_config.hf_config.architectures[0]
    sm80_int8, channelwise_fp8 = validate_resolved_model(cfg, model_config)
    sail_budget, _ = budget_policy(
        model_arch,
        require_eager_decode_bound=sm80_int8,
        channelwise_fp8=channelwise_fp8,
    )
    if (
        sail_budget
        or model_arch in SAIL_MEGA_MOE_NO_FALLBACK_ARCHS
        or mega_moe_needs_token_budget(
            model_arch, model_config.hf_quant_config, cfg.quantization
        )
    ):
        validate_mega_moe_token_budget(
            cfg,
            model_arch,
            require_eager_decode_bound=sm80_int8,
            ppu_channelwise_fp8=channelwise_fp8,
        )


def validate_mega_moe_token_budget(
    cfg,
    model_label: str,
    *,
    require_eager_decode_bound: bool = False,
    ppu_channelwise_fp8: bool = False,
) -> None:
    from sglang.srt.arg_groups.mega_moe_hook import (
        mega_moe_decode_tokens_per_rank,
        validate_mega_moe_prefill_token_budget,
    )

    if cfg.moe_a2a_backend != "megamoe":
        return
    strict_eager, eager_and_graph_budget = budget_policy(
        model_label,
        require_eager_decode_bound=require_eager_decode_bound,
        channelwise_fp8=ppu_channelwise_fp8,
    )

    max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    if cfg.disaggregation_mode != "prefill":
        decode_tokens = mega_moe_decode_tokens_per_rank(cfg)
        if strict_eager and cfg.max_running_requests is None:
            raise ValueError(
                f"{model_label} MegaMoE needs --max-running-requests to bound eager decode / verify rows."
            )
        if (
            strict_eager or model_label == "KimiK31ForConditionalGeneration"
        ) and cfg.max_running_requests is not None:
            # Kimi repacks its experts at load and has no oversized eager fallback.
            eager_requests = ceil_align(
                max(1, cfg.max_running_requests // cfg.attn_dp_size)
                if strict_eager
                else cfg.max_running_requests // cfg.attn_dp_size,
                cfg.tp_size // cfg.attn_dp_size,
            )
            tokens_per_request = (
                (cfg.speculative_num_draft_tokens or 1)
                if cfg.speculative_algorithm
                else 1
            )
            if strict_eager and cfg.speculative_algorithm:
                tokens_per_request = max(
                    tokens_per_request, cfg.speculative_eagle_topk or 1
                )
            decode_tokens = max(decode_tokens, eager_requests * tokens_per_request)
        if max_tokens_per_rank < decode_tokens:
            raise ValueError(
                f"{model_label} with MegaMoE requires "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to cover the "
                "largest decode / verify forward on one rank. Current values: "
                f"largest decode graph bucket x tokens per request = {decode_tokens}, "
                f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
                f"{max_tokens_per_rank}. Raise the env var to at least "
                f"{decode_tokens} or lower --cuda-graph-max-bs / "
                "--max-running-requests / --speculative-num-draft-tokens."
            )
    validate_mega_moe_prefill_token_budget(
        cfg,
        model_label,
        max_tokens_per_rank,
        include_prefill_max_tokens=eager_and_graph_budget,
    )
