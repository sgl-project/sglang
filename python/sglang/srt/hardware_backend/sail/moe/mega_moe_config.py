"""SAIL MegaMoE precision, graph, and capacity checks after model resolution."""

from typing import NamedTuple

from sglang.srt.configs.model_config import KIMI_K3_ARCHS
from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    CHANNELWISE_FP8_ARCHS,
    MINIMAX_ARCHS,
)

SAIL_MEGA_MOE_NO_FALLBACK_ARCHS = frozenset(
    {"GlmMoeDsaForCausalLM", *CHANNELWISE_FP8_ARCHS, *KIMI_K3_ARCHS}
)


def channelwise_fp8_routed_experts(model_config) -> bool:
    # Match the loader's resolved method, including CLI overrides. Checkpoint
    # metadata only describes the individual schemes within compressed-tensors.
    method = model_config.quantization
    if method == "mxfp4" or (method == "fp8" and model_config.is_fp4_experts):
        return False
    if method != "compressed-tensors":
        raise ValueError(
            f"PPU MegaMoE cannot pack routed experts with resolved quantization {method!r}."
        )

    from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe_scheme import (
        SailMegaMoEQuantConfig,
    )
    from sglang.srt.model_loader.checkpoint_quantization import (
        resolve_checkpoint_quant_spec,
    )

    spec = resolve_checkpoint_quant_spec(model_config.hf_config)
    if spec is None:
        raise ValueError("PPU MegaMoE needs checkpoint quantization metadata.")
    config = SailMegaMoEQuantConfig.from_config(spec.config)
    return config.channelwise_fp8_routed_experts(model_config)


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
    from sglang.srt.hardware_backend.sail.moe.mega_moe import require_precision_apis
    from sglang.srt.runtime_context import get_platform

    device_sm = get_platform().device_sm
    if device_sm == 80:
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
    fp8 = arch in CHANNELWISE_FP8_ARCHS and channelwise_fp8_routed_experts(model_config)
    if fp8:
        if device_sm != 89:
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
        require_precision_apis(mma_type)
    return False, fp8


class TokenBudget(NamedTuple):
    """Extra eager and prefill bounds for experts without an unpacked fallback."""

    draft_topk: int = 1
    cover_prefill: bool = False


def resolve_token_budget(cfg, model_config) -> TokenBudget | None:
    sm80_int8, channelwise_fp8 = validate_resolved_model(cfg, model_config)
    arch = model_config.hf_config.architectures[0]
    # Native and mixed MXFP4 both replace the ordinary weights during packing.
    if not (
        sm80_int8
        or arch in SAIL_MEGA_MOE_NO_FALLBACK_ARCHS
        or model_config.is_fp4_experts
        or model_config.quantization == "mxfp4"
    ):
        return None

    cover_prefill = channelwise_fp8 or arch in MINIMAX_ARCHS
    if (
        cfg.disaggregation_mode != "prefill"
        and (sm80_int8 or cover_prefill)
        and cfg.max_running_requests is None
    ):
        raise ValueError(
            f"{arch} MegaMoE needs --max-running-requests to bound eager decode / verify rows."
        )
    return TokenBudget(
        draft_topk=(cfg.speculative_eagle_topk or 1)
        if cfg.speculative_algorithm
        else 1,
        cover_prefill=cover_prefill,
    )
