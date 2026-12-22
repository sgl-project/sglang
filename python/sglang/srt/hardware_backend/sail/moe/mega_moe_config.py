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
SM80_INT8_ARCHS = frozenset(
    {
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5NextForConditionalGeneration",
        "Glm5NextForConditionalGenerationNextN",
        *MINIMAX_ARCHS,
    }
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

    if get_platform().device_sm == 80:
        _validate_int8_loading(cfg.load_format, remote_instance)


def _validate_int8_loading(load_format, remote_instance):
    if load_format in ("presharded", "sharded_state"):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support postprocessed sharded checkpoints. "
            "Use the original INT8 checkpoint."
        )
    if remote_instance or load_format == "remote_instance":
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support remote instance loading."
        )


def validate_draft_mega_moe(runner):
    """Check the resolved INT8 draft before its transfer engine or loader runs."""
    from sglang.srt.runtime_context import get_platform

    if get_platform().device_sm != 80:
        return
    from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.configs.model_execution import (
        build_moe_backends,
        model_execution_config,
    )
    from sglang.srt.connector import ConnectorType
    from sglang.srt.utils.common import parse_connector_type

    entry = model_execution_config(runner.model_role)
    backends = (
        entry.moe_backends
        if entry is not None and entry.moe_backends is not None
        else build_moe_backends(runner.model_role)
    )
    if not backends.a2a_backend.is_megamoe():
        return
    model = runner.model_config
    arch = model.hf_config.architectures[0]
    # Both dense heads can inherit expert counts and the target's A2A flag.
    # V4 DSpark, unlike the MiniMax draft, builds its own routed experts.
    if arch in ("Step5MTP", "DSparkMiniMaxDraftModel") or (
        arch not in SM80_INT8_ARCHS
        and not any(
            getattr(model.hf_text_config, key, None)
            for key in (
                "n_routed_experts",
                "num_local_experts",
                "num_experts",
                "dspark_n_routed_experts",
            )
        )
    ):
        return
    cfg = resolving_view(runner.server_args)
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        raise ValueError(
            "PPU draft MegaMoE does not support two-batch or single-batch overlap."
        )
    _validate_int8_loading(
        runner.draft_load_format or cfg.load_format,
        parse_connector_type(model.model_path) == ConnectorType.INSTANCE,
    )
    limits = resolve_token_budget(cfg, model, runner.server_args)
    validate_mega_moe_token_budget(runner.server_args, arch, limits=limits)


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
    arch = model_config.hf_config.architectures[0]
    if device_sm == 80:
        if not (
            (
                getattr(model_config.hf_config, "model_type", None) == "deepseek_v41"
                or arch in SM80_INT8_ARCHS
            )
            and model_config.quantization == "w8a8_int8"
            and not model_config.is_fp4_experts
        ):
            raise ValueError(
                "--moe-a2a-backend megamoe on PPU SM80 requires GLM MoE DSA, GLM5 Next, DeepSeek-V4.1 or MiniMax M3 "
                "with INT8 experts and --quantization w8a8_int8."
            )
        require_precision_apis("int8xint8")
        return True, False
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

    draft_width: int = 1
    sp_width: int = 1
    align_cp: bool = False
    cover_prefill: bool = False

    def sp_prefill_rows(self, cfg, rows: int) -> int:
        """Graph replay can be larger than the configured prefill chunk."""
        graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
        if graph is not None and graph.backend != "disabled" and graph.bs:
            rows = max(rows, max(graph.bs))
        return -(-rows // self.sp_width)


def resolve_token_budget(cfg, model_config, server_args) -> TokenBudget | None:
    arch = model_config.hf_config.architectures[0]
    if arch in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
        from sglang.srt.hardware_backend.sail.moe.mega_moe import require_precision_apis
        from sglang.srt.hardware_backend.sail.moe.step5_config import (
            validate_step5_mega_moe,
        )

        # Step5 chunks a replicated batch into bounded local calls.
        validate_step5_mega_moe(model_config)
        require_precision_apis("mxf4xmxf4")
        return None
    sm80_int8, channelwise_fp8 = validate_resolved_model(cfg, model_config)
    # Native and mixed MXFP4 both replace the ordinary weights during packing.
    if not (
        sm80_int8
        or arch in SAIL_MEGA_MOE_NO_FALLBACK_ARCHS
        or model_config.is_fp4_experts
        or model_config.quantization == "mxfp4"
    ):
        return None

    cover_prefill = sm80_int8 or channelwise_fp8 or arch in MINIMAX_ARCHS
    if (
        sm80_int8
        and cfg.disaggregation_mode != "decode"
        and cfg.pp_size > 1
        and cfg.enable_dynamic_chunking
    ):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support unbounded PP dynamic chunking."
        )
    if (
        cfg.disaggregation_mode != "prefill"
        and cover_prefill
        and cfg.max_running_requests is None
    ):
        raise ValueError(
            f"{arch} MegaMoE needs --max-running-requests to bound eager decode / verify rows."
        )
    draft_width = 1
    if cfg.speculative_algorithm:
        draft_width = cfg.speculative_eagle_topk or 1
        if getattr(cfg, "speculative_adaptive", False):
            from sglang.srt.arg_groups.overrides import max_speculative_num_draft_tokens

            draft_width = max(
                draft_width, max_speculative_num_draft_tokens(server_args) or 1
            )
    # Under DP attention the sparse layer boundary distributes each worker's
    # rows over its attention TP ranks. CP pads and shards separately.
    sp_width = 1
    if cfg.attn_dp_size > 1 and cfg.attn_cp_size == 1:
        sp_width = cfg.tp_size // cfg.attn_dp_size
    return TokenBudget(
        draft_width=draft_width,
        sp_width=sp_width,
        align_cp=getattr(cfg, "cp_strategy", None) == "interleave",
        cover_prefill=cover_prefill,
    )
