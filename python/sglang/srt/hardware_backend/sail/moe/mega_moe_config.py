"""SAIL MegaMoE precision, graph, and capacity checks after model resolution."""

from sglang.srt.arg_groups import mega_moe_hook as hook
from sglang.srt.configs.model_config import KIMI_K3_ARCHS
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    CHANNELWISE_FP8_ARCHS,
    GLM5_NEXTN_ARCH,
    MINIMAX_ARCHS,
)
from sglang.srt.utils.common import ceil_align, parse_connector_type

SAIL_MEGA_MOE_NO_FALLBACK_ARCHS = frozenset(
    {"GlmMoeDsaForCausalLM", *CHANNELWISE_FP8_ARCHS, *KIMI_K3_ARCHS}
)
SM80_INT8_ARCHS = frozenset(
    {
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5NextForConditionalGeneration",
        GLM5_NEXTN_ARCH,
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


def _bf16_nextn(model) -> bool:
    # Mirror the NextN decoder's explicit BF16 override both at admission and
    # when identifying the packed layout for a single-rank draft.
    if model.hf_config.architectures[0] != GLM5_NEXTN_ARCH:
        return False
    text = model.hf_text_config
    quant = getattr(text, "quantization_config", None) or {}
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    return isinstance(quant, dict) and f"model.layers.{text.num_hidden_layers}.*" in (
        quant.get("ignore") or ()
    )


def presharded_layout(model_config) -> str:
    """The pre-pack parameter signature does not encode the DeepGEMM layout."""
    from sglang.srt.hardware_backend.sail.quantization.mxfp4 import mega_moe_precision

    if _bf16_nextn(model_config):
        return "bf16"
    arch = model_config.hf_config.architectures[0]
    if arch in CHANNELWISE_FP8_ARCHS and channelwise_fp8_routed_experts(model_config):
        return "fp8xfp8"
    return mega_moe_precision()


def validate_config(server_args, draft_runner=None):
    """Use the resolved role's backend and checkpoint before any weight transfer."""
    if draft_runner is not None:
        return validate_draft_mega_moe(draft_runner)
    cfg = hook.resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe" or cfg.encoder_only:
        return
    _validate_loading(cfg.load_format, cfg.model_path)
    model = hook.model_config_of(server_args)
    validate_lora(cfg, model.hf_config)
    resolve_token_budget(cfg, model, server_args)


def validate_lora(cfg, hf_config):
    if not (cfg.enable_lora or (cfg.enable_lora is None and cfg.lora_paths)):
        return
    from sglang.srt.arg_groups.lora_hook import resolve_lora_targets

    # Match the manager's expert wrapper. The declared pool also covers
    # adapters hot-loaded later. Otherwise use the union of preloaded targets.
    targets = resolve_lora_targets(cfg, hf_config)
    if targets & {"all", "experts"} or {"gate_up_proj", "down_proj"} <= targets:
        raise ValueError("Packed PPU MegaMoE does not support routed-expert LoRA.")


def _validate_loading(load_format, model_path):
    from sglang.srt.runtime_context import get_platform

    # Remote receivers copy named parameters without running the expert packer.
    if (
        load_format == "remote_instance"
        or parse_connector_type(model_path) == ConnectorType.INSTANCE
    ):
        raise ValueError("PPU MegaMoE does not support remote instance loading.")
    if get_platform().device_sm == 80 and load_format in (
        "presharded",
        "sharded_state",
    ):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support postprocessed sharded checkpoints. "
            "Use the original INT8 checkpoint."
        )


def validate_draft_mega_moe(runner):
    """Check a routed draft using its own backend and load format."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.configs.model_execution import (
        build_moe_backends,
        model_execution_config,
    )
    from sglang.srt.runtime_context import get_parallel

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
    # A draft-only MegaMoE backend need not inherit the target's EP=TP override.
    if get_parallel().moe_tp_size != 1:
        raise ValueError("PPU draft MegaMoE requires unsharded expert matrices.")
    load_format = runner.draft_load_format or cfg.load_format
    _validate_loading(load_format, model.model_path)
    if _bf16_nextn(model):
        if get_parallel().moe_ep_size > 1:
            raise ValueError(
                "PPU MegaMoE cannot distribute an unquantized GLM5 NextN layer."
            )
        return
    resolve_token_budget(cfg, model, runner.server_args, load_format=load_format)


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


def resolve_token_budget(cfg, model_config, server_args, *, load_format=None) -> None:
    arch = model_config.hf_config.architectures[0]
    if arch in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
        from sglang.srt.hardware_backend.sail.moe.mega_moe import require_precision_apis
        from sglang.srt.hardware_backend.sail.moe.step5_config import (
            validate_step5_mega_moe,
        )

        # Step5 chunks a replicated batch into bounded local calls.
        validate_step5_mega_moe(model_config)
        require_precision_apis("mxf4xmxf4")
        return
    sm80_int8, channelwise_fp8 = validate_resolved_model(cfg, model_config)
    if not (sm80_int8 or channelwise_fp8) and (load_format or cfg.load_format) in (
        "presharded",
        "sharded_state",
    ):
        from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
            mega_moe_precision,
        )

        if mega_moe_precision() == "fp8xmxfp4":
            raise ValueError(
                "PPU W4A8 MegaMoE cannot restore bank-local inverse scales from "
                "postprocessed shards. Use the original checkpoint."
            )
    # Native and mixed MXFP4 both replace the ordinary weights during packing.
    if not (
        sm80_int8
        or arch in SAIL_MEGA_MOE_NO_FALLBACK_ARCHS
        or model_config.is_fp4_experts
        or model_config.quantization == "mxfp4"
    ):
        if hook.mega_moe_needs_token_budget(
            arch, model_config.hf_quant_config, cfg.quantization
        ):
            hook.validate_mega_moe_token_budget(server_args, arch)
        return

    capacity = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    cover_prefill = sm80_int8 or channelwise_fp8 or arch in MINIMAX_ARCHS
    if cfg.disaggregation_mode != "prefill":
        _validate_decode(cfg, server_args, arch, capacity, cover_prefill)
    if cfg.disaggregation_mode != "decode":
        _validate_prefill(cfg, arch, capacity, cover_prefill)


def _validate_decode(cfg, server_args, arch, capacity, require_request_cap):
    requests = cfg.max_running_requests
    if requests is None:
        if require_request_cap:
            raise ValueError(
                f"{arch} MegaMoE needs --max-running-requests to bound eager decode / verify rows."
            )
        requests = hook._AUTO_MAX_REQUESTS_PER_WORKER * cfg.attn_dp_size
    # Even a smaller global cap allows one request per DP worker.
    eager = hook._requests_per_rank(cfg, max(requests, cfg.attn_dp_size))
    width = 1
    if cfg.speculative_algorithm:
        width = max(
            cfg.speculative_num_draft_tokens or 1, cfg.speculative_eagle_topk or 1
        )
        if cfg.speculative_adaptive:
            from sglang.srt.arg_groups.overrides import max_speculative_num_draft_tokens

            width = max(width, max_speculative_num_draft_tokens(server_args) or 1)

    rows = max(hook.mega_moe_decode_tokens_per_rank(cfg), eager * width)
    if rows > capacity:
        note = " (automatic request cap)" if cfg.max_running_requests is None else ""
        raise ValueError(
            f"{arch} PPU MegaMoE largest decode / verify rows on one rank = {rows}{note}. "
            f"Raise SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={capacity} "
            "or lower --max-running-requests or speculative batch sizes."
        )


def _validate_prefill(cfg, arch, capacity, cover_prefill):
    # Repacked experts cannot fall back to the ordinary FFN on a larger PP chunk.
    if cfg.pp_size > 1 and cfg.enable_dynamic_chunking:
        raise ValueError(
            f"{arch} PPU MegaMoE does not support unbounded PP dynamic chunking."
        )
    rows = cfg.chunked_prefill_size
    if not rows or rows <= 0:
        raise ValueError(
            f"{arch} PPU MegaMoE requires a positive --chunked-prefill-size."
        )

    kimi = arch in KIMI_K3_ARCHS
    tp = max(cfg.tp_size // cfg.attn_dp_size // cfg.attn_cp_size, 1)
    sp = cfg.attn_cp_size == 1 and cfg.attn_dp_size > 1 and tp > 1
    graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
    if kimi or cover_prefill:
        rows = max(rows, cfg.max_prefill_tokens or 0)
    if graph and graph.backend != "disabled":
        rows = max(rows, graph.max_bs or 0, max(graph.bs or [0]))
    if kimi and rows > capacity * (cfg.ep_size or 1):
        raise ValueError(
            f"{arch} largest prefill forward ({rows} tokens) exceeds MegaMoE EP capacity."
        )

    if cfg.enable_prefill_cp:
        cp = cfg.attn_cp_size
        rows = -(-rows // cp)
        if kimi or cfg.cp_strategy == "interleave":
            rows = ceil_align(rows, cp)
    elif sp or (kimi and cfg.attn_dp_size == 1):
        # Without the gather, a non-divisible batch bypasses the TP row split.
        if kimi and tp > 1 and cfg.attn_dp_size == 1 and cfg.disable_attn_tp_gather:
            rows -= int(rows % tp == 0)
        else:
            rows = -(-rows // tp)
    else:
        rows = ceil_align(rows, tp)
    if rows > capacity:
        raise ValueError(
            f"{arch} PPU MegaMoE prefill required_per_rank={rows}. Raise "
            f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={capacity} "
            "or lower the prefill token budget."
        )
