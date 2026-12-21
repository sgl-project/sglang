from sglang.srt.layers.moe.utils import (
    AscendOpsConfig,
    DeepEPMode,
    MoeA2ABackend,
    MoeRunnerBackend,
    MSCCLPPEPLayout,
    MSCCLPPMode,
    can_merge_post_experts_all_reduce,
    deferred_post_experts_all_reduce,
    get_deepep_config,
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
    get_moe_runner_backend,
    get_mscclpp_ep_layout,
    get_mscclpp_format_name,
    get_mscclpp_mode,
    get_tbo_token_distribution_threshold,
    initialize_moe_config,
    is_moe_input_scattered_across_dp_ranks,
    is_tbo_enabled,
    post_experts_all_reduce,
    post_experts_output_is_complete,
    post_experts_reduction_group,
    post_experts_sum_is_one_all_reduce,
    reduce_moe_output,
    should_skip_mlp_all_reduce,
    should_skip_post_experts_all_reduce,
    should_use_dp_reduce_scatterv,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)

__all__ = [
    "DeepEPMode",
    "AscendOpsConfig",
    "MoeA2ABackend",
    "MoeRunner",
    "MoeRunnerConfig",
    "MoeRunnerBackend",
    "MSCCLPPEPLayout",
    "MSCCLPPMode",
    "initialize_moe_config",
    "get_moe_a2a_backend",
    "get_moe_runner_backend",
    "get_mscclpp_ep_layout",
    "get_mscclpp_format_name",
    "get_mscclpp_mode",
    "get_deepep_mode",
    "should_skip_mlp_all_reduce",
    "can_merge_post_experts_all_reduce",
    "deferred_post_experts_all_reduce",
    "post_experts_all_reduce",
    "post_experts_output_is_complete",
    "post_experts_reduction_group",
    "post_experts_sum_is_one_all_reduce",
    "reduce_moe_output",
    "should_skip_post_experts_all_reduce",
    "should_use_dp_reduce_scatterv",
    "should_use_flashinfer_cutlass_moe_fp4_allgather",
    "is_moe_input_scattered_across_dp_ranks",
    "is_tbo_enabled",
    "get_tbo_token_distribution_threshold",
    "get_deepep_config",
    "get_moe_ascend_ops_config",
]


_LAZY_MOE_EXPORTS = {
    "MoeRunner": ("sglang.srt.layers.moe.moe_runner", "MoeRunner"),
    "MoeRunnerConfig": ("sglang.srt.layers.moe.moe_runner", "MoeRunnerConfig"),
}


def __getattr__(name: str):
    spec = _LAZY_MOE_EXPORTS.get(name)
    if spec is not None:
        import importlib

        mod_name, attr = spec
        value = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
