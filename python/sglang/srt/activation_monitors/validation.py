"""Central startup checks for activation-monitor execution compatibility.

Review these guards when changing tap layouts, forward/commit ordering or
token-slot ownership. When relaxing a guard, update test_validation.py and
validate the affected path. Reuse or extend representative lifecycle CI where
it adds regression coverage.
"""

from sglang.srt.environ import envs


def validate_configuration(config):
    if config.activation_monitors is not None and not isinstance(
        config.activation_monitors, list
    ):
        raise ValueError("Activation monitors must be a list of monitor configurations")
    if not config.activation_monitors:
        return

    unsupported = {
        "pipeline parallelism": config.pp_size != 1,
        "context parallelism": config.attn_cp_size != 1,
        "decode context parallelism": config.dcp_size != 1,
        "layernorm sequence parallelism": config.enable_layernorm_sp,
        "RL on-policy precision": config.rl_on_policy_target not in (None, "fsdp"),
        "two-batch overlap": config.enable_two_batch_overlap,
        "NVIDIA megakernels": config.enable_nvidia_megakernel,
        "AMD monokernels": config.enable_amd_monokernel,
        "this speculative decoding algorithm": config.speculative_algorithm
        not in (None, "EAGLE", "EAGLE3", "STANDALONE", "DFLASH"),
        "DFLASH ragged verify": config.speculative_algorithm == "DFLASH"
        and envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static",
        "disaggregation": config.disaggregation_mode != "null",
        "diffusion decoding": config.dllm_algorithm is not None,
        "embedding models": config.is_embedding,
        "non-CUDA devices": config.device != "cuda",
        "the Rust frontend": envs.SGLANG_RUST_SERVER.get(),
    }
    rejected = [name for name, enabled in unsupported.items() if enabled]
    if rejected:
        raise ValueError(
            "Activation monitors do not yet support " + ", ".join(rejected)
        )
