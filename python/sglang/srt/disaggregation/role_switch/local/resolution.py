"""Typed profiles and the narrow fixed-EP4 exception at existing resolution sites."""

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    _a2a_ep_size,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    fixed_deepep_reject_reason,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_profiles import (
    finalize_role_profiles,
    resolve_role_profiles,
)


def early(server_args, previous):
    if getattr(server_args, "pd_role_switch_config", None) is not None:
        resolve_role_profiles(server_args)
    return previous(server_args)


def _retain_dspark_shared_head(server_args):
    cfg = resolving_view(server_args)
    if cfg.pd_role_switch_local and cfg.speculative_algorithm == "DSPARK":
        declare_resolution(
            server_args, "local_dspark_shared_head", enable_dp_lm_head=True
        )


def late(server_args, previous):
    result = previous(server_args)
    cfg = resolving_view(server_args)
    # Mainline clears DP-head at CP/DP1 startup after the PD hook. Reassert the
    # shared attention-TP1 head before publishing both retained role runners.
    _retain_dspark_shared_head(server_args)
    if cfg.pd_role_switch_config is not None:
        finalize_role_profiles(server_args)
    return result


def supports_fixed_ep(server_args):
    """Declare the fixed-EP exception only for this adapter's supported config."""
    cfg = resolved_view(server_args)
    if not cfg.pd_role_switch_local:
        return False
    from sglang.srt.configs.model_config import is_deepseek_v4

    return (
        fixed_deepep_reject_reason(
            cfg, is_dsv4=is_deepseek_v4(model_config_of(server_args).hf_config)
        )
        is None
    )


def pd(server_args, previous):
    cfg = resolving_view(server_args)
    if not cfg.pd_role_switch_local:
        if cfg.pd_role_switch_controller_config is not None:
            raise ValueError(
                "--pd-role-switch-controller-config requires --pd-role-switch-local"
            )
        return previous(server_args)
    from sglang.srt.environ import envs

    if envs.SGLANG_RUST_SERVER.get():
        raise ValueError(
            "--pd-role-switch-local requires the Python server; "
            "SGLANG_RUST_SERVER control-plane integration is not supported"
        )
    if cfg.tokenizer_worker_num != 1:
        raise ValueError("--pd-role-switch-local requires --tokenizer-worker-num 1")
    if cfg.ep_size not in (1, cfg.tp_size):
        raise ValueError(
            "--pd-role-switch-local requires fixed EP size equal to TP size"
        )
    # The PD/fixed-EP checks run before late(). Declare the head prerequisite
    # here as well, so omitted CLI defaults do not reject a supported DSpark.
    _retain_dspark_shared_head(server_args)
    run_post_process_pass(server_args, _a2a_ep_size)
    from sglang.srt.configs.model_config import is_deepseek_v4

    reason = fixed_deepep_reject_reason(
        resolved_view(server_args),
        is_dsv4=is_deepseek_v4(model_config_of(server_args).hf_config),
    )
    if reason:
        raise ValueError("--pd-role-switch-local " + reason)
    if cfg.pd_role_switch_controller_config is not None:
        from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
            parse_controller_config,
        )

        declare_resolution(
            server_args,
            "local_controller",
            pd_role_switch_controller_config=parse_controller_config(
                cfg.pd_role_switch_controller_config
            ),
        )
    # The provider capability revalidates this fixed-EP contract at the core
    # guard; no fake EP/A2A declaration or core feature-aware exception is needed.
    return previous(server_args)
