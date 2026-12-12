"""Two startup profiles for the opt-in, fixed-resource PCP4/DP4 adapter.

Profiles use ServerArgs names, but are deliberately not arbitrary ServerArgs:
weights, process groups, KV pools and graph buffers cannot be rebuilt on a flip.
No GPU imports are needed to parse or validate a profile.
"""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Optional

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    profile_topology,
)
from sglang.srt.model_executor.cuda_graph_config import (
    CudaGraphConfig,
    PhaseConfig,
    parse_cuda_graph_config_arg,
)

logger = logging.getLogger(__name__)

ROLES = ("prefill", "decode")
TOPOLOGY = profile_topology()
ROLE_FIELDS = {
    "prefill": {"chunked_prefill_size"},
    "decode": {"disaggregation_decode_polling_interval", "decode_log_interval"},
}
RUNTIME_FIELDS = set().union(*ROLE_FIELDS.values())
GRAPH_FIELDS = {
    role: {f"cuda_graph_max_bs_{role}", f"cuda_graph_bs_{role}"} for role in ROLES
}


@dataclass
class RolePhaseProfile:
    attn_cp_size: int
    attn_dp_size: int
    enable_prefill_cp: bool
    cp_strategy: Optional[str]
    chunked_prefill_size: Optional[int]
    decode_log_interval: int
    disaggregation_decode_polling_interval: int
    cuda_graph_config: PhaseConfig


@dataclass
class RoleSwitchConfig:
    prefill: RolePhaseProfile
    decode: RolePhaseProfile

    def __getitem__(self, role):
        # Compatibility view for ServerArgs-name consumers. Graph storage and
        # serialization use PhaseConfig, not another graph schema.
        profile = asdict(getattr(self, role))
        graph = profile.pop("cuda_graph_config")
        profile[f"cuda_graph_max_bs_{role}"] = graph["max_bs"]
        profile[f"cuda_graph_bs_{role}"] = graph["bs"]
        return profile

    def to_dict(self):
        return asdict(self)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate profile field {key!r}")
        result[key] = value
    return result


def parse_role_profile(value):
    """Accept a JSON object on CLI and a dict through the Python interface."""
    try:
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_unique_object)
        if type(value) is not dict:
            raise ValueError("role args must be a JSON object")
        return dict(value)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_role_switch_config(value):
    """Parse the same per-role object shape used by CUDA graph configuration."""
    config = parse_role_profile(
        value.to_dict() if isinstance(value, RoleSwitchConfig) else value
    )
    unknown = set(config) - set(ROLES)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown role switch config section(s): {sorted(map(str, unknown))}"
        )
    for role, profile in config.items():
        if type(profile) is not dict:
            raise argparse.ArgumentTypeError(
                f"{role} role config must be a JSON object"
            )
    return {role: dict(profile) for role, profile in config.items()}


def _validate_profile(role, profile):
    allowed = (
        TOPOLOGY[role].keys()
        | ROLE_FIELDS[role]
        | GRAPH_FIELDS[role]
        | {"cuda_graph_config"}
    )
    for name, value in profile.items():
        if name not in allowed:
            raise ValueError(
                f"{role} role args: unsupported field {name!r}; shared resources "
                "must use public startup arguments"
            )
        if name == "cuda_graph_config":
            parse_cuda_graph_config_arg(json.dumps({role: value}))
        elif name in TOPOLOGY[role]:
            expected = TOPOLOGY[role][name]
            if type(value) is not type(expected) or value != expected:
                raise ValueError(
                    f"{role} role args: {name} must be {expected!r} for PCP4/DP4"
                )
        elif name == f"cuda_graph_bs_{role}":
            if (
                type(value) is not list
                or not value
                or any(type(bs) is not int or bs <= 0 for bs in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(
                    f"{role} role args: {name} needs unique positive integers"
                )
        elif type(value) is not int or value <= 0:
            raise ValueError(f"{role} role args: {name} must be a positive integer")


def resolve_role_profiles(server_args):
    """Early hook: role values win over public flags; shared graph JSON wins last.

    Missing topology uses the adapter's compatible target layout, not the other
    role's startup layout. Missing tuning fields inherit the public arguments.
    The ordinary startup pipeline still validates the model/platform/resources.
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if cfg.pd_role_switch_config is None:
        return
    if not cfg.enable_pd_role_switch or not cfg.pd_role_switch_local:
        raise ValueError(
            "role switch config requires --enable-pd-role-switch and "
            "--pd-role-switch-local"
        )
    if cfg.disaggregation_mode != "prefill":
        raise ValueError(
            "role switch config currently requires starting in prefill role"
        )

    config = parse_role_switch_config(cfg.pd_role_switch_config)
    profiles = {}
    role_graphs = {}
    for role in ROLES:
        profile = config.get(role, {})
        _validate_profile(role, profile)
        if "cuda_graph_config" in profile:
            role_graphs[role] = profile.pop("cuda_graph_config")
        profiles[role] = {**TOPOLOGY[role], **profile}

    startup = {
        name: value
        for name, value in profiles["prefill"].items()
        if name not in GRAPH_FIELDS["prefill"]
    }
    for role in ROLES:
        startup.update(
            {
                name: value
                for name, value in profiles[role].items()
                if name in GRAPH_FIELDS[role]
            }
        )
    if role_graphs:
        shared = cfg.cuda_graph_config
        shared = (
            shared.to_dict() if isinstance(shared, CudaGraphConfig) else shared or {}
        )
        startup["cuda_graph_config"] = {
            role: {**role_graphs.get(role, {}), **shared.get(role, {})}
            for role in ROLES
        }
    declare_resolution(server_args, "role_profiles.startup", **startup)
    declare_resolution(
        server_args,
        "role_profiles.parsed",
        pd_role_switch_config=profiles,
    )


def finalize_role_profiles(server_args):
    """Publish normalized, inherited profiles after the normal resolution passes."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if cfg.pd_role_switch_config is None:
        return
    profiles = {}
    for role in ROLES:
        profile = dict(cfg.pd_role_switch_config[role])
        for name, value in TOPOLOGY[role].items():
            if role == "prefill" and getattr(cfg, name) != value:
                raise ValueError(
                    f"resolved prefill profile changed {name}; PCP4 is required"
                )
        for name in RUNTIME_FIELDS:
            # P tuning is resolved by the normal pipeline (alignment/budgets).
            # D tuning has no startup role to resolve it and was checked above.
            profile[name] = (
                getattr(cfg, name)
                if role == "prefill"
                else profile.get(name, getattr(cfg, name))
            )
        for name in GRAPH_FIELDS[role]:
            profile.pop(name, None)
        profile["cuda_graph_config"] = deepcopy(getattr(cfg.cuda_graph_config, role))
        profiles[role] = RolePhaseProfile(**profile)
    declare_resolution(
        server_args,
        "role_profiles.resolved",
        pd_role_switch_config=RoleSwitchConfig(**profiles),
    )


def apply_role_profile(scheduler, new_role):
    """Apply tuning after the existing adapter has restored/repointed groups.

    Graph fields are startup plans, not mutable runtime settings. The topology
    adapter remains responsible for ranks/groups and its cached output state.
    """
    from sglang.srt.runtime_context import get_context, get_disagg

    config = getattr(get_disagg(), "pd_role_switch_config", None)
    if config is None:
        return
    profile = config[new_role]
    fields = {name: profile[name] for name in RUNTIME_FIELDS}
    # Parallel widths/groups are owned by the topology adapter. Config bags
    # retain the startup plan; they are not a second runtime topology owner.
    get_context().override(f"role_profiles.{new_role}", **fields)
    chunk_size = profile["chunked_prefill_size"]
    scheduler.chunked_prefill_size = (
        chunk_size if chunk_size is not None and chunk_size > 0 else None
    )
    reporter = getattr(scheduler, "metrics_reporter", None)
    if reporter is not None:
        reporter.decode_log_interval = profile["decode_log_interval"]
    logger.info("PD role profile applied: role=%s, fields=%s", new_role, fields)


def reject_graph_change(scheduler, recv_req):
    """An already captured graph is immutable; do not silently ignore an override."""
    from sglang.srt.runtime_context import get_disagg

    if (
        recv_req.new_role != "decode"
        or getattr(get_disagg(), "pd_role_switch_config", None) is None
        or recv_req.decode_cuda_graph_bs is None
    ):
        return None
    requested = recv_req.decode_cuda_graph_bs
    if (
        not requested
        or any(type(bs) is not int or bs <= 0 for bs in requested)
        or len(set(requested)) != len(requested)
    ):
        return "decode_cuda_graph_bs must contain unique positive integers"
    captured = scheduler.tp_worker.get_decode_cuda_graph_bs()
    if captured and sorted(requested) != sorted(captured):
        return "decode graphs are already captured; changing capture batch sizes requires a restart"
    return None
