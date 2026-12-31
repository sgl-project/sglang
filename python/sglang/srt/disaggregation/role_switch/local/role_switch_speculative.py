"""Dispatch retained speculative lifecycles without changing native forwarding."""

from sglang.srt.disaggregation.role_switch.local import role_switch_dspark


def adapter_for(scheduler):
    algorithm = getattr(scheduler, "spec_algorithm", None)
    if algorithm is not None and getattr(algorithm, "is_eagle", lambda: False)():
        from sglang.srt.disaggregation.role_switch.local import role_switch_eagle

        return role_switch_eagle
    return role_switch_dspark


def config_reject_reason(cfg):
    if cfg.speculative_algorithm == "EAGLE":
        from sglang.srt.disaggregation.role_switch.local.role_switch_eagle import (
            config_reject_reason,
        )

        return config_reject_reason(cfg)
    return role_switch_dspark.config_reject_reason(cfg)


def worker_for(scheduler):
    return adapter_for(scheduler).worker_for(scheduler)


def sync_role_state(scheduler, new_role):
    return adapter_for(scheduler).sync_role_state(scheduler, new_role)


def decode_graphs_ready(scheduler):
    return adapter_for(scheduler).decode_graphs_ready(scheduler)


def ensure_decode_graphs(scheduler, capture_bs):
    return adapter_for(scheduler).ensure_decode_graphs(scheduler, capture_bs)


def validate_carry(scheduler, reqs):
    return adapter_for(scheduler).validate_carry(scheduler, reqs)


def preflight_ready(scheduler):
    return adapter_for(scheduler).preflight_ready(scheduler)


def decode_extra_tokens(scheduler):
    return adapter_for(scheduler).decode_extra_tokens(scheduler)
