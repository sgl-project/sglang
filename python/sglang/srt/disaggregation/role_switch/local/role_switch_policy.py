"""Typed, transport-independent role-switch policy registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Protocol

if TYPE_CHECKING:
    from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
        RoleSwitchControllerConfig,
    )


class RoleSwitchPolicy(Protocol):
    name: str

    def choose_target(
        self, status: Mapping[str, Any], config: RoleSwitchControllerConfig
    ) -> str | None: ...

    def describe(self) -> dict: ...


class ManualPolicy:
    name = "manual"

    def choose_target(
        self, status: Mapping[str, Any], config: RoleSwitchControllerConfig
    ) -> str | None:
        return None

    def describe(self):
        return {"name": self.name, "automatic": False}


class PrefillFirstPolicy:
    name = "prefill_first"

    def choose_target(
        self, status: Mapping[str, Any], config: RoleSwitchControllerConfig
    ) -> str | None:
        if status.get("unhealthy"):
            return None
        dwell = status.get("role_dwell_s", 0) >= config.min_role_dwell_s
        if status["role"] == "prefill":
            ready = status["ready_carry_count"]
            paused = status.get("queues", {}).get("paused_decode", 0)
            queues = status.get("queues")
            exhausted = queues is not None and not any(
                queues.get(name, 0)
                for name in ("waiting", "chunked", "bootstrap", "room_waiters")
            )
            if paused and exhausted:
                return "decode"
            if (ready or paused) and (
                status["prefill_capacity_blocked"]
                or (
                    dwell
                    and (ready >= config.min_carry_batch or paused)
                    and (
                        exhausted
                        or (
                            status["oldest_ready_age_s"] >= config.max_ready_wait_s
                            # Age of the first carry is not a stalled P timer.
                            # Runnable work drains until capacity; capacity still
                            # overrides it. Bootstrap/room waits stay bounded.
                            and (
                                queues is None
                                or not any(
                                    queues.get(name, 0)
                                    for name in ("waiting", "chunked")
                                )
                            )
                        )
                    )
                )
            ):
                return "decode"
        elif status["role"] == "decode":
            # Request arrival asks the controller to fence launches first;
            # safe_to_switch is established AFTER prepare, not after full drain.
            if status.get("pending_prefill_count", 0) > 0 and status.get(
                "prefill_retry_ready", True
            ):
                return "prefill"
            if (
                status["safe_to_switch"]
                and dwell
                and status.get("decode_idle_for_s", 0) >= config.decode_idle_grace_s
            ):
                return "prefill"
        return None

    def describe(self):
        return {
            "name": self.name,
            "home_role": "prefill",
            "preempts_decode": True,
            "carry_admission": "capacity_driven",
            "target_watermarks_used": False,
        }


_POLICY_TYPES = {"manual": ManualPolicy, "prefill_first": PrefillFirstPolicy}


def create_policy(name: str) -> RoleSwitchPolicy:
    if type(name) is not str or name not in _POLICY_TYPES:
        raise ValueError(f"unknown role switch policy {name!r}")
    return _POLICY_TYPES[name]()
