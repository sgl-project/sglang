"""Translate the native AFD configuration surface without importing its runtime.

Only the topology and execution policy select a simulator adapter. Rendezvous
and lifecycle fields describe the CPU task service, not measured kernel costs.
"""

import json
from dataclasses import dataclass

DEFAULT_ATTENTION_BACKEND = "trtllm_mha"
DEFAULT_STAGE_CAPACITY = 32
SUPPORTED_ATTENTION_BACKENDS = ("trtllm_mha", "fa3", "triton", "trtllm_dsa")

_POSITIVE_INT_FIELDS = (
    "max_hbm_bytes",
    "rendezvous_port",
    "rendezvous_timeout_seconds",
    "idle_timeout_seconds",
    "close_timeout_seconds",
    "nccl_num_channels",
)
_FIELDS = {
    "stages",
    "lanes",
    "attention_lanes",
    "ffn_backend",
    "experimental_direct_transport",
    "experimental_direct_stage_rows",
    "attention_backend",
    "rendezvous_host",
    "experimental_m2n",
    "experimental_m2n_stage_rows",
    *_POSITIVE_INT_FIELDS,
}


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"AFD_CONFIG_INVALID: {name} must be a positive integer")
    return value


@dataclass(frozen=True)
class NativeAFDConfig:
    raw: dict
    routing: str
    ffn_ranks: int
    attention_ranks: int
    stages: int
    stage_capacity: int
    attention_backend: str = DEFAULT_ATTENTION_BACKEND

    @classmethod
    def parse(cls, value):
        raw = json.loads(value) if isinstance(value, str) else dict(value)
        if not isinstance(raw, dict) or raw.keys() - _FIELDS:
            raise ValueError("AFD_CONFIG_UNSUPPORTED_FIELDS")
        policy = raw.get("ffn_backend", "auto")
        if policy not in ("auto", "fixed", "direct"):
            raise ValueError("AFD_FFN_BACKEND_INVALID")
        if policy == "auto":
            raise ValueError(
                "AFD_AUTO_REQUIRES_NATIVE_CAPABILITY_NEGOTIATION: select fixed or direct for simulation"
            )
        if raw.get("experimental_m2n", False) is not False:
            raise ValueError("AFD_M2N_SIMULATION_UNSUPPORTED")
        if raw.get("experimental_direct_transport", "nccl") != "nccl":
            raise ValueError("AFD_DIRECT_TRANSPORT_UNSUPPORTED")
        ffn = _positive_int(raw.get("lanes", 1), "lanes")
        attention_raw = raw.get("attention_lanes")
        attention = (
            ffn
            if attention_raw is None
            else _positive_int(attention_raw, "attention_lanes")
        )
        stages = _positive_int(raw.get("stages", 2), "stages")
        capacity = _positive_int(
            raw.get("experimental_direct_stage_rows", DEFAULT_STAGE_CAPACITY),
            "experimental_direct_stage_rows",
        )
        if policy == "fixed" and (attention < ffn or attention % ffn != 0):
            raise ValueError(
                "AFD_SIMULATOR_LAYOUT_UNSUPPORTED: fixed f-side routing requires attention_lanes divisible by lanes"
            )
        attention_backend = raw.get("attention_backend", DEFAULT_ATTENTION_BACKEND)
        if attention_backend not in SUPPORTED_ATTENTION_BACKENDS:
            raise ValueError("AFD_SIMULATOR_ATTENTION_PROFILE_UNSUPPORTED")
        for key in _POSITIVE_INT_FIELDS:
            if key in raw:
                _positive_int(raw[key], key)
        if raw.get("rendezvous_port", 1) > 65535:
            raise ValueError("AFD_CONFIG_INVALID: rendezvous_port")
        return cls(
            raw,
            "direct" if policy == "direct" else "f-side",
            ffn,
            attention,
            stages,
            capacity,
            attention_backend,
        )

    def _topology_key(self):
        return (
            self.routing,
            self.attention_ranks,
            self.ffn_ranks,
            self.stages,
            self.attention_backend,
        )

    def check(self, deployment, *, effective_attention_backend=None):
        if deployment["mode"] != "afd" or deployment["ffn_ranks"] != self.ffn_ranks:
            raise ValueError("AFD_NATIVE_DEPLOYMENT_MISMATCH")
        if deployment.get("routing", "f-side") != self.routing:
            raise ValueError("AFD_NATIVE_ROUTING_MISMATCH")
        declared = deployment.get("native_config")
        if not isinstance(declared, dict):
            raise ValueError("AFD_NATIVE_CONFIG_REQUIRED")
        other = NativeAFDConfig.parse(declared)
        if other._topology_key() != self._topology_key():
            raise ValueError("AFD_NATIVE_DEPLOYMENT_MISMATCH")
        if (
            effective_attention_backend is not None
            and effective_attention_backend != self.attention_backend
        ):
            raise ValueError("AFD_NATIVE_ATTENTION_BACKEND_MISMATCH")
        if self.routing == "direct" and deployment["batch_size"] // (
            self.attention_ranks * self.stages
        ) > min(self.stage_capacity, other.stage_capacity):
            raise ValueError("AFD_DIRECT_BUFFER_CAPACITY")
