"""Project target-only cache semantics onto native cache construction.

The simulator replicates the prefix tree and scheduler, but does not execute
accelerator kernels. A CPU kernel feature check is not the target's cache
contract. Keep the projection separate from the host's execution flags.
"""

from dataclasses import replace
from typing import Optional

import msgspec


class TargetCache(msgspec.Struct, frozen=True):
    enable_decoder_swa_bounded_replay: Optional[bool] = None

    @classmethod
    def from_config(cls, config: dict) -> "TargetCache":
        raw = config.get("target_cache", {})
        key = "enable_decoder_swa_bounded_replay"
        if not isinstance(raw, dict) or raw.keys() - {key}:
            raise ValueError(f"target_cache must be an object with optional {key}")
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"target_cache.{key} must be boolean")
        return cls(**raw)

    def cache_params(self, params):
        flag = self.enable_decoder_swa_bounded_replay
        if flag is None:
            return params
        if not hasattr(params, "decoder_swa_bounded_replay"):
            raise ValueError(
                "Target SWA replay requires native CacheInitParams support"
            )
        return replace(params, decoder_swa_bounded_replay=flag)
