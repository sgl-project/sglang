# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


def apply_alice_ai_linear_attn_defaults(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if not get_platform().is_sm100 or cfg.mamba_ssm_dtype != "bfloat16":
        return

    # FlashInfer verify expects per-step snapshots. Triton writes the ReplaySSM ring.
    if cfg.enable_linear_replayssm_spec and cfg.linear_attn_verify_backend is None:
        declare_resolution(
            server_args,
            "apply_alice_ai_linear_attn_defaults",
            linear_attn_verify_backend="triton",
        )

    # The unified pool can exceed FlashInfer KDA's 32-bit state offsets.
    if (
        cfg.enable_unified_memory
        and cfg.linear_attn_backend == "triton"
        and cfg.linear_attn_decode_backend is None
    ):
        declare_resolution(
            server_args,
            "apply_alice_ai_linear_attn_defaults",
            linear_attn_decode_backend="triton",
        )
