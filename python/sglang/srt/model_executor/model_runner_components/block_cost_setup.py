"""Opt-in CPU block cost generation before model weights are loaded."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def coordinate_cost_generation(*, group, load_profile, estimate, output_path):
    """Share the profile and coordinate failures over the world's CPU group."""
    envelope = None
    if group.rank == 0:
        try:
            envelope = {"profile": load_profile()}
        except Exception as error:  # noqa: BLE001 - peers must reach the CPU collective
            envelope = {"error": f"{type(error).__name__}: {error}"}
    envelope = group.all_gather_object(envelope)[0]
    if "error" in envelope:
        raise ValueError(f"PP block cost profile: {envelope['error']}")
    table, status = None, {}
    try:
        table = estimate(envelope["profile"])
        status["digest"] = hashlib.sha256(
            json.dumps(table, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    except Exception as error:  # noqa: BLE001 - peers must reach the CPU collective
        status["error"] = f"{type(error).__name__}: {error}"
    statuses = group.all_gather_object(status)
    errors = [
        f"rank {rank}: {s['error']}" for rank, s in enumerate(statuses) if "error" in s
    ]
    if errors:
        raise ValueError("PP block cost estimation: " + "; ".join(errors))
    if len({s["digest"] for s in statuses}) != 1:
        raise ValueError("PP block cost tables differ across ranks")
    output_error = None
    if group.rank == 0 and output_path:
        from sglang.srt.model_executor.block_cost_estimator import write_cost_table

        try:
            write_cost_table(table=table, path=output_path)
        except Exception as error:  # noqa: BLE001 - peers must reach the CPU collective
            output_error = f"{type(error).__name__}: {error}"
    output_errors = group.all_gather_object(output_error)
    if output_errors[0]:
        raise ValueError(f"PP block cost output: {output_errors[0]}")
    if group.rank == 0:
        logger.info(
            "Generated PP block costs for %d execution slots (noncollective activity proxy)",
            len(table["costs_ms"]),
        )
    return table


def maybe_init_block_cost_table(
    *,
    model_config: ModelConfig,
    gpu_id: int,
    is_draft_worker: bool,
):
    profile_path = envs.SGLANG_PP_BLOCK_COST_PROFILE.get()
    if not profile_path or is_draft_worker:
        return None

    from sglang.srt.model_executor.block_cost_estimator import estimate_block_costs
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import (
        attention_backends,
        get_exec,
        get_model,
        get_parallel,
    )

    parallel = get_parallel()

    def estimate(profile):
        if (
            parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.moe_dp_size != 1
        ):
            raise ValueError(
                "Block cost init currently requires attention DP/CP and MoE DP = 1"
            )
        config = model_config.hf_text_config.to_dict()
        linear = get_model().linear_attn_backends
        runtime = {
            "gpu": current_platform.get_device_name(gpu_id),
            "dtype": str(model_config.dtype).removeprefix("torch."),
            "quantization": model_config.quantization,
            "quantization_config": model_config.hf_config.to_dict().get(
                "quantization_config"
            ),
            "kv_cache_dtype": get_model().kv_cache_dtype,
            "attention_backend": attention_backends()[0],
            "linear_attention_backend": None
            if linear is None
            else linear.prefill.value,
            "moe_backend": get_exec().moe.moe_runner_backend,
            "moe_a2a_backend": get_exec().moe.moe_a2a_backend,
        }
        return estimate_block_costs(
            config=config,
            profile=profile,
            runtime=runtime,
            workload=profile["workload"],
            topology={
                "attention_tp": parallel.attn_tp_size,
                "expert_ep": parallel.moe_ep_size,
                "expert_tp": parallel.moe_tp_size,
            },
        )

    return coordinate_cost_generation(
        group=parallel.world_group,
        load_profile=lambda: json.loads(Path(profile_path).read_text()),
        estimate=estimate,
        output_path=envs.SGLANG_PP_BLOCK_COST_OUTPUT.get(),
    )
