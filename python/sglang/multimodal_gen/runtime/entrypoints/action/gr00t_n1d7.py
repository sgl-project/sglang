# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 adapter for the generic action endpoint."""

from __future__ import annotations

from typing import Any

from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def build_gr00t_n1d7_action_sampling_params(
    payload: dict[str, Any],
    observation: dict[str, Any],
    server_args: ServerArgs,
) -> Gr00tN1d7SamplingParams:
    """Request -> sampling params; ``observation`` is the normalized request observation.

    Views and state are keyed per embodiment (``observation.video[<key>]``,
    ``observation.state[<key>]``), so the flat camera fields of the generic
    builder do not apply.
    """
    parameters = dict(payload.get("parameters") or {})
    runtime = dict(payload.get("runtime") or {})
    kwargs: dict[str, Any] = {
        "request_id": payload.get("request_id") or payload.get("id"),
        "prompt": observation.get("prompt") or observation.get("task") or "",
        "observation": {
            "video": observation.get("video"),
            "state": observation.get("state"),
        },
        "noise": observation.get("noise"),
        "embodiment_tag": parameters.get(
            "embodiment_tag", observation.get("embodiment_tag")
        ),
        "num_inference_steps": int(
            parameters.get(
                "num_inference_steps",
                server_args.pipeline_config.default_num_inference_steps,
            )
        ),
        "output_format": str(runtime.get("output_format", "list")).lower(),
        "return_timing": bool(
            runtime.get("return_timing", payload.get("return_timing", True))
        ),
    }
    if parameters.get("seed") is not None:
        kwargs["seed"] = parameters["seed"]
    sampling_params = Gr00tN1d7SamplingParams(**kwargs)
    sampling_params._adjust(server_args)
    return sampling_params
