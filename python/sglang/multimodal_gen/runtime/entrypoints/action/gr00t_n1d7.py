# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 adapter for the generic action endpoint."""

from __future__ import annotations

from numbers import Integral
from typing import Any

from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import (
    Gr00tN1d7SamplingParams,
    as_uint8_frame,
    validate_observation_layout,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.multimodal.media_budget import (
    check_decoded_bytes,
    ensure_media_budget,
)

# Image fields of the generic action schema.
_FLAT_CAMERA_FIELDS = ("images", "image", "image_path", "input_reference")


def _optional_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _refuse_flat_cameras(payload: dict[str, Any]) -> None:
    """GR00T takes its cameras in ``observation.video`` only."""
    request = (payload.get("input") or {}) if "input" in payload else payload
    for name in (*request, *(request.get("observation") or {})):
        if name in _FLAT_CAMERA_FIELDS or str(name).startswith("observation.images."):
            raise ValueError(
                f"GR00T takes its camera views in observation.video, not in {name!r}"
            )


@ensure_media_budget()
def _decode_views(observation: dict[str, Any], config: Any, tag: Any) -> dict[str, Any]:
    """uint8 frames of the embodiment's views, counted before any of them is decoded."""
    # protocol imports this module.
    from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
        _decode_b64_image,
    )

    embodiment = config.resolve_embodiment(tag)
    validate_observation_layout(
        observation,
        embodiment,
        state_dims=config.state_key_dims[embodiment.tag],
        state_history_length=config.state_history_length,
    )
    views, decoded_bytes = {}, 0
    for key in embodiment.video_keys:
        views[key] = []
        for frame in observation["video"][key]:
            # A list is the pixels of one frame, never more images.
            if isinstance(frame, dict):
                frame = _decode_b64_image(frame)
            frame = as_uint8_frame(frame)
            decoded_bytes += frame.nbytes
            check_decoded_bytes(decoded_bytes)
            views[key].append(frame)
    return views


def build_gr00t_n1d7_action_sampling_params(
    payload: dict[str, Any], server_args: ServerArgs
) -> Gr00tN1d7SamplingParams:
    """Request -> sampling params.

    Views and state are keyed per embodiment (``observation.video[<key>]``,
    ``observation.state[<key>]``), so the flat camera fields of the generic
    builder do not apply.
    """
    # protocol imports this module.
    from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
        _action_request_to_observation,
        _runtime_bool,
    )

    _refuse_flat_cameras(payload)
    observation = _action_request_to_observation(payload)
    parameters = dict(payload.get("parameters") or {})
    runtime = dict(payload.get("runtime") or {})

    # Flat requests carry these next to the observation; an explicit parameter,
    # including a null one, takes precedence.
    def setting(name: str) -> Any:
        return parameters.get(name, observation.get(name))

    if setting("rtc_guidance") is not None:
        raise ValueError("This policy does not support rtc_guidance")
    embodiment_tag = setting("embodiment_tag")
    kwargs: dict[str, Any] = {
        "request_id": payload.get("request_id") or payload.get("id"),
        "prompt": observation.get("prompt") or observation.get("task") or "",
        "observation": {
            "video": _decode_views(
                observation, server_args.pipeline_config, embodiment_tag
            ),
            "state": observation.get("state"),
        },
        "noise": observation.get("noise"),
        "embodiment_tag": embodiment_tag,
        # None selects the checkpoint's step count in _adjust.
        "num_inference_steps": _optional_int(
            "num_inference_steps", setting("num_inference_steps")
        ),
        "output_format": str(
            runtime.get(
                "output_format",
                parameters.get(
                    "output_format", observation.get("output_format", "list")
                ),
            )
        ).lower(),
        "return_timing": _runtime_bool(
            runtime.get("return_timing", payload.get("return_timing")), True
        ),
    }
    if setting("seed") is not None:
        kwargs["seed"] = setting("seed")
    # Forwarded so validation rejects more than one chunk instead of dropping the rest.
    num_outputs = _optional_int(
        "num_outputs_per_prompt", setting("num_outputs_per_prompt")
    )
    if num_outputs is not None:
        kwargs["num_outputs_per_prompt"] = num_outputs
    sampling_params = Gr00tN1d7SamplingParams(**kwargs)
    sampling_params._adjust(server_args)
    return sampling_params
