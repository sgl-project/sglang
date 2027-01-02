# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 adapter for the generic action endpoint."""

from __future__ import annotations

from typing import Any

from sglang.multimodal_gen.configs.sample.unifolm_wma import UnifoLMWMASamplingParams
from sglang.multimodal_gen.runtime.server_args import ServerArgs

_INPUTS = ("video", "state", "action")
_SETTINGS = (
    "action_mode",
    "embodiment_tag",
    "fps",
    "num_inference_steps",
    "num_outputs_per_prompt",
    "output_format",
    "return_timing",
    "return_video",
    "seed",
)
_FIELDS = ("task", "prompt", *_INPUTS, *_SETTINGS)
# Top-level names of a request that are not fields themselves.
_ENVELOPE = ("id", "request_id", "model", "input", "parameters", "runtime")


def _part(container: dict[str, Any], name: str) -> dict[str, Any]:
    part = container.get(name) or {}
    if not isinstance(part, dict):
        raise ValueError(f"{name} must be an object")
    return part


def _request_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """The fields of a request, from all the places that clients of this endpoint use.

    An unknown name is refused: a misspelled ``embodiment_tag`` would otherwise get an
    answer in the units of the default robot.
    """
    request = _part(payload, "input")
    fields = {}
    # A later place overrides an earlier one.
    for place, values, ignored in (
        ("the request", payload, _ENVELOPE),
        ("input.observation", _part(request, "observation"), ()),
        ("input", request, ("observation",)),
        ("parameters", _part(payload, "parameters"), ()),
    ):
        # Clients with a fixed schema send null for what they leave out.
        given = {
            name: value
            for name, value in values.items()
            if value is not None and name not in ignored
        }
        unknown = given.keys() - set(_FIELDS)
        if unknown:
            raise ValueError(
                f"unknown names in {place}: {sorted(map(str, unknown))}; "
                f"UnifoLM-WMA-0 accepts {list(_FIELDS)}"
            )
        fields |= given
    return fields


def build_unifolm_wma_action_sampling_params(
    payload: dict[str, Any], server_args: ServerArgs
) -> UnifoLMWMASamplingParams:
    fields = _request_fields(payload)
    runtime = _part(payload, "runtime")
    prompt = fields.pop("prompt", "")
    sampling_params = UnifoLMWMASamplingParams(
        request_id=payload.get("request_id") or payload.get("id"),
        prompt=fields.pop("task", prompt),
        observation={name: fields.pop(name, None) for name in _INPUTS},
        output_format=str(
            runtime.get("output_format", fields.pop("output_format", "list"))
        ).lower(),
        return_timing=bool(
            runtime.get("return_timing", fields.pop("return_timing", True))
        ),
        **fields,
    )
    sampling_params._adjust(server_args)
    return sampling_params
