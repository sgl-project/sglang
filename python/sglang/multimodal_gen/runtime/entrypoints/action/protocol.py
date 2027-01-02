# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import binascii
import dataclasses
import io
import itertools
import time
import uuid
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.cosmos3 import Cosmos3Config
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.action.cosmos3 import (
    build_cosmos3_action_sampling_params,
    cosmos3_action_metadata,
)
from sglang.multimodal_gen.runtime.entrypoints.local_media import admit_media
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.multimodal.media_budget import (
    charge_base64,
    check_decoded_bytes,
    ensure_media_budget,
)


class ActionDeadlineExpiredError(RuntimeError):
    """The scheduler dropped the request because its deadline passed."""


def pack_numpy_payload(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_numpy_payload(obj):
    ndarray_marker = obj.get("__ndarray__") or obj.get(b"__ndarray__")
    npgeneric_marker = obj.get("__npgeneric__") or obj.get(b"__npgeneric__")
    data = obj.get("data", obj.get(b"data"))
    dtype = obj.get("dtype", obj.get(b"dtype"))
    shape = obj.get("shape", obj.get(b"shape"))
    if ndarray_marker:
        return np.ndarray(
            buffer=data,
            dtype=np.dtype(dtype),
            shape=shape,
        )
    if npgeneric_marker:
        return np.dtype(dtype).type(data)
    return obj


def pack_msgpack(payload: Any) -> bytes:
    import msgpack

    return msgpack.packb(payload, default=pack_numpy_payload, use_bin_type=True)


def unpack_msgpack(payload: bytes) -> Any:
    import msgpack

    return msgpack.unpackb(payload, object_hook=unpack_numpy_payload, raw=False)


def _decode_b64_image(payload: dict[str, Any]) -> Image.Image:
    data = payload.get("b64_json") or payload.get("base64")
    if not data:
        raise ValueError("image payload requires b64_json")
    if isinstance(data, str) and "," in data and data.startswith("data:"):
        data = data.split(",", 1)[1]
    if not isinstance(data, (str, bytes, bytearray)):
        raise ValueError("invalid base64 image payload")
    charge_base64(data)
    try:
        with Image.open(io.BytesIO(base64.b64decode(data))) as image:
            check_decoded_bytes(image.width * image.height * 3)
            return image.convert("RGB")
    except (OSError, binascii.Error, SyntaxError, Image.DecompressionBombError):
        raise ValueError("invalid base64 image payload") from None


def _decode_tensor_payload(payload: dict[str, Any]) -> Any:
    values = payload.get("values")
    if values is None:
        values = payload.get("data")
    if values is None:
        return payload
    dtype = payload.get("dtype")
    array = np.asarray(values, dtype=np.dtype(dtype) if dtype else None)
    shape = payload.get("shape")
    if shape is not None:
        array = array.reshape(tuple(shape))
    return array


def _uint8_pixels(rows: list) -> np.ndarray | None:
    """3-level lists of ints in [0, 255] -> uint8; ``bytes()`` runs in C."""
    try:
        height, width, channels = len(rows), len(rows[0]), len(rows[0][0])
        if any(len(row) != width for row in rows):
            return None
        flat = bytes(itertools.chain.from_iterable(itertools.chain.from_iterable(rows)))
    except (TypeError, ValueError):
        return None
    if len(flat) != height * width * channels:
        return None
    return np.frombuffer(flat, dtype=np.uint8).reshape(height, width, channels)


def _pixel_list_to_array(value: list) -> Any:
    """JSON pixel lists (``image.tolist()``) -> numpy; other lists are unchanged.

    Nested Python lists cost seconds per request in the IPC tree walks and
    pickling between the server processes; one array costs nothing.
    """
    try:
        first = value[0][0][0]
    except (TypeError, IndexError, KeyError):
        return value
    if isinstance(first, bool) or not isinstance(first, (int, float)):
        return value
    array = _uint8_pixels(value) if isinstance(first, int) else None
    if array is not None:
        return array
    try:
        array = np.asarray(value)
    except ValueError:
        return value
    return array if array.dtype.kind in "iuf" else value


def _normalize_image_value(value: Any) -> Any:
    if isinstance(value, str):
        return admit_media(value)
    if isinstance(value, list):
        if any(isinstance(item, (str, dict)) for item in value):
            return [_normalize_image_value(item) for item in value]
        return _pixel_list_to_array(value)
    if not isinstance(value, dict):
        return value
    if "b64_json" in value or "base64" in value:
        return _decode_b64_image(value)
    if "values" in value or "data" in value:
        return _decode_tensor_payload(value)
    return value


@ensure_media_budget()
def _normalize_observation(observation: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(observation)
    images = normalized.get("images")
    if isinstance(images, dict):
        normalized["images"] = {
            name: _normalize_image_value(value) for name, value in images.items()
        }
    for name, value in observation.items():
        if name.startswith("observation.images."):
            normalized[name] = _normalize_image_value(value)
    for name in ("image", "image_path", "input_reference"):
        if name in normalized:
            value = normalized[name]
            normalized[name] = (
                [_normalize_image_value(item) for item in value]
                if isinstance(value, (list, tuple))
                else _normalize_image_value(value)
            )
    for name in ("video", "video_path"):
        if name in normalized:
            normalized[name] = admit_media(normalized[name])
    state = normalized.get("state")
    if isinstance(state, dict):
        normalized["state"] = _decode_tensor_payload(state)
    observation_state = normalized.get("observation.state")
    if isinstance(observation_state, dict):
        normalized["observation.state"] = _decode_tensor_payload(observation_state)
    noise = normalized.get("noise")
    if isinstance(noise, dict):
        normalized["noise"] = _decode_tensor_payload(noise)
    observation_noise = normalized.get("observation.noise")
    if isinstance(observation_noise, dict):
        normalized["observation.noise"] = _decode_tensor_payload(observation_noise)
    return normalized


def images_from_observation(
    observation: dict[str, Any],
    pipeline_config: Any,
) -> dict[str, Any]:
    if isinstance(observation.get("images"), dict):
        images = dict(observation["images"])
    else:
        images = {}
    for key in pipeline_config.image_keys:
        if key in observation:
            images[key] = observation[key]
        full_key = f"observation.images.{key}"
        if full_key in observation:
            images[key] = observation[full_key]
    return {name: _normalize_image_value(value) for name, value in images.items()}


def action_metadata(server_args: ServerArgs) -> dict[str, Any]:
    pipeline_config = server_args.pipeline_config
    if isinstance(pipeline_config, Cosmos3Config):
        return cosmos3_action_metadata(server_args)
    metadata = pipeline_config.action_metadata(server_args)
    fleet_policy = (
        server_args.action_fleet_scheduling_policy
        if hasattr(server_args, "action_fleet_scheduling_policy")
        else "fifo"
    )
    fleet_drop_expired = (
        bool(server_args.action_fleet_drop_expired)
        if hasattr(server_args, "action_fleet_drop_expired")
        else False
    )
    if metadata is not None:
        if fleet_policy != "fifo":
            metadata = dict(metadata)
            runtime_meta = dict(metadata.get("runtime") or {})
            runtime_meta["fleet_scheduling"] = {
                "policy": fleet_policy,
                "drop_expired": fleet_drop_expired,
            }
            metadata["runtime"] = runtime_meta
            caps_meta = dict(metadata.get("capabilities") or {})
            caps_meta["buffer_aware_scheduling"] = fleet_policy == "buffer_aware"
            metadata["capabilities"] = caps_meta
        return metadata

    policy_family = getattr(
        pipeline_config,
        "policy_family",
        type(pipeline_config).__name__.removesuffix("PipelineConfig").lower(),
    )
    prefix_graph_enabled = pipeline_config.prefix_cuda_graph_available()
    action_graph_enabled = pipeline_config.action_cuda_graph_available()
    return {
        "object": "action.metadata",
        "model": server_args.served_model_name,
        "model_path": server_args.model_path,
        "policy_family": policy_family,
        "input": {
            "image_keys": list(pipeline_config.image_keys),
            "image_size": list(pipeline_config.image_size),
            "state_dim": pipeline_config.state_dim,
        },
        "output": {
            "action_type": "continuous",
            "action_horizon": pipeline_config.action_horizon,
            "action_dim": pipeline_config.output_action_dim,
            "padded_action_dim": pipeline_config.action_dim,
            "dtype": "float32",
        },
        "runtime": {
            "materialize_dtype": pipeline_config.materialize_dtype,
            "enable_autocast": pipeline_config.enable_autocast,
            "cuda_graph": {
                "prefix_enabled": prefix_graph_enabled,
                "prefix_max_entries": pipeline_config.prefix_cuda_graph_max_entries,
                "action_enabled": action_graph_enabled,
                "action_max_entries": pipeline_config.action_cuda_graph_max_entries,
                "prompt_token_buckets": list(pipeline_config.prompt_token_buckets),
            },
            "parallelism": {
                "num_gpus": server_args.num_gpus,
                "tp_size": server_args.tp_size,
                "sp_degree": server_args.sp_degree,
                "ulysses_degree": server_args.ulysses_degree,
                "ring_degree": server_args.ring_degree,
                "kv_gather_degree": server_args.kv_gather_degree,
                "prefix_strategy": pipeline_config.prefix_parallel_strategy,
                "action_strategy": pipeline_config.action_parallel_strategy,
                "layout_version": pipeline_config.parallel_layout_version,
            },
            "fleet_scheduling": {
                "policy": fleet_policy,
                "drop_expired": fleet_drop_expired,
            },
        },
        "defaults": {
            "num_inference_steps": pipeline_config.default_num_inference_steps,
            "prefix_cache": (
                "auto" if pipeline_config.enable_global_prefix_cache else False
            ),
            "cuda_graph": (
                "auto" if prefix_graph_enabled or action_graph_enabled else False
            ),
        },
        "capabilities": {
            "exact_prefix_cache": True,
            "cuda_graph": prefix_graph_enabled or action_graph_enabled,
            "realtime_websocket": True,
            "openpi_websocket": True,
            "batch_inputs": False,
            "multiple_candidates": False,
            "buffer_aware_scheduling": fleet_policy == "buffer_aware",
        },
    }


def _runtime_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.lower()
        if value == "auto":
            return default
        if value in ("true", "1", "yes"):
            return True
        if value in ("false", "0", "no"):
            return False
    return bool(value)


def _action_request_to_observation(payload: dict[str, Any]) -> dict[str, Any]:
    if "input" not in payload:
        return _normalize_observation(payload)

    input_payload = payload.get("input") or {}
    observation = dict(input_payload.get("observation") or {})
    if "task" in input_payload:
        observation["prompt"] = input_payload["task"]
    elif "prompt" in input_payload:
        observation["prompt"] = input_payload["prompt"]
    if "images" in input_payload:
        observation["images"] = input_payload["images"]
    if "state" in input_payload:
        observation["state"] = input_payload["state"]
    if "noise" in input_payload:
        observation["noise"] = input_payload["noise"]
    for name in ("image", "image_path", "input_reference", "video", "video_path"):
        if name in input_payload:
            observation[name] = input_payload[name]
    return _normalize_observation(observation)


@lru_cache(maxsize=32)
def _resolve_action_sampling_params_cls_cached(
    model_path: str,
    backend: str | None,
    model_id: str | None,
    pipeline_class_name: str | None,
    revision: str | None = None,
) -> type[SamplingParams] | type[ActionSamplingParams]:
    if pipeline_class_name:
        from sglang.multimodal_gen.registry import get_pipeline_config_classes

        config_classes = get_pipeline_config_classes(pipeline_class_name)
        if config_classes is not None:
            _, sampling_params_cls = config_classes
            if issubclass(sampling_params_cls, (SamplingParams, ActionSamplingParams)):
                return sampling_params_cls

    from sglang.multimodal_gen.registry import get_model_info

    model_info = get_model_info(
        model_path,
        backend=backend,
        model_id=model_id,
        revision=revision,
    )
    sampling_params_cls = model_info.sampling_param_cls
    if not issubclass(sampling_params_cls, (SamplingParams, ActionSamplingParams)):
        raise ValueError(
            "Action endpoint requires SamplingParams or ActionSamplingParams, got "
            f"{sampling_params_cls.__name__}"
        )
    return sampling_params_cls


def _resolve_action_sampling_params_cls(
    server_args: ServerArgs,
) -> type[SamplingParams] | type[ActionSamplingParams]:
    return _resolve_action_sampling_params_cls_cached(
        server_args.model_path,
        getattr(server_args, "backend", None),
        getattr(server_args, "model_id", None),
        getattr(server_args, "pipeline_class_name", None),
        getattr(server_args, "revision", None),
    )


@lru_cache(maxsize=32)
def _sampling_params_field_names(
    sampling_params_cls: type[SamplingParams] | type[ActionSamplingParams],
) -> frozenset[str]:
    return frozenset(field.name for field in dataclasses.fields(sampling_params_cls))


def _build_action_model_sampling_params(
    payload: dict[str, Any],
    server_args: ServerArgs,
    sampling_params_cls: type[ActionSamplingParams],
) -> ActionSamplingParams:
    pipeline_config = server_args.pipeline_config
    observation = _action_request_to_observation(payload)
    parameters = dict(payload.get("parameters") or {})
    runtime = dict(payload.get("runtime") or {})
    if "return_timing" in payload and "return_timing" not in runtime:
        runtime["return_timing"] = payload["return_timing"]
    if "buffer_remaining_ms" in payload and "buffer_remaining_ms" not in runtime:
        runtime["buffer_remaining_ms"] = payload["buffer_remaining_ms"]
    images = images_from_observation(observation, pipeline_config)
    state = observation.get("state")
    if state is None:
        state = observation.get("observation.state")
    noise = observation.get("noise")
    if noise is None:
        noise = observation.get("observation.noise")
    prompt = observation.get("prompt") or observation.get("task") or ""
    prefix_cache = runtime.get("prefix_cache")
    if prefix_cache is None:
        prefix_cache = observation.get("enable_prefix_cache")
    if prefix_cache is None:
        prefix_cache = observation.get("enable_pi_prefix_cache")
    cuda_graph = runtime.get("cuda_graph")
    if cuda_graph is None:
        cuda_graph = observation.get("enable_cuda_graph")
    if cuda_graph is None:
        cuda_graph = observation.get("enable_pi_cuda_graph")
    output_format = str(
        runtime.get(
            "output_format",
            parameters.get(
                "output_format",
                observation.get("output_format", "list"),
            ),
        )
    ).lower()
    if output_format not in ("list", "numpy"):
        raise ValueError("output_format must be 'list' or 'numpy'")

    sampling_kwargs = {
        "request_id": payload.get("request_id") or payload.get("id"),
        "prompt": prompt,
        "images": images,
        "image_masks": observation.get("image_masks"),
        "camera_order": observation.get("camera_order"),
        "state": state,
        "noise": noise,
        "observation": observation,
        "action_horizon": int(
            parameters.get(
                "action_horizon",
                observation.get("action_horizon", pipeline_config.action_horizon),
            )
        ),
        "action_dim": int(
            parameters.get(
                "action_dim",
                observation.get("action_dim", pipeline_config.action_dim),
            )
        ),
        "num_inference_steps": int(
            parameters.get(
                "num_inference_steps",
                observation.get(
                    "num_inference_steps",
                    pipeline_config.default_num_inference_steps,
                ),
            )
        ),
        "output_format": output_format,
        "return_timing": _runtime_bool(runtime.get("return_timing"), True),
        "allow_dynamic_batching": runtime.get("allow_dynamic_batching"),
        "enable_prefix_cache": _runtime_bool(prefix_cache, True),
        "enable_cuda_graph": _runtime_bool(cuda_graph, True),
        "deadline_ms": runtime.get("deadline_ms"),
        "buffer_remaining_ms": runtime.get("buffer_remaining_ms"),
    }
    # Optional per-request overrides; absent keys keep the model defaults.
    for name in (
        "seed",
        "guidance_scale",
        "guidance_scale_action",
        "rtc_guidance",
        "quality",
    ):
        value = parameters.get(name, observation.get(name))
        if value is not None:
            sampling_kwargs[name] = value
    supported_fields = _sampling_params_field_names(sampling_params_cls)
    if "rtc_guidance" in sampling_kwargs and "rtc_guidance" not in supported_fields:
        # Refuse rather than drop: the client would otherwise get unguided actions.
        raise ValueError("This policy does not support rtc_guidance")
    sp = sampling_params_cls(
        **{
            name: value
            for name, value in sampling_kwargs.items()
            if name in supported_fields
        }
    )
    sp._adjust(server_args)
    return sp


def _check_deadline_supported(
    payload: dict[str, Any],
    server_args: ServerArgs,
    sampling_params_cls: type[SamplingParams | ActionSamplingParams],
) -> None:
    runtime = payload.get("runtime") or {}
    buffer_remaining_ms = runtime.get(
        "buffer_remaining_ms", payload.get("buffer_remaining_ms")
    )
    fleet_policy = (
        server_args.action_fleet_scheduling_policy
        if hasattr(server_args, "action_fleet_scheduling_policy")
        else "fifo"
    )
    if issubclass(sampling_params_cls, Cosmos3SamplingParams):
        if buffer_remaining_ms is not None or runtime.get("deadline_ms") is not None:
            raise ValueError(
                "Cosmos3 action endpoints do not support runtime.buffer_remaining_ms "
                "or runtime.deadline_ms"
            )
        return
    if buffer_remaining_ms is not None and fleet_policy == "fifo":
        raise ValueError(
            "runtime.buffer_remaining_ms requires --action-fleet-scheduling-policy "
            "set to 'edf' or 'buffer_aware'"
        )
    if runtime.get("deadline_ms") is None:
        return
    config = server_args.pipeline_config
    segmented_pi05 = (
        isinstance(config, Pi05PipelineConfig) and config.enable_segmented_actions
    )
    if not segmented_pi05 and fleet_policy == "fifo":
        raise ValueError(
            "runtime.deadline_ms requires a Pi0.5 server with segmented actions enabled "
            "or --action-fleet-scheduling-policy set to 'edf' or 'buffer_aware'"
        )


def build_action_sampling_params(
    payload: dict[str, Any],
    server_args: ServerArgs,
) -> SamplingParams | ActionSamplingParams:
    sampling_params_cls = _resolve_action_sampling_params_cls(server_args)
    _check_deadline_supported(payload, server_args, sampling_params_cls)
    if issubclass(sampling_params_cls, ActionSamplingParams):
        return _build_action_model_sampling_params(
            payload,
            server_args,
            sampling_params_cls,
        )
    if issubclass(sampling_params_cls, Cosmos3SamplingParams):
        observation = _action_request_to_observation(payload)
        if (payload.get("parameters") or {}).get("rtc_guidance") is not None or (
            observation.get("rtc_guidance") is not None
        ):
            raise ValueError("This policy does not support rtc_guidance")
        return build_cosmos3_action_sampling_params(
            payload,
            observation,
            server_args,
            sampling_params_cls,
        )
    raise ValueError(
        f"Action endpoint is not implemented for {sampling_params_cls.__name__}"
    )


async def infer_action(
    payload: dict[str, Any],
    server_args: ServerArgs,
) -> dict[str, Any]:
    sp = build_action_sampling_params(payload, server_args)
    req = prepare_request(server_args, sp)
    response = await async_scheduler_client.forward(req)
    if response.deadline_expired:
        raise ActionDeadlineExpiredError(response.error)
    if getattr(response, "error", None):
        raise RuntimeError(response.error)
    if response.output is None:
        raise RuntimeError("action policy returned no output")
    return response.output[0]


def action_generation_response(
    output: dict[str, Any],
    server_args: ServerArgs,
    *,
    preserve_numpy: bool = False,
) -> dict[str, Any]:
    actions = output["actions"]
    action_array = np.asarray(actions)
    if any(size == 0 for size in action_array.shape):
        raise ValueError(
            "action output dimensions must be non-zero, got "
            f"{tuple(action_array.shape)}"
        )
    if action_array.ndim == 2:
        action_array = action_array[None]
    elif action_array.ndim != 3:
        raise ValueError(
            "action output must have shape [H, D] or [B, H, D], got "
            f"{tuple(action_array.shape)}"
        )

    data = []
    for input_index, action_values in enumerate(action_array):
        action_shape = list(action_values.shape)
        if not preserve_numpy:
            action_values = action_values.tolist()
        action = {
            "type": "continuous",
            "dtype": "float32",
            "shape": action_shape,
            "values": action_values,
        }
        for name in ("action_mode", "domain_id", "raw_action_dim"):
            if output.get(name) is not None:
                action[name] = output[name]
        data.append(
            {
                "index": input_index,
                "input_index": input_index,
                "candidate_index": 0,
                "action": action,
            }
        )

    action_shape = data[0]["action"]["shape"]

    pipeline_config = server_args.pipeline_config
    if isinstance(pipeline_config, Cosmos3Config):
        default_num_inference_steps = Cosmos3SamplingParams().num_inference_steps
    else:
        default_num_inference_steps = pipeline_config.default_num_inference_steps

    response = {
        "id": output.get("request_id") or f"act_{uuid.uuid4().hex}",
        "object": "action.generation",
        "created": int(time.time()),
        "model": server_args.served_model_name,
        "data": data,
        "usage": {
            "batch_size": len(data),
            "action_horizon": action_shape[0] if action_shape else 0,
            "action_dim": action_shape[1] if len(action_shape) > 1 else 0,
            "denoise_steps": output.get("parameters", {}).get(
                "num_inference_steps",
                default_num_inference_steps,
            ),
            "prefix_cache_hit": bool(output.get("cache", {}).get("hit", False)),
        },
    }
    if "timings" in output:
        response["timings"] = output["timings"]
    if "cache" in output:
        response["cache"] = output["cache"]
    if "parallel" in output:
        response["parallel"] = output["parallel"]
    if "extras" in output:
        response["extras"] = output["extras"]
    return response


def action_raw_response(
    output: dict[str, Any],
    *,
    preserve_numpy: bool = False,
) -> dict[str, Any]:
    response = dict(output)
    actions = response.get("actions")
    if isinstance(actions, np.ndarray) and not preserve_numpy:
        response["actions"] = actions.tolist()
    return response
