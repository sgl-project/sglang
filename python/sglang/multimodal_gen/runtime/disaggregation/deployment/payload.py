# SPDX-License-Identifier: Apache-2.0
"""Named stage fields and strict tensor-tree serialization at deployment edges."""

import base64
import copy
import importlib
import inspect
import json
import pkgutil
from functools import lru_cache
from types import SimpleNamespace

import diffusers.schedulers as diffusers_schedulers
import torch
from diffusers.configuration_utils import FrozenDict
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from torch.utils._pytree import (
    tree_flatten,
    tree_unflatten,
    treespec_dumps,
    treespec_loads,
)

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import (
    dtype_to_str,
    str_to_dtype,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    REPLIES,
    RequestDecoder,
    RequestEncoder,
    decode_message,
    request_types,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_helios import (
    HeliosSchedulerConfig,
)
from sglang.srt.utils.media_wire import _name


def load_reply(data: bytes):
    return decode_message(data, REPLIES)


@lru_cache(maxsize=1)
def _allowed_schedulers() -> dict[str, type]:
    """Receiver-owned allowlist of local multimodal_gen and diffusers schedulers."""
    import sglang.multimodal_gen.runtime.models.schedulers as local_schedulers
    from sglang.multimodal_gen.runtime.models.schedulers.base import BaseScheduler
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ideogram import (
        Ideogram4Scheduler,
    )

    allowed: dict[str, type] = {}

    def register(cls: type) -> None:
        if cls is not BaseScheduler and cls is not SchedulerMixin:
            allowed[_name(cls)] = cls

    for info in pkgutil.iter_modules(
        local_schedulers.__path__, local_schedulers.__name__ + "."
    ):
        module = importlib.import_module(info.name)
        for cls in vars(module).values():
            if (
                isinstance(cls, type)
                and cls.__module__ == module.__name__
                and cls.__name__.endswith("Scheduler")
            ):
                register(cls)

    register(Ideogram4Scheduler)

    for attr_name in getattr(diffusers_schedulers, "__all__", ()):
        cls = getattr(diffusers_schedulers, attr_name, None)
        if isinstance(cls, type) and issubclass(cls, SchedulerMixin):
            register(cls)

    return allowed


def read_field(req, path):
    if path == "result.output":
        return req.output
    if path == "result.audio":
        return req.audio
    parts = path.split(".")
    if parts[0] == "result":
        value = vars(req.extra["_deployment_result"])
        parts = parts[1:]
    elif parts[0] == "extra":
        value = req.extra
        parts = parts[1:]
    else:
        value = vars(req) if parts[0] in vars(req) else vars(req.sampling_params)
    for part in parts:
        value = value[part]
    return value


def write_field(req, path, value):
    parts = path.split(".")
    if parts[0] == "result":
        if path in (
            "result.output",
            "result.audio",
            "result.audio_sample_rate",
            "result.fps",
        ):
            setattr(req, parts[1], value)
        target = req.extra.setdefault("_deployment_output_fields", {})
        parts = parts[1:]
    elif parts[0] == "extra":
        target = req.extra
        parts = parts[1:]
    elif len(parts) == 1:
        setattr(req, path, value)
        return
    else:
        target = vars(req)
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def fork_request(req):
    fork = copy.copy(req)
    fork.sampling_params = copy.deepcopy(req.sampling_params)
    fork.extra = copy.copy(req.extra)
    return fork


class _ContextEncoder(RequestEncoder):
    def __init__(self):
        super().__init__()
        self.tensors = {}

    def pack(self, obj):
        if isinstance(obj, torch.device):
            return ["context_device", str(obj)]
        return super().pack(obj)

    def pack_buffer(self, obj):
        key = str(len(self.tensors))
        rng = isinstance(obj, torch.Generator)
        self.tensors[key] = obj.get_state() if rng else obj
        return ["rng_ref" if rng else "tensor_ref", key, obj.device.type]

    def pack_record(self, obj):
        if obj is inspect.Parameter.empty:
            return ["inspect_empty"]
        cls = type(obj)
        if cls is FrozenDict:
            return ["config", self.pack(dict(obj))]
        if cls is SimpleNamespace:
            return ["namespace", self.pack(vars(obj))]
        if cls is HeliosSchedulerConfig:
            return ["helios_config", self.pack(vars(obj))]
        name = _name(cls)
        # The name goes first because building the allowlist imports every scheduler.
        if name.endswith("Scheduler") and _allowed_schedulers().get(name) is cls:
            return ["schedule", name, self.pack(vars(obj))]
        if isinstance(obj, torch.nn.Module):
            raise TypeError("Model modules cannot cross a request-context boundary")
        return super().pack_record(obj)


class _ContextDecoder(RequestDecoder):
    def __init__(self, tensors, device, sampling_params_cls):
        super().__init__((*request_types(sampling_params_cls), *REPLIES))
        self.tensors = tensors
        self.device = device

    def unpack_special(self, tag, args):
        if tag == "context_device":
            device = torch.device(args[0])
            return (
                torch.device(self.device)
                if device.type == torch.device(self.device).type
                else device
            )
        if tag in ("rng_ref", "tensor_ref"):
            key, kind = args
            tensor = self.tensors[key]
            if tag == "rng_ref":
                return torch.Generator(
                    device=self.device if kind == "cuda" else kind
                ).set_state(tensor.cpu())
            return tensor.cpu() if kind == "cpu" else tensor
        if tag == "config":
            return FrozenDict(self.unpack(args[0]))
        if tag == "namespace":
            return SimpleNamespace(**self.unpack(args[0]))
        if tag == "inspect_empty" and not args:
            return inspect.Parameter.empty
        if tag == "helios_config":
            values = self.unpack(args[0])
            if type(values) is not dict or any(
                type(k) is not str
                or k.startswith("__")
                or callable(getattr(HeliosSchedulerConfig, k, None))
                for k in values
            ):
                raise ValueError("Invalid Helios scheduler config")
            return HeliosSchedulerConfig(**values)
        if tag == "schedule":
            name, state = args
            cls = _allowed_schedulers().get(name) if type(name) is str else None
            if cls is None:
                raise ValueError("Unsupported stage scheduler")
            obj = object.__new__(cls)
            values = self.unpack(state)
            if type(values) is not dict or any(
                type(k) is not str
                or k.startswith("__")
                or callable(getattr(cls, k, None))
                for k in values
            ):
                raise ValueError("Invalid scheduler attribute")
            vars(obj).update(values)
            return obj
        return super().unpack_special(tag, args)


def capture_request(req):
    """snapshot request-owned state, excluding worker-local instrumentation/modules"""
    # tensors, including those nested inside scheduler state, travel separately from state
    state = {
        name: value
        for name, value in vars(req).items()
        if name not in ("metrics", "trace_ctx", "modules")
    }
    state["extra"] = {
        key: value
        for key, value in req.extra.items()
        if key not in ("_deployment_result", "_deployment_peak_memory_mb")
    }
    if "_deployment_result" in req.extra:
        # preserve the result without migrating its process-local metrics
        result = copy.copy(req.extra["_deployment_result"])
        result.metrics = None
        result.metrics_list = None
        state["extra"]["_deployment_result"] = result
    if req.modules:
        raise TypeError("Request modules must remain local to their pipeline worker")
    encoder = _ContextEncoder()
    try:
        structure = encoder.encode(state)
    except TypeError as exc:
        raise TypeError(
            f"Request contains non-transferable runtime state: {exc}"
        ) from exc
    return {
        "structure": base64.b64encode(structure).decode("ascii"),
        "tensors": encoder.tensors,
    }


def restore_request(req, context, device, sampling_params_cls=SamplingParams):
    data = base64.b64decode(context["structure"], validate=True)
    state = _ContextDecoder(context["tensors"], device, sampling_params_cls).decode(
        data
    )
    if not isinstance(state, dict) or state.keys() & {
        "modules",
        "trace_ctx",
        "metrics",
    }:
        raise ValueError("Invalid stage request context")
    vars(req).update(state)


def pack_fields(values):
    leaves, spec = tree_flatten(values)
    tensors, empty = {}, {}
    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, torch.Tensor):
            continue
        if leaf.numel():
            tensors[str(index)] = leaf
        else:
            empty[str(index)] = (list(leaf.shape), dtype_to_str(leaf.dtype))
        leaves[index] = None
    # required fields must never silently disappear on a transport boundary
    scalar = {
        "spec": treespec_dumps(spec),
        "leaves": leaves,
        "tensors": list(tensors),
        "empty": empty,
    }
    json.dumps(scalar, allow_nan=False)
    return tensors, scalar


def unpack_fields(tensors, scalar, device="cpu"):
    if set(tensors) != set(scalar["tensors"]):
        raise ValueError("Received tensor fields do not match the payload contract")
    leaves = list(scalar["leaves"])
    for index, tensor in tensors.items():
        leaves[int(index)] = tensor
    for index, (shape, dtype) in scalar["empty"].items():
        leaves[int(index)] = torch.empty(
            shape, dtype=str_to_dtype(dtype), device=device
        )
    return tree_unflatten(leaves, treespec_loads(scalar["spec"]))


class _RankEncoder(_ContextEncoder):
    def pack_buffer(self, obj):
        if isinstance(obj, torch.Generator):
            return ["rank_rng", obj.device.type, self.pack(obj.get_state())]
        return ["rank_tensor", obj.device.type, RequestEncoder.pack_buffer(self, obj)]


class _RankDecoder(_ContextDecoder):
    def __init__(self, types):
        RequestDecoder.__init__(self, types)

    def unpack_special(self, tag, args):
        if tag == "rank_tensor":
            kind, tensor = args
            return self.unpack(tensor).to(kind)
        if tag == "rank_rng":
            kind, state = args
            return torch.Generator(device=kind).set_state(self.unpack(state))
        if tag in ("tensor_ref", "rng_ref"):
            raise ValueError("Rank message references an external tensor")
        return super().unpack_special(tag, args)


def encode_rank_data(data):
    return _RankEncoder().encode(data)


def decode_rank_data(data, types):
    return _RankDecoder((*types, *REPLIES)).decode(data)
