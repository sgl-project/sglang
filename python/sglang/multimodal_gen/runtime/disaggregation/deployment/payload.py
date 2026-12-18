# SPDX-License-Identifier: Apache-2.0
"""Named stage fields and strict tensor-tree serialization at deployment edges."""

import base64
import copy
import json
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Literal

import msgspec
import torch
from diffusers.configuration_utils import FrozenDict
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


def load_reply(data: bytes):
    return decode_message(data, REPLIES)


@lru_cache
def _schedulers():
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
        LTX2FlowMatchScheduler,
    )
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    # Scheduler indices are part of the wire format. Append new types only.
    return (
        FlowMatchEulerDiscreteScheduler,
        FlowUniPCMultistepScheduler,
        LTX2FlowMatchScheduler,
    )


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


class _StageContext(msgspec.Struct, forbid_unknown_fields=True):
    version: Literal[1]
    value: dict[str, object]


class _FieldLayout(msgspec.Struct, forbid_unknown_fields=True):
    spec: str
    leaves: list[object]
    tensors: list[str]
    empty: dict[str, tuple[list[Annotated[int, msgspec.Meta(ge=0)]], str]]


_context_decoder = msgspec.msgpack.Decoder(_StageContext)


class _ContextEncoder(RequestEncoder):
    def __init__(self):
        super().__init__()
        self.tensors = {}

    def pack_buffer(self, obj):
        key = str(len(self.tensors))
        rng = isinstance(obj, torch.Generator)
        self.tensors[key] = obj.get_state() if rng else obj
        return ["rng_ref" if rng else "tensor_ref", key, obj.device.type]

    def pack_record(self, obj):
        if type(obj) is FrozenDict:
            return ["config", self.pack(dict(obj))]
        if type(obj) is SimpleNamespace:
            return ["namespace", self.pack(vars(obj))]
        if type(obj) in _schedulers():
            return ["schedule", _schedulers().index(type(obj)), self.pack(vars(obj))]
        if isinstance(obj, torch.nn.Module):
            raise TypeError("Model modules cannot cross a request-context boundary")
        return super().pack_record(obj)


class _ContextDecoder(RequestDecoder):
    def __init__(self, tensors, device, sampling_params_cls):
        super().__init__((*request_types(sampling_params_cls), *REPLIES))
        self.tensors = tensors
        self.device = device
        self.used = set()

    def unpack_special(self, tag, args):
        if tag in ("rng_ref", "tensor_ref"):
            key, kind = args
            if type(key) is not str or key not in self.tensors or key in self.used:
                raise ValueError("Invalid stage tensor reference")
            if kind not in ("cpu", torch.device(self.device).type):
                raise ValueError("Invalid stage tensor device")
            self.used.add(key)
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
        if tag == "schedule":
            index, state = args
            if type(index) is not int or not 0 <= index < len(_schedulers()):
                raise ValueError("Unsupported stage scheduler")
            cls = _schedulers()[index]
            obj = object.__new__(cls)
            values = self.unpack(state)
            if any(k.startswith("__") or callable(vars(cls).get(k)) for k in values):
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
        structure = msgspec.msgpack.encode(_StageContext(1, encoder.pack(state)))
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
    message = _context_decoder.decode(data)
    if message.value.keys() & {"modules", "trace_ctx", "metrics"}:
        raise ValueError("Invalid stage request context")
    RequestDecoder._check_fields(type(req), message.value)
    decoder = _ContextDecoder(context["tensors"], device, sampling_params_cls)
    state = decoder.unpack(message.value)
    if decoder.used != decoder.tensors.keys():
        raise ValueError("Unused stage tensor")
    if not isinstance(state.get("extra"), dict) or type(
        state.get("sampling_params")
    ) not in (SamplingParams, sampling_params_cls, type(None)):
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
    layout = msgspec.convert(scalar, type=_FieldLayout)
    if len(tensors) != len(layout.tensors) or tensors.keys() != set(layout.tensors):
        raise ValueError("Received tensor fields do not match the payload contract")
    leaves = layout.leaves
    for key in (*tensors, *layout.empty):
        index = int(key)
        if (
            not 0 <= index < len(leaves)
            or str(index) != key
            or leaves[index] is not None
        ):
            raise ValueError("Invalid stage tensor slot")
        if key in tensors:
            if key in layout.empty:
                raise ValueError("Duplicate stage tensor slot")
            leaves[index] = tensors[key]
        else:
            shape, dtype = layout.empty[key]
            if 0 not in shape or len(shape) > 64:
                raise ValueError("Invalid empty tensor shape")
            leaves[index] = torch.empty(shape, dtype=str_to_dtype(dtype), device=device)
    return tree_unflatten(leaves, treespec_loads(layout.spec))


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
