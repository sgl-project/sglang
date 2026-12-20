# SPDX-License-Identifier: Apache-2.0
"""Diffusion request and result data carried over the media MessagePack wire."""

from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
from hashlib import blake2s
from typing import get_args, get_type_hints

import msgspec
from PIL import Image

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.cosmos3_multiview import MultiviewViewInput
from sglang.multimodal_gen.configs.sample.sampling_params import (
    SamplingParams,
    SkipSoftmaxParams,
)
from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams
from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
from sglang.multimodal_gen.configs.sample.wan import (
    _wan_1_3b_coefficients,
    _wan_14b_coefficients,
)
from sglang.multimodal_gen.runtime.distributed.ipc_cuda import CudaIpcRef
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    GetDisaggStatsReq,
    ListLorasReq,
    MergeLoraWeightsReq,
    ReleaseRealtimeSessionReq,
    SetLoraReq,
    ShutdownReq,
    StartProfileReq,
    StopProfileReq,
    UnmergeLoraWeightsReq,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
    GetWeightsChecksumReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorCheckerReqInput,
    UpdateWeightFromTensorReqInput,
)
from sglang.multimodal_gen.runtime.ipc_array import (
    NumpyArrayFileRef,
    TorchTensorFileRef,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import (
    MemorySnapshot,
    RequestMetrics,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    BatchMetricsWindow,
    OutputBatch,
    Req,
)
from sglang.srt.observability.trace import TraceNullContext, TraceReqContext
from sglang.srt.utils.media_wire import MediaDecoder, MediaEncoder, _name

_CONTROL = (
    GetDisaggStatsReq,
    ListLorasReq,
    MergeLoraWeightsReq,
    ReleaseRealtimeSessionReq,
    SetLoraReq,
    ShutdownReq,
    StartProfileReq,
    StopProfileReq,
    UnmergeLoraWeightsReq,
    GetWeightsChecksumReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorCheckerReqInput,
    UpdateWeightFromTensorReqInput,
)
REPLIES = (OutputBatch, RequestMetrics, MemorySnapshot, BatchMetricsWindow)
_LOCAL_REPLIES = (*REPLIES, CudaIpcRef, NumpyArrayFileRef, TorchTensorFileRef)
_WAN_DEFAULTS = (_wan_1_3b_coefficients, _wan_14b_coefficients)


@lru_cache(maxsize=128)
def request_types(sampling_params_cls=SamplingParams):
    """Use only server-selected parameter types, including nested plugin records."""
    allowed = {
        Req,
        RequestMetrics,
        MemorySnapshot,
        BatchMetricsWindow,
        MultiviewViewInput,
        SkipSoftmaxParams,
    }
    pending = [SamplingParams, sampling_params_cls, TeaCacheParams, SpectrumParams]
    pending.extend(getattr(sampling_params_cls, "request_extra_types", ()))
    seen = set()
    while pending:
        annotation = pending.pop()
        if not isinstance(annotation, type):
            pending.extend(get_args(annotation))
            continue
        if annotation in seen:
            continue
        seen.add(annotation)
        if is_dataclass(annotation) or issubclass(annotation, msgspec.Struct):
            allowed.add(annotation)
            pending.extend(get_type_hints(annotation).values())
        elif issubclass(annotation, Enum):
            allowed.add(annotation)
    return frozenset(allowed)


def local_types(sampling_params_cls=SamplingParams):
    return (*request_types(sampling_params_cls), CudaIpcRef, *_CONTROL)


@lru_cache(maxsize=128)
def _input_defaults(cls):
    # Only immutable constants are shared. Changing a default invalidates older
    # snapshots instead of silently altering results during a rolling upgrade.
    defaults = {
        f.name: f.default
        for f in fields(cls)
        if f.init and type(f.default) in (str, bool, float, int, type(None))
    }
    factories = {
        f.name: f.default_factory
        for f in fields(cls)
        if f.init and (f.default_factory is list or f.default_factory is dict)
    }
    schema = [defaults, {k: factory.__name__ for k, factory in factories.items()}]
    signature = blake2s(msgspec.msgpack.encode(schema), digest_size=8).digest()
    return defaults, factories, signature


class RequestEncoder(MediaEncoder):
    def pack_dataclass_fields(self, obj):
        # These receivers explicitly validate runtime fields beyond the dataclass.
        if type(obj) in (Req, RequestMetrics) or isinstance(obj, SamplingParams):
            return vars(obj)
        if isinstance(obj, ActionSamplingParams):
            # Leave class defaults (e.g. the unconfigured Praxis rig) on the
            # class. Action models only accept declared instance fields.
            state = vars(obj)
            return {f.name: state[f.name] for f in fields(obj) if f.name in state}
        return super().pack_dataclass_fields(obj)

    def pack_record(self, obj):
        cls = type(obj)
        if cls is Req or issubclass(cls, SamplingParams):
            defaults, factories, signature = _input_defaults(cls)
            state = vars(obj)
            if defaults.keys() <= state.keys() and factories.keys() <= state.keys():
                delta = {
                    k: self.pack(v)
                    for k, v in state.items()
                    if defaults.get(k, ...) is not v
                    and not (factories.get(k) is type(v) and not v)
                }
                return ["input", _name(cls), signature, delta]
        if cls is RequestMetrics and vars(obj) == vars(RequestMetrics(obj.request_id)):
            return ["new_metrics", obj.request_id]
        if type(obj) is TraceReqContext:
            return ["trace", self.pack(obj.__getstate__())]
        if type(obj) is TraceNullContext:
            return ["no_trace"]
        if isinstance(obj, Image.Image):
            palette = obj.getpalette() if obj.mode == "P" else None
            return ["image", obj.mode, list(obj.size), obj.tobytes(), palette]
        for i, selector in enumerate(_WAN_DEFAULTS):
            if obj is selector:
                return ["wan_default", i]
        return super().pack_record(obj)


class RequestDecoder(MediaDecoder):
    def __init__(self, types):
        super().__init__(types)
        self.is_input = Req in types

    def unpack_special(self, tag, args):
        if tag == "new_metrics" and RequestMetrics in self.types.values():
            (request_id,) = args
            if request_id is not None and type(request_id) is not str:
                raise ValueError("Invalid metrics request ID")
            return RequestMetrics(request_id)
        if tag == "image":
            mode, size, data, palette = args
            w, h = size
            if (
                type(mode) is not str
                or type(w) is not int
                or type(h) is not int
                or min(w, h) < 1
                or w * h > 8 * len(data)
            ):
                raise ValueError("Invalid image dimensions")
            image = Image.frombytes(mode, (w, h), data)
            if palette is not None:
                image.putpalette(palette)
            return image
        if self.is_input:
            if tag == "input":
                name, signature, delta = args
                cls = self.types.get(name)
                if cls is None or not (cls is Req or issubclass(cls, SamplingParams)):
                    raise ValueError("Unexpected media record")
                defaults, factories, expected = _input_defaults(cls)
                if signature != expected or type(delta) is not dict:
                    raise ValueError("Incompatible request defaults")
                values = self.unpack(delta)
                self._check_fields(cls, values)
                obj = object.__new__(cls)
                vars(obj).update(defaults)
                for key, factory in factories.items():
                    if key not in values:
                        vars(obj)[key] = factory()
                vars(obj).update(values)
                return obj
            if tag == "wan_default":
                (i,) = args
                if type(i) is int and 0 <= i < len(_WAN_DEFAULTS):
                    return _WAN_DEFAULTS[i]
            if tag == "no_trace":
                return TraceNullContext()
            if tag == "trace":
                (state,) = args
                trace = object.__new__(TraceReqContext)
                trace.__setstate__(self.unpack(state))
                return trace
        return super().unpack_special(tag, args)

    @staticmethod
    def _check_fields(cls, data):
        if any(
            type(k) is not str or k.startswith("__") or callable(vars(cls).get(k))
            for k in data
        ):
            raise ValueError("Invalid request attribute")

    def restore(self, cls, data):
        if cls is RequestMetrics:
            metrics = RequestMetrics(data["request_id"])
            if not data.keys() <= vars(metrics).keys():
                raise ValueError("Unexpected request metrics")
            vars(metrics).update(data)
            return metrics
        if cls is Req or issubclass(cls, SamplingParams):
            # Models can attach per-request data in addition to declared fields.
            self._check_fields(cls, data)
            obj = object.__new__(cls)
            vars(obj).update(data)
            return obj
        return super().restore(cls, data)


def encode_message(obj):
    return RequestEncoder().encode(obj)


def decode_message(data, types):
    return RequestDecoder(types).decode(data)


def decode_single(data, types):
    item = decode_message(data, types)
    if isinstance(item, list):
        if len(item) != 1:
            raise ValueError("Disaggregated serving expects exactly one request")
        return item[0]
    return item


def decode_local_reply(data):
    return decode_message(data, _LOCAL_REPLIES)
