# SPDX-License-Identifier: Apache-2.0
"""Diffusion request and result data carried over the media MessagePack wire."""

from dataclasses import is_dataclass
from enum import Enum
from functools import lru_cache
from typing import get_args,get_type_hints

import msgspec
import torch
from PIL import Image

from sglang.multimodal_gen.configs.sample.cosmos3_multiview import MultiviewViewInput
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams, SkipSoftmaxParams
from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams
from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
from sglang.multimodal_gen.configs.sample.wan import _wan_1_3b_coefficients, _wan_14b_coefficients
from sglang.multimodal_gen.runtime.distributed.ipc_cuda import CudaIpcRef
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
 GetDisaggStatsReq, ListLorasReq, MergeLoraWeightsReq, ReleaseRealtimeSessionReq, SetLoraReq,
 ShutdownReq,StartProfileReq,StopProfileReq,UnmergeLoraWeightsReq,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
 GetWeightsChecksumReqInput, ReleaseMemoryOccupationReqInput, ResumeMemoryOccupationReqInput,
 UpdateWeightFromDiskReqInput, UpdateWeightFromTensorCheckerReqInput, UpdateWeightFromTensorReqInput,
)
from sglang.multimodal_gen.runtime.ipc_array import NumpyArrayFileRef,TorchTensorFileRef
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req,OutputBatch,BatchMetricsWindow
from sglang.multimodal_gen.runtime.utils.perf_logger import MemorySnapshot,RequestMetrics
from sglang.srt.observability.trace import TraceNullContext,TraceReqContext
from sglang.srt.utils.media_wire import MediaDecoder,MediaEncoder

_CONTROL = (GetDisaggStatsReq,ListLorasReq,MergeLoraWeightsReq,ReleaseRealtimeSessionReq,SetLoraReq,
 ShutdownReq,StartProfileReq,StopProfileReq,UnmergeLoraWeightsReq,
 GetWeightsChecksumReqInput,ReleaseMemoryOccupationReqInput,ResumeMemoryOccupationReqInput,
 UpdateWeightFromDiskReqInput,UpdateWeightFromTensorCheckerReqInput,UpdateWeightFromTensorReqInput)
REPLIES = (OutputBatch, RequestMetrics, MemorySnapshot, BatchMetricsWindow)
_LOCAL_REPLIES = (*REPLIES,CudaIpcRef,NumpyArrayFileRef,TorchTensorFileRef)
_WAN_DEFAULTS = (_wan_1_3b_coefficients,_wan_14b_coefficients)

@lru_cache(maxsize=128)
def request_types(sampling_params_cls=SamplingParams):
    """Use only server-selected parameter types, including nested plugin records."""
    allowed = {Req, TraceNullContext, TraceReqContext, RequestMetrics, MemorySnapshot,
        BatchMetricsWindow, MultiviewViewInput, SkipSoftmaxParams}
    pending = [SamplingParams, sampling_params_cls, TeaCacheParams, SpectrumParams]
    seen = set()
    while pending:
        annotation = pending.pop()
        if not isinstance(annotation,type):
            pending.extend(get_args(annotation))
            continue
        if annotation in seen:
            continue
        seen.add(annotation)
        if is_dataclass(annotation) or issubclass(annotation,msgspec.Struct):
            allowed.add(annotation)
            pending.extend(get_type_hints(annotation).values())
        elif issubclass(annotation, Enum):
            allowed.add(annotation)
    return frozenset(allowed)


def local_types(sampling_params_cls=SamplingParams):
    return (*request_types(sampling_params_cls),CudaIpcRef,*_CONTROL)


class RequestEncoder(MediaEncoder):
    def pack_record(self,obj):
        if type(obj) is TraceReqContext:
            return ["trace",self.pack(obj.__getstate__())]
        if type(obj) is TraceNullContext:
            return ["no_trace"]
        if isinstance(obj,Image.Image):
            palette = obj.getpalette() if obj.mode=="P" else None
            return ["image",obj.mode,list(obj.size),obj.tobytes(),palette]
        for i,selector in enumerate(_WAN_DEFAULTS):
            if obj is selector:
                return ["wan_default",i]
        return super().pack_record(obj)


class RequestDecoder(MediaDecoder):
    def __init__(self,types):
        super().__init__(types)
        self.is_input = Req in types

    def unpack_special(self,tag,args):
        if tag=="image":
            mode, size, data, palette = args
            w,h = size
            if type(mode) is not str or type(w) is not int or type(h) is not int or min(w,h)<1 or w*h>8*len(data):
                raise ValueError("Invalid image dimensions")
            image=Image.frombytes(mode,(w,h),data)
            if palette is not None:
                image.putpalette(palette)
            return image
        if self.is_input:
            if tag=="rng":
                device,state=args
                if device!="cpu":
                    raise ValueError("Device RNG requires a stage tensor reference")
                return torch.Generator().set_state(self.unpack(state))
            if tag=="wan_default":
                i,=args
                if type(i) is int and 0<=i<len(_WAN_DEFAULTS):
                    return _WAN_DEFAULTS[i]
            if tag=="no_trace":
                return TraceNullContext()
            if tag=="trace":
                state,=args
                trace=object.__new__(TraceReqContext)
                trace.__setstate__(self.unpack(state))
                return trace
        return super().unpack_special(tag,args)

    def restore(self,cls,data):
        if cls is RequestMetrics:
            metrics=RequestMetrics(data["request_id"])
            if not data.keys()<=vars(metrics).keys():
                raise ValueError("Unexpected request metrics")
            vars(metrics).update(data)
            return metrics
        if cls is Req or issubclass(cls, SamplingParams):
            # Models can attach per-request data in addition to declared fields.
            if any(k.startswith("__") or callable(vars(cls).get(k)) for k in data):
                raise ValueError("Invalid request attribute")
            obj=object.__new__(cls)
            vars(obj).update(data)
            return obj
        return super().restore(cls,data)


def encode_message(obj):
    return RequestEncoder().encode(obj)


def decode_message(data, types):
    return RequestDecoder(types).decode(data)


def decode_single(data, types):
    item = decode_message(data,types)
    if isinstance(item,list):
        if len(item)!=1:
            raise ValueError("Disaggregated serving expects exactly one request")
        return item[0]
    return item


def decode_local_reply(data):
    return decode_message(data,_LOCAL_REPLIES)
