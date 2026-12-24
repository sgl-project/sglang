"""Conversion operator SPI.

An operator is the smallest pluggable conversion unit: one component, one
source -> destination dtype/quantization pair, one supported direction and
device. Vendors (NVIDIA, Ascend, other accelerators) register operators
independently of the codec framework; the framework only plans envelopes,
selects operators from YAML requirements and drives send/receive state.

Kernels must not depend on framework state: an operator receives a source
view / wire view and a destination view, and reports asynchronous completion
through ``CodecHandle``. Function return of ``export_async`` /
``import_async`` never means the conversion is finished.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import msgspec

from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ScalarType,
    SelfCheckReport,
    ShardRoute,
)


class OperatorCaps(msgspec.Struct):
    """What one operator implements.

    ``vendor`` is the backend family (e.g. ``cuda``, ``ascend``) and ``name``
    is the operator identity a YAML may explicitly select. ``codec_ids`` is
    optional wire-protocol identity inherited by a composite backend.
    """

    name: str
    vendor: str = "generic"
    component: ComponentId = ComponentId.OPAQUE
    directions: list[Direction] = msgspec.field(
        default_factory=lambda: [Direction.EXPORT, Direction.IMPORT]
    )
    devices: list[ExecutionDevice] = msgspec.field(
        default_factory=lambda: [ExecutionDevice.CPU, ExecutionDevice.CUDA]
    )
    src: ScalarType = ScalarType.BF16
    dst: ScalarType = ScalarType.BF16
    quant_src: str = "none"
    quant_dst: str = "none"
    routes: list[ShardRoute] = msgspec.field(
        default_factory=lambda: [ShardRoute.REPLICATE, ShardRoute.SPLIT]
    )
    wire_profiles: list[str] = msgspec.field(default_factory=list)
    codec_ids: list[int] = msgspec.field(default_factory=list)
    max_frame_bytes: int = 0


class OperatorQuery(msgspec.Struct):
    """One YAML-derived requirement handed to operator resolution."""

    component: ComponentId
    src: ScalarType
    dst: ScalarType
    quant_src: str = "none"
    quant_dst: str = "none"
    route: ShardRoute = ShardRoute.REPLICATE
    direction: Direction = Direction.EXPORT
    device: ExecutionDevice = ExecutionDevice.CUDA
    vendor: str = ""
    name: str = ""
    wire_profile: str = ""


class OperatorPlan(msgspec.Struct):
    """Per-frame plan produced by an operator (payload/scratch geometry)."""

    descriptor: Optional[BlockDescriptor] = None
    payload_bytes: int = 0
    scratch_bytes: int = 0
    page_granularity: int = 1
    payload_bytes_upper: int = 0


class ConversionOperator(ABC):
    """One component conversion implemented by the framework or a vendor."""

    @abstractmethod
    def describe(self) -> OperatorCaps:
        """Declare the single conversion this operator implements."""

    def plan_export(self, src_spec, descriptor: BlockDescriptor) -> OperatorPlan:
        payload = int(getattr(src_spec, "bytes", 0) or 0)
        return OperatorPlan(
            descriptor=descriptor,
            payload_bytes=payload,
            scratch_bytes=0,
            page_granularity=int(getattr(src_spec, "page_granularity", 1) or 1),
            payload_bytes_upper=payload,
        )

    def plan_import(self, descriptor: BlockDescriptor, payload_bytes: int) -> OperatorPlan:
        return OperatorPlan(
            descriptor=descriptor,
            payload_bytes=int(payload_bytes),
            scratch_bytes=0,
            page_granularity=int(descriptor.page_tokens or 1),
            payload_bytes_upper=int(payload_bytes),
        )

    @abstractmethod
    def export_async(
        self,
        src,
        plan: OperatorPlan,
        payload_view,
        dependency=None,
    ) -> CodecHandle:
        """Native source -> wire payload view (prefill / export direction)."""

    @abstractmethod
    def import_async(
        self,
        payload,
        plan: OperatorPlan,
        dst_view,
        dependency=None,
    ) -> CodecHandle:
        """Wire payload -> native destination (decode / import direction)."""

    def cancel(self, handle: CodecHandle) -> None:
        handle.cancel()

    @abstractmethod
    def selfcheck(self) -> SelfCheckReport:
        """Cheap runtime check that the operator can run on this host."""


class OperatorFactory:
    """Registration convenience: a callable producing one or more operators."""

    def __init__(self, func, vendor: str = "", name: str = ""):
        self._func = func
        self.vendor = vendor
        self.name = name

    def __call__(self, context=None):
        return self._func(context)


__all__ = [
    "ConversionOperator",
    "OperatorCaps",
    "OperatorFactory",
    "OperatorPlan",
    "OperatorQuery",
]
