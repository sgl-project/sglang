"""Framework built-in operators: byte copy / identity conversions.

These keep the framework self-contained on CPU and provide the identity
conversion used when the wire precision already equals the decode native
precision (for example bf16 wire -> bf16 decode). Vendors register real
numeric conversion operators on top of the same SPI.
"""

from __future__ import annotations

from sglang.srt.disaggregation.codec.operators.base import (
    ConversionOperator,
    OperatorCaps,
    OperatorPlan,
)
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ScalarType,
    SelfCheckReport,
    builtin_component_caps,
)


class CopyOperator(ConversionOperator):
    """Byte-for-byte identity conversion for one component and direction."""

    def __init__(
        self,
        *,
        name: str,
        component: ComponentId,
        src: ScalarType,
        dst: ScalarType,
        direction: Direction,
        device: ExecutionDevice = ExecutionDevice.CPU,
        vendor: str = "generic",
        quant_src: str = "none",
        quant_dst: str = "none",
    ):
        self._caps = OperatorCaps(
            name=name,
            vendor=vendor,
            component=component,
            directions=[direction],
            devices=[device],
            src=src,
            dst=dst,
            quant_src=quant_src,
            quant_dst=quant_dst,
        )

    def describe(self) -> OperatorCaps:
        return self._caps

    def export_async(self, src, plan, payload_view, dependency=None) -> CodecHandle:
        handle = CodecHandle(
            f"copy-export c={int(self._caps.component)} layer="
            f"{plan.descriptor.layer_id if plan.descriptor else '?'}"
        )
        try:
            data = bytes(src) if not isinstance(src, (bytes, bytearray, memoryview)) else src
            n = min(len(data), int(plan.payload_bytes))
            payload_view[:n] = data[:n]
            handle.set_done(payload_bytes=n)
        except Exception as exc:  # noqa: BLE001 - reported via handle
            handle.set_done(error=exc)
        return handle

    def import_async(self, payload, plan, dst_view, dependency=None) -> CodecHandle:
        handle = CodecHandle(
            f"copy-import c={int(self._caps.component)} layer="
            f"{plan.descriptor.layer_id if plan.descriptor else '?'}"
        )
        try:
            if dst_view is None:
                raise ValueError("copy import requires a destination view")
            if hasattr(dst_view, "write"):
                dst_view.write(bytes(payload)[: int(plan.payload_bytes)])
            else:
                dst_view[: int(plan.payload_bytes)] = payload[: int(plan.payload_bytes)]
            handle.set_done(payload_bytes=int(plan.payload_bytes))
        except Exception as exc:  # noqa: BLE001 - reported via handle
            handle.set_done(error=exc)
        return handle

    def selfcheck(self) -> SelfCheckReport:
        return SelfCheckReport(ok=True, detail="identity copy operator")


def builtin_copy_operators() -> list[CopyOperator]:
    """Identity operators for every framework component, both directions."""
    ops: list[CopyOperator] = []
    for direction in (Direction.EXPORT, Direction.IMPORT):
        for component_caps in builtin_component_caps():
            for conv in component_caps.conversions:
                ops.append(
                    CopyOperator(
                        name=f"copy_{ComponentId(component_caps.component).name}_"
                        f"{direction.name.lower()}",
                        component=component_caps.component,
                        src=conv.src,
                        dst=conv.dst,
                        direction=direction,
                    )
                )
    return ops


__all__ = ["CopyOperator", "builtin_copy_operators"]
