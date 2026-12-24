"""Framework backend composed from registered conversion operators.

``OperatorBackend`` implements the existing ``CodecBackend`` SPI by selecting
one operator per component from the YAML's required capability queries. The
framework therefore never hardcodes a vendor: Ascend/CUDA/other plugins only
register operators, and configuration selects them by vendor/operator name.
"""

from __future__ import annotations

from typing import Optional, Sequence

from sglang.srt.disaggregation.codec.operators.base import (
    ConversionOperator,
    OperatorCaps,
    OperatorPlan,
    OperatorQuery,
)
from sglang.srt.disaggregation.codec.operators.registry import resolve_operator
from sglang.srt.disaggregation.codec.pack import MAX_PAYLOAD_BYTES
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    BlockPlan,
    CapabilityQuery,
    CodecBackend,
    CodecCaps,
    CodecHandle,
    ComponentCaps,
    ComponentId,
    DTypePair,
    Direction,
    ExecutionDevice,
    ExportPlan,
    ImportBuffer,
    RAW_CODEC_ID,
    ScalarType,
    SelfCheckReport,
    ShardRoute,
)

# Contract component name for each wire component id (YAML override keys).
COMPONENT_NAME_BY_ID = {
    ComponentId.MLA_KV: "c_KV",
    ComponentId.IDX_K: "idx_k",
    ComponentId.IDX_TAIL: "idx_tail",
    ComponentId.KDA_CONV: "kda_conv",
    ComponentId.KDA_RECURRENT: "kda_state",
    ComponentId.PLAIN_K: "plain_k",
    ComponentId.PLAIN_V: "plain_v",
}


def query_from_capability(
    query: CapabilityQuery,
    *,
    direction: Direction,
    device: ExecutionDevice,
    vendor: str = "",
    name: str = "",
    wire_profile: str = "",
) -> OperatorQuery:
    return OperatorQuery(
        component=query.component,
        src=query.src,
        dst=query.dst,
        quant_src=query.quant_src,
        quant_dst=query.quant_dst,
        route=query.route,
        direction=direction,
        device=device,
        vendor=vendor,
        name=name,
        wire_profile=wire_profile,
    )


class OperatorBackend(CodecBackend):
    """A ``CodecBackend`` backed by per-component registered operators."""

    def __init__(
        self,
        *,
        backend_name: str,
        direction: Direction,
        device: ExecutionDevice,
        operators: dict[ComponentId, ConversionOperator],
        codec_ids: Optional[list[int]] = None,
        vendor: str = "",
        wire_profile: str = "",
    ):
        self._name = backend_name
        self._direction = direction
        self._device = device
        self._operators = dict(operators)
        self._vendor = vendor
        self._wire_profile = wire_profile
        ids = set(codec_ids or [])
        for op in self._operators.values():
            ids.update(getattr(op, "_registered_caps", None).codec_ids
                       if getattr(op, "_registered_caps", None) is not None
                       else op.describe().codec_ids)
        self._codec_ids = sorted(ids) or [RAW_CODEC_ID]

    @classmethod
    def from_required(
        cls,
        required: Sequence[CapabilityQuery],
        *,
        direction: Direction,
        device: ExecutionDevice,
        backend_name: str,
        codec_id: Optional[int] = None,
        vendor: str = "",
        component_operators: Optional[dict[str, str]] = None,
        wire_profile: str = "",
    ) -> "OperatorBackend":
        overrides = dict(component_operators or {})
        operators: dict[ComponentId, ConversionOperator] = {}
        ids: list[int] = []
        for req in required:
            if req.component in operators:
                continue
            comp_name = COMPONENT_NAME_BY_ID.get(req.component, "")
            op_name = overrides.get(comp_name, "")
            op = resolve_operator(
                query_from_capability(
                    req,
                    direction=direction,
                    device=device,
                    vendor=vendor,
                    name=op_name,
                    wire_profile=wire_profile,
                )
            )
            operators[req.component] = op
            ids.extend(_caps(op).codec_ids)
        return cls(
            backend_name=backend_name,
            direction=direction,
            device=device,
            operators=operators,
            codec_ids=([codec_id] if codec_id else ids),
            vendor=vendor,
            wire_profile=wire_profile,
        )

    def describe(self) -> CodecCaps:
        by_component: dict[ComponentId, ComponentCaps] = {}
        wire_profiles: list[str] = []
        max_frame = 0
        for component, op in self._operators.items():
            caps = _caps(op)
            comp = by_component.setdefault(
                component,
                ComponentCaps(
                    component=component,
                    conversions=[],
                    routes=[],
                ),
            )
            pair = DTypePair(
                src=caps.src,
                dst=caps.dst,
                quant_src=caps.quant_src,
                quant_dst=caps.quant_dst,
            )
            if not any(
                c.src == pair.src and c.dst == pair.dst
                and c.quant_src == pair.quant_src
                and c.quant_dst == pair.quant_dst
                for c in comp.conversions
            ):
                comp.conversions.append(pair)
            for route in caps.routes:
                if route not in comp.routes:
                    comp.routes.append(route)
            for profile in caps.wire_profiles:
                if profile not in wire_profiles:
                    wire_profiles.append(profile)
            max_frame = max(max_frame, int(caps.max_frame_bytes or 0))
        return CodecCaps(
            backend_name=self._name,
            direction=self._direction,
            device=self._device,
            codec_ids=list(self._codec_ids),
            wire_profiles=wire_profiles,
            components=list(by_component.values()),
            max_frame_bytes=max_frame or MAX_PAYLOAD_BYTES,
        )

    def codec_ids(self) -> set[int]:
        return set(self._codec_ids)

    def supports(self, spec, direction: Direction, device: ExecutionDevice) -> bool:
        return direction == self._direction and device == self._device

    def _operator_for(self, component: ComponentId) -> ConversionOperator:
        try:
            return self._operators[component]
        except KeyError:
            raise KeyError(
                f"backend {self._name!r} has no operator for component "
                f"{component.name} ({self._direction.name})"
            ) from None

    def plan_export(
        self, src_spec, descriptor: BlockDescriptor, target_caps
    ) -> ExportPlan:
        op = self._operator_for(descriptor.component)
        plan = op.plan_export(src_spec, descriptor)
        payload = int(plan.payload_bytes_upper or plan.payload_bytes)
        return ExportPlan(
            blocks=[
                BlockPlan(
                    block=descriptor,
                    dst_rank_shards=[],
                    payload_bytes=int(plan.payload_bytes),
                )
            ],
            scratch_bytes=int(plan.scratch_bytes),
            page_granularity=max(1, int(plan.page_granularity or 1)),
            payload_bytes_upper=payload,
        )

    def plan_import(self, descriptor: BlockDescriptor, payload_bytes: int) -> ExportPlan:
        op = self._operator_for(descriptor.component)
        plan = op.plan_import(descriptor, payload_bytes)
        return ExportPlan(
            blocks=[
                BlockPlan(
                    block=descriptor,
                    dst_rank_shards=[],
                    payload_bytes=int(plan.payload_bytes),
                )
            ],
            scratch_bytes=int(plan.scratch_bytes),
            page_granularity=max(1, int(plan.page_granularity or 1)),
            payload_bytes_upper=int(plan.payload_bytes_upper or plan.payload_bytes),
        )

    @staticmethod
    def _operator_plan(
        descriptor: BlockDescriptor, export_plan: ExportPlan
    ) -> OperatorPlan:
        block_plan = export_plan.blocks[0] if export_plan.blocks else None
        payload = (
            int(block_plan.payload_bytes)
            if block_plan is not None
            else int(export_plan.payload_bytes_upper)
        )
        return OperatorPlan(
            descriptor=descriptor,
            payload_bytes=payload,
            scratch_bytes=int(export_plan.scratch_bytes),
            page_granularity=int(export_plan.page_granularity or 1),
            payload_bytes_upper=int(export_plan.payload_bytes_upper or payload),
        )

    def export_async(self, src, plan: ExportPlan, payload_view, dependency) -> CodecHandle:
        descriptor = plan.blocks[0].block
        op = self._operator_for(descriptor.component)
        return op.export_async(
            src, self._operator_plan(descriptor, plan), payload_view, dependency
        )

    def import_async(
        self,
        block,
        descriptor: BlockDescriptor,
        plan: ExportPlan,
        dependency,
    ) -> CodecHandle:
        op = self._operator_for(descriptor.component)
        if isinstance(block, ImportBuffer):
            payload = block.payload
            dst = block.dst
        else:
            payload = block
            dst = None
        return op.import_async(
            payload, self._operator_plan(descriptor, plan), dst, dependency
        )

    def cancel(self, handle: CodecHandle) -> None:
        # Operator handles complete through their own callback; cancelling is
        # always safe because kernels check the handle before publishing.
        handle.cancel()

    def selfcheck(self) -> SelfCheckReport:
        details = []
        ok = True
        for component, op in self._operators.items():
            report = op.selfcheck()
            if not report.ok:
                ok = False
            details.append(f"{component.name}:{report.ok}({report.detail})")
        return SelfCheckReport(ok=ok, detail="; ".join(details))


def _caps(op: ConversionOperator) -> OperatorCaps:
    return getattr(op, "_registered_caps", None) or op.describe()


__all__ = [
    "COMPONENT_NAME_BY_ID",
    "OperatorBackend",
    "query_from_capability",
]
