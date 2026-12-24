"""RAW_V0: framework built-in pass-through backend.

The degenerate contract: payload = native bytes verbatim, no conversion. It
serves two roles - (1) V1.0 acceptance: the codec plumbing must not change
native-path behavior; (2) fallback when bootstrap negotiation finds no shared
conversion backend. Runs on CPU views; completion is immediate by construction.
"""

from __future__ import annotations

from sglang.srt.disaggregation.codec.pack import MAX_PAYLOAD_BYTES
from sglang.srt.disaggregation.codec.spi import (
    RAW_CODEC_ID,
    BlockDescriptor,
    BlockPlan,
    CodecBackend,
    CodecCaps,
    CodecHandle,
    Direction,
    ExecutionDevice,
    ExportPlan,
    ImportBuffer,
    SelfCheckReport,
    builtin_component_caps,
)


class RawBackend(CodecBackend):
    def __init__(self, direction: Direction = Direction.EXPORT):
        self._direction = direction

    def describe(self) -> CodecCaps:
        return CodecCaps(
            backend_name="RAW_V0",
            direction=self._direction,
            device=ExecutionDevice.CPU,
            codec_ids=[RAW_CODEC_ID],
            # Pass-through: identity conversions only, any route.
            components=builtin_component_caps(),
            max_frame_bytes=MAX_PAYLOAD_BYTES,
        )

    def codec_ids(self) -> set[int]:
        return {RAW_CODEC_ID}

    def supports(self, spec, direction: Direction, device: ExecutionDevice) -> bool:
        return direction == self._direction

    def plan_export(self, src_spec, descriptor: BlockDescriptor, target_caps) -> ExportPlan:
        n = src_spec.bytes
        return ExportPlan(
            blocks=[BlockPlan(block=descriptor, dst_rank_shards=[], payload_bytes=n)],
            scratch_bytes=0,
            page_granularity=src_spec.page_granularity,
            payload_bytes_upper=n,
        )

    def export_async(self, src, plan: ExportPlan, payload_view, dependency) -> CodecHandle:
        # Pass-through: copy the native bytes into the payload view as-is.
        handle = CodecHandle(f"RAW export layer={plan.blocks[0].block.layer_id}")
        try:
            payload_view[:len(src)] = src
            handle.set_done(payload_bytes=len(src))
        except Exception as exc:  # noqa: BLE001 - reported via handle, not raised
            handle.set_done(error=exc)
        return handle

    def import_async(self, block, descriptor: BlockDescriptor, plan: ExportPlan,
                     dependency) -> CodecHandle:
        handle = CodecHandle(f"RAW import layer={descriptor.layer_id}")
        try:
            if isinstance(block, ImportBuffer) and block.dst is not None:
                nbytes = int(plan.blocks[0].payload_bytes if plan.blocks else len(block.payload))
                dst = block.dst
                if hasattr(dst, "write"):
                    dst.write(bytes(block.payload)[:nbytes])
                else:
                    dst[:nbytes] = block.payload[:nbytes]
            handle.set_done()
        except Exception as exc:  # noqa: BLE001
            handle.set_done(error=exc)
        return handle

    def cancel(self, handle: CodecHandle) -> None:
        # Pass-through completes synchronously; nothing in flight to cancel.
        pass

    def selfcheck(self) -> SelfCheckReport:
        return SelfCheckReport(ok=True, detail="RAW_V0 pass-through")
