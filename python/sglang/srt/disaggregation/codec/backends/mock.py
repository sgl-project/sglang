"""TEST_CODEC_V0: reversible mock backend for V1.1 acceptance.

Round-trip identity is the contract: export XORs every payload byte with
MOCK_KEY, import XORs again, so export->import reproduces the native bytes
exactly. It exists to exercise the SPI, registry, envelope, staging and
completion paths without any real conversion kernel; it makes no claim about
numeric fidelity. Colleagues' real backends (cuda_e4m3, tx82_n3d) replace it
behind the same SPI.
"""

from __future__ import annotations

from sglang.srt.disaggregation.codec.pack import MAX_PAYLOAD_BYTES
from sglang.srt.disaggregation.codec.spi import (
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

MOCK_KEY = 0xA5
TEST_CODEC_ID = 1


def _xor_inplace(view) -> None:
    # Staging views arrive as bytearray, memoryview, or numpy arrays;
    # vectorize instead of per-byte indexing (per-byte is both slow and
    # dtype-fragile across view kinds).
    import numpy as np

    arr = np.asarray(view)
    arr ^= np.uint8(MOCK_KEY)


class TestCodecBackend(CodecBackend):
    """One instance per direction; both directions share the XOR symmetry."""

    def __init__(self, direction: Direction = Direction.EXPORT):
        self._direction = direction

    def describe(self) -> CodecCaps:
        return CodecCaps(
            backend_name="TEST_CODEC_V0",
            direction=self._direction,
            device=ExecutionDevice.CPU,
            codec_ids=[TEST_CODEC_ID],
            # Byte-level reversible transform: identity conversions only.
            components=builtin_component_caps(),
            max_frame_bytes=MAX_PAYLOAD_BYTES,
        )

    def codec_ids(self) -> set[int]:
        return {TEST_CODEC_ID}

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
        handle = CodecHandle(f"TEST export layer={plan.blocks[0].block.layer_id}")
        try:
            # tail frames carry less than the full slot; write only the
            # payload, leave the rest of the slot untouched
            payload_view[:len(src)] = src
            _xor_inplace(payload_view[:len(src)])
            handle.set_done(payload_bytes=len(src))
        except Exception as exc:  # noqa: BLE001 - reported via handle
            handle.set_done(error=exc)
        return handle

    def import_async(self, block, descriptor: BlockDescriptor, plan: ExportPlan,
                     dependency) -> CodecHandle:
        # Inverse of export: XOR is self-inverse. block is the wire buffer
        # (or an ImportBuffer carrying the destination view).
        handle = CodecHandle(f"TEST import layer={descriptor.layer_id}")
        try:
            if isinstance(block, ImportBuffer):
                payload = bytearray(block.payload)
                _xor_inplace(payload)
                if block.dst is not None:
                    nbytes = int(plan.blocks[0].payload_bytes if plan.blocks else len(payload))
                    dst = block.dst
                    if hasattr(dst, "write"):
                        dst.write(bytes(payload)[:nbytes])
                    else:
                        dst[:nbytes] = payload[:nbytes]
            else:
                _xor_inplace(block)
            handle.set_done()
        except Exception as exc:  # noqa: BLE001 - reported via handle
            handle.set_done(error=exc)
        return handle

    def cancel(self, handle: CodecHandle) -> None:
        pass

    def selfcheck(self) -> SelfCheckReport:
        try:
            src = bytes(range(256)) * 3
            wire = bytearray(src)
            _xor_inplace(wire)
            assert wire != src, "mock transform must change bytes"
            _xor_inplace(wire)
            assert wire == src, "mock transform must round-trip"
            return SelfCheckReport(ok=True, detail="round-trip identity verified")
        except AssertionError as exc:
            return SelfCheckReport(ok=False, detail=str(exc))
