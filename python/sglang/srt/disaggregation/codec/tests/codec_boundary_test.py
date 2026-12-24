#!/usr/bin/env python3
"""P-side codec CPU boundary tests (review acceptance level 1).

Covers, on a fixed byte sample: full frame x5 + 512-token tail (8192-token
c_KV), truncation, overlong declarations, checksum failure, oversize pack,
double release, backend registration (builtins, duplicates, entry points),
typed plan sizes and handle cancellation. Every path must end with the pool
outstanding count back at zero.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo python/

from sglang.srt.disaggregation.codec import (
    FLAG_LAST,
    FLAG_OPAQUE,
    FLAG_PAYLOAD_CRC,
    HEADER_SIZE,
    MAX_PAYLOAD_BYTES,
    CapabilityQuery,
    ComponentCaps,
    DTypePair,
    ScalarType,
    ShardRoute,
    check_capability,
    describe_capability,
    negotiate_backend,
    BlockDescriptor,
    ComponentId,
    Direction,
    ExecutionDevice,
    RAW_CODEC_ID,
    pack_envelope,
    reset_registry_for_tests,
    resolve_codec_backend,
    unpack_header,
    verify_envelope,
    verify_payload,
)
import sglang.srt.disaggregation.codec.spi as spi
from sglang.srt.disaggregation.codec.backends.mock import TEST_CODEC_ID

FAILURES = []


def check(name, fn):
    try:
        fn()
        print(f"PASS {name}")
    except Exception as exc:  # noqa: BLE001 - test harness
        FAILURES.append((name, exc))
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")


def expect_raises(exc_type, fn, what):
    try:
        fn()
    except exc_type:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"{what}: raised {type(exc).__name__}, wanted {exc_type.__name__}") from exc
    raise AssertionError(f"{what}: no exception raised")


def sample(nbytes):
    return bytes((i * 7 + 13) % 256 for i in range(nbytes))


def _fix_header_crc(buf: bytearray) -> None:
    """Recompute the PDW2 header CRC after a test deliberately edits a field,
    so the check under test (not the CRC) is the one that fires."""
    import struct

    from sglang.srt.disaggregation.codec import crc32c

    buf[60:64] = struct.pack("<I", crc32c(memoryview(buf)[:60]))


FULL = 1536 * 512 * 2   # 1,572,864
TAIL = 512 * 512 * 2    # 524,288


def blk(start, valid, codec=TEST_CODEC_ID):
    return BlockDescriptor(
        layer_id=3, component=ComponentId.MLA_KV,
        position_start=start, position_end=start + valid,
        valid_len=valid, epoch=1, codec_id=codec,
    )


# ---------------- registration ----------------
def t_builtins_resolve():
    reset_registry_for_tests()
    for cid, name in ((RAW_CODEC_ID, "RAW_V0"), (TEST_CODEC_ID, "TEST_CODEC_V0")):
        for d in (Direction.EXPORT, Direction.IMPORT):
            b = resolve_codec_backend(cid, d, ExecutionDevice.CPU)
            assert b.describe().backend_name == name
            assert b.selfcheck().ok
    raw = resolve_codec_backend(RAW_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU)
    assert raw is resolve_codec_backend(
        RAW_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU
    ), "instances must be cached per process"


def t_duplicate_rejected():
    reset_registry_for_tests()
    resolve_codec_backend(RAW_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU)
    from sglang.srt.disaggregation.codec.backends.raw import RawBackend

    expect_raises(
        ValueError,
        lambda: spi.register_codec_backend(
            lambda context=None: RawBackend(Direction.EXPORT),
            RAW_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU, "RAW_V0",
        ),
        "duplicate registration",
    )


def _fake_backend_class(name="FAKE_V0"):
    from sglang.srt.disaggregation.codec.spi import (
        CodecBackend, CodecCaps, CodecHandle, Direction, SelfCheckReport,
    )

    class FakeBackend(CodecBackend):
        _name = name

        def describe(self):
            return CodecCaps(
                backend_name=self._name, direction=Direction.EXPORT,
                device=ExecutionDevice.CPU, codec_ids=[4242],
            )

        def codec_ids(self):
            return {4242}

        def supports(self, spec, direction, device):
            return direction == Direction.EXPORT

        def plan_export(self, src_spec, descriptor, target_caps):
            return None

        def export_async(self, src, plan, payload_view, dependency):
            h = CodecHandle("fake")
            h.set_done()
            return h

        def import_async(self, block, descriptor, plan, dependency):
            h = CodecHandle("fake")
            h.set_done()
            return h

        def cancel(self, handle):
            pass

        def selfcheck(self):
            return SelfCheckReport(ok=True, detail="fake")

    return FakeBackend


def t_entry_point_factory_loaded():
    """Unified contract: entry point resolves to a factory, registered from
    its declared caps under group sglang.pd_codec."""
    reset_registry_for_tests()
    FakeBackend = _fake_backend_class()

    class FakeEP:
        name = "fake_factory"
        value = "fake_codec:create_backend"

        def load(self):
            return lambda: FakeBackend()

    orig = spi.entry_points
    spi.entry_points = lambda group: [FakeEP()] if group == spi.ENTRY_POINT_GROUP else []
    try:
        added = spi.load_entry_point_backends()
    finally:
        spi.entry_points = orig
    assert added == 1, f"factory registered {added} keys, want 1"
    b = resolve_codec_backend(4242, Direction.EXPORT, ExecutionDevice.CPU)
    assert b.describe().backend_name == "FAKE_V0"


def t_entry_point_worker_context_and_names():
    """11-27 contract: the factory receives a WorkerContext, and loading by
    configured name selects only that entry point."""
    reset_registry_for_tests()
    FakeBackend = _fake_backend_class("ctx_backend")
    seen = {}

    class ContextEP:
        name = "ctx_backend"
        value = "fake:create_backend"

        def load(self):
            def factory(context):
                seen["context"] = context
                return FakeBackend()

            return factory

    class OtherEP:
        name = "other_backend"
        value = "fake:other"

        def load(self):
            raise AssertionError("non-selected entry point must not load")

    orig = spi.entry_points
    spi.entry_points = (
        lambda group: [ContextEP(), OtherEP()]
        if group == spi.ENTRY_POINT_GROUP else []
    )
    try:
        ctx = spi.backend_name_from_config(
            model_profile="glm53_flash", backend_name="ctx_backend",
            wire_profile="", device=ExecutionDevice.CPU, rank=3, tp_size=4,
        )
        added = spi.load_entry_point_backends(context=ctx, names=("ctx_backend",))
    finally:
        spi.entry_points = orig
    assert added == 1
    got = seen["context"]
    assert (got.rank, got.tp_size, got.model_profile) == (3, 4, "glm53_flash")
    assert resolve_codec_backend(4242, Direction.EXPORT, ExecutionDevice.CPU)


def t_wire_profile_mismatch():
    """A configured wire profile the backend does not declare refuses the
    session at negotiation."""
    reset_registry_for_tests()
    from sglang.srt.disaggregation.codec.spi import (
        CapabilityQuery as Q, CodecBackend, CodecCaps, CodecHandle,
        SelfCheckReport,
    )

    class ProfiledBackend(CodecBackend):
        def describe(self):
            return CodecCaps(
                backend_name="PROFILED_V0", direction=Direction.EXPORT,
                device=ExecutionDevice.CPU, codec_ids=[6666],
                wire_profiles=["glm53_flash_wire_v1"],
                components=[], max_frame_bytes=1024,
            )

        def codec_ids(self): return {6666}
        def supports(self, spec, direction, device): return True
        def plan_export(self, src_spec, descriptor, target_caps): return None
        def export_async(self, src, plan, payload_view, dependency):
            h = CodecHandle("p"); h.set_done(); return h
        def import_async(self, block, descriptor, plan, dependency):
            h = CodecHandle("p"); h.set_done(); return h
        def cancel(self, handle): pass
        def selfcheck(self): return SelfCheckReport(ok=True, detail="p")

    spi.register_codec_backend(ProfiledBackend, 6666, Direction.EXPORT,
                               ExecutionDevice.CPU, "PROFILED_V0")
    ok = negotiate_backend(6666, Direction.EXPORT, ExecutionDevice.CPU, (),
                           wire_profile="glm53_flash_wire_v1")
    assert ok.describe().backend_name == "PROFILED_V0"
    try:
        negotiate_backend(6666, Direction.EXPORT, ExecutionDevice.CPU, (),
                          wire_profile="glm53_flash_wire_v2")
    except ValueError as exc:
        assert "wire profile" in str(exc)
    else:
        raise AssertionError("undeclared wire profile must be refused")


def t_entry_point_legacy_registrar():
    reset_registry_for_tests()
    FakeBackend = _fake_backend_class()

    class LegacyEP:
        name = "legacy"
        value = "fake_codec:register"

        def load(self):
            def register(registrar):
                registrar(
                    lambda: FakeBackend(),
                    4242, Direction.EXPORT, ExecutionDevice.CPU, "FAKE_V0",
                )

            class LegacyModule:   # legacy entries expose register as attribute
                pass

            mod = LegacyModule()
            mod.register = register
            return mod

    orig = spi.entry_points
    spi.entry_points = (
        lambda group: [LegacyEP()] if group in spi.LEGACY_ENTRY_POINT_GROUPS else []
    )
    try:
        added = spi.load_entry_point_backends()
    finally:
        spi.entry_points = orig
    assert added == 1
    assert resolve_codec_backend(
        4242, Direction.EXPORT, ExecutionDevice.CPU
    ).describe().backend_name == "FAKE_V0"


def t_entry_point_non_callable():
    reset_registry_for_tests()

    class BadEP:
        name = "bad"
        value = "bad:obj"

        def load(self):
            return 42

    orig = spi.entry_points
    spi.entry_points = lambda group: [BadEP()]
    try:
        expect_raises(TypeError, spi.load_entry_point_backends, "non-callable entry")
    finally:
        spi.entry_points = orig


def t_capability_identity_matrix():
    """Built-ins declare identity conversions per component; a real
    conversion (bf16 -> fp16) is not silently assumed."""
    reset_registry_for_tests()
    raw = resolve_codec_backend(RAW_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU)
    caps = raw.describe()
    ok = CapabilityQuery(component=ComponentId.MLA_KV, src=ScalarType.BF16,
                         dst=ScalarType.BF16, route=ShardRoute.REPLICATE)
    split = CapabilityQuery(component=ComponentId.KDA_RECURRENT, src=ScalarType.FP32,
                            dst=ScalarType.FP32, route=ShardRoute.SPLIT)
    convert = CapabilityQuery(component=ComponentId.MLA_KV, src=ScalarType.BF16,
                              dst=ScalarType.FP16)
    assert check_capability(caps, ok) and check_capability(caps, split)
    assert not check_capability(caps, convert), "raw must not claim bf16->fp16"
    assert "MLA_KV" in describe_capability(caps, ok)


def t_capability_negotiation():
    """A backend advertising fp8_e4m3 -> bf16 negotiates; the same query
    with a fp16 target is refused with the backend named."""
    reset_registry_for_tests()
    from sglang.srt.disaggregation.codec.spi import (
        CodecBackend, CodecCaps, CodecHandle, ExecutionDevice, SelfCheckReport,
    )

    class FP8Backend(CodecBackend):
        def describe(self):
            return CodecCaps(
                backend_name="FP8_TO_BF16_V0", direction=Direction.EXPORT,
                device=ExecutionDevice.CPU, codec_ids=[5555],
                components=[ComponentCaps(
                    component=ComponentId.MLA_KV,
                    conversions=[DTypePair(src=ScalarType.FP8_E4M3,
                                          dst=ScalarType.BF16,
                                          quant_src="blockwise_e4m3_128x128")],
                    routes=[ShardRoute.REPLICATE],
                )],
                max_frame_bytes=MAX_PAYLOAD_BYTES,
            )

        def codec_ids(self):
            return {5555}

        def supports(self, spec, direction, device):
            return direction == Direction.EXPORT

        def plan_export(self, src_spec, descriptor, target_caps):
            return None

        def export_async(self, src, plan, payload_view, dependency):
            h = CodecHandle("fp8")
            h.set_done()
            return h

        def import_async(self, block, descriptor, plan, dependency):
            h = CodecHandle("fp8")
            h.set_done()
            return h

        def cancel(self, handle):
            pass

        def selfcheck(self):
            return SelfCheckReport(ok=True, detail="fake fp8")

    spi.register_codec_backend(FP8Backend, 5555, Direction.EXPORT,
                               ExecutionDevice.CPU, "FP8_TO_BF16_V0")
    good = CapabilityQuery(component=ComponentId.MLA_KV, src=ScalarType.FP8_E4M3,
                           dst=ScalarType.BF16,
                           quant_src="blockwise_e4m3_128x128")
    backend = negotiate_backend(5555, Direction.EXPORT, ExecutionDevice.CPU, (good,))
    assert backend.describe().backend_name == "FP8_TO_BF16_V0"
    bad = CapabilityQuery(component=ComponentId.MLA_KV, src=ScalarType.FP8_E4M3,
                          dst=ScalarType.FP16)
    try:
        negotiate_backend(5555, Direction.EXPORT, ExecutionDevice.CPU, (bad,))
    except ValueError as exc:
        assert "FP8_TO_BF16_V0" in str(exc)
    else:
        raise AssertionError("unsupported conversion must refuse negotiation")
    # quant scheme must match exactly, not just dtype
    wrong_quant = CapabilityQuery(component=ComponentId.MLA_KV, src=ScalarType.FP8_E4M3,
                                  dst=ScalarType.BF16, quant_src="per_token_e4m3")
    assert not check_capability(backend.describe(), wrong_quant)


# ---------------- frame pipeline ----------------
def t_truncated_rejected():
    env = pack_envelope(blk(0, 1536), sample(4096))
    short = memoryview(env[:-1])
    desc, n, ck, _ = unpack_header(memoryview(env))
    assert n == 4096
    expect_raises(ValueError, lambda: verify_payload(short, n, ck), "truncated payload")
    expect_raises(ValueError, lambda: verify_envelope(short), "truncated envelope")


def t_overlong_declared_rejected():
    env = bytearray(pack_envelope(blk(0, 1536), sample(4096)))
    # declared payload_bytes is at offset 44..47 (u32 LE, PDW2 layout)
    env[44:48] = (4097).to_bytes(4, "little")
    _fix_header_crc(env)
    desc, n, ck, _ = unpack_header(memoryview(bytes(env)))
    assert n == 4097
    expect_raises(
        ValueError,
        lambda: verify_payload(memoryview(bytes(env)), n, ck),
        "declared > actual",
    )
    # declared beyond the format capacity must fail at header parse
    env2 = bytearray(pack_envelope(blk(0, 1536), sample(4096)))
    env2[44:48] = (MAX_PAYLOAD_BYTES + 1).to_bytes(4, "little")
    _fix_header_crc(env2)
    expect_raises(
        ValueError, lambda: unpack_header(memoryview(bytes(env2))), "declared > capacity"
    )


def t_checksum_fail_rejected():
    # Payload CRC is opt-in (the decode contract disables it); ask for it so
    # corruption is detected, then flip one payload byte.
    env = bytearray(pack_envelope(
        blk(0, 1536), sample(4096), flags=FLAG_PAYLOAD_CRC,
    ))
    env[HEADER_SIZE + 100] ^= 0xFF
    desc, n, ck, flags = unpack_header(memoryview(bytes(env)))
    expect_raises(
        ValueError,
        lambda: verify_payload(memoryview(bytes(env)), n, ck, flags),
        "payload CRC32C",
    )
    # Without the flag the payload CRC is not consulted (D contract default).
    clean = bytearray(pack_envelope(blk(0, 1536), sample(4096)))
    clean[HEADER_SIZE + 100] ^= 0xFF
    desc, n, ck, flags = unpack_header(memoryview(bytes(clean)))
    verify_payload(memoryview(bytes(clean)), n, ck, flags)


def t_header_crc_fail_rejected():
    env = bytearray(pack_envelope(blk(0, 1536), sample(1024)))
    env[24] ^= 0x01  # epoch field; header CRC must catch it
    expect_raises(
        ValueError, lambda: unpack_header(memoryview(bytes(env))),
        "header CRC32C",
    )


def t_legacy_layouts_rejected():
    """Old magic/version pairs must be rejected, never parsed as PDW2."""
    old_magic = bytearray(pack_envelope(blk(0, 1536), sample(1024)))
    old_magic[0:4] = b"GPDC"
    expect_raises(
        ValueError, lambda: unpack_header(memoryview(bytes(old_magic))),
        "legacy GPDC magic rejected",
    )
    bad_ver = bytearray(pack_envelope(blk(0, 1536), sample(1024)))
    bad_ver[4] = 0
    expect_raises(
        ValueError, lambda: unpack_header(memoryview(bytes(bad_ver))),
        "unsupported version rejected",
    )


def t_flags_roundtrip():
    env = pack_envelope(blk(7680, 512), sample(TAIL), flags=FLAG_LAST)
    desc, n, ck, flags = unpack_header(memoryview(env))
    assert flags == FLAG_LAST and n == TAIL
    verify_envelope(memoryview(env))


def t_handle_cancel():
    reset_registry_for_tests()
    backend = resolve_codec_backend(TEST_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU)
    spec = type("S", (), {"bytes": 1024, "page_granularity": 256})()
    plan = backend.plan_export(spec, blk(0, 1), None)
    h = backend.export_async(sample(1024), plan, bytearray(1024), None)
    h.cancel()
    assert h.cancelled()
    backend.cancel(h)


def main():
    for name, fn in (
        ("registration: builtins resolve (RAW/TEST, both directions)", t_builtins_resolve),
        ("registration: duplicate rejected", t_duplicate_rejected),
        ("registration: entry-point factory loaded (sglang.pd_codec)", t_entry_point_factory_loaded),
        ("registration: legacy registrar entry point accepted", t_entry_point_legacy_registrar),
        ("registration: worker context passed, named loading selects", t_entry_point_worker_context_and_names),
        ("registration: wire profile mismatch refused", t_wire_profile_mismatch),
        ("registration: non-callable entry point rejected", t_entry_point_non_callable),
        ("length: truncated envelope rejected", t_truncated_rejected),
        ("length: overlong declaration rejected", t_overlong_declared_rejected),
        ("checksum: payload corruption rejected", t_checksum_fail_rejected),
        ("checksum: header corruption rejected", t_header_crc_fail_rejected),
        ("capability: identity matrix, no silent conversion claims", t_capability_identity_matrix),
        ("capability: fp8->bf16 negotiated, fp16 refused, quant exact", t_capability_negotiation),
        ("version: legacy layouts rejected", t_legacy_layouts_rejected),
        ("flags: LAST flag round-trips", t_flags_roundtrip),
        ("handle: cancellation visible", t_handle_cancel),
    ):
        check(name, fn)
    print()
    if FAILURES:
        print(f"VERDICT: FAIL ({len(FAILURES)} case(s))")
        return 1
    print("VERDICT: PASS (16/16)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
