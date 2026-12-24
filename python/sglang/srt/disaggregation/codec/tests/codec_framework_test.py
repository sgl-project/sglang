#!/usr/bin/env python3
"""Refactored codec framework tests (CPU, self-contained).

Covers YAML-derived decode parallelism/precision, operator registration and
selection, layer-wise planning, and the symmetric send->receive import
pipeline without requiring external model files or GPU hardware.
"""
import os
import sys
import tempfile

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."),
)

import yaml

from sglang.srt.disaggregation.codec.config import (
    DeploymentError,
    load_codec_config,
    resolve_transfer_mode,
)
from sglang.srt.disaggregation.codec.contract import load_pd_contract
from sglang.srt.disaggregation.codec.adapters import plan_chunk_frames
from sglang.srt.disaggregation.codec.adapters.base import apply_target_precision
from sglang.srt.disaggregation.codec.adapters.qwen3 import Qwen3Adapter
from sglang.srt.disaggregation.codec.operators import (
    ConversionOperator,
    OperatorBackend,
    OperatorCaps,
    OperatorPlan,
    OperatorQuery,
    list_operators,
    register_builtin_operators,
    register_operator,
    reset_operator_registry_for_tests,
    resolve_operator,
)
from sglang.srt.disaggregation.codec.pack import (
    FLAG_LAST,
    pack_envelope,
)
from sglang.srt.disaggregation.codec.receiver import (
    BufferImportTarget,
    CodecImportSession,
    EnvelopeError,
    decode_envelope,
)
from sglang.srt.disaggregation.codec.session import CodecSessionConfig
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
    ScalarType,
    SelfCheckReport,
    ShardRoute,
    reset_registry_for_tests,
    resolve_codec_backend,
)
from sglang.srt.disaggregation.codec.backends.mock import TEST_CODEC_ID

TEXT_CONFIG = {
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}
FAILS = []


def check(name, fn):
    try:
        fn()
        print("PASS", name)
    except Exception as exc:  # noqa: BLE001
        import traceback
        FAILS.append((name, exc))
        print("FAIL", name, "->", type(exc).__name__, exc)
        traceback.print_exc()


CONTRACT_DOC = {
    "schema_version": "1.0",
    "role": "prefill",
    "model": {"name": "tiny"},
    "service": {
        "parallel": {"dp": 1, "tp": 1, "ep": 1},
        "page_size": 2,
        "kv_cache_dtype": "bf16",
    },
    "handoff": {"ring_slots": {"plain_k": 8, "plain_v": 8}},
    "transfer": {
        "block_tokens": 8,
        "layers_per_group": 0,
        "min_message_bytes": 1,
        "max_message_bytes": 1024 * 1024,
        "mix_components": False,
        "mode": "layerwise",
    },
    "integrity": {"payload_crc32c": True},
    "decode": {
        "parallel": {"dp": 2, "tp": 4, "ep": 4},
        "page_size": 4,
        "kv_cache_dtype": "bf16",
        "components": {
            "plain_k": {"dtype": "fp16"},
            "plain_v": {"dtype": "bf16"},
        },
    },
    "conversion": {
        "is_converter": True,
        "vendor": "test_vendor",
        "operator": "test_op",
        "components": {
            "plain_k": {"dtype": "fp16", "axis": "token-major", "operator": "k_op"},
            "plain_v": {"dtype": "bf16", "axis": "token-major"},
        },
    },
}


def _write_yaml(doc):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(doc, f)
    f.close()
    return f.name


def t_yaml_decode_parallel_and_precision():
    path = _write_yaml(CONTRACT_DOC)
    contract = load_pd_contract(path)
    assert (contract.decode_dp, contract.decode_tp, contract.decode_ep) == (2, 4, 4)
    assert contract.decode_components["plain_k"].dtype == "fp16"
    assert contract.transfer_mode == "layerwise"
    assert contract.operator_vendor == "test_vendor"
    assert contract.component_operators["plain_k"] == "k_op"

    cfg = load_codec_config(path)
    assert cfg.decode_parallel.tp == 4 and cfg.decode_parallel.dp == 2
    assert cfg.components["plain_k"].dtype == "fp16"
    assert cfg.components["plain_v"].dtype == "bf16"
    assert cfg.transfer_mode == "layerwise"
    assert cfg.layers_per_group == 1
    assert cfg.operator_vendor == "test_vendor"
    assert cfg.component_operators["plain_k"] == "k_op"
    print("     decode parallel/precision/operator/mode parsed from YAML")


def t_decode_role_yaml():
    doc = {
        "schema_version": "1.0",
        "role": "decode",
        "model": {"name": "d"},
        "service": {
            "parallel": {"dp": 1, "tp": 8, "ep": 8},
            "page_size": 16,
            "kv_cache_dtype": "fp8_e4m3",
        },
        "conversion": {
            "is_converter": True,
            "components": {
                "c_KV": {"dtype": "bf16", "axis": "token-major"},
                "kda_state": {"dtype": "fp32", "axis": "head-major"},
            },
        },
    }
    path = _write_yaml(doc)
    cfg = load_codec_config(path)
    assert cfg.decode_parallel.tp == 8 and cfg.decode_parallel.ep == 8
    assert cfg.components["c_KV"].dtype == "bf16"
    assert cfg.components["kda_state"].dtype == "fp32"
    print("     standalone decode YAML parsed")


def t_transfer_mode_validation():
    assert resolve_transfer_mode("layer", 0) == ("layerwise", 1)
    assert resolve_transfer_mode("auto", 4) == ("chunk", 4)
    try:
        resolve_transfer_mode("chunk", 0)
    except DeploymentError:
        pass
    else:
        raise AssertionError("chunk mode without groups must fail")
    try:
        resolve_transfer_mode("bogus", 0)
    except DeploymentError:
        pass
    else:
        raise AssertionError("unknown mode must fail")
    print("     transfer mode normalization/fail-closed verified")


def t_adapter_precision_override():
    adapter = Qwen3Adapter()
    bf16 = adapter.components(TEXT_CONFIG, 1, native_page_size=2)
    k = next(s for s in bf16 if s.component == ComponentId.PLAIN_K)
    per_tok = 2 * 8 * 2  # heads * dim * bf16
    assert k.logical_per_token_bytes == per_tok
    fp32 = apply_target_precision(bf16, {"plain_k": "fp32", "plain_v": "bf16"})
    k32 = next(s for s in fp32 if s.component == ComponentId.PLAIN_K)
    v32 = next(s for s in fp32 if s.component == ComponentId.PLAIN_V)
    assert k32.logical_per_token_bytes == 2 * 8 * 4
    assert v32.logical_per_token_bytes == per_tok
    print("     adapter sizes follow YAML decode precision")


def t_layerwise_planning():
    adapter = Qwen3Adapter()
    msgs = plan_chunk_frames(
        adapter,
        TEXT_CONFIG,
        src_tp=1,
        dst_tp=1,
        position_start=0,
        position_end=8,
        last_chunk=True,
        epoch=1,
        codec_id=7,
        block_tokens=8,
        contract_hash=b"\x22" * 16,
        native_page_size=2,
        layers_per_group=1,
    )
    # 2 components x 4 layers, one layer per envelope
    assert len(msgs) == 8, len(msgs)
    assert all(m.descriptor.layer_count == 1 for m in msgs)
    assert all(int(m.descriptor.layer_id) != 0xFFFF for m in msgs)
    layers_k = sorted(
        int(m.descriptor.layer_id)
        for m in msgs
        if m.descriptor.component == ComponentId.PLAIN_K
    )
    assert layers_k == [0, 1, 2, 3]
    assert all(m.flags & FLAG_LAST for m in msgs)
    print("     layerwise emits one envelope per layer with real layer ids")


class _UpperOp(ConversionOperator):
    """Test vendor operator: byte-wise XOR by 0x5A in export/import."""

    def __init__(self, component=ComponentId.PLAIN_K, name="xor_op"):
        self._component = component
        self._name = name

    def describe(self):
        return OperatorCaps(
            name=self._name,
            vendor="test_vendor",
            component=self._component,
            directions=[Direction.EXPORT, Direction.IMPORT],
            devices=[ExecutionDevice.CPU],
            src=ScalarType.BF16,
            dst=ScalarType.BF16,
            routes=[ShardRoute.REPLICATE],
        )

    def export_async(self, src, plan, payload_view, dependency=None):
        h = CodecHandle("xor-export")
        try:
            data = bytes(src) if not isinstance(src, (bytes, bytearray, memoryview)) else src
            n = min(len(data), int(plan.payload_bytes))
            payload_view[:n] = bytes(b ^ 0x5A for b in data[:n])
            h.set_done(payload_bytes=n)
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def import_async(self, payload, plan, dst_view, dependency=None):
        h = CodecHandle("xor-import")
        try:
            n = int(plan.payload_bytes)
            data = bytes(payload[:n])
            out = bytes(b ^ 0x5A for b in data)
            if hasattr(dst_view, "write"):
                dst_view.write(out)
            else:
                dst_view[:n] = out
            h.set_done(payload_bytes=n)
        except Exception as exc:  # noqa: BLE001
            h.set_done(error=exc)
        return h

    def selfcheck(self):
        return SelfCheckReport(ok=True, detail="test xor")


def t_operator_registration_and_selection():
    reset_operator_registry_for_tests()
    register_builtin_operators()
    op = register_operator(_UpperOp(), replace=True)
    q = OperatorQuery(
        component=ComponentId.PLAIN_K,
        src=ScalarType.BF16,
        dst=ScalarType.BF16,
        direction=Direction.EXPORT,
        device=ExecutionDevice.CPU,
        vendor="test_vendor",
        name="xor_op",
    )
    assert isinstance(resolve_operator(q), _UpperOp)
    try:
        resolve_operator(
            OperatorQuery(
                component=ComponentId.PLAIN_K,
                src=ScalarType.BF16,
                dst=ScalarType.BF16,
                direction=Direction.EXPORT,
                device=ExecutionDevice.CPU,
                vendor="test_vendor",
                name="missing",
            )
        )
    except KeyError:
        pass
    else:
        raise AssertionError("missing operator name must fail")
    assert list_operators()
    print("     vendor operator registration and fail-closed selection work")


def t_send_receive_roundtrip_layerwise():
    """P export (mock XOR) -> PDW2 envelopes -> D import (mock XOR),
    layer by layer, out of order, with exact completion tracking."""
    reset_registry_for_tests()
    adapter = Qwen3Adapter()
    # Choose component dtypes = bf16 so mock backend's builtin caps match.
    cfg = CodecSessionConfig(
        model_profile="qwen3",
        page_size=2,
        block_tokens=8,
        transfer_mode="layerwise",
        layers_per_group=1,
        component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        decode_component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        dst_tp=1,
        src_tp=1,
    )
    export_backend = resolve_codec_backend(
        TEST_CODEC_ID, Direction.EXPORT, ExecutionDevice.CPU
    )
    import_backend = resolve_codec_backend(
        TEST_CODEC_ID, Direction.IMPORT, ExecutionDevice.CPU
    )
    msgs = plan_chunk_frames(
        adapter,
        TEXT_CONFIG,
        src_tp=1,
        dst_tp=1,
        position_start=0,
        position_end=8,
        last_chunk=True,
        epoch=1,
        codec_id=TEST_CODEC_ID,
        block_tokens=8,
        native_page_size=2,
        layers_per_group=1,
    )
    assert len(msgs) == 8
    envelopes = []
    sources = {}
    for m in msgs:
        n = m.payload_bytes
        src = bytes((i * 3 + m.descriptor.layer_id) % 251 for i in range(n))
        sources[(int(m.descriptor.layer_id), int(m.descriptor.component))] = src
        desc = m.descriptor
        spec = type("S", (), {"bytes": n, "page_granularity": 2})()
        plan = export_backend.plan_export(spec, desc, None)
        payload = bytearray(n)
        handle = export_backend.export_async(src, plan, memoryview(payload), None)
        assert handle.wait(5) and handle.error() is None, handle.error()
        envelopes.append(pack_envelope(desc, bytes(payload), flags=m.flags))

    target = BufferImportTarget()
    layers = []
    completed = []
    session = CodecImportSession(
        cfg,
        import_backend,
        target,
        expected_layers={
            ComponentId.PLAIN_K: (0, 1, 2, 3),
            ComponentId.PLAIN_V: (0, 1, 2, 3),
        },
        on_layer=lambda d: layers.append((int(d.component), int(d.layer_id))),
        on_complete=lambda rid: completed.append(rid),
    )
    # Deliver out of order to prove independent per-layer import/completion.
    for env in reversed(envelopes):
        assert session.accept_envelope(env)
    assert len(layers) == 8
    assert completed == [0], completed
    assert session.received_layers(0, ComponentId.PLAIN_K) == {0, 1, 2, 3}
    for m in msgs:
        key = BufferImportTarget.key(m.descriptor)
        assert bytes(target.buffers[key]) == sources[
            (int(m.descriptor.layer_id), int(m.descriptor.component))
        ]
    print("     out-of-order layerwise send->receive roundtrip verified")



def t_receive_rejects_corruption():
    import sglang.srt.disaggregation.codec.pack as pack

    desc = BlockDescriptor(
        layer_id=0,
        component=ComponentId.PLAIN_K,
        position_start=0,
        position_end=8,
        valid_len=8,
        epoch=1,
        codec_id=TEST_CODEC_ID,
        contract_hash=b"\x33" * 16,
        page_tokens=8,
        page_first=0,
        n_pages=1,
    )
    env = bytearray(pack_envelope(desc, b"hello123", flags=pack.FLAG_PAYLOAD_CRC))
    # payload tamper detected via CRC
    env[-1] ^= 0xFF
    try:
        decode_envelope(env, expected_contract_hash=b"\x33" * 16)
    except ValueError as exc:
        assert "CRC" in str(exc), exc
    else:
        raise AssertionError("tampered payload accepted")
    # contract hash mismatch detected
    env2 = pack_envelope(desc, b"hello123", flags=pack.FLAG_PAYLOAD_CRC)
    try:
        decode_envelope(env2, expected_contract_hash=b"\x44" * 16)
    except EnvelopeError:
        pass
    else:
        raise AssertionError("contract hash mismatch accepted")
    print("     receive rejects corrupted payload and contract mismatch")


def t_operator_backend_roundtrip():
    reset_operator_registry_for_tests()
    register_builtin_operators()
    register_operator(_UpperOp(ComponentId.PLAIN_K, "xor_op"), replace=True)
    register_operator(_UpperOp(ComponentId.PLAIN_V, "xor_op"), replace=True)
    required = (
        CapabilityQuery(
            component=ComponentId.PLAIN_K,
            src=ScalarType.BF16,
            dst=ScalarType.BF16,
            route=ShardRoute.REPLICATE,
        ),
        CapabilityQuery(
            component=ComponentId.PLAIN_V,
            src=ScalarType.BF16,
            dst=ScalarType.BF16,
            route=ShardRoute.REPLICATE,
        ),
    )
    exp_backend = OperatorBackend.from_required(
        required,
        direction=Direction.EXPORT,
        device=ExecutionDevice.CPU,
        backend_name="test_vendor_export",
        vendor="test_vendor",
    )
    imp_backend = OperatorBackend.from_required(
        required,
        direction=Direction.IMPORT,
        device=ExecutionDevice.CPU,
        backend_name="test_vendor_import",
        vendor="test_vendor",
    )
    caps = exp_backend.describe()
    assert caps.backend_name == "test_vendor_export"
    assert {c.component for c in caps.components} == {
        ComponentId.PLAIN_K,
        ComponentId.PLAIN_V,
    }
    desc = BlockDescriptor(
        layer_id=2,
        component=ComponentId.PLAIN_K,
        position_start=0,
        position_end=8,
        valid_len=8,
        epoch=1,
        codec_id=7,
        page_tokens=8,
        page_first=0,
        n_pages=1,
    )
    src = bytes(range(16))
    spec = type("S", (), {"bytes": len(src), "page_granularity": 2})()
    plan = exp_backend.plan_export(spec, desc, None)
    payload = bytearray(len(src))
    h = exp_backend.export_async(src, plan, memoryview(payload), None)
    assert h.wait(5) and h.error() is None, h.error()
    assert bytes(payload) == bytes(b ^ 0x5A for b in src)
    dst = bytearray(len(src))
    import_plan = imp_backend.plan_import(desc, len(src))
    h2 = imp_backend.import_async(
        ImportBuffer(memoryview(payload), dst=memoryview(dst), descriptor=desc),
        desc,
        import_plan,
        None,
    )
    assert h2.wait(5) and h2.error() is None, h2.error()
    assert bytes(dst) == src
    print("     operator backend export/import roundtrip via vendor selection")


def t_session_with_operator_backend():
    """Framework session selects vendor operators from YAML config."""
    from sglang.srt.disaggregation.codec.session import CodecSession

    reset_operator_registry_for_tests()
    register_builtin_operators()
    register_operator(_UpperOp(ComponentId.PLAIN_K, "xor_op"), replace=True)
    register_operator(_UpperOp(ComponentId.PLAIN_V, "xor_op"), replace=True)
    cfg = CodecSessionConfig(
        model_profile="qwen3",
        backend_device="cpu",
        device="cpu",
        page_size=2,
        block_tokens=8,
        chunk_tokens=8,
        layers_per_group=1,
        transfer_mode="layerwise",
        ring_slots={"plain_k": 8, "plain_v": 8},
        num_slots=8,
        component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        decode_component_dtypes={"plain_k": "bf16", "plain_v": "bf16"},
        operator_vendor="test_vendor",
        operator_name="xor_op",
        src_tp=1,
        dst_tp=1,
    )
    session = CodecSession.create(cfg, TEXT_CONFIG)
    assert isinstance(session.backend, OperatorBackend)
    msgs = session.plan_chunk(0, 8, last_chunk=True, epoch=1, src_rank=0)
    assert len(msgs) == 8
    packed = session.pack_chunk(msgs)
    assert len(packed) == 8
    assert all(m.descriptor.layer_count == 1 for m in packed)
    print("     CodecSession selects operator backend and plans layerwise")


def t_receive_session_from_yaml():
    reset_operator_registry_for_tests()
    register_builtin_operators()
    register_operator(_UpperOp(ComponentId.PLAIN_K, "xor_op"), replace=True)
    register_operator(_UpperOp(ComponentId.PLAIN_V, "xor_op"), replace=True)
    doc = {
        "schema_version": "1.0",
        "role": "decode",
        "model": {"name": "tiny"},
        "service": {
            "parallel": {"dp": 1, "tp": 1, "ep": 1},
            "page_size": 2,
            "kv_cache_dtype": "bf16",
        },
        "transfer": {
            "block_tokens": 8,
            "layers_per_group": 1,
            "mode": "layerwise",
            "min_message_bytes": 1,
            "max_message_bytes": 1024 * 1024,
            "mix_components": False,
        },
        "conversion": {
            "is_converter": True,
            "vendor": "test_vendor",
            "components": {
                "plain_k": {"dtype": "bf16", "axis": "token-major"},
                "plain_v": {"dtype": "bf16", "axis": "token-major"},
            },
        },
    }
    path = _write_yaml(doc)
    target = BufferImportTarget()
    session = CodecImportSession.from_yaml(
        path,
        Qwen3Adapter(),
        TEXT_CONFIG,
        target,
        device=ExecutionDevice.CPU,
    )
    assert isinstance(session.backend, OperatorBackend)
    assert session.expected_layers == {
        ComponentId.PLAIN_K: (0, 1, 2, 3),
        ComponentId.PLAIN_V: (0, 1, 2, 3),
    }
    # Build one layer envelope through the registered operator backend.
    desc = BlockDescriptor(
        layer_id=1,
        component=ComponentId.PLAIN_K,
        position_start=0,
        position_end=8,
        valid_len=8,
        epoch=1,
        codec_id=7,
        page_tokens=8,
        page_first=0,
        n_pages=1,
    )
    payload = bytes(b ^ 0x5A for b in bytes(range(16)))
    env = pack_envelope(desc, payload, flags=FLAG_LAST)
    assert session.accept_envelope(env)
    assert session.received_layers(0, ComponentId.PLAIN_K) == {1}
    key = BufferImportTarget.key(desc)
    assert bytes(target.buffers[key]) == bytes(range(16))
    print("     decode import session assembled from YAML")


def main():
    tests = [
        ("yaml decode parallel/precision", t_yaml_decode_parallel_and_precision),
        ("decode role yaml", t_decode_role_yaml),
        ("transfer modes", t_transfer_mode_validation),
        ("adapter precision", t_adapter_precision_override),
        ("layerwise planning", t_layerwise_planning),
        ("operator registry", t_operator_registration_and_selection),
        ("send/receive layerwise", t_send_receive_roundtrip_layerwise),
        ("receive validation", t_receive_rejects_corruption),
        ("operator backend roundtrip", t_operator_backend_roundtrip),
        ("session operator backend", t_session_with_operator_backend),
        ("receive session from YAML", t_receive_session_from_yaml),
    ]
    for name, fn in tests:
        check(name, fn)
    print()
    print("VERDICT:", "FAIL" if FAILS else f"PASS ({len(tests)}/{len(tests)})")
    if FAILS:
        for name, exc in FAILS:
            print(" -", name, ":", type(exc).__name__, exc)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
