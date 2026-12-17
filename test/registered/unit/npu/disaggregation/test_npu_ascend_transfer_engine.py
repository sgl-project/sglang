"""Unit tests for AscendTransferEngine."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.ascend import transfer_engine as mod
from sglang.srt.disaggregation.ascend.transfer_engine import AscendTransferEngine
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


class _OpType:
    SDMA = "sdma-op"
    RDMA = "rdma-op"
    DEVICE_RDMA = "device-rdma-op"


class _FakeEngine:
    """Minimal ``memfabric_hybrid.TransferEngine`` stand-in."""

    TransDataOpType = _OpType

    def __init__(self, ports=(12345,), init_ret=0, register_ret=0, register_exc=None):
        self._ports = list(ports)
        self.init_ret = init_ret
        self.register_ret = register_ret
        self.register_exc = register_exc
        self.init_calls = []
        self.register_calls = []

    def get_rpc_port(self):
        return self._ports.pop(0) if len(self._ports) > 1 else self._ports[0]

    def initialize(self, store_url, session_id, role, npu_id, op_type, *, nic=None):
        self.nic = nic
        self.init_calls.append((store_url, session_id, role, npu_id, op_type))
        return self.init_ret

    def batch_register_memory(self, ptrs, lengths):
        if self.register_exc is not None:
            raise self.register_exc
        self.register_calls.append((ptrs, lengths))
        return self.register_ret


def _patch_engine(**engine_kwargs):
    """Patch the module's ``TransferEngine`` and return the created instances."""
    instances = []

    class _Engine(_FakeEngine):
        TransDataOpType = _OpType

        def __init__(self):
            super().__init__(**engine_kwargs)
            instances.append(self)

    return patch.object(mod, "TransferEngine", _Engine, create=True), instances


def _env(**values):
    base = {"ASCEND_MF_STORE_URL": "1.2.3.4:9000", "ASCEND_MF_TRANSFER_PROTOCOL": ""}
    base.update(values)
    return patch.dict(os.environ, base)


def _build(mode, **engine_kwargs):
    patcher, instances = _patch_engine(**engine_kwargs)
    with _env(), patcher, patch.object(mod, "import_error", None):
        engine = AscendTransferEngine(
            hostname="10.0.0.7", npu_id=3, disaggregation_mode=mode
        )
    return engine, instances[0]


class TestConstruction(CustomTestCase):
    def test_prefill_role_and_session(self):
        engine, fake = _build(DisaggregationMode.PREFILL)

        self.assertEqual(engine.role, "Prefill")
        self.assertEqual(engine.hostname, "10.0.0.7")
        self.assertEqual(engine.npu_id, 3)
        self.assertEqual(engine.store_url, "1.2.3.4:9000")
        self.assertEqual(engine.session_id, "10.0.0.7:12345")
        self.assertEqual(
            fake.init_calls,
            [("1.2.3.4:9000", "10.0.0.7:12345", "Prefill", 3, _OpType.SDMA)],
        )

    def test_explicit_transfer_nic(self):
        nic = "tcp://10.0.0.7:19780"
        with patch.dict(os.environ, {"MF_TRANS_NIC": nic}):
            _, fake = _build(DisaggregationMode.PREFILL)
        self.assertEqual(fake.nic, nic)

    def test_decode_role(self):
        engine, fake = _build(DisaggregationMode.DECODE)

        self.assertEqual(engine.role, "Decode")
        self.assertEqual(fake.init_calls[0][2], "Decode")

    def test_unsupported_mode_raises(self):
        patcher, _ = _patch_engine()
        with _env(), patcher, patch.object(mod, "import_error", None):
            with self.assertRaisesRegex(ValueError, "Unsupported DisaggregationMode"):
                AscendTransferEngine("h", 0, "bogus")

    def test_missing_memfabric_raises(self):
        patcher, _ = _patch_engine()
        with (
            _env(),
            patcher,
            patch.object(mod, "import_error", ImportError("no memfabric")),
        ):
            with self.assertRaises(ImportError):
                AscendTransferEngine("h", 0, DisaggregationMode.PREFILL)

    def test_zero_rpc_port_is_refreshed(self):
        engine, _ = _build(DisaggregationMode.PREFILL, ports=(0, 4321))

        self.assertEqual(engine.session_id, "10.0.0.7:4321")

    def test_initialize_failure_raises(self):
        patcher, _ = _patch_engine(init_ret=1)
        with _env(), patcher, patch.object(mod, "import_error", None):
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                AscendTransferEngine("h", 0, DisaggregationMode.PREFILL)

    def test_device_rdma_protocol_warms_up_hccl(self):
        parallel = SimpleNamespace(
            launch_world_size=2, world_group=SimpleNamespace(device_group="grp")
        )
        orig_zeros = torch.zeros
        patcher, instances = _patch_engine()
        with (
            _env(ASCEND_MF_TRANSFER_PROTOCOL="device_rdma"),
            patcher,
            patch.object(mod, "import_error", None),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(
                mod.torch,
                "zeros",
                side_effect=lambda *args, **kwargs: orig_zeros(*args),
            ) as zeros_mock,
            patch.object(torch.distributed, "all_gather") as all_gather,
        ):
            AscendTransferEngine("h", 0, DisaggregationMode.DECODE)

        zeros_mock.assert_called_once_with(1, device="npu")
        all_gather.assert_called_once()
        outputs, tensor = all_gather.call_args.args
        self.assertEqual(len(outputs), 2)
        self.assertEqual(all_gather.call_args.kwargs["group"], "grp")
        self.assertEqual(tuple(tensor.shape), (1,))
        self.assertEqual(instances[0].init_calls[0][4], _OpType.DEVICE_RDMA)


class TestBatchRegister(CustomTestCase):
    def _engine(self, **kwargs):
        engine, fake = _build(DisaggregationMode.PREFILL, **kwargs)
        return engine, fake

    def test_registers_pointers(self):
        engine, fake = self._engine()

        engine.batch_register([1, 2], [8, 8])

        self.assertEqual(fake.register_calls, [([1, 2], [8, 8])])

    def test_failure_code_is_swallowed(self):
        engine, fake = self._engine(register_ret=-1)

        engine.batch_register([1], [8])

        self.assertEqual(fake.register_calls, [([1], [8])])

    def test_exception_is_swallowed(self):
        engine, fake = self._engine(register_exc=RuntimeError("boom"))

        engine.batch_register([1], [8])

        self.assertEqual(fake.register_calls, [])


class TestProtocolResolution(CustomTestCase):
    def test_protocol_defaults_and_normalizes(self):
        with patch.dict(os.environ, {"ASCEND_MF_TRANSFER_PROTOCOL": ""}):
            self.assertEqual(AscendTransferEngine._get_transfer_protocol(), "sdma")
        with patch.dict(os.environ, {"ASCEND_MF_TRANSFER_PROTOCOL": " RDMA "}):
            self.assertEqual(AscendTransferEngine._get_transfer_protocol(), "rdma")

    def test_supported_protocol_maps_to_op_type(self):
        with patch.object(mod, "TransferEngine", _FakeEngine, create=True):
            self.assertEqual(
                AscendTransferEngine._resolve_trans_op_type("sdma"), _OpType.SDMA
            )
            self.assertEqual(
                AscendTransferEngine._resolve_trans_op_type("rdma"), _OpType.RDMA
            )

    def test_unknown_protocol_falls_back_to_sdma(self):
        with patch.object(mod, "TransferEngine", _FakeEngine, create=True):
            with self.assertLogs(mod.logger, level="WARNING"):
                op_type = AscendTransferEngine._resolve_trans_op_type("not-a-protocol")

        self.assertEqual(op_type, _OpType.SDMA)


if __name__ == "__main__":
    unittest.main()
