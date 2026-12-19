"""Allocation spans use referenced bytes and retain transfer view addresses."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from sglang.srt.disaggregation.mooncake import npu_registration as reg
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport, Registration
from sglang.srt.disaggregation.transport.base import Status
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAscendRegistration(CustomTestCase):
    def test_device_attributes_resolve_allocation_base(self):
        def attributes(pointer, out):
            out._obj.location.type = 1
            return 0

        def address_range(pointer, base, size):
            base._obj.value = 100
            size._obj.value = 200
            return 0

        native = SimpleNamespace(
            aclrtPointerGetAttributes=attributes,
            aclrtMemGetAddressRange=address_range,
        )
        with patch.object(reg, "api", return_value=native):
            self.assertEqual(reg.registration_region(120, 40), (100, 200))
            with self.assertRaisesRegex(RuntimeError, "exceeds allocation"):
                reg.registration_region(280, 40)

    def test_host_attributes_keep_the_original_extent(self):
        native = SimpleNamespace(aclrtPointerGetAttributes=Mock(return_value=0))
        with patch.object(reg, "api", return_value=native):
            self.assertEqual(reg.registration_region(120, 40), (120, 40))

    def test_shared_allocation_stops_at_last_used_byte(self):
        with patch.object(reg, "registration_region", return_value=(100, 1000)):
            self.assertEqual(
                reg.registration_spans([(100, 40), (180, 20), (120, 50)]),
                {(100, 40): (100, 100), (180, 20): (100, 100), (120, 50): (100, 100)},
            )

    def test_independent_host_regions_remain_separate(self):
        with patch.object(
            reg, "registration_region", side_effect=lambda ptr, length: (ptr, length)
        ):
            self.assertEqual(
                reg.registration_spans([(100, 40), (180, 20)]),
                {(100, 40): (100, 40), (180, 20): (180, 20)},
            )

    def test_out_of_allocation_span_is_rejected(self):
        with patch.object(reg, "registration_region", return_value=(100, 50)):
            with self.assertRaises(RuntimeError):
                reg.registration_spans([(140, 20)])

    def test_empty_input(self):
        self.assertEqual(reg.registration_spans([]), {})

    def test_native_api_failures_propagate(self):
        native = SimpleNamespace(aclrtPointerGetAttributes=Mock(return_value=7))
        with patch.object(reg, "api", return_value=native):
            with self.assertRaisesRegex(RuntimeError, "Attributes failed: 7"):
                reg.registration_region(100, 20)
        with self.assertRaises(ValueError):
            reg.registration_region(0, 20)

    @patch.object(reg, "registration_region", return_value=(100, 1000))
    def test_separate_batches_keep_surviving_view_writable(self, _):
        first, second = BufferKeys.for_buffers([100, 180], [], []).kv
        short = Registration(first, 100, 40, 0)
        long = Registration(second, 180, 20, 0)
        for order in ((short, long), (long, short)):
            for released, survivor in (order, order[::-1]):
                with self.subTest(initial=order[0].ptr, released=released.ptr):
                    engine = Mock()
                    engine.batch_deregister.return_value = 0
                    engine.batch_transfer_sync.return_value = 0
                    transport = MooncakeTransport(engine=engine)
                    for view in order:
                        transport.register_all([view], register_allocation_spans=True)
                    expected = []
                    if order[0] is short:
                        expected = [
                            call.batch_register([100], [40]),
                            call.batch_deregister([100]),
                        ]
                    expected.append(call.batch_register([100], [100]))
                    transport.deregister([released.key])
                    self.assertEqual(engine.mock_calls, expected)
                    engine.reset_mock()
                    remote = transport.import_registration(
                        session_id="peer", bases={survivor.key: 500}
                    )
                    handle = transport.write(
                        remote,
                        survivor.key,
                        survivor.key,
                        np.array([[2, 4, 8]], dtype=np.uint64),
                    )
                    self.assertEqual(transport.status(handle).status, Status.DONE)
                    self.assertEqual(
                        engine.batch_transfer_sync.call_args.args[1:4],
                        ([survivor.ptr + 2], [504], [8]),
                    )
                    transport.close()
                    engine.batch_deregister.assert_called_once_with([100])

    @patch.object(reg, "registration_region", return_value=(100, 1000))
    def test_failed_growth_restores_original_registration(self, _):
        first, second = BufferKeys.for_buffers([100, 180], [], []).kv
        engine = Mock()
        engine.batch_deregister.return_value = 0
        engine.batch_register.side_effect = [
            None,
            RuntimeError("growth rejected"),
            None,
        ]
        transport = MooncakeTransport(engine=engine)
        transport.register_all(
            [Registration(first, 100, 40, 0)], register_allocation_spans=True
        )
        with self.assertRaisesRegex(RuntimeError, "growth rejected"):
            transport.register_all(
                [Registration(second, 180, 20, 0)], register_allocation_spans=True
            )
        engine.batch_register.assert_called_with([100], [40])
        engine.reset_mock()
        transport.deregister([first])
        engine.batch_deregister.assert_called_once_with([100])

    def test_failed_deregister_can_be_retried(self):
        key = BufferKeys.for_buffers([100], [], []).kv[0]
        engine = Mock()
        engine.batch_deregister.side_effect = [-1, 0]
        transport = MooncakeTransport(engine=engine)
        transport.register(key, 100, 40, 0)
        with self.assertRaisesRegex(RuntimeError, "Failed to deregister"):
            transport.deregister([key])
        transport.close()
        self.assertEqual(
            engine.batch_deregister.call_args_list, [call([100]), call([100])]
        )

    def test_manager_deduplicates_registration_without_rewriting_views(self):
        class RegistrationManager:
            _kv_args_registrations = MooncakeKVManager._kv_args_registrations
            register_buffer_to_engine = MooncakeKVManager.register_buffer_to_engine

        manager = RegistrationManager()
        manager.kv_args = SimpleNamespace(
            gpu_id=0,
            kv_data_ptrs=[100, 180],
            kv_data_lens=[40, 20],
            aux_data_ptrs=[],
            aux_data_lens=[],
            state_data_ptrs=[],
            state_data_lens=[],
        )
        manager._local_keys = BufferKeys.for_buffers(
            manager.kv_args.kv_data_ptrs, [], []
        )
        first, second = manager._local_keys.kv
        engine = Mock()
        engine.batch_deregister.return_value = 0
        engine.batch_transfer_sync.return_value = 0
        manager.transport = MooncakeTransport(engine=engine)
        with (
            patch.object(
                envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE, "get", return_value=True
            ),
            patch.object(
                envs.SGLANG_MOONCAKE_ASCEND_REGISTER_ALLOCATION,
                "get",
                return_value=True,
            ),
            patch.object(reg, "registration_region", return_value=(100, 1000)),
        ):
            manager.register_buffer_to_engine()
            manager.register_buffer_to_engine()
        engine.batch_register.assert_called_once_with([100], [100])
        remote = manager.transport.import_registration(
            session_id="peer", bases={second: 500}
        )
        manager.transport.write(
            remote, second, second, np.array([[2, 4, 8]], dtype=np.uint64)
        )
        self.assertEqual(
            engine.batch_transfer_sync.call_args.args[1:4], ([182], [504], [8])
        )
        manager.transport.deregister([first])
        engine.batch_deregister.assert_not_called()
        manager.transport.close()
        engine.batch_deregister.assert_called_once_with([100])
        self.assertEqual(manager.kv_args.kv_data_ptrs, [100, 180])
        self.assertEqual(manager.kv_args.kv_data_lens, [40, 20])


if __name__ == "__main__":
    unittest.main()
