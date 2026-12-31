import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestDecodeResidentAdmission(CustomTestCase):
    def test_admit_uses_forward_stream_only_for_overlap(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                events = []

                @contextmanager
                def forward_stream():
                    events.append("enter")
                    yield
                    events.append("exit")

                req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=7))
                prebuilt = Mock(reqs=[req])
                prebuilt.is_empty.return_value = False
                running = Mock()
                running.is_empty.return_value = True

                scheduler = SchedulerDisaggregationDecodeMixin()
                scheduler.scheduler_stage_metrics = None
                scheduler.chunked_req = None
                scheduler.disagg_decode_prebuilt_queue = None
                scheduler.enable_hisparse = False
                scheduler.get_new_prebuilt_batch = Mock(return_value=prebuilt)
                scheduler.batch_result_processor = Mock()
                scheduler.forward_stream_ctx = forward_stream()
                scheduler.req_to_token_pool = SimpleNamespace(
                    resident_row_lifecycle=SimpleNamespace(admit=events.append)
                )
                scheduler._try_update_running_batch = Mock(return_value=None)
                scheduler.dp_attn_adapter = Mock()
                scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch.return_value = (
                    None
                )

                scheduler.get_next_disagg_decode_batch_to_run(running, overlap=overlap)

                self.assertEqual(events, ["enter", [7], "exit"] if overlap else [[7]])


if __name__ == "__main__":
    unittest.main()
