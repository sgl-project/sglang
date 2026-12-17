"""A catalog step must stay in the work channel: sent as a control request it
reaches later PP stages at a different point of the request stream."""

import unittest

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.lora_catalog import LoRACatalogStep
from sglang.srt.managers.io_struct import AbortReq, FlushCacheReqInput
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSplitWorkAndControlReqs(CustomTestCase):
    def test_catalog_step_is_work_like_an_abort(self):
        receiver = SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=None,
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        step = LoRACatalogStep(free=["a"], evict=[], read_back=[])
        abort = AbortReq(rid="r")
        flush = FlushCacheReqInput()
        work, control = receiver._split_work_and_control_reqs([step, abort, flush])
        self.assertEqual(work, [step, abort])
        self.assertEqual(control, [flush])


if __name__ == "__main__":
    unittest.main()
