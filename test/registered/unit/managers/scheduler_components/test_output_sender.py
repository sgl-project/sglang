import unittest
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=12, suite="base-a-test-cpu")
register_cpu_ci(est_time=12, stage="nightly", runner_config="cpu-intel-ut")


def _make_scheduler_req(http_worker_ipc: str) -> Req:
    return Req(
        rid="scheduler-request",
        origin_input_text="prompt",
        origin_input_ids=[1],
        sampling_params=SamplingParams(),
        http_worker_ipc=http_worker_ipc,
    )


class TestSchedulerOutputCallback(CustomTestCase):
    @patch("sglang.srt.managers.scheduler_components.ipc_channels.get_zmq_socket")
    def test_output_sink_replaces_both_senders_on_every_rank(self, _):
        for is_rank_zero in (True, False):
            outputs = []
            channels = SchedulerIpcChannels.create(
                port_args=MagicMock(),
                is_rank_zero=is_rank_zero,
                skip_tokenizer_init=True,
                metrics_enabled=False,
                enable_scripted_runtime=False,
                output_sink=outputs.append,
            )
            token_output = MagicMock()
            abort = AbortReq(rid="request")
            channels.send_to_detokenizer.send_output(token_output)
            channels.send_to_tokenizer.send_output(
                abort, _make_scheduler_req("ipc:///tokenizer-worker-2")
            )
            self.assertEqual(outputs, [token_output, abort])
            self.assertEqual(abort.http_worker_ipc, "ipc:///tokenizer-worker-2")


if __name__ == "__main__":
    unittest.main()
