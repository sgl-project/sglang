import unittest
import uuid

import requests

from sglang.srt.observability.req_time_stats import RequestStage
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.network import get_free_port
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.eventually import eventually
from sglang.test.otel_collector import LightweightOtlpCollector
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="extra-b-test-1-npu-a3")


class TestNpuOtlpServiceName(CustomTestCase):
    """Verify --otlp-service-name in OTLP traces exported by an NPU server."""

    def test_otlp_service_name(self):
        service_name = "sglang-npu-test"
        collector = LightweightOtlpCollector(port=get_free_port())
        self.addCleanup(collector.stop)
        collector.start()

        process = popen_launch_server(
            LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "ascend",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--enable-trace",
                "--otlp-traces-endpoint",
                f"127.0.0.1:{collector.port}",
                "--otlp-service-name",
                service_name,
            ],
            env={
                "OTEL_SERVICE_NAME": "sglang-env-test",
                "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
                "SGLANG_TRACE_LEVEL": "3",
            },
        )
        self.addCleanup(process.wait, timeout=10)
        self.addCleanup(kill_process_tree, process.pid)

        # Identify this request's traces independently of server warmup spans.
        trace_id = uuid.uuid4().bytes
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            headers={"traceparent": f"00-{trace_id.hex()}-0000000000000001-01"},
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 8,
                    "ignore_eos": True,
                },
            },
            timeout=60,
        )
        self.assertEqual(response.status_code, 200, response.text)

        @eventually(timeout=30)
        def check_service_name():
            spans = [
                span for span in collector.get_spans() if span.trace_id == trace_id
            ]
            expected_spans = {
                RequestStage.TOKENIZE.stage_name,
                RequestStage.PREFILL_FORWARD.stage_name,
                RequestStage.DECODE_FORWARD.stage_name,
            }
            span_names = {span.name for span in spans}
            self.assertTrue(
                expected_spans.issubset(span_names),
                f"Missing request spans: {expected_spans - span_names}",
            )
            for span in spans:
                actual_service_name = next(
                    (
                        attr["value"].get("string_value")
                        for attr in span.resource_attributes
                        if attr["key"] == "service.name"
                    ),
                    None,
                )
                self.assertEqual(
                    actual_service_name,
                    service_name,
                    f"Incorrect service.name for span {span.name}",
                )

        check_service_name()


if __name__ == "__main__":
    unittest.main()
