import unittest
from array import array

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=16, suite="base-a-test-cpu")


def _request(**params):
    return Req(
        rid="test",
        origin_input_text=None,
        origin_input_ids=array("q", [1, 2]),
        sampling_params=SamplingParams(**params),
    )


class TestDllmRequestValidation(CustomTestCase):
    def test_rejects_unsupported_grammars(self):
        """These algorithms previously accepted requests and ignored the grammar."""
        grammars = {
            "json_schema": '{"type":"integer"}',
            "regex": "[0-9]+",
            "ebnf": 'root ::= "x"',
            "structural_tag": '{"structures":[],"triggers":[]}',
        }
        for algorithm in ("LowConfidence", "JointThreshold", "JointThresholdInDel"):
            config = DllmConfig(
                algorithm=algorithm,
                algorithm_config={},
                block_size=4,
                mask_id=127,
                max_running_requests=1,
            )
            for field, value in grammars.items():
                with self.subTest(algorithm=algorithm, field=field):
                    error = config.validate_request(_request(**{field: value}))
                    self.assertIsNotNone(error)
                    self.assertIn(field, error)

            with self.subTest(algorithm=algorithm, field="stop_regex"):
                self.assertIsNone(config.validate_request(_request(stop_regex="END")))


if __name__ == "__main__":
    unittest.main()
