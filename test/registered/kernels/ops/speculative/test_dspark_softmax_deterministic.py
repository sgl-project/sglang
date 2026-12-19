import unittest

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDSparkSoftmaxDeterministic(CustomTestCase):
    def test_request_probabilities_are_batch_invariant(self):
        """A request's acceptance probabilities must stay bitwise stable when batched."""
        generator = torch.Generator(device="cuda").manual_seed(0)
        batch_size = 16
        vocab_size = 129280  # DeepSeek-V4.1-Flash
        temperatures = torch.linspace(0.6, 1.1, batch_size, device="cuda")
        with get_context().override_server_args(enable_deterministic_inference=True):
            for rows_per_request in (4, 5):  # Draft and target verify widths.
                with self.subTest(rows_per_request=rows_per_request):
                    logits = torch.randn(
                        batch_size * rows_per_request,
                        vocab_size,
                        device="cuda",
                        generator=generator,
                    )
                    batched = SoftmaxTemp.execute(
                        logits=logits,
                        temperatures=temperatures,
                        rows_per_request=rows_per_request,
                    ).split(rows_per_request)
                    for index, request in enumerate(logits.split(rows_per_request)):
                        alone = SoftmaxTemp.execute(
                            logits=request.clone(),
                            temperatures=temperatures[index : index + 1],
                            rows_per_request=rows_per_request,
                        )
                        torch.testing.assert_close(
                            batched[index], alone, rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
