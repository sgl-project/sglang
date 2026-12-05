import math
import unittest

import sglang as sgl
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


class TestOlmicro(CustomTestCase):
    def test_native_generation(self):
        prompts = [
            "The quick brown fox jumps over the lazy",
            "The capital of France is Paris. The capital of Germany is",
        ]
        with sgl.Engine(
            model_path="allenai/olmicro-275m-base",
            revision="04437a6ce781aa9fbd3063f74d372cf7e1999c06",
            trust_remote_code=False,
            max_total_tokens=256,
            cuda_graph_max_bs_decode=2,
        ) as engine:
            results = engine.generate(
                prompts,
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 4,
                    "ignore_eos": True,
                },
                return_logprob=True,
            )

        # Top tokens from the released Transformers checkpoint in BF16.
        self.assertEqual([result["output_ids"][0] for result in results], [5679, 20437])
        for result in results:
            logprobs = result["meta_info"]["output_token_logprobs"]
            self.assertEqual(len(logprobs), 4)
            self.assertTrue(all(math.isfinite(item[0]) for item in logprobs))


if __name__ == "__main__":
    unittest.main()
