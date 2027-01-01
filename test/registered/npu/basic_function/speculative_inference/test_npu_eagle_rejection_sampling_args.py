import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.ascend.e2e.test_npu_performance_utils import QWEN3_5_9B_MODEL_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="full-test-1-npu-a3", nightly=True)


class TestNpuEagleRejectionSamplingArgs(CustomTestCase):
    """Startup gates for --speculative-use-rejection-sampling on NPU.

    [Test Category] Parameter
    [Test Target] --speculative-use-rejection-sampling; --speculative-eagle-topk;
    --speculative-accept-threshold-single
    """

    def _resolve(self, **overrides):
        fields = dict(
            model_path=QWEN3_5_9B_MODEL_PATH,
            device="npu",
            attention_backend="ascend",
            trust_remote_code=True,
            speculative_algorithm="NEXTN",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
            speculative_use_rejection_sampling=True,
        )
        fields.update(overrides)
        return ServerArgs(**fields).resolve_once()

    def test_rejects_topk_not_one(self):
        with self.assertRaises(ValueError) as ctx:
            self._resolve(
                speculative_eagle_topk=2,
            )
        self.assertIn(
            "--speculative-use-rejection-sampling requires --speculative-eagle-topk=1.",
            str(ctx.exception),
        )

    def test_rejects_ngram_on_npu(self):
        with self.assertRaises(ValueError) as ctx:
            self._resolve(
                speculative_algorithm="NGRAM",
            )
        self.assertIn(
            "NGRAM on NPU does not support chain rejection sampling.",
            str(ctx.exception),
        )

    def test_rejects_accept_threshold_override(self):
        with self.assertRaises(ValueError) as ctx:
            self._resolve(
                speculative_accept_threshold_single=0.9,
            )
        self.assertIn(
            "--speculative-use-rejection-sampling is incompatible with "
            "--speculative-accept-threshold-single",
            str(ctx.exception),
        )


if __name__ == "__main__":
    unittest.main()
