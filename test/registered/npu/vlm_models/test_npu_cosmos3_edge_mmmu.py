"""Exercise the Cosmos3-Edge Reasoner with the MMMU evaluation on Ascend A3."""

import os
import unittest
from types import SimpleNamespace

from sglang.test.ascend.test_ascend_utils import MODEL_WEIGHTS_DIR
from sglang.test.ascend.vlm_utils import TestVLMModels
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.run_eval import run_eval

register_npu_ci(est_time=400, suite="full-test-4-npu-a3", nightly=True)


class TestCosmos3EdgeMMMU(TestVLMModels):
    model = os.environ.get(
        "COSMOS3_EDGE_MODEL_PATH",
        os.path.join(MODEL_WEIGHTS_DIR, "nvidia/Cosmos3-Edge"),
    )
    # Deterministic BF16 L4 baseline scored 0.37 on this 100-example MMMU subset.
    mmmu_accuracy = 0.35
    other_args = [
        "--device",
        "npu",
        "--dtype",
        "bfloat16",
        "--tp-size",
        "4",
        "--attention-backend",
        "ascend",
        "--mm-attention-backend",
        "ascend_attn",
        "--enable-multimodal",
        "--mem-fraction-static",
        "0.60",
        "--context-length",
        "8192",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]

    def test_mmmu_accuracy(self):
        # Match test/registered/accuracy/models/test_vlms_mmmu_eval.py (1024 max tokens
        # for Reasoner CoT) instead of TestVLMModels's 30-token default.
        metrics, latency = run_eval(
            SimpleNamespace(
                model=self.model,
                base_url=self.base_url,
                eval_name="mmmu",
                num_examples=100,
                num_threads=16,
                temperature=0.0,
                max_tokens=1024,
                return_latency=True,
            )
        )
        print(f"Cosmos3-Edge MMMU score={metrics['score']:.4f}, latency={latency:.2f}s")
        self.assertEqual(metrics["Overall"]["num"], 100)
        self.assertGreaterEqual(metrics["score"], self.mmmu_accuracy)


if __name__ == "__main__":
    unittest.main()
