"""Unit tests for native registration of the bare ``Qwen3Model`` embedding arch.

Checkpoints such as ``microsoft/harrier-oss-v1-0.6b`` declare
``architectures=["Qwen3Model"]`` (a bare Qwen3 backbone). These must resolve to
the native SGLang implementation (``sglang.srt.models.qwen3_embedding.Qwen3Model``)
and be served as an embedding model, NOT fall back to the Transformers backend.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, stage="nightly", runner_config="cpu-intel-ut")

import unittest

from sglang.srt.configs.model_config import is_generation_model
from sglang.test.test_utils import CustomTestCase


class TestQwen3ModelEmbeddingRegistration(CustomTestCase):
    def test_bare_qwen3model_classified_as_embedding(self):
        """'Qwen3Model' is non-generative regardless of the --is-embedding flag."""
        self.assertFalse(is_generation_model(["Qwen3Model"]))
        self.assertFalse(is_generation_model(["Qwen3Model"], is_embedding=False))
        self.assertFalse(is_generation_model(["Qwen3Model"], is_embedding=True))


if __name__ == "__main__":
    unittest.main()
