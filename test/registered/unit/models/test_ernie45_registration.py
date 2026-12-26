"""ERNIE 4.5 dense checkpoints resolve to SGLang's own class under both names."""

import unittest

from sglang.srt.models.ernie4 import Ernie4_5_ForCausalLM, Ernie4_5_MoeForCausalLM
from sglang.srt.models.registry import ModelRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestErnie45Registration(CustomTestCase):
    def test_dense_names_do_not_use_the_transformers_fallback(self):
        for arch in ("Ernie4_5_ForCausalLM", "Ernie4_5ForCausalLM"):
            with self.subTest(arch=arch):
                model_cls, resolved = ModelRegistry.resolve_model_cls([arch])
                self.assertEqual(resolved, arch)
                self.assertTrue(issubclass(model_cls, Ernie4_5_ForCausalLM))
                self.assertFalse(issubclass(model_cls, Ernie4_5_MoeForCausalLM))


if __name__ == "__main__":
    unittest.main()
