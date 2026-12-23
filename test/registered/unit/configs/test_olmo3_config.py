import unittest

import transformers

from sglang.srt.configs.olmo3 import Olmo3Config
from sglang.srt.hf_transformers.common import get_rope_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

YARN = {
    "rope_type": "yarn",
    "factor": 8.0,
    "original_max_position_embeddings": 8192,
    "beta_fast": 32,
    "beta_slow": 1,
}


class TestOlmo3Rope(CustomTestCase):
    def assert_rope(self, saved, rope_type):
        config = Olmo3Config(**saved)
        self.assertEqual(get_rope_config(config)[0], 500000)
        rope_scaling = config.rope_scaling or {"rope_type": "default"}
        self.assertEqual(rope_scaling["rope_type"], rope_type)
        if rope_type == "yarn":
            self.assertEqual(YARN, {key: rope_scaling[key] for key in YARN})

    def test_v4_checkpoint(self):
        saved = dict(architectures=["Olmo3ForCausalLM"], rope_theta=500000)
        self.assert_rope(saved, "default")
        self.assert_rope({**saved, "rope_scaling": YARN}, "yarn")

    def test_checkpoint_saved_by_v5(self):
        for rope_scaling, rope_type in ((None, "default"), (YARN, "yarn")):
            with self.subTest(rope_type=rope_type):
                saved = transformers.Olmo3Config(
                    architectures=["Olmo3ForCausalLM"],
                    max_position_embeddings=65536,
                    rope_theta=500000,
                    rope_scaling=rope_scaling,
                ).to_dict()
                self.assertIn("full_attention", saved["rope_parameters"])
                self.assert_rope(saved, rope_type)


if __name__ == "__main__":
    unittest.main()
