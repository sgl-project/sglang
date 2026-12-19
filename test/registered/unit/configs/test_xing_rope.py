import unittest

from sglang.srt.configs.xing4_0 import Xing4_0Config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestXingRopeConfig(CustomTestCase):
    def test_default_rope(self):
        config = Xing4_0Config(architectures=["Xing4_0ForCausalLM"])
        self.assertEqual(config.rope_parameters["rope_theta"], 10000)
        self.assertEqual(config.rope_parameters["rope_type"], "default")

    def test_scaling_alias_and_roundtrip(self):
        for key in ("rope_parameters", "rope_scaling"):
            with self.subTest(key=key):
                params = {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000}
                config = Xing4_0Config(
                    architectures=["Xing4_0ForCausalLM"], **{key: params}
                )
                restored = Xing4_0Config.from_dict(config.to_dict())
                self.assertEqual(restored.rope_parameters["rope_theta"], 500000)
                self.assertEqual(restored.rope_parameters["factor"], 2.0)


if __name__ == "__main__":
    unittest.main()
