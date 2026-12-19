import unittest

from sglang.srt.configs.qwen3_5 import Qwen3_5Config, Qwen3_5MoeConfig
from sglang.srt.configs.qwen3_vl import Qwen3VLConfig, Qwen3VLMoeConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestQwen3NestedConfigs(CustomTestCase):
    def test_accepts_constructed_subconfigs_and_dicts(self):
        for cls in (Qwen3VLConfig, Qwen3VLMoeConfig, Qwen3_5Config, Qwen3_5MoeConfig):
            with self.subTest(model=cls.model_type):
                text = cls.sub_configs["text_config"](hidden_size=2048)
                vision = cls.sub_configs["vision_config"](depth=12)
                config = cls(text_config=text, vision_config=vision)
                self.assertIs(config.text_config, text)
                self.assertIs(config.vision_config, vision)
                mixed = cls(text_config={"hidden_size": 1024}, vision_config=vision)
                self.assertEqual(mixed.text_config.hidden_size, 1024)
                self.assertIs(mixed.vision_config, vision)


if __name__ == "__main__":
    unittest.main()
