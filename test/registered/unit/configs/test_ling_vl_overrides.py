"""Ling VL nested config aliases and three-axis rotary layout."""

import unittest

from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLingVLOverrides(CustomTestCase):
    def test_legacy_alias_round_trip(self):
        config = BailingMoeV3VLConfig(llm_config={"max_position_embeddings": 12345})
        restored = BailingMoeV3VLConfig.from_dict(config.to_dict())
        self.assertIs(restored.llm_config, restored.text_config)
        self.assertEqual(restored.max_position_embeddings, 12345)
        self.assertNotIn("llm_config", restored.to_dict())

    def test_nested_override_validates_video_axes(self):
        config = BailingMoeV3VLConfig(
            text_config={"index_compress_ratio": 4}, mrope_section=[8, 12, 12]
        )
        rope = dict(rope_type="default", video_rope=True, mrope_section=[8, 12, 12])
        config.llm_config.rope_parameters = rope
        config.normalize_rope_after_override({})
        self.assertEqual(config.mrope_section, [8, 12, 12])
        config.text_config.rope_parameters = dict(rope, mrope_section=[8, 9, 15])
        with self.assertRaises(ValueError):
            config.normalize_rope_after_override({})


if __name__ == "__main__":
    unittest.main()
