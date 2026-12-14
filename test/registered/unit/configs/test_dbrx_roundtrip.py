import unittest

from sglang.srt.configs.dbrx import DbrxConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestDbrxConfigRoundTrip(CustomTestCase):
    def test_nested_metadata(self):
        config = DbrxConfig(attn_config={"kv_n_heads": 4}, ffn_config={"moe_top_k": 2})
        config.ffn_config.return_dict = False
        restored = DbrxConfig.from_dict(config.to_dict())
        self.assertEqual(restored.attn_config.kv_n_heads, 4)
        self.assertEqual(restored.ffn_config.moe_top_k, 2)
        self.assertFalse(restored.ffn_config.return_dict)

    def test_unknown_fields_still_rejected(self):
        for field in ("attn_config", "ffn_config"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "typo"):
                DbrxConfig(**{field: {"typo": 3}})


if __name__ == "__main__":
    unittest.main()
