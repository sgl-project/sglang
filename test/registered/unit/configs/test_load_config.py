import unittest

from sglang.srt.configs.load_config import LoadConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestLoadConfigExtraConfig(CustomTestCase):
    def test_empty_string_becomes_empty_dict(self):
        config = LoadConfig(model_loader_extra_config="")
        self.assertEqual(config.model_loader_extra_config, {})

    def test_json_string_is_parsed(self):
        config = LoadConfig(model_loader_extra_config='{"a": 1}')
        self.assertEqual(config.model_loader_extra_config, {"a": 1})

    def test_dict_is_kept(self):
        config = LoadConfig(model_loader_extra_config={"a": 1})
        self.assertEqual(config.model_loader_extra_config, {"a": 1})


if __name__ == "__main__":
    unittest.main()
