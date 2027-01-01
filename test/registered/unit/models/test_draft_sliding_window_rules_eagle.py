"""Each draft architecture's window from its config (`sliding_layer_window_size`),
used to place its storage before it loads, equals what its built model resolves."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.model_window_utils import built_model
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small-amd")
from sglang.test.draft_window_utils import (
    _model_config,
)


class TestDraftSlidingWindowRules(CustomTestCase):
    def _check(self, cls, hf_config, stated, expected, **attrs):
        model_config = _model_config(hf_config, stated)
        model = built_model(cls, config=hf_config, **attrs)
        self.assertEqual(resolve_sliding_window_size(model, model_config), expected)
        self.assertEqual(resolve_sliding_layer_window_size(cls, model_config), expected)

    def test_eagle3_draft_window_is_the_server_argument(self):
        from sglang.srt.models import llama_eagle3
        from sglang.srt.models.llama_eagle3 import LlamaForCausalLMEagle3

        spec = SimpleNamespace(speculative_draft_window_size=4096)
        with patch.object(llama_eagle3, "get_spec", return_value=spec):
            self._check(
                LlamaForCausalLMEagle3,
                SimpleNamespace(),
                None,
                4096,
                _draft_window_size=4096,
            )


if __name__ == "__main__":
    unittest.main()
