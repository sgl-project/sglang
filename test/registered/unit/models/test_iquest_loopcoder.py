"""Count each IQuest layer once per pass and use a window only for later passes."""

import unittest
from types import SimpleNamespace

from sglang.srt.model_executor.model_runner_components.layer_setup import (
    resolve_layer_indices,
)
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.srt.models.iquest_loopcoder import IQuestLoopCoderForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.model_window_utils import built_model
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestIQuestLoopCoder(CustomTestCase):
    def test_loop_kv_layout(self):
        cls = IQuestLoopCoderForCausalLM
        for loops, window in [(1, None), (2, 32)]:
            with self.subTest(loops=loops):
                config = SimpleNamespace(
                    architectures=[cls.__name__], loop_num=loops, loop_window_size=32
                )
                model_config = SimpleNamespace(
                    hf_config=config,
                    num_hidden_layers=2,
                    num_attention_layers=2 * loops,
                    num_nextn_predict_layers=None,
                    swa_attention_layer_ids=None,
                    is_hybrid_swa=False,
                    attention_chunk_size=None,
                )
                model = built_model(
                    cls,
                    config=config,
                    model=SimpleNamespace(start_layer=0, end_layer=2),
                )
                info = resolve_layer_indices(
                    model=model, model_config=model_config, is_draft_worker=False
                )
                self.assertEqual(info.num_effective_layers, 2 * loops)
                self.assertEqual(
                    resolve_sliding_layer_window_size(cls, model_config), window
                )
                self.assertEqual(
                    resolve_sliding_window_size(model, model_config), window
                )


if __name__ == "__main__":
    unittest.main()
