"""Each draft architecture's window from its config (`sliding_layer_window_size`),
used to place its storage before it loads, equals what its built model resolves."""

import unittest
from types import SimpleNamespace

from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    resolve_sliding_layer_window_size,
    resolve_sliding_window_size,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.model_window_utils import built_model
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")
from sglang.test.draft_window_utils import (
    _model_config,
)


class TestDraftSlidingWindowRules(CustomTestCase):
    def _check(self, cls, hf_config, stated, expected, **attrs):
        model_config = _model_config(hf_config, stated)
        model = built_model(cls, config=hf_config, **attrs)
        self.assertEqual(resolve_sliding_window_size(model, model_config), expected)
        self.assertEqual(resolve_sliding_layer_window_size(cls, model_config), expected)

    def test_gemma4_assistant_attends_over_one_less(self):
        from sglang.srt.models.gemma4_mtp import (
            Gemma4AssistantForCausalLM,
            Gemma4UnifiedAssistantForCausalLM,
        )

        for cls in (Gemma4AssistantForCausalLM, Gemma4UnifiedAssistantForCausalLM):
            with self.subTest(cls=cls.__name__):
                self._check(cls, SimpleNamespace(sliding_window=512), 512, 511)
                # Before load the config still wraps the text config the
                # built model keeps.
                text = SimpleNamespace(sliding_window=512)
                wrapped = SimpleNamespace(text_config=text)
                self.assertEqual(
                    resolve_sliding_layer_window_size(cls, _model_config(wrapped, 512)),
                    resolve_sliding_window_size(
                        built_model(cls, config=text), _model_config(text, 512)
                    ),
                )

    def test_dflash_attends_over_one_less(self):
        from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel

        hf_config = SimpleNamespace(
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=2048,
            text_config=None,
            get_text_config=None,
        )
        for cls in (DFlashDraftModel, DFlash2DraftModel):
            with self.subTest(cls=cls.__name__):
                self._check(cls, hf_config, 2048, 2047)

    def test_inkling_banded_depth_attends_over_one_less_than_its_extent(self):
        from sglang.srt.models.inkling import InklingForConditionalGenerationMTP

        text_config = SimpleNamespace(
            mtp_local_layer_ids=[1], mtp_local_extent=64, sliding_window_size=128
        )
        hf_config = SimpleNamespace(text_config=text_config)
        # The runner of the banded depth is the one whose layers slide.
        self._check(
            InklingForConditionalGenerationMTP,
            hf_config,
            64,
            63,
            text_config=text_config,
            draft_model_idx=1,
        )

    def test_dots3_nextn_follows_its_trunk(self):
        from sglang.srt.models.dots3_common.modeling import (
            get_attention_sliding_window_size,
        )
        from sglang.srt.models.dots3_common.nextn import Dots3NoteForCausalLMNextN

        hf_config = SimpleNamespace(sliding_window_size=4096)
        self._check(
            Dots3NoteForCausalLMNextN,
            hf_config,
            4096,
            get_attention_sliding_window_size(hf_config),
        )

    def test_a_class_without_a_rule_attends_over_its_stated_window(self):
        class _Plain:
            pass

        self._check(_Plain, SimpleNamespace(), 300, 300)


if __name__ == "__main__":
    unittest.main()
