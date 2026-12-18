import unittest
from types import SimpleNamespace

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2.0, suite="base-a-test-cpu")


def _tokenizer_manager(model_type, chat_template=None):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
    )
    tokenizer.chat_template = chat_template
    return SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type, architectures=[])
        ),
    )


class TestQwen4ContentFormat(CustomTestCase):
    def _format(self, model_type, chat_template=None):
        manager = TemplateManager()
        manager.load_chat_template(
            _tokenizer_manager(model_type, chat_template), None, "some/model"
        )
        return manager.jinja_template_content_format

    def test_qwen4_without_template_keeps_structured_content(self):
        self.assertEqual(self._format("qwen4_exp"), "openai")

    def test_other_models_without_template_flatten_content(self):
        self.assertEqual(self._format("llama"), "string")

    def test_qwen4_jinja_template_is_detected(self):
        template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        self.assertEqual(self._format("qwen4_exp", template), "string")


if __name__ == "__main__":
    unittest.main()
