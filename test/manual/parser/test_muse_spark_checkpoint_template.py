"""Muse Spark Open Python chat template against a checkpoint's Jinja.

Set SGLANG_TEST_MUSE_SPARK_CHECKPOINT to a model directory holding
chat_template.jinja and the tokenizer, then run:
    python3 test/manual/parser/test_muse_spark_checkpoint_template.py
"""

import os
import sys
import unittest
from pathlib import Path

import jinja2
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

from sglang.srt.entrypoints.openai.parallel_prompt_encode import encode_prompt_segments
from sglang.srt.parser.muse_spark_chat_template import (
    is_muse_spark_template,
    render_muse_spark_segments,
)
from sglang.srt.parser.python_chat_template import MUSE_SPARK, render_chat_segments
from sglang.test.test_utils import CustomTestCase

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "registered" / "unit" / "parser")
)
from test_muse_spark_chat_template import (  # noqa: E402
    CASES,
    ERROR_CASES,
    assert_features_match_detection,
)

MODEL_DIR = os.environ.get("SGLANG_TEST_MUSE_SPARK_CHECKPOINT")


@unittest.skipUnless(MODEL_DIR, "set SGLANG_TEST_MUSE_SPARK_CHECKPOINT")
class TestAgainstCheckpointTemplate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        with open(
            os.path.join(MODEL_DIR, "chat_template.jinja"), encoding="utf-8"
        ) as f:
            cls.jinja_source = f.read()
        cls.compiled = _compile_jinja_template(cls.jinja_source)
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    def test_the_checkpoint_template_is_the_reproduced_one(self):
        self.assertTrue(is_muse_spark_template(self.jinja_source))

    def test_matches_checkpoint_jinja(self):
        bos_token = self.tokenizer.bos_token
        for name, (kwargs, _) in CASES.items():
            for add_generation_prompt in (False, True):
                with self.subTest(case=name, gen=add_generation_prompt):
                    kwargs = {**kwargs, "add_generation_prompt": add_generation_prompt}
                    prompt = self.compiled.render(bos_token=bos_token, **kwargs)
                    self.assertEqual(
                        "".join(
                            render_muse_spark_segments(bos_token=bos_token, **kwargs)
                        ),
                        prompt,
                    )
                    variables = dict(kwargs)
                    segments = render_chat_segments(
                        self.tokenizer,
                        MUSE_SPARK,
                        variables.pop("messages"),
                        tools=variables.pop("tools", None),
                        add_generation_prompt=variables.pop("add_generation_prompt"),
                        template_kwargs=variables,
                    )
                    self.assertEqual(
                        encode_prompt_segments(self.tokenizer, segments),
                        self.tokenizer.encode(prompt),
                    )

    def test_fails_where_the_checkpoint_jinja_fails(self):
        for name, (kwargs, error, message) in ERROR_CASES.items():
            with self.subTest(case=name):
                jinja_error = jinja2.TemplateError if error is ValueError else error
                with self.assertRaises(jinja_error):
                    self.compiled.render(bos_token=self.tokenizer.bos_token, **kwargs)
                with self.assertRaisesRegex(error, message):
                    render_muse_spark_segments(
                        bos_token=self.tokenizer.bos_token, **kwargs
                    )

    def test_features_match_jinja_template_detection(self):
        assert_features_match_detection(self, self.jinja_source, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
