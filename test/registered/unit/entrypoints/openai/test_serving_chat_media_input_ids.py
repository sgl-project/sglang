import unittest
from copy import deepcopy
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
]

TEMPLATE = (
    "{%- for m in messages -%}<|im_start|>{{ m.role }}\n"
    "{%- if m.content is string %}{{ m.content }}{% else %}"
    "{%- for part in m.content %}{% if part.type == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{%- elif part.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
    "{%- else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n"
    "{%- endfor %}<|im_start|>assistant\n"
)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = "user assistant system tool what is this and a cat dog both ? sys".split()
    vocab = {"[UNK]": 0, **{word: i + 1 for i, word in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def _serving(test, *, mm_processor, reorders_tool_results=False):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    test.addCleanup(reset_context)
    args = ServerArgs(model_path="dummy")
    publish(args, role="tokenizer")
    tokenizer = _tokenizer()
    manager = SimpleNamespace(
        model_path="dummy",
        served_model_name="dummy",
        server_args=args,
        tokenizer=tokenizer,
        mm_processor=mm_processor,
        model_config=SimpleNamespace(
            is_multimodal=True,
            vocab_size=len(tokenizer),
            context_len=32768,
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                architectures=["Qwen3VLForConditionalGeneration"],
                to_dict=lambda: {},
            ),
            get_default_sampling_params=lambda: {},
        ),
        config_value=lambda name: getattr(args, name),
        lora_registry=None,
        generate_request=None,
        create_abort_task=lambda request: None,
    )
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format="openai",
        reasoning_config=None,
        force_reasoning=False,
        python_chat_template=None,
        jinja_template_may_reorder_tool_results=reorders_tool_results,
    )
    return OpenAIServingChat(manager, template_manager)


def _expands(*modalities, string_content_media_placeholders=None):
    return SimpleNamespace(
        input_ids_modalities=frozenset(modalities),
        normalize_chat_messages=lambda messages, kwargs: None,
        string_content_media_placeholders=string_content_media_placeholders,
    )


def _image(url, **options):
    return {"type": "image_url", "image_url": {"url": url, **options}}


def _calls(*names):
    return [
        {"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}}
        for name in names
    ]


BODY = dict(
    model="dummy",
    messages=[
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this ?"},
                _image("https://example.com/a.png", detail="high"),
            ],
        },
        {"role": "assistant", "content": "a cat"},
        {
            "role": "user",
            "content": [
                _image("data:image/png;base64,AAAA"),
                {"type": "text", "text": "and this ?"},
            ],
        },
    ],
)


class TestJinjaInputIdsImages(CustomTestCase):
    def _process(self, chat, body, **fields):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        request = ChatCompletionRequest(**deepcopy(body), **fields)
        return chat._process_messages(request, True)

    def _image_token(self, chat):
        return chat.tokenizer_manager.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def test_input_ids_take_the_images_the_engine_render_takes(self):
        from sglang.srt.multimodal.modality import Modality

        chat = _serving(self, mm_processor=_expands(Modality.IMAGE))
        rendered = self._process(chat, BODY)
        self.assertEqual(rendered.prompt_ids.count(self._image_token(chat)), 2)
        routed = self._process(chat, BODY, input_ids=list(rendered.prompt_ids))
        self.assertEqual(routed.prompt_ids, rendered.prompt_ids)
        self.assertEqual(
            [(image.url, image.detail) for image in routed.image_data],
            [(image.url, image.detail) for image in rendered.image_data],
        )
        self.assertEqual(
            [image.url for image in routed.image_data],
            ["https://example.com/a.png", "data:image/png;base64,AAAA"],
        )
        self.assertEqual(routed.image_data[0].detail, "high")
        self.assertIsNone(routed.video_data)
        self.assertIsNone(routed.audio_data)

    def test_reordered_tool_results_keep_the_render_order(self):
        from sglang.srt.multimodal.modality import Modality

        chat = _serving(
            self, mm_processor=_expands(Modality.IMAGE), reorders_tool_results=True
        )
        body = dict(
            model="dummy",
            messages=[
                {"role": "user", "content": "both ?"},
                {"role": "assistant", "content": "", "tool_calls": _calls("a", "b")},
                {
                    "role": "tool",
                    "tool_call_id": "b",
                    "content": [_image("https://example.com/b.png")],
                },
                {
                    "role": "tool",
                    "tool_call_id": "a",
                    "content": [_image("https://example.com/a.png")],
                },
            ],
        )
        rendered = self._process(chat, body)
        routed = self._process(chat, body, input_ids=list(rendered.prompt_ids))
        self.assertEqual(
            [image.url for image in routed.image_data],
            [image.url for image in rendered.image_data],
        )
        self.assertEqual(
            [image.url for image in routed.image_data],
            ["https://example.com/a.png", "https://example.com/b.png"],
        )

    def test_text_chats_with_input_ids_need_no_media_support(self):
        text = dict(model="dummy", messages=[{"role": "user", "content": "hi"}])
        for mm_processor in (None, _expands()):
            with self.subTest(mm_processor=mm_processor):
                chat = _serving(self, mm_processor=mm_processor)
                routed = self._process(chat, text, input_ids=[1, 2])
                self.assertIsNone(routed.image_data)
                self.assertEqual(routed.prompt_ids, [1, 2])

    def test_media_a_processor_does_not_expand_is_rejected(self):
        from sglang.srt.multimodal.modality import Modality

        video = deepcopy(BODY)
        video["messages"][1]["content"].append(
            {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}
        )
        for mm_processor, body, kind in [
            (None, BODY, "image"),
            (_expands(), BODY, "image"),
            (_expands(Modality.VIDEO), BODY, "image"),
            (_expands(Modality.IMAGE), video, "video"),
        ]:
            with self.subTest(mm_processor=mm_processor, kind=kind):
                chat = _serving(self, mm_processor=mm_processor)
                with self.assertRaisesRegex(
                    ValueError, f"input_ids with {kind} content"
                ):
                    self._process(chat, body, input_ids=[1, 2, 3])

    def test_conversation_templates_do_not_collect(self):
        from sglang.srt.multimodal.modality import Modality

        chat = _serving(self, mm_processor=_expands(Modality.IMAGE))
        chat.template_manager.chat_template_name = "chatml"
        with self.assertRaisesRegex(ValueError, "input_ids with image content"):
            self._process(chat, BODY, input_ids=[1, 2, 3])

    def test_supports_image_input_ids_property(self):
        from sglang.srt.multimodal.modality import Modality

        capable = _serving(self, mm_processor=_expands(Modality.IMAGE))
        self.assertTrue(capable.supports_image_input_ids)
        fp1 = capable.image_input_ids_template_fingerprint
        self.assertIsInstance(fp1, str)
        self.assertEqual(len(fp1), 64)
        capable.default_chat_template_kwargs = {"chat_template": "{{ messages }}"}
        self.assertNotEqual(capable.image_input_ids_template_fingerprint, fp1)

        no_mm = _serving(self, mm_processor=None)
        self.assertFalse(no_mm.supports_image_input_ids)
        self.assertIsNone(no_mm.image_input_ids_template_fingerprint)

        no_image = _serving(self, mm_processor=_expands(Modality.VIDEO))
        self.assertFalse(no_image.supports_image_input_ids)

        non_jinja = _serving(self, mm_processor=_expands(Modality.IMAGE))
        non_jinja.template_manager.chat_template_name = "chatml"
        self.assertFalse(non_jinja.supports_image_input_ids)

        encoding_spec = _serving(self, mm_processor=_expands(Modality.IMAGE))
        encoding_spec.chat_encoding_spec = "kimi_k3"
        self.assertFalse(encoding_spec.supports_image_input_ids)

    def test_string_template_preserves_media_placeholders(self):
        from sglang.srt.multimodal.modality import Modality

        serving = _serving(
            self,
            mm_processor=_expands(
                Modality.IMAGE,
                string_content_media_placeholders={"image": "<image>"},
            ),
        )
        processed, media = serving._template_messages_and_media(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        _image("https://example.test/a.png"),
                    ],
                }
            ],
            "string",
            is_multimodal=True,
        )
        self.assertEqual(processed[0]["content"], "what is this<image>")
        self.assertEqual(len(media[0]), 1)


if __name__ == "__main__":
    unittest.main()
