"""Unit tests for srt/parser/conversation.py"""

import json
import os
import tempfile
import unittest

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageContentAudioURL,
    ChatCompletionMessageContentAudioURLPart,
    ChatCompletionMessageContentImagePart,
    ChatCompletionMessageContentImageURL,
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageContentVideoURL,
    ChatCompletionMessageGenericParam,
    ChatCompletionMessageUserParam,
    ChatCompletionRequest,
)
from sglang.srt.parser.conversation import (
    Conversation,
    SeparatorStyle,
    _get_full_multimodal_text_prompt,
    chat_template_exists,
    chat_templates,
    generate_chat_conv,
    generate_embedding_convs,
    get_conv_template_by_model_path,
    get_model_type,
    register_conv_template,
)
from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


def _prompt(style, roles, turns, *, name="test", system_message="", **options):
    """Alternate the two roles. None marks an unfinished turn."""
    return Conversation(
        name=name,
        system_message=system_message,
        roles=roles,
        messages=[[roles[i % 2], text] for i, text in enumerate(turns)],
        sep_style=style,
        **options,
    ).get_prompt()


class TestConversationGetPrompt(CustomTestCase):
    def test_add_colon_single(self):
        """Test prompt generation with ADD_COLON_SINGLE style."""
        prompt = _prompt(
            SeparatorStyle.ADD_COLON_SINGLE,
            ("User", "Assistant"),
            ["Hello", "Hi", None],
            system_message="System msg",
            sep="\n",
        )
        self.assertIn("System msg\n", prompt)
        self.assertIn("User: Hello\n", prompt)
        self.assertIn("Assistant: Hi\n", prompt)
        self.assertTrue(prompt.endswith("User:"))

    def test_add_colon_two(self):
        """Test prompt generation with ADD_COLON_TWO style (alternating separators)."""
        prompt = _prompt(
            SeparatorStyle.ADD_COLON_TWO,
            ("User", "Assistant"),
            ["Q", "A", None],
            system_message="Sys",
            sep="<s1>",
            sep2="<s2>",
        )
        self.assertIn("User: Q<s1>", prompt)
        self.assertIn("Assistant: A<s2>", prompt)
        self.assertTrue(prompt.endswith("User:"))

    def test_chatml(self):
        """Test prompt generation with CHATML style."""
        prompt = _prompt(
            SeparatorStyle.CHATML,
            ("<|im_start|>user", "<|im_start|>assistant"),
            ["Hello", None],
            system_message="<|im_start|>system\nYou are helpful",
            sep="<|im_end|>",
        )
        self.assertIn("You are helpful<|im_end|>", prompt)
        self.assertIn("<|im_start|>user\nHello<|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_llama3(self):
        """Test prompt generation with LLAMA3 style."""
        prompt = _prompt(
            SeparatorStyle.LLAMA3,
            ("user", "assistant"),
            ["Hi", None],
            system_message="<|start_header_id|>system<|end_header_id|>\n\nBe helpful<|eot_id|>",
        )
        self.assertIn("Be helpful<|eot_id|>", prompt)
        self.assertIn(
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>", prompt
        )
        self.assertTrue(
            prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
        )

    def test_no_colon_single(self):
        """Test prompt generation with NO_COLON_SINGLE style."""
        prompt = _prompt(
            SeparatorStyle.NO_COLON_SINGLE,
            ("[USER]", "[ASST]"),
            ["Hello", None],
            sep="\n",
        )
        self.assertIn("[USER]Hello\n", prompt)
        self.assertTrue(prompt.endswith("[ASST]"))

    def test_empty_system_message(self):
        """Test that empty system message produces empty prefix for LLAMA3."""
        prompt = _prompt(SeparatorStyle.LLAMA3, ("User", "Assistant"), ["Hello", None])
        self.assertNotIn("system", prompt.lower())

    def test_add_colon_space_single(self):
        """Test prompt generation with ADD_COLON_SPACE_SINGLE style."""
        prompt = _prompt(
            SeparatorStyle.ADD_COLON_SPACE_SINGLE,
            ("User", "Bot"),
            ["Hi", None],
            system_message="Sys",
            sep="\n",
        )
        self.assertIn("User: Hi\n", prompt)
        # None message should end with ": " (space after colon)
        self.assertTrue(prompt.endswith("Bot: "))

    def test_add_new_line_single(self):
        """Test prompt generation with ADD_NEW_LINE_SINGLE style."""
        prompt = _prompt(
            SeparatorStyle.ADD_NEW_LINE_SINGLE,
            ("User", "Bot"),
            ["Hi", None],
            system_message="Sys",
            sep="\n",
        )
        self.assertIn("User\nHi\n", prompt)
        self.assertTrue(prompt.endswith("Bot\n"))

    def test_no_colon_two(self):
        """Test prompt generation with NO_COLON_TWO style (alternating separators)."""
        prompt = _prompt(
            SeparatorStyle.NO_COLON_TWO,
            ("[U]", "[A]"),
            ["Q", "A", None],
            sep="<s1>",
            sep2="<s2>",
        )
        self.assertIn("[U]Q<s1>", prompt)
        self.assertIn("[A]A<s2>", prompt)
        self.assertTrue(prompt.endswith("[U]"))

    def test_llama2_without_system(self):
        """Test LLAMA2 without system message falls back to '[INST] ' prefix."""
        prompt = _prompt(
            SeparatorStyle.LLAMA2,
            ("[INST]", "[/INST]"),
            ["Hi", None],
            sep=" ",
            sep2=" </s><s>",
        )
        self.assertTrue(prompt.startswith("[INST] Hi"))

    def test_llama2_multi_turn(self):
        """Test LLAMA2 with multi-turn (i>0 uses tag+sep pattern)."""
        prompt = _prompt(
            SeparatorStyle.LLAMA2,
            ("[INST]", "[/INST]"),
            ["Q1", "A1", "Q2", None],
            system_message="<<SYS>>\nSys\n<</SYS>>\n\n",
            system_template="[INST] {system_message}",
            sep=" ",
            sep2=" </s><s>",
        )
        # i=0: message + " " (no tag prefix)
        self.assertIn("Q1 ", prompt)
        # i=1: tag + " " + message + sep2
        self.assertIn("[/INST] A1 </s><s>", prompt)

    def test_llama4(self):
        """Test prompt generation with LLAMA4 style."""
        prompt = _prompt(
            SeparatorStyle.LLAMA4,
            ("user", "assistant"),
            ["Hello", None],
            system_message="Be helpful",
            system_template="{system_message}",
        )
        self.assertIn("Be helpful", prompt)
        self.assertIn("<|header_start|>user<|header_end|>", prompt)
        self.assertIn("Hello<|eot|>", prompt)

    def test_llama4_empty_system(self):
        """Test LLAMA4 with empty system message omits system prefix."""
        prompt = _prompt(SeparatorStyle.LLAMA4, ("user", "assistant"), ["Hello", None])
        self.assertTrue(prompt.startswith("<|header_start|>user"))

    def test_chatglm3(self):
        """Test prompt generation with CHATGLM3 style."""
        prompt = _prompt(
            SeparatorStyle.CHATGLM3,
            ("<|user|>", "<|assistant|>"),
            ["Hi", None],
            system_message="<|system|>\nBe helpful",
        )
        self.assertIn("Be helpful", prompt)
        self.assertIn("<|user|>\nHi", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>"))

    def test_deepseek_chat(self):
        """Test prompt generation with DEEPSEEK_CHAT style."""
        prompt = _prompt(
            SeparatorStyle.DEEPSEEK_CHAT,
            ("User", "Assistant"),
            ["Q", "A", None],
            sep="\n\n",
            sep2="<end>",
        )
        self.assertIn("User: Q\n\n", prompt)
        self.assertIn("Assistant: A<end>", prompt)
        self.assertTrue(prompt.endswith("User:"))

    def test_robin(self):
        """Test prompt generation with ROBIN style."""
        prompt = _prompt(
            SeparatorStyle.ROBIN,
            ("###Human", "###Assistant"),
            ["Hi", None],
            system_message="Sys",
            sep="\n",
        )
        self.assertIn("###Human:\nHi\n", prompt)
        self.assertTrue(prompt.endswith("###Assistant:\n"))

    def test_falcon_chat(self):
        """Test prompt generation with FALCON_CHAT style."""
        prompt = _prompt(
            SeparatorStyle.FALCON_CHAT,
            ("User", "Falcon"),
            ["Hi", None],
            system_message="System prompt.",
            sep="\n",
        )
        self.assertIn("System prompt.\n", prompt)
        self.assertIn("User: Hi\n", prompt)
        self.assertTrue(prompt.endswith("Falcon:"))

    def test_metamath(self):
        """Test prompt generation with METAMATH style."""
        prompt = _prompt(
            SeparatorStyle.METAMATH,
            ("Query", "Response"),
            ["2+2?", None],
            sep="\n",
            sep2="Let's think step by step.\n",
        )
        self.assertIn("Query:\n2+2?\n", prompt)
        self.assertIn("Response: Let's think step by step.\n", prompt)

    def test_mpt(self):
        """Test prompt generation with MPT style."""
        prompt = _prompt(
            SeparatorStyle.MPT,
            ("<|user|>", "<|assistant|>"),
            ["Hi", None],
            system_message="<|system|>",
            sep="\n",
        )
        self.assertIn("<|user|>Hi\n", prompt)
        self.assertTrue(prompt.endswith("<|assistant|>"))

    def test_chatintern(self):
        """Test prompt generation with CHATINTERN style."""
        prompt = _prompt(
            SeparatorStyle.CHATINTERN,
            ("HUMAN", "BOT"),
            ["Hi", "Hello", None],
            sep="\n",
            sep2="</s>",
        )
        self.assertIn("<s>HUMAN:Hi\n", prompt)
        self.assertIn("BOT:Hello</s>", prompt)

    def test_dolly(self):
        """Test prompt generation with DOLLY style."""
        prompt = _prompt(
            SeparatorStyle.DOLLY,
            ("Instruction", "Response"),
            ["Q", "A", None],
            sep="\n\n",
            sep2="</s>",
        )
        self.assertIn("Instruction:\nQ\n\n", prompt)
        self.assertIn("Response:\nA</s>", prompt)
        self.assertTrue(prompt.endswith("Instruction:\n"))

    def test_phoenix(self):
        """Test prompt generation with PHOENIX style."""
        prompt = _prompt(SeparatorStyle.PHOENIX, ("Human", "Phoenix"), ["Hi", None])
        self.assertIn("Human: <s>Hi</s>", prompt)
        self.assertTrue(prompt.endswith("Phoenix: <s>"))

    def test_deepseek_vl2(self):
        """Test prompt generation with DeepSeekVL2 style."""
        prompt = _prompt(
            SeparatorStyle.DeepSeekVL2,
            ("User", "Assistant"),
            ["Q", None],
            system_message="Sys",
            sep="\n",
            sep2="<end>",
        )
        self.assertIn("Sys\n", prompt)
        self.assertIn("User: Q\n", prompt)
        self.assertTrue(prompt.endswith("Assistant:"))

    def test_deepseek_vl2_empty_system(self):
        """Test DeepSeekVL2 with empty system message omits system prefix."""
        prompt = _prompt(
            SeparatorStyle.DeepSeekVL2,
            ("User", "Assistant"),
            ["Q", None],
            sep="\n",
            sep2="<end>",
        )
        self.assertTrue(prompt.startswith("User: Q"))

    def test_gemma3(self):
        """Test prompt generation with GEMMA3 style (first message special)."""
        prompt = _prompt(
            SeparatorStyle.GEMMA3,
            ("<start>", "<model>"),
            ["Hello", "Hi", None],
            sep="<end>",
        )
        # First message: no role prefix, just message + sep
        self.assertTrue(prompt.startswith("Hello<end>"))
        # Subsequent: role + message + sep
        self.assertIn("<model>Hi<end>", prompt)

    def test_rwkv(self):
        """Test prompt generation with RWKV style (newline replacement)."""
        prompt = _prompt(
            SeparatorStyle.RWKV, ("Bob", "Alice"), ["Hello\n\nWorld", None]
        )
        # RWKV replaces \n\n with \n in message
        self.assertIn("Bob: Hello\nWorld\n\n", prompt)

    def test_qwen2_vl_embed(self):
        """Test prompt generation with QWEN2_VL_EMBED style."""
        prompt = _prompt(
            SeparatorStyle.QWEN2_VL_EMBED,
            ("user", "assistant"),
            ["Hi", None],
            system_message="Sys",
            sep="\n",
            stop_str="<|endoftext|>",
        )
        self.assertIn("user\nHi\n", prompt)
        self.assertTrue(prompt.endswith("<|endoftext|>"))

    def test_chatglm(self):
        """Test prompt generation with CHATGLM style (round numbering)."""
        prompt = _prompt(
            SeparatorStyle.CHATGLM,
            ("问", "答"),
            ["Hello", "Hi", None],
            name="chatglm",
            sep="\n",
        )
        self.assertIn("[Round 0]\n", prompt)
        self.assertIn("问：Hello\n", prompt)
        self.assertIn("答：Hi\n", prompt)
        self.assertTrue(prompt.endswith("问："))

    def test_chatglm2_round_offset(self):
        """Test CHATGLM style with chatglm2 name (round starts at 1 instead of 0)."""
        prompt = _prompt(
            SeparatorStyle.CHATGLM,
            ("问", "答"),
            ["Hello", None],
            name="chatglm2",
            sep="\n",
        )
        self.assertIn("[Round 1]\n", prompt)

    def test_chatglm_with_system(self):
        """Test CHATGLM with non-empty system message."""
        prompt = _prompt(
            SeparatorStyle.CHATGLM,
            ("问", "答"),
            ["Hi", None],
            name="chatglm",
            system_message="You are helpful",
            sep="\n",
        )
        self.assertTrue(prompt.startswith("You are helpful\n"))

    def test_qwen2_audio(self):
        """Test QWEN2_AUDIO style with audio token counter replacement."""
        prompt = _prompt(
            SeparatorStyle.QWEN2_AUDIO,
            ("user", "assistant"),
            ["Listen: <audio>{idx}</audio> and <audio>{idx}</audio>", None],
            sep="\n",
            audio_token="<audio>{idx}</audio>",
        )
        # Audio tokens should be replaced with counter: idx=1, idx=2
        self.assertIn("<audio>1</audio>", prompt)
        self.assertIn("<audio>2</audio>", prompt)
        self.assertNotIn("{idx}", prompt)

    def test_paddle_ocr(self):
        """Test prompt generation with PADDLE_OCR style."""
        prompt = _prompt(
            SeparatorStyle.PADDLE_OCR,
            ("USER", "ASSISTANT"),
            ["Describe image", None],
            sep="<eos>",
        )
        self.assertIn("USER: Describe image", prompt)
        self.assertTrue(prompt.endswith("ASSISTANT: "))

    def test_paddle_ocr_with_image_token(self):
        """Test PADDLE_OCR strips newline after image token for USER role."""
        prompt = _prompt(
            SeparatorStyle.PADDLE_OCR,
            ("USER", "ASSISTANT"),
            ["<image>\nDescribe this", "It shows a cat"],
            sep="<eos>",
            image_token="<image>",
        )
        # image_token + "\n" should be replaced with just image_token
        self.assertIn("USER: <image>Describe this\n", prompt)
        self.assertIn("ASSISTANT: It shows a cat<eos>", prompt)

    def test_invalid_sep_style_raises(self):
        """Test that an invalid SeparatorStyle raises ValueError."""
        conv = Conversation(
            name="test",
            system_message="",
            roles=("A", "B"),
            messages=[["A", "Hi"]],
            sep_style=999,
            sep="\n",
        )
        with self.assertRaises(ValueError):
            conv.get_prompt()


class TestConversationMethods(CustomTestCase):
    def _make_conv(self):
        return Conversation(
            name="test",
            roles=("User", "Assistant"),
            messages=[],
            sep_style=SeparatorStyle.ADD_COLON_SINGLE,
            sep="\n",
        )

    def test_copy_is_independent(self):
        """Test that copy() creates an independent conversation."""
        conv = self._make_conv()
        conv.append_message("User", "Hello")
        copied = conv.copy()
        copied.append_message("Assistant", "Hi")
        self.assertEqual(len(conv.messages), 1)
        self.assertEqual(len(copied.messages), 2)


class TestTemplateRegistry(CustomTestCase):
    def test_builtin_templates_exist(self):
        """Test that common built-in templates are registered."""
        self.assertTrue(chat_template_exists("chatml"))
        self.assertTrue(chat_template_exists("llama-2"))

    def test_register_duplicate_raises(self):
        """Test that registering a duplicate name without override raises."""
        with self.assertRaises(AssertionError):
            register_conv_template(
                Conversation(
                    name="chatml",
                    roles=("A", "B"),
                    messages=[],
                    sep_style=SeparatorStyle.CHATML,
                    sep="",
                )
            )

    def test_get_conv_template_by_model_path_returns_none_for_unknown(self):
        """Test that unknown model path returns None."""
        result = get_conv_template_by_model_path("totally-unknown-model-xyz")
        self.assertIsNone(result)

    def test_get_conv_template_by_model_path_vicuna(self):
        """Test that vicuna model path is matched correctly."""
        result = get_conv_template_by_model_path("lmsys/vicuna-7b-v1.5")
        self.assertEqual(result, "vicuna_v1.1")

    def test_get_conv_template_by_model_path_internvl(self):
        """Test that internvl model path is matched correctly."""
        result = get_conv_template_by_model_path("OpenGVLab/InternVL2-8B")
        self.assertEqual(result, "internvl-2-5")

    def test_get_conv_template_by_model_path_deepseek_vl2(self):
        """Test that deepseek-vl2 model path is matched correctly."""
        result = get_conv_template_by_model_path("deepseek-ai/deepseek-vl2")
        self.assertEqual(result, "deepseek-vl2")

    def test_get_conv_template_by_model_path_whisper(self):
        """Test that whisper model path is matched correctly."""
        result = get_conv_template_by_model_path("openai/whisper-large-v3")
        self.assertEqual(result, "whisper")

    def test_get_conv_template_by_model_path_janus(self):
        """Test that janus model path is matched correctly."""
        result = get_conv_template_by_model_path("deepseek-ai/Janus-Pro-7B")
        self.assertEqual(result, "janus-pro")

    def test_get_conv_template_by_model_path_phi4_mm(self):
        """Test that phi-4-multimodal model path is matched correctly."""
        result = get_conv_template_by_model_path("microsoft/phi-4-multimodal")
        self.assertEqual(result, "phi-4-mm")

    def test_get_conv_template_by_model_path_llava_next(self):
        """Test that llava-next-video-34b model path returns chatml-llava."""
        result = get_conv_template_by_model_path("llava-hf/llava-next-video-34b")
        self.assertEqual(result, "chatml-llava")

    def test_get_conv_template_by_model_path_paddle_ocr(self):
        """Test that paddleocr model path is matched correctly."""
        result = get_conv_template_by_model_path("PaddleOCR/PaddleOCR-2.9")
        self.assertEqual(result, "paddle-ocr")

    def test_get_conv_template_by_model_path_deepseek_ocr(self):
        """Test that deepseek-ocr model path is matched correctly."""
        result = get_conv_template_by_model_path("deepseek-ai/deepseek-ocr-base")
        self.assertEqual(result, "deepseek-ocr")

    def test_get_conv_template_by_model_path_points(self):
        """Test that points model path is matched correctly."""
        result = get_conv_template_by_model_path("WePOINTS/points-v1.5")
        self.assertEqual(result, "points-v15-chat")

    def test_get_conv_template_by_model_path_minicpm_v(self):
        """Test that minicpm-v model path returns minicpmv."""
        result = get_conv_template_by_model_path("openbmb/MiniCPM-V-2_6")
        self.assertEqual(result, "minicpmv")

    def test_get_conv_template_by_model_path_minicpm_v_4_5(self):
        """Test that MiniCPM-V 4.5 matches minicpmv-4.5 by path and config.json."""
        self.assertEqual(
            get_conv_template_by_model_path("openbmb/MiniCPM-V-4_5"), "minicpmv-4.5"
        )
        self.assertEqual(
            get_conv_template_by_model_path("openbmb/MiniCPM-V-4.5"), "minicpmv-4.5"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "minicpmv", "version": 4.5}, f)
            self.assertEqual(get_conv_template_by_model_path(tmpdir), "minicpmv-4.5")
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "minicpmv", "version": 2.6}, f)
            self.assertEqual(get_conv_template_by_model_path(tmpdir), "minicpmv")

    def test_minicpm_v_4_5_template_prompt_format(self):
        """Test minicpmv-4.5 omits default system prompt and trailing period."""
        conv = chat_templates["minicpmv-4.5"].copy()
        conv.append_message(conv.roles[0], "(<image>./</image>)\nDescribe this.")
        conv.append_message(conv.roles[1], None)
        self.assertEqual(
            conv.get_prompt(),
            "<|im_start|>user\n(<image>./</image>)\nDescribe this.<|im_end|>\n<|im_start|>assistant\n",
        )

        self.assertEqual(
            conv.enable_thinking_suffix,
            {True: "<think>\n", False: "<think>\n\n</think>\n\n"},
        )
        self.assertIsNone(chat_templates["minicpmv"].enable_thinking_suffix)

        conv_sys = chat_templates["minicpmv-4.5"].copy()
        conv_sys.system_message = "Be concise"
        conv_sys.append_message(conv_sys.roles[0], "Hi")
        conv_sys.append_message(conv_sys.roles[1], None)
        self.assertEqual(
            conv_sys.get_prompt(),
            "<|im_start|>system\nBe concise<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        )

    def test_get_conv_template_by_model_path_minicpm_o(self):
        """Test that minicpm-o model path returns minicpmo."""
        result = get_conv_template_by_model_path("openbmb/MiniCPM-o-2_6")
        self.assertEqual(result, "minicpmo")


class TestGenerateEmbeddingConvs(CustomTestCase):
    def test_text_only(self):
        """Test generating embedding conversations with text only."""
        convs = generate_embedding_convs(
            texts=["Hello world"],
            images=[None],
            videos=[None],
            template_name="chatml",
        )
        self.assertEqual(len(convs), 1)
        self.assertEqual(len(convs[0].messages), 2)
        self.assertIn("Hello world", convs[0].messages[0][1])
        self.assertIsNone(convs[0].messages[1][1])  # assistant placeholder

    def test_with_image_and_video(self):
        """Test embedding conv with both image and video."""
        convs = generate_embedding_convs(
            texts=["Desc"],
            images=["http://example.com/img.jpg"],
            videos=["http://example.com/vid.mp4"],
            template_name="chatml",
        )
        msg = convs[0].messages[0][1]
        self.assertIn("<image>", msg)
        self.assertIn("<video>", msg)

    def test_none_text(self):
        """Test embedding conv with None text (only media)."""
        convs = generate_embedding_convs(
            texts=[None],
            images=["http://example.com/img.jpg"],
            videos=[None],
            template_name="chatml",
        )
        msg = convs[0].messages[0][1]
        self.assertIn("<image>", msg)
        # None text should not produce "None" string
        self.assertNotIn("None", msg)


class TestGetFullMultimodalTextPrompt(CustomTestCase):
    def test_preserves_existing_tokens(self):
        """Test that existing tokens in prompt are preserved."""
        result = _get_full_multimodal_text_prompt(
            "<image>", 2, "<image> What about this?"
        )
        self.assertEqual(result.count("<image>"), 2)

    def test_all_tokens_present_no_addition(self):
        """Test no addition when all tokens are already present."""
        result = _get_full_multimodal_text_prompt("<image>", 2, "<image> and <image>")
        self.assertEqual(result, "<image> and <image>")

    def test_more_tokens_than_data_raises(self):
        """Test that more placeholders than data items raises ValueError."""
        with self.assertRaises(ValueError):
            _get_full_multimodal_text_prompt("<image>", 1, "<image> <image>")

    def test_tokens_joined_with_newline(self):
        """Test that missing tokens are joined with newlines before prompt."""
        result = _get_full_multimodal_text_prompt("<image>", 3, "text")
        # 3 images, 0 in prompt → 3 added, joined by \n, then \n before text
        lines = result.split("\n")
        self.assertEqual(lines[0], "<image>")
        self.assertEqual(lines[1], "<image>")
        self.assertEqual(lines[2], "<image>")
        self.assertEqual(lines[3], "text")


def _user(content):
    return ChatCompletionMessageUserParam(role="user", content=content)


def _text(text):
    return ChatCompletionMessageContentTextPart(type="text", text=text)


def _image(url):
    return ChatCompletionMessageContentImagePart(
        type="image_url", image_url=ChatCompletionMessageContentImageURL(url=url)
    )


class TestGenerateChatConv(CustomTestCase):
    """Test generate_chat_conv with real Pydantic message objects."""

    def _make_request(self, messages):
        """Create a real ChatCompletionRequest with given messages."""
        return ChatCompletionRequest(messages=messages, model="test")

    def test_json_template_with_two_separators(self):
        template = {
            "name": "_test_json_two_separators",
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
            "sep_style": "ADD_COLON_TWO",
            "sep": " ",
            "sep2": "</s>",
            "stop_str": ["</s>"],
        }
        manager = TemplateManager()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "template.json")
            with open(path, "w") as f:
                json.dump(template, f)
            manager._load_json_chat_template(path)
        self.addCleanup(chat_templates.pop, template["name"])
        request = self._make_request(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Next"},
            ]
        )
        conv = generate_chat_conv(request, manager.chat_template_name)
        self.assertEqual(conv.sep2, "</s>")
        self.assertEqual(
            conv.get_prompt(),
            "System\n User: Hello Assistant: Hi</s>User: Next Assistant:",
        )

    def test_simple_user_message(self):
        """Test basic user string message."""
        request = self._make_request([_user("Hello")])
        conv = generate_chat_conv(request, "chatml")
        # user message + blank assistant placeholder
        self.assertEqual(len(conv.messages), 2)
        self.assertIn("Hello", conv.messages[0][1])
        self.assertIsNone(conv.messages[1][1])

    def test_system_then_user(self):
        """Test system message followed by user message."""
        request = self._make_request(
            [
                ChatCompletionMessageGenericParam(role="system", content="Be helpful"),
                _user("Hi"),
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(conv.system_message, "Be helpful")
        self.assertIn("Hi", conv.messages[0][1])

    def test_system_message_as_list(self):
        """Test system message given as a single-element list of text parts."""
        request = self._make_request(
            [
                ChatCompletionMessageGenericParam(
                    role="system", content=[_text("System text")]
                ),
                _user("Hi"),
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(conv.system_message, "System text")

    def test_system_message_invalid_list_raises(self):
        """Test that system message with non-text content raises ValueError."""
        request = self._make_request(
            [
                ChatCompletionMessageGenericParam(
                    role="system", content=[_image("http://example.com/img.jpg")]
                ),
                _user("Hi"),
            ]
        )
        with self.assertRaises(ValueError):
            generate_chat_conv(request, "chatml")

    def test_multi_turn_conversation(self):
        """Test multi-turn user/assistant conversation."""
        request = self._make_request(
            [
                _user("What is 2+2?"),
                ChatCompletionMessageGenericParam(role="assistant", content="4"),
                _user("And 3+3?"),
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        # 3 explicit messages + 1 blank assistant placeholder
        self.assertEqual(len(conv.messages), 4)
        self.assertEqual(conv.messages[1][1], "4")
        self.assertIsNone(conv.messages[3][1])

    def test_assistant_message_as_list(self):
        """Test assistant message given as a single-element list of text parts."""
        request = self._make_request(
            [
                _user("Hi"),
                ChatCompletionMessageGenericParam(
                    role="assistant", content=[_text("Hello!")]
                ),
                _user("How are you?"),
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(conv.messages[1][1], "Hello!")

    def test_assistant_invalid_list_raises(self):
        """Test that assistant message with non-text content raises ValueError."""
        request = self._make_request(
            [
                _user("Hi"),
                ChatCompletionMessageGenericParam(
                    role="assistant", content=[_image("http://example.com/img.jpg")]
                ),
            ]
        )
        with self.assertRaises(ValueError):
            generate_chat_conv(request, "chatml")

    def test_user_message_with_image(self):
        """Test user message with image content part."""
        request = self._make_request(
            [
                _user(
                    [
                        _text("What's in this image?"),
                        _image("http://example.com/cat.jpg"),
                    ]
                )
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(len(conv.image_data), 1)
        self.assertEqual(conv.image_data[0].url, "http://example.com/cat.jpg")
        msg = conv.messages[0][1]
        self.assertIn("What's in this image?", msg)

    def test_user_message_with_video(self):
        """Test user message with video content part."""
        request = self._make_request(
            [
                _user(
                    [
                        _text("Describe this video"),
                        ChatCompletionMessageContentVideoPart(
                            type="video_url",
                            video_url=ChatCompletionMessageContentVideoURL(
                                url="http://example.com/vid.mp4"
                            ),
                        ),
                    ]
                )
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(len(conv.video_data), 1)
        self.assertEqual(conv.video_data[0], "http://example.com/vid.mp4")

    def test_user_message_with_audio(self):
        """Test user message with audio content part."""
        request = self._make_request(
            [
                _user(
                    [
                        _text("Transcribe this"),
                        ChatCompletionMessageContentAudioURLPart(
                            type="audio_url",
                            audio_url=ChatCompletionMessageContentAudioURL(
                                url="http://example.com/audio.wav"
                            ),
                        ),
                    ]
                )
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(len(conv.audio_data), 1)
        self.assertEqual(conv.audio_data[0], "http://example.com/audio.wav")

    def test_user_message_with_inline_audio(self):
        """Inline input_audio reaches the parser as a data URI.

        Built from raw dicts so the content parts go through validation the way
        a request body does, which is where the conversion happens; the parser
        itself only knows about `audio_url`.
        """
        request = self._make_request(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe this"},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "QUJD", "format": "wav"},
                        },
                    ],
                }
            ]
        )
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(len(conv.audio_data), 1)
        self.assertEqual(conv.audio_data[0], "data:audio/wav;base64,QUJD")

    def test_user_message_image_at_prefix(self):
        """Test image_token_at_prefix=True puts image token before text."""
        # Register a temporary template with image_token_at_prefix=True
        tmp_name = "_test_prefix_img"
        register_conv_template(
            Conversation(
                name=tmp_name,
                roles=("<|im_start|>user", "<|im_start|>assistant"),
                messages=[],
                sep_style=SeparatorStyle.CHATML,
                sep="<|im_end|>",
                image_token_at_prefix=True,
            )
        )
        try:
            request = self._make_request(
                [_user([_text("Describe"), _image("http://example.com/img.jpg")])]
            )
            conv = generate_chat_conv(request, tmp_name)
            msg = conv.messages[0][1]
            # Image token should be BEFORE "Describe"
            img_pos = msg.find("<image>")
            txt_pos = msg.find("Describe")
            self.assertGreater(txt_pos, img_pos)
        finally:
            del chat_templates[tmp_name]

    def test_deepseek_vl2_modality_supplement(self):
        """Test deepseek-vl2 modality supplement (add_token_as_needed path)."""
        request = self._make_request(
            [
                _user(
                    [
                        _text("Describe both"),
                        _image("http://example.com/img1.jpg"),
                        _image("http://example.com/img2.jpg"),
                    ]
                )
            ]
        )
        conv = generate_chat_conv(request, "deepseek-vl2")
        self.assertEqual(len(conv.image_data), 2)
        msg = conv.messages[0][1]
        # deepseek-vl2 uses _get_full_multimodal_text_prompt to add image tokens
        self.assertIn("Describe both", msg)

    def test_unknown_role_raises(self):
        """Test that an unknown message role raises ValueError."""
        request = self._make_request([_user("Hi")])
        # Manually inject a message with unknown role
        from types import SimpleNamespace

        request.__dict__["messages"] = [SimpleNamespace(role="alien", content="Hi")]
        with self.assertRaises(ValueError):
            generate_chat_conv(request, "chatml")

    def test_user_message_many_images_adds_newline(self):
        """Test that >16 images triggers newline before text content."""
        image_parts = [_image(f"http://example.com/img{i}.jpg") for i in range(17)]
        content = [_text("Describe all")] + image_parts
        request = self._make_request([_user(content)])
        conv = generate_chat_conv(request, "chatml")
        self.assertEqual(len(conv.image_data), 17)
        # With >16 images, text content is prefixed with "\n"
        self.assertIn("\nDescribe all", conv.messages[0][1])


class TestGetModelType(CustomTestCase):
    def test_nonexistent_path_returns_none(self):
        """Test that a path without config.json returns None."""
        result = get_model_type("/nonexistent/path/abc123")
        self.assertIsNone(result)

    def test_valid_config_returns_model_type(self):
        """Test reading model_type from a real config.json file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"model_type": "llama", "hidden_size": 4096}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)
            result = get_model_type(tmpdir)
            self.assertEqual(result, "llama")

    def test_config_without_model_type_returns_none(self):
        """Test that config.json without model_type key returns None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"hidden_size": 4096}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)
            result = get_model_type(tmpdir)
            self.assertIsNone(result)

    def test_invalid_json_returns_none(self):
        """Test that malformed config.json returns None (JSONDecodeError)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                f.write("not valid json{{{")
            result = get_model_type(tmpdir)
            self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
