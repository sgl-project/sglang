"""Unit tests for MiniCPM-V 4.5 Resampler4_5 2D positional embedding placement
and minicpmv-4.5 chat template enable_thinking handling.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.models.minicpmv import Resampler4_5
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _IdentityLinear(nn.Module):
    def forward(self, x):
        return x, None


class _SpyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.captured = {}

    def forward(self, query, key, value, key_padding_mask=None):
        self.captured = {
            "query": query.detach().clone(),
            "key": key.detach().clone(),
            "value": value.detach().clone(),
            "key_padding_mask": key_padding_mask.detach().clone(),
        }
        return query, None


class TestMiniCPMV45ResamplerAndTemplate(unittest.TestCase):
    def test_resampler45_adds_2d_pos_embed_to_key_not_value(self):
        """Resampler4_5 must compute k = x + pos_embed_2d and v = x (matching HF)."""
        embed_dim = 16
        resampler = object.__new__(Resampler4_5)
        nn.Module.__init__(resampler)
        resampler.embed_dim = embed_dim
        resampler.num_queries = 4
        resampler.max_size = (8, 8)
        resampler.max_temporal_size = 16
        resampler._set_2d_pos_cache(resampler.max_size, device="cpu")
        resampler._set_temporal_pos_cache(resampler.max_temporal_size, device="cpu")

        resampler.query = nn.Parameter(torch.zeros(4, embed_dim))
        resampler.kv_proj = _IdentityLinear()
        resampler.ln_q = nn.Identity()
        resampler.ln_kv = nn.Identity()
        resampler.ln_post = nn.Identity()
        resampler.proj = nn.Parameter(torch.eye(embed_dim))
        spy_attn = _SpyAttention()
        resampler.attn = spy_attn

        torch.manual_seed(0)
        x = torch.randn(2, 6, embed_dim)
        tgt_sizes = torch.tensor([[2, 3], [2, 2]], dtype=torch.int32)

        resampler.forward(x, tgt_sizes)

        expected_v = x.permute(1, 0, 2)  # (L, B, D)
        pos0 = resampler.pos_embed[:2, :3, :].reshape(6, embed_dim)
        pos1 = torch.cat(
            [
                resampler.pos_embed[:2, :2, :].reshape(4, embed_dim),
                torch.zeros(2, embed_dim),
            ],
            dim=0,
        )
        expected_pos_2d = torch.stack([pos0, pos1], dim=1)  # (L, B, D)
        expected_k = expected_v + expected_pos_2d

        torch.testing.assert_close(spy_attn.captured["value"], expected_v)
        torch.testing.assert_close(spy_attn.captured["key"], expected_k)
        # Guard against the swapped regression (k=x, v=x+pos_embed_2d)
        self.assertGreater(
            (spy_attn.captured["key"] - spy_attn.captured["value"]).abs().max().item(),
            0.5,
        )

    def test_minicpmv45_apply_conversation_template_enable_thinking(self):
        """_apply_conversation_template must honor enable_thinking for minicpmv-4.5."""
        dummy_server = object.__new__(OpenAIServingChat)
        dummy_server.template_manager = SimpleNamespace(
            chat_template_name="minicpmv-4.5"
        )
        dummy_server.default_chat_template_kwargs = {}
        dummy_server._doc_splitter = None
        dummy_server._reasoning_detector = None
        dummy_server.reasoning_parser = None
        dummy_server.tokenizer_manager = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda s: [1, 2, 3])
        )

        def _make_req(ctk=None):
            payload = {
                "model": "openbmb/MiniCPM-V-4_5",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/a.png"},
                            },
                            {"type": "text", "text": "What is this?"},
                        ],
                    }
                ],
            }
            if ctk is not None:
                payload["chat_template_kwargs"] = ctk
            return ChatCompletionRequest.model_validate(payload)

        res_false = OpenAIServingChat._apply_conversation_template(
            dummy_server, _make_req({"enable_thinking": False}), is_multimodal=True
        )
        self.assertTrue(
            res_false.prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        )
        self.assertNotIn("You are a helpful assistant", res_false.prompt)

        res_true = OpenAIServingChat._apply_conversation_template(
            dummy_server, _make_req({"enable_thinking": True}), is_multimodal=True
        )
        self.assertTrue(res_true.prompt.endswith("<|im_start|>assistant\n<think>\n"))

        res_omit = OpenAIServingChat._apply_conversation_template(
            dummy_server, _make_req(None), is_multimodal=True
        )
        self.assertTrue(res_omit.prompt.endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()
