"""Unit tests for the Transformers modeling backend, no weight loading."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Gemma2Config, LlamaConfig, PaliGemmaConfig, SiglipVisionConfig

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.models.transformers import (  # noqa: E402
    TransformersForCausalLM,
    TransformersMultiModalForCausalLM,
    can_enable_torch_compile,
    sglang_flash_attention_forward,
)
from sglang.srt.runtime_context import get_parallel, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.parallel_groups import publish  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(rope_parameters):
    return SimpleNamespace(rope_scaling=None, rope_parameters=rope_parameters)


def _tiny_gemma2_config(*, attn_logit_softcapping=50.0, query_pre_attn_scalar=16):
    return Gemma2Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        query_pre_attn_scalar=query_pre_attn_scalar,
        attn_logit_softcapping=attn_logit_softcapping,
        sliding_window=4,
        vocab_size=64,
        max_position_embeddings=32,
        hidden_act="gelu_pytorch_tanh",
        hidden_activation="gelu_pytorch_tanh",
        architectures=["Gemma2ForCausalLM"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


class TestCanEnableTorchCompile(CustomTestCase):
    def test_dynamic_rope_layer_after_rope_free_layer_disables_compile(self):
        """A dynamic RoPE layer disables torch.compile wherever it sits among the layer types."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "dynamic"}}
        )
        self.assertFalse(can_enable_torch_compile(config))

    def test_rope_free_layer_types_keep_compile(self):
        """Layer types without RoPE (None) neither crash the check nor disable torch.compile."""
        config = _config(
            {"full_attention": None, "sliding_attention": {"rope_type": "default"}}
        )
        self.assertTrue(can_enable_torch_compile(config))

    def test_flat_dynamic_rope_disables_compile(self):
        config = _config({"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0})
        self.assertFalse(can_enable_torch_compile(config))


class TestTransformersAttentionSoftcap(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        self.enterContext(
            patch("sglang.srt.models.transformers.get_device", return_value="cpu")
        )
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )

    def test_gemma2_propagates_softcap_at_init_and_forward(self):
        config = _tiny_gemma2_config(
            attn_logit_softcapping=50.0, query_pre_attn_scalar=16
        )
        model = TransformersForCausalLM(config)

        self.assertEqual(
            [attn.logit_cap for attn in model.attention_instances.values()],
            [50.0, 50.0],
        )

        observed = []

        def fake_radix_forward(attn_self, q, k, v, forward_batch=None, **kwargs):
            observed.append(
                (attn_self.layer_id, attn_self.logit_cap, attn_self.scaling)
            )
            return torch.zeros_like(q)

        with patch.object(
            RadixAttention, "forward", autospec=True, side_effect=fake_radix_forward
        ):
            out = model._forward_hidden_states(
                input_ids=torch.tensor([1, 2, 3], dtype=torch.long),
                positions=torch.tensor([0, 1, 2], dtype=torch.long),
                forward_batch=SimpleNamespace(),
            )

        self.assertEqual(out.shape, (3, 32))
        self.assertEqual(observed, [(0, 50.0, 0.25), (1, 50.0, 0.25)])

    def test_multimodal_nested_text_config_propagates_softcap(self):
        text_config = _tiny_gemma2_config(attn_logit_softcapping=42.0)
        vision_config = SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=14,
            patch_size=14,
        )
        config = PaliGemmaConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=32,
            architectures=["PaliGemmaForConditionalGeneration"],
        )
        model = TransformersMultiModalForCausalLM(config)
        self.assertEqual(
            [attn.logit_cap for attn in model.attention_instances.values()],
            [42.0, 42.0],
        )

    def test_disabled_or_absent_softcap_stays_zero_float(self):
        configs = [
            ("gemma2_none", _tiny_gemma2_config(attn_logit_softcapping=None)),
            (
                "llama_no_attr",
                LlamaConfig(
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    vocab_size=64,
                    max_position_embeddings=32,
                    architectures=["LlamaForCausalLM"],
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                ),
            ),
        ]
        for label, config in configs:
            with self.subTest(config=label):
                model = TransformersForCausalLM(config)
                for attn in model.attention_instances.values():
                    self.assertIsInstance(attn.logit_cap, float)
                    self.assertEqual(attn.logit_cap, 0.0)

                observed_caps = []

                def fake_radix_forward(
                    attn_self, q, k, v, forward_batch=None, **kwargs
                ):
                    observed_caps.append(attn_self.logit_cap)
                    return torch.zeros_like(q)

                with patch.object(
                    RadixAttention,
                    "forward",
                    autospec=True,
                    side_effect=fake_radix_forward,
                ):
                    model._forward_hidden_states(
                        input_ids=torch.tensor([1, 2], dtype=torch.long),
                        positions=torch.tensor([0, 1], dtype=torch.long),
                        forward_batch=SimpleNamespace(),
                    )
                self.assertTrue(
                    all(cap == 0.0 and isinstance(cap, float) for cap in observed_caps)
                )

    def test_flash_attention_adapter_handles_dynamic_softcap_kwarg(self):
        attn = RadixAttention(
            num_heads=2,
            head_dim=8,
            scaling=8**-0.5,
            num_kv_heads=2,
            layer_id=0,
            logit_cap=0.0,
        )
        instances = {0: attn}
        module = SimpleNamespace(layer_idx=0)
        q = torch.zeros(1, 2, 3, 8)
        k = torch.zeros(1, 2, 3, 8)
        v = torch.zeros(1, 2, 3, 8)

        seen_caps = []

        def fake_radix_forward(
            attn_self, q_in, k_in, v_in, forward_batch=None, **kwargs
        ):
            seen_caps.append(attn_self.logit_cap)
            return q_in

        with patch.object(
            RadixAttention, "forward", autospec=True, side_effect=fake_radix_forward
        ):
            # Runtime softcap override updates RadixAttention before forward runs.
            sglang_flash_attention_forward(
                module,
                q,
                k,
                v,
                attention_mask=None,
                attention_instances=instances,
                forward_batch=SimpleNamespace(),
                softcap=30.0,
            )
            # Omitting softcap preserves the configured logit_cap.
            sglang_flash_attention_forward(
                module,
                q,
                k,
                v,
                attention_mask=None,
                attention_instances=instances,
                forward_batch=SimpleNamespace(),
            )
            # Explicit softcap=None resets logit_cap to 0.0 float.
            sglang_flash_attention_forward(
                module,
                q,
                k,
                v,
                attention_mask=None,
                attention_instances=instances,
                forward_batch=SimpleNamespace(),
                softcap=None,
            )
            # Non-positive softcap clamps to 0.0 float.
            sglang_flash_attention_forward(
                module,
                q,
                k,
                v,
                attention_mask=None,
                attention_instances=instances,
                forward_batch=SimpleNamespace(),
                softcap=-5.0,
            )

        self.assertEqual(seen_caps, [30.0, 30.0, 0.0, 0.0])
        self.assertIsInstance(attn.logit_cap, float)


if __name__ == "__main__":
    unittest.main()
