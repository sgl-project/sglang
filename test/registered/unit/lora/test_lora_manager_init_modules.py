# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""LoRA attachment and target-validation contracts."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.lora import lora_manager as lora_manager_module
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# A VL model whose vision tower nests under `layers.<i>.` just like the decoder,
# so get_layer_id() resolves both to layer 0 and only should_apply_lora can tell
# them apart.
LANGUAGE_QKV = "language_model.model.layers.0.mixer.qkv_proj"
VISION_QKV = "vision_model.encoder.layers.0.attn.attn.qkv_proj"
LANGUAGE_EMBED_TOKENS = "language_model.model.embed_tokens"


class _TiedEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.org_vocab_size = 8
        self.embedding_dim = 4
        self.weight = torch.nn.Parameter(torch.randn(8, 4))


class _ParallelLMHead(torch.nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        params_dtype,
        org_num_embeddings,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=params_dtype)
        )


class TestTiedLMHeadLoRA(CustomTestCase):
    def test_tied_head_gets_independent_wrapper_with_shared_base_weight(self):
        """An lm_head-only adapter must survive tied input/output embeddings."""
        model = torch.nn.Module()
        tied_embedding = _TiedEmbedding()
        model.embed_tokens = tied_embedding
        model.lm_head = tied_embedding

        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = model
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=0)
        manager.target_modules = {"lm_head"}
        wrapped_lm_head = object()

        inkling_module = types.ModuleType("sglang.srt.models.inkling_common.dense_mlp")
        inkling_module.InklingBatchDenseMLP = type("InklingBatchDenseMLP", (), {})

        with (
            patch.object(lora_manager_module, "ParallelLMHead", _ParallelLMHead),
            patch.object(
                manager, "set_lora_module", return_value=wrapped_lm_head
            ) as set_lora_module,
            patch.dict(
                sys.modules,
                {"sglang.srt.models.inkling_common.dense_mlp": inkling_module},
            ),
        ):
            manager.init_lora_modules()

        self.assertIsNot(model.lm_head, model.embed_tokens)
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)
        self.assertIs(manager.lm_head_module, wrapped_lm_head)
        set_lora_module.assert_called_once_with("lm_head", model.lm_head)


class TestShouldApplyLoRAGate(CustomTestCase):
    """init_lora_modules wraps only modules that should_apply_lora admits."""

    @staticmethod
    def _manager(modules, target_modules):
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = SimpleNamespace(
            named_modules=lambda: modules,
            should_apply_lora=lambda name: name.startswith(
                "language_model.model.layers."
            ),
        )
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=1)
        manager.target_modules = target_modules
        return manager

    def test_vision_tower_module_sharing_a_target_name_is_skipped(self):
        """The vision tower's qkv_proj is skipped while the decoder's is wrapped,
        and the gate stays below the embed_tokens / lm_head handling, which sits
        outside the gated prefix and must still be wrapped."""
        embed_tokens = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
        manager = self._manager(
            modules=[
                (LANGUAGE_QKV, torch.nn.Module()),
                (VISION_QKV, torch.nn.Module()),
                (LANGUAGE_EMBED_TOKENS, embed_tokens),
            ],
            target_modules={"qkv_proj", "embed_tokens"},
        )

        with patch.object(manager, "set_lora_module", side_effect=lambda name, _: name):
            manager.init_lora_modules()

        self.assertEqual(list(manager.lora_modules[0]), [LANGUAGE_QKV])
        self.assertEqual(manager.embed_tokens_module, LANGUAGE_EMBED_TOKENS)


class TestLoRAWeightLoading(CustomTestCase):
    def _manager(self, model, targets):
        from sglang.srt.runtime_context import get_context, get_parallel

        args = self.enterContext(get_context().override_server_args())
        self.enterContext(get_parallel().override(tp_rank=0))
        return LoRAManager(
            model,
            model.config,
            2,
            None,
            torch.float32,
            args,
            lora_backend="triton_v2",
            max_lora_rank=2,
            target_modules=targets,
        )

    def _load(self, manager, weights):
        return manager.load_lora_adapter_from_tensors(
            LoRARef("id", "test", "test", False),
            weights,
            dict(peft_type="LORA", r=2, lora_alpha=2, target_modules="all-linear"),
        )

    def test_reject_incompatible_moe_hot_load_before_registration(self):
        model = torch.nn.Linear(8, 8)
        model.config = SimpleNamespace(
            num_hidden_layers=1, vocab_size=8, hidden_size=8, n_routed_experts=4
        )
        manager = self._manager(model, {"gate_up_proj", "down_proj"})
        key = "layers.0.mlp.experts.down_proj.lora_B.weight"
        # A 2D factor can overwrite the shared expert. A singleton updates only expert 0.
        for shape, error in (((8, 2), "expert dimension"), ((1, 8, 2), "shared-outer")):
            result = self._load(manager, {key: torch.ones(shape)})
            self.assertFalse(result.success)
            self.assertIn(error, result.error_message)
            self.assertFalse(manager.loras or manager.configs or manager.lora_refs)
        self.assertTrue(self._load(manager, {key: torch.ones(4, 8, 2)}).success)

    def test_fused_compressor_respects_partial_targets(self):
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor

        model = torch.nn.Module()
        model.config = SimpleNamespace(
            model_type="deepseek_v41",
            num_hidden_layers=1,
            vocab_size=8,
            hidden_size=8,
            head_dim=4,
            num_attention_heads=2,
        )
        model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.layers[0].compressor = DeepseekV41Compressor(
            8, 4, 2, 1e-6, fused_compress=True
        )
        manager = self._manager(model, {"compressor.wgate"})
        a, b = torch.ones(2, 8), torch.ones(4, 2)
        weights = {
            "layers.0.attn.compressor.wkv.lora_A.weight": a,
            "layers.0.attn.compressor.wkv.lora_B.weight": b,
            "layers.0.attn.compressor.wgate.lora_A.default.weight": 2 * a,
            "layers.0.attn.compressor.wgate.lora_B.default.weight": 2 * b,
        }
        self.assertTrue(self._load(manager, weights).success)
        manager.fetch_new_loras({"id"})
        pool = manager.memory_pool
        slot = pool.uid_to_buffer_id["id"]
        for buffers, factor in ((pool.A_buffer, a), (pool.B_buffer, b)):
            expected = torch.cat((torch.zeros_like(factor), 2 * factor))
            torch.testing.assert_close(
                buffers["compressor.wkv_gate"][0][slot], expected
            )


class TestAttentionGateTargets(CustomTestCase):
    def test_attention_gate_is_explicit_and_never_stacked_with_mlp(self):
        """The attention gate used to become gate_up_proj, colliding with MLP LoRA."""
        self.assertEqual(get_normalized_target_modules(["gate_proj"]), {"gate_up_proj"})
        self.assertEqual(
            get_normalized_target_modules(
                ["model.layers.0.self_attn.gate_proj", "mlp.gate_proj"]
            ),
            {"self_attn.gate_proj", "gate_up_proj"},
        )
        prefix = "base_model.model.model.layers.0."
        attn_key = prefix + "self_attn.gate_proj.lora_A.weight"
        mlp_key = prefix + "mlp.gate_proj.lora_A.weight"
        up_key = prefix + "mlp.up_proj.lora_A.weight"
        attn, gate, up = [torch.full((2, 8), x) for x in (1.0, 2.0, 3.0)]
        adapter = LoRAAdapter(
            uid="gate",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=2,
                    target_modules=["self_attn.gate_proj", "gate_proj", "up_proj"],
                )
            ),
            base_hf_config=SimpleNamespace(num_hidden_layers=1),
            load_config=None,
            lora_backend=None,
        )
        adapter.initialize_weights_from_tensors(
            {attn_key: attn, mlp_key: gate, up_key: up}
        )
        weights = adapter.layers[0].weights
        self.assertEqual(
            set(weights), {attn_key, mlp_key.replace("gate_proj", "gate_up_proj")}
        )
        torch.testing.assert_close(weights[attn_key], attn)
        torch.testing.assert_close(
            weights[mlp_key.replace("gate_proj", "gate_up_proj")], torch.cat((gate, up))
        )


class TestFusedQkvAPartialTargets(CustomTestCase):
    PREFIX = "base_model.model.model.layers.0.self_attn."

    def _adapter(self, target_modules):
        return LoRAAdapter(
            uid="fused-qkv-a",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=4,
                    lora_alpha=8,
                    target_modules=target_modules,
                )
            ),
            base_hf_config=SimpleNamespace(
                num_hidden_layers=1,
                hidden_size=64,
                q_lora_rank=32,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
            ),
            load_config=None,
            lora_backend=None,
        )

    def test_q_a_only_pads_the_kv_a_half_to_its_own_output_width(self):
        """An adapter targeting only q_a_proj must fill the fused B buffer's
        kv_a rows (kv_lora_rank + qk_rope_head_dim), not duplicate q's width."""
        r, hidden, q_out, kv_out = 4, 64, 32, 24
        q_a, q_b = torch.randn(r, hidden), torch.randn(q_out, r)
        adapter = self._adapter(["q_a_proj"])
        adapter.initialize_weights_from_tensors(
            {
                self.PREFIX + "q_a_proj.lora_A.weight": q_a,
                self.PREFIX + "q_a_proj.lora_B.weight": q_b,
            }
        )
        weights = adapter.layers[0].weights
        fused_a = self.PREFIX + "fused_qkv_a_proj_with_mqa.lora_A.weight"
        fused_b = self.PREFIX + "fused_qkv_a_proj_with_mqa.lora_B.weight"
        self.assertEqual(set(weights), {fused_a, fused_b})
        torch.testing.assert_close(
            weights[fused_a], torch.cat((q_a, torch.zeros_like(q_a)))
        )
        torch.testing.assert_close(
            weights[fused_b], torch.cat((q_b, torch.zeros(kv_out, r)))
        )

    def test_kv_a_only_fuses_with_zero_q_a_rows(self):
        """An adapter targeting only kv_a_proj_with_mqa must still normalize to
        fused_qkv_a_proj_with_mqa instead of keeping a key no buffer matches."""
        r, hidden, q_out, kv_out = 4, 64, 32, 24
        kv_a, kv_b = torch.randn(r, hidden), torch.randn(kv_out, r)
        adapter = self._adapter(["kv_a_proj_with_mqa"])
        adapter.initialize_weights_from_tensors(
            {
                self.PREFIX + "kv_a_proj_with_mqa.lora_A.weight": kv_a,
                self.PREFIX + "kv_a_proj_with_mqa.lora_B.weight": kv_b,
            }
        )
        weights = adapter.layers[0].weights
        fused_a = self.PREFIX + "fused_qkv_a_proj_with_mqa.lora_A.weight"
        fused_b = self.PREFIX + "fused_qkv_a_proj_with_mqa.lora_B.weight"
        self.assertEqual(set(weights), {fused_a, fused_b})
        torch.testing.assert_close(
            weights[fused_a], torch.cat((torch.zeros_like(kv_a), kv_a))
        )
        torch.testing.assert_close(
            weights[fused_b], torch.cat((torch.zeros(q_out, r), kv_b))
        )


if __name__ == "__main__":
    unittest.main()
