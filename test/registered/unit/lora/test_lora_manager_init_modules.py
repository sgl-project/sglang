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
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.lora import lora_manager as lora_manager_module
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.mem_pool import _fused_member_slot
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# A VL model whose vision tower nests under `layers.<i>.` just like the decoder,
# so get_layer_id() resolves both to layer 0 and only should_apply_lora can tell
# them apart.
LANGUAGE_QKV = "language_model.model.layers.0.mixer.qkv_proj"
VISION_QKV = "vision_model.encoder.layers.0.attn.attn.qkv_proj"
LANGUAGE_EMBED_TOKENS = "language_model.model.embed_tokens"
LANGUAGE_EXPERTS = "language_model.model.layers.0.mlp.experts"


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


class TestDeepseekV4RoutedExpertLoRA(CustomTestCase):
    @staticmethod
    def _v4_model():
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            hidden_size=128,
            q_lora_rank=32,
            num_attention_heads=4,
            head_dim=16,
            o_groups=2,
            o_lora_rank=8,
            moe_intermediate_size=64,
            n_shared_experts=2,
        )
        experts = FusedMoE.__new__(FusedMoE)
        experts.is_shared_fused_moe = False
        experts.num_fused_shared_experts = 0
        modules = [
            ("model.layers.0.mlp.shared_experts.gate_up_proj", torch.nn.Module()),
            ("model.layers.0.mlp.shared_experts.down_proj", torch.nn.Module()),
            ("model.layers.0.mlp.experts", experts),
            ("model.layers.0.self_attn.indexer.wq_b", torch.nn.Module()),
        ]
        model.named_modules = lambda: modules
        return model

    def test_routed_expert_lora_hooks(self):
        model = self._v4_model()
        self.assertTrue(model.should_apply_lora("model.layers.0.mlp.experts"))
        self.assertFalse(
            model.should_apply_lora("model.layers.0.self_attn.indexer.wq_b")
        )
        for raw, expected in (
            ("layers.*.ffn.experts.w1", "gate_proj"),
            ("layers.*.ffn.experts.w2", "down_proj"),
            ("layers.*.ffn.experts.w3", "up_proj"),
            ("layers.*.ffn.experts.*.w1", "gate_proj"),
            ("layers.0.ffn.experts.0.w2", "down_proj"),
            ("layers.*.ffn.shared_experts.w1", "gate_proj"),
        ):
            self.assertEqual(model.get_lora_target_module_name(raw), expected)
        self.assertEqual(model.get_hidden_dim("gate_up_proj_moe", 0), (128, 128))
        self.assertEqual(model.get_hidden_dim("down_proj_moe", 0), (64, 128))
        with self.assertRaises(KeyError):
            model.get_hidden_dim("indexer.wq_b", 0)

    def test_init_lora_modules_shared_only_vs_routed_targets(self):
        """Shared-only targets wrap shared_experts and skip routed mlp.experts;
        routed-expert targets wrap routed mlp.experts."""
        model = self._v4_model()
        shared_wrapped = {
            "model.layers.0.mlp.shared_experts.gate_up_proj",
            "model.layers.0.mlp.shared_experts.down_proj",
        }
        for prefix, expect_routed in (
            ("layers.*.ffn.shared_experts", False),
            ("layers.*.ffn.experts", True),
        ):
            raw_targets = [f"{prefix}.{leaf}" for leaf in ("w1", "w2", "w3")]
            with self.subTest(prefix=prefix):
                manager = LoRAManager.__new__(LoRAManager)
                manager.base_model = model
                manager.base_hf_config = SimpleNamespace(num_hidden_layers=1)
                manager.target_modules = get_normalized_target_modules(
                    raw_targets, base_model=model
                )
                manager.experts_shared_outer_loras = False
                manager.max_lora_rank = 8
                manager.lora_use_virtual_experts = False
                with patch.object(
                    manager, "set_lora_module", side_effect=lambda *_, **__: Mock()
                ):
                    manager.init_lora_modules()

                expected = (
                    shared_wrapped | {"model.layers.0.mlp.experts"}
                    if expect_routed
                    else shared_wrapped
                )
                self.assertEqual(set(manager.lora_modules[0]), expected)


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

    def test_a_moe_layer_is_wrapped_for_the_experts_it_serves(self):
        """Routed experts need their own target modules; a shared-expert sink or fused
        shared experts are also wrapped for the shared expert's."""
        shared = {"gate_up_proj", "down_proj"}
        routed = shared | {"gate_up_proj_moe", "down_proj_moe"}
        for serves, target_modules, wrapped in (
            ("routed", shared, False),
            ("routed", routed, True),
            ("routed and fused shared", shared, True),
            ("shared sink", shared, True),
        ):
            moe = FusedMoE.__new__(FusedMoE)
            moe.num_fused_shared_experts = int(serves == "routed and fused shared")
            moe.is_shared_fused_moe = serves == "shared sink"
            manager = self._manager(
                modules=[(LANGUAGE_EXPERTS, moe)], target_modules=target_modules
            )
            manager.experts_shared_outer_loras = False
            manager.max_lora_rank = 8
            manager.lora_use_virtual_experts = False
            with (
                self.subTest(serves=serves, target_modules=sorted(target_modules)),
                patch.object(
                    manager, "set_lora_module", side_effect=lambda *_, **__: Mock()
                ),
            ):
                manager.init_lora_modules()
                self.assertEqual(LANGUAGE_EXPERTS in manager.lora_modules[0], wrapped)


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
        self.assertEqual(
            get_normalized_target_modules(["gate_proj"]),
            {"gate_up_proj", "gate_up_proj_moe"},
        )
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
        self.assertEqual(set(weights), {attn_key, mlp_key, up_key})
        torch.testing.assert_close(weights[attn_key], attn)
        self.assertIsNone(_fused_member_slot(attn_key))
        self.assertEqual(_fused_member_slot(mlp_key), ("gate_up_proj", 0))
        self.assertEqual(_fused_member_slot(up_key), ("gate_up_proj", 1))


class TestTargetValidation(CustomTestCase):
    """init_state rejects unsupported targets before any module is wrapped."""

    @staticmethod
    def _manager(adapter_targets=None):
        manager = LoRAManager.__new__(LoRAManager)
        modules = [("model.layers.0.experts", FusedMoE.__new__(FusedMoE))]
        manager.base_model = SimpleNamespace(named_modules=lambda: modules)
        manager.base_hf_config = None
        manager.configs = {}
        if adapter_targets is not None:
            manager.configs["adapter"] = LoRAConfig.from_dict(
                {"target_modules": adapter_targets, "r": 8, "lora_alpha": 8}
            )
        manager.lora_refs = {
            "adapter": SimpleNamespace(lora_name="adapter", lora_path="/unused")
        }
        manager.init_lora_adapters = Mock()
        manager.lora_backend = Mock()
        manager.init_lora_modules = Mock()
        manager.init_memory_pool = Mock()
        manager.lora_added_tokens_size = None
        return manager

    @staticmethod
    def _replicated_q():
        return patch.object(
            lora_manager_module,
            "get_parallel",
            return_value=SimpleNamespace(dcp_replicate_q_proj=True),
        )

    def test_normalized_q_target_rejects_replication_before_attachment(self):
        """Explicit and adapter-inferred q_proj targets hit the same check."""
        explicit = self._manager()
        inferred = self._manager("all-linear")
        inferred.base_model.named_modules().append(
            ("model.layers.0.q_proj", ReplicatedLinear.__new__(ReplicatedLinear))
        )
        for manager, kwargs in (
            (explicit, dict(target_modules={"q_proj"})),
            (inferred, dict(lora_paths=[object()])),
        ):
            with (
                self.subTest(**kwargs),
                self._replicated_q(),
                self.assertRaisesRegex(ValueError, "Replicated-Q"),
            ):
                manager.init_state(max_lora_rank=8, **kwargs)
            self.assertIn("qkv_proj", manager.target_modules)
            manager.init_lora_modules.assert_not_called()
            manager.init_memory_pool.assert_not_called()

    def test_indexer_target_requires_unfused_projection(self):
        manager = self._manager()
        manager.base_model.named_modules().append(
            (
                "model.layers.0.self_attn.indexer",
                SimpleNamespace(use_dsa_indexer_fusion=True),
            )
        )
        with self.assertRaisesRegex(ValueError, "DSA indexer Q/K fusion"):
            manager.init_lora_shapes(max_lora_rank=8, target_modules={"wk"})

    def test_routed_expert_targets_come_only_from_names_that_match_them(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        base_model = SimpleNamespace(
            get_lora_target_module_name=DeepseekV4ForCausalLM.get_lora_target_module_name
        )
        shared = [f"layers.*.ffn.shared_experts.{leaf}" for leaf in ("w1", "w2", "w3")]
        routed_targets = {"gate_up_proj_moe", "down_proj_moe"}
        for targets, has_routed_targets in (
            (shared, False),
            (["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], True),
            (["mlp.experts.0.gate_proj", "mlp.experts.0.down_proj"], True),
            (["gate_proj", "down_proj"], True),
        ):
            with self.subTest(targets=targets):
                normalized = get_normalized_target_modules(
                    targets, base_model=base_model
                )
                self.assertEqual(routed_targets <= normalized, has_routed_targets)

        dense_model = torch.nn.Linear(4, 4)
        self.assertEqual(
            get_normalized_target_modules(
                ["gate_proj", "down_proj"], base_model=dense_model
            ),
            {"gate_up_proj", "down_proj"},
        )
        self.assertEqual(
            get_normalized_target_modules(["gate_up_proj_moe", "down_proj_moe"]),
            {"gate_up_proj", "down_proj", "gate_up_proj_moe", "down_proj_moe"},
        )

    def test_a_routed_expert_adapter_is_refused_by_a_shared_expert_server(self):
        manager = self._manager(["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
        with self.assertRaisesRegex(ValueError, "gate_up_proj_moe"):
            manager.init_lora_shapes(
                max_lora_rank=8,
                target_modules={
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.down_proj",
                },
            )

    def test_uno_backend_rejects_routed_moe_only_when_routed_targets_are_requested(
        self,
    ):
        from sglang.srt.lora.backend.uno_cublas_backend import UnoCublasLoRABackend

        moe = FusedMoE.__new__(FusedMoE)
        moe.is_shared_fused_moe = False
        moe.num_fused_shared_experts = 0
        model = SimpleNamespace(named_modules=lambda: [(LANGUAGE_EXPERTS, moe)])
        backend = UnoCublasLoRABackend.__new__(UnoCublasLoRABackend)
        backend.validate_lora_targets(model, {"gate_up_proj", "down_proj"})
        with self.assertRaisesRegex(ValueError, "FusedMoE"):
            backend.validate_lora_targets(
                model,
                {"gate_up_proj", "down_proj", "gate_up_proj_moe", "down_proj_moe"},
            )


if __name__ == "__main__":
    unittest.main()
