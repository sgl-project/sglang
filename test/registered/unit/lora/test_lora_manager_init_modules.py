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

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.lora import lora_manager as lora_manager_module
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.utils import auto_detect_lora_target_modules
from sglang.srt.models.inkling_common.dense_mlp import InklingBatchDenseMLP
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


def _module_manager(modules, target_modules, num_layers=1):
    manager = LoRAManager.__new__(LoRAManager)
    manager.base_model = SimpleNamespace(named_modules=lambda: modules)
    manager.base_hf_config = SimpleNamespace(num_hidden_layers=num_layers)
    manager.target_modules = target_modules
    return manager


class TestShouldApplyLoRAGate(CustomTestCase):
    """init_lora_modules wraps only modules that should_apply_lora admits."""

    def test_dsv41_regex_cannot_alias_indexer_to_attention(self):
        """A hot-loaded indexer adapter must never update main attention."""
        config = SimpleNamespace(model_type="deepseek_v41")
        model = SimpleNamespace(
            config=config,
            named_modules=lambda: [
                ("model.layers.0.self_attn.indexer.wq_b", Mock(spec=LinearBase)),
            ],
        )
        with self.assertRaisesRegex(ValueError, "DeepSeek-V4.1"):
            get_normalized_target_modules(
                r".*\.indexer\.wq_b", config, base_model=model
            )

    def test_vision_tower_module_sharing_a_target_name_is_skipped(self):
        """The vision tower's qkv_proj is skipped while the decoder's is wrapped,
        and the gate stays below the embed_tokens / lm_head handling, which sits
        outside the gated prefix and must still be wrapped."""
        embed_tokens = Mock(spec=VocabParallelEmbedding)
        manager = _module_manager(
            modules=[
                (LANGUAGE_QKV, torch.nn.Module()),
                (VISION_QKV, torch.nn.Module()),
                (LANGUAGE_EMBED_TOKENS, embed_tokens),
            ],
            target_modules={"qkv_proj", "embed_tokens"},
        )

        manager.base_model.should_apply_lora = lambda name: name.startswith(
            "language_model.model.layers."
        )
        with patch.object(manager, "set_lora_module", side_effect=lambda name, _: name):
            manager.init_lora_modules()

        self.assertEqual(list(manager.lora_modules[0]), [LANGUAGE_QKV])
        self.assertEqual(manager.embed_tokens_module, LANGUAGE_EMBED_TOKENS)

    def test_auto_detect_keeps_embeddings_outside_the_gate(self):
        """An adapter declaring `all` still resolves embed_tokens and lm_head when
        should_apply_lora admits only decoder layers (Qwen3-VL)."""
        model = SimpleNamespace(
            named_modules=lambda: [
                (
                    "model.embed_tokens",
                    Mock(spec=VocabParallelEmbedding),
                ),
                ("lm_head", Mock(spec=ParallelLMHead)),
            ],
            should_apply_lora=lambda name: name.startswith("model.layers."),
        )
        self.assertLessEqual(
            {"embed_tokens", "lm_head"}, auto_detect_lora_target_modules(model)
        )

    def test_regex_keeps_embeddings_outside_the_gate(self):
        model = SimpleNamespace(
            named_modules=lambda: [
                ("model.embed_tokens", Mock(spec=VocabParallelEmbedding)),
                ("lm_head", Mock(spec=ParallelLMHead)),
                ("model.layers.0.self_attn.o_proj", Mock(spec=LinearBase)),
            ],
            should_apply_lora=lambda name: name.startswith("model.layers."),
        )
        self.assertEqual(
            get_normalized_target_modules(
                r"^(lm_head|model\.embed_tokens|model\.layers\.0\.self_attn\.o_proj)$",
                base_model=model,
            ),
            {"embed_tokens", "lm_head", "o_proj"},
        )

    def test_regex_selects_tied_head_without_input_embeddings(self):
        embedding = Mock(spec=VocabParallelEmbedding)
        model = SimpleNamespace(
            lm_head=embedding,
            named_modules=lambda: [("model.embed_tokens", embedding)],
        )
        self.assertEqual(
            get_normalized_target_modules("^lm_head$", base_model=model), {"lm_head"}
        )


class _SharedSink(InklingBatchDenseMLP):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.lora_backends = []

    def initialize_lora(self, lora_backend):
        self.lora_backends.append(lora_backend)


class _RoutedMoE(FusedMoE):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.moe_runner_config = MoeRunnerConfig()


class TestNativeRoutedExperts(CustomTestCase):
    @staticmethod
    def _init_modules(named_modules, targets=None) -> LoRAManager:
        manager = _module_manager(
            named_modules,
            targets or {"gate_up_proj", "down_proj", "o_proj"},
            num_layers=2,
        )
        manager.target_routed_moe = False
        manager.lora_backend = SimpleNamespace(name="triton")
        manager.experts_shared_outer_loras = False
        manager.max_lora_rank = 8
        manager.lora_use_virtual_experts = False
        with patch.object(
            manager,
            "set_lora_module",
            side_effect=lambda name, *_, **__: SimpleNamespace(name=name),
        ):
            manager.init_lora_modules()
        return manager

    def test_mixtral_up_without_gate_packs_zero_gate_slice(self):
        """A gated expert has no gate_up_proj child, but still needs both slices."""
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        layer = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([layer])
        layer.block_sparse_moe = torch.nn.Module()
        experts = layer.block_sparse_moe.experts = _RoutedMoE()
        experts.num_experts = 8
        adapter = LoRAAdapter(
            uid="mixtral",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=2,
                    target_modules=r".*\.experts\.7\.(up|down)_proj",
                )
            ),
            base_hf_config=SimpleNamespace(num_hidden_layers=1),
            load_config=None,
            lora_backend=None,
            base_model=model,
        )
        prefix = "model.layers.0.block_sparse_moe.experts.7."
        factors = {"A": torch.ones(2, 8), "B": torch.ones(4, 2)}
        adapter.initialize_weights_from_tensors(
            {f"{prefix}up_proj.lora_{k}.weight": v for k, v in factors.items()}
        )
        for name, up in factors.items():
            torch.testing.assert_close(
                adapter.layers[0].weights[f"{prefix}gate_up_proj.lora_{name}.weight"],
                torch.cat((torch.zeros_like(up), up)),
            )

    def test_native_routed_experts_do_not_overwrite_hidden_states(self):
        """Native experts preserve hidden states when a shared expert uses LoRA."""
        with_shared_lora, without_shared_lora = _RoutedMoE(), _RoutedMoE()
        shared_gate_up = "model.layers.0.mlp.shared_experts.gate_up_proj"
        o_proj = "model.layers.1.self_attn.o_proj"
        manager = self._init_modules(
            [
                ("model.layers.0.mlp.experts", with_shared_lora),
                (shared_gate_up, torch.nn.Identity()),
                (o_proj, torch.nn.Identity()),
                ("model.layers.1.mlp.experts", without_shared_lora),
            ]
        )
        self.assertFalse(with_shared_lora.moe_runner_config.inplace)
        self.assertTrue(without_shared_lora.moe_runner_config.inplace)
        self.assertEqual(
            [set(modules) for modules in manager.lora_modules],
            [{shared_gate_up}, {o_proj}],
        )

    def test_single_shared_projection_preserves_hidden_states(self):
        for projection in ("gate_up_proj", "down_proj"):
            with self.subTest(projection=projection):
                routed = _RoutedMoE()
                self._init_modules(
                    [
                        ("model.layers.0.mlp.experts", routed),
                        (
                            f"model.layers.0.mlp.shared_experts.{projection}",
                            torch.nn.Identity(),
                        ),
                    ],
                    {projection},
                )
                self.assertFalse(routed.moe_runner_config.inplace)

    def test_shared_sinks_take_lora_without_routed_targets(self):
        """A shared-sink-only adapter leaves the routed experts native but still
        attaches LoRA to both Inkling sink forms."""
        shared_fused = _RoutedMoE()
        shared_fused.is_shared_fused_moe = True
        sink = _SharedSink()
        manager = self._init_modules(
            [
                ("model.layers.0.mlp.shared_fused", shared_fused),
                ("model.layers.0.mlp.shared_experts", sink),
            ]
        )
        self.assertEqual(sink.lora_backends, [manager.lora_backend])
        modules = manager.lora_modules[0]
        self.assertEqual(
            set(modules),
            {"model.layers.0.mlp.shared_fused", "model.layers.0.mlp.shared_experts"},
        )
        self.assertIs(modules["model.layers.0.mlp.shared_experts"], sink)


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


if __name__ == "__main__":
    unittest.main()
