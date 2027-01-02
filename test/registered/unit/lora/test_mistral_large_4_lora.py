import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.arg_groups.lora_hook import (
    _targets_routed_experts,
    check_lora_moe_runner_args,
    resolve_lora_moe_runner_backend,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.moe.families import family_of_config, resolve_vendor
from sglang.srt.lora.torch_ops.lora_ops import sgemm_lora_a_fwd, sgemm_lora_b_fwd
from sglang.srt.lora.utils import auto_detect_lora_target_modules, get_hidden_dim
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.pixtral import PixtralForConditionalGeneration
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TRL_REGEX = (
    r"^model\.layers\.\d+\."
    r"(self_attn\.(q_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
    r"|mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj))$"
)


class _DummyLinear(LinearBase):
    def __init__(self):
        nn.Module.__init__(self)


def _dummy_mlp() -> nn.Module:
    m = nn.Module()
    m.gate_up_proj = _DummyLinear()
    m.down_proj = _DummyLinear()
    return m


class _DummyML4Model(nn.Module):
    should_apply_lora = PixtralForConditionalGeneration.should_apply_lora

    def __init__(self, num_layers: int = 4, kv_consumer_layers=(3,)):
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.q_proj = _DummyLinear()
        self.multi_modal_projector = nn.Module()
        self.multi_modal_projector.linear_1 = _DummyLinear()

        layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.Module()
            attn = nn.Module()
            attn.q_proj = _DummyLinear()
            attn.kv_a_proj_with_mqa = (
                None if i in kv_consumer_layers else _DummyLinear()
            )
            attn.kv_b_proj = _DummyLinear()
            attn.o_proj = _DummyLinear()
            layer.self_attn = attn
            if i == 0:
                layer.mlp = _dummy_mlp()
            else:
                mlp = nn.Module()
                mlp.shared_experts = _dummy_mlp()
                mlp.experts = nn.Module()
                layer.mlp = mlp
            layers.append(layer)
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.layers = layers


class _DummyLlama(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.qkv_proj = _DummyLinear()
        layer.self_attn.o_proj = _DummyLinear()
        layer.mlp = _dummy_mlp()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])


def _llama_adapter(uid: str, target_modules: str) -> LoRAAdapter:
    """A rank-2 adapter on a one-layer Llama (hidden 16, q_dim 16, kv_dim 8)."""
    return LoRAAdapter(
        uid=uid,
        config=LoRAConfig.from_dict(
            dict(peft_type="LORA", r=2, lora_alpha=2, target_modules=target_modules)
        ),
        base_hf_config=SimpleNamespace(
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
        ),
        load_config=None,
        lora_backend=None,
        base_model=_DummyLlama(),
    )


def _adapter_with(weights: dict) -> SimpleNamespace:
    return SimpleNamespace(layers=[SimpleNamespace(weights=weights)])


def _manager():
    with (
        get_context().override_server_args() as args,
        get_parallel().override(
            tp_size=1, attn_tp_size=1, attn_dp_size=1, moe_tp_size=1, attn_cp_size=1
        ),
        patch("sglang.srt.lora.lora_manager.get_backend_from_name"),
        patch.object(LoRAManager, "init_state"),
    ):
        return LoRAManager(
            base_model=nn.Linear(2, 2),
            base_hf_config=SimpleNamespace(vocab_size=128),
            max_device_loras=2,
            load_config=None,
            dtype=torch.float32,
            server_args=args,
        )


class TestMistralLarge4LoRA(CustomTestCase):
    def test_standalone_q_and_kv_a_normalization(self):
        ml4 = _DummyML4Model()
        targets = get_normalized_target_modules(
            [
                "q_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            base_model=ml4,
        )
        self.assertEqual(
            targets,
            {
                "q_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "gate_up_proj",
                "down_proj",
            },
        )
        self.assertEqual(
            get_normalized_target_modules(
                ["q_proj", "kv_a_proj_with_mqa"], base_model=None
            ),
            {"qkv_proj", "fused_qkv_a_proj_with_mqa"},
        )

    def test_auto_detect_respects_should_apply_lora_and_standalone_names(self):
        detected = auto_detect_lora_target_modules(_DummyML4Model())
        self.assertIn("q_proj", detected)
        self.assertIn("kv_a_proj_with_mqa", detected)
        self.assertNotIn("qkv_proj", detected)
        self.assertNotIn("fused_qkv_a_proj_with_mqa", detected)
        self.assertNotIn("linear_1", detected)

    def test_trl_regex_target_modules_resolution(self):
        self.assertEqual(
            get_normalized_target_modules(TRL_REGEX, base_model=_DummyML4Model()),
            {
                "q_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "gate_up_proj",
                "down_proj",
            },
        )

    def test_layer_aware_hidden_dims_rope_and_nope(self):
        cfg = SimpleNamespace(
            hidden_size=6144,
            num_attention_heads=64,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=128,
            kv_lora_rank=512,
            nope_layer_flags=[False, True],
        )
        self.assertEqual(
            get_hidden_dim("q_proj", cfg, base_model=None, layer_idx=0), (6144, 8192)
        )
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=0),
            (6144, 576),
        )
        self.assertEqual(
            get_hidden_dim("kv_b_proj", cfg, base_model=None, layer_idx=0), (512, 12288)
        )
        self.assertEqual(
            get_hidden_dim("kv_a_proj_with_mqa", cfg, base_model=None, layer_idx=1),
            (6144, 512),
        )
        self.assertEqual(
            get_hidden_dim("kv_b_proj", cfg, base_model=None, layer_idx=1), (512, 16384)
        )

    def test_kv_sharing_consumer_layers_skipped_in_dense_layer_ids(self):
        ml4 = _DummyML4Model(num_layers=4, kv_consumer_layers=(3,))
        self.assertEqual(
            LoRAMemoryPool._get_dense_module_layer_ids(ml4, "kv_a_proj_with_mqa"),
            {0, 1, 2},
        )
        self.assertEqual(
            LoRAMemoryPool._get_dense_module_layer_ids(ml4, "kv_b_proj"), {0, 1, 2, 3}
        )

    def test_q_proj_only_adapter_needs_a_standalone_q_proj(self):
        """A q_proj-only adapter keeps its weights on standalone-Q models and is
        rejected where the base fuses Q into qkv_proj, instead of dropping them."""
        key_a = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight"
        key_b = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_B.weight"
        tensors = {key_a: torch.randn(16, 6144), key_b: torch.randn(8192, 16)}

        def load(base_model: nn.Module) -> LoRAAdapter:
            adapter = LoRAAdapter(
                uid="q_only",
                config=LoRAConfig.from_dict(
                    dict(
                        peft_type="LORA", r=16, lora_alpha=16, target_modules=["q_proj"]
                    )
                ),
                base_hf_config=SimpleNamespace(num_hidden_layers=1),
                load_config=None,
                lora_backend=None,
                base_model=base_model,
            )
            adapter.initialize_weights_from_tensors(tensors)
            return adapter

        self.assertEqual(set(load(_DummyML4Model()).layers[0].weights), set(tensors))
        with self.assertRaisesRegex(ValueError, "fuses them into qkv_proj"):
            load(_DummyLlama())
        # q+k without v hits the same missing slice on a fused qkv_proj.
        k_key = key_a.replace("q_proj", "k_proj")
        tensors[k_key] = torch.randn(16, 6144)
        tensors[k_key.replace("lora_A", "lora_B")] = torch.randn(1024, 16)
        with self.assertRaisesRegex(ValueError, "fuses them into qkv_proj"):
            load(_DummyLlama())

    def test_v_proj_only_adapter_packs_into_qkv_proj(self):
        # A v_proj-only adapter on a fused qkv_proj applies only its V delta.
        hidden, r, q_dim, kv_dim = 16, 2, 16, 8
        prefix = "base_model.model.model.layers.0.self_attn."
        v_a, v_b = torch.randn(r, hidden), torch.randn(kv_dim, r)
        adapter = _llama_adapter("v_only", r".*\.self_attn\.v_proj$")
        adapter.initialize_weights_from_tensors(
            {prefix + "v_proj.lora_A.weight": v_a, prefix + "v_proj.lora_B.weight": v_b}
        )
        weights = adapter.layers[0].weights
        qkv_a = weights.pop(prefix + "qkv_proj.lora_A.weight")
        qkv_b = weights.pop(prefix + "qkv_proj.lora_B.weight")
        self.assertEqual(weights, {})
        torch.testing.assert_close(qkv_a, torch.cat((torch.zeros(2 * r, hidden), v_a)))
        torch.testing.assert_close(
            qkv_b, torch.cat((torch.zeros(q_dim + kv_dim, r), v_b))
        )

        x = torch.randn(3, hidden)
        batch = dict(
            weight_indices=torch.tensor([0]),
            seg_len_tensor=torch.tensor([3]),
            lora_ranks=torch.tensor([r]),
        )
        delta = sgemm_lora_b_fwd(
            sgemm_lora_a_fwd(
                x,
                qkv_a[None],
                scaling_tensor=torch.tensor([1.0]),
                num_slices=3,
                **batch,
            ),
            qkv_b[None],
            slice_offsets=torch.tensor([0, q_dim, q_dim + kv_dim, q_dim + 2 * kv_dim]),
            **batch,
        )
        expected = torch.zeros(3, q_dim + 2 * kv_dim)
        expected[:, q_dim + kv_dim :] = x @ v_a.T @ v_b.T
        torch.testing.assert_close(delta, expected)

    def test_qv_adapter_missing_v_lora_b_is_rejected(self):
        prefix = "base_model.model.model.layers.0.self_attn."
        adapter = _llama_adapter("qv_no_v_b", r".*\.self_attn\.(q|v)_proj$")
        with self.assertRaisesRegex(ValueError, r"v_proj\.lora_A\.weight without"):
            adapter.initialize_weights_from_tensors(
                {
                    prefix + "q_proj.lora_A.weight": torch.randn(2, 16),
                    prefix + "q_proj.lora_B.weight": torch.randn(16, 2),
                    prefix + "v_proj.lora_A.weight": torch.randn(2, 16),
                }
            )

    def test_regex_resolves_attention_slices_of_a_fused_qkv_proj(self):
        self.assertEqual(
            get_normalized_target_modules(
                r".*\.self_attn\.(q_proj|v_proj|o_proj)$", base_model=_DummyLlama()
            ),
            {"qkv_proj", "o_proj"},
        )

    def test_orphan_up_proj_loads_into_gate_up_proj_with_a_zero_gate(self):
        """An up_proj selected without gate_proj must reach the fused gate_up_proj
        buffer instead of being skipped."""
        adapter = LoRAAdapter(
            uid="shared_up",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=2,
                    target_modules=r".*\.mlp\.shared_experts\.(up_proj|down_proj)",
                )
            ),
            base_hf_config=SimpleNamespace(num_hidden_layers=2),
            load_config=None,
            lora_backend=None,
            base_model=_DummyML4Model(),
        )
        prefix = "base_model.model.language_model.model.layers.1.mlp.shared_experts."
        up_a, up_b = torch.ones(2, 8), torch.ones(4, 2)
        adapter.initialize_weights_from_tensors(
            {
                prefix + "up_proj.lora_A.weight": up_a,
                prefix + "up_proj.lora_B.weight": up_b,
            }
        )
        weights = adapter.layers[1].weights
        self.assertEqual(
            set(weights),
            {
                prefix + "gate_up_proj.lora_A.weight",
                prefix + "gate_up_proj.lora_B.weight",
            },
        )
        torch.testing.assert_close(
            weights[prefix + "gate_up_proj.lora_A.weight"],
            torch.cat((torch.zeros_like(up_a), up_a)),
        )
        torch.testing.assert_close(
            weights[prefix + "gate_up_proj.lora_B.weight"],
            torch.cat((torch.zeros_like(up_b), up_b)),
        )

    def test_regex_ignores_lora_wrapper_children(self):
        """A second adapter's regex resolves the same targets after the first
        adapter wrapped the model."""
        ml4 = _DummyML4Model()
        for layer in ml4.language_model.model.layers:
            layer.self_attn.o_proj = BaseLayerWithLoRA(layer.self_attn.o_proj, None)
        for regex in (r".*\.self_attn\.o_proj", r".*\.self_attn\.o_proj.*"):
            self.assertEqual(
                get_normalized_target_modules(regex, base_model=ml4), {"o_proj"}
            )

    def test_detect_routed_moe_loras(self):
        mgr = _manager()
        prefix = "language_model.model.layers.1.mlp"
        mgr.loras = {
            "a": _adapter_with(
                {f"{prefix}.shared_experts.gate_up_proj.lora_A.weight": torch.empty(1)}
            )
        }
        self.assertFalse(mgr._detect_routed_moe_loras())

        mgr.loras = {
            "b": _adapter_with(
                {f"{prefix}.experts.0.gate_up_proj.lora_A.weight": torch.empty(1)}
            )
        }
        self.assertTrue(mgr._detect_routed_moe_loras())

        # Dynamic load of a routed-expert adapter is rejected when routed MoE was not wrapped.
        mgr.target_routed_moe = False
        mgr.configs = {"dyn": SimpleNamespace()}
        mgr.base_hf_config = mgr.load_config = mgr.lora_backend = mgr.base_model = None
        ref = SimpleNamespace(lora_id="dyn", lora_name="dyn_routed")
        with patch(
            "sglang.srt.lora.lora_manager.LoRAAdapter",
            return_value=SimpleNamespace(
                initialize_weights_from_tensors=lambda t: None,
                layers=mgr.loras["b"].layers,
                embedding_layers={},
            ),
        ):
            with self.assertRaisesRegex(ValueError, "routed MoE experts"):
                mgr.load_lora_weights_from_tensors(ref, {})
        self.assertNotIn("dyn", mgr.configs)

    def test_fused_shared_expert_rejects_adapter_before_registration(self):
        """A wildcard can resolve on another layer while silently losing a fused layer's update."""
        layout = SharedExpertsConfig(
            num_fused_shared_experts=1, unfused_layers=frozenset({2})
        )
        with patch(
            "sglang.srt.layers.moe.utils.current_shared_experts", return_value=layout
        ):
            mgr = _manager()
        mgr.base_model = _DummyML4Model(num_layers=3)
        mgr.base_model.language_model.model.layers[1].mlp.shared_experts = None
        mgr.base_hf_config.num_hidden_layers = 3
        mgr.init_lora_adapters()
        ref = SimpleNamespace(
            lora_id="shared", lora_path="path", lora_name="shared", pinned=False
        )
        config = dict(
            peft_type="LORA",
            r=2,
            lora_alpha=2,
            target_modules=r"^model\.layers\.\d+\.mlp\.[^.]+\.down_proj$",
        )

        def load(layer, module):
            prefix = f"model.layers.{layer}.mlp.{module}.down_proj."
            return mgr.load_lora_adapter_from_tensors(
                ref,
                {
                    prefix + "lora_A.weight": torch.ones(2, 4),
                    prefix + "lora_B.weight": torch.ones(8, 2),
                },
                config,
            )

        for module in ("shared_experts", "shared_expert"):
            with self.subTest(module=module):
                result = load(1, module)
                self.assertFalse(result.success)
                self.assertIn("--disable-shared-experts-fusion", result.error_message)
                self.assertFalse(mgr.configs)
                self.assertFalse(mgr.loras)
                self.assertFalse(mgr.lora_refs)
        self.assertTrue(load(2, "shared_experts").success)

    def test_failed_adapter_initialization_drops_config_on_retry(self):
        mgr = _manager()
        mgr.load_config = mgr.lora_backend = mgr.base_model = None
        mgr.configs = {"loaded": object()}
        mgr.loras = {}
        mgr.lora_refs = {}
        with (
            patch("sglang.srt.lora.lora_manager.LoRAConfig"),
            patch.object(mgr, "validate_new_adapter"),
            patch("sglang.srt.lora.lora_manager.LoRAAdapter") as adapter,
        ):
            adapter.return_value.initialize_weights.side_effect = ValueError("bad pair")
            adapter.return_value.initialize_weights_from_tensors.side_effect = (
                ValueError("bad pair")
            )
            for i, source in enumerate(("file", "tensors") * 2):
                ref = SimpleNamespace(lora_id=str(i), lora_path="path", lora_name="bad")
                with self.subTest(source=source, attempt=i):
                    result = (
                        mgr.load_lora_adapter_from_tensors(ref, {}, {})
                        if source == "tensors"
                        else mgr._load_lora_adapter(ref)
                    )
                    self.assertFalse(result.success)
                    self.assertEqual(result.error_message, "bad pair")
                    self.assertEqual(set(mgr.configs), {"loaded"})
                    self.assertFalse(mgr.loras)
                    self.assertFalse(mgr.lora_refs)

    def _init_state(self, *, loras, cli_targets, resolved_targets) -> LoRAManager:
        mgr = _manager()
        mgr.base_model.config = SimpleNamespace(n_routed_experts=8)
        mgr.lora_backend = SimpleNamespace(validate_lora_targets=lambda **_: None)
        mgr._experts_shared_outer_override = False
        mgr.moe_lora_runner_backend = None
        with (
            patch.object(
                mgr,
                "init_lora_adapters",
                side_effect=lambda _: setattr(mgr, "loras", loras),
            ),
            patch.object(
                mgr,
                "init_lora_shapes",
                side_effect=lambda **_: setattr(
                    mgr, "target_modules", set(resolved_targets)
                ),
            ),
            patch.object(mgr, "init_lora_modules"),
            patch.object(mgr, "init_memory_pool"),
            patch.object(mgr, "update_lora_info"),
        ):
            mgr.init_state(
                max_lora_rank=16, target_modules=cli_targets, lora_paths=["a"]
            )
        return mgr

    def test_explicit_targets_keep_routed_experts_wrappable(self):
        """--lora-target-modules all reserves the routed experts for a later routed
        adapter even when the startup adapter is attention-only."""
        attn_only = _adapter_with(
            {"model.layers.1.self_attn.o_proj.lora_A.weight": torch.randn(4, 8)}
        )
        mgr = self._init_state(
            loras={"attn": attn_only},
            cli_targets={"all"},
            resolved_targets={"o_proj", "gate_up_proj", "down_proj"},
        )
        self.assertTrue(mgr.target_routed_moe)

    def test_partial_routed_moe_adapter_fails_at_startup(self):
        """The routed-expert wrapper needs both projections, so a down_proj-only
        routed adapter fails at startup instead of on its first request."""
        routed_down = _adapter_with(
            {"model.layers.1.mlp.experts.0.down_proj.lora_A.weight": torch.randn(4, 8)}
        )
        with self.assertRaisesRegex(ValueError, "gate_up_proj and down_proj"):
            self._init_state(
                loras={"down": routed_down},
                cli_targets=None,
                resolved_targets={"down_proj"},
            )

    def test_replicated_q_rejects_standalone_q_proj(self):
        mgr = _manager()
        with patch(
            "sglang.srt.lora.lora_manager.get_parallel",
            return_value=SimpleNamespace(dcp_replicate_q_proj=True),
        ):
            with self.assertRaisesRegex(ValueError, "Replicated-Q"):
                mgr._validate_replicated_q_targets({"q_proj", "o_proj"})

    def test_quant_once_skips_lora_wrapped_shared_gate_up(self):
        """Quantize-once stays off when the shared expert's gate_up is LoRA-wrapped
        while the routed experts run natively."""
        moe = SimpleNamespace()
        moe.num_fused_shared_experts = 0
        moe.shared_experts = _dummy_mlp()
        moe.shared_experts.gate_up_proj = BaseLayerWithLoRA(_DummyLinear(), None)
        moe.shared_experts_is_fp8 = True
        moe.shared_experts_weight_block_size = [128, 128]
        self.assertFalse(DeepseekV2MoE.compute_shared_moe_prequant_eligible(moe)[0])

    def _assert_routed_target(self, model_config, target, expected):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        cfg = SimpleNamespace(
            lora_target_modules=None,
            lora_paths=[f"a={directory}"],
            download_dir=None,
            load_format="auto",
        )
        with patch(
            "sglang.srt.arg_groups.lora_hook.load_adapter_config",
            return_value={"target_modules": target},
        ):
            self.assertEqual(
                _targets_routed_experts(cfg, model_config), expected, target
            )

    def test_lora_hook_regex_targets_routed_experts(self):
        """Runner selection sees a regex that targets any routed expert of any layer,
        not only layer 1 expert 0, the same names the LoRA resolver matches."""
        text_config = SimpleNamespace(num_hidden_layers=88, n_routed_experts=128)
        model_config = SimpleNamespace(
            hf_text_config=text_config, hf_config=text_config
        )
        for target, want in (
            (r"^model\.layers\.30\.mlp\.experts\.7\.gate_up_proj$", True),
            (r"^model\.layers\.30\.mlp\.experts\.(gate|up|down)_proj$", True),
            (r"^model\.layers\.\d+\.mlp\.[^.]+\.down_proj$", False),
            (r"^model\.layers\.\d+\.mlp\.[^.]+\.(up|down)_proj$", True),
            (TRL_REGEX, False),
            (r"^model\.layers\.\d+\.mlp\.experts\.\d+\.gate_proj$", True),
            (r"^model\.layers\.30\.mlp\.experts\.7\.(gate|up|down)_proj$", True),
            (r"^model\.layers\.30\.mlp\.experts\.200\.down_proj$", False),
        ):
            self._assert_routed_target(model_config, target, want)

    def test_packed_down_can_pair_with_shared_gate_or_up(self):
        for shared, config in (
            ("shared_experts", dict(n_shared_experts=1)),
            ("shared_expert", dict(shared_expert_intermediate_size=64)),
        ):
            text = SimpleNamespace(num_hidden_layers=2, num_experts=8, **config)
            model = SimpleNamespace(hf_text_config=text, hf_config=text)
            for proj in ("gate_proj", "up_proj", "gate_up_proj"):
                target = rf".*\.mlp\.(experts\.down_proj|{shared}\.{proj})"
                with self.subTest(shared=shared, proj=proj):
                    self._assert_routed_target(model, target, True)
            self._assert_routed_target(model, TRL_REGEX, False)
            self._assert_routed_target(model, r".*\.mlp\.[^.]+\.down_proj", False)

    def test_lora_hook_regex_skips_dense_layers(self):
        layer_0 = r"^model\.layers\.0\.mlp\..*down_proj$"
        layer_1 = r"^model\.layers\.1\.mlp\..*down_proj$"
        for layout in (
            dict(first_k_dense_replace=1),
            dict(mlp_only_layers=[0]),
            dict(moe_layer_freq=[0, 1, 1, 1]),
            dict(decoder_sparse_step=2),
        ):
            text = SimpleNamespace(num_hidden_layers=4, n_routed_experts=8, **layout)
            model_config = SimpleNamespace(hf_text_config=text, hf_config=text)
            for target, want in ((layer_0, False), (layer_1, True)):
                self._assert_routed_target(model_config, target, want)

    def test_lora_hook_regex_sees_language_model_prefix_only_on_wrappers(self):
        """A negative lookahead on `model.` must still exclude routed experts on a
        text-only model, which has no `language_model.` prefix to slip past it."""
        text = SimpleNamespace(num_hidden_layers=2, n_routed_experts=8)
        not_experts = r"^(?!model\..*\.experts\.).*\.(gate_up_proj|down_proj)$"
        prefixed = r"^language_model\.model\.layers\.\d+\.mlp\.experts\.\d+\.down_proj$"
        for target, hf_config, want in (
            (not_experts, text, False),
            (prefixed, SimpleNamespace(), True),
        ):
            model_config = SimpleNamespace(hf_text_config=text, hf_config=hf_config)
            self._assert_routed_target(model_config, target, want)


class TestMistralLarge4LoraCuteDsl(CustomTestCase):
    def _ml4_model_config(self, quantization, hf_quant_config=None):
        text = SimpleNamespace(num_hidden_layers=4, n_routed_experts=128)
        return SimpleNamespace(
            quantization=quantization,
            hf_quant_config=hf_quant_config,
            is_fp4_experts=False,
            hf_text_config=text,
            hf_config=text,
        )

    def test_family_of_config_recognizes_ml4_modelopt_mixed_nvfp4(self):
        flat_nvfp4 = {
            "quant_method": "modelopt_mixed",
            "quantized_layers": {
                "layers.1.experts": {"quant_algo": "NVFP4"},
                "layers.1.attention.wq": {"quant_algo": "FP8_PB_WO"},
            },
        }
        nested_nvfp4 = {
            "quant_method": "modelopt_mixed",
            "quantization": {
                "quantized_layers": {
                    "layers.1.experts": {"quant_algo": "NVFP4"},
                }
            },
        }
        mixed_w4a16 = {
            "quant_method": "modelopt_mixed",
            "quantized_layers": {
                "layers.1.experts": {"quant_algo": "W4A16_NVFP4"},
            },
        }
        mixed_fp8 = {
            "quant_method": "modelopt_mixed",
            "quantized_layers": {
                "layers.1.experts": {"quant_algo": "FP8_PB_WO"},
            },
        }
        cases = (
            ("fp8", None, "fp8"),
            ("modelopt_mixed", flat_nvfp4, "nvfp4"),
            ("modelopt_mixed", nested_nvfp4, "nvfp4"),
            ("modelopt_mixed", mixed_w4a16, None),
            ("modelopt_mixed", mixed_fp8, None),
            ("modelopt_mixed", {}, None),
        )
        for quantization, hf_quant_config, expected in cases:
            with self.subTest(quantization=quantization, expected=expected):
                cfg = self._ml4_model_config(quantization, hf_quant_config)
                self.assertEqual(family_of_config(cfg), expected)

    def test_resolve_vendor_cutedsl_for_ml4_nvfp4_and_fp8(self):
        w4a4_layer = SimpleNamespace(
            quant_method=SimpleNamespace(quant_config=SimpleNamespace(is_w4a16=False))
        )
        w4a16_layer = SimpleNamespace(
            quant_method=SimpleNamespace(quant_config=SimpleNamespace(is_w4a16=True))
        )
        with envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(False):
            self.assertEqual(resolve_vendor("nvfp4", "cutedsl", w4a4_layer), "cutedsl")
            self.assertEqual(
                resolve_vendor("nvfp4", "cutedsl", w4a16_layer), "cutedsl_w4a16"
            )
            self.assertEqual(resolve_vendor("fp8", "cutedsl", w4a4_layer), "cutedsl")
        with envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(True):
            self.assertEqual(
                resolve_vendor("nvfp4", "cutedsl", w4a4_layer), "cutedsl_w4a16"
            )

    def test_check_and_resolve_lora_cutedsl_for_ml4(self):
        nvfp4_quant = {
            "quant_method": "modelopt_mixed",
            "quantized_layers": {"layers.1.experts": {"quant_algo": "NVFP4"}},
        }
        for quantization, hf_quant_config in (
            ("fp8", None),
            ("modelopt_mixed", nvfp4_quant),
        ):
            model_config = self._ml4_model_config(quantization, hf_quant_config)
            view = SimpleNamespace(
                moe_runner_backend="lora_cutedsl",
                speculative_algorithm=None,
                speculative_moe_runner_backend=None,
                enable_lora=True,
                lora_backend="triton_v2",
                attn_dp_size=1,
                enable_two_batch_overlap=False,
                moe_a2a_backend="none",
                ep_join_mode=None,
                enable_eplb=False,
                init_expert_location="trivial",
                ep_num_redundant_experts=0,
            )
            with patch(
                "sglang.srt.arg_groups.lora_hook.model_config_of",
                return_value=model_config,
            ):
                check_lora_moe_runner_args(view)

        nvfp4_model_config = self._ml4_model_config("modelopt_mixed", nvfp4_quant)
        routed_view = SimpleNamespace(
            moe_runner_backend="auto",
            lora_backend="triton_v2",
            enable_lora=True,
            lora_paths=[],
            lora_target_modules=["gate_up_proj", "down_proj"],
        )
        with patch(
            "sglang.srt.arg_groups.lora_hook.model_config_of",
            return_value=nvfp4_model_config,
        ):
            self.assertEqual(
                resolve_lora_moe_runner_backend(routed_view),
                {"moe_runner_backend": "lora_marlin"},
            )
        trl_view = SimpleNamespace(
            moe_runner_backend="auto",
            lora_backend="triton_v2",
            enable_lora=True,
            lora_paths=[],
            lora_target_modules=None,
        )
        with (
            patch(
                "sglang.srt.arg_groups.lora_hook.model_config_of",
                return_value=nvfp4_model_config,
            ),
            patch(
                "sglang.srt.arg_groups.lora_hook._targets_routed_experts",
                return_value=False,
            ),
        ):
            self.assertEqual(resolve_lora_moe_runner_backend(trl_view), {})

    def test_lora_marlin_rejects_untied_nvfp4_gate_up_global_scales(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp4Config,
            ModelOptNvFp4FusedMoEMethod,
        )

        quant_config = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True)
        with (
            patch(
                "sglang.srt.layers.quantization.modelopt_quant.get_moe_runner_backend",
                return_value=MoeRunnerBackend.LORA_MARLIN,
            ),
            patch(
                "sglang.srt.layers.quantization.modelopt_quant.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
            patch(
                "sglang.srt.layers.quantization.modelopt_quant.is_cuda",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.quantization.modelopt_quant.get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
            patch(
                "sglang.srt.layers.quantization.modelopt_quant."
                "prepare_moe_nvfp4_layer_for_marlin"
            ) as mock_prepare,
        ):
            method = ModelOptNvFp4FusedMoEMethod(quant_config)
            for pair in ([0.5, 1.0], [2e-9, 8e-9]):
                with self.subTest(pair=pair):
                    layer = SimpleNamespace(
                        moe_runner_config=SimpleNamespace(is_gated=True),
                        w13_weight=torch.zeros(2, 256, 64, dtype=torch.uint8),
                        w13_weight_scale_2=torch.tensor([pair, [2.0, 2.0]]),
                    )
                    with self.assertRaisesRegex(
                        NotImplementedError,
                        "different gate and up global weight scales",
                    ):
                        method.process_weights_after_loading(layer)
                    mock_prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
