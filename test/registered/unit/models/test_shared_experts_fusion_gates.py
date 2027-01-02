"""Model fusion gates must reject unsupported layouts before construction."""

import sys
import unittest
import unittest.mock
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


_QUARK_MXFP4 = {
    "weight": {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": False,
        "scale_format": "e8m0",
    },
    "input_tensors": {
        "dtype": "fp4",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": True,
        "scale_format": "e8m0",
    },
    "output_tensors": None,
    "bias": None,
}
_QUARK_BLOCK_FP8 = {
    "weight": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_block",
        "block_size": [128, 128],
        "is_dynamic": False,
    },
    "input_tensors": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_group",
        "group_size": 128,
        "is_dynamic": True,
    },
    "output_tensors": None,
    "bias": None,
}
_QUARK_MXFP8 = {
    "weight": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_block",
        "block_size": [1, 32],
        "is_dynamic": False,
        "scale_type": "float8_e8m0fnu",
    },
    "input_tensors": {
        "dtype": "fp8_e4m3",
        "qscheme": "per_group",
        "group_size": 32,
        "is_dynamic": True,
    },
    "output_tensors": None,
    "bias": None,
}


class _FusionGateCase(CustomTestCase):
    def _seed(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    @contextmanager
    def _on_cuda(self, model_module):
        # Pass the gates' platform check as an sm90 GPU would, so a CPU runner
        # reaches the branches after it.
        with (
            unittest.mock.patch.object(model_module, "_is_cuda", True),
            unittest.mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(9, 0)
            ),
        ):
            yield

    @contextmanager
    def _striped_ep_fusion(self, model_module):
        # A server that opts in to GLM-5.x's fusion striped over the EP ranks.
        with (
            envs.SGLANG_HIP_GLM5_SHARED_EP_FUSION.override(True),
            unittest.mock.patch.object(
                model_module,
                "get_moe_runner_backend",
                return_value=SimpleNamespace(is_aiter=lambda: True),
            ),
        ):
            yield

    def _reason(
        self,
        model_class,
        hf_config,
        quant_config=None,
        moe_ep_size=1,
        tp_size=None,
    ):
        # The gates consult the live EP size; without a group installed the
        # canonical getter asserts, so every case states a topology.
        explicit_tp_size = tp_size is not None
        tp_size = moe_ep_size if tp_size is None else tp_size
        with get_parallel().override(
            tp_size=tp_size,
            attn_tp_size=tp_size,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=moe_ep_size,
            moe_dp_size=1,
            moe_tp_size=tp_size // moe_ep_size if explicit_tp_size else 1,
        ):
            return model_class.shared_experts_fusion_disable_reason(
                hf_config, quant_config
            )


class TestDeepseekV2Gate(_FusionGateCase):
    def _config(self, **kw):
        base = dict(
            architectures=["DeepseekV3ForCausalLM"],
            n_routed_experts=256,
            n_shared_experts=1,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def test_mixed_precision_quant_vetoes_even_when_enforced(self):
        """A precision mismatch causes crash when shared expert fusion is enabled,
        so --enforce-shared-experts-fusion must not override it. Guards the gap
        where the enforce early-return skipped the quant check entirely."""
        from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM

        self._seed(enforce_shared_experts_fusion=True)
        mixed = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: False
        )
        self.assertIn(
            "higher precision",
            self._reason(DeepseekV2ForCausalLM, self._config(), mixed),
        )
        matched = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: True
        )
        self.assertIsNone(self._reason(DeepseekV2ForCausalLM, self._config(), matched))


class TestGlmMoeLiteGate(_FusionGateCase):
    def _config(self, **kw):
        base = dict(architectures=["Glm4MoeLiteForCausalLM"], n_shared_experts=1)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_a_quant_config_that_cannot_fuse_blocks_fusion(self):
        """GLM-4.7-Flash W4A16 keeps its shared experts in BF16 beside W4A16
        routed experts; fusing them would load BF16 into the int4 buffers."""
        import sglang.srt.models.glm4_moe_lite as glm4_moe_lite
        from sglang.srt.models.glm4_moe_lite import Glm4MoeLiteForCausalLM

        self._seed()
        mixed = SimpleNamespace(
            get_name=lambda: "compressed_tensors",
            can_fuse_shared_expert=lambda: False,
        )
        matched = SimpleNamespace(
            get_name=lambda: "compressed_tensors",
            can_fuse_shared_expert=lambda: True,
        )
        with self._on_cuda(glm4_moe_lite):
            self.assertIn(
                "higher precision",
                self._reason(Glm4MoeLiteForCausalLM, self._config(), mixed),
            )
            self.assertIsNone(
                self._reason(Glm4MoeLiteForCausalLM, self._config(), matched)
            )


class TestGlm5NextGate(_FusionGateCase):
    def _config(self, **kw):
        base = dict(
            model_type="glm5_next_text",
            hidden_size=4096,
            moe_intermediate_size=2048,
            n_routed_experts=288,
            n_shared_experts=1,
            num_experts_per_tok=8,
            hidden_act="silu",
            swiglu_limit=10.0,
            first_k_dense_replace=3,
            num_hidden_layers=46,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def _fp8(self, **kw):
        base = dict(
            get_name=lambda: "fp8",
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            activation_scheme="dynamic",
            ignored_layers=[],
            packed_modules_mapping={},
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def _reason_on_gfx950(
        self, *, tp_size=4, config=None, quant=None, ep_size=1, aiter_clamps=True
    ):
        """`aiter_clamps` stubs the AITER clamp probe; None runs the real one."""
        import sglang.srt.models.glm5_next as glm5_next

        self._seed()
        probe = (
            nullcontext()
            if aiter_clamps is None
            else unittest.mock.patch.object(
                glm5_next,
                "aiter_moe_advertises_block_fp8_clamp",
                return_value=aiter_clamps,
            )
        )
        with (
            unittest.mock.patch.object(glm5_next, "_is_cuda", False),
            unittest.mock.patch.object(glm5_next, "_use_aiter_gfx95", True),
            probe,
        ):
            return self._reason(
                glm5_next.Glm5NextForConditionalGeneration,
                config or self._config(),
                quant or self._fp8(),
                moe_ep_size=ep_size,
                tp_size=tp_size,
            )

    def _quark(
        self, *, exclude=(), fp8_experts=(45,), fp8_shared=(45,), fp8_shared_down=()
    ):
        """A Quark export shaped like amd/GLM-5.3-Flash-Quark-MXFP4: MXFP4 by
        default, layer 45 (the MTP draft) pinned to block-FP8 expert by expert,
        and its names mapped the way the loader maps them."""
        from sglang.srt.layers.quantization.quark.quark import QuarkConfig
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        layer_quant_config = {}
        for layer in fp8_experts:
            for expert in range(288):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    name = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"
                    layer_quant_config[name] = _QUARK_BLOCK_FP8
        for layer in fp8_shared:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                name = f"model.language_model.layers.{layer}.mlp.shared_experts.{proj}"
                layer_quant_config[name] = _QUARK_BLOCK_FP8
        for layer in fp8_shared_down:
            name = f"model.language_model.layers.{layer}.mlp.shared_experts.down_proj"
            layer_quant_config[name] = _QUARK_BLOCK_FP8
        quant = QuarkConfig.from_config(
            {
                "quant_method": "quark",
                "export": {"kv_cache_group": [], "pack_method": "reorder"},
                "global_quant_config": _QUARK_MXFP4,
                "layer_quant_config": layer_quant_config,
                "layer_type_quant_config": {},
                "exclude": [f"model.language_model.layers.{name}" for name in exclude],
                "packed_modules_mapping": {
                    **Glm5NextForConditionalGeneration.packed_modules_mapping,
                    "gate_up_proj": ["gate_proj", "up_proj"],
                },
            }
        )
        quant.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )
        return quant

    def test_hip_fusion_is_validated_at_tp2_tp4_and_tp8(self):
        """On gfx950 the gate admits TP2, TP4 and TP8 for block-FP8 and Quark
        MXFP4 experts alike, and refuses other TP sizes. On an AITER that does
        not advertise a block-FP8 clamp, the shared expert could lose its SiLU
        clamp once fused into expert 288, so the gate keeps it separate for
        block FP8 at TP2."""
        formats = {
            "block-fp8": (self._config(), self._fp8()),
            "quark-mxfp4": (self._config(num_hidden_layers=45), self._quark()),
        }
        for name, (config, quant) in formats.items():
            for tp_size in (1, 2, 4, 8, 16):
                for aiter_clamps in (True, False):
                    with self.subTest(
                        format=name, tp_size=tp_size, aiter_clamps=aiter_clamps
                    ):
                        reason = self._reason_on_gfx950(
                            tp_size=tp_size,
                            config=config,
                            quant=quant,
                            aiter_clamps=aiter_clamps,
                        )
                        if tp_size not in (2, 4, 8):
                            self.assertIn("TP2, TP4 and TP8", reason or "")
                        elif name == "block-fp8" and tp_size == 2 and not aiter_clamps:
                            self.assertIn("swiglu_limit", reason or "")
                        else:
                            self.assertIsNone(reason)

    @staticmethod
    def _aiter_modules(build):
        """sys.modules entries for one AITER build:
        - "pre-7019": no `aiter.ops.moe_limits` (ROCm/aiter#7019 added it and
          the block-FP8 clamp);
        - "7019": `normalize_swiglu_limit` but no quant type list, so it clamps
          without saying so (ROCm/aiter#7361 added the list);
        - "list without per_1x128": a list that leaves block FP8 out;
        - "advertised": a list that names per_1x128."""
        quant_type = SimpleNamespace(per_1x128="per_1x128", per_Token="per_Token")
        aiter = ModuleType("aiter")
        aiter.QuantType = quant_type
        modules = {"aiter": aiter, "aiter.ops": ModuleType("aiter.ops")}
        if build == "pre-7019":
            modules["aiter.ops.moe_limits"] = None
            return modules
        moe_limits = ModuleType("aiter.ops.moe_limits")
        moe_limits.normalize_swiglu_limit = lambda limit: limit
        if build == "list without per_1x128":
            moe_limits.RUNTIME_SILU_LIMIT_QUANT_TYPES = (quant_type.per_Token,)
        elif build == "advertised":
            moe_limits.RUNTIME_SILU_LIMIT_QUANT_TYPES = (
                quant_type.per_1x128,
                quant_type.per_Token,
            )
        modules["aiter.ops.moe_limits"] = moe_limits
        return modules

    def test_hip_tp2_block_fp8_fusion_needs_an_advertised_aiter_clamp(self):
        """With the real probe, only an AITER that lists per_1x128 among the
        quant types its fused MoE clamps fuses the block-FP8 shared expert at
        TP2. A build that may clamp without saying so keeps it separate, as an
        older one does."""
        # Import before the stub: on a ROCm GPU, glm5_next needs the real aiter,
        # and patch.dict drops the modules first imported inside it.
        import sglang.srt.models.glm5_next as glm5_next

        builds = ("pre-7019", "7019", "list without per_1x128", "advertised")
        for build in builds:
            advertised = build == "advertised"
            with (
                self.subTest(build=build),
                unittest.mock.patch.dict(sys.modules, self._aiter_modules(build)),
            ):
                self.assertEqual(
                    glm5_next.aiter_moe_advertises_block_fp8_clamp(), advertised
                )
                reason = self._reason_on_gfx950(tp_size=2, aiter_clamps=None)
                if advertised:
                    self.assertIsNone(reason)
                else:
                    self.assertIn("swiglu_limit", reason or "")

    def test_hip_striped_ep_fusion_keeps_its_own_gate(self):
        """Fusion striped over the EP ranks (EP = TP) needs its opt-in, and runs
        on an AITER that advertises no clamp, at TP2 too: the clamp check covers
        TP2 without expert parallelism."""
        import sglang.srt.models.glm5_next as glm5_next

        for tp_size in (2, 4, 8):
            with self.subTest(tp_size=tp_size):
                topology = dict(tp_size=tp_size, ep_size=tp_size, aiter_clamps=False)
                self.assertIn(
                    "SGLANG_HIP_GLM5_SHARED_EP_FUSION",
                    self._reason_on_gfx950(**topology) or "",
                )
                with self._striped_ep_fusion(glm5_next):
                    self.assertIsNone(self._reason_on_gfx950(**topology))

    def _compressed_tensors(self, *, ignore_shared=True):
        """A compressed-tensors export shaped like RedHatAI/GLM-5.3-Flash-NVFP4:
        NVFP4 routed experts, optional BF16 shared experts in `ignore`, and
        `forget_gate.{f_a_proj,f_b_proj}` ignore entries."""
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        ignore = [
            "model.language_model.layers.0.self_attn.forget_gate.f_a_proj",
            "model.language_model.layers.0.self_attn.forget_gate.f_b_proj",
        ]
        if ignore_shared:
            ignore.extend(
                f"model.language_model.layers.3.mlp.shared_experts.{proj}"
                for proj in ("gate_proj", "up_proj", "down_proj")
            )
        quant = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "format": "nvfp4-pack-quantized",
                        "input_activations": {
                            "dynamic": "local",
                            "group_size": 16,
                            "num_bits": 4,
                            "strategy": "tensor_group",
                            "symmetric": True,
                            "type": "float",
                        },
                        "output_activations": None,
                        "targets": [
                            r"re:.*\.layers\.(?:[3-9]|[1-3][0-9]|4[0-4])\.mlp\.experts\..*(gate|up|down)_proj$"
                        ],
                        "weights": {
                            "dynamic": False,
                            "group_size": 16,
                            "num_bits": 4,
                            "strategy": "tensor_group",
                            "symmetric": True,
                            "type": "float",
                        },
                    }
                },
                "ignore": ignore,
            }
        )
        quant.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )
        return quant

    def test_cuda_compressed_tensors_mixed_shared_experts_disable_fusion(self):
        import sglang.srt.models.glm5_next as glm5_next

        self._seed()
        a2a_backend = SimpleNamespace(is_deepep=lambda: False)
        with (
            unittest.mock.patch.object(glm5_next, "_is_cuda", True),
            unittest.mock.patch.object(glm5_next, "_device_sm", 100),
            unittest.mock.patch.object(
                glm5_next, "get_moe_a2a_backend", return_value=a2a_backend
            ),
        ):
            self.assertIn(
                "higher precision",
                self._reason(
                    glm5_next.Glm5NextForConditionalGeneration,
                    self._config(),
                    self._compressed_tensors(ignore_shared=True),
                ),
            )
            self.assertIsNone(
                self._reason(
                    glm5_next.Glm5NextForConditionalGeneration,
                    self._config(),
                    self._compressed_tensors(ignore_shared=False),
                )
            )

    def test_mixed_precision_keeps_bf16_shared_experts_out_of_nvfp4_slots(self):
        """GLM-5.4-NVFP4 quantizes the routed experts only. On one GPU per MoE
        (pure PP) the gate fused its BF16 shared expert into the packed 4-bit
        buffers and the load failed on their shape."""
        import sglang.srt.models.glm5_next as glm5_next
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptMixedPrecisionConfig,
        )

        self._seed()
        layer, nvfp4 = "model.language_model.layers.3.mlp", {"quant_algo": "NVFP4"}
        projs = ("gate_proj", "up_proj", "down_proj")
        experts = {f"{layer}.experts.0.{proj}": nvfp4 for proj in projs}
        shared = {f"{layer}.shared_experts.{proj}": nvfp4 for proj in projs}

        def reason(quantized_layers, ignore):
            quant_config = ModelOptMixedPrecisionConfig.from_config(
                {
                    "quant_method": "modelopt_mixed",
                    "quant_algo": "MIXED_PRECISION",
                    "group_size": 16,
                    "quantized_layers": quantized_layers,
                    "ignore": ignore,
                }
            )
            return self._reason(
                glm5_next.Glm5NextForConditionalGeneration,
                self._config(),
                quant_config,
            )

        with (
            self._on_cuda(glm5_next),
            unittest.mock.patch.object(glm5_next, "_device_sm", 90),
        ):
            self.assertIn("higher precision", reason(experts, ["*shared_experts*"]))
            self.assertIsNone(reason({**experts, **shared}, ["lm_head"]))

    def test_forget_gate_ignore_entries_map_to_linear_attention_projections(self):
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        mapper = Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        quant = self._compressed_tensors()
        dummy = torch.nn.Linear(1, 1)
        for proj in ("f_a_proj", "f_b_proj"):
            with self.subTest(proj=proj):
                name = f"model.layers.0.self_attn.{proj}"
                self.assertIsNone(quant.get_linear_scheme(dummy, name))
                # The loader maps checkpoint weight names with the same mapper.
                hf_name = (
                    f"model.language_model.layers.0.self_attn.forget_gate.{proj}.weight"
                )
                self.assertEqual(
                    list(mapper.apply([(hf_name, None)])), [(f"{name}.weight", None)]
                )

    def test_shared_checkpoint_weights_load_into_appended_expert_288(self):
        """Enabling fusion must not silently drop the separately named shared
        tensors; all three projections must reach the appended physical slot."""
        from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
            DeepseekV2WeightLoaderMixin,
        )
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        loaded = []

        class Param:
            def weight_loader(
                self,
                _param,
                loaded_weight,
                candidate,
                *,
                shard_id,
                expert_id,
            ):
                loaded.append((loaded_weight, candidate, shard_id, expert_id))

        class Model:
            config = SimpleNamespace(n_routed_experts=288)
            num_fused_shared_experts = 1
            quant_config = None
            encoder_only = False
            language_only = True

            def named_parameters(self):
                return [
                    ("model.layers.3.mlp.experts.w13_weight", Param()),
                    ("model.layers.3.mlp.experts.w2_weight", Param()),
                ]

        weights = [
            (
                f"model.layers.3.mlp.shared_experts.{projection}.weight",
                torch.full((1,), value),
            )
            for value, projection in enumerate(
                ("gate_proj", "down_proj", "up_proj"), start=1
            )
        ]
        with unittest.mock.patch.object(
            DeepseekV2WeightLoaderMixin, "post_load_weights"
        ):
            Glm5NextForConditionalGeneration.load_weights(Model(), weights)

        self.assertEqual([entry[2] for entry in loaded], ["w1", "w2", "w3"])
        self.assertEqual([entry[3] for entry in loaded], [288, 288, 288])
        self.assertEqual(
            [entry[1] for entry in loaded],
            [
                "model.layers.3.mlp.experts.w13_weight",
                "model.layers.3.mlp.experts.w2_weight",
                "model.layers.3.mlp.experts.w13_weight",
            ],
        )
        self.assertEqual([entry[0].item() for entry in loaded], [1, 2, 3])


class TestGlm5NextNextNGate(_FusionGateCase):
    """The NextN draft fuses its shared expert under the target's gate on gfx950
    and keeps the DeepSeek gate everywhere else."""

    _config = TestGlm5NextGate._config

    def _quant(self):
        return TestGlm5NextGate._fp8(self, can_fuse_shared_expert=lambda: True)

    def _draft_reason(
        self, *, gfx950, tp_size=4, quant=None, ep_size=1, aiter_clamps=True
    ):
        import sglang.srt.models.glm5_next as glm5_next
        import sglang.srt.models.glm5_next_nextn as glm5_next_nextn

        self._seed()
        config = self._config(
            architectures=["Glm5NextForConditionalGeneration"], num_hidden_layers=45
        )
        probe = "aiter_moe_advertises_block_fp8_clamp"
        with (
            unittest.mock.patch.object(glm5_next, "_is_cuda", False),
            unittest.mock.patch.object(glm5_next, "_use_aiter_gfx95", True),
            unittest.mock.patch.object(glm5_next, probe, return_value=aiter_clamps),
            unittest.mock.patch.object(glm5_next_nextn, "_is_gfx95", gfx950),
            unittest.mock.patch.object(
                glm5_next_nextn, probe, return_value=aiter_clamps
            ),
        ):
            return self._reason(
                glm5_next_nextn.Glm5NextForConditionalGenerationNextN,
                config,
                quant or self._quant(),
                moe_ep_size=ep_size,
                tp_size=tp_size,
            )

    def test_draft_fuses_on_gfx950_only_where_the_target_does(self):
        self.assertIsNone(self._draft_reason(gfx950=True, tp_size=4))
        self.assertIn("TP2, TP4 and TP8", self._draft_reason(gfx950=True, tp_size=1))

    def test_draft_at_tp2_needs_an_advertised_aiter_clamp(self):
        """The Quark MXFP4 checkpoint keeps the draft layer in block FP8, so at
        TP2 the draft needs AITER's clamp where the MXFP4 target does not."""
        quark = TestGlm5NextGate._quark(self)
        for name, quant in {"block-fp8": self._quant(), "quark": quark}.items():
            for tp_size in (2, 4, 8):
                for aiter_clamps in (True, False):
                    with self.subTest(
                        format=name, tp_size=tp_size, aiter_clamps=aiter_clamps
                    ):
                        reason = self._draft_reason(
                            gfx950=True,
                            tp_size=tp_size,
                            quant=quant,
                            aiter_clamps=aiter_clamps,
                        )
                        if tp_size == 2 and not aiter_clamps:
                            self.assertIn("swiglu_limit", reason or "")
                        else:
                            self.assertIsNone(reason)

    def test_draft_under_striped_ep_fusion_needs_no_advertised_clamp(self):
        import sglang.srt.models.glm5_next as glm5_next

        with self._striped_ep_fusion(glm5_next):
            self.assertIsNone(
                self._draft_reason(
                    gfx950=True, tp_size=2, ep_size=2, aiter_clamps=False
                )
            )

    def test_draft_keeps_the_deepseek_gate_off_gfx950(self):
        self.assertIn(
            "does not support fused shared expert",
            self._draft_reason(gfx950=False),
        )

    def test_draft_fusable_count_reads_the_flat_draft_config(self):
        import sglang.srt.models.glm5_next_nextn as glm5_next_nextn

        draft = glm5_next_nextn.Glm5NextForConditionalGenerationNextN
        with unittest.mock.patch.object(glm5_next_nextn, "_is_gfx95", True):
            self.assertEqual(draft.num_fusable_shared_experts(self._config()), 1)
            wrapped = SimpleNamespace(text_config=self._config())
            self.assertEqual(draft.num_fusable_shared_experts(wrapped), 1)
            with self.assertRaises(AssertionError):
                draft.num_fusable_shared_experts(self._config(n_shared_experts=2))


class TestMiniMaxGates(_FusionGateCase):
    def test_a_quant_config_that_cannot_fuse_blocks_fusion(self):
        from sglang.srt.models.minimax_m3 import MiniMaxM3SparseForCausalLM
        from sglang.srt.models.minimax_m3_vl import (
            MiniMaxM3SparseForConditionalGeneration,
        )

        self._seed()
        text = SimpleNamespace(n_shared_experts=1)
        mixed = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: False
        )
        matched = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: True
        )
        for model_class, hf_config in (
            (MiniMaxM3SparseForCausalLM, text),
            (
                MiniMaxM3SparseForConditionalGeneration,
                SimpleNamespace(text_config=text),
            ),
        ):
            with self.subTest(model_class.__name__):
                self.assertIn(
                    "higher precision", self._reason(model_class, hf_config, mixed)
                )
                self.assertNotIn(
                    "higher precision",
                    self._reason(model_class, hf_config, matched) or "",
                )

    def _m31_quark(self, shared_spec):
        """A Quark export shaped like amd/MiniMax-M3.1-Flash-Quark-MXFP4: layers
        0-2 dense, MXFP4 routed experts from the global spec, and every MoE layer
        naming its shared expert in layer_quant_config, mapped by the loader."""
        from sglang.srt.layers.quantization.quark.quark import QuarkConfig
        from sglang.srt.models.minimax_m3_vl import (
            MiniMaxM3SparseForConditionalGeneration,
        )

        quant = QuarkConfig.from_config(
            {
                "quant_method": "quark",
                "export": {"kv_cache_group": [], "pack_method": "reorder"},
                "global_quant_config": _QUARK_MXFP4,
                "layer_quant_config": {
                    f"language_model.model.layers.{layer}.block_sparse_moe."
                    f"shared_experts.{proj}": shared_spec
                    for layer in range(3, 6)
                    for proj in ("gate_proj", "up_proj", "down_proj")
                },
                "layer_type_quant_config": {},
                "exclude": [],
                "packed_modules_mapping": dict(
                    MiniMaxM3SparseForConditionalGeneration.packed_modules_mapping
                ),
            }
        )
        quant.apply_weight_name_mapper(
            MiniMaxM3SparseForConditionalGeneration.hf_to_sglang_mapper
        )
        return quant

    def test_a_quark_mxfp8_shared_expert_beside_mxfp4_experts_cannot_fuse(self):
        from sglang.srt.models.minimax_m3_vl import (
            MiniMaxM3SparseForConditionalGeneration,
        )

        self._seed()
        wrapper = SimpleNamespace(text_config=SimpleNamespace(n_shared_experts=1))
        self.assertIn(
            "higher precision",
            self._reason(
                MiniMaxM3SparseForConditionalGeneration,
                wrapper,
                self._m31_quark(_QUARK_MXFP8),
            ),
        )
        self.assertNotIn(
            "higher precision",
            self._reason(
                MiniMaxM3SparseForConditionalGeneration,
                wrapper,
                self._m31_quark(_QUARK_MXFP4),
            )
            or "",
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
