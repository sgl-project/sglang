"""CPU regression tests for KimiDecoderLayer / KimiMoE quantization prefix wiring.

Verifies that:
1. KimiMoE passes ``add_prefix("shared_experts", prefix)`` to its shared KimiMLP.
2. KimiDecoderLayer passes ``add_prefix("block_sparse_moe", prefix)`` for sparse
   MoE layers while keeping ``.mlp`` for dense layers.
3. Native HF ``block_sparse_moe.shared_experts.*`` ignore rules (both unfused
   gate_proj/up_proj and fused gate_up_proj, as well as regex and FP8
   ignored_layers) resolve UnquantizedLinearMethod on shared_experts while
   keeping routed experts quantized with the expected method and scheme.
4. Dense layer 0 (.mlp) and sparse layer 1 (.block_sparse_moe) ignore rules are
   isolated in both directions.
5. BF16 shared_experts source tensors load into BF16 fused gate_up_proj shards
   and down_proj via parameter weight loaders.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.compressed_tensors import (
    compressed_tensors as ct_mod,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsFusedMoEMethod,
    CompressedTensorsLinearMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import kimi_linear
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _DummyAttn(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class _CapturingRoutedExperts(FusedMoE):
    routing_method_type = None
    runner_backend = MoeRunnerBackend.TRITON
    should_fuse_routed_scaling_factor_in_topk = False

    def __init__(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.prefix = kwargs.get("prefix")
        self.quant_config = kwargs.get("quant_config")
        self.quant_method = (
            self.quant_config.get_quant_method(self, prefix=self.prefix)
            if self.quant_config is not None
            else None
        )


# Preserve the real class name so compressed-tensors' find_matched_target()
# matches module-type targets ("FusedMoE") identically to production FusedMoE.
_CapturingRoutedExperts.__name__ = "FusedMoE"


def _make_kimi_config(*, num_shared_experts=1, first_k_dense_replace=1):
    return SimpleNamespace(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        is_moe=True,
        num_experts=4,
        n_routed_experts=4,
        num_experts_per_token=2,
        num_shared_experts=num_shared_experts,
        first_k_dense_replace=first_k_dense_replace,
        moe_layer_freq=1,
        moe_renormalize=True,
        routed_scaling_factor=1.0,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        q_lora_rank=None,
        kv_lora_rank=16,
        is_kda_layer=lambda idx: False,
    )


def _make_ct_wna16_config(ignore):
    raw = {
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": 128,
                    "num_bits": 4,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                },
            }
        },
        "format": "pack-quantized",
        "ignore": ignore,
        "quant_method": "compressed-tensors",
    }
    return CompressedTensorsConfig.from_config(raw)


class TestKimiLinearMoEQuantPrefix(CustomTestCase):
    def _build_layer(self, layer_idx, quant_config, *, num_shared_experts=1):
        cfg = _make_kimi_config(num_shared_experts=num_shared_experts)
        prefix = f"model.layers.{layer_idx}"
        server = ServerArgs(model_path="dummy", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(server)
        # Isolate hardware-capability checks, unrelated attention/boundary
        # layers, and routed-expert weight allocation so this test runs on
        # GPU-less CPU CI runners; prefix wiring, should_ignore_layer, and
        # scheme selection execute their real production code paths.
        with (
            patch.object(ct_mod, "_is_cpu", False),
            patch.object(
                CompressedTensorsConfig,
                "_check_scheme_supported",
                return_value=True,
            ),
            patch.object(kimi_linear, "KimiMLAAttention", _DummyAttn),
            patch.object(kimi_linear, "KimiDeltaAttention", _DummyAttn),
            patch.object(kimi_linear, "append_stages", return_value=(None, None)),
            patch.object(
                kimi_linear, "get_moe_impl_class", return_value=_CapturingRoutedExperts
            ),
            parallel_scope(
                tp_rank=0,
                attn_tp_rank=0,
                attn_dp_rank=0,
                shared_experts_tp_group=None,
            ),
        ):
            return kimi_linear.KimiDecoderLayer(
                config=cfg,
                layer_idx=layer_idx,
                quant_config=quant_config,
                prefix=prefix,
            )

    def tearDown(self):
        reset_context()

    def _assert_routed_wna16(self, layer, expected_prefix):
        experts = layer.block_sparse_moe.experts
        self.assertEqual(experts.prefix, expected_prefix)
        self.assertIsInstance(experts.quant_method, CompressedTensorsFusedMoEMethod)
        self.assertIsInstance(experts.scheme, CompressedTensorsWNA16MoE)

    def test_native_unfused_shared_experts_ignore(self):
        """Native block_sparse_moe ignore listing only unfused gate/up/down."""
        ignore = [
            "model.layers.1.block_sparse_moe.shared_experts.gate_proj",
            "model.layers.1.block_sparse_moe.shared_experts.up_proj",
            "model.layers.1.block_sparse_moe.shared_experts.down_proj",
        ]
        ct_cfg = _make_ct_wna16_config(ignore)
        layer = self._build_layer(1, ct_cfg)

        shared = layer.block_sparse_moe.shared_experts
        self.assertIsInstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        self._assert_routed_wna16(layer, "model.layers.1.block_sparse_moe.experts")
        self.assertIsInstance(
            layer.block_sparse_moe.gate.quant_method, UnquantizedLinearMethod
        )

    def test_native_fused_shared_experts_ignore(self):
        """Native block_sparse_moe ignore listing fused gate_up_proj and down_proj."""
        ignore = [
            "model.layers.1.block_sparse_moe.shared_experts.gate_up_proj",
            "model.layers.1.block_sparse_moe.shared_experts.down_proj",
        ]
        ct_cfg = _make_ct_wna16_config(ignore)
        layer = self._build_layer(1, ct_cfg)

        shared = layer.block_sparse_moe.shared_experts
        self.assertIsInstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        self._assert_routed_wna16(layer, "model.layers.1.block_sparse_moe.experts")

    def test_sparse_ignore_keeps_dense_layer0_quantized(self):
        """Ignoring sparse layer 1 block_sparse_moe keeps dense layer 0 quantized."""
        ignore = [
            "model.layers.1.block_sparse_moe.shared_experts.gate_proj",
            "model.layers.1.block_sparse_moe.shared_experts.up_proj",
            "model.layers.1.block_sparse_moe.shared_experts.down_proj",
        ]
        ct_cfg = _make_ct_wna16_config(ignore)
        dense_layer = self._build_layer(0, ct_cfg)
        sparse_layer = self._build_layer(1, ct_cfg)

        self.assertIsInstance(
            dense_layer.mlp.gate_up_proj.quant_method, CompressedTensorsLinearMethod
        )
        self.assertIsInstance(
            dense_layer.mlp.down_proj.quant_method, CompressedTensorsLinearMethod
        )
        self.assertIsInstance(
            sparse_layer.block_sparse_moe.shared_experts.gate_up_proj.quant_method,
            UnquantizedLinearMethod,
        )
        self.assertIsInstance(
            sparse_layer.block_sparse_moe.shared_experts.down_proj.quant_method,
            UnquantizedLinearMethod,
        )

    def test_dense_layer0_mlp_ignore_keeps_sparse_layer1_quantized(self):
        """Ignoring dense layer 0 .mlp.* unquantizes layer 0 only; layer 1 stays quantized."""
        ignore = [
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
        ]
        ct_cfg = _make_ct_wna16_config(ignore)
        dense_layer = self._build_layer(0, ct_cfg)
        sparse_layer = self._build_layer(1, ct_cfg)

        self.assertIsInstance(
            dense_layer.mlp.gate_up_proj.quant_method, UnquantizedLinearMethod
        )
        self.assertIsInstance(
            dense_layer.mlp.down_proj.quant_method, UnquantizedLinearMethod
        )
        shared = sparse_layer.block_sparse_moe.shared_experts
        self.assertIsInstance(
            shared.gate_up_proj.quant_method, CompressedTensorsLinearMethod
        )
        self.assertIsInstance(
            shared.down_proj.quant_method, CompressedTensorsLinearMethod
        )
        self._assert_routed_wna16(
            sparse_layer, "model.layers.1.block_sparse_moe.experts"
        )

    def test_no_shared_ignore_and_no_quant_config(self):
        """Without shared ignore, shared_experts is quantized; None stays unquantized."""
        ct_cfg = _make_ct_wna16_config(ignore=["lm_head"])
        layer = self._build_layer(1, ct_cfg)
        shared = layer.block_sparse_moe.shared_experts
        self.assertIsInstance(
            shared.gate_up_proj.quant_method, CompressedTensorsLinearMethod
        )
        self.assertIsInstance(
            shared.down_proj.quant_method, CompressedTensorsLinearMethod
        )

        layer_unq = self._build_layer(1, None)
        shared_unq = layer_unq.block_sparse_moe.shared_experts
        self.assertIsInstance(
            shared_unq.gate_up_proj.quant_method, UnquantizedLinearMethod
        )
        self.assertIsInstance(
            shared_unq.down_proj.quant_method, UnquantizedLinearMethod
        )

    def test_regex_ignore_and_no_shared_experts(self):
        """Regex ignore matches native path; num_shared_experts=None builds cleanly."""
        ct_cfg = _make_ct_wna16_config(
            ignore=[r"re:.*block_sparse_moe\.shared_experts\..*"]
        )
        layer = self._build_layer(1, ct_cfg)
        shared = layer.block_sparse_moe.shared_experts
        self.assertIsInstance(shared.gate_up_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(shared.down_proj.quant_method, UnquantizedLinearMethod)
        self._assert_routed_wna16(layer, "model.layers.1.block_sparse_moe.experts")

        layer_no_shared = self._build_layer(1, ct_cfg, num_shared_experts=None)
        self.assertFalse(hasattr(layer_no_shared.block_sparse_moe, "shared_experts"))

    def test_fp8_path_sensitive_ignored_layers(self):
        """Fp8Config ignored_layers respects native block_sparse_moe.shared_experts."""
        fp8_cfg = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            ignored_layers=["model.layers.1.block_sparse_moe.shared_experts.down_proj"],
        )
        layer = self._build_layer(1, fp8_cfg)
        shared = layer.block_sparse_moe.shared_experts
        self.assertIsInstance(shared.gate_up_proj.quant_method, Fp8LinearMethod)
        self.assertIsInstance(shared.down_proj.quant_method, UnquantizedLinearMethod)

    def test_bf16_shared_experts_parameter_weight_loaders(self):
        """BF16 source tensors load into BF16 shared_experts params via weight_loader."""
        ignore = [
            "model.layers.1.block_sparse_moe.shared_experts.gate_proj",
            "model.layers.1.block_sparse_moe.shared_experts.up_proj",
            "model.layers.1.block_sparse_moe.shared_experts.down_proj",
        ]
        ct_cfg = _make_ct_wna16_config(ignore)
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            layer = self._build_layer(1, ct_cfg)
        finally:
            torch.set_default_dtype(prev_dtype)

        params = dict(layer.named_parameters())
        self.assertIn("block_sparse_moe.shared_experts.gate_up_proj.weight", params)
        self.assertIn("block_sparse_moe.shared_experts.down_proj.weight", params)

        gu_param = params["block_sparse_moe.shared_experts.gate_up_proj.weight"]
        dn_param = params["block_sparse_moe.shared_experts.down_proj.weight"]
        self.assertEqual(gu_param.dtype, torch.bfloat16)
        self.assertEqual(dn_param.dtype, torch.bfloat16)

        gate_w = torch.full((128, 128), 1.5, dtype=torch.bfloat16)
        up_w = torch.full((128, 128), -2.5, dtype=torch.bfloat16)
        down_w = torch.full((128, 128), 0.75, dtype=torch.bfloat16)

        gu_param.weight_loader(gu_param, gate_w, 0)
        gu_param.weight_loader(gu_param, up_w, 1)
        dn_param.weight_loader(dn_param, down_w)

        self.assertTrue(torch.equal(gu_param.data[:128], gate_w))
        self.assertTrue(torch.equal(gu_param.data[128:], up_w))
        self.assertTrue(torch.equal(dn_param.data, down_w))

    def test_inconsistent_fused_shard_ignore_raises(self):
        """Ignoring only gate_proj without up_proj on shared_experts must raise."""
        ct_cfg = _make_ct_wna16_config(
            ignore=["model.layers.1.block_sparse_moe.shared_experts.gate_proj"]
        )
        with self.assertRaisesRegex(
            ValueError, r"different quantization schemes.*shared_experts\.gate_up_proj"
        ):
            self._build_layer(1, ct_cfg)

    def test_gate_stays_unquantized_regardless_of_ignore(self):
        """Router gate passes quant_config=None whether or not listed in ignore."""
        ct_cfg = _make_ct_wna16_config(
            ignore=[
                "model.layers.1.block_sparse_moe.gate",
                "model.layers.1.block_sparse_moe.shared_experts.gate_proj",
                "model.layers.1.block_sparse_moe.shared_experts.up_proj",
                "model.layers.1.block_sparse_moe.shared_experts.down_proj",
            ]
        )
        layer = self._build_layer(1, ct_cfg)
        self.assertIsInstance(
            layer.block_sparse_moe.gate.quant_method, UnquantizedLinearMethod
        )


if __name__ == "__main__":
    unittest.main()
