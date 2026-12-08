import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.distributed import get_pp_indices
from sglang.srt.models.qwen3_5 import _refreshes_rope_cos_sin
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestQwen3_5PipelineParallel(CustomTestCase):
    @staticmethod
    def _make_mtp_weight_loader_stub():
        model = Qwen3_5ForCausalLMMTP.__new__(Qwen3_5ForCausalLMMTP)
        torch.nn.Module.__init__(model)
        model.model = torch.nn.Module()
        model.model.embed_tokens = torch.nn.Embedding(4, 3)
        model.config = SimpleNamespace(num_experts=None)
        model.quant_config = None
        model.num_fused_shared_experts = 0
        with torch.no_grad():
            model.model.embed_tokens.weight.fill_(torch.nan)
        return model

    def _load_shared_expert_into_stub(self, num_fused_shared_experts):
        """Feed the MTP checkpoint's standalone shared expert to a stub whose
        MoE layer has four routed experts; returns the (param, shard, expert)
        the expert loader was called with."""
        model = self._make_mtp_weight_loader_stub()
        model.config = SimpleNamespace(num_experts=4)
        model.num_fused_shared_experts = num_fused_shared_experts
        calls = []
        experts = torch.nn.Module()
        for param_name in ("w13_weight", "w2_weight"):
            param = torch.nn.Parameter(torch.empty(1))
            param.weight_loader = lambda param, weight, name, shard_id, expert_id: (
                calls.append((name, shard_id, expert_id))
            )
            experts.register_parameter(param_name, param)
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = experts
        model.model.layers = torch.nn.ModuleList([layer])
        with (
            self.assertLogs(level="WARNING")
            if not num_fused_shared_experts
            else (contextlib.nullcontext())
        ):
            model.load_weights(
                [
                    (f"mtp.layers.0.mlp.shared_expert.{proj}.weight", torch.ones(1))
                    for proj in ("gate_proj", "up_proj", "down_proj")
                ]
            )
        return calls

    def test_mtp_loads_fused_shared_expert_into_the_slot_after_routed(self):
        # The count is the one the model resolved at construction; the loader
        # does not look for it on the layers.
        self.assertEqual(
            self._load_shared_expert_into_stub(num_fused_shared_experts=1),
            [
                ("model.layers.0.mlp.experts.w13_weight", "w1", 4),
                ("model.layers.0.mlp.experts.w13_weight", "w3", 4),
                ("model.layers.0.mlp.experts.w2_weight", "w2", 4),
            ],
        )

    def test_qwen4_exp_mtp_constructor_sets_what_the_inherited_loader_reads(self):
        """Qwen4-Exp MTP has its own constructor and inherits the Qwen3.5 MTP
        loader, which reads the fused count the constructor resolved."""
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.models import qwen4_exp_mtp
        from sglang.srt.runtime_context import get_context, get_model, get_parallel

        config = SimpleNamespace(
            hidden_size=8,
            hc_count=2,
            vocab_size=16,
            num_experts=4,
            rms_norm_eps=1e-6,
        )
        for fused in (0, 1):
            with (
                self.subTest(num_fused_shared_experts=fused),
                get_context().override_server_args(model_path="dummy", device="cpu"),
                get_parallel().override(
                    pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                    enable_dp_lm_head=False,
                ),
                get_model().override(
                    shared_experts=SharedExpertsConfig(
                        num_fused_shared_experts=fused, appended_by_layer=True
                    )
                ),
                patch.object(
                    qwen4_exp_mtp, "Qwen4ExpModel", lambda *a, **k: torch.nn.Module()
                ),
                patch.object(
                    qwen4_exp_mtp, "ParallelLMHead", lambda *a, **k: torch.nn.Module()
                ),
                patch.object(
                    qwen4_exp_mtp, "LogitsProcessor", lambda *a, **k: torch.nn.Module()
                ),
                patch.object(
                    qwen4_exp_mtp.Qwen4ExpForCausalLMMTP,
                    "_init_mtp_input_fusion",
                    lambda self, config: None,
                ),
            ):
                model = qwen4_exp_mtp.Qwen4ExpForCausalLMMTP(config)
                self.assertEqual(model.num_fused_shared_experts, fused)
                self.assertEqual(model.load_weights([]), set())

    def test_mtp_leaves_standalone_shared_expert_out_of_routed_slots(self):
        self.assertEqual(
            self._load_shared_expert_into_stub(num_fused_shared_experts=0), []
        )

    def test_mtp_reports_only_the_params_it_loaded(self):
        """A checkpoint tensor with no matching parameter is skipped, so the
        loader must not list it among the loaded parameters."""
        model = self._make_mtp_weight_loader_stub()

        loaded = model.load_weights(
            [
                ("model.embed_tokens.weight", torch.zeros(4, 3)),
                ("mtp.layers.0.post_attention_layernorm.weight", torch.ones(3)),
                ("mtp.norm.weight", torch.ones(3)),
            ]
        )

        self.assertEqual(loaded, {"model.embed_tokens.weight"})

    def _make_fused_shared_expert_stub(self, param_names):
        model = self._make_mtp_weight_loader_stub()
        model.config = SimpleNamespace(num_experts=4)
        model.num_fused_shared_experts = 1
        experts = torch.nn.Module()
        for param_name in param_names:
            param = torch.nn.Parameter(torch.empty(1))
            param.weight_loader = lambda param, weight, name, shard_id, expert_id: None
            experts.register_parameter(param_name, param)
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = experts
        model.model.layers = torch.nn.ModuleList([layer])
        return model

    def test_mtp_fused_shared_expert_without_a_param_fails_to_load(self):
        """When the draft fuses its shared expert, a shared-expert tensor that
        maps to no parameter must stop the load instead of leaving the slot unset."""
        cases = [
            (
                (),
                "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                "model.layers.0.mlp.experts.4.up_proj.weight",
            ),
            (
                ("w13_weight", "w2_weight"),
                "mtp.layers.0.mlp.shared_expert.down_proj.weight_scale_inv",
                "model.layers.0.mlp.experts.4.down_proj.weight_scale_inv",
            ),
        ]
        for param_names, checkpoint_name, resolved_name in cases:
            with self.subTest(checkpoint_name=checkpoint_name):
                model = self._make_fused_shared_expert_stub(param_names)
                with self.assertRaises(ValueError) as ctx:
                    model.load_weights([(checkpoint_name, torch.ones(1))])
                self.assertEqual(
                    str(ctx.exception),
                    "Required MTP shared-expert parameter could not be loaded: "
                    f"{checkpoint_name} (resolved as {resolved_name})",
                )

    def test_mtp_fused_shared_expert_skips_ignored_quant_tensors(self):
        """A quantization tensor the loader deliberately ignores (here an input
        scale the MoE layer has no parameter for) must not stop the load."""
        model = self._make_fused_shared_expert_stub(("w13_weight", "w2_weight"))

        loaded = model.load_weights(
            [
                ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", torch.ones(1)),
                ("mtp.layers.0.mlp.shared_expert.gate_proj.input_scale", torch.ones(1)),
            ]
        )

        self.assertEqual(loaded, {"model.layers.0.mlp.experts.w13_weight"})

    def test_mtp_loads_vl_target_embedding_for_last_pp_stage(self):
        model = self._make_mtp_weight_loader_stub()
        expected = torch.arange(12, dtype=torch.float32).reshape(4, 3)

        loaded = model.load_weights(
            [("model.language_model.embed_tokens.weight", expected)]
        )

        self.assertEqual(loaded, {"model.embed_tokens.weight"})
        torch.testing.assert_close(model.model.embed_tokens.weight, expected)

    def test_mtp_loads_text_target_embedding_for_last_pp_stage(self):
        model = self._make_mtp_weight_loader_stub()
        expected = torch.arange(12, dtype=torch.float32).reshape(4, 3)

        loaded = model.load_weights([("model.embed_tokens.weight", expected)])

        self.assertEqual(loaded, {"model.embed_tokens.weight"})
        torch.testing.assert_close(model.model.embed_tokens.weight, expected)

    def test_rope_refresh_at_first_attention_layer_of_each_pp_stage(self):
        """Each stage must refresh the shared rope cos/sin exactly once per forward.
        Refreshing only at the model's first attention layer left later stages
        without one."""
        # (layers, interval, pp_size, SGLANG_PP_LAYER_PARTITION)
        cases = [
            (48, 4, 1, None),
            (48, 4, 2, None),
            (48, 4, 4, None),
            (40, 4, 3, None),  # uneven split: 13/13/14
            (48, 4, 3, "7,16,25"),  # stages start on attention layers
        ]
        for num_layers, interval, pp_size, partition in cases:
            config = Qwen3_5TextConfig(
                num_hidden_layers=num_layers, full_attention_interval=interval
            )
            env = {} if partition is None else {"SGLANG_PP_LAYER_PARTITION": partition}
            for pp_rank in range(pp_size):
                with (
                    self.subTest(
                        num_layers=num_layers,
                        pp_size=pp_size,
                        pp_rank=pp_rank,
                        partition=partition,
                    ),
                    patch.dict(os.environ, env),
                    patch(
                        "sglang.srt.models.qwen3_5.get_parallel",
                        return_value=SimpleNamespace(pp_rank=pp_rank, pp_size=pp_size),
                    ),
                ):
                    start, end = get_pp_indices(num_layers, pp_rank, pp_size)
                    attn_layers = [
                        i
                        for i in range(start, end)
                        if config.layers_block_type[i] == "attention"
                    ]
                    refreshing = [
                        i
                        for i in attn_layers
                        if _refreshes_rope_cos_sin(config, i, is_nextn=False)
                    ]
                    self.assertEqual(refreshing, attn_layers[:1])

    def test_rope_refresh_for_draft_ignores_target_pp_split(self):
        # The MTP draft's single layer is numbered 0 whatever stage it runs on.
        config = Qwen3_5TextConfig(num_hidden_layers=1, full_attention_interval=1)
        with (
            patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": "24,24"}),
            patch(
                "sglang.srt.models.qwen3_5.get_parallel",
                return_value=SimpleNamespace(pp_rank=1, pp_size=2),
            ),
        ):
            self.assertTrue(_refreshes_rope_cos_sin(config, 0, is_nextn=True))


if __name__ == "__main__":
    unittest.main()
