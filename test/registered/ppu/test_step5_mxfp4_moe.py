"""Step5 checkpoint loading and local MXFP4 MegaMoE on SAIL."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.step5 import Step5Config
from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.factories import connect_layer_line
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.ops import sum_output
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.step5 import (
    Step5ForCausalLM,
    Step5MLP,
    Step5MoE,
    _step5_stage_facts,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_parallel,
    get_platform,
    override_platform,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import (
    CustomTestCase,
    publish_build_topology,
    run_distributed_test,
)

register_ppu_ci(est_time=201, suite="extra-test-1-gpu-ppu")


class _Step5ExpertsOnly(Step5ForCausalLM):
    """Use the real checkpoint loader without constructing the attention stack."""

    def __init__(self, limit, bf16_layers=(), num_layers=1, num_experts=2):
        nn.Module.__init__(self)
        self._checkpoint_loaded = False
        self.config = Step5Config(
            num_hidden_layers=num_layers,
            hidden_size=1024,
            moe_num_experts=num_experts,
            moe_top_k=2,
            moe_intermediate_size=128,
            moe_layers_enum=",".join(map(str, range(num_layers))),
            swiglu_limits=[limit] * num_layers,
        )
        quant_config = Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            ignored_layers=[f"model.layers.{i}.moe.experts" for i in bf16_layers],
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.Module()
            layer.moe = Step5MoE(
                config=self.config,
                layer_id=i,
                quant_config=quant_config,
                prefix=f"model.layers.{i}.moe",
            )
            self.model.layers.append(layer)


def _checkpoint(keep_bf16=False, layer_id=0, num_experts=2):
    prefix = f"model.layers.{layer_id}.moe."
    yield prefix + "gate.weight", torch.zeros((num_experts, 1024), dtype=torch.bfloat16)
    # Route to one expert in each half of the bank with equal weights.
    bias = torch.zeros(num_experts)
    bias[:: num_experts // 2] = 1
    yield prefix + "router_bias", bias
    for name, n, k in (("gate", 128, 1024), ("up", 128, 1024), ("down", 1024, 128)):
        if keep_bf16:
            weight = torch.ones((num_experts, n, k), dtype=torch.bfloat16)
            if name == "down":
                weight[num_experts // 2 :].fill_(2)
            yield f"{prefix}{name}_proj.weight", weight
            continue
        weight = torch.full((num_experts, n, k // 2), 0x22, dtype=torch.uint8)
        scale = torch.full((num_experts, n, k // 32), 127, dtype=torch.uint8)
        if name == "down":
            scale[num_experts // 2 :].fill_(128)  # E8M0 2.0
        yield f"{prefix}{name}_proj.weight", weight
        yield f"{prefix}{name}_proj.weight_scale", scale


def _mixed_layer_partials():
    model = _Step5ExpertsOnly(1.0, bf16_layers=(0,), num_layers=2, num_experts=4)
    model.load_weights(
        item
        for i in range(2)
        for item in _checkpoint(keep_bf16=i == 0, layer_id=i, num_experts=4)
    )
    DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
    shared = Step5MLP(
        hidden_size=1024, intermediate_size=256, swiglu_limit=1.0, prefix="shared"
    )
    shared.gate_up_proj.weight.fill_(1)
    shared.down_proj.weight.fill_(1)
    # Resolve both FFN boundaries as a single stack, including the mixed edge.
    stages = [s for i in range(2) for s in _step5_stage_facts(model.config, i)]
    edges = connect_layer_line(
        stages, ["Step5"] * len(stages), previous=None, following=None
    )
    x = torch.ones((3, 1024), dtype=torch.bfloat16)
    x[1].zero_()  # An odd number of distinguishable rows must stay replicated.
    partials = []
    for i, layer in enumerate(model.model.layers):
        entry = edges[2 * i + 1].entries[BatchVariant.ORDINARY]
        output = edges[2 * i + 2].exits[BatchVariant.ORDINARY].produced
        assert not entry.need.layout.sharded
        assert output.group is SumGroup.TP
        # Each rank owns 128 shared columns and one selected routed expert.
        partial = layer.moe(x) + shared(x)
        torch.testing.assert_close(
            partial, x * (128 + 64 * (get_parallel().moe_ep_rank + 1)), rtol=0, atol=0
        )
        partials.append(partial)
    return torch.stack(partials), x * (256 + 192)


def _check_mixed_distributed(rank):
    from sglang.srt.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(world_size=2, rank=rank, local_rank=rank)
    publish_build_topology(
        world_rank=rank,
        tp_size=2,
        ep_size=2,
        boundary_reduction="ar",
        disable_attn_tp_gather=True,
    )
    initialize_model_parallel()
    try:
        with (
            torch.device("cuda"),
            torch.inference_mode(),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16),
        ):
            partials, expected = _mixed_layer_partials()
            for partial in partials:
                actual = sum_output(partial, SumGroup.TP, None, may_quantize=False)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        destroy_model_parallel()


class TestStep5MegaMoEConfig(CustomTestCase):
    def test_selection_and_chunking(self):
        from sglang.srt.arg_groups.model_overrides import step5
        from sglang.srt.hardware_backend.sail.moe import mega_moe, mega_moe_config

        cfg = NS(
            kv_cache_dtype="auto",
            speculative_algorithm=None,
            enable_hierarchical_cache=False,
            disaggregation_mode="null",
            pp_size=1,
            attn_dp_size=1,
            tp_size=8,
            moe_a2a_backend="megamoe",
            moe_runner_backend="auto",
            enable_eplb=False,
            moe_dense_tp_size=None,
            cuda_graph_config=NS(prefill=NS(backend="disabled")),
            page_size=None,
            boundary_reduction="auto",
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            ep_num_redundant_experts=0,
            ep_dispatch_algorithm=None,
        )
        with override_platform(is_sail=False):
            with self.assertRaisesRegex(ValueError, "only --moe-a2a-backend none"):
                step5._step5_overrides(cfg, None)
        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with (
            override_platform(is_sail=True, device_sm=89),
            cap.override(16),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            patch.object(mega_moe, "require_precision_apis") as require,
        ):
            resolved = step5._step5_overrides(cfg, None)
            self.assertTrue(resolved["disable_attn_tp_gather"])
            self.assertEqual(resolved["moe_runner_backend"], "deep_gemm")
            for arch in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
                model = NS(hf_config=NS(architectures=[arch]), quantization="mxfp4")
                self.assertIsNone(mega_moe_config.resolve_token_budget(cfg, model, cfg))
                require.assert_called_with("mxf4xmxf4")
            with cap.override(0), self.assertRaisesRegex(ValueError, "positive"):
                mega_moe_config.resolve_token_budget(cfg, model, cfg)
            with (
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
                self.assertRaisesRegex(ValueError, "W4A4"),
            ):
                mega_moe_config.resolve_token_budget(cfg, model, cfg)
            cfg.ep_num_redundant_experts = 1
            with self.assertRaisesRegex(ValueError, "redundant"):
                step5._step5_overrides(cfg, None)


@unittest.skipUnless(
    torch.cuda.is_available()
    and get_platform().is_sail
    and get_platform().device_sm == 89,
    "Step5 MXFP4 MegaMoE requires SAIL SM89",
)
class TestStep5Mxfp4MoE(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

    def setUp(self):
        super().setUp()
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        self.enterContext(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16)
        )

    def test_mixed_layers_tp2_ep2(self):
        if torch.cuda.device_count() >= 2:
            run_distributed_test(_check_mixed_distributed, world_size=2)
            return

        # The one-PPU CI lane runs both real local banks sequentially. Only
        # the final sum is local here: each MegaMoE workspace uses MoE TP=1.
        partials = []
        for rank in range(2):
            group = NS(world_size=2, rank_in_group=rank)
            with (
                torch.device("cuda"),
                torch.inference_mode(),
                get_exec().comm.override(boundary_reduction="ar"),
                get_parallel().override(
                    tp_size=2,
                    tp_rank=rank,
                    tp_group=group,
                    attn_tp_size=2,
                    attn_tp_rank=rank,
                    attn_tp_group=group,
                    moe_ep_size=2,
                    moe_ep_rank=rank,
                    moe_ep_group=group,
                    moe_dense_tp_size=2,
                    disable_attn_tp_gather=True,
                ),
            ):
                partial, expected = _mixed_layer_partials()
                partials.append(partial)
        for actual in partials[0] + partials[1]:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bf16_exceptions_use_both_experts(self):
        # Equal gate logits give each expert half the output weight.
        with torch.device("cuda"), torch.inference_mode():
            model = _Step5ExpertsOnly(limit=1.0, bf16_layers=(0,))
            model.load_weights(_checkpoint(keep_bf16=True))
            DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
            inputs = torch.ones((3, 1024), dtype=torch.bfloat16)
            actual = model.model.layers[0].moe(inputs)
            torch.testing.assert_close(
                actual, torch.full_like(inputs, 192), rtol=0, atol=0
            )

    def test_post_silu_and_dropped_routes_across_chunks(self):
        # At limit=1, clamping before SiLU would quantize sigmoid(1) to 0.75.
        # At limit=7, MXFP4 rounds 7*7 to 48, giving 128*48 per unit down weight.
        with torch.device("cuda"), torch.inference_mode():
            inputs = torch.ones((18, 1024), dtype=torch.bfloat16)
            topk = StandardTopKOutput(
                topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]] * 6),
                topk_ids=torch.tensor(
                    [[0, 1], [-1, 1], [-1, -1]] * 6, dtype=torch.int32
                ),
                router_logits=torch.empty((18, 2)),
            )
            for limit, values in ((1.0, [224, 128, 0]), (7.0, [10752, 6144, 0])):
                with self.subTest(limit=limit):
                    model = _Step5ExpertsOnly(limit)
                    model.load_weights(_checkpoint())
                    DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
                    experts = model.model.layers[0].moe.experts
                    self.assertIsNone(experts.runner)
                    actual = experts(inputs, topk)
                    expected = torch.tensor(values * 6, dtype=torch.bfloat16)
                    torch.testing.assert_close(
                        actual, expected[:, None].expand_as(inputs), rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
