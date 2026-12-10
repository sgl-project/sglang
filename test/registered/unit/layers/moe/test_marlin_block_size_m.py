"""CPU unit tests for EP-normalized Marlin MoE block_size_m selection."""

import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe import fused_moe_triton
from sglang.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fused_marlin_mod
from sglang.srt.layers.moe.moe_runner import marlin as marlin_runner
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.utils import (
    select_marlin_block_size_m,
    select_marlin_block_size_m_for_pairs,
)
from sglang.srt.layers.muse_spark import muse_spark_fp4_moe
from sglang.srt.lora import lora_moe_runner_marlin
from sglang.srt.lora.lora_moe_runner_marlin import MarlinLoraRunnerCore
from sglang.srt.lora.lora_moe_runners import LoRAHooks
from sglang.srt.lora.marlin_lora_temp import moe_runner as experimental_marlin_runner
from sglang.srt.lora.moe.base_gemm_provider.marlin import MarlinPairProvider
from sglang.srt.lora.moe.quant_info import MoeLoraMarlinQuantInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSelectMarlinBlockSizeM(CustomTestCase):
    def test_thresholds_across_all_buckets(self):
        # Thresholds are 0.9 * block_size_m = 7.2, 14.4, 28.8, 43.2 tokens/expert.
        cases = [
            (0, 4, 128, 8),
            (1, 4, 128, 8),
            (230, 4, 128, 8),  # 7.1875 < 7.2
            (231, 4, 128, 16),  # 7.21875 >= 7.2
            (256, 4, 128, 16),  # 8.0
            (460, 4, 128, 16),  # 14.375 < 14.4
            (461, 4, 128, 32),  # 14.40625 >= 14.4
            (921, 4, 128, 32),  # 28.78125 < 28.8
            (922, 4, 128, 48),  # 28.8125 >= 28.8
            (1382, 4, 128, 48),  # 43.1875 < 43.2
            (1383, 4, 128, 64),  # 43.21875 >= 43.2
            (4096, 8, 64, 64),
        ]
        for num_tokens, topk, num_experts, expected in cases:
            with self.subTest(
                num_tokens=num_tokens, topk=topk, num_experts=num_experts
            ):
                self.assertEqual(
                    select_marlin_block_size_m(num_tokens, topk, num_experts),
                    expected,
                )

    def test_pairs_helper_matches_token_helper(self):
        for num_tokens in (0, 1, 230, 231, 460, 461, 921, 922, 1382, 1383, 4096):
            with self.subTest(num_tokens=num_tokens):
                self.assertEqual(
                    select_marlin_block_size_m_for_pairs(num_tokens * 4 / 128),
                    select_marlin_block_size_m(num_tokens, 4, 128),
                )

    def test_rejects_non_positive_num_experts(self):
        for bad_experts in (0, -1, -8):
            with self.subTest(num_experts=bad_experts):
                with self.assertRaises(ValueError):
                    select_marlin_block_size_m(16, 2, bad_experts)


class TestMarlinCallSitesNormalizeBlockSizeMUnderEP(CustomTestCase):
    def _run_fused_marlin_moe(
        self,
        *,
        num_tokens: int,
        topk: int,
        local_experts: int,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        tile_num_experts: int | None = None,
    ) -> tuple[int, list[int]]:
        hidden_size = 64
        inter_size = 32
        hidden_states = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        w1 = torch.zeros(local_experts, hidden_size // 16, 8, dtype=torch.int32)
        w2 = torch.zeros(
            local_experts, inter_size // 16, hidden_size * 2, dtype=torch.int32
        )
        w1_scale = torch.ones(local_experts, 1, dtype=torch.bfloat16)
        w2_scale = torch.ones(local_experts, 1, dtype=torch.bfloat16)
        gating_output = torch.zeros(num_tokens, local_experts)
        topk_weights = torch.ones(num_tokens, topk, dtype=torch.float32)
        topk_ids = torch.zeros(num_tokens, topk, dtype=torch.int32)
        workspace = torch.zeros(4, dtype=torch.int32)

        seen_align_block_sizes: list[int] = []
        seen_gemm_block_sizes: list[int] = []
        self.seen_align_num_experts: list[int] = []

        def fake_align(_topk_ids, block_size_m, num_experts, **_kwargs):
            seen_align_block_sizes.append(block_size_m)
            self.seen_align_num_experts.append(num_experts)
            return (
                torch.zeros(block_size_m, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
                torch.tensor([block_size_m], dtype=torch.int32),
            )

        def fake_marlin_gemm(_x, output, *_args, **kwargs):
            seen_gemm_block_sizes.append(kwargs["moe_block_size"])
            return output

        def fake_silu_and_mul(_inp, out):
            out.zero_()

        def fake_sum_reduce(_inp, out, _scale):
            out.zero_()

        fused = inspect.unwrap(fused_marlin_mod.fused_marlin_moe)
        with (
            mock.patch.object(fused_moe_triton, "moe_align_block_size", fake_align),
            mock.patch.object(
                fused_marlin_mod,
                "get_scalar_type",
                lambda *_a, **_kw: SimpleNamespace(id=0),
            ),
            mock.patch.object(
                fused_marlin_mod,
                "moe_wna16_marlin_gemm",
                fake_marlin_gemm,
                create=True,
            ),
            mock.patch.object(
                fused_marlin_mod, "silu_and_mul", fake_silu_and_mul, create=True
            ),
            mock.patch.object(
                fused_marlin_mod, "moe_sum_reduce", fake_sum_reduce, create=True
            ),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            fused(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                gating_output=gating_output,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                workspace=workspace,
                num_bits=4,
                **(
                    {}
                    if tile_num_experts is None
                    else {"tile_num_experts": tile_num_experts}
                ),
            )

        self.assertEqual(len(seen_align_block_sizes), 1)
        return seen_align_block_sizes[0], seen_gemm_block_sizes

    def test_fused_marlin_moe_ep_invariance(self):
        # M=256, topk=4, E_global=128 -> 8.0 tokens/expert -> block_size_m=16
        # regardless of EP sharding (previously EP=8 computed 64.0 -> block_size_m=64).
        for ep_size in (1, 2, 4, 8):
            local_experts = 128 // ep_size
            expert_map = (
                torch.full((128,), -1, dtype=torch.int32) if ep_size > 1 else None
            )
            global_num_experts = 128 if ep_size > 1 else -1
            with self.subTest(ep_size=ep_size):
                align_bs, gemm_bs = self._run_fused_marlin_moe(
                    num_tokens=256,
                    topk=4,
                    local_experts=local_experts,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                )
                self.assertEqual(align_bs, 16)
                self.assertEqual(gemm_bs, [16, 16])

    def test_fused_marlin_moe_fallbacks_without_ep_metadata(self):
        # Without expert_map, always divide by local E even if global_num_experts is set.
        align_bs, gemm_bs = self._run_fused_marlin_moe(
            num_tokens=256,
            topk=4,
            local_experts=16,
            global_num_experts=128,
            expert_map=None,
        )
        self.assertEqual(align_bs, 64)
        self.assertEqual(gemm_bs, [64, 64])

        # With expert_map set but global_num_experts=-1, fall back cleanly to local E.
        align_bs, gemm_bs = self._run_fused_marlin_moe(
            num_tokens=256,
            topk=4,
            local_experts=16,
            global_num_experts=-1,
            expert_map=torch.full((128,), -1, dtype=torch.int32),
        )
        self.assertEqual(align_bs, 64)
        self.assertEqual(gemm_bs, [64, 64])

    def test_fused_marlin_moe_tile_count_for_localized_ids(self):
        # Standard EP dispatch localizes ids without an expert_map (AWQ/GPTQ):
        # the tile follows the runner's global count, alignment stays local.
        align_bs, gemm_bs = self._run_fused_marlin_moe(
            num_tokens=256,
            topk=4,
            local_experts=16,
            global_num_experts=-1,
            expert_map=None,
            tile_num_experts=128,
        )
        self.assertEqual(align_bs, 16)
        self.assertEqual(gemm_bs, [16, 16])
        self.assertEqual(self.seen_align_num_experts, [16])

    def test_none_to_marlin_passes_global_count_for_tile(self):
        num_tokens, topk, hidden_size = 256, 4, 64
        local_experts, global_experts = 16, 128
        dispatch_output = SimpleNamespace(
            hidden_states=torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16),
            topk_output=SimpleNamespace(
                topk_ids=torch.zeros(num_tokens, topk, dtype=torch.int32),
                topk_weights=torch.ones(num_tokens, topk, dtype=torch.float32),
                router_logits=torch.zeros(num_tokens, global_experts),
            ),
        )
        # AWQ/GPTQ-style quant info: no expert_map, no global_num_experts.
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=torch.zeros(local_experts, 4, 8, dtype=torch.int32),
            w2_qweight=torch.zeros(local_experts, 2, 128, dtype=torch.int32),
            w13_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            w2_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
        )
        for num_experts, expected in ((global_experts, global_experts), (None, None)):
            config = MoeRunnerConfig(
                num_experts=num_experts,
                num_local_experts=local_experts,
                activation="silu",
            )
            seen: list = []

            def fake_fused(**kwargs):
                seen.append(kwargs.get("tile_num_experts"))
                return kwargs["hidden_states"]

            with self.subTest(num_experts=num_experts):
                with (
                    mock.patch.object(fused_marlin_mod, "fused_marlin_moe", fake_fused),
                    mock.patch(
                        "sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace",
                        return_value=torch.zeros(4, dtype=torch.int32),
                    ),
                ):
                    marlin_runner.fused_experts_none_to_marlin(
                        dispatch_output, quant_info, config
                    )
                self.assertEqual(seen, [expected])

    def test_lora_marlin_runner_normalizes_block_size_m_under_ep(self):
        num_tokens, topk, hidden_size, inter_size = 256, 4, 64, 32
        local_experts, global_experts = 16, 128

        config = MoeRunnerConfig(
            num_experts=global_experts,
            num_local_experts=local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_size,
            activation="silu",
        )
        core = MarlinLoraRunnerCore(config)
        dispatch_output = SimpleNamespace(
            hidden_states=torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16),
            topk_output=SimpleNamespace(
                topk_ids=torch.zeros(num_tokens, topk, dtype=torch.int32),
                topk_weights=torch.ones(num_tokens, topk, dtype=torch.float32),
            ),
        )
        hooks = LoRAHooks()

        ep_map = torch.full((global_experts,), -1, dtype=torch.int32)
        # Localized ids without an expert_map (AWQ/GPTQ under standard EP) still
        # tile by the runner's global count; without EP the count is local.
        for expert_map, global_num_experts, runner_num_experts, expected_bs in (
            (ep_map, global_experts, global_experts, 16),
            (None, -1, global_experts, 16),
            (ep_map, -1, global_experts, 16),
            (None, -1, local_experts, 64),
            (None, -1, None, 64),
        ):
            run_config = MoeRunnerConfig(
                num_experts=runner_num_experts,
                num_local_experts=local_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=inter_size,
                activation="silu",
            )
            seen_align: list[tuple[int, int]] = []
            seen_gemm: list[int] = []

            def fake_align(_topk_ids, block_size_m, num_experts, **_kwargs):
                seen_align.append((block_size_m, num_experts))
                return (
                    torch.zeros(block_size_m, dtype=torch.int32),
                    torch.zeros(1, dtype=torch.int32),
                    torch.tensor([block_size_m], dtype=torch.int32),
                )

            def fake_gemm(_x, output, *_args, **kwargs):
                seen_gemm.append(kwargs["moe_block_size"])
                return output

            quant_info = MarlinMoeQuantInfo(
                w13_qweight=torch.zeros(
                    local_experts, hidden_size // 16, 8, dtype=torch.int32
                ),
                w2_qweight=torch.zeros(
                    local_experts, inter_size // 16, hidden_size * 2, dtype=torch.int32
                ),
                w13_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
                w2_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
                w13_g_idx_sort_indices=None,
                w2_g_idx_sort_indices=None,
                weight_bits=4,
                expert_map=expert_map,
                global_num_experts=global_num_experts,
            )

            with self.subTest(
                has_expert_map=expert_map is not None,
                global_num_experts=global_num_experts,
                runner_num_experts=runner_num_experts,
            ):
                with (
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(9, 0)
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "moe_align_block_size",
                        fake_align,
                        create=True,
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "marlin_make_workspace",
                        lambda *_a, **_kw: torch.zeros(4, dtype=torch.int32),
                        create=True,
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "get_scalar_type",
                        lambda *_a, **_kw: SimpleNamespace(id=0),
                        create=True,
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "moe_wna16_marlin_gemm",
                        fake_gemm,
                        create=True,
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "silu_and_mul",
                        lambda _inp, out: out.zero_(),
                        create=True,
                    ),
                    mock.patch.object(
                        lora_moe_runner_marlin,
                        "moe_sum_reduce_triton",
                        lambda _inp, out, _scale: out.zero_(),
                        create=True,
                    ),
                ):
                    core.run_from_dispatch(
                        dispatch_output, quant_info, run_config, hooks
                    )

                expected_align_experts = (
                    global_num_experts
                    if expert_map is not None and global_num_experts > 0
                    else local_experts
                )
                self.assertEqual(seen_align, [(expected_bs, expected_align_experts)])
                self.assertEqual(seen_gemm, [expected_bs, expected_bs])

    def test_muse_spark_fp4_marlin_normalizes_block_size_m_under_ep(self):
        num_tokens, topk, hidden_size, inter_size = 256, 4, 64, 32
        local_experts, global_experts = 16, 128

        for expert_map, expected_bs, expected_align_experts in (
            (
                torch.full((global_experts,), -1, dtype=torch.int32),
                16,
                global_experts,
            ),
            (None, 64, local_experts),
        ):
            layer = muse_spark_fp4_moe.MuseSpark1xFp4Experts.__new__(
                muse_spark_fp4_moe.MuseSpark1xFp4Experts
            )
            torch.nn.Module.__init__(layer)
            layer.intermediate_size_per_partition = inter_size
            layer.num_local_experts = local_experts
            layer.global_num_experts = global_experts
            layer._expert_map = expert_map
            layer.w13_weight = torch.zeros(local_experts, 1, 1, dtype=torch.int32)
            layer.w2_weight = torch.zeros(local_experts, 1, 1, dtype=torch.int32)
            layer.w13_weight_scale = torch.ones(local_experts, 1)
            layer.w2_weight_scale = torch.ones(local_experts, 1)
            layer.w13_weight_scale_2 = torch.ones(local_experts)
            layer.w2_weight_scale_2 = torch.ones(local_experts)

            seen_align: list[tuple[int, int]] = []
            seen_gemm: list[int] = []

            def fake_align(_topk_ids, block_size_m, num_experts, **_kwargs):
                seen_align.append((block_size_m, num_experts))
                return (
                    torch.zeros(block_size_m, dtype=torch.int32),
                    torch.zeros(1, dtype=torch.int32),
                    torch.tensor([block_size_m], dtype=torch.int32),
                )

            def fake_gemm(_x, output, *_args, **kwargs):
                seen_gemm.append(kwargs["moe_block_size"])
                return output

            fake_scalar_types = SimpleNamespace(float4_e2m1f=SimpleNamespace(id=0))
            with self.subTest(has_expert_map=expert_map is not None):
                with (
                    mock.patch.dict(
                        "sys.modules",
                        {
                            "sgl_kernel.scalar_type": SimpleNamespace(
                                scalar_types=fake_scalar_types
                            ),
                            "sglang.kernels.ops.activation.activation": SimpleNamespace(
                                silu_and_mul=lambda _inp, out, **_kw: out.zero_()
                            ),
                            "sglang.kernels.ops.moe.moe_wna16_marlin": SimpleNamespace(
                                moe_wna16_marlin_gemm=fake_gemm
                            ),
                        },
                    ),
                    mock.patch.object(
                        fused_moe_triton, "moe_align_block_size", fake_align
                    ),
                    mock.patch(
                        "sglang.srt.layers.moe.token_dispatcher.standard._map_topk_ids_to_local_experts",
                        side_effect=lambda ids, _emap: ids,
                    ),
                    mock.patch(
                        "sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace",
                        return_value=torch.zeros(4, dtype=torch.int32),
                    ),
                ):
                    layer._marlin_expert_outputs(
                        torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16),
                        torch.ones(num_tokens, topk, dtype=torch.float32),
                        torch.zeros(num_tokens, topk, dtype=torch.int32),
                    )

                self.assertEqual(seen_align, [(expected_bs, expected_align_experts)])
                self.assertEqual(seen_gemm, [expected_bs, expected_bs])

    def test_marlin_pair_provider_normalizes_block_size_m_under_ep(self):
        num_tokens, topk, hidden_size, inter_size = 256, 4, 64, 32
        local_experts, global_experts = 16, 128

        # _prepared_fields captures global num_experts and falls back to local.
        fake_ep_layer = SimpleNamespace(
            w13_weight=torch.zeros(local_experts, 4, 8, dtype=torch.int32),
            w2_weight=torch.zeros(local_experts, 2, 128, dtype=torch.int32),
            w13_weight_scale=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            w2_weight_scale=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            num_local_experts=local_experts,
            num_experts=global_experts,
            intermediate_size_per_partition=inter_size,
            hidden_size=hidden_size,
            moe_runner_config=SimpleNamespace(is_gated=True),
        )
        self.assertEqual(
            MoeLoraMarlinQuantInfo._prepared_fields(fake_ep_layer)["num_experts"],
            global_experts,
        )
        fake_local_only = SimpleNamespace(**fake_ep_layer.__dict__)
        del fake_local_only.num_experts
        self.assertEqual(
            MoeLoraMarlinQuantInfo._prepared_fields(fake_local_only)["num_experts"],
            local_experts,
        )

        hidden_states = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        topk_ids = torch.zeros(num_tokens, topk, dtype=torch.int32)
        for num_experts, expected_bs in ((global_experts, 16), (None, 64)):
            quant_info = MoeLoraMarlinQuantInfo(
                w13_qweight=fake_ep_layer.w13_weight,
                w2_qweight=fake_ep_layer.w2_weight,
                w13_scales=fake_ep_layer.w13_weight_scale,
                w2_scales=fake_ep_layer.w2_weight_scale,
                num_local_experts=local_experts,
                num_experts=num_experts,
                intermediate_size=inter_size,
                hidden_size=hidden_size,
                gate_up_slices=2,
            )
            provider = object.__new__(MarlinPairProvider)
            provider.quant_info = quant_info
            provider._padded_intermediate_size = inter_size
            provider._gate_up_slices = 2

            seen_bs: list[int] = []

            def fake_sorted_rows(_x, _ids, _k, block_size_m, _ws):
                seen_bs.append(block_size_m)
                return dict(
                    hidden_states=hidden_states,
                    sorted_token_ids=torch.zeros(block_size_m, dtype=torch.int32),
                    expert_ids=torch.zeros(1, dtype=torch.int32),
                    num_tokens_post_padded=torch.tensor(
                        [block_size_m], dtype=torch.int32
                    ),
                    pair_to_row=torch.zeros(num_tokens * topk, dtype=torch.int32),
                    num_pairs=num_tokens * topk,
                    top_k=topk,
                )

            with self.subTest(num_experts=num_experts):
                with (
                    mock.patch.object(provider, "_sorted_rows", fake_sorted_rows),
                    mock.patch(
                        "sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace",
                        return_value=torch.zeros(4, dtype=torch.int32),
                    ),
                ):
                    row_state = provider.prepare(hidden_states, topk_ids, topk)

                self.assertEqual(seen_bs, [expected_bs])
                self.assertEqual(row_state.block_size_m, expected_bs)

    def test_experimental_sgl_marlin_lora_normalizes_block_size_m_under_ep(self):
        num_tokens, topk, hidden_size, inter_size = 256, 4, 64, 32
        local_experts, global_experts = 16, 128

        dispatch_output = StandardDispatchOutput(
            hidden_states=torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16),
            hidden_states_scale=None,
            topk_output=SimpleNamespace(
                topk_ids=torch.zeros(num_tokens, topk, dtype=torch.int32),
                topk_weights=torch.ones(num_tokens, topk, dtype=torch.float32),
            ),
        )
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=torch.zeros(
                local_experts, hidden_size // 16, 8, dtype=torch.int32
            ),
            w2_qweight=torch.zeros(
                local_experts, inter_size // 16, hidden_size * 2, dtype=torch.int32
            ),
            w13_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            w2_scales=torch.ones(local_experts, 1, dtype=torch.bfloat16),
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
        )
        lora_info = SimpleNamespace(
            lora_use_virtual_experts=True,
            max_lora_rank=8,
            has_active_lora=False,
            gate_up_lora_b_weights=torch.zeros(1, local_experts, 1, 1),
            down_lora_a_weights=torch.zeros(1, local_experts, 1, 1),
        )

        for num_experts, expected_bs in ((global_experts, 16), (local_experts, 64)):
            config = MoeRunnerConfig(
                num_experts=num_experts,
                num_local_experts=local_experts,
                hidden_size=hidden_size,
                intermediate_size_per_partition=inter_size,
                activation="silu",
            )
            seen_align: list[tuple[int, int]] = []
            seen_gemm: list[int] = []

            def fake_align(_topk_ids, block_size_m, align_experts, **_kwargs):
                seen_align.append((block_size_m, align_experts))
                return (
                    torch.zeros(block_size_m, dtype=torch.int32),
                    torch.zeros(1, dtype=torch.int32),
                    torch.tensor([block_size_m], dtype=torch.int32),
                )

            def fake_gemm(_x, output, *_args, **kwargs):
                seen_gemm.append(kwargs["moe_block_size"])
                return output

            virtual_experts_mod = (
                "sglang.kernels.ops.lora.moe.trtllm_lora_temp.virtual_experts"
            )
            fake_virtual_experts = SimpleNamespace(
                _prewarm_per_expert_lora_routes=lambda *_a, **_kw: False,
                merged_experts_fused_moe_lora_add=lambda *_a, **_kw: None,
            )
            with self.subTest(num_experts=num_experts):
                with (
                    mock.patch.dict(
                        "sys.modules",
                        {virtual_experts_mod: fake_virtual_experts},
                    ),
                    mock.patch(
                        "sglang.srt.model_executor.runner.get_is_capture_mode",
                        return_value=False,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "moe_align_block_size",
                        fake_align,
                        create=True,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "marlin_make_workspace",
                        lambda *_a, **_kw: torch.zeros(4, dtype=torch.int32),
                        create=True,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "get_scalar_type",
                        lambda *_a, **_kw: SimpleNamespace(id=0),
                        create=True,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "moe_wna16_marlin_gemm",
                        fake_gemm,
                        create=True,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "silu_and_mul",
                        lambda _inp, out: out.zero_(),
                        create=True,
                    ),
                    mock.patch.object(
                        experimental_marlin_runner,
                        "moe_sum_reduce_triton",
                        lambda _inp, out, _scale: out.zero_(),
                        create=True,
                    ),
                ):
                    experimental_marlin_runner.fused_experts_experimental_sgl_marlin_lora(
                        dispatch_output, quant_info, config, lora_info
                    )

                self.assertEqual(seen_align, [(expected_bs, local_experts)])
                self.assertEqual(seen_gemm, [expected_bs, expected_bs])


if __name__ == "__main__":
    unittest.main()
