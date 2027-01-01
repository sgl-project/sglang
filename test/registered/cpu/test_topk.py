import itertools
import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.moe.topk import (
    biased_grouped_topk_cpu,
)
from sglang.srt.layers.moe.topk import (
    biased_grouped_topk_impl as native_biased_grouped_topk,
)
from sglang.srt.layers.moe.topk import biased_topk_impl as native_biased_topk
from sglang.srt.layers.moe.topk import fused_topk_torch_native as native_fused_topk
from sglang.srt.layers.moe.topk import grouped_topk_gpu as native_grouped_topk
from sglang.srt.models.llama4 import Llama4MoE
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")


class TestGemma4FusedRouting(CustomTestCase):
    def test_post_topk_preserves_input_order(self):
        generator = torch.Generator().manual_seed(7)
        topk, num_experts = 19, 32
        for dtype, index_dtype in (
            (torch.bfloat16, torch.int64),
            (torch.float16, torch.int32),
            (torch.float32, torch.int64),
        ):
            with self.subTest(dtype=dtype, index_dtype=index_dtype):
                logits = torch.randn(4, topk + 3, generator=generator, dtype=dtype)[
                    :, :topk
                ]
                logits[:, -1] = -torch.inf
                ids = torch.stack(
                    [torch.randperm(num_experts, generator=generator) for _ in range(4)]
                ).to(index_dtype)[:, :topk]
                scales = torch.linspace(0.5, 2, num_experts, dtype=dtype)
                expected = logits.float().softmax(-1) * scales.float()[ids.long()]

                weights, out_ids = torch.ops.sgl_kernel.gemma_routing_post_topk_cpu(
                    logits, ids, scales
                )
                torch.testing.assert_close(out_ids, ids.int())
                torch.testing.assert_close(weights, expected)

    def test_post_topk_rejects_out_of_range_ids(self):
        with self.assertRaisesRegex(RuntimeError, "Expert ID out of range"):
            torch.ops.sgl_kernel.gemma_routing_post_topk_cpu(
                torch.zeros(1, 1), torch.tensor([[2**32]]), torch.ones(1)
            )

    def test_topk_softmax_then_scale(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                logits = torch.tensor(
                    [[3, 5, 5, 5, 99], [-4, -2, -3, -1, 99]], dtype=dtype
                )[:, :4]
                scales = torch.tensor([16, 2, 4, 8], dtype=dtype)
                expected_ids = torch.tensor([[1, 2], [3, 1]], dtype=torch.int32)
                selected = logits.float().gather(-1, expected_ids.long())
                expected_weights = selected.softmax(-1) * scales.float()[expected_ids]

                weights, ids = torch.ops.sgl_kernel.gemma4_fused_routing_cpu(
                    logits, scales, 2
                )
                torch.testing.assert_close(ids, expected_ids)
                torch.testing.assert_close(weights, expected_weights)


# This is used by the Deepseek-V2 model
class TestGroupedTopK(CustomTestCase):
    def _run_single_test(
        self, M, E, G, topk, topk_group, renormalize, dtype, gating_dtype=None
    ):
        torch.manual_seed(12)
        if gating_dtype is None:
            gating_dtype = dtype

        # expand gating_output by M, otherwise bfloat16 fall into same value aftering truncating
        hidden_states = torch.randn(M, 100, dtype=dtype)
        gating_output = torch.randn(M, E, dtype=gating_dtype) * 2 * M

        ref_topk_weights, ref_topk_ids = native_grouped_topk(
            hidden_states.float(),
            gating_output.float(),
            topk,
            renormalize,
            G,
            topk_group,
        )

        # fused version
        topk_weights, topk_ids = torch.ops.sgl_kernel.grouped_topk_cpu(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            G,
            topk_group,
            0,
            None,
            None,
        )

        res = torch.zeros(M, E, dtype=torch.float)
        ref = torch.zeros(M, E, dtype=torch.float)
        res.scatter_(1, topk_ids.long(), topk_weights)
        ref.scatter_(1, ref_topk_ids.long(), ref_topk_weights)
        torch.testing.assert_close(res, ref)

    def test_grouped_topk(self):
        for renormalize in [True, False]:
            self._run_single_test(123, 8, 2, 2, 1, renormalize, torch.bfloat16)
            self._run_single_test(123, 16, 4, 3, 2, renormalize, torch.bfloat16)
            self._run_single_test(123, 32, 4, 3, 2, renormalize, torch.bfloat16)
            self._run_single_test(1123, 32, 4, 3, 2, renormalize, torch.bfloat16)
            self._run_single_test(123, 64, 1, 6, 1, renormalize, torch.bfloat16)
            self._run_single_test(123, 256, 8, 4, 8, renormalize, torch.bfloat16)
            self._run_single_test(123, 160, 8, 6, 2, renormalize, torch.bfloat16)
            self._run_single_test(
                123, 160, 8, 6, 2, renormalize, torch.bfloat16, torch.float32
            )


# DeepSeek V2/V3/R1 uses biased_grouped_top
class TestBiasedGroupedTopK(CustomTestCase):
    def _run_single_test(
        self,
        M,
        E,
        G,
        topk,
        topk_group,
        renormalize,
        gating_dtype,
        bias_dtype,
        routed_scaling_factor,
    ):
        torch.manual_seed(1024)

        # expand gating_output by M, otherwise bfloat16 fall into same value aftering truncating
        hidden_states = torch.randn(M, 100, dtype=torch.bfloat16)
        gating_output = torch.randn(M, E, dtype=gating_dtype) * 2 * M
        correction_bias = torch.randn(E, dtype=bias_dtype)

        ref_topk_weights, ref_topk_ids = native_biased_grouped_topk(
            hidden_states.float(),
            gating_output.float(),
            correction_bias.float(),
            topk,
            renormalize,
            G,
            topk_group,
        )
        ref_topk_weights = (
            ref_topk_weights * routed_scaling_factor
            if routed_scaling_factor is not None
            else ref_topk_weights
        )
        # fused version
        topk_weights, topk_ids = torch.ops.sgl_kernel.biased_grouped_topk_cpu(
            hidden_states,
            gating_output,
            correction_bias,
            topk,
            renormalize,
            G,
            topk_group,
            0,
            routed_scaling_factor,
            None,
        )

        res = torch.zeros(M, E, dtype=torch.float)
        ref = torch.zeros(M, E, dtype=torch.float)
        res.scatter_(1, topk_ids.long(), topk_weights)
        ref.scatter_(1, ref_topk_ids.long(), ref_topk_weights)
        torch.testing.assert_close(res, ref)

    def test_biased_grouped_topk(self):
        # M=34 ties two experts' scores under bf16 bias for E_num=160 (GLM-4.5's
        # routed expert count), sending them to different-but-equally-valid groups;
        # M=35 sidesteps that coincidental tie.
        for renormalize in [False]:
            for bias_dtype in [torch.float32, torch.bfloat16]:
                for gating_dtype in [torch.float32, torch.bfloat16]:
                    for routed_scaling_factor in [None, 1.125]:
                        for M, E_num in [
                            (34, 128),
                            (25, 160),
                            (34, 192),
                            (34, 256),
                            (34, 288),
                            (34, 384),
                        ]:
                            self._run_single_test(
                                M,
                                E_num,
                                8,
                                8,
                                2,
                                renormalize,
                                gating_dtype,
                                bias_dtype,
                                routed_scaling_factor,
                            )

    def test_biased_grouped_topk_288_fp32_bias(self):
        """GLM-5-Next routes E=288, G=1, topk_group=1, topk=8 with FP32 bias."""
        for renormalize in [True, False]:
            for gating_dtype in [torch.bfloat16, torch.float32]:
                for routed_scaling_factor in [None, 2.5]:
                    with self.subTest(
                        renormalize=renormalize,
                        gating_dtype=gating_dtype,
                        routed_scaling_factor=routed_scaling_factor,
                    ):
                        self._run_single_test(
                            34,
                            288,
                            1,
                            8,
                            1,
                            renormalize,
                            gating_dtype,
                            torch.float32,
                            routed_scaling_factor,
                        )

        # Bias spread (288 * 1e-4 = 0.0288 around 1.0) collapses under bf16
        # truncation (ULP ~ 7.8e-3 at 1.0), so tie-breaking requires fp32 bias.
        hidden_states = torch.zeros(4, 16, dtype=torch.bfloat16)
        gating_output = torch.zeros(4, 288, dtype=torch.bfloat16)
        correction_bias = 1.0 + torch.arange(288, dtype=torch.float32) * 1e-4
        topk_weights, topk_ids = biased_grouped_topk_cpu(
            hidden_states,
            gating_output,
            correction_bias,
            topk=8,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        expected_ids = torch.arange(287, 279, -1, dtype=torch.int32).repeat(4, 1)
        expected_weights = torch.full((4, 8), 2.5 / 8.0, dtype=torch.float32)
        self.assertTrue(torch.equal(topk_ids, expected_ids))
        torch.testing.assert_close(topk_weights, expected_weights)

    def test_biased_grouped_topk_nemotron(self):
        """Nemotron-30B (k=6) and Nemotron-120B (E=512, G=8, topk_group=2, k=22 > SmallTopK::kMaxK)."""
        configs = [
            # (M, E, G, topk, topk_group, scaling_factor)
            (34, 128, 1, 6, 1, 2.5),
            (34, 512, 8, 22, 2, 5.0),
        ]
        for M, E, G, topk, topk_group, scaling in configs:
            for renormalize in [True, False]:
                for gating_dtype in [torch.bfloat16, torch.float32]:
                    for routed_scaling_factor in [None, scaling]:
                        with self.subTest(
                            E=E,
                            G=G,
                            topk=topk,
                            topk_group=topk_group,
                            renormalize=renormalize,
                            gating_dtype=gating_dtype,
                            routed_scaling_factor=routed_scaling_factor,
                        ):
                            self._run_single_test(
                                M,
                                E,
                                G,
                                topk,
                                topk_group,
                                renormalize,
                                gating_dtype,
                                torch.float32,
                                routed_scaling_factor,
                            )


# GLM-4.5 folds its shared expert into the routed set as an always-selected
# extra slot (id == num_routed_experts); the kernel must match
# biased_grouped_topk_impl's num_fused_shared_experts semantics exactly.
class TestBiasedGroupedTopKFusedSharedExpert(CustomTestCase):
    def _run_single_test(
        self,
        M,
        E,
        G,
        topk_group,
        renormalize,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
    ):
        torch.manual_seed(7)
        topk_routed = 8
        topk = topk_routed + 1

        hidden_states = torch.randn(M, 100, dtype=torch.bfloat16)
        gating_output = torch.randn(M, E, dtype=torch.float32) * 3
        correction_bias = torch.randn(E, dtype=torch.float32)

        ref_topk_weights, ref_topk_ids = native_biased_grouped_topk(
            hidden_states.float(),
            gating_output.float(),
            correction_bias.float(),
            topk,
            renormalize,
            G,
            topk_group,
            num_fused_shared_experts=1,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        )
        topk_weights, topk_ids = biased_grouped_topk_cpu(
            hidden_states,
            gating_output,
            correction_bias,
            topk,
            renormalize,
            G,
            topk_group,
            num_fused_shared_experts=1,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        )

        self.assertTrue(torch.equal(topk_ids.long(), ref_topk_ids))
        self.assertTrue((topk_ids[:, -1] == E).all())
        torch.testing.assert_close(topk_weights, ref_topk_weights, atol=1e-4, rtol=1e-4)

    def test_fused_shared_expert(self):
        for renormalize in [True, False]:
            for routed_scaling_factor in [None, 0.0, 1.0, 2.5]:
                for apply_routed_scaling_factor_on_output in [False, True]:
                    if (
                        apply_routed_scaling_factor_on_output
                        and routed_scaling_factor is None
                    ):
                        continue
                    for E_num in [128, 160, 192, 256, 288, 384]:
                        for G, topk_group in (
                            [(8, 2), (1, 1)] if E_num == 288 else [(8, 2)]
                        ):
                            with self.subTest(
                                num_experts=E_num,
                                num_expert_group=G,
                                topk_group=topk_group,
                                renormalize=renormalize,
                                routed_scaling_factor=routed_scaling_factor,
                                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                            ):
                                self._run_single_test(
                                    12,
                                    E_num,
                                    G,
                                    topk_group,
                                    renormalize,
                                    routed_scaling_factor,
                                    apply_routed_scaling_factor_on_output,
                                )

    def test_topk_boundaries(self):
        """Check selected-group capacity and weights across vector boundaries."""
        hidden_states = torch.zeros(3, 4, dtype=torch.bfloat16)
        scaling_factor = 2.5
        for (
            topk,
            shared,
            renormalize,
            apply_scale,
            equal_weights,
            dtype,
            topk_group,
        ) in itertools.product(
            [15, 16, 17, 32, 33, 64, 65],
            [0, 1],
            [False, True],
            [False, True],
            [False, True],
            [torch.float32, torch.bfloat16],
            [2, 8],
        ):
            with self.subTest(
                topk=topk,
                shared=shared,
                renormalize=renormalize,
                apply_scale=apply_scale,
                equal_weights=equal_weights,
                dtype=dtype,
                topk_group=topk_group,
            ):
                logits = (
                    torch.zeros(128) if equal_weights else torch.linspace(-3, 3, 128)
                )
                gating_output = logits.repeat(3, 1).to(dtype)
                bias = (
                    torch.zeros(128)
                    if equal_weights
                    else torch.linspace(-0.1, 0.1, 128)
                )
                kwargs = {
                    "hidden_states": hidden_states,
                    "gating_output": gating_output,
                    "correction_bias": bias,
                    "topk": topk,
                    "renormalize": renormalize,
                    "num_expert_group": 8,
                    "topk_group": topk_group,
                    "num_fused_shared_experts": shared,
                    "routed_scaling_factor": scaling_factor,
                    "apply_routed_scaling_factor_on_output": apply_scale,
                }
                routed_count = topk - shared
                if routed_count > topk_group * 16:
                    with self.assertRaisesRegex(RuntimeError, "routed topk exceeds"):
                        biased_grouped_topk_cpu(**kwargs)
                    continue

                weights, ids = biased_grouped_topk_cpu(**kwargs)
                scores = gating_output.float().sigmoid()
                expected_ids = torch.topk(scores + bias, k=topk, dim=-1).indices
                expected = scores.gather(1, expected_ids)
                for row in ids[:, :routed_count]:
                    self.assertEqual(torch.unique(row).numel(), routed_count)
                if renormalize:
                    expected /= expected[:, :routed_count].sum(dim=-1, keepdim=True)
                if apply_scale:
                    expected *= scaling_factor
                if shared:
                    expected[:, -1] = 1.0 if apply_scale else 1.0 / scaling_factor
                    self.assertTrue((ids[:, -1] == 128).all())
                if not equal_weights:
                    torch.testing.assert_close(
                        ids[:, :routed_count].long(), expected_ids[:, :routed_count]
                    )
                torch.testing.assert_close(weights, expected, atol=1e-4, rtol=1e-4)


class TestBiasedTopK(CustomTestCase):
    def test_biased_topk_returns_logical_ids_with_eplb_info(self):
        hidden_states = torch.ones(1, 4)
        gating_output = torch.tensor([[10.0, 9.0, 1.0, 0.0]])
        correction_bias = torch.zeros(4)
        dispatch_info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [2, 3, 0, 1], dtype=torch.int64
            ),
            partial_logical_to_all_physical_map=torch.tensor(
                [[2], [3], [0], [1]], dtype=torch.int64
            ),
            partial_logical_to_all_physical_map_num_valid=torch.ones(
                4, dtype=torch.int64
            ),
            num_physical_experts=4,
        )

        _, topk_ids = native_biased_topk(
            hidden_states=hidden_states,
            gating_output=gating_output,
            correction_bias=correction_bias,
            topk=2,
            renormalize=False,
            scoring_func="sqrtsoftplus",
            expert_location_dispatch_info=dispatch_info,
        )

        torch.testing.assert_close(topk_ids, torch.tensor([[0, 1]], dtype=torch.int32))


class TestTopK(CustomTestCase):
    def _run_single_test(self, M, E, topk, renormalize, dtype):
        torch.manual_seed(1998)

        # expand gating_output by M, otherwise bfloat16 fall into same value aftering truncating
        hidden_states = torch.randn(M, 100, dtype=dtype)
        gating_output = torch.randn(M, E, dtype=dtype) * 2 * M

        ref_topk_weights, ref_topk_ids = native_fused_topk(
            hidden_states.float(),
            gating_output.float(),
            topk,
            renormalize,
        )

        # fused version
        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_softmax_cpu(
            hidden_states, gating_output, topk, renormalize
        )

        res = torch.zeros(M, E, dtype=torch.float)
        ref = torch.zeros(M, E, dtype=torch.float)
        res.scatter_(1, topk_ids.long(), topk_weights)
        ref.scatter_(1, ref_topk_ids.long(), ref_topk_weights)
        torch.testing.assert_close(res, ref)

    def test_topk(self):
        for renormalize in [True, False]:
            self._run_single_test(123, 8, 2, renormalize, torch.bfloat16)
            self._run_single_test(123, 16, 3, renormalize, torch.bfloat16)
            self._run_single_test(123, 32, 3, renormalize, torch.bfloat16)
            self._run_single_test(123, 32, 3, renormalize, torch.bfloat16)
            self._run_single_test(123, 64, 6, renormalize, torch.bfloat16)
            self._run_single_test(123, 256, 4, renormalize, torch.bfloat16)
            self._run_single_test(123, 160, 6, renormalize, torch.bfloat16)
            self._run_single_test(123, 192, 6, renormalize, torch.bfloat16)
            self._run_single_test(123, 288, 8, renormalize, torch.bfloat16)
            self._run_single_test(123, 2560, 8, renormalize, torch.bfloat16)

    def test_topk_softmax_mixed_input_dtypes(self):
        torch.manual_seed(0)
        hidden_states = torch.randn((17, 16), dtype=torch.bfloat16)
        gating_output = torch.randn((17, 128), dtype=torch.float32)
        correction_bias = torch.randn(128, dtype=torch.float32)

        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_softmax_cpu(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=8,
            renormalize=True,
            correction_bias=correction_bias,
        )

        scores = torch.softmax(gating_output, dim=-1)
        expected_ids = torch.topk(
            scores + correction_bias.unsqueeze(0), k=8, dim=-1
        ).indices
        expected_weights = scores.gather(1, topk_ids.to(torch.int64))
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)

        self.assertEqual(
            torch.sort(topk_ids.to(torch.int64), dim=-1).values.tolist(),
            torch.sort(expected_ids, dim=-1).values.tolist(),
        )
        torch.testing.assert_close(topk_weights, expected_weights)

    def test_topk_softmax_with_correction_bias(self):
        """Bias must affect expert selection without becoming a routing weight."""
        for num_tokens, num_experts, topk, with_bias, renormalize in itertools.product(
            [1, 17, 128],
            [16, 128, 384, 512, 2560],
            [1, 2, 4, 8],
            [False, True],
            [False, True],
        ):
            torch.manual_seed(0)
            hidden_states = torch.randn((num_tokens, 16), dtype=torch.bfloat16)
            gating_output = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16)
            correction_bias = torch.randn(num_experts) if with_bias else None

            topk_weights, topk_ids = torch.ops.sgl_kernel.topk_softmax_cpu(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
                correction_bias=correction_bias,
            )

            scores = torch.softmax(gating_output.float(), dim=-1)
            scores_for_choice = scores
            if correction_bias is not None:
                scores_for_choice = scores_for_choice + correction_bias.unsqueeze(0)
            expected_choice_scores = torch.topk(
                scores_for_choice, k=topk, dim=-1, sorted=True
            ).values
            selected_choice_scores = torch.sort(
                scores_for_choice.gather(1, topk_ids.to(torch.int64)),
                dim=-1,
                descending=True,
            ).values

            expected_weights = scores.gather(1, topk_ids.to(torch.int64))
            if renormalize:
                expected_weights = expected_weights / expected_weights.sum(
                    dim=-1, keepdim=True
                )

            self.assertEqual(topk_ids.dtype, torch.int32)
            self.assertEqual(topk_weights.dtype, torch.float32)
            self.assertTrue(torch.all((topk_ids >= 0) & (topk_ids < num_experts)))
            sorted_ids = torch.sort(topk_ids, dim=-1).values
            self.assertTrue(torch.all(sorted_ids[:, 1:] != sorted_ids[:, :-1]))
            torch.testing.assert_close(
                selected_choice_scores,
                expected_choice_scores,
                atol=1e-4,
                rtol=1e-4,
            )
            torch.testing.assert_close(
                topk_weights, expected_weights, atol=1e-4, rtol=1e-4
            )


class TestCustomTopK(CustomTestCase):
    def _run_single_test(
        self, M, E, topk, renormalize, dtype, native_custom_f, fused_custom_f
    ):
        torch.manual_seed(16)

        # expand gating_output by M, otherwise bfloat16 fall into same value aftering truncating
        hidden_states = torch.randn(M, 100, dtype=dtype)
        gating_output = torch.randn(M, E, dtype=dtype) * 2 * M

        ref_topk_weights, ref_topk_ids = native_custom_f(
            hidden_states.float(),
            gating_output.float(),
            topk,
            renormalize,
        )

        # fused version
        topk_weights, topk_ids = fused_custom_f(
            hidden_states, gating_output, topk, renormalize
        )

        res = torch.zeros(M, E, dtype=torch.float)
        ref = torch.zeros(M, E, dtype=torch.float)
        res.scatter_(1, topk_ids.long(), topk_weights)
        ref.scatter_(1, ref_topk_ids.long(), ref_topk_weights)
        torch.testing.assert_close(res, ref)

    def test_custom_topk(self):
        test_custom_functions = [
            (Llama4MoE.custom_routing_function, torch.ops.sgl_kernel.topk_sigmoid_cpu)
        ]
        for native_custom_f, fused_custom_f in test_custom_functions:
            self._run_single_test(
                123, 8, 1, False, torch.bfloat16, native_custom_f, fused_custom_f
            )
            self._run_single_test(
                123, 16, 1, False, torch.bfloat16, native_custom_f, fused_custom_f
            )
            self._run_single_test(
                123, 32, 1, False, torch.bfloat16, native_custom_f, fused_custom_f
            )

    def test_topk_sigmoid_with_correction_bias(self):
        """Biased scores must select experts while returned weights stay unbiased."""
        for num_tokens, num_experts, topk, with_bias, renormalize in itertools.product(
            [1, 17, 128],
            [16, 128, 192, 256, 288, 384, 512],
            [1, 2, 4, 8],
            [False, True],
            [False, True],
        ):
            torch.manual_seed(0)
            hidden_states = torch.randn((num_tokens, 16), dtype=torch.bfloat16)
            gating_output = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16)
            correction_bias = torch.randn(num_experts) if with_bias else None

            topk_weights, topk_ids = torch.ops.sgl_kernel.topk_sigmoid_cpu(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
                correction_bias=correction_bias,
            )

            scores = torch.sigmoid(gating_output.float())
            scores_for_choice = scores
            if correction_bias is not None:
                scores_for_choice = scores_for_choice + correction_bias.unsqueeze(0)

            expected_choice_scores = torch.topk(
                scores_for_choice, k=topk, dim=-1
            ).values
            selected_choice_scores = torch.sort(
                scores_for_choice.gather(1, topk_ids.to(torch.int64)),
                dim=-1,
                descending=True,
            ).values

            expected_weights = scores.gather(1, topk_ids.to(torch.int64))
            if renormalize:
                expected_weights /= expected_weights.sum(dim=-1, keepdim=True)

            self.assertEqual(topk_ids.dtype, torch.int32)
            self.assertEqual(topk_weights.dtype, torch.float32)
            self.assertTrue(torch.equal(selected_choice_scores, expected_choice_scores))
            torch.testing.assert_close(
                topk_weights, expected_weights, atol=1e-4, rtol=1e-4
            )

    def test_topk_sigmoid_mixed_input_dtypes(self):
        torch.manual_seed(0)
        hidden_states = torch.randn((17, 16), dtype=torch.bfloat16)
        gating_output = torch.randn((17, 256), dtype=torch.float32)

        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_sigmoid_cpu(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=8,
            renormalize=True,
            correction_bias=None,
        )

        scores = torch.sigmoid(gating_output)
        expected_ids = torch.topk(scores, k=8, dim=-1).indices
        expected_weights = scores.gather(1, topk_ids.to(torch.int64))
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)

        self.assertTrue(
            torch.equal(
                torch.sort(topk_ids.to(torch.int64), dim=-1).values,
                torch.sort(expected_ids, dim=-1).values,
            )
        )
        torch.testing.assert_close(topk_weights, expected_weights, atol=1e-5, rtol=1e-5)

    def test_fused_moe_router_cpu(self):
        for (
            num_tokens,
            hidden_dim,
            num_experts,
            topk,
            softcap,
            with_bias,
        ) in itertools.product(
            [17, 128],
            [64, 257],
            [8, 16, 32],
            [1, 2, 4],
            [0.0, 30.0],
            [False, True],
        ):
            torch.manual_seed(0)
            hidden_states = (
                torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16) / 16
            )
            router_weight = (
                torch.randn((num_experts, hidden_dim), dtype=torch.float32) / 16
            )
            router_weight[:, 0] += torch.linspace(-0.03, 0.03, num_experts)
            correction_bias = (
                torch.linspace(-0.05, 0.05, num_experts) if with_bias else None
            )

            logits = hidden_states.float() @ router_weight.t()
            if softcap != 0:
                logits = torch.tanh(logits / softcap) * softcap
            if correction_bias is not None:
                logits = logits + correction_bias
            ref_weights, ref_ids = torch.topk(
                torch.softmax(logits, dim=-1), topk, dim=-1
            )

            out_weights, out_ids = torch.ops.sgl_kernel.fused_moe_router_cpu(
                moe_softcapping=softcap,
                hidden_states=hidden_states,
                gating_output=router_weight,
                topk=topk,
                renormalize=False,
                correction_bias=correction_bias,
            )

            torch.testing.assert_close(out_ids, ref_ids.to(torch.int32), rtol=0, atol=0)
            torch.testing.assert_close(out_weights, ref_weights, rtol=5e-4, atol=5e-4)

    def test_topk_sqrtsoftplus_cpu(self):
        for (
            (num_tokens, num_experts, topk),
            with_bias,
            renormalize,
        ) in itertools.product(
            [(1, 128, 8), (17, 256, 8), (3, 600, 8)],
            [False, True],
            [False, True],
        ):
            torch.manual_seed(0)
            hidden_states = torch.empty((num_tokens, 1), dtype=torch.bfloat16)
            logits = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16) * 2.0
            bias = (
                torch.randn(num_experts, dtype=torch.float32) * 0.5
                if with_bias
                else None
            )

            w_ref_all = torch.nn.functional.softplus(logits.float()).sqrt()
            scores_ref = w_ref_all + bias if bias is not None else w_ref_all
            ref_scores, ref_ids = torch.topk(scores_ref, k=topk, dim=-1, sorted=True)
            ref_weights = w_ref_all.gather(1, ref_ids)
            if renormalize:
                ref_weights = ref_weights / ref_weights.sum(dim=-1, keepdim=True)

            out_weights, out_ids = torch.ops.sgl_kernel.topk_sqrtsoftplus_cpu(
                hidden_states=hidden_states,
                gating_output=logits,
                topk=topk,
                renormalize=renormalize,
                correction_bias=bias,
            )
            out_scores = scores_ref.gather(1, out_ids.long())

            torch.testing.assert_close(out_scores, ref_scores, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(out_weights, ref_weights, rtol=1e-4, atol=1e-4)

    def test_topk_sqrtsoftplus_cpu_nan_ranks_first(self):
        topk = 4
        num_experts = 35
        nan_indices = [3, 19, 34]
        for with_bias in [False, True]:
            torch.manual_seed(0)
            hidden_states = torch.empty((2, 1), dtype=torch.bfloat16)
            logits = torch.linspace(
                -2.0, 2.0, num_experts, dtype=torch.bfloat16
            ).repeat(2, 1)
            logits[0, nan_indices] = float("nan")
            bias = (
                torch.linspace(-0.2, 0.2, num_experts, dtype=torch.float32)
                if with_bias
                else None
            )

            w_ref_all = torch.nn.functional.softplus(logits.float()).sqrt()
            scores_ref = w_ref_all + bias if bias is not None else w_ref_all
            _, ref_ids = torch.topk(scores_ref, k=topk, dim=-1, sorted=True)

            out_weights, out_ids = torch.ops.sgl_kernel.topk_sqrtsoftplus_cpu(
                hidden_states=hidden_states,
                gating_output=logits,
                topk=topk,
                renormalize=False,
                correction_bias=bias,
            )

            self.assertEqual(out_ids[0, : len(nan_indices)].tolist(), nan_indices)
            torch.testing.assert_close(
                out_ids[0, len(nan_indices) :],
                ref_ids[0, len(nan_indices) :].to(torch.int32),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                out_ids[1], ref_ids[1].to(torch.int32), rtol=0, atol=0
            )
            self.assertTrue(torch.isnan(out_weights[0, : len(nan_indices)]).all())
            self.assertFalse(torch.isnan(out_weights[0, len(nan_indices) :]).any())
            self.assertFalse(torch.isnan(out_weights[1]).any())

    def test_empty_tokens_all_ops(self):
        """Empty batch (M=0) must return empty [0, topk] outputs across all topk ops."""
        h = torch.empty((0, 64), dtype=torch.bfloat16)
        g = torch.empty((0, 32), dtype=torch.bfloat16)
        w = torch.randn((32, 64), dtype=torch.float32)
        b = torch.randn(32, dtype=torch.float32)
        for weights, ids in [
            torch.ops.sgl_kernel.topk_sigmoid_cpu(h, g, 4, True, b),
            torch.ops.sgl_kernel.topk_softmax_cpu(h, g, 4, True, b),
            torch.ops.sgl_kernel.topk_sqrtsoftplus_cpu(h, g, 4, True, b),
            torch.ops.sgl_kernel.grouped_topk_cpu(h, g, 4, True, 4, 2, 0, None, None),
            torch.ops.sgl_kernel.biased_grouped_topk_cpu(
                h, g, b, 4, True, 4, 2, 0, 2.5, None, 1.0
            ),
            torch.ops.sgl_kernel.fused_moe_router_cpu(30.0, h, w, 4, False, b),
        ]:
            self.assertEqual(tuple(weights.shape), (0, 4))
            self.assertEqual(tuple(ids.shape), (0, 4))
            self.assertEqual(weights.dtype, torch.float32)
            self.assertEqual(ids.dtype, torch.int32)

    def test_arbitrary_experts_workspace_and_strided_rows(self):
        """Cover non-vector-aligned E, E > 512 workspace path, and strided row views."""
        torch.manual_seed(42)
        for M, E, G, tg, topk in [
            (7, 30, 3, 2, 4),
            (16, 600, 12, 3, 8),
            (16, 600, 1, 1, 8),
        ]:
            h = torch.randn((M, 16), dtype=torch.bfloat16)
            # Strided row view (row_stride = E + 7 != E)
            g_buf = torch.randn((M, E + 7), dtype=torch.bfloat16) * 2 * M
            g = g_buf[:, :E]
            b = torch.randn(E, dtype=torch.float32)

            ref_w, ref_ids = native_biased_grouped_topk(
                h.float(), g.float(), b.float(), topk, True, G, tg
            )
            w, ids = torch.ops.sgl_kernel.biased_grouped_topk_cpu(
                h, g, b, topk, True, G, tg, 0, None, None, 1.0
            )
            res = torch.zeros(M, E, dtype=torch.float32).scatter_(1, ids.long(), w)
            ref = torch.zeros(M, E, dtype=torch.float32).scatter_(
                1, ref_ids.long(), ref_w
            )
            torch.testing.assert_close(res, ref, atol=1e-4, rtol=1e-4)

            ref_gw, ref_gids = native_grouped_topk(
                h.float(), g.float(), topk, True, G, tg
            )
            gw, gids = torch.ops.sgl_kernel.grouped_topk_cpu(
                h, g, topk, True, G, tg, 0, None, None
            )
            gres = torch.zeros(M, E, dtype=torch.float32).scatter_(1, gids.long(), gw)
            gref = torch.zeros(M, E, dtype=torch.float32).scatter_(
                1, ref_gids.long(), ref_gw
            )
            torch.testing.assert_close(gres, gref, atol=1e-4, rtol=1e-4)

        # Non-vector-aligned & workspace E for topk_sigmoid / topk_softmax
        for E in [37, 600]:
            M, topk = 12, 8
            h = torch.randn((M, 16), dtype=torch.bfloat16)
            g = torch.randn((M, E + 5), dtype=torch.bfloat16)[:, :E] * 4
            b = torch.randn(E, dtype=torch.float32)

            sw, sids = torch.ops.sgl_kernel.topk_sigmoid_cpu(h, g, topk, True, b)
            s_ref = torch.sigmoid(g.float())
            exp_ids = torch.topk(s_ref + b.unsqueeze(0), k=topk, dim=-1).indices
            exp_w = s_ref.gather(1, sids.long())
            exp_w = exp_w / exp_w.sum(dim=-1, keepdim=True)
            self.assertEqual(
                torch.sort(sids.long(), dim=-1).values.tolist(),
                torch.sort(exp_ids, dim=-1).values.tolist(),
            )
            torch.testing.assert_close(sw, exp_w, atol=1e-4, rtol=1e-4)

            mw, mids = torch.ops.sgl_kernel.topk_softmax_cpu(h, g, topk, True, b)
            m_ref = torch.softmax(g.float(), dim=-1)
            mexp_ids = torch.topk(m_ref + b.unsqueeze(0), k=topk, dim=-1).indices
            mexp_w = m_ref.gather(1, mids.long())
            mexp_w = mexp_w / mexp_w.sum(dim=-1, keepdim=True)
            self.assertEqual(
                torch.sort(mids.long(), dim=-1).values.tolist(),
                torch.sort(mexp_ids, dim=-1).values.tolist(),
            )
            torch.testing.assert_close(mw, mexp_w, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
