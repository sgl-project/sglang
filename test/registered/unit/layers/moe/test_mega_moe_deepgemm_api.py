"""Unit tests for the DeepGEMM MegaMoE interface."""

import re
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer_module
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import draft_model_build_scope
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.cuda_graph_buffer_registry import build_prefill_registry
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.ergo import ErgoForCausalLM, ErgoMoEFeedForward
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDeepGemmMegaMoeApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        self.deep_gemm = ModuleType("deep_gemm")
        self.deep_gemm.num_sms = 132
        self.deep_gemm.get_num_sms = MagicMock(
            side_effect=lambda: self.deep_gemm.num_sms
        )
        self.deep_gemm.set_num_sms = MagicMock(
            side_effect=lambda num_sms: setattr(self.deep_gemm, "num_sms", num_sms)
        )
        self.deep_gemm.destroy_localizer = MagicMock()
        max_num_sms = patch.object(mega_moe, "_mega_moe_max_num_sms", return_value=130)
        self.max_num_sms = max_num_sms.start()
        self.addCleanup(max_num_sms.stop)

    def tearDown(self):
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        super().tearDown()

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    def test_v41_megamoe_selects_image_bias_on_local_rows(self):
        """Image rows must retain their router bias after attention-TP sharding.

        Equal logits make the two biases select disjoint experts. A numerical
        expert boundary exposes accidentally routing image rows as text, and
        padded rows must contribute nothing.
        """
        config = get_context().override_server_args(
            model_path="dummy",
            enable_waterfill=False,
            ep_dispatch_algorithm=None,
            enable_eplb=False,
        )
        config.install()
        self.addCleanup(config.restore)
        for fused_shared in (0, 1):
            for scale_in_topk in (False, True):
                with self.subTest(
                    fused_shared=fused_shared, scale_in_topk=scale_in_topk
                ):
                    moe = self._v41_moe(fused_shared, scale_in_topk)
                    ids = torch.tensor([7, 99, 99])
                    hidden = torch.ones((3, 4))
                    batch = SimpleNamespace(
                        moe_num_token_non_padded=lambda: torch.tensor(
                            2, dtype=torch.int32
                        ),
                        moe_dp_real_rows=lambda: None,
                    )

                    def run_experts(_experts, x, topk_ids, weights, **kwargs):
                        # Routed experts multiply x by their physical ID + 1;
                        # the rank-1 shared slot (ID 5) is an identity expert.
                        factors = (topk_ids + 1).float()
                        factors[topk_ids == 5] = 1.0
                        self.assertTrue((topk_ids[2] == -1).all())
                        return x * (
                            (factors * weights).sum(-1, keepdim=True)
                            * kwargs["routed_scaling_factor"]
                        )

                    with (
                        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                        get_parallel().override(
                            tp_size=2,
                            tp_rank=1,
                            attn_tp_size=2,
                            attn_tp_rank=1,
                            moe_ep_size=2,
                            moe_ep_rank=1,
                            moe_tp_size=1,
                            moe_tp_rank=0,
                        ),
                        forward_context(ForwardContext(None), forward_batch=batch),
                        patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                        patch.object(mega_moe, "_mega_moe_buffer"),
                        # The fused padded-row fill requires Triton/GPU.
                        patch(
                            "sglang.srt.multimodal.dsv41.vl_routing.is_cuda",
                            return_value=False,
                        ),
                        patch.object(topk_module, "_is_cuda", False),
                        patch.object(
                            topk_module, "_can_fuse_padded_region", return_value=False
                        ),
                    ):
                        out = mega_moe._run_mega_routed(
                            moe, hidden, batch, ids, num_tokens=3
                        )
                        text_out = mega_moe._run_mega_routed(
                            moe, hidden, batch, None, num_tokens=3
                        )
                    # Text selects logical 0/1; image selects logical 2/3. With
                    # a shared slot, rank-1 routed IDs shift by one (2/3 -> 3/4).
                    expected = torch.tensor(
                        [3.0 + fused_shared, 7.0 + 3.0 * fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(out, expected)
                    text_expected = torch.tensor(
                        [3.0 + fused_shared, 3.0 + fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(text_out, text_expected)

    def test_v41_megamoe_empty_rank_still_participates(self):
        """An idle DP rank must reach A2A combine without running its router."""
        moe = self._v41_moe(0, False)
        hidden = torch.empty((0, 4))

        def run_experts(_experts, x, ids, weights, **kwargs):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            # The collective boundary owns the result even on an idle rank.
            return x.new_empty((0, kwargs["hidden_size"]))

        with (
            patch.object(mega_moe, "run_mega_routed_experts", run_experts),
            patch.object(mega_moe, "_mega_moe_buffer"),
        ):
            out = mega_moe._run_mega_routed(
                moe, hidden, None, torch.empty(0, dtype=torch.long), num_tokens=0
            )
        self.assertEqual(out.shape, (0, 4))
        moe.gate.assert_not_called()

    @staticmethod
    def _mega_gate_reference(x, weight, top_k, **kwargs):
        unmasked = x if kwargs["mask"] is None else x[kwargs["mask"]]
        if not torch.isfinite(unmasked).all():
            raise ValueError("MegaGate rejects nonfinite scores on unmasked rows")
        scores = torch.log1p(torch.exp(x.float() @ weight.float().T)).sqrt()
        if kwargs["unmapped_topk_idx"] is not None:
            ids = kwargs["unmapped_topk_idx"]
        else:
            bias = kwargs["bias"]
            if kwargs["image_bias"] is not None:
                bias = torch.where(
                    kwargs["image_token_mask"][:, None], kwargs["image_bias"], bias
                )
            ids = (scores + bias).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * kwargs["routed_scaling_factor"]
        if kwargs["to_physical_map"] is not None:
            physical_map, count = kwargs["to_physical_map"], kwargs["logical_count"]
            assert physical_map.dtype == count.dtype == torch.int32
            token = torch.arange(ids.shape[0])[:, None]
            replica = (kwargs["ep_rank"] + token * 23333) % count[ids]
            ids = physical_map[ids, replica]
        if kwargs["mask"] is not None:
            weights = weights.masked_fill(~kwargs["mask"][:, None], 0)
            ids = ids.masked_fill(~kwargs["mask"][:, None], -1)
        kwargs["out"][0].copy_(ids)
        kwargs["out"][1].copy_(weights)

    def _mega_gate_moe(self, scale_in_topk=False, hash_routing=False):
        moe = self._v41_moe(0, scale_in_topk)
        moe.config.model_type = "deepseek_v41"
        moe.config.hidden_size = 256
        moe.gate.weight = torch.zeros((8, 256), dtype=torch.bfloat16)
        moe.gate.e_score_correction_bias = torch.tensor(
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        moe.gate.e_score_correction_bias_vl = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        )
        moe.topk.topk_config.sqrtsoftplus_log1p = True
        moe.topk.enable_waterfill = False
        moe.mega_gate_supported = True
        if hash_routing:
            moe.is_hash = True
            moe.gate.e_score_correction_bias = None
            moe.topk = SimpleNamespace(
                enable_waterfill=False,
                topk=2,
                num_shared_topk_slots=0,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=scale_in_topk,
                score_func="sqrtsoftplus",
                tid2eid=torch.tensor([[6, 7]] * 100, dtype=torch.int32),
            )
        return moe

    @contextmanager
    def _mega_gate_env(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.bf16_mega_gate = self._mega_gate_reference
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    model_path="dummy", enable_deterministic_inference=False
                )
            )
            stack.enter_context(get_parallel().override(moe_ep_rank=0))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            yield

    def test_mega_gate_routes_vision_hash_and_padding(self):
        for is_hash in (False, True):
            for scale_in_topk in (False, True):
                for in_buffer in (False, True):
                    with self.subTest(
                        is_hash=is_hash,
                        scale_in_topk=scale_in_topk,
                        in_buffer=in_buffer,
                    ):
                        moe = self._mega_gate_moe(scale_in_topk, is_hash)
                        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
                        hidden[3:] = float("nan")
                        input_ids = torch.tensor([7, 99, 7, 1000])
                        buf = SimpleNamespace(
                            topk_idx=torch.full((8, 2), 5, dtype=torch.int64),
                            topk_weights=torch.full((8, 2), 9.0),
                        )
                        with (
                            self._mega_gate_env(),
                            patch.object(
                                moe.topk,
                                "routing_inputs",
                                return_value=(torch.tensor([3]), None),
                                create=True,
                            ),
                        ):
                            routing = mega_gate_runtime.run_mega_gate(
                                moe, hidden, input_ids, buf if in_buffer else None
                            )
                        self.assertEqual(routing.in_buffer, in_buffer)
                        if in_buffer:
                            ids, weights = buf.topk_idx[:4], buf.topk_weights[:4]
                            self.assertEqual(routing.routed_scaling_factor, 1.0)
                            self.assertTrue((buf.topk_idx[4:] == 5).all())
                            scale = 2.0
                        else:
                            ids, weights = routing.topk_ids, routing.topk_weights
                            self.assertEqual(
                                routing.routed_scaling_factor,
                                1.0 if scale_in_topk else 2.0,
                            )
                            scale = 2.0 if scale_in_topk else 1.0
                        image = [6, 7] if is_hash else [7, 6]
                        text = [6, 7] if is_hash else [0, 1]
                        torch.testing.assert_close(
                            ids,
                            torch.tensor([text, image, text, [-1, -1]]),
                        )
                        torch.testing.assert_close(
                            weights,
                            torch.tensor([[0.5 * scale] * 2] * 3 + [[0.0, 0.0]]),
                        )

    def test_mega_gate_row_masks_rebuilt_inside_graph_capture(self):
        # The decoder replay tail captures after eager warm-ups in the same forward.
        bound = torch.tensor([3], dtype=torch.int32)
        forward_batch = SimpleNamespace()

        def masks(capturing):
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capturing
            ):
                return mega_gate_runtime._gate_row_masks(
                    None, 4, bound, None, "cpu", forward_batch
                )[0]

        with (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
            mega_gate_runtime.mega_gate_forward_scope(forward_batch),
        ):
            eager = masks(False)
            self.assertIs(masks(False), eager)
            captured = masks(True)
            self.assertIsNot(captured, eager)
            self.assertIs(masks(True), captured)
        torch.testing.assert_close(captured, torch.tensor([True, True, True, False]))

    def test_mega_gate_maps_eplb_in_kernel_and_records_from_buffer(self):
        moe = self._mega_gate_moe()
        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
        hidden[2:] = float("nan")
        dispatch_info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [9, 8, 7, 6, 5, 4, 3, 2]
            ),
            partial_logical_to_all_physical_map=None,
            partial_logical_to_all_physical_map_num_valid=None,
            num_physical_experts=10,
        )
        recorded = []
        recorder = SimpleNamespace(
            on_select_experts=lambda **kw: recorded.append(kw["topk_ids"].clone())
        )
        buf = SimpleNamespace(
            topk_idx=torch.zeros((8, 2), dtype=torch.int64),
            topk_weights=torch.zeros((8, 2)),
        )
        with (
            self._mega_gate_env(),
            patch.object(
                mega_gate_runtime,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(torch.tensor([2]), dispatch_info),
            ),
        ):
            routing = mega_gate_runtime.run_mega_gate(
                moe, hidden, torch.tensor([7, 99, 1000, 1000]), buf
            )
        self.assertTrue(routing.in_buffer)
        torch.testing.assert_close(
            buf.topk_idx[:4],
            torch.tensor([[9, 8], [2, 3], [-1, -1], [-1, -1]]),
        )
        self.assertTrue((buf.topk_weights[2:4] == 0).all())
        self.assertEqual(len(recorded), 1)
        torch.testing.assert_close(recorded[0], buf.topk_idx[:4])
        for algorithm in ("lp", "fake"):
            with patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(None, SimpleNamespace(ep_dispatch_algorithm=algorithm)),
            ):
                self.assertIsNone(
                    mega_gate_runtime.run_mega_gate(moe, hidden, None, buf)
                )

    @staticmethod
    def _v41_moe(fused_shared, scale_in_topk):
        with (
            get_context().override_server_args(),
            get_model().override(
                shared_experts=SharedExpertsConfig(
                    num_fused_shared_experts=fused_shared
                )
            ),
        ):
            return SimpleNamespace(
                config=SimpleNamespace(
                    hidden_size=4,
                    num_experts_per_tok=2,
                    moe_intermediate_size=8,
                    image_token_id=99,
                ),
                experts=SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=scale_in_topk,
                    moe_runner_config=SimpleNamespace(swiglu_limit=None),
                ),
                gate=MagicMock(
                    return_value=torch.zeros((3, 4)),
                    e_score_correction_bias=torch.tensor([4.0, 3.0, 0.0, 0.0]),
                    e_score_correction_bias_vl=torch.tensor([0.0, 0.0, 3.0, 4.0]),
                ),
                topk=TopK(
                    top_k=2,
                    layer_id=0,
                    scoring_func="sqrtsoftplus",
                    renormalize=True,
                    routed_scaling_factor=2.0,
                    apply_routed_scaling_factor_on_output=scale_in_topk,
                ),
                is_hash=False,
                num_fused_shared_experts=fused_shared,
                layer_id=0,
                routed_scaling_factor=2.0,
                routed_scaling_factor_fused_in_topk=scale_in_topk,
                mega_shared_l1_weights=None,
                mega_shared_l2_weights=None,
            )

    def test_mxf4_l1_uses_packed_gate_up_interleave(self):
        source = torch.arange(32).reshape(1, 32)
        expected = torch.tensor(
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                1,
                3,
                5,
                7,
                9,
                11,
                13,
                15,
                17,
                19,
                21,
                23,
                25,
                27,
                29,
                31,
            ]
        ).reshape(1, 32)

        actual = mega_moe._interleave_mega_moe_gate_up(source, gran=16)

        torch.testing.assert_close(actual, expected)

    def test_draft_layers_keep_their_own_w4a4_choice(self):
        """Draft MegaMoE layers must not follow the target's MMA type once built.

        The draft forward runs outside draft_model_build_scope, so a layer that
        re-read the global flag would pair draft weights with the wrong kernel.
        """
        for target_flag, draft_flag, expected_target, expected_draft in (
            (True, False, "mxf4xmxf4", "fp8xfp4"),
            (True, None, "mxf4xmxf4", "mxf4xmxf4"),
            (False, True, "fp8xfp4", "mxf4xmxf4"),
            (False, None, "fp8xfp4", "fp8xfp4"),
        ):
            with self.subTest(
                enable_w4a4_mxfp4_megamoe=target_flag,
                speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
            ):
                with get_context().override_server_args(
                    model_path="dummy",
                    enable_w4a4_mxfp4_megamoe=target_flag,
                    speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
                ):
                    target = self._build_fused_moe()
                    with draft_model_build_scope():
                        draft = self._build_fused_moe()

                    self.assertEqual(
                        get_exec().moe.enable_w4a4_mxfp4_megamoe, target_flag
                    )
                    self.assertEqual(
                        mega_moe._mega_moe_mma_type(target), expected_target
                    )
                    self.assertEqual(mega_moe._mega_moe_mma_type(draft), expected_draft)

    def test_draft_build_scope_restores_w4a4_on_exception(self):
        """A failed draft build must not leave the target on the draft's MMA type."""
        with get_context().override_server_args(
            model_path="dummy",
            enable_w4a4_mxfp4_megamoe=False,
            speculative_enable_w4a4_mxfp4_megamoe=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with draft_model_build_scope():
                    self.assertTrue(get_exec().moe.enable_w4a4_mxfp4_megamoe)
                    raise RuntimeError("draft build failed")

            self.assertFalse(get_exec().moe.enable_w4a4_mxfp4_megamoe)
            target = self._build_fused_moe()
            self.assertEqual(mega_moe._mega_moe_mma_type(target), "fp8xfp4")

    def _build_fused_moe(self):
        method = UnquantizedFusedMoEMethod()
        with (
            patch.object(method, "create_weights"),
            patch.object(method, "create_moe_runner"),
            patch.object(
                fused_moe_layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(),
            ),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            experts = fused_moe_layer_module.FusedMoE(
                num_experts=2,
                hidden_size=4,
                intermediate_size=8,
                layer_id=0,
                quant_method=method,
            )

        experts.w13_weight = torch.nn.Parameter(
            torch.zeros(0, dtype=torch.uint8), requires_grad=False
        )
        return experts

    def test_nongated_mxfp4_weight_prep_avoids_deepgemm_interleave(self):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.arange(
                    num_groups * mn * max(1, k // 128), dtype=torch.int32
                ).reshape(num_groups, mn, max(1, k // 128))
            )
        )
        deep_gemm.transform_weights_for_mega_moe = MagicMock(
            side_effect=AssertionError("non-gated MXFP4 must not call stock interleave")
        )
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = True
        method.moe_runner_config = SimpleNamespace(is_gated=False, activation="relu2")
        w13 = torch.zeros((2, 128, 256), dtype=torch.int8)
        w2 = torch.zeros((2, 512, 64), dtype=torch.int8)
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 128, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 512, 4), dtype=torch.uint8), requires_grad=False
            ),
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
        ):
            method.process_weights_after_loading(layer)

        deep_gemm.transform_weights_for_mega_moe.assert_not_called()
        self.assertEqual(layer.mega_l1_weights[0].data_ptr(), w13.data_ptr())
        self.assertEqual(layer.mega_l2_weights[0].data_ptr(), w2.data_ptr())
        self.assertNotEqual(
            layer.mega_l1_weights[1].data_ptr(), layer.w13_weight_scale.data_ptr()
        )
        torch.testing.assert_close(
            layer.mega_l1_weights[1],
            mega_moe._transpose_mega_moe_sf_for_utccp(layer.w13_weight_scale.data),
        )

    def test_ergo_megamoe_jit_ring_and_config_heuristics(self):
        from sglang.kernels.ops.communication.ergo_megamoe import (
            LCM_CANDIDATE_BLOCK_M,
            SM100_SMEM_CAPACITY,
            compute_ergo_megamoe_ring_sizes,
            select_ergo_megamoe_config,
        )

        for num_ranks in (4, 8):
            ring_toks, sf_ring_toks = compute_ergo_megamoe_ring_sizes(
                num_ranks=num_ranks,
                num_experts=256,
                num_max_tokens_per_rank=2048,
                num_topk=8,
                hidden=8192,
                intermediate_hidden=4096,
                num_sms=152,
            )
            self.assertEqual(ring_toks % LCM_CANDIDATE_BLOCK_M, 0)
            self.assertGreaterEqual(sf_ring_toks, ring_toks)
            seen_block_ms = set()
            for global_tokens in (8, 256, 2048, 8192, 16384):
                cfg = select_ergo_megamoe_config(
                    num_ranks=num_ranks,
                    num_experts=256,
                    num_max_tokens_per_rank=3840,
                    num_tokens=min(3840, max(1, global_tokens // num_ranks)),
                    num_topk=8,
                    hidden=8192,
                    intermediate_hidden=4096,
                    num_ring_tokens=ring_toks,
                    num_sf_ring_tokens=sf_ring_toks,
                    global_num_tokens=min(global_tokens, 3840 * num_ranks),
                )
                seen_block_ms.add(cfg.block_m)
                self.assertEqual(ring_toks % cfg.block_m, 0)
                self.assertGreaterEqual(cfg.num_stages, 2)
                self.assertLessEqual(cfg.smem_size, SM100_SMEM_CAPACITY)
                self.assertEqual(cfg.num_combine_chunks, 4)
            self.assertTrue({16, 64}.issubset(seen_block_ms))

    def test_ergo_megamoe_full_pool_single_pull_requires_matching_pull_width(self):
        from sglang.kernels.ops.communication.ergo_megamoe import (
            compute_ergo_megamoe_ring_sizes,
            select_ergo_megamoe_config,
        )

        # Wider hidden rows halve num_bytes_per_pull to 8192 and must use chunked dispatch.
        for hidden, expect_single_pull in ((16384, False), (8192, True)):
            with self.subTest(hidden=hidden):
                ring_toks, sf_ring_toks = compute_ergo_megamoe_ring_sizes(
                    num_ranks=8,
                    num_experts=256,
                    num_max_tokens_per_rank=6144,
                    num_topk=8,
                    hidden=hidden,
                    intermediate_hidden=4096,
                    num_sms=152,
                )
                cfg = select_ergo_megamoe_config(
                    num_ranks=8,
                    num_experts=256,
                    num_max_tokens_per_rank=7680,
                    num_tokens=1,
                    num_topk=8,
                    hidden=hidden,
                    intermediate_hidden=4096,
                    num_ring_tokens=ring_toks,
                    num_sf_ring_tokens=sf_ring_toks,
                    global_num_tokens=8,
                )
                self.assertEqual(cfg.num_bytes_per_pull, 8192)
                self.assertEqual(cfg.uses_full_pool_single_pull, expect_single_pull)
                self.assertEqual(hidden % cfg.num_bytes_per_pull, 0)

    def test_nongated_mxfp8_skips_localization_for_prefill_fallback(self):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.arange(
                    num_groups * mn * max(1, k // 128), dtype=torch.int32
                ).reshape(num_groups, mn, max(1, k // 128))
            )
        )
        deep_gemm.localize = MagicMock(
            side_effect=lambda t: (
                t.reshape(t.shape[0], 2, t.shape[1] // 2, t.shape[2])
                .transpose(0, 1)
                .contiguous()
            )
        )
        w13 = torch.zeros((2, 256, 512), dtype=torch.float8_e4m3fn)
        w2 = torch.zeros((2, 512, 256), dtype=torch.float8_e4m3fn)
        experts = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w13_weight_scale_inv=torch.nn.Parameter(
                torch.ones((2, 256, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(
                torch.ones((2, 512, 8), dtype=torch.uint8), requires_grad=False
            ),
            moe_runner_config=SimpleNamespace(is_gated=False),
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            _mega_moe_weights_built=False,
            register_parameter=MagicMock(),
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE.override(True),
        ):
            mega_moe.build_mega_moe_experts_weights(experts)

        deep_gemm.localize.assert_not_called()
        self.assertEqual(tuple(experts.w13_weight.shape), (2, 256, 512))
        self.assertEqual(tuple(experts.w2_weight.shape), (2, 512, 256))
        self.assertEqual(tuple(experts.mega_l1_weights[0].shape), (2, 256, 512))
        self.assertEqual(tuple(experts.mega_l2_weights[0].shape), (2, 512, 256))
        self.assertFalse(getattr(experts, "_mega_moe_weights_localized", False))

        # Unexpected 4D weights reaching oversized-prefill fallback fail loudly with rank/shape.
        moe = object.__new__(ErgoMoEFeedForward)
        moe.attn_tp_size = 4
        moe.experts = SimpleNamespace(
            _mega_moe_weights_built=False,
            w13_weight=torch.zeros((2, 2, 128, 512), dtype=torch.float8_e4m3fn),
            w2_weight=torch.zeros((2, 2, 256, 256), dtype=torch.float8_e4m3fn),
        )
        with (
            get_parallel().override(moe_ep_size=4, moe_ep_rank=3),
            patch("sglang.srt.models.ergo.is_dp_attention_enabled", return_value=False),
            self.assertRaisesRegex(ValueError, r"ep_rank=3.*\(2, 2, 128, 512\)"),
        ):
            moe._forward_megamoe_or_fallback(
                torch.zeros((16, 512), dtype=torch.bfloat16),
                torch.zeros((16, 512), dtype=torch.bfloat16),
                SimpleNamespace(global_num_token_non_padded=None),
                combine_shared=False,
            )

    def test_ergo_megamoe_fp8_combine_chunk_selection_and_validation(self):
        from sglang.kernels.ops.communication.ergo_megamoe import (
            compute_ergo_megamoe_ring_sizes,
            select_ergo_megamoe_config,
        )

        for hidden, expected_chunks in ((2560, 1), (5120, 2), (8192, 4)):
            with self.subTest(hidden=hidden):
                ring_toks, sf_ring_toks = compute_ergo_megamoe_ring_sizes(
                    num_ranks=4,
                    num_experts=64,
                    num_max_tokens_per_rank=2048,
                    num_topk=8,
                    hidden=hidden,
                    intermediate_hidden=4096,
                    num_sms=152,
                )
                cfg = select_ergo_megamoe_config(
                    num_ranks=4,
                    num_experts=64,
                    num_max_tokens_per_rank=3840,
                    num_tokens=1,
                    num_topk=8,
                    hidden=hidden,
                    intermediate_hidden=4096,
                    num_ring_tokens=ring_toks,
                    num_sf_ring_tokens=sf_ring_toks,
                    use_fp8_combine=True,
                    rank=2,
                )
                self.assertEqual(cfg.num_combine_chunks, expected_chunks)
                self.assertEqual((hidden // cfg.num_combine_chunks) % 512, 0)

        # H=7680 cannot form 512-aligned FP8 combine chunks in 1, 2, or 4 chunks within SMEM.
        ring_toks, sf_ring_toks = compute_ergo_megamoe_ring_sizes(
            num_ranks=4,
            num_experts=64,
            num_max_tokens_per_rank=2048,
            num_topk=8,
            hidden=7680,
            intermediate_hidden=4096,
            num_sms=152,
        )
        with self.assertRaisesRegex(
            ValueError, r"\[rank=5\].*hidden=7680.*use_fp8_combine=True"
        ):
            select_ergo_megamoe_config(
                num_ranks=4,
                num_experts=64,
                num_max_tokens_per_rank=3840,
                num_tokens=1,
                num_topk=8,
                hidden=7680,
                intermediate_hidden=4096,
                num_ring_tokens=ring_toks,
                num_sf_ring_tokens=sf_ring_toks,
                use_fp8_combine=True,
                rank=5,
            )

    def test_ergo_megamoe_symm_buffer_destroy_and_platform_teardown(self):
        from sglang.kernels.ops.communication.ergo_megamoe import (
            LCM_CANDIDATE_BLOCK_M,
            ErgoMegaMoELayoutInfo,
        )
        from sglang.srt.models import ergo_megamoe
        from sglang.srt.platforms.cuda import CudaSRTPlatform
        from sglang.srt.runtime_context import get_resources

        hidden = 512
        inter = 256
        max_toks = LCM_CANDIDATE_BLOCK_M
        topk = 2
        ring_toks = LCM_CANDIDATE_BLOCK_M
        sf_ring_toks = LCM_CANDIDATE_BLOCK_M

        off = 0
        offsets = []
        for size in (
            max_toks * hidden,
            max_toks * (hidden // 128) * 4,
            max_toks * topk * 8,
            max_toks * topk * 4,
            ring_toks * hidden,
            sf_ring_toks * (hidden // 128) * 4,
            ring_toks * inter,
            sf_ring_toks * (inter // 128) * 4,
            max_toks * 4,
        ):
            offsets.append(off)
            off += ((size + 127) // 128) * 128
        layout = ErgoMegaMoELayoutInfo(off, ring_toks, sf_ring_toks, *offsets)

        group = SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=MagicMock())
        orig_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_empty(*args, **kwargs)

        with (
            patch.object(
                ergo_megamoe, "compute_ergo_megamoe_layout", return_value=layout
            ),
            patch.object(torch, "empty", side_effect=cpu_empty),
            patch.object(torch.cuda, "synchronize"),
        ):
            buf = ergo_megamoe.ErgoMegaMoESymmBuffer(
                group,
                num_experts=4,
                num_max_tokens_per_rank=max_toks,
                num_topk=topk,
                hidden=hidden,
                intermediate_hidden=inter,
                num_sms=152,
                gather_output=True,
            )

        self.assertIsInstance(buf.handle, ergo_megamoe._SingleRankSymmHandle)
        base_storage_ptr = buf.buffer.untyped_storage().data_ptr()
        view_names = (
            "x",
            "x_sf",
            "topk_idx",
            "topk_weights",
            "l1_acts",
            "l1_acts_sf",
            "l2_acts",
            "l2_acts_sf",
            "x_scales",
            "gathered_y",
        )
        for name in view_names:
            self.assertEqual(
                getattr(buf, name).untyped_storage().data_ptr(), base_storage_ptr, name
            )

        cache = ergo_megamoe._ergo_megamoe_buffer_cache()
        cache[("test",)] = buf
        with patch.object(torch.cuda, "is_available", return_value=False):
            CudaSRTPlatform().on_destroy_model_parallel()

        self.assertNotIn(ergo_megamoe._ERGO_MEGAMOE_BUFFER_KEY, get_resources().buffers)
        self.assertIsNone(buf.buffer)
        self.assertIsNone(buf.handle)
        self.assertIsNone(buf.group)
        self.assertIsNone(buf.buffer_ptrs_cpu)
        for name in view_names:
            self.assertIsNone(getattr(buf, name), name)
        remaining_tensors = [
            k for k, v in vars(buf).items() if isinstance(v, torch.Tensor)
        ]
        self.assertEqual(remaining_tensors, [])

    def test_ergo_megamoe_kernel_spec_and_rank_diagnostics(self):
        import sglang.kernels as K
        from sglang.kernels import KernelBackend, PlatformInfo
        from sglang.kernels.ops.communication import ergo_megamoe as ergo_comm

        spec = K.select_kernel(
            "communication.ergo_fp8_fp4_relu2_mega_moe", backend=KernelBackend.JIT
        )
        self.assertEqual(
            spec.target,
            "sglang.kernels.ops.communication.ergo_megamoe:fp8_fp4_relu2_mega_moe",
        )
        self.assertTrue(
            K.capabilities_satisfied(
                spec.capabilities,
                PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=3),
            )
        )
        self.assertFalse(
            K.capabilities_satisfied(
                spec.capabilities,
                PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0),
            )
        )
        self.assertFalse(
            K.capabilities_satisfied(spec.capabilities, PlatformInfo(device_type="cpu"))
        )

        fake_dg = ModuleType("deep_gemm")
        fake_dg.__file__ = "/nonexistent/deep_gemm/__init__.py"
        with (
            patch.dict(sys.modules, {"deep_gemm": fake_dg}),
            self.assertRaisesRegex(RuntimeError, r"\[rank=7\]"),
        ):
            ergo_comm._deep_gemm_include_dir(rank=7)

    def test_ergo_megamoe_router_uses_bf16_gate_kernel(self):
        from sglang.srt.models import ergo as ergo_module
        from sglang.srt.models import ergo_megamoe
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        torch.manual_seed(0)
        num_tokens, hidden_size, num_experts, top_k = 4, 16, 8, 2
        moe = object.__new__(ErgoMoEFeedForward)
        torch.nn.Module.__init__(moe)
        moe.gate_kernel = torch.nn.Parameter(
            torch.randn(num_experts, hidden_size, dtype=torch.bfloat16)
        )
        moe.experts = SimpleNamespace(
            top_k=top_k, mega_l1_weights=object(), mega_l2_weights=object()
        )
        moe.expert_output_norm = SimpleNamespace(
            scale=torch.ones(num_experts, hidden_size)
        )
        moe.rms_norm_eps = 1e-5
        moe.topk_router = MagicMock(
            return_value=SimpleNamespace(
                topk_ids=torch.zeros((num_tokens, top_k), dtype=torch.int64),
                topk_weights=torch.full((num_tokens, top_k), 0.5, dtype=torch.bfloat16),
            )
        )
        buf = SimpleNamespace(
            x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
        )
        fake_dg = ModuleType("deep_gemm")
        fake_dg.get_num_sms = lambda: 152
        fake_dg.get_pdl = lambda: False

        hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
        with (
            patch.dict(sys.modules, {"deep_gemm": fake_dg}),
            patch.object(
                ergo_module, "linear_bf16_fp32", wraps=ergo_module.linear_bf16_fp32
            ) as linear_spy,
            patch.object(ergo_megamoe, "ergo_megamoe_buffer", return_value=buf),
            patch.object(
                ergo_megamoe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            patch.object(ergo_megamoe, "mega_moe_pre_dispatch") as pre_dispatch,
            patch.object(ergo_megamoe, "fp8_fp4_relu2_mega_moe"),
        ):
            out = ergo_megamoe.forward_ergo_megamoe(
                moe, hidden_states, global_num_tokens=num_tokens
            )
            empty_out = ergo_megamoe.forward_ergo_megamoe(
                moe,
                torch.empty((0, hidden_size), dtype=torch.bfloat16),
                global_num_tokens=0,
            )

        self.assertEqual(out.shape, (num_tokens, hidden_size))
        self.assertEqual(empty_out.shape, (0, hidden_size))
        linear_spy.assert_called_once_with(hidden_states, moe.gate_kernel)
        moe.topk_router.assert_called_once()
        router_logits = moe.topk_router.call_args.args[1]
        self.assertEqual(router_logits.dtype, torch.float32)
        expected_logits = torch.mm(hidden_states.float(), moe.gate_kernel.float().t())
        torch.testing.assert_close(router_logits, expected_logits, rtol=0, atol=0)
        empty_ids, empty_weights = pre_dispatch.call_args_list[1].args[1:3]
        self.assertEqual(empty_ids.shape, (0, top_k))
        self.assertEqual(empty_ids.dtype, torch.int32)
        self.assertEqual(empty_weights.shape, (0, top_k))
        self.assertEqual(empty_weights.dtype, torch.float32)

    def _get_test_buffer(self, group):
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            return mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="fp8xfp4",
            )


def _make_ergo_moe(
    *,
    ready: bool = True,
    use_megamoe: bool = True,
    attn_tp_size: int = 4,
    attn_tp_rank: int = 0,
) -> ErgoMoEFeedForward:
    moe = object.__new__(ErgoMoEFeedForward)
    moe.attn_tp_size = attn_tp_size
    moe.attn_tp_rank = attn_tp_rank
    moe.use_megamoe = use_megamoe
    moe.experts = SimpleNamespace(
        _mega_moe_weights_built=ready,
        w13_weight=torch.zeros((2, 128, 256), dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros((2, 256, 128), dtype=torch.float8_e4m3fn),
    )
    return moe


def _make_ergo_runner(feed_forwards) -> ModelRunner:
    model = object.__new__(ErgoForCausalLM)
    model.__dict__["model"] = SimpleNamespace(
        layers=[SimpleNamespace(feed_forward=ffn) for ffn in feed_forwards]
    )
    runner = object.__new__(ModelRunner)
    runner.model = model
    return runner


def _make_ergo_extend_batch(
    *,
    num_real: int,
    num_padded: int,
    num_token_non_padded: torch.Tensor,
    attn_tp_sequence_sharded: bool,
    global_num_token_non_padded: Optional[torch.Tensor] = None,
) -> ForwardBatch:
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(num_padded, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=torch.tensor([num_real], dtype=torch.int32),
        out_cache_loc=torch.zeros(num_padded, dtype=torch.int64),
        seq_lens_sum=num_real,
        global_num_token_non_padded=global_num_token_non_padded,
        global_num_token_non_padded_cpu=num_real,
        num_token_non_padded=num_token_non_padded,
        attn_tp_sequence_sharded=attn_tp_sequence_sharded,
    )


def _make_ergo_native_topk() -> TopK:
    return TopK(
        top_k=1,
        layer_id=0,
        is_draft=True,
        scoring_func="sigmoid",
        correction_bias=torch.zeros(4, dtype=torch.float32),
        output_format=TopKOutputFormat.STANDARD,
    )


def _assert_topk_mask(topk_output, expected_valid: int) -> None:
    assert (topk_output.topk_ids[:expected_valid] >= 0).all()
    assert (topk_output.topk_weights[:expected_valid] > 0).all()
    assert (topk_output.topk_ids[expected_valid:] < 0).all()
    valid_rows = int(
        ((topk_output.topk_ids >= 0) & (topk_output.topk_weights > 0)).any(-1).sum()
    )
    assert valid_rows == expected_valid


def _wire_ergo_fallback_with_native_topk(moe: ErgoMoEFeedForward) -> list:
    topk = _make_ergo_native_topk()
    captured = []
    moe.gate_kernel = torch.zeros((4, 8), dtype=torch.float32)

    def _run_native_topk(hidden_states, router_logits, *, num_token_non_padded=None):
        out = topk.forward_native(
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
        )
        captured.append(out)
        return out

    moe.topk_router = _run_native_topk
    moe.experts.dispatcher = SimpleNamespace(
        dispatch=lambda hidden_states, topk_output: SimpleNamespace(
            topk_output=topk_output
        ),
        combine=lambda combine_input: combine_input,
    )
    moe.experts.run_moe_core = lambda dispatch_output: torch.zeros(
        (dispatch_output.topk_output.topk_ids.shape[0], 8), dtype=torch.bfloat16
    )
    moe._finalize_routes = lambda _d, routes, _t: routes
    moe._reduce_allreduce_ep = lambda shared, routed, *, combine_shared: (
        shared,
        routed,
    )
    return captured


@contextmanager
def _ergo_megamoe_tp4_env(*, rank: int = 0, cap: int = 2048):
    with (
        get_context().override_server_args(model_path="dummy", enable_waterfill=False),
        get_parallel().override(
            tp_size=4,
            attn_tp_size=4,
            attn_tp_rank=rank,
            moe_ep_size=4,
            moe_ep_rank=rank,
            attn_dp_size=1,
        ),
        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
        patch.object(mega_moe, "_device_sm", 100),
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap),
    ):
        yield


def test_ergo_megamoe_attn_tp_sequence_sharded_delegation():
    dense = SimpleNamespace()
    ready_runner = _make_ergo_runner(
        [dense, _make_ergo_moe(ready=True), _make_ergo_moe(ready=True)]
    )
    unready_runner = _make_ergo_runner(
        [_make_ergo_moe(ready=False), _make_ergo_moe(ready=False)]
    )
    non_megamoe_runner = _make_ergo_runner(
        [_make_ergo_moe(ready=True, use_megamoe=False)]
    )
    dense_only_runner = _make_ergo_runner([dense])
    empty_layers_runner = _make_ergo_runner([])
    non_ergo_runner = object.__new__(ModelRunner)
    non_ergo_runner.model = SimpleNamespace()
    uninitialized_runner = object.__new__(ModelRunner)

    with _ergo_megamoe_tp4_env(cap=2048):
        assert ready_runner.attn_tp_sequence_sharded(0)
        assert ready_runner.attn_tp_sequence_sharded(8192)
        assert not ready_runner.attn_tp_sequence_sharded(8448)

        assert not unready_runner.attn_tp_sequence_sharded(8192)
        assert non_megamoe_runner.attn_tp_sequence_sharded(8448)
        assert dense_only_runner.attn_tp_sequence_sharded(8448)
        assert empty_layers_runner.attn_tp_sequence_sharded(8448)
        assert non_ergo_runner.attn_tp_sequence_sharded(8448)
        assert uninitialized_runner.attn_tp_sequence_sharded(8448)

        with get_parallel().override(
            tp_size=8, attn_tp_size=4, moe_ep_size=8, attn_dp_size=2
        ):
            assert ready_runner.attn_tp_sequence_sharded(8448)

        with patch(
            "sglang.srt.model_executor.model_runner.require_gathered_buffer",
            return_value=False,
        ):
            assert not ready_runner.attn_tp_sequence_sharded(8192)


@pytest.mark.parametrize(
    ("readiness", "expected_ready", "expected_unready"),
    [
        pytest.param([True, False], [1], [2], id="ready_then_unready"),
        pytest.param([False, True], [2], [1], id="unready_then_ready"),
    ],
)
def test_ergo_megamoe_rejects_heterogeneous_layer_readiness(
    readiness, expected_ready, expected_unready
):
    dense = SimpleNamespace()
    runner = _make_ergo_runner(
        [dense, *(_make_ergo_moe(ready=flag) for flag in readiness)]
    )
    pattern = (
        rf"attn_tp_rank=2.*moe_ep_rank=2.*"
        rf"ready_layers={re.escape(str(expected_ready))}.*"
        rf"unready_layers={re.escape(str(expected_unready))}"
    )
    with (
        _ergo_megamoe_tp4_env(rank=2, cap=2048),
        pytest.raises(ValueError, match=pattern),
    ):
        runner.attn_tp_sequence_sharded(16)


@pytest.mark.parametrize(
    ("num_real", "num_padded", "expected_sharded", "expected_per_rank"),
    [
        pytest.param(
            8100, 8448, False, (8100, 8100, 8100, 8100), id="padding_crosses_cap"
        ),
        pytest.param(8100, 8192, True, (2048, 2048, 2048, 1956), id="within_cap"),
        pytest.param(8193, 8448, False, (8193, 8193, 8193, 8193), id="oversized_input"),
        pytest.param(0, 8448, False, (0, 0, 0, 0), id="empty_padded"),
    ],
)
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_ergo_megamoe_prefill_registry_bucket_and_native_topk_mask(
    num_real, num_padded, expected_sharded, expected_per_rank, rank
):
    runner = _make_ergo_runner([_make_ergo_moe(ready=True, attn_tp_rank=rank)])

    with _ergo_megamoe_tp4_env(rank=rank, cap=2048):
        topk = _make_ergo_native_topk()
        reg = build_prefill_registry(
            device=torch.device("cpu"),
            max_bs=2,
            max_num_token=9000,
            hidden_size=8,
            embed_dtype=torch.bfloat16,
            cache_loc_dtype=torch.int32,
            enable_mamba_track=False,
            enable_num_token_non_padded=True,
            require_gathered_buffer=True,
            enable_prefill_cp=False,
            attn_tp_sharded_fn=runner.attn_tp_sequence_sharded,
            share_pool=False,
        )
        reg.fill_from(
            SimpleNamespace(global_num_token_non_padded_cpu=num_real),
            raw_bs=1,
            padded_bs=1,
            raw_num_tokens=num_real,
            padded_num_tokens=num_padded,
        )
        sharded = runner.attn_tp_sequence_sharded(num_padded)
        slot = reg.get_slot("num_token_non_padded").buffer
        expected_valid = expected_per_rank[rank]

        assert sharded is expected_sharded
        assert int(slot.item()) == expected_valid

        fb = _make_ergo_extend_batch(
            num_real=num_real,
            num_padded=num_padded,
            num_token_non_padded=slot,
            attn_tp_sequence_sharded=sharded,
        )
        num_rows = num_padded // 4 if sharded else num_padded
        with forward_context(ForwardContext(attn_backend=None), forward_batch=fb):
            out = topk.forward_native(
                torch.ones((num_rows, 8), dtype=torch.bfloat16),
                torch.ones((num_rows, 4), dtype=torch.float32),
            )
        _assert_topk_mask(out, expected_valid)


def test_ergo_megamoe_eager_fallback_overrides_sharded_bound_with_native_topk():
    moe = _make_ergo_moe(ready=True)
    hidden = torch.ones((16, 8), dtype=torch.bfloat16)
    shared = torch.zeros((16, 8), dtype=torch.bfloat16)

    fb_eager = _make_ergo_extend_batch(
        num_real=13,
        num_padded=16,
        num_token_non_padded=torch.tensor([4], dtype=torch.int32),
        attn_tp_sequence_sharded=True,
        global_num_token_non_padded=torch.tensor([13], dtype=torch.int32),
    )

    with (
        _ergo_megamoe_tp4_env(rank=0, cap=2),
        patch("sglang.srt.models.ergo.is_dp_attention_enabled", return_value=False),
        patch("sglang.srt.models.ergo.is_in_breakable_cuda_graph", return_value=False),
        forward_context(ForwardContext(attn_backend=None), forward_batch=fb_eager),
    ):
        captured = _wire_ergo_fallback_with_native_topk(moe)
        moe._forward_megamoe_or_fallback(hidden, shared, fb_eager, combine_shared=False)

    assert len(captured) == 1
    _assert_topk_mask(captured[0], expected_valid=13)


def test_ergo_megamoe_static_graph_batch_fallback_resolves_slot_with_native_topk():
    moe = _make_ergo_moe(ready=True)
    runner = _make_ergo_runner([moe])
    hidden = torch.ones((16, 8), dtype=torch.bfloat16)
    shared = torch.zeros((16, 8), dtype=torch.bfloat16)

    with (
        _ergo_megamoe_tp4_env(rank=0, cap=2),
        patch("sglang.srt.models.ergo.is_dp_attention_enabled", return_value=False),
        patch("sglang.srt.models.ergo.is_in_breakable_cuda_graph", return_value=False),
    ):
        captured = _wire_ergo_fallback_with_native_topk(moe)
        reg = build_prefill_registry(
            device=torch.device("cpu"),
            max_bs=2,
            max_num_token=32,
            hidden_size=8,
            embed_dtype=torch.bfloat16,
            cache_loc_dtype=torch.int32,
            enable_mamba_track=False,
            enable_num_token_non_padded=True,
            require_gathered_buffer=True,
            enable_prefill_cp=False,
            attn_tp_sharded_fn=runner.attn_tp_sequence_sharded,
            share_pool=False,
        )
        reg.fill_from(
            SimpleNamespace(global_num_token_non_padded_cpu=13),
            raw_bs=1,
            padded_bs=1,
            raw_num_tokens=13,
            padded_num_tokens=16,
        )
        slot = reg.get_slot("num_token_non_padded").buffer
        sharded = runner.attn_tp_sequence_sharded(16)
        assert not sharded
        assert int(slot.item()) == 13

        fb_static = _make_ergo_extend_batch(
            num_real=13,
            num_padded=16,
            num_token_non_padded=slot,
            attn_tp_sequence_sharded=sharded,
            global_num_token_non_padded=None,
        )
        assert fb_static.global_num_token_non_padded is None
        with forward_context(
            ForwardContext(attn_backend=None), forward_batch=fb_static
        ):
            moe._forward_megamoe_or_fallback(
                hidden, shared, fb_static, combine_shared=False
            )

    assert len(captured) == 1
    _assert_topk_mask(captured[0], expected_valid=13)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
