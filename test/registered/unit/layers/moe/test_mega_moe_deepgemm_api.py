"""Unit tests for the DeepGEMM MegaMoE interface."""

import sys
import unittest
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, ergo_mega_moe
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer_module
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    is_w4a4_mxfp4_megamoe_enabled,
)
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _draft_build():
    """Build as the speculative draft: select the draft role's MoE choices."""
    from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
    from sglang.srt.runtime_context import get_model

    return get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))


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
        self._max_num_sms_patcher = patch.object(
            mega_moe, "_mega_moe_max_num_sms", return_value=130
        )
        self.max_num_sms = self._max_num_sms_patcher.start()
        self.addCleanup(self._max_num_sms_patcher.stop)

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

    def test_minimax_m3_reserves_shared_sms_on_idle_ranks_in_decode_graphs(self):
        """Every EP rank must pass the same SM budget to the collective MegaMoE
        kernel, an idle rank included; breakable prefill graphs reserve none."""
        from sglang.srt.models import minimax_m3

        moe = SimpleNamespace(
            alt_stream=object(),
            shared_experts=object(),
            experts=SimpleNamespace(_minimax_activation="silu"),
            config=SimpleNamespace(
                hidden_size=4,
                intermediate_size=8,
                num_experts_per_tok=2,
                swiglu_limit=None,
            ),
            trtllm_decode_with_mega_moe=False,
            _add_shared=lambda output, shared, fork_shared: output,
        )
        for capture, breakable, reserved in (
            (True, False, minimax_m3._SHARED_OVERLAP_RESERVED_SMS),
            (True, True, 0),
            (False, False, 0),
        ):
            run_experts = MagicMock(return_value=torch.empty((0, 4)))
            with (
                patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True),
                patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                patch.object(minimax_m3, "get_is_capture_mode", return_value=capture),
                patch.object(
                    minimax_m3, "is_in_breakable_cuda_graph", return_value=breakable
                ),
            ):
                minimax_m3.MiniMaxM3MoE.forward_mega_moe(
                    moe, torch.empty((0, 4)), SimpleNamespace()
                )
            self.assertEqual(
                run_experts.call_args.kwargs["min_reserved_num_sms"], reserved
            )

    def test_configure_num_sms_honors_min_reserved_num_sms(self):
        deep_gemm = self.deep_gemm
        deep_gemm.set_num_sms(148)
        self._max_num_sms_patcher.stop()
        mega_moe._mega_moe_max_num_sms.cache_clear()
        try:
            with (
                patch.object(mega_moe, "_device_sm", 103),
                patch.object(
                    mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS,
                    "get",
                    return_value=2,
                ),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
            ):
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                    deep_gemm, min_reserved_num_sms=16
                ):
                    self.assertEqual(deep_gemm.get_num_sms(), 132)
                self.assertEqual(deep_gemm.get_num_sms(), 148)
                # Caller-lowered cap is never raised above current_num_sms.
                deep_gemm.set_num_sms(120)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                    deep_gemm, min_reserved_num_sms=16
                ):
                    self.assertEqual(deep_gemm.get_num_sms(), 120)
                self.assertEqual(deep_gemm.get_num_sms(), 120)
        finally:
            mega_moe._mega_moe_max_num_sms.cache_clear()
            self._max_num_sms_patcher.start()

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

        The draft forward runs outside the draft build, so a layer that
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
                    with _draft_build():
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
                with _draft_build():
                    self.assertTrue(is_w4a4_mxfp4_megamoe_enabled())
                    raise RuntimeError("draft build failed")

            self.assertFalse(is_w4a4_mxfp4_megamoe_enabled())
            # The operator's value is never rewritten.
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

    @staticmethod
    def _mock_deep_gemm_relu2(
        *, include_relu2: bool = True, expose_activations: bool = True
    ):
        dg = ModuleType("deep_gemm")
        dg.__version__ = "0.2.9"
        mega_mod = ModuleType("deep_gemm.mega")
        if expose_activations:
            acts = ["swiglu", "swigluoai", "situ", "powlu_3p5"]
            if include_relu2:
                acts.append("relu2")
            mega_mod._MEGA_MOE_ACTIVATIONS = frozenset(acts)

        class _SymmBuffer:
            def __init__(
                self, *args, activation="swiglu", gather_output=False, **kwargs
            ):
                pass

        def _fp8_fp4_mega_moe(
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            *,
            recipe=None,
            activation=None,
            fast_math=None,
            post_expert_norm=False,
            post_expert_norm_weight=None,
            post_expert_norm_eps=1e-6,
            broadcast_y=False,
        ):
            pass

        def _transform_weights(l1, l2, activation="swiglu", mma_type="fp8xfp4"):
            if activation == "relu2" and not include_relu2:
                raise AssertionError("Unsupported activation `relu2`")
            return (
                (l1[0], mega_moe._transpose_mega_moe_sf_for_utccp(l1[1])),
                (l2[0], mega_moe._transpose_mega_moe_sf_for_utccp(l2[1])),
            )

        mega_mod.SymmBuffer = _SymmBuffer
        dg.mega = mega_mod
        dg.SymmBuffer = _SymmBuffer
        dg.fp8_fp4_mega_moe = _fp8_fp4_mega_moe
        dg.transform_weights_for_mega_moe = _transform_weights
        dg.get_block_m_for_mega_moe = lambda **kwargs: 64
        return dg, mega_mod

    def test_ergo_megamoe_capability_guard(self):
        dg_ok, mega_ok = self._mock_deep_gemm_relu2(include_relu2=True)
        with patch.dict(sys.modules, {"deep_gemm": dg_ok, "deep_gemm.mega": mega_ok}):
            ergo_mega_moe.check_deepgemm_relu2_megamoe_support()

        dg_probe_ok, mega_probe_ok = self._mock_deep_gemm_relu2(
            include_relu2=True, expose_activations=False
        )
        with patch.dict(
            sys.modules, {"deep_gemm": dg_probe_ok, "deep_gemm.mega": mega_probe_ok}
        ):
            ergo_mega_moe.check_deepgemm_relu2_megamoe_support()

        for label, include_relu2, expose_activations in (
            ("stock_0_2_9", False, True),
            ("fallback_probe_reject", False, False),
        ):
            with self.subTest(case=label):
                dg_old, mega_old = self._mock_deep_gemm_relu2(
                    include_relu2=include_relu2, expose_activations=expose_activations
                )
                with (
                    patch.dict(
                        sys.modules, {"deep_gemm": dg_old, "deep_gemm.mega": mega_old}
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        "activation='relu2'.*post_expert_norm_weight.*deepep_v2",
                    ),
                ):
                    ergo_mega_moe.check_deepgemm_relu2_megamoe_support()

        with (
            patch.dict(sys.modules, {"deep_gemm": None, "deep_gemm.mega": None}),
            self.assertRaisesRegex(RuntimeError, "not installed.*deepep_v2"),
        ):
            ergo_mega_moe.check_deepgemm_relu2_megamoe_support()

    def test_ergo_megamoe_relu2_weight_prep(self):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

        dg, mega_mod = self._mock_deep_gemm_relu2(include_relu2=True)
        dg.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.arange(
                    num_groups * mn * max(1, k // 128), dtype=torch.int32
                ).reshape(num_groups, mn, max(1, k // 128))
            )
        )
        transform_calls = []
        orig_transform = dg.transform_weights_for_mega_moe

        def transform_spy(l1, l2, activation="swiglu", mma_type="fp8xfp4"):
            transform_calls.append({"activation": activation, "mma_type": mma_type})
            return orig_transform(l1, l2, activation=activation, mma_type=mma_type)

        dg.transform_weights_for_mega_moe = transform_spy

        # Non-gated ReLU2 MXFP4 passes activation='relu2' and full L1 intermediate.
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = True
        method.moe_runner_config = SimpleNamespace(is_gated=False, activation="relu2")
        w13 = torch.zeros((2, 256, 256), dtype=torch.uint8)
        w2 = torch.zeros((2, 512, 128), dtype=torch.uint8)
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 256, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 512, 8), dtype=torch.uint8), requires_grad=False
            ),
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
        )
        with patch.dict(sys.modules, {"deep_gemm": dg, "deep_gemm.mega": mega_mod}):
            method.process_weights_after_loading(layer)
        self.assertTrue(layer._mega_moe_weights_built)
        self.assertEqual(
            transform_calls[-1],
            {"mma_type": "fp8xfp4", "activation": "relu2"},
        )
        self.assertEqual(layer.mega_l1_weights[0].data_ptr(), w13.data_ptr())
        self.assertEqual(
            layer.w13_weight_scale.data_ptr(), layer.mega_l1_weights[1].data_ptr()
        )

        # Gated MXFP4 keeps the stock call signature without an activation kwarg.
        gated_kwargs = []

        def gated_spy(l1, l2, **kwargs):
            gated_kwargs.append(kwargs)
            return orig_transform(l1, l2, **kwargs)

        dg.transform_weights_for_mega_moe = gated_spy
        gated_method = object.__new__(Mxfp4MoEMethod)
        gated_method.use_marlin = False
        gated_method.use_deep_gemm = False
        gated_method.use_mega_moe = True
        gated_method.moe_runner_config = SimpleNamespace(
            is_gated=True, activation="silu"
        )
        gated_layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((2, 256, 256), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 256, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((2, 512, 64), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((2, 512, 4), dtype=torch.uint8), requires_grad=False
            ),
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
        )
        with patch.dict(sys.modules, {"deep_gemm": dg, "deep_gemm.mega": mega_mod}):
            gated_method.process_weights_after_loading(gated_layer)
        self.assertEqual(gated_kwargs, [{"mma_type": "fp8xfp4"}])
        dg.transform_weights_for_mega_moe = transform_spy

        # Non-gated ReLU2 MXFP8 skips gate/up interleave and retains UTCCP scales only.
        experts = SimpleNamespace(
            moe_runner_config=SimpleNamespace(is_gated=False, activation="relu2"),
            w13_weight=torch.nn.Parameter(
                torch.zeros((2, 256, 512), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            w13_weight_scale_inv=torch.nn.Parameter(
                torch.zeros((2, 256, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((2, 512, 256), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            w2_weight_scale_inv=torch.nn.Parameter(
                torch.zeros((2, 512, 8), dtype=torch.uint8), requires_grad=False
            ),
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            register_parameter=lambda name, param: None,
        )
        with (
            patch.dict(sys.modules, {"deep_gemm": dg, "deep_gemm.mega": mega_mod}),
            patch.object(
                mega_moe,
                "_interleave_mega_moe_gate_up",
                side_effect=AssertionError("ReLU2 must not interleave gate/up"),
            ),
        ):
            mega_moe.build_mega_moe_experts_weights(experts)
        self.assertTrue(experts._mega_moe_weights_built)
        self.assertEqual(
            experts.w13_weight_scale_inv.data_ptr(),
            experts.mega_l1_weights[1].data_ptr(),
        )

    def test_forward_ergo_mega_moe_chunking_and_empty_slices(self):
        hidden, top_k = 8, 2
        num_ranks = 2
        capacity = 2
        buf = SimpleNamespace(
            num_max_tokens_per_rank=capacity,
            gathered_y=torch.zeros(
                (num_ranks * capacity, hidden), dtype=torch.bfloat16
            ),
            x=None,
            x_sf=None,
            topk_idx=None,
            topk_weights=None,
        )
        seen_slices = []
        launch_idx = 0

        def fake_pre_dispatch(
            rows,
            topk_ids,
            topk_weights,
            _x,
            _x_sf,
            _topk_idx,
            _buf_w,
            *,
            quant_group_size,
        ):
            seen_slices.append(
                (
                    rows.shape,
                    topk_ids.shape,
                    topk_ids.dtype,
                    topk_weights.shape,
                    topk_weights.dtype,
                    quant_group_size,
                )
            )

        def fake_launch(_module, _buf, y):
            nonlocal launch_idx
            chunk = y.shape[0] // num_ranks
            chunk_start = launch_idx * capacity
            launch_idx += 1
            for r in range(num_ranks):
                for c in range(chunk):
                    y[r * chunk + c].fill_(float(r * 3 + chunk_start + c))

        dsv4_mod = ModuleType("sglang.kernels.ops.moe.dsv4")
        dsv4_mod.mega_moe_pre_dispatch = fake_pre_dispatch
        group = SimpleNamespace(size=lambda: num_ranks, rank=lambda: 1)
        module = SimpleNamespace(
            experts=SimpleNamespace(_mega_moe_weights_built=True, top_k=top_k),
            compute_router_logits=lambda rows: rows.float(),
            topk_router=lambda rows, _logits, *, num_token_non_padded=None: (
                SimpleNamespace(
                    topk_ids=torch.zeros((rows.shape[0], top_k), dtype=torch.int64),
                    topk_weights=torch.ones(
                        (rows.shape[0], top_k), dtype=torch.bfloat16
                    ),
                )
            ),
        )
        batch = SimpleNamespace(
            moe_num_token_non_padded=lambda: torch.tensor(3, dtype=torch.int32),
            moe_dp_real_rows=lambda: None,
        )
        hidden_states = torch.arange(5 * hidden, dtype=torch.bfloat16).reshape(
            5, hidden
        )
        with (
            patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4_mod}),
            patch.object(ergo_mega_moe, "_ep_group", return_value=group),
            patch.object(ergo_mega_moe, "get_ergo_mega_moe_buffer", return_value=buf),
            patch.object(ergo_mega_moe, "_launch", side_effect=fake_launch),
            forward_context(ForwardContext(None), forward_batch=batch),
        ):
            out = ergo_mega_moe.forward_ergo_mega_moe(module, hidden_states)
            empty_out = ergo_mega_moe.forward_ergo_mega_moe(
                module, torch.empty((0, hidden), dtype=torch.bfloat16)
            )

        self.assertEqual(out.shape, (5, hidden))
        self.assertEqual(empty_out.shape, (0, hidden))
        self.assertEqual(
            seen_slices,
            [
                ((2, hidden), (2, top_k), torch.int32, (2, top_k), torch.float32, 32),
                ((0, hidden), (0, top_k), torch.int32, (0, top_k), torch.float32, 32),
            ],
        )
        expected = torch.arange(5, dtype=torch.bfloat16)[:, None].expand(5, hidden)
        torch.testing.assert_close(out, expected)

    def test_ergo_megamoe_route_into_buffer(self):
        hidden, top_k = 8, 2
        buf = SimpleNamespace(x=None, x_sf=None, topk_idx=None, topk_weights=None)
        router_calls = []
        dispatch_calls = []

        def fake_topk(rows, _logits, *, num_token_non_padded=None):
            router_calls.append(
                (
                    rows.shape[0],
                    None
                    if num_token_non_padded is None
                    else int(num_token_non_padded.item()),
                )
            )
            return SimpleNamespace(
                topk_ids=torch.zeros((rows.shape[0], top_k), dtype=torch.int64),
                topk_weights=torch.ones((rows.shape[0], top_k), dtype=torch.bfloat16),
            )

        def fake_pre_dispatch(
            rows,
            topk_ids,
            topk_weights,
            _x,
            _x_sf,
            _topk_idx,
            _buf_w,
            *,
            quant_group_size,
        ):
            dispatch_calls.append(
                (
                    rows.shape,
                    topk_ids.shape,
                    topk_ids.dtype,
                    topk_weights.shape,
                    topk_weights.dtype,
                    quant_group_size,
                )
            )

        dsv4_mod = ModuleType("sglang.kernels.ops.moe.dsv4")
        dsv4_mod.mega_moe_pre_dispatch = fake_pre_dispatch
        module = SimpleNamespace(
            experts=SimpleNamespace(top_k=top_k),
            compute_router_logits=lambda rows: rows.float(),
            topk_router=fake_topk,
        )
        batch = SimpleNamespace(
            moe_num_token_non_padded=lambda: torch.tensor(2000, dtype=torch.int32),
            moe_dp_real_rows=lambda: None,
        )
        rows = torch.zeros((3, hidden), dtype=torch.bfloat16)
        empty = torch.empty((0, hidden), dtype=torch.bfloat16)

        with (
            patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4_mod}),
            forward_context(ForwardContext(None), forward_batch=batch),
        ):
            ergo_mega_moe._route_into_buffer(module, buf, rows, chunk_start=0)
            ergo_mega_moe._route_into_buffer(module, buf, rows, chunk_start=1920)
            ergo_mega_moe._route_into_buffer(module, buf, rows, chunk_start=3840)
            ergo_mega_moe._route_into_buffer(module, buf, empty, chunk_start=1920)

        self.assertEqual(router_calls, [(3, None), (3, 80), (3, 0)])
        self.assertEqual(
            dispatch_calls,
            [
                ((3, hidden), (3, top_k), torch.int32, (3, top_k), torch.float32, 32),
                ((3, hidden), (3, top_k), torch.int32, (3, top_k), torch.float32, 32),
                ((3, hidden), (3, top_k), torch.int32, (3, top_k), torch.float32, 32),
                ((0, hidden), (0, top_k), torch.int32, (0, top_k), torch.float32, 32),
            ],
        )


if __name__ == "__main__":
    unittest.main()
