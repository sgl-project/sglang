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

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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

    def _make_nvfp4_mega_fixture(self):
        self.deep_gemm.mega_moe_pre_dispatch = MagicMock()
        self.deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: 1),
            num_experts=4,
            num_max_tokens_per_rank=64,
            num_topk=2,
            mma_type="nvfp4xnvfp4",
            x=None,
            x_sf=None,
            x_scales=None,
            topk_idx=None,
            topk_weights=None,
        )
        experts = SimpleNamespace(
            num_experts=4,
            _mega_moe_nvfp4=True,
            _mega_moe_w4a4=False,
            _mega_moe_trtllm_layout=False,
            mega_l1_weights=(None, None),
            mega_l2_weights=(None, None),
            mega_l1_alphas=None,
            mega_l2_alphas=None,
            mega_l2_act_scales=None,
        )
        return buf, experts

    def test_run_mega_routed_experts_combine_epilogue_and_zero_tokens(self):
        buf, experts = self._make_nvfp4_mega_fixture()
        epilogue_mxfp8 = SimpleNamespace(
            y_sf=torch.zeros((1, 1, 32, 4), dtype=torch.int32)
        )
        epilogue_bf16 = SimpleNamespace(y_sf=None)
        with (
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_global_tokens_hint", return_value=None),
        ):
            y = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2), dtype=torch.float32),
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=4,
                buf=buf,
                combine_epilogue=epilogue_mxfp8,
            )
            self.assertEqual((y.shape, y.dtype), ((4, 128), torch.float8_e4m3fn))
            self.assertIs(
                self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs.get(
                    "combine_epilogue"
                ),
                epilogue_mxfp8,
            )

            y_bf16 = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2), dtype=torch.float32),
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=4,
                buf=buf,
                combine_epilogue=epilogue_bf16,
            )
            self.assertEqual((y_bf16.shape, y_bf16.dtype), ((4, 128), torch.bfloat16))

            y_empty = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((0, 128), dtype=torch.bfloat16),
                None,
                None,
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=0,
                buf=buf,
                combine_epilogue=epilogue_mxfp8,
            )
            self.assertEqual((y_empty.shape, y_empty.dtype), ((0, 128), torch.bfloat16))
            self.assertNotIn(
                "combine_epilogue", self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs
            )

    def test_mega_moe_uses_fp8_combine_env_parsing(self):
        for val, expected in (("0", False), ("", False), ("1", True)):
            mega_moe.mega_moe_uses_fp8_combine.cache_clear()
            with patch.dict("os.environ", {"DG_USE_FP8_COMBINE": val}):
                self.assertEqual(mega_moe.mega_moe_uses_fp8_combine(), expected)
        mega_moe.mega_moe_uses_fp8_combine.cache_clear()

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

    def test_ergo_megamoe_relu2_weight_prep(self):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

        P, u8, f8, eq = (
            torch.nn.Parameter,
            torch.uint8,
            torch.float8_e4m3fn,
            self.assertEqual,
        )
        dg = ModuleType("deep_gemm")
        dg.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _s, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.arange(
                    num_groups * mn * max(1, k // 128), dtype=torch.int32
                ).reshape(num_groups, mn, max(1, k // 128))
            )
        )
        t_calls = []
        orig_tx = lambda l1, l2, activation="swiglu", mma_type="fp8xfp4": (
            (l1[0], mega_moe._transpose_mega_moe_sf_for_utccp(l1[1])),
            (l2[0], mega_moe._transpose_mega_moe_sf_for_utccp(l2[1])),
        )
        tx_spy = lambda l1, l2, activation="swiglu", mma_type="fp8xfp4": (
            t_calls.append({"activation": activation, "mma_type": mma_type}),
            orig_tx(l1, l2, activation=activation, mma_type=mma_type),
        )[1]
        dg.transform_weights_for_mega_moe = tx_spy

        def _m(gated):
            m = object.__new__(Mxfp4MoEMethod)
            m.use_marlin = m.use_deep_gemm = False
            m.use_mega_moe = True
            act = "silu" if gated else "relu2"
            m.moe_runner_config = SimpleNamespace(is_gated=gated, activation=act)
            return m

        def _l4(gated=False, w4a4=False, ep=None):
            k2 = 64 if gated else 128
            kw = dict(
                w13_weight=P(torch.zeros((2, 256, 256), dtype=u8), False),
                w13_weight_scale=P(torch.zeros((2, 256, 16), dtype=u8), False),
                w2_weight=P(torch.zeros((2, 512, k2), dtype=u8), False),
                w2_weight_scale=P(torch.zeros((2, 512, k2 // 16), dtype=u8), False),
                _mega_moe_nvfp4=False,
                _mega_moe_w4a4=w4a4,
            )
            return SimpleNamespace(
                **(kw | ({"moe_ep_rank": ep} if ep is not None else {}))
            )

        def _l8(nvfp4=False, ep=None):
            kw = dict(
                moe_runner_config=SimpleNamespace(is_gated=False, activation="relu2"),
                w13_weight=P(torch.zeros((2, 256, 512), dtype=f8), False),
                w13_weight_scale_inv=P(torch.zeros((2, 256, 16), dtype=u8), False),
                w2_weight=P(torch.zeros((2, 512, 256), dtype=f8), False),
                w2_weight_scale_inv=P(torch.zeros((2, 512, 8), dtype=u8), False),
                _mega_moe_nvfp4=nvfp4,
                _mega_moe_w4a4=False,
                register_parameter=lambda n, p: None,
            )
            return SimpleNamespace(
                **(kw | ({"moe_ep_rank": ep} if ep is not None else {}))
            )

        method, layer = _m(False), _l4()
        w13_ptr = layer.w13_weight.data_ptr()
        with patch.dict(sys.modules, {"deep_gemm": dg}):
            method.process_weights_after_loading(layer)
        self.assertTrue(layer._mega_moe_weights_built)
        eq(t_calls[-1], {"mma_type": "fp8xfp4", "activation": "relu2"})
        eq(layer.mega_l1_weights[0].data_ptr(), w13_ptr)
        eq(layer.w13_weight_scale.data_ptr(), layer.mega_l1_weights[1].data_ptr())

        g_kw = []
        dg.transform_weights_for_mega_moe = lambda a, b, **kw: (
            g_kw.append(kw),
            orig_tx(a, b, **kw),
        )[1]
        with patch.dict(sys.modules, {"deep_gemm": dg}):
            _m(True).process_weights_after_loading(_l4(gated=True))
        eq(g_kw, [{"mma_type": "fp8xfp4"}])
        dg.transform_weights_for_mega_moe = tx_spy

        experts = _l8()
        no_int = AssertionError("ReLU2 must not interleave gate/up")
        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe, "_interleave_mega_moe_gate_up", side_effect=no_int),
        ):
            mega_moe.build_mega_moe_experts_weights(experts)
        self.assertTrue(experts._mega_moe_weights_built)
        eq(
            experts.w13_weight_scale_inv.data_ptr(),
            experts.mega_l1_weights[1].data_ptr(),
        )

        with patch.dict(sys.modules, {"deep_gemm": dg}):
            self.assertRaisesRegex(
                ValueError,
                "ep_rank=3",
                method.process_weights_after_loading,
                _l4(w4a4=True, ep=3),
            )
            self.assertRaisesRegex(
                ValueError,
                "ep_rank=3",
                mega_moe.build_mega_moe_experts_weights,
                _l8(nvfp4=True, ep=3),
            )

    def test_forward_ergo_mega_moe_chunking_and_empty_slices(self):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        bf, i32, f32 = torch.bfloat16, torch.int32, torch.float32
        H, E, K, R, cap, rpr = 8, 4, 2, 2, 2, 3
        buf = self._make_ergo_buf(cap, H, K, R)
        hs = torch.arange(1, 5 * H + 1, dtype=bf).reshape(5, H) / 10.0
        gate_raw = torch.linspace(-0.5, 0.7, E * H, dtype=bf).reshape(E, H)
        topk_fn = lambda r, lg, *, num_token_non_padded=None: (
            lambda w, idx: SimpleNamespace(topk_ids=idx, topk_weights=w)
        )(*torch.topk(torch.sigmoid(lg), k=K, dim=-1))
        ref_row = lambda row, ids, w: (
            row.float() * ((ids.float() + 1.0) * w.float()).sum()
        ).to(bf)
        chunks = {r: [] for r in range(R)}
        for r in range(R):
            for cs in range(0, rpr, cap):
                c = min(cap, rpr - cs)
                sl = hs[r * rpr + cs : min(r * rpr + cs + c, 5)]
                if sl.shape[0] > 0:
                    tk = topk_fn(
                        sl, torch.nn.functional.linear(sl.float(), gate_raw.float())
                    )
                    chunks[r].append((sl, tk.topk_ids.to(i32), tk.topk_weights.float()))
                else:
                    chunks[r].append(
                        (
                            sl,
                            torch.empty((0, K), dtype=i32),
                            torch.empty((0, K), dtype=f32),
                        )
                    )

        gate_calls = [0]

        class _Gate:
            def float(self):
                gate_calls[0] += 1
                return gate_raw.float()

        rank_out, cap_by_rank = {}, {}
        for rk in range(R):
            seen, li, staged, cap_list = [], [0], [], []

            def pre(rows, ids, w, _x, _xsf, _ti, _bw, *, quant_group_size):
                seen.append(
                    (
                        rows.shape,
                        ids.shape,
                        ids.dtype,
                        w.shape,
                        w.dtype,
                        quant_group_size,
                    )
                )
                staged.append((rows.clone(), ids.clone(), w.clone()))

            def launch(_m, _b, y):
                idx = li[0]
                li[0] += 1
                ch = y.shape[0] // R
                y.zero_()
                for r in range(R):
                    rr, ri, rw = staged[idx] if r == rk else chunks[r][idx]
                    for c in range(rr.shape[0]):
                        y[r * ch + c].copy_(ref_row(rr[c], ri[c], rw[c]))

            def all_gather(dst, src, group=None):
                for r in range(R):
                    if r == rk:
                        dst[r * rpr : (r + 1) * rpr].copy_(src)
                    else:
                        oth = torch.full((rpr, K), -1, dtype=i32)
                        off = 0
                        for _sr, sids, _sw in chunks[r]:
                            oth[off : off + sids.shape[0]].copy_(sids)
                            off += sids.shape[0]
                        dst[r * rpr : (r + 1) * rpr].copy_(oth)

            tcfg = SimpleNamespace(allow_routed_experts_capture=True)

            def w_topk(rows, logits, *, num_token_non_padded=None):
                self.assertFalse(tcfg.allow_routed_experts_capture)
                return topk_fn(rows, logits, num_token_non_padded=num_token_non_padded)

            w_topk.topk_config, w_topk.layer_id = tcfg, 7
            mod = SimpleNamespace(
                experts=SimpleNamespace(_mega_moe_weights_built=True, top_k=K),
                gate_kernel=_Gate(),
                topk_router=w_topk,
            )
            mod.compute_router_logits = lambda rows, *, gate_weight=None, m=mod: (
                ErgoMoEFeedForward.compute_router_logits(
                    m, rows, gate_weight=gate_weight
                )
            )
            dsv4 = ModuleType("sglang.kernels.ops.moe.dsv4")
            dsv4.mega_moe_pre_dispatch = pre
            grp = SimpleNamespace(size=lambda: R, rank=lambda r=rk: r)
            batch = SimpleNamespace(
                moe_num_token_non_padded=lambda: torch.tensor(3, dtype=i32),
                moe_dp_real_rows=lambda: None,
            )
            capt = SimpleNamespace(
                capture=lambda *, layer_id, topk_indices: cap_list.append(
                    (layer_id, topk_indices.clone())
                )
            )
            with (
                patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4}),
                patch.object(ergo_mega_moe, "_ep_group", return_value=grp),
                patch.object(
                    ergo_mega_moe,
                    "_get_ergo_mega_moe_buffer",
                    return_value=(buf, (0, 0)),
                ),
                patch.object(ergo_mega_moe, "_launch", side_effect=launch),
                patch.object(
                    ergo_mega_moe, "get_global_experts_capturer", return_value=capt
                ),
                patch.object(
                    torch.distributed, "all_gather_into_tensor", side_effect=all_gather
                ),
                forward_context(ForwardContext(None), forward_batch=batch),
            ):
                rank_out[rk] = ergo_mega_moe.forward_ergo_mega_moe(mod, hs)
                empty_o = ergo_mega_moe.forward_ergo_mega_moe(
                    mod, torch.empty((0, H), dtype=bf)
                )
                if rk == 0:
                    self.assertRaisesRegex(
                        ValueError,
                        "bfloat16 activations",
                        ergo_mega_moe.forward_ergo_mega_moe,
                        mod,
                        hs.half(),
                    )
            cap_by_rank[rk] = cap_list
            self.assertEqual(empty_o.shape, (0, H))
            self.assertTrue(tcfg.allow_routed_experts_capture)
            if rk == 1:
                self.assertEqual(
                    seen,
                    [
                        ((2, H), (2, K), i32, (2, K), f32, 32),
                        ((0, H), (0, K), i32, (0, K), f32, 32),
                    ],
                )

        # Rank 0 (2 non-empty chunks) and rank 1 (1 non-empty chunk) each convert gate once.
        self.assertEqual(gate_calls[0], 2)
        exp_tk = topk_fn(hs, torch.nn.functional.linear(hs.float(), gate_raw.float()))
        exp_y = torch.stack(
            [
                ref_row(hs[i], exp_tk.topk_ids[i].to(i32), exp_tk.topk_weights[i])
                for i in range(5)
            ]
        )
        for r in range(R):
            torch.testing.assert_close(rank_out[r], exp_y)
            self.assertEqual((len(cap_by_rank[r]), cap_by_rank[r][0][0]), (1, 7))
            self.assertTrue(torch.equal(cap_by_rank[r][0][1], exp_tk.topk_ids.to(i32)))

    def test_ergo_megamoe_route_into_buffer(self):
        H, K, bf, i32, f32 = 8, 2, torch.bfloat16, torch.int32, torch.float32
        buf = SimpleNamespace(x=None, x_sf=None, topk_idx=None, topk_weights=None)
        r_calls, d_calls = [], []

        def fake_topk(rows, _lg, *, num_token_non_padded=None):
            b = (
                None
                if num_token_non_padded is None
                else int(num_token_non_padded.item())
            )
            r_calls.append((rows.shape[0], b))
            return SimpleNamespace(
                topk_ids=torch.zeros((rows.shape[0], K), dtype=torch.int64),
                topk_weights=torch.ones((rows.shape[0], K), dtype=bf),
            )

        dsv4 = ModuleType("sglang.kernels.ops.moe.dsv4")
        dsv4.mega_moe_pre_dispatch = (
            lambda r, ti, tw, _x, _xs, _bi, _bw, *, quant_group_size: d_calls.append(
                (r.shape, ti.shape, ti.dtype, tw.shape, tw.dtype, quant_group_size)
            )
        )
        mod = SimpleNamespace(
            experts=SimpleNamespace(top_k=K),
            compute_router_logits=lambda r: r.float(),
            topk_router=fake_topk,
        )
        batch = SimpleNamespace(
            moe_num_token_non_padded=lambda: torch.tensor(2000, dtype=i32),
            moe_dp_real_rows=lambda: None,
        )
        rows, empty = torch.zeros((3, H), dtype=bf), torch.empty((0, H), dtype=bf)
        with (
            patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4}),
            forward_context(ForwardContext(None), forward_batch=batch),
        ):
            for t, cs in ((rows, 0), (rows, 1920), (rows, 3840), (empty, 1920)):
                ergo_mega_moe._route_into_buffer(mod, buf, t, chunk_start=cs)
        self.assertEqual(r_calls, [(3, None), (3, 80), (3, 0)])
        self.assertEqual(
            d_calls,
            [((3, H), (3, K), i32, (3, K), f32, 32)] * 3
            + [((0, H), (0, K), i32, (0, K), f32, 32)],
        )

        # Multi-layer forward caches chunk bound once per (forward_batch, chunk_start).
        seen_b, clamps = [], [0]
        orig_clamp = torch.Tensor.clamp
        mod.experts._mega_moe_weights_built = True
        mod.compute_router_logits = lambda r, *, gate_weight=None: r.float()

        def track_topk(r, _lg, *, num_token_non_padded=None):
            if num_token_non_padded is not None:
                seen_b.append(num_token_non_padded)
            return SimpleNamespace(
                topk_ids=torch.zeros((r.shape[0], K), dtype=i32),
                topk_weights=torch.ones((r.shape[0], K), dtype=f32),
            )

        mod.topk_router = track_topk
        buf2 = self._make_ergo_buf(cap=2, H=H, K=K, R=1)
        b1, b2 = torch.tensor(3, dtype=i32), torch.tensor(4, dtype=i32)
        fb = lambda b: SimpleNamespace(
            moe_num_token_non_padded=lambda: b, moe_dp_real_rows=lambda: None
        )
        fb1, fb2 = fb(b1), fb(b2)
        hs4 = torch.ones((4, H), dtype=bf)
        grp1 = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        with (
            patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4}),
            patch.object(ergo_mega_moe, "_ep_group", return_value=grp1),
            patch.object(
                ergo_mega_moe, "_get_ergo_mega_moe_buffer", return_value=(buf2, (0, 0))
            ),
            patch.object(ergo_mega_moe, "_launch"),
            patch.object(
                torch.Tensor,
                "clamp",
                lambda t, *a, **kw: (
                    clamps.__setitem__(0, clamps[0] + 1),
                    orig_clamp(t, *a, **kw),
                )[1],
            ),
        ):
            with forward_context(ForwardContext(None), forward_batch=fb1):
                for _ in range(4):
                    ergo_mega_moe.forward_ergo_mega_moe(mod, hs4, forward_batch=fb1)
            self.assertEqual((clamps[0], len(seen_b), int(seen_b[0].item())), (1, 4, 1))
            self.assertTrue(all(t is seen_b[0] for t in seen_b[1:]))
            with forward_context(ForwardContext(None), forward_batch=fb2):
                ergo_mega_moe.forward_ergo_mega_moe(mod, hs4, forward_batch=fb2)
            self.assertEqual((clamps[0], int(seen_b[-1].item())), (2, 2))
            self.assertIsNot(seen_b[-1], seen_b[0])

            # CUDA graph warm-up 1 -> warm-up 2 -> capture on one forward_batch must
            # never hand a warm-up tensor to the captured graph.
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                model_capture_mode,
            )
            from sglang.srt.runtime_context import get_flags

            slot = torch.tensor(3, dtype=i32)
            fb_cg = fb(slot)
            seen_b.clear()
            clamps[0] = 0
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ):
                for _ in range(2):
                    with forward_context(ForwardContext(None), forward_batch=fb_cg):
                        for _ in range(2):
                            ergo_mega_moe.forward_ergo_mega_moe(
                                mod, hs4, forward_batch=fb_cg
                            )
            warm_t = seen_b[0]
            self.assertEqual((clamps[0], len(seen_b), int(warm_t.item())), (1, 4, 1))
            self.assertTrue(all(t is warm_t for t in seen_b))

            slot.fill_(4)
            seen_b.clear()
            with (
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
                forward_context(ForwardContext(None), forward_batch=fb_cg),
            ):
                for _ in range(2):
                    ergo_mega_moe.forward_ergo_mega_moe(mod, hs4, forward_batch=fb_cg)
            self.assertEqual((clamps[0], len(seen_b)), (3, 2))
            self.assertIsNot(seen_b[0], warm_t)
            self.assertIsNot(seen_b[1], warm_t)
            self.assertIsNot(seen_b[0], seen_b[1])
            self.assertEqual([int(t.item()) for t in seen_b], [2, 2])

            seen_b.clear()
            dp_flags = get_flags().dp
            prev_prefill_cap = dp_flags.capturing_prefill_graph
            dp_flags.capturing_prefill_graph = True
            try:
                with forward_context(ForwardContext(None), forward_batch=fb_cg):
                    ergo_mega_moe.forward_ergo_mega_moe(mod, hs4, forward_batch=fb_cg)
            finally:
                dp_flags.capturing_prefill_graph = prev_prefill_cap
            self.assertEqual((clamps[0], int(seen_b[0].item())), (4, 2))
            self.assertIsNot(seen_b[0], warm_t)

            fb_mode = fb(torch.tensor(3, dtype=i32))
            seen_b.clear()
            clamps[0] = 0
            with model_capture_mode():
                for _ in range(3):
                    with forward_context(ForwardContext(None), forward_batch=fb_mode):
                        ergo_mega_moe.forward_ergo_mega_moe(
                            mod, hs4, forward_batch=fb_mode
                        )
            self.assertEqual((clamps[0], len(seen_b)), (3, 3))
            self.assertFalse(hasattr(fb_mode, "_ergo_mega_moe_chunk_bounds"))
            self.assertEqual(len({id(t) for t in seen_b}), 3)

    @staticmethod
    def _make_ergo_buf(cap, H, K, R, group=None, num_experts=4):
        return SimpleNamespace(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=cap,
            num_topk=K,
            mma_type="fp8xfp4",
            buffer=torch.empty((1,), dtype=torch.uint8),
            x=torch.empty((cap, H), dtype=torch.bfloat16),
            x_sf=torch.empty((cap,), dtype=torch.uint8),
            topk_idx=torch.zeros((cap, K), dtype=torch.int32),
            topk_weights=torch.zeros((cap, K), dtype=torch.float32),
            gathered_y=torch.zeros((R * cap, H), dtype=torch.bfloat16),
        )

    def test_ergo_megamoe_verify_batch_routed_experts_capture_no_overflow(self):
        from contextlib import nullcontext

        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.runtime_context import get_context, get_model
        from sglang.srt.state_capturer import base as cap_base
        from sglang.srt.state_capturer import routed_experts as re_mod

        H, K, R, vw, max_reqs = 8, 2, 8, 8, 128
        n_tok, rpr = max_reqs * vw, (max_reqs * vw) // R
        runner = object.__new__(ModelRunner)
        runner.is_draft_worker = runner.enable_hisparse = runner.is_hybrid_swa = False
        runner.max_total_num_tokens, runner.max_running_requests = 2048, max_reqs
        runner.device, runner.model_context = "cpu", nullcontext
        runner.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4, num_experts_per_tok=K)
        )
        runner.runner_ids = SimpleNamespace(capture_token_capacity=lambda n: n)
        runner.layer_info = SimpleNamespace(start_layer=0, end_layer=4)
        runner.decode_num_tokens_per_req = lambda *, num_draft_tokens=None: vw
        runner.max_decode_logits_rows = lambda: (max_reqs + 8) * vw
        holder = {}
        gcfg = SimpleNamespace(
            decode=SimpleNamespace(backend=Backend.FULL, bs=[8, 128, 136])
        )
        sched = SimpleNamespace(chunked_prefill_size=512, launches_before_result=False)
        par_kw = dict(
            num_dp_ranks=1,
            pp_rank=0,
            pp_size=1,
            attn_tp_rank=0,
            attn_tp_size=R,
            attn_cp_rank=0,
        )
        with (
            get_context().override_server_args(
                model_path="dummy",
                device="cpu",
                tp_size=R,
                enable_return_routed_experts=True,
                speculative_num_draft_tokens=vw,
            ),
            get_exec().graph.override(disable_cuda_graph=False, cuda_graph_config=gcfg),
            get_model().override(shared_experts=SharedExpertsConfig()),
            get_parallel().override(**par_kw),
            patch.object(re_mod, "get_schedule", return_value=sched),
            patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch.object(re_mod, "is_dp_attention_enabled", return_value=False),
            patch.dict(
                cap_base.ALLOC_MEMORY_FUNCS,
                {"cpu": lambda d, dtype, **_: torch.empty(d, dtype=dtype)},
            ),
            patch(
                "sglang.srt.model_executor.model_runner.set_global_experts_capturer",
                side_effect=lambda c: holder.setdefault("cap", c),
            ),
        ):
            runner.init_routed_experts_capturer()
        capturer = holder["cap"]
        self.assertEqual(capturer.device_cache.buffer.shape[0], (max_reqs + 8) * vw)

        i32, f32 = torch.int32, torch.float32
        ar = torch.arange(n_tok, dtype=i32)
        exp_ids = torch.stack([ar, ar + 10000], dim=1)
        hs = ar.to(torch.bfloat16).unsqueeze(1).expand(n_tok, H)
        buf = self._make_ergo_buf(cap=256, H=H, K=K, R=R)

        def fake_topk(rows, _lg, *, num_token_non_padded=None):
            idx = rows[:, 0].to(i32)
            return SimpleNamespace(
                topk_ids=torch.stack([idx, idx + 10000], dim=1),
                topk_weights=torch.ones((rows.shape[0], K), dtype=f32),
            )

        fake_topk.topk_config = SimpleNamespace(allow_routed_experts_capture=True)
        fake_topk.layer_id = 2
        mod = SimpleNamespace(
            experts=SimpleNamespace(_mega_moe_weights_built=True, top_k=K),
            compute_router_logits=lambda r, *, gate_weight=None: r.float(),
            topk_router=fake_topk,
        )
        dsv4 = ModuleType("sglang.kernels.ops.moe.dsv4")
        dsv4.mega_moe_pre_dispatch = MagicMock()
        with (
            patch.dict(sys.modules, {"sglang.kernels.ops.moe.dsv4": dsv4}),
            patch.object(
                ergo_mega_moe,
                "_ep_group",
                return_value=SimpleNamespace(size=lambda: R, rank=lambda: 0),
            ),
            patch.object(
                ergo_mega_moe, "_get_ergo_mega_moe_buffer", return_value=(buf, (0, 0))
            ),
            patch.object(ergo_mega_moe, "_launch"),
            patch.object(
                ergo_mega_moe, "get_global_experts_capturer", return_value=capturer
            ),
            patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch.object(
                torch.distributed,
                "all_gather_into_tensor",
                side_effect=lambda dst, src, group=None: (
                    dst.copy_(exp_ids),
                    dst[:rpr].copy_(src),
                ),
            ),
        ):
            ergo_mega_moe.forward_ergo_mega_moe(mod, hs)
        self.assertTrue(
            torch.equal(capturer.device_cache.buffer[:n_tok, 2, :], exp_ids)
        )

    def test_megamoe_rejects_online_weight_updates(self):
        from sglang.srt.layers.quantization import fp8, mxfp4
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            WeightUpdater,
            _unsupported_derived_weight_cache_error,
        )

        def _make_updater(model):
            noop = lambda *a, **kw: None
            return WeightUpdater(
                tp_rank=0,
                device="cpu",
                gpu_id=0,
                model_config=None,
                custom_weight_loaders={},
                get_model=lambda: model,
                update_model_fields=noop,
                recapture_cuda_graph=noop,
                get_model_runner=noop,
            )

        def _make_mxfp4_layer(use_mega_moe: bool):
            method = object.__new__(mxfp4.Mxfp4MoEMethod)
            for k in (
                "use_marlin",
                "use_aiter_moe",
                "use_flashinfer",
                "use_deepgemm_mxfp4_w4a16_mma",
                "use_deepgemm_mxfp4_w4a16_valu",
                "use_cutlass_w4a8",
            ):
                setattr(method, k, False)
            method.use_deep_gemm, method.use_mega_moe = not use_mega_moe, use_mega_moe
            method._fi_kernel = None
            method.moe_runner_config = SimpleNamespace(
                is_gated=False, activation="relu2"
            )
            layer = torch.nn.Module()
            layer.num_local_experts, layer.hidden_size = 2, 512
            layer.intermediate_size_per_partition = 256
            layer.moe_runner_config = method.moe_runner_config
            method.create_weights(layer, 2, 512, 256, torch.bfloat16)
            return layer

        def _make_mxfp8_layer(a2a_backend: MoeA2ABackend):
            method = object.__new__(fp8.Fp8MoEMethod)
            method.use_marlin = method.is_fp4_expert = False
            method.block_quant = method.use_mxfp8 = True
            method.weight_block_size = [1, 32]
            method.quant_config = SimpleNamespace(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[1, 32],
                activation_scheme="dynamic",
            )
            layer = torch.nn.Module()
            layer.num_local_experts, layer.moe_tp_size = 2, 1
            layer.use_presharded_weights = False
            layer.moe_runner_config = SimpleNamespace(
                is_gated=False, activation="relu2"
            )
            with (
                patch.object(fp8, "get_moe_a2a_backend", return_value=a2a_backend),
                patch.object(
                    fp8,
                    "get_moe_runner_backend",
                    return_value=MoeRunnerBackend.DEEP_GEMM,
                ),
            ):
                method.create_weights(layer, 2, 512, 256, torch.bfloat16)
            return layer

        wc_off = patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        )
        for name, layer in (
            ("mxfp4_megamoe", _make_mxfp4_layer(True)),
            ("mxfp8_megamoe", _make_mxfp8_layer(MoeA2ABackend.MEGAMOE)),
        ):
            with self.subTest(case=name), wc_off:
                model = torch.nn.Sequential(layer)
                layer.w13_weight.data.view(torch.uint8).fill_(7)
                orig = layer.w13_weight.detach().clone()
                upd = _make_updater(model)
                err = _unsupported_derived_weight_cache_error(model)
                self.assertEqual(err, mega_moe.MEGA_MOE_ONLINE_UPDATE_ERROR)
                self.assertNotIn("deepep_v2", err)
                w_item = [("0.w13_weight", torch.ones_like(orig))]
                self.assertEqual(upd.load_rejection("update_weights_from_disk"), err)
                for res in (
                    upd.update_weights_from_disk("dummy", "auto"),
                    upd.load_weights_from_distributed(w_item),
                    upd.update_weights_from_tensor(w_item, load_format="direct"),
                    upd.update_weights_from_ipc(SimpleNamespace(zmq_handles={})),
                ):
                    self.assertEqual(res, (False, err))
                self.assertTrue(
                    torch.equal(
                        layer.w13_weight.view(torch.uint8), orig.view(torch.uint8)
                    )
                )

        for name, layer in (
            ("mxfp4_deepep_v2", _make_mxfp4_layer(False)),
            ("mxfp8_deepep_v2", _make_mxfp8_layer(MoeA2ABackend.DEEPEP_V2)),
        ):
            with self.subTest(case=name), wc_off:
                model = torch.nn.Sequential(layer)
                self.assertIsNone(_unsupported_derived_weight_cache_error(model))
                self.assertIsNone(
                    _make_updater(model).load_rejection("update_weights_from_disk")
                )

        # Dense-only PP stages reject uniformly on MegaMoE; deepep_v2 only if registered.
        from sglang.srt.configs.ergo import ErgoConfig
        from sglang.srt.models import ergo as ergo_mod

        mk_mod = lambda *a, **kw: torch.nn.Module()
        cfg = ErgoConfig(num_hidden_layers=1, num_experts=4, num_dense_blocks=1)
        with (
            patch.object(ergo_mod, "use_ergo_mega_moe", return_value=True),
            patch.object(ergo_mod, "is_dp_attention_enabled", return_value=False),
            patch.object(ergo_mod._vpe, "VocabParallelEmbedding", side_effect=mk_mod),
            patch.object(ergo_mod, "ErgoBlock", side_effect=mk_mod),
        ):
            ergo_dense_stage = ergo_mod.ErgoModel(cfg)
        self.assertEqual(
            _unsupported_derived_weight_cache_error(ergo_dense_stage),
            mega_moe.MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2,
        )
        with (
            patch.object(
                mega_moe, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch.object(
                mega_moe, "_is_mega_moe_localization_enabled", return_value=False
            ),
        ):
            for arch, n_exp, exp in (
                (
                    "DeepseekV3ForCausalLM",
                    256,
                    mega_moe.MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2,
                ),
                ("KimiK3ForCausalLM", 256, mega_moe.MEGA_MOE_ONLINE_UPDATE_ERROR),
                ("LlamaForCausalLM", 0, None),
            ):
                stage = torch.nn.Module()
                stage.config = SimpleNamespace(
                    architectures=[arch], n_routed_experts=n_exp
                )
                mega_moe.allocate_mega_moe_buffers(stage)
                self.assertEqual(_unsupported_derived_weight_cache_error(stage), exp)

    def test_ergo_megamoe_warm_buffer_skips_sm_reconfig(self):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        ergo_mega_moe._SYMM_BUFFERS.clear()
        self.addCleanup(ergo_mega_moe._SYMM_BUFFERS.clear)

        bf, i32, f32 = torch.bfloat16, torch.int32, torch.float32
        H, I, E, K, R, cap = 8, 16, 4, 2, 2, 4
        dg = self.deep_gemm
        dg.get_block_m_for_mega_moe = MagicMock(return_value=64)
        launch_sms = []

        def fake_fp8_fp4_mega_moe(y, *_args, **_kwargs):
            launch_sms.append(dg.num_sms)
            y.fill_(2.5)

        dg.fp8_fp4_mega_moe = MagicMock(side_effect=fake_fp8_fp4_mega_moe)
        dg_mega = ModuleType("deep_gemm.mega")
        alloc_sms = []

        def fake_symm_buffer(group, num_experts, cap_, num_topk, hidden, _inter, **_kw):
            alloc_sms.append(dg.num_sms)
            return self._make_ergo_buf(
                cap_, hidden, num_topk, group.size(), group, num_experts
            )

        dg_mega.SymmBuffer = MagicMock(side_effect=fake_symm_buffer)
        dsv4 = ModuleType("sglang.kernels.ops.moe.dsv4")
        dsv4.mega_moe_pre_dispatch = MagicMock()

        tcfg = SimpleNamespace(allow_routed_experts_capture=True)
        topk_fn = MagicMock(
            side_effect=lambda rows, logits, *, num_token_non_padded=None: (
                SimpleNamespace(
                    topk_ids=torch.zeros((rows.shape[0], K), dtype=i32),
                    topk_weights=torch.ones((rows.shape[0], K), dtype=f32),
                )
            )
        )
        topk_fn.topk_config, topk_fn.layer_id = tcfg, 3
        ex = SimpleNamespace(
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=torch.zeros((2, I, H // 2), dtype=torch.int8),
            mega_l1_weights=(None, None),
            mega_l2_weights=(None, None),
            num_experts=E,
            top_k=K,
            hidden_size=H,
            intermediate_size_per_partition=I,
        )
        mod = SimpleNamespace(
            experts=ex,
            expert_output_norm=SimpleNamespace(scale=torch.ones((E, H), dtype=f32)),
            first_local_expert_id=0,
            end_local_expert_id=2,
            rms_norm_eps=1e-6,
            gate_kernel=torch.ones((E, H), dtype=bf),
            topk_router=topk_fn,
        )
        mod.compute_router_logits = lambda rows, *, gate_weight=None: (
            ErgoMoEFeedForward.compute_router_logits(mod, rows, gate_weight=gate_weight)
        )
        grp, captured = SimpleNamespace(size=lambda: R, rank=lambda: 0), []
        capt = SimpleNamespace(
            capture=lambda *, layer_id, topk_indices: captured.append(
                (layer_id, topk_indices.clone())
            )
        )
        mods = {
            "deep_gemm": dg,
            "deep_gemm.mega": dg_mega,
            "sglang.kernels.ops.moe.dsv4": dsv4,
        }
        with (
            patch.dict(sys.modules, mods),
            patch.object(ergo_mega_moe, "_ep_group", return_value=grp),
            patch.object(ergo_mega_moe, "_ergo_mega_moe_capacity", return_value=cap),
            patch.object(ergo_mega_moe, "_destroy_mega_moe_localizer"),
            patch.object(
                ergo_mega_moe, "get_global_experts_capturer", return_value=capt
            ),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                torch.distributed,
                "all_gather_into_tensor",
                side_effect=lambda dst, _s, group=None: dst.zero_(),
            ),
            patch.object(
                ergo_mega_moe,
                "check_mega_moe_num_experts",
                wraps=ergo_mega_moe.check_mega_moe_num_experts,
            ) as check_spy,
            patch.object(
                ergo_mega_moe,
                "_mega_moe_target_num_sms",
                wraps=ergo_mega_moe._mega_moe_target_num_sms,
            ) as target_spy,
        ):

            def _reset():
                dg.set_num_sms.reset_mock()
                dg.get_num_sms.reset_mock()
                target_spy.reset_mock()
                launch_sms.clear()

            buf1 = ergo_mega_moe.get_ergo_mega_moe_buffer(mod)
            self.assertEqual(
                (alloc_sms, dg.num_sms, check_spy.call_count), ([130], 132, 1)
            )

            _reset()
            check_spy.reset_mock()
            self.assertIs(ergo_mega_moe.get_ergo_mega_moe_buffer(mod), buf1)
            self.assertEqual(
                (dg.set_num_sms.call_count, dg.get_num_sms.call_count), (0, 1)
            )
            self.assertEqual((target_spy.call_count, check_spy.call_count), (1, 0))

            # Warm 1-chunk and 2-chunk forwards compute and configure SM budget once.
            for n_tok, exp_sms in ((4, [130]), (R * (cap + 1), [130, 130])):
                _reset()
                captured.clear()
                out = ergo_mega_moe.forward_ergo_mega_moe(
                    mod, torch.ones((n_tok, H), dtype=bf)
                )
                self.assertEqual(
                    (dg.get_num_sms.call_count, target_spy.call_count), (1, 1)
                )
                self.assertEqual(dg.set_num_sms.call_args_list, [call(130), call(132)])
                self.assertEqual((launch_sms, dg.num_sms), (exp_sms, 132))
                torch.testing.assert_close(out, torch.full((n_tok, H), 2.5, dtype=bf))
                self.assertEqual(
                    (len(captured), captured[0][0], captured[0][1].shape),
                    (1, 3, (n_tok, K)),
                )

            # Lower outer SM cap selects its own buffer; second hit stays 0-reconfig.
            dg.num_sms = 120
            _reset()
            buf_low = ergo_mega_moe.get_ergo_mega_moe_buffer(mod)
            self.assertIsNot(buf_low, buf1)
            self.assertEqual((alloc_sms[-1], dg.set_num_sms.call_count), (120, 0))
            self.assertEqual((dg.get_num_sms.call_count, target_spy.call_count), (1, 1))
            self.assertIs(ergo_mega_moe.get_ergo_mega_moe_buffer(mod), buf_low)
            self.assertEqual(dg.set_num_sms.call_count, 0)


if __name__ == "__main__":
    unittest.main()
