"""DeepGEMM dispatch and device-specific MegaMoE contracts on CUDA."""

import sys
import unittest
from contextlib import ExitStack, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import mega_moe
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.fp8_mega_moe import (
    use_mega_moe_backend,
)
from sglang.test.kernels.mega_moe import MegaMoEDispatchFixture

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


class TestMegaMoEDispatch(MegaMoEDispatchFixture):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Exercise the typed non-Hopper API independently of the CUDA runner's SM.
        stack.enter_context(patch.object(mega_moe, "_device_sm", 100))
        stack.enter_context(
            patch.object(mega_moe, "is_sm100_supported", return_value=False)
        )
        self.original_max_num_sms = mega_moe._mega_moe_max_num_sms
        self.max_num_sms = stack.enter_context(
            patch.object(mega_moe, "_mega_moe_max_num_sms", return_value=130)
        )

    def test_buffer_collection_avoids_stream_switch(self):
        with self._buffer_collection() as (events, log, get_stream, forward):
            self.assertIn("1,", log.call_args.args[0])
            self.assertEqual(events, ["allocate", "allocate"])
            get_stream.assert_not_called()
            forward.wait_stream.assert_not_called()

    def test_max_num_sms_without_override(self):
        with patch.object(mega_moe, "_device_sm", 89):
            self.assertIsNone(self.original_max_num_sms.__wrapped__())

    def test_compressed_fp8_rejects_deepgemm_and_keeps_triton(self):
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w8a8_fp8_moe as scheme_module,
        )

        layer = SimpleNamespace(
            w13_weight=object(),
            w2_weight=object(),
            w13_weight_scale=object(),
            w2_weight_scale=object(),
        )
        dispatch = SimpleNamespace(hidden_states=torch.ones(1, 2))
        for strategy, weight_quant, input_quant in self._compressed_fp8_cases():
            with get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON):
                shared = scheme_module.CompressedTensorsW8A8Fp8MoE(
                    weight_quant, input_quant
                )
            runner = SimpleNamespace(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                run=MagicMock(side_effect=lambda dispatch, info: info),
            )
            with (
                self.subTest(strategy=strategy),
                patch.object(scheme_module, "_is_xpu", False),
                patch.object(
                    scheme_module,
                    "get_moe_runner_backend",
                    return_value=MoeRunnerBackend.DEEP_GEMM,
                ) as selected,
                patch.object(scheme_module, "MoeRunner", return_value=runner) as create,
            ):
                with patch.object(scheme_module, "_is_sail", False):
                    with self.assertRaisesRegex(ValueError, "got deep_gemm"):
                        shared.create_moe_runner(layer, SimpleNamespace())
                    create.assert_not_called()
                    selected.return_value = MoeRunnerBackend.TRITON
                    runner.runner_backend = MoeRunnerBackend.TRITON
                    shared.create_moe_runner(layer, SimpleNamespace())
                    shared.get_triton_quant_info = MagicMock(return_value=object())
                    shared.apply_weights(layer, dispatch)
                    shared.get_triton_quant_info.assert_called_once_with(layer)
                    self.assertIs(
                        runner.run.call_args.args[1],
                        shared.get_triton_quant_info.return_value,
                    )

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

    def test_mxf4_buffer_uses_typed_api(self):
        deep_gemm = self.deep_gemm
        expected_buffer = object()
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(return_value=expected_buffer)
        group = object()

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            use_mega_moe_backend(None),
        ):
            actual_buffer = mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="mxf4xmxf4",
            )

        self.assertIs(actual_buffer, expected_buffer)
        call = deep_gemm.get_symm_buffer_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp8_dispatch", call.kwargs)

    def test_buffer_cache_separates_mma_types(self):
        deep_gemm = self.deep_gemm
        expected_buffers = (object(), object())
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(side_effect=expected_buffers)
        group = object()

        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            actual_buffers = tuple(
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type=mma_type,
                )
                for mma_type in ("fp8xfp4", "mxf4xmxf4")
            )

        self.assertEqual(actual_buffers, expected_buffers)
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["mma_type"]
                for call in deep_gemm.get_symm_buffer_for_mega_moe.call_args_list
            ],
            ["fp8xfp4", "mxf4xmxf4"],
        )

    def test_buffer_cache_uses_effective_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: SimpleNamespace(
                num_sms=deep_gemm.get_num_sms()
            )
        )
        group = object()
        buffers = []

        for current_num_sms, expected_num_sms in (
            (132, 130),
            (131, 130),
            (96, 96),
            (97, 96),
            (132, 130),
        ):
            with self.subTest(current_num_sms=current_num_sms):
                deep_gemm.set_num_sms(current_num_sms)
                buf = self._get_test_buffer(group)
                buffers.append(buf)
                self.assertEqual(buf.num_sms, expected_num_sms)
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                    self.assertEqual(buf.num_sms, deep_gemm.get_num_sms())
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)

        self.assertIs(buffers[0], buffers[1])
        self.assertIs(buffers[0], buffers[4])
        self.assertIs(buffers[2], buffers[3])
        self.assertIsNot(buffers[0], buffers[2])
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)

    def test_buffer_cache_separates_activation_contracts(self):
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *args, **kw: object()
        )
        group = object()
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            buffers = [
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type="nvfp4xnvfp4",
                    activation=activation,
                )
                for activation in ("swiglu", "swigluoai", "swiglu")
            ]
        self.assertIs(buffers[0], buffers[2])
        self.assertIsNot(buffers[0], buffers[1])

    def test_buffer_allocation_without_sm_override(self):
        deep_gemm = self.deep_gemm
        self.max_num_sms.return_value = None
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: deep_gemm.get_num_sms()
        )

        buf = self._get_test_buffer(object())
        self.assertEqual(buf, 132)
        deep_gemm.set_num_sms.assert_not_called()

    def test_new_buffer_stops_mlopart_helper_on_sm100_only(self):
        """SM100 must stop the MLOPart helper, which blocks cuda-checkpoint, once per
        new buffer. SM90 must not call it, since that would start the helper."""
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: object()
        )
        for sm100, expected_calls in ((False, 0), (True, 1)):
            with (
                self.subTest(sm100=sm100),
                patch.object(mega_moe, "is_sm100_supported", return_value=sm100),
            ):
                mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
                self.deep_gemm.destroy_localizer.reset_mock()
                group = object()
                buffer = self._get_test_buffer(group)
                self.assertIs(self._get_test_buffer(group), buffer)
                self.assertEqual(
                    self.deep_gemm.destroy_localizer.call_count, expected_calls
                )

    def test_mxf4_weight_transform_uses_matching_mma_type(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.zeros((num_groups, mn, max(1, k // 32)), dtype=torch.int32)
            )
        )
        deep_gemm.transform_weights_for_mega_moe = MagicMock(
            side_effect=lambda l1, l2, **_kwargs: (l1, l2)
        )
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            self._mxfp4_mega_moe_method(sail=False) as method,
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
        ):
            method.process_weights_after_loading(layer)

        call = deep_gemm.transform_weights_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertTrue(layer._mega_moe_weights_built)
        self.assertEqual(
            layer.w13_weight.data_ptr(), layer.mega_l1_weights[0].data_ptr()
        )
        self.assertEqual(
            layer.w2_weight.data_ptr(), layer.mega_l2_weights[0].data_ptr()
        )

    def test_mxf4_pre_dispatch_uses_typed_api(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.mega_moe_pre_dispatch = MagicMock()
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            should_fuse_routed_scaling_factor_in_topk=True,
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
            uses_expert_location=False,
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        topk_output = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.6, 0.4]]),
        )
        moe = SimpleNamespace(
            config=SimpleNamespace(
                hidden_size=4,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                swiglu_limit=None,
            ),
            experts=experts,
            gate=MagicMock(
                return_value=torch.empty((1, 8)), e_score_correction_bias_vl=None
            ),
            topk=MagicMock(return_value=topk_output),
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=True,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            use_mega_moe_backend(None),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            patch.object(
                mega_moe,
                "_get_mega_moe_symm_buffer",
                return_value=buffer,
            ),
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=object())
            ),
        ):
            result = mega_moe._run_mega_routed(
                moe,
                torch.zeros((1, 4)),
                forward_batch=None,
                input_ids_global=None,
                num_tokens=1,
            )

        self.assertTrue(deep_gemm.mega_moe_pre_dispatch.called)
        call = deep_gemm.mega_moe_pre_dispatch.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp4_acts", call.kwargs)
        self.assertEqual(result.shape, (1, 4))
        self.assertEqual(result.dtype, torch.bfloat16)

    def test_run_mega_routed_experts_generic_entry(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        hidden_states = torch.zeros((3, 4), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int64)
        topk_weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            self._reject_sail_imports(),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
            patch.object(mega_moe, "mega_moe_pre_dispatch") as pre_dispatch,
            patch.object(
                mega_moe, "_get_mega_moe_symm_buffer", return_value=buffer
            ) as get_buffer,
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=SimpleNamespace(device_group=object())
                ),
            ),
        ):
            out = mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                activation_clamp=7.0,
                routed_scaling_factor=1.0,
            )
            mega_call = deep_gemm.fp8_fp4_mega_moe.call_args
            eplb_load_row = torch.zeros(4, dtype=torch.int32)
            mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                eplb_load_row=eplb_load_row,
            )
            self.assertIs(
                deep_gemm.fp8_fp4_mega_moe.call_args.kwargs[
                    "cumulative_local_expert_recv_stats"
                ],
                eplb_load_row,
            )

        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.dtype, torch.bfloat16)
        buf_call = get_buffer.call_args
        self.assertEqual(buf_call.kwargs.get("num_topk"), 2)
        self.assertEqual(buf_call.kwargs.get("hidden"), 4)
        self.assertEqual(buf_call.kwargs.get("intermediate_hidden"), 8)
        # The kernel wants int32 ids and fp32 weights regardless of the router dtype.
        ids_arg, weights_arg = pre_dispatch.call_args.args[1:3]
        self.assertEqual(ids_arg.dtype, torch.int32)
        self.assertEqual(weights_arg.dtype, torch.float32)
        self.assertIs(mega_call.args[1], experts.mega_l1_weights)
        self.assertIs(mega_call.args[2], experts.mega_l2_weights)
        self.assertEqual(mega_call.kwargs.get("activation_clamp"), 7.0)
        self.assertNotIn("cumulative_local_expert_recv_stats", mega_call.kwargs)

    def test_eplb_load_row_asks_the_recorder_for_this_ranks_slice(self):
        row = torch.zeros(2, dtype=torch.int32)
        recorder = MagicMock()
        recorder.get_current_pass_local_count_buffer.return_value = row
        group = SimpleNamespace(size=lambda: 4, rank=lambda: 2)
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
        moe = SimpleNamespace(
            experts=SimpleNamespace(num_experts=8), num_fused_shared_experts=0
        )
        with (
            patch.object(
                mega_moe,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
        ):
            self.assertIs(mega_moe._local_eplb_load_row(moe), row)
            recorder.get_current_pass_local_count_buffer.assert_called_once_with(
                num_experts=8, ep_rank=2, ep_size=4
            )
            for name, value in (
                ("_device_sm", 90),
                ("_mega_moe_mma_type", lambda experts: "mxf4xmxf4"),
            ):
                with patch.object(mega_moe, name, value):
                    self.assertIsNone(mega_moe._local_eplb_load_row(moe))
            shared = SimpleNamespace(experts=moe.experts, num_fused_shared_experts=1)
            self.assertIsNone(mega_moe._local_eplb_load_row(shared))

    def test_mega_gate_admission_falls_back_for_unsupported_routers(self):
        moe = self._mega_gate_moe()
        supported = mega_gate_runtime.mega_gate_supported
        with (
            self._mega_gate_env(),
            self._reject_sail_imports(),
            patch.object(mega_gate_runtime, "_device_sm", 100),
        ):
            self.assertTrue(supported(moe))
            self.assertTrue(supported(self._mega_gate_moe(hash_routing=True)))
            with patch.object(moe.topk.topk_config, "scoring_func", "sigmoid"):
                self.assertFalse(supported(moe))
            with patch.object(moe, "num_fused_shared_experts", 1):
                self.assertFalse(supported(moe))
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertFalse(supported(moe))

            hidden = torch.zeros((32, 256), dtype=torch.bfloat16)
            use = mega_gate_runtime.should_use_mega_gate
            decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
                self.assertFalse(use(moe, hidden, decode))
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True):
                self.assertTrue(use(moe, hidden, decode))
                for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND):
                    self.assertTrue(
                        use(moe, hidden, SimpleNamespace(forward_mode=mode))
                    )
                self.assertFalse(
                    use(
                        moe,
                        hidden,
                        SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2),
                    )
                )
                self.assertFalse(use(moe, hidden.float(), decode))
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    16
                ):
                    self.assertFalse(use(moe, hidden, decode))
                self.assertFalse(use(moe, hidden, None))

    def test_kimi_mega_moe_fuses_routed_norm(self):
        from sglang.srt.models import kimi_k3

        norm = SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16))
        with patch.object(kimi_k3, "_is_sail", False):
            moe = SimpleNamespace(
                routed_expert_norm=norm,
                experts=SimpleNamespace(should_fuse_routed_scaling_factor_in_topk=True),
            )
            self.assertTrue(
                kimi_k3._get_kimi_k3_moe_cls()._can_fuse_mega_moe_norm(moe),
            )

    def test_kimi_k3_situ_uses_cuda_dispatch(self):
        from sglang.srt.models.kimi_k3 import _get_kimi_k3_moe_cls

        with patch("sglang.srt.models.kimi_k3._is_sail", False):
            moe_cls = _get_kimi_k3_moe_cls()

        for mma_type, num_tokens in (
            ("mxf4xmxf4", 1),
            ("fp8xfp4", 1),
            ("fp8xfp4", 0),
        ):
            with (
                self.subTest(mma_type=mma_type, num_tokens=num_tokens),
                self._reject_sail_imports(),
            ):
                (
                    result,
                    experts,
                    buffer,
                    deep_gemm,
                    select_type,
                    get_buffer,
                    triton_dispatch,
                ) = self._kimi_situ_dispatch(moe_cls, mega_moe, mma_type, num_tokens)
                self.assertEqual(result.shape, (num_tokens, 4))
                self.assertEqual(select_type.call_args_list, [call(experts)] * 2)
                self.assertEqual(get_buffer.call_args.kwargs["mma_type"], mma_type)
                self.assertNotIn("activation", get_buffer.call_args.kwargs)
                if mma_type == "mxf4xmxf4":
                    deep_gemm.mega_moe_pre_dispatch.assert_called_once()
                    self.assertEqual(
                        deep_gemm.mega_moe_pre_dispatch.call_args.args[1].dtype,
                        torch.int32,
                    )
                    triton_dispatch.assert_not_called()
                else:
                    triton_dispatch.assert_called_once()
                    self.assertEqual(
                        triton_dispatch.call_args.args[1].dtype, torch.int32
                    )
                    self.assertEqual(
                        triton_dispatch.call_args.kwargs["quant_group_size"], 32
                    )
                deep_gemm.fp8_fp4_mega_moe.assert_called_once()
                deep_gemm.fp4_fp4_mega_moe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
