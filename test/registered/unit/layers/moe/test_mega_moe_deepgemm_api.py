"""Unit tests for the DeepGEMM MegaMoE interface."""

import inspect
import sys
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.fp8_mega_moe import (
    record_mega_moe_counts,
    use_mega_moe_backend,
)
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hardware_backend.sail.moe import mega_gate as sail_mega_gate
from sglang.srt.hardware_backend.sail.moe import mega_moe as sail_mega_moe
from sglang.srt.hardware_backend.sail.quantization import mxfp4 as sail_mxfp4
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.srt.utils import is_sail

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _draft_build():
    """Build as the speculative draft: select the draft role's MoE choices."""
    from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
    from sglang.srt.runtime_context import get_model

    return get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))


class TestDeepGemmMegaMoeApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(use_mega_moe_backend(None))
        for var in (
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA,
        ):
            stack.enter_context(var.override(False))
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        sail_mega_moe._workspaces().clear()
        self.original_max_num_sms = mega_moe._mega_moe_max_num_sms
        self.original_sail_max_num_sms = sail_mega_moe._mega_moe_max_num_sms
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
        self.sail_max_num_sms = stack.enter_context(
            patch.object(sail_mega_moe, "_mega_moe_max_num_sms", return_value=130)
        )
        stack.enter_context(patch.object(sail_mega_moe, "_device_sm", 89))

    def tearDown(self):
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        sail_mega_moe._workspaces().clear()
        super().tearDown()

    def test_fp4_scale_override_preserves_non_sail_lora(self):
        from sglang.srt.layers.quantization import fp8

        config = fp8.Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            is_fp4_experts=True,
        )
        with (
            patch.object(fp8, "_is_sail", False),
            patch.object(fp8, "_block_fp8_experts_on_triton", return_value=False),
            patch.object(
                fp8, "get_moe_runner_backend", return_value=MoeRunnerBackend.LORA_TRITON
            ),
            patch.object(sail_mxfp4, "mixed_fp4_scale_kwargs") as sail_policy,
        ):
            method = fp8.Fp8MoEMethod(config)
            layer = torch.nn.Module()
            layer.moe_tp_size = 1
            layer.moe_runner_config = SimpleNamespace(is_gated=True)
            method.create_weights(layer, 1, 128, 128, torch.bfloat16)
        self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.float8_e8m0fnu)
        self.assertEqual(layer.w2_weight_scale_inv.dtype, torch.float8_e8m0fnu)
        sail_policy.assert_not_called()

    def test_sail_buffer_collection_owns_stream_scope_and_deduplicates(self):
        buffer = SimpleNamespace(buffer=SimpleNamespace(nbytes=16))
        events = []

        def allocate():
            events.append("allocate")
            return buffer

        model = SimpleNamespace(
            modules=lambda: [
                SimpleNamespace(experts=object(), mega_moe_buffer=allocate),
                SimpleNamespace(experts=object(), mega_moe_buffer=allocate),
                SimpleNamespace(),
            ]
        )
        forward = MagicMock()
        forward.wait_stream.side_effect = lambda stream: events.append("forward.wait")
        current = MagicMock()
        current.wait_stream.side_effect = lambda stream: events.append("current.wait")

        @contextmanager
        def stream_scope(stream):
            self.assertIs(stream, forward)
            events.append("enter")
            yield
            events.append("exit")

        for sail in (False, True):
            events.clear()
            with (
                self.subTest(sail=sail),
                use_mega_moe_backend(sail_mega_moe if sail else None),
                patch.object(
                    mega_moe,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_megamoe=lambda: True),
                ),
                patch.object(mega_moe, "_use_amd_flydsl_mega_moe", return_value=False),
                patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True),
                patch.object(
                    mega_moe, "_is_mega_moe_localization_enabled", return_value=False
                ),
                patch.object(mega_moe.logger, "info") as log,
                patch.object(
                    torch.cuda, "current_stream", return_value=current
                ) as get_stream,
                patch.object(torch.cuda, "stream", side_effect=stream_scope),
            ):
                mega_moe.allocate_mega_moe_buffers(model, forward_stream=forward)
                self.assertIn("1,", log.call_args.args[0])
                if sail:
                    self.assertEqual(
                        events,
                        [
                            "forward.wait",
                            "enter",
                            "allocate",
                            "allocate",
                            "exit",
                            "current.wait",
                        ],
                    )
                    get_stream.assert_called_once()
                else:
                    self.assertEqual(events, ["allocate", "allocate"])
                    get_stream.assert_not_called()

    def test_isolation_expands_shared_helper_bodies_without_hiding_changes(self):
        import runpy
        from pathlib import Path

        verifier = runpy.run_path(
            str(
                Path(__file__).resolve().parents[5]
                / "test/manual/moe/verify_sail_megamoe_isolation.py"
            )
        )

        def project(source):
            entry = next(iter(verifier["definitions"](source).values()))
            return verifier["dump"](verifier["migration_ast"](entry, source))

        cases = (
            (
                "def run(model):\n    buffers = {}\n    buffers['x'] = model\n    return buffers\n",
                "def run(model):\n    buffers = _collect_mega_moe_buffers(model)\n    return buffers\n"
                "def _collect_mega_moe_buffers(model):\n    buffers = {}\n    buffers['x'] = model\n    return buffers\n",
                "buffers['x'] = model",
                "buffers['x'] = wrong_model",
            ),
            (
                "def run(cfg, model_label, max_tokens_per_rank):\n    check(cfg)\n",
                "def run(cfg, model_label, max_tokens_per_rank):\n    validate_mega_moe_prefill_token_budget(cfg, model_label, max_tokens_per_rank)\n"
                "def validate_mega_moe_prefill_token_budget(cfg, model_label, max_tokens_per_rank, *, include_prefill_max_tokens=False):\n    check(cfg)\n",
                "check(cfg)",
                "wrong_check(cfg)",
            ),
            (
                "def run(moe, hidden_states, forward_batch, input_ids_global):\n    return _run_mega_routed(moe)\n",
                "def run(moe, hidden_states, forward_batch, input_ids_global):\n    return _forward_mega_moe(moe, hidden_states, forward_batch, input_ids_global, routed_forward=_run_mega_routed)\n"
                "def _forward_mega_moe(moe, hidden_states, forward_batch, input_ids_global, *, routed_forward):\n    return routed_forward(moe)\n",
                "return routed_forward(moe)",
                "return wrong_forward(moe)",
            ),
            (
                "def run():\n    return _device_sm // 10 != 10\n",
                "def run():\n    return not _mega_gate_platform_supported()\n"
                "def _mega_gate_platform_supported():\n    if _is_sail:\n        return ppu_gate()\n    return _device_sm // 10 == 10\n",
                "== 10",
                "== 9",
            ),
            (
                "def run(self):\n    detect(self)\n",
                "def run(self):\n    _resolve_dsv4_expert_layout(self)\n"
                "def _resolve_dsv4_expert_layout(model, *, fp4_override=None):\n"
                "    if fp4_override is None:\n        detect(model)\n",
                "detect(model)",
                "skip(model)",
            ),
            (
                "def _run_mega_routed(ids):\n    return ids\n",
                "def _run_mega_routed(ids, *, valid_rows=None):\n"
                "    if valid_rows is not None and ids is not None:\n        ids = mask(ids)\n    return ids\n",
                "valid_rows is not None",
                "valid_rows is None",
            ),
            (
                "def run():\n    return KimiK3MoE()\n",
                "def run():\n    return _get_kimi_k3_moe_cls()()\n"
                "def _get_kimi_k3_moe_cls():\n    if _is_sail:\n        return SailKimiK3MoE\n    return KimiK3MoE\n",
                "return KimiK3MoE",
                "return SailKimiK3MoE",
            ),
            (
                "def run():\n    return (_hip.moe_cls() if _is_gfx95_supported else MiniMaxM3MoE)()\n",
                "def run():\n    return _get_minimax_m3_moe_cls()()\n"
                "def _get_minimax_m3_moe_cls():\n    if _is_gfx95_supported:\n        return _hip.moe_cls()\n"
                "    if get_platform().is_sail:\n        return SailMiniMaxM3MoE\n    return MiniMaxM3MoE\n",
                "_hip.moe_cls()",
                "MiniMaxM3MoE",
            ),
        )
        for original, extracted, old, new in cases:
            with self.subTest(helper=old):
                self.assertEqual(project(original), project(extracted))
                self.assertNotEqual(
                    project(original), project(extracted.replace(old, new))
                )
        with self.assertRaises(AssertionError):
            project(
                cases[1][1].replace(
                    "max_tokens_per_rank)\n",
                    "max_tokens_per_rank, unexpected=True)\n",
                    1,
                )
            )
        binding = (
            "if is_sail():\n    import sail as _sail_backend\n"
            "else:\n    _sail_backend = None\n"
        )
        verifier["check_backend_binding"](binding)
        with self.assertRaises(AssertionError):
            verifier["check_backend_binding"](binding.replace("None", "sail"))

    def test_compressed_fp8_deepgemm_stays_in_sail_dispatch(self):
        from compressed_tensors.quantization import QuantizationStrategy

        from sglang.srt.hardware_backend.sail.quantization.moe import (
            make_compressed_fp8_moe_scheme,
        )
        from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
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
        for strategy in (
            QuantizationStrategy.CHANNEL,
            QuantizationStrategy.TENSOR,
            QuantizationStrategy.BLOCK,
        ):
            weight_quant = SimpleNamespace(
                strategy=strategy, block_structure=[128, 128], dynamic=False
            )
            input_quant = SimpleNamespace(
                strategy=(
                    QuantizationStrategy.TENSOR
                    if strategy == QuantizationStrategy.TENSOR
                    else QuantizationStrategy.TOKEN
                ),
                dynamic=True,
            )
            with get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON):
                shared = scheme_module.CompressedTensorsW8A8Fp8MoE(
                    weight_quant, input_quant
                )
            # Switching to DeepGEMM must clear the previous FlashInfer selection.
            with get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
                a2a_backend=MoeA2ABackend.NONE,
            ):
                method = make_compressed_fp8_moe_scheme(weight_quant, input_quant)
            self.assertTrue(method.use_flashinfer_trtllm)
            method.get_triton_quant_info = MagicMock(return_value=object())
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
                patch(
                    "sglang.srt.hardware_backend.sail.moe.deepgemm_moe.deepgemm_moe_selected_for_a2a",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.hardware_backend.sail.moe.deepgemm_moe.deepgemm_moe_selected_for_auto",
                    return_value=False,
                ),
            ):
                with patch.object(scheme_module, "_is_sail", False):
                    with self.assertRaisesRegex(ValueError, "got deep_gemm"):
                        shared.create_moe_runner(layer, SimpleNamespace())
                    create.assert_not_called()
                with patch.object(scheme_module, "_is_sail", True):
                    method.create_moe_runner(layer, SimpleNamespace())
                    info = method.apply_weights(layer, dispatch)
                    self.assertIsInstance(info, DeepGemmMoeQuantInfo)
                    self.assertEqual(info.block_shape, method.weight_block_size)
                    self.assertEqual(
                        info.per_channel_quant, strategy == QuantizationStrategy.CHANNEL
                    )
                    self.assertFalse(method.use_flashinfer_trtllm)
                    method.get_triton_quant_info.assert_not_called()
                    runner.run.assert_called_once_with(dispatch, info)
                with patch.object(scheme_module, "_is_sail", False):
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

    def test_isolation_rejects_compressed_fp8_tail_changes(self):
        import runpy
        import textwrap
        from pathlib import Path

        verifier = runpy.run_path(
            str(
                Path(__file__).resolve().parents[5]
                / "test/manual/moe/verify_sail_megamoe_isolation.py"
            )
        )
        prefix = (
            "class CompressedTensorsW8A8Fp8MoE:\n"
            "    def apply_weights(self, layer, dispatch_output):\n"
            "        if self.runner.runner_backend.is_aiter():\n"
            "            return aiter_output\n"
            "        elif self.weight_quant.strategy == QuantizationStrategy.BLOCK:\n"
            "            return block_output\n"
            "        else:\n"
        )
        tail = """if self.runner.runner_backend.is_deep_gemm():
    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
    quant_info = DeepGemmMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        use_fp8=True,
        per_channel_quant=self.weight_quant.strategy == QuantizationStrategy.CHANNEL,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        block_shape=None,
    )
else:
    quant_info = self.get_triton_quant_info(layer)
return self.runner.run(dispatch_output, quant_info)
"""
        original = prefix + textwrap.indent(tail, "            ")
        cleaned = prefix + textwrap.indent(
            "quant_info = self.get_triton_quant_info(layer)\n"
            "return self.runner.run(dispatch_output, quant_info)\n",
            "            ",
        )

        def project(source):
            entry = next(iter(verifier["definitions"](source).values()))
            return verifier["dump"](verifier["migration_ast"](entry, source))

        expected = verifier["dump"](
            verifier["definitions"](original)["CompressedTensorsW8A8Fp8MoE"]
        )
        self.assertEqual(expected, project(original))
        self.assertNotEqual(expected, project(cleaned))
        for old, new in (
            ("use_fp8=True", "use_fp8=False"),
            ("block_shape=None", "block_shape=[128, 128]"),
            ("self.get_triton_quant_info(layer)", "self.other_quant_info(layer)"),
            (
                "self.runner.run(dispatch_output, quant_info)",
                "self.runner.run(dispatch_output, wrong_info)",
            ),
            ("CompressedTensorsW8A8Fp8MoE", "OtherScheme"),
        ):
            with self.subTest(change=old):
                self.assertNotEqual(expected, project(original.replace(old, new)))
        changed = cleaned.replace(
            "self.runner.run(dispatch_output, quant_info)",
            "self.runner.run(dispatch_output, wrong_info)",
        )
        self.assertNotEqual(project(cleaned), project(changed))

    def test_sail_precision_aliases_share_a_workspace(self):
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *args, **kwargs: object()
        )
        group = object()
        with (
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            use_mega_moe_backend(sail_mega_moe),
        ):
            for framework, vendor in (
                ("mxf4xmxf4", "fp4xfp4"),
                ("fp8xmxfp4", "fp8xfp4"),
                ("bf16xmxfp4", "bf16xfp4"),
            ):
                with self.subTest(framework=framework):
                    buffers = [
                        sail_mega_moe._get_mega_moe_symm_buffer(
                            group, 8, 64, 2, 128, 256, mma_type=kind
                        )
                        for kind in (framework, vendor)
                    ]
                    self.assertIs(buffers[0], buffers[1])
                    self.assertEqual(
                        self.deep_gemm.get_symm_buffer_for_mega_moe.call_args.kwargs[
                            "mma_type"
                        ],
                        vendor,
                    )
        self.assertEqual(self.deep_gemm.get_symm_buffer_for_mega_moe.call_count, 3)
        # The three alias lookups must not mutate DeepGEMM's process-wide SM count.
        self.assertEqual(self.deep_gemm.get_num_sms.call_count, 6)
        self.assertEqual(
            self.deep_gemm.set_num_sms.call_args_list, [call(130), call(132)] * 3
        )

    def test_sail_workspace_is_owned_by_the_active_context(self):
        """Serving contexts may share a process group but not its writable scratch."""
        from sglang.srt.runtime_context import RuntimeContext, use_context

        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *args, **kwargs: object()
        )
        group = object()

        def allocate():
            return sail_mega_moe._get_mega_moe_symm_buffer(
                group, 8, 64, 2, 128, 256, mma_type="mxf4xmxf4"
            )

        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            outer = allocate()
            with use_context(RuntimeContext(parallel=get_parallel())):
                inner = allocate()
                self.assertIsNot(inner, outer)
                self.assertIs(allocate(), inner)
            self.assertIs(allocate(), outer)

    def test_sail_workspace_respects_the_outer_sm_budget(self):
        group = object()
        dg = self.deep_gemm
        dg.get_symm_buffer_for_mega_moe = lambda *args, **kwargs: torch.empty(
            dg.num_sms
        )

        def workspace():
            return sail_mega_moe._get_mega_moe_symm_buffer(
                group, 8, 64, 2, 128, 256, mma_type="mxf4xmxf4"
            )

        with patch.dict(sys.modules, {"deep_gemm": dg}):
            full = workspace()
            self.assertEqual(full.numel(), 130)
            dg.set_num_sms.reset_mock()
            dg.num_sms = 131
            self.assertIs(workspace(), full)
            dg.num_sms = 127
            smaller = workspace()
            self.assertEqual(smaller.numel(), 127)
            self.assertIs(workspace(), smaller)
            dg.set_num_sms.assert_not_called()
            with patch.object(sail_mega_moe, "_device_sm", 90):
                even = workspace()
                self.assertEqual(even.numel(), 126)
                self.assertIs(even, workspace())
            self.assertEqual(dg.set_num_sms.call_args_list, [call(126), call(127)])
            self.assertEqual(dg.num_sms, 127)

    def test_mma_type_follows_layer_w4a4_mode(self):
        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=torch.empty(0, dtype=torch.uint8),
        )
        with use_mega_moe_backend(None):
            self.assertEqual(mega_moe._mega_moe_mma_type(experts), "fp8xfp4")
            experts._mega_moe_w4a4 = True
            self.assertEqual(mega_moe._mega_moe_mma_type(experts), "mxf4xmxf4")

    def test_ppu_mma_type_follows_transformed_weights(self):
        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            _mega_moe_mma_type="mxf4xmxf4",
            w13_weight=torch.empty(0, dtype=torch.uint8),
        )
        with use_mega_moe_backend(sail_mega_moe):
            self.assertEqual(sail_mega_moe._mega_moe_mma_type(experts), "mxf4xmxf4")
            experts._mega_moe_mma_type = "fp8xmxfp4"
            self.assertEqual(sail_mega_moe._mega_moe_mma_type(experts), "fp8xmxfp4")
        with use_mega_moe_backend(None):
            self.assertEqual(mega_moe._mega_moe_mma_type(experts), "fp8xfp4")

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

    def test_ppu_buffer_uses_mma_type_without_legacy_dispatch_flag(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=(object(), object(), object())
        )
        group = object()

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            use_mega_moe_backend(sail_mega_moe),
        ):
            buffers = [
                sail_mega_moe._get_mega_moe_symm_buffer(
                    group, 8, 64, 2, 128, 256, mma_type=mma_type, activation="situ"
                )
                for mma_type in (
                    "fp8xmxfp4",
                    "mxf4xmxf4",
                    "fp8xmxfp4",
                    "bf16xmxfp4",
                    "fp8xfp4",
                    "fp4xfp4",
                    "bf16xfp4",
                )
            ]

        self.assertIs(buffers[0], buffers[2])
        self.assertIsNot(buffers[0], buffers[1])
        self.assertIsNot(buffers[0], buffers[3])
        self.assertIs(buffers[0], buffers[4])
        self.assertIs(buffers[1], buffers[5])
        self.assertIs(buffers[3], buffers[6])
        self.assertEqual(
            deep_gemm.get_symm_buffer_for_mega_moe.call_args_list,
            [
                call(
                    group,
                    8,
                    64,
                    2,
                    128,
                    256,
                    num_shared_experts=0,
                    mma_type=mma_type,
                    activation="situ",
                )
                for mma_type in ("fp8xfp4", "fp4xfp4", "bf16xfp4")
            ],
        )
        deep_gemm.get_num_sms.assert_called()
        self.assertEqual(deep_gemm.num_sms, 132)

    def test_ppu_buffer_cache_separates_situ_activation(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=(object(), object())
        )
        group = object()
        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            use_mega_moe_backend(sail_mega_moe),
        ):
            buffers = [
                sail_mega_moe._get_mega_moe_symm_buffer(
                    group,
                    8,
                    64,
                    2,
                    128,
                    256,
                    mma_type="mxf4xmxf4",
                    activation=activation,
                )
                for activation in ("swiglu", "situ", "swiglu")
            ]
        self.assertIs(buffers[0], buffers[2])
        self.assertIsNot(buffers[0], buffers[1])
        self.assertEqual(
            [
                call.kwargs["activation"]
                for call in deep_gemm.get_symm_buffer_for_mega_moe.call_args_list
            ],
            ["swiglu", "situ"],
        )

    def test_ppu_sm89_and_newer_use_physical_sm_budget(self):
        with (
            use_mega_moe_backend(sail_mega_moe),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=140),
            ),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.override(8),
            patch.object(sail_mega_moe, "_physical_num_sms", return_value=140),
        ):
            for sm in (89, 90):
                with patch.object(sail_mega_moe, "_device_sm", sm):
                    self.assertEqual(self.original_sail_max_num_sms(), 132)
        with (
            use_mega_moe_backend(None),
            patch.object(mega_moe, "_device_sm", 89),
        ):
            self.assertIsNone(self.original_max_num_sms.__wrapped__())

    def test_sail_sm89_keeps_odd_sm_budget_and_restores_on_failure(self):
        """SM89 allows odd CTA counts and restores the SM budget on failure."""
        self.deep_gemm.num_sms = 131
        self.sail_max_num_sms.return_value = 129
        with (
            use_mega_moe_backend(sail_mega_moe),
            patch.object(sail_mega_moe, "_device_sm", 89),
            self.assertRaisesRegex(RuntimeError, "compute failed"),
        ):
            with sail_mega_moe._configure_mega_moe_deep_gemm_num_sms(self.deep_gemm):
                self.assertEqual(self.deep_gemm.num_sms, 129)
                raise RuntimeError("compute failed")
        self.assertEqual(self.deep_gemm.num_sms, 131)

    def test_target_num_sms_preserves_outer_budget(self):
        for current, maximum, expected in ((131, 130, 130), (129, 130, 128)):
            with self.subTest(current=current, maximum=maximum):
                self.max_num_sms.return_value = maximum
                self.assertEqual(mega_moe._mega_moe_target_num_sms(current), expected)
        self.max_num_sms.return_value = None
        self.assertEqual(mega_moe._mega_moe_target_num_sms(131), 131)

    def test_buffer_collection_keeps_generic_allocation_entry(self):
        buffer = object()
        allocator = SimpleNamespace(
            allocate_mega_moe_buffer=MagicMock(return_value=buffer)
        )
        empty_allocator = SimpleNamespace(
            allocate_mega_moe_buffer=MagicMock(return_value=None)
        )
        model = SimpleNamespace(modules=lambda: (allocator, empty_allocator, allocator))
        self.assertEqual(
            mega_moe._collect_mega_moe_buffers(model), {id(buffer): buffer}
        )
        self.assertEqual(allocator.allocate_mega_moe_buffer.call_count, 2)
        empty_allocator.allocate_mega_moe_buffer.assert_called_once_with()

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

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with (
            patch.object(mega_moe, "_device_sm", 100),
            self.assertRaisesRegex(RuntimeError, "allocation failed"),
        ):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    @contextmanager
    def _mxfp4_mega_moe_method(self, *, sail):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import mxfp4

        with (
            patch.object(mxfp4, "_is_sail", sail),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            patch.object(
                mxfp4,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(flashinfer_mxfp4_moe_precision="default")
                ),
            ),
        ):
            config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
            yield config.get_quant_method(
                MagicMock(spec=FusedMoE), "model.layers.0.experts"
            )

    @unittest.skipIf(
        is_sail(),
        "the PPU MegaMoE path takes per-layer MMA types and its own DeepGEMM APIs",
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

    def test_ppu_mxf4_transform_releases_legacy_layout(self):
        deep_gemm = ModuleType("deep_gemm")

        def transform(l1, l2):
            return (
                (l1[0].clone(), l1[1].to(torch.uint16)),
                (l2[0], l2[1].to(torch.uint16)),
            )

        deep_gemm.transform_weights_for_mega_moe = MagicMock(side_effect=transform)
        layer = SimpleNamespace(
            _mega_moe_weights_built=False,
            w13_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.full((1, 32, 1), 127, dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.full((1, 32, 1), 126, dtype=torch.uint8), requires_grad=False
            ),
        )
        original_weight_ptr = layer.w13_weight.data_ptr()

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            self._mxfp4_mega_moe_method(sail=True) as method,
            patch.object(sail_mxfp4, "preprocess_sail_mxfp4_scales") as preprocess,
            patch.object(torch.cuda, "empty_cache"),
        ):
            method.process_weights_after_loading(layer)
            method.process_weights_after_loading(layer)

        self.assertEqual(deep_gemm.transform_weights_for_mega_moe.call_count, 1)
        l1, l2 = deep_gemm.transform_weights_for_mega_moe.call_args.args
        self.assertEqual(l1[1].dtype, torch.uint8)
        self.assertEqual(l2[1].dtype, torch.uint8)
        self.assertTrue(torch.all(l1[1] == 127))
        self.assertTrue(torch.all(l2[1] == 126))
        self.assertNotEqual(layer.w13_weight.data_ptr(), original_weight_ptr)
        self.assertEqual(
            layer.w13_weight.data_ptr(), layer.mega_l1_weights[0].data_ptr()
        )
        self.assertEqual(
            layer.w13_weight_scale.data_ptr(), layer.mega_l1_weights[1].data_ptr()
        )
        self.assertEqual(
            layer.w2_weight.data_ptr(), layer.mega_l2_weights[0].data_ptr()
        )
        self.assertEqual(
            layer.w2_weight_scale.data_ptr(), layer.mega_l2_weights[1].data_ptr()
        )
        self.assertEqual(layer.w13_weight_scale.dtype, torch.uint16)
        preprocess.assert_not_called()
        self.assertEqual(layer._mxfp4_backend, "deep_gemm")
        self.assertEqual(layer._mega_moe_mma_type, "mxf4xmxf4")
        self.assertTrue(layer._mega_moe_weights_built)

    def test_ppu_mega_moe_precision_is_available_before_weight_postprocessing(self):
        """Kimi preallocates its buffer inside load_weights, before quant repacking."""
        for precision, expected in (
            ("w4a4", "mxf4xmxf4"),
            ("w4a8", "fp8xmxfp4"),
            ("w4a16", "bf16xmxfp4"),
            ("w4a16_mma", "bf16xmxfp4"),
        ):
            with (
                self.subTest(precision=precision),
                use_mega_moe_backend(sail_mega_moe),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(precision == "w4a8"),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(precision == "w4a16"),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(
                    precision == "w4a16_mma"
                ),
                self._mxfp4_mega_moe_method(sail=True) as method,
            ):
                layer = torch.nn.Module()
                layer.num_local_experts = 1
                layer.hidden_size = 1024
                layer.intermediate_size_per_partition = 128
                layer.moe_runner_config = SimpleNamespace(activation="situ")
                layer._mega_moe_nvfp4 = False
                layer._mega_moe_w4a4 = False
                layer._mega_moe_weights_built = False
                method.create_weights(layer, 1, 1024, 128, torch.bfloat16)

                self.assertEqual(sail_mega_moe._mega_moe_mma_type(layer), expected)
                self.assertFalse(layer._mega_moe_weights_built)
                self.assertEqual(layer.w13_weight_scale.dtype, torch.uint8)

    def test_ppu_mega_moe_preserves_precision_specific_weight_layouts(self):
        """MegaMoE must see raw scales and retain both W4A8 inverse scales."""
        for precision in ("w4a8", "w4a16", "w4a16_mma"):
            with self.subTest(precision=precision):
                layer = SimpleNamespace(
                    _mega_moe_weights_built=False,
                    w13_weight=torch.nn.Parameter(
                        torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
                    ),
                    w13_weight_scale=torch.nn.Parameter(
                        torch.full((1, 32, 1), 127, dtype=torch.uint8),
                        requires_grad=False,
                    ),
                    w2_weight=torch.nn.Parameter(
                        torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
                    ),
                    w2_weight_scale=torch.nn.Parameter(
                        torch.full((1, 32, 1), 126, dtype=torch.uint8),
                        requires_grad=False,
                    ),
                )

                def transform(l1, l2):
                    self.assertTrue(torch.all(l1[1] == 127))
                    self.assertTrue(torch.all(l2[1] == 126))
                    if precision == "w4a8":
                        return (*l1, 2.0), (*l2, 4.0)
                    return (l1[0], l1[1].to(torch.uint16)), (
                        l2[0],
                        l2[1].to(torch.uint16),
                    )

                deep_gemm = ModuleType("deep_gemm")
                deep_gemm.transform_weights_for_mega_moe = MagicMock(
                    side_effect=AssertionError("W4A4 transform changes the precision")
                )
                deep_gemm.transform_weights_for_w4a8_mega_moe = transform
                deep_gemm.transform_weights_for_w4a16_mega_moe = transform
                with (
                    patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
                    patch.object(
                        sail_mxfp4,
                        "get_exec",
                        return_value=SimpleNamespace(
                            moe=SimpleNamespace(enable_eplb=False)
                        ),
                    ),
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(precision == "w4a8"),
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(
                        precision == "w4a16"
                    ),
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(
                        precision == "w4a16_mma"
                    ),
                    patch.object(torch.cuda, "empty_cache"),
                    self._mxfp4_mega_moe_method(sail=True) as method,
                ):
                    method.process_weights_after_loading(layer)
                    method.process_weights_after_loading(layer)

                self.assertFalse(method.use_deepgemm_mxfp4_w4a16_valu)
                self.assertFalse(method.use_deepgemm_mxfp4_w4a16_mma)
                self.assertTrue(layer._mega_moe_weights_built)
                if precision == "w4a8":
                    self.assertEqual(layer._mega_moe_mma_type, "fp8xmxfp4")
                    self.assertEqual(layer.mega_l1_weights[2], 2.0)
                    self.assertEqual(layer.mega_l2_weights[2], 4.0)
                    self.assertIn("inverse scales", layer._weight_export_error)
                else:
                    self.assertEqual(layer._mega_moe_mma_type, "bf16xmxfp4")
                    self.assertEqual(layer.mega_l1_weights[1].dtype, torch.uint16)
                self.assertEqual(
                    layer.w13_weight.data_ptr(), layer.mega_l1_weights[0].data_ptr()
                )
                self.assertEqual(
                    layer.w2_weight_scale.data_ptr(),
                    layer.mega_l2_weights[1].data_ptr(),
                )

    def test_ppu_mxf4_rejects_expert_bias_before_conversion(self):
        with self._mxfp4_mega_moe_method(sail=True) as method:
            method.with_bias = True
            with self.assertRaisesRegex(ValueError, "expert bias"):
                method.process_weights_after_loading(
                    SimpleNamespace(_mega_moe_weights_built=False)
                )

    @unittest.skipIf(
        is_sail(),
        "the PPU MegaMoE path takes per-layer MMA types and its own DeepGEMM APIs",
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
            mega_moe._run_mega_routed(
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

    @contextmanager
    def _reject_sail_imports(self):
        """CUDA-compatible device detection must not load the SAIL runtime."""
        import builtins

        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.startswith("sglang.srt.hardware_backend.sail"):
                raise AssertionError(f"CUDA path imported {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            yield

    def test_mega_platform_selection_at_import(self):
        """Previously imported public entry points follow runtime platform changes."""
        ready = mega_moe.is_mega_moe_experts_ready
        use_gate = mega_gate_runtime.should_use_mega_gate
        experts = SimpleNamespace(
            _mega_moe_weights_built=True, _mega_moe_mma_type="fp8xfp8"
        )
        moe = self._mega_gate_moe()
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        hidden = torch.zeros((2, 256), dtype=torch.bfloat16)
        with (
            self._mega_gate_env(),
            patch.object(mega_moe, "_device_sm", 89),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
        ):
            for enabled in (False, True, False):
                with (
                    self.subTest(sail=enabled),
                    use_mega_moe_backend(sail_mega_moe if enabled else None),
                    nullcontext() if enabled else self._reject_sail_imports(),
                ):
                    self.assertEqual(ready(experts), enabled)
                    self.assertEqual(use_gate(moe, hidden, batch), not enabled)
                    self.assertIs(mega_moe.is_mega_moe_experts_ready, ready)
                    self.assertIs(mega_gate_runtime.should_use_mega_gate, use_gate)
                    self.assertTrue(
                        use_gate(
                            moe,
                            hidden,
                            SimpleNamespace(forward_mode=ForwardMode.DECODE),
                        )
                    )
        for name in (
            "is_mega_moe_experts_ready",
            "should_use_mega_moe",
            "forward_mega_moe",
            "run_mega_routed_experts",
        ):
            generic = inspect.signature(getattr(mega_moe, name)).parameters
            platform = inspect.signature(getattr(sail_mega_moe, name)).parameters
            self.assertEqual(tuple(generic), tuple(platform))
            for key, parameter in generic.items():
                self.assertEqual(platform[key].default, parameter.default)

    def test_sail_rejects_unimplemented_cuda_options_before_dispatch(self):
        with use_mega_moe_backend(sail_mega_moe):
            for name, value in (
                ("inputs_staged", True),
                ("combine_epilogue", object()),
                ("min_reserved_num_sms", 2),
                ("routing_in_buffer", True),
            ):
                with (
                    self.subTest(option=name),
                    self.assertRaisesRegex(
                        ValueError, "TopK" if name == "routing_in_buffer" else name
                    ),
                ):
                    mega_moe.run_mega_routed_experts(
                        None,
                        None,
                        None,
                        None,
                        hidden_size=256,
                        intermediate_size=128,
                        top_k=1,
                        num_tokens=1,
                        **{name: value},
                    )
            self.deep_gemm.get_num_sms.assert_not_called()
            self.deep_gemm.set_num_sms.assert_not_called()

    def test_non_sail_model_factories_keep_native_and_gfx95_classes(self):
        from sglang.srt.models import kimi_k3, minimax_m3

        with (
            self._reject_sail_imports(),
            patch.object(kimi_k3, "_is_sail", False),
            patch.object(minimax_m3, "_is_gfx95_supported", False),
            patch.object(
                minimax_m3, "get_platform", return_value=SimpleNamespace(is_sail=False)
            ),
        ):
            self.assertIs(kimi_k3._get_kimi_k3_moe_cls(), kimi_k3.KimiK3MoE)
            self.assertIs(minimax_m3._get_minimax_m3_moe_cls(), minimax_m3.MiniMaxM3MoE)
        with (
            patch.object(minimax_m3, "_is_gfx95_supported", True),
            patch.object(minimax_m3, "_hip", create=True) as hip,
            patch.object(minimax_m3, "get_platform") as platform,
        ):
            self.assertIs(
                minimax_m3._get_minimax_m3_moe_cls(), hip.moe_cls.return_value
            )
            platform.assert_not_called()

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

    def test_sail_forward_counts_only_receives_owned_by_this_rank(self):
        group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
        x = torch.tensor([[3, 1, 2, 0], [0, 1, 3, 2]], dtype=torch.bfloat16)

        def topk(hidden, logits):
            weights, ids = torch.topk(logits, 2)
            recorder.on_select_experts(topk_ids=ids)
            return SimpleNamespace(topk_weights=weights.softmax(-1), topk_ids=ids)

        def dispatch(hidden, ids, weights, buf_x, sf, buf_ids, buf_weights, **kwargs):
            buf_x.copy_(hidden)
            buf_ids.copy_(ids)
            buf_weights.copy_(weights)

        def compute(y, l1, l2, buf, cumulative_local_expert_recv_stats, **kwargs):
            counts = torch.bincount(buf.topk_idx.flatten(), minlength=4).int()
            cumulative_local_expert_recv_stats.add_(counts[2:])
            y.copy_(buf.x * buf.topk_weights.sum(-1, keepdim=True))

        self.deep_gemm.mega_moe_pre_dispatch = dispatch
        self.deep_gemm.get_symm_buffer_for_mega_moe = lambda *args, **kw: (
            SimpleNamespace(
                x=torch.empty_like(x),
                x_sf=None,
                topk_idx=torch.empty(2, 2, dtype=torch.int64),
                topk_weights=torch.empty(2, 2),
            )
        )
        for sm, precision, kernel in (
            (89, "mxf4xmxf4", "fp4_fp4_mega_moe"),
            (89, "bf16xmxfp4", "bf16_fp4_mega_moe"),
            (89, "fp8xmxfp4", "fp8_fp4_mega_moe"),
            (89, "fp8xfp8", "fp8_fp8_mega_moe"),
            (80, "int8xint8", "int8_int8_mega_moe"),
        ):
            setattr(self.deep_gemm, kernel, compute)
            experts = SimpleNamespace(
                num_experts=4,
                _mega_moe_weights_built=True,
                _mega_moe_mma_type=precision,
                moe_runner_config=SimpleNamespace(swiglu_limit=None),
                w13_weight=None,
                w13_weight_scale=None,
                w2_weight=None,
                w2_weight_scale=None,
                mega_l1_weights=None,
                mega_l2_weights=None,
            )
            moe = SimpleNamespace(
                experts=experts,
                config=SimpleNamespace(
                    hidden_size=4, moe_intermediate_size=8, num_experts_per_tok=2
                ),
                mega_shared_l1_weights=None,
                num_fused_shared_experts=0,
                alt_stream=None,
                _forward_shared_experts=lambda hidden: None,
                gate=lambda hidden, forward_batch: hidden.float(),
                topk=topk,
                is_hash=False,
                routed_scaling_factor_fused_in_topk=True,
            )
            with (
                self.subTest(precision=precision),
                use_mega_moe_backend(sail_mega_moe),
                patch.object(sail_mega_moe, "_device_sm", sm),
                patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
                patch(
                    "sglang.srt.eplb.expert_distribution.get_device", return_value="cpu"
                ),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(torch.cuda, "current_stream", return_value=None),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False),
                record_mega_moe_counts(group, experts.num_experts) as recorder,
            ):
                for step in (1, 2):
                    torch.testing.assert_close(mega_moe.forward_mega_moe(moe, x), x)
                    self.assertEqual(
                        recorder.get_current_pass_count_buffer().tolist(),
                        [0, 0, 2 * step, step],
                    )
                with recorder.disable_this_region():
                    self.assertIsNone(sail_mega_moe._local_eplb_load_row(moe))
                moe.num_fused_shared_experts = 1
                self.assertIsNone(sail_mega_moe._local_eplb_load_row(moe))

    def test_hopper_mxfp4_uses_matching_buffer_and_relocatable_scales(self):
        with get_context().override_server_args(model_path="dummy"):
            experts = self._build_fused_moe()
        experts.w13_weight.data = torch.empty(2, 256, 256, dtype=torch.uint8)
        for name in ("w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
            setattr(
                experts, name, torch.nn.Parameter(torch.empty(0), requires_grad=False)
            )

        # Each packed expert carries a per-block scale and a secondary scale.
        def weights():
            return (
                torch.zeros(2, 1, 1, 8, dtype=torch.uint8),
                torch.zeros(2, 1, 1, dtype=torch.uint8),
                torch.ones(2),
            )

        dg = self.deep_gemm
        dg.get_symm_buffer_for_sm90_mega_moe = MagicMock()
        with (
            patch.object(mega_moe, "_device_sm", 90),
            patch.dict(sys.modules, {"deep_gemm": dg}),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
        ):
            with self.assertRaisesRegex(RuntimeError, "sgl-deep-gemm"):
                mega_moe.build_mega_moe_experts_weights(experts)
            dg.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock(
                return_value=(weights(), weights())
            )
            mega_moe.build_mega_moe_experts_weights(experts)
            self.assertTrue(mega_moe.is_mega_moe_experts_ready(experts))
            self._get_test_buffer(object())
            self.assertTrue(
                dg.get_symm_buffer_for_sm90_mega_moe.call_args.kwargs["use_fp8_fp4"]
            )

        # The views used by the kernel must follow in-place EPLB updates.
        with torch.no_grad():
            for param in experts.parameters():
                param[1].fill_(2)
        for layer in (experts.mega_l1_weights, experts.mega_l2_weights):
            for tensor in layer:
                self.assertTrue((tensor[1] == 2).all())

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
            stack.enter_context(use_mega_moe_backend(None))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            yield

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

    def test_sail_mega_gate_requires_compatible_vendor_api_and_decode_rows(self):
        """Require a compatible API, supported SM, and bounded decode/verify rows."""
        moe = self._mega_gate_moe()
        with (
            self._mega_gate_env(),
            use_mega_moe_backend(sail_mega_moe),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(4096),
        ):
            self.addCleanup(sail_mega_gate.is_available.cache_clear)
            for sm, vendor_fn, expected in (
                (88, self._mega_gate_reference, False),
                (90, self._mega_gate_reference, False),
                (89, lambda x, weight, top_k: None, False),
                (89, None, False),
                (89, self._mega_gate_reference, True),
            ):
                with (
                    self.subTest(sm=sm, vendor_fn=vendor_fn),
                    patch.object(sail_mega_gate, "_device_sm", sm),
                    patch("deep_gemm.bf16_mega_gate", vendor_fn),
                ):
                    sail_mega_gate.is_available.cache_clear()
                    self.assertEqual(
                        mega_gate_runtime.mega_gate_supported(moe), expected
                    )
            hidden = torch.zeros((2048, 256), dtype=torch.bfloat16)
            for mode, expected in (
                (ForwardMode.DECODE, True),
                (ForwardMode.TARGET_VERIFY, True),
                (ForwardMode.EXTEND, False),
                (ForwardMode.IDLE, False),
            ):
                with self.subTest(mode=mode):
                    self.assertEqual(
                        mega_gate_runtime.should_use_mega_gate(
                            moe, hidden, SimpleNamespace(forward_mode=mode)
                        ),
                        expected,
                    )
            decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            self.assertFalse(
                mega_gate_runtime.should_use_mega_gate(
                    moe, torch.zeros((2049, 256), dtype=torch.bfloat16), decode
                )
            )
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(16):
                self.assertFalse(
                    mega_gate_runtime.should_use_mega_gate(moe, hidden, decode)
                )

    def test_sail_mega_gate_fallback_logs_once_after_admission_or_routing(self):
        from sglang.srt.utils import log_utils

        moe = self._mega_gate_moe(hash_routing=True)
        moe.topk.routing_inputs = lambda: (None, None)
        hidden = torch.ones((2, 256), dtype=torch.bfloat16)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        idle = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        try_gate = sail_mega_gate.try_mega_gate
        self.addCleanup(log_utils.print_info_once.cache_clear)
        with (
            self._mega_gate_env(),
            use_mega_moe_backend(sail_mega_moe),
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
        ):
            log_utils.print_info_once.cache_clear()
            with self.assertNoLogs(log_utils.logger, level="INFO"):
                self.assertIsNone(try_gate(moe, hidden, idle, None))
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
                    self.assertIsNone(try_gate(moe, hidden, decode, None))
            for batch in (None, decode):
                # Hash routing without input IDs falls back after admission.
                log_utils.print_info_once.cache_clear()
                with (
                    self.subTest(batch=batch),
                    self.assertLogs(log_utils.logger, level="INFO") as log,
                ):
                    for _ in range(2):
                        self.assertIsNone(try_gate(moe, hidden, batch, None))
                self.assertEqual(len(log.output), 1)
                self.assertIn("MegaGate fallback", log.output[0])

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

    def test_shape_check_uses_pinned_fp8_fp4_alignment(self):
        # Packed SF groups need 128 elements, not a 16-byte token SF row.
        mega_moe.check_mega_moe_shapes(2048, 768, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(5120, 2304, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(2048, 736, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(2016, 768, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1536, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1024, "mxf4xmxf4")
        # 768 is a multiple of 256, so the NVFP4 (g16) rule accepts it.
        mega_moe.check_mega_moe_shapes(2048, 768, "nvfp4xnvfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(2048, 384, "nvfp4xnvfp4")

    def test_shape_check_preserves_relu2_and_sail_fp8_contracts(self):
        mega_moe.check_mega_moe_shapes(512, 256, "fp8xfp8", relu2=True)
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp8", relu2=True)
        from sglang.srt.hardware_backend.sail.quantization import fp8_mega_moe

        fp8_mega_moe.check_shapes(256, 128)
        with self.assertRaisesRegex(ValueError, "hidden_size divisible by 256"):
            fp8_mega_moe.check_shapes(128, 128)
        with use_mega_moe_backend(sail_mega_moe):
            with self.assertRaises(ValueError):
                mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp8")

    def test_shape_check_mxf4_takes_intermediate_multiples_of_128(self):
        # The MXFP4 intermediate SFs are MN-major like fp8xfp4's, so DeepSeek-V4.1-Flash's
        # 2304 (not a multiple of 512) is accepted; the input SF rows still need hidden % 512.
        mega_moe.check_mega_moe_shapes(5120, 2304, "mxf4xmxf4")
        mega_moe.check_mega_moe_shapes(512, 128, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(5120, 2240, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(4864, 2304, "mxf4xmxf4")

    def test_glm_mxfp4_shapes_pass_alignment_check(self):
        # GLM mxfp4 W4A4 checkpoints (verified against the on-disk configs):
        # GLM-5.3 (glm_moe_dsa): hidden 6144, moe_intermediate 2048, 256 experts.
        # GLM-5.3-Flash (glm5_next): hidden 4096, moe_intermediate 2048, 288 experts.
        for hidden, intermediate in ((6144, 2048), (4096, 2048)):
            mega_moe.check_mega_moe_shapes(hidden, intermediate, "mxf4xmxf4")

    def test_glm_megamoe_inheritance_chain(self):
        # GLM-5.3 (glm_moe_dsa) reuses the DeepseekV2 stack and GLM-5.3-Flash
        # aliases DeepseekV2MoE directly, so both inherit the megamoe forward
        # hook without model-side code. Guard against future refactors that
        # break this assumption.
        from sglang.srt.models import glm5_next as glm5_next_module
        from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM, DeepseekV2MoE
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM

        self.assertTrue(issubclass(GlmMoeDsaForCausalLM, DeepseekV2ForCausalLM))
        self.assertIs(
            getattr(glm5_next_module, "Glm5NextMoE", None)
            or getattr(glm5_next_module, "DeepseekV2MoE", None),
            DeepseekV2MoE,
        )
        self.assertTrue(
            hasattr(DeepseekV2MoE, "forward"),
            "mega hook lives in DeepseekV2MoE.forward",
        )

    def _fake_hit_moe(self, tag):
        experts = SimpleNamespace(
            num_experts=256,
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=True,
            _mega_moe_mma_type="mxf4xmxf4",
        )
        return SimpleNamespace(prefix=tag, experts=experts, n_shared_experts=1)

    def _reset_hit_marker(self):
        state = sail_mega_moe._mega_moe_hit_state()
        old = state["logged"]
        self.addCleanup(state.update, logged=old)
        state["logged"] = False

    def test_mega_moe_hit_marker_logs_once_for_all_layers(self):
        # The marker is one line per process (the first admitted batch is the
        # startup warmup), not one line per MoE layer.
        self._reset_hit_marker()
        with self.assertLogs("mega_moe", level="INFO") as captured:
            for tag in ("layers.0.mlp", "layers.1.mlp", "layers.2.mlp"):
                sail_mega_moe._log_mega_moe_hit(self._fake_hit_moe(tag))
        self.assertEqual(len(captured.output), 1, captured.output)
        self.assertEqual(captured.records[0].levelname, "INFO")
        self.assertIn("MEGA_MOE_HIT", captured.output[0])
        self.assertIn("layers.0.mlp", captured.output[0])
        self.assertIn("experts=256", captured.output[0])
        self.assertIn("mxf4xmxf4", captured.output[0])
        self.assertTrue(sail_mega_moe._mega_moe_hit_state()["logged"])

    def test_mega_moe_hit_marker_stays_silent_after_first_hit(self):
        self._reset_hit_marker()
        sail_mega_moe._mega_moe_hit_state()["logged"] = False
        with patch.object(sail_mega_moe._MEGA_HIT_LOGGER, "info") as info:
            sail_mega_moe._log_mega_moe_hit(self._fake_hit_moe("layers.0.mlp"))
            self.assertTrue(sail_mega_moe._mega_moe_hit_state()["logged"])
            self.assertEqual(info.call_count, 1)
            for tag in ("layers.1.mlp", "layers.2.mlp", "layers.3.mlp"):
                sail_mega_moe._log_mega_moe_hit(self._fake_hit_moe(tag))
            self.assertEqual(info.call_count, 1)

    def test_ppu_precision_uses_typed_pre_dispatch_and_matching_compute(self):
        for mma_type, vendor_mma_type, kernel_name in (
            ("mxf4xmxf4", "fp4xfp4", "fp4_fp4_mega_moe"),
            ("fp8xmxfp4", "fp8xfp4", "fp8_fp4_mega_moe"),
            ("bf16xmxfp4", "bf16xfp4", "bf16_fp4_mega_moe"),
        ):
            with self.subTest(mma_type=mma_type):
                deep_gemm = ModuleType("deep_gemm")
                deep_gemm.mega_moe_pre_dispatch = MagicMock()
                # This build exposes only the selected precision's compute API.
                selected_kernel = MagicMock()
                setattr(deep_gemm, kernel_name, selected_kernel)
                buffer = SimpleNamespace(
                    x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
                )
                experts = SimpleNamespace(
                    num_experts=8,
                    mega_l1_weights=object(),
                    mega_l2_weights=object(),
                    _mega_moe_nvfp4=False,
                )
                with (
                    patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
                    use_mega_moe_backend(sail_mega_moe),
                    patch.object(sail_mega_moe, "_device_sm", 89),
                    patch.object(
                        sail_mega_moe, "_mega_moe_mma_type", return_value=mma_type
                    ),
                    patch.object(
                        sail_mega_moe, "_get_mega_moe_symm_buffer", return_value=buffer
                    ),
                    patch.object(
                        sail_mega_moe,
                        "_configure_mega_moe_deep_gemm_num_sms",
                        return_value=nullcontext(),
                    ),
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
                        torch.zeros((1, 8), dtype=torch.bfloat16)[:, ::2],
                        torch.tensor([[0, 2, 1, 3]])[:, ::2],
                        torch.tensor([[0.5, 1.0, 0.5, 1.0]])[:, ::2],
                        hidden_size=4,
                        intermediate_size=8,
                        top_k=2,
                        num_tokens=1,
                    )

                self.assertEqual(out.shape, (1, 4))
                for actual, expected in zip(
                    deep_gemm.mega_moe_pre_dispatch.call_args.args[3:],
                    (buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights),
                    strict=True,
                ):
                    self.assertIs(actual, expected)
                staged_input, staged_ids, staged_weights = (
                    deep_gemm.mega_moe_pre_dispatch.call_args.args[:3]
                )
                self.assertEqual(staged_input.dtype, torch.bfloat16)
                self.assertEqual(staged_ids.dtype, torch.int64)
                self.assertEqual(staged_weights.dtype, torch.float32)
                for tensor in (staged_input, staged_ids, staged_weights):
                    self.assertTrue(tensor.is_contiguous())
                torch.testing.assert_close(staged_ids, torch.tensor([[0, 1]]))
                self.assertEqual(
                    deep_gemm.mega_moe_pre_dispatch.call_args.kwargs,
                    {"num_tokens": 1, "group_size": 32, "mma_type": vendor_mma_type},
                )
                self.assertNotIn(
                    "shared_l1_weights",
                    getattr(deep_gemm, kernel_name).call_args.kwargs,
                )
                for name in (
                    "fp4_fp4_mega_moe",
                    "fp8_fp4_mega_moe",
                    "bf16_fp4_mega_moe",
                ):
                    if name == kernel_name:
                        selected_kernel.assert_called_once()
                    else:
                        self.assertFalse(hasattr(deep_gemm, name))

    def test_sail_collective_keeps_empty_ranks_on_vendor_path(self):
        """Even an empty SM90-emulated PPU rank must join the vendor collective."""
        for precision, kernel_name in (
            ("mxf4xmxf4", "fp4_fp4_mega_moe"),
            ("fp8xmxfp4", "fp8_fp4_mega_moe"),
            ("bf16xmxfp4", "bf16_fp4_mega_moe"),
        ):
            with self.subTest(precision=precision):
                events = []

                def dispatch(x, ids, weights, *args, **kwargs):
                    self.assertEqual(ids.dtype, torch.int64)
                    self.assertEqual(weights.dtype, torch.float32)
                    self.assertEqual(ids.shape, (x.shape[0], 2))
                    events.append(("dispatch", x.shape[0]))

                def compute(y, l1, l2, buf, **kwargs):
                    self.assertNotEqual(y.data_ptr(), 0)
                    if events[-1] == ("dispatch", 0):
                        self.assertTrue((buf.topk_idx[0] == -1).all())
                        self.assertEqual(buf.topk_weights[0].count_nonzero().item(), 0)
                        self.assertEqual(buf.x[0].count_nonzero().item(), 0)
                    events.append(("compute", y.shape[0]))
                    y.fill_(7)

                deep_gemm = self.deep_gemm
                deep_gemm.mega_moe_pre_dispatch = dispatch
                setattr(deep_gemm, kernel_name, compute)
                experts = SimpleNamespace(
                    _mega_moe_nvfp4=False,
                    _mega_moe_mma_type=precision,
                    mega_l1_weights=object(),
                    mega_l2_weights=object(),
                )
                buf = SimpleNamespace(
                    x=torch.ones(2, 4),
                    x_sf=None,
                    topk_idx=torch.zeros(2, 2, dtype=torch.int64),
                    topk_weights=torch.ones(2, 2),
                )
                with (
                    patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
                    use_mega_moe_backend(sail_mega_moe),
                    patch.object(mega_moe, "_device_sm", 90),
                    patch.object(
                        mega_moe,
                        "mega_moe_pre_dispatch",
                        side_effect=AssertionError("SAIL must not run the CUDA JIT"),
                    ),
                ):
                    for num_tokens in (0, 2):
                        result = mega_moe.run_mega_routed_experts(
                            experts,
                            torch.zeros((num_tokens, 4), dtype=torch.bfloat16),
                            torch.zeros((num_tokens, 2), dtype=torch.int32),
                            torch.ones((num_tokens, 2)),
                            hidden_size=4,
                            intermediate_size=8,
                            top_k=2,
                            num_tokens=num_tokens,
                            buf=buf,
                        )
                        self.assertEqual(result.shape, (num_tokens, 4))
                        torch.testing.assert_close(result, torch.full_like(result, 7))
                self.assertEqual(
                    events,
                    [("dispatch", 0), ("compute", 1), ("dispatch", 2), ("compute", 2)],
                )

    def test_ppu_experts_ready_from_sm89(self):
        """Check device precision contracts for MXFP4 and channelwise FP8."""
        with use_mega_moe_backend(sail_mega_moe):
            for sm in (88, 89, 90):
                for precision in ("mxf4xmxf4", "fp8xmxfp4", "bf16xmxfp4", "fp8xfp8"):
                    with (
                        self.subTest(sm=sm, precision=precision),
                        patch.object(sail_mega_moe, "_device_sm", sm),
                    ):
                        experts = SimpleNamespace(
                            _mega_moe_weights_built=True,
                            _mega_moe_mma_type=precision,
                            _mega_moe_nvfp4=False,
                        )
                        self.assertEqual(
                            mega_moe.is_mega_moe_experts_ready(experts),
                            sm == 89 if precision == "fp8xfp8" else sm >= 89,
                        )
                        experts._mega_moe_weights_built = False
                        self.assertFalse(mega_moe.is_mega_moe_experts_ready(experts))

    def test_kimi_sail_preallocates_once_before_kv_sizing(self):
        from sglang.srt.hardware_backend.sail.moe import kimi_k3

        class Block(torch.nn.Module):
            allocate_mega_moe_buffer = kimi_k3.SailKimiK3MoE.allocate_mega_moe_buffer

        for enabled, cp_size in ((True, 1), (True, 2), (False, 1)):
            with (
                self.subTest(enabled=enabled, cp_size=cp_size),
                patch.object(
                    kimi_k3,
                    "get_parallel",
                    return_value=SimpleNamespace(attn_cp_size=cp_size),
                ),
            ):
                block = Block()
                block._use_mega_moe = enabled
                block.experts = SimpleNamespace(
                    _mega_moe_weights_built=enabled, _mega_moe_mma_type="mxf4xmxf4"
                )
                block._mega_moe_buffer = MagicMock()
                buffers = mega_moe._collect_mega_moe_buffers(block)
                if enabled and cp_size == 1:
                    block._mega_moe_buffer.assert_called_once_with()
                    buf = block._mega_moe_buffer.return_value
                    self.assertEqual(buffers, {id(buf): buf})
                else:
                    block._mega_moe_buffer.assert_not_called()
                    self.assertEqual(buffers, {})

    def test_kimi_mega_moe_keeps_routed_norm_separate_on_sail(self):
        """SAIL's combine kernel does not apply RMSNorm, so Kimi must still run it."""
        from sglang.srt.models import kimi_k3

        norm = SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16))
        for sail in (False, True):
            with self.subTest(sail=sail), patch.object(kimi_k3, "_is_sail", sail):
                moe = SimpleNamespace(
                    routed_expert_norm=norm,
                    experts=SimpleNamespace(
                        should_fuse_routed_scaling_factor_in_topk=True
                    ),
                )
                self.assertEqual(
                    kimi_k3._get_kimi_k3_moe_cls()._can_fuse_mega_moe_norm(moe),
                    not sail,
                )

    def test_kimi_sail_shared_tp_overlaps_front_and_latent_tail(self):
        """Shared collectives must be outside MegaMoE and independent of local GEMMs."""
        from sglang.srt.hardware_backend.sail.moe.kimi_k3 import SailKimiK3MoE

        # A wait makes a snapshot of the producer's queued work visible.
        class Stream(set):
            def wait_stream(self, other):
                self.update(other)

        main, side, comm = Stream(), Stream(), Stream()
        active = main
        dependencies = {}

        @contextmanager
        def stream_scope(stream):
            nonlocal active
            previous, active = active, stream
            try:
                yield
            finally:
                active = previous

        def stage(name, output):
            dependencies[name] = active.copy()
            active.add(name)
            return output

        def topk(x, logits, *, num_token_non_padded):
            return stage("topk", torch.arange(len(x)) < num_token_non_padded)

        def run_experts(x, mask, valid_token_count):
            torch.testing.assert_close(mask.sum(), valid_token_count)
            return stage("routed", x * mask[:, None])

        block = SimpleNamespace(
            _use_mega_moe=True,
            _sbo_shared_overlap=True,
            _shared_serial=False,
            _shared_experts_tp_comm=True,
            _shared_experts_tp1=False,
            _shared_comm_stream=comm,
            alt_stream=side,
            _gather_shared_expert_inputs=lambda x: stage("gather", x * 2),
            gate=lambda x: stage("gate", x),
            topk=topk,
            routed_expert_down_proj=lambda x: stage("down", (x, None)),
            _shared_mlp=lambda x: stage("shared", x + 1),
            _forward_mega_experts=run_experts,
            _reduce_scatter_shared_experts=lambda x, _: stage("scatter", x * 3),
            _reduce_latent=lambda x: stage("norm", x + 2),
            routed_expert_up_proj=lambda x: stage("up", (x * 4, None)),
        )
        with (
            patch.object(torch.cuda, "current_stream", return_value=main),
            patch.object(torch.cuda, "stream", stream_scope),
        ):
            output = SailKimiK3MoE._forward_unfused(
                block,
                torch.ones(2, 1),
                prefix_sum=None,
                valid_token_count=torch.tensor(1),
            )

        torch.testing.assert_close(output, torch.tensor([[21.0], [17.0]]))
        self.assertTrue(dependencies["down"].isdisjoint({"gate", "topk", "gather"}))
        self.assertNotIn("gather", dependencies["gate"])
        self.assertTrue({"down", "topk", "gather"} <= dependencies["routed"])
        self.assertIn("gather", dependencies["shared"])
        self.assertNotIn("shared", dependencies["routed"])
        self.assertTrue({"routed", "shared"} <= dependencies["scatter"])
        self.assertNotIn("scatter", dependencies["up"])
        self.assertNotIn("norm", dependencies["scatter"])
        self.assertIn("scatter", main)
        self.assertIn("shared", comm)
        self.assertIn("up", side)

    def test_kimi_k3_situ_selects_ppu_mma_api_without_changing_cuda_path(self):
        from sglang.srt.models.kimi_k3 import _get_kimi_k3_moe_cls

        buffer = SimpleNamespace(
            x=torch.ones(1, 4),
            x_sf=object(),
            topk_idx=torch.zeros(1, 2, dtype=torch.int32),
            topk_weights=torch.ones(1, 2),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            moe_runner_config=SimpleNamespace(
                gemm1_alpha=3.0,
                gemm1_clamp_limit=17.0,
            ),
            should_fuse_routed_scaling_factor_in_topk=True,
        )
        owner = SimpleNamespace(
            experts=experts,
            _mega_top_k=2,
            moe_hidden_size=4,
            _mega_intermediate_size=8,
        )
        topk_output = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]], dtype=torch.int32),
            topk_weights=torch.tensor([[0.6, 0.4]]),
        )

        for ppu, mma_type, num_tokens in (
            (True, "mxf4xmxf4", 1),
            (True, "fp8xmxfp4", 1),
            (True, "bf16xmxfp4", 1),
            (True, "mxf4xmxf4", 0),
            (True, "fp8xmxfp4", 0),
            (True, "bf16xmxfp4", 0),
            (False, "mxf4xmxf4", 1),
            (False, "fp8xfp4", 1),
            (False, "fp8xfp4", 0),
        ):
            with self.subTest(ppu=ppu, mma_type=mma_type, num_tokens=num_tokens):
                runtime = sail_mega_moe if ppu else mega_moe
                with patch("sglang.srt.models.kimi_k3._is_sail", ppu):
                    moe_cls = _get_kimi_k3_moe_cls()
                owner._mega_moe_buffer = moe_cls._mega_moe_buffer.__get__(owner)
                parallel_owner = sys.modules[moe_cls.__module__]
                deep_gemm = ModuleType("deep_gemm")
                deep_gemm.mega_moe_pre_dispatch = MagicMock()
                deep_gemm.fp4_fp4_mega_moe = MagicMock()
                deep_gemm.fp8_fp4_mega_moe = MagicMock()
                deep_gemm.bf16_fp4_mega_moe = MagicMock()
                with (
                    patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
                    nullcontext() if ppu else self._reject_sail_imports(),
                    patch.object(
                        runtime, "_mega_moe_mma_type", return_value=mma_type
                    ) as select_type,
                    patch.object(
                        runtime, "_get_mega_moe_symm_buffer", return_value=buffer
                    ) as get_buffer,
                    patch.object(
                        runtime,
                        "_configure_mega_moe_deep_gemm_num_sms",
                        return_value=nullcontext(),
                    ),
                    patch.object(
                        parallel_owner,
                        "get_parallel",
                        return_value=SimpleNamespace(
                            moe_ep_group=SimpleNamespace(device_group=object())
                        ),
                    ),
                    patch(
                        "sglang.kernels.ops.moe.dsv4.mega_moe_pre_dispatch"
                    ) as triton_dispatch,
                ):
                    result = moe_cls._forward_mega_experts(
                        owner,
                        torch.zeros((num_tokens, 4), dtype=torch.bfloat16),
                        topk_output,
                    )

                self.assertEqual(result.shape, (num_tokens, 4))
                self.assertEqual(select_type.call_args_list, [call(experts)] * 2)
                self.assertEqual(get_buffer.call_args.kwargs["mma_type"], mma_type)
                if ppu:
                    self.assertEqual(get_buffer.call_args.kwargs["activation"], "situ")
                else:
                    self.assertNotIn("activation", get_buffer.call_args.kwargs)
                if ppu:
                    dispatch_args = deep_gemm.mega_moe_pre_dispatch.call_args.args
                    self.assertEqual(dispatch_args[1].dtype, torch.int32)
                    for tensor in dispatch_args[:3]:
                        self.assertTrue(tensor.is_contiguous())
                    for actual, expected in zip(
                        dispatch_args[3:],
                        (buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights),
                        strict=True,
                    ):
                        self.assertIs(actual, expected)
                    self.assertEqual(
                        deep_gemm.mega_moe_pre_dispatch.call_args.kwargs,
                        {
                            "num_tokens": num_tokens,
                            "group_size": 32,
                            "mma_type": {
                                "mxf4xmxf4": "fp4xfp4",
                                "fp8xmxfp4": "fp8xfp4",
                                "bf16xmxfp4": "bf16xfp4",
                            }[mma_type],
                        },
                    )
                    triton_dispatch.assert_not_called()
                    kernel = {
                        "mxf4xmxf4": deep_gemm.fp4_fp4_mega_moe,
                        "fp8xmxfp4": deep_gemm.fp8_fp4_mega_moe,
                        "bf16xmxfp4": deep_gemm.bf16_fp4_mega_moe,
                    }[mma_type]
                    kernel.assert_called_once()
                    self.assertEqual(
                        kernel.call_args.args[0].shape, (max(num_tokens, 1), 4)
                    )
                    self.assertNotEqual(kernel.call_args.args[0].data_ptr(), 0)
                    if mma_type != "mxf4xmxf4":
                        self.assertNotIn("recipe", kernel.call_args.kwargs)
                    self.assertEqual(kernel.call_args.kwargs["situ_beta"], 3.0)
                    self.assertEqual(
                        kernel.call_args.kwargs["situ_linear_beta"],
                        17.0,
                    )
                else:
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

    def test_kimi_ppu_precision_masks_padded_rows_and_scales_routes_once(self):
        from sglang.srt.models.kimi_k3 import _get_kimi_k3_moe_cls

        routed_input = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [float("nan")] * 4],
            dtype=torch.bfloat16,
        )
        valid_token_count = torch.tensor(1)
        buffer = SimpleNamespace(
            x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
        )
        staged = {}

        def pre_dispatch(
            x,
            ids,
            weights,
            buf_x,
            buf_x_sf,
            buf_topk_idx,
            buf_topk_weights,
            num_tokens,
            group_size=32,
            mma_type="mxf4xmxf4",
        ):
            self.assertIs(buf_x, buffer.x)
            self.assertIs(buf_x_sf, buffer.x_sf)
            self.assertIs(buf_topk_idx, buffer.topk_idx)
            self.assertIs(buf_topk_weights, buffer.topk_weights)
            self.assertEqual(num_tokens, 3)
            self.assertEqual(group_size, 32)
            self.assertEqual(mma_type, expected_mma_type)
            self.assertEqual(ids.dtype, torch.int32)
            valid = int(valid_token_count)
            torch.testing.assert_close(x[:valid], routed_input[:valid])
            torch.testing.assert_close(ids[:valid], topk.topk_ids[:valid])
            torch.testing.assert_close(weights[:valid], topk.topk_weights[:valid])
            self.assertTrue((ids[valid:] == -1).all())
            self.assertEqual(x[valid:].count_nonzero().item(), 0)
            self.assertEqual(weights[valid:].count_nonzero().item(), 0)
            self.assertTrue(torch.isnan(topk.topk_weights[valid:]).all())
            staged.update(x=x, ids=ids, weights=weights)

        def kernel(y, l1, l2, buf, **kwargs):
            self.assertEqual(kwargs["activation"], "situ")
            self.assertEqual(kwargs["situ_beta"], 4.0)
            self.assertEqual(kwargs["situ_linear_beta"], 25.0)
            self.assertNotIn("activation_clamp", kwargs)
            # Exercise the caller's output mask even if the kernel skips a row.
            y.fill_(float("nan"))
            live = (staged["ids"] >= 0).any(dim=-1)
            y[live] = (
                staged["x"][live] * staged["weights"][live].sum(-1, keepdim=True)
            ).to(y.dtype)

        for mma_type in ("mxf4xmxf4", "fp8xmxfp4", "bf16xmxfp4"):
            expected_mma_type = {
                "mxf4xmxf4": "fp4xfp4",
                "fp8xmxfp4": "fp8xfp4",
                "bf16xmxfp4": "bf16xfp4",
            }[mma_type]
            for scale_in_topk in (False, True):
                with self.subTest(mma_type=mma_type, scale_in_topk=scale_in_topk):
                    experts = SimpleNamespace(
                        mega_l1_weights=object(),
                        mega_l2_weights=object(),
                        moe_runner_config=SimpleNamespace(
                            gemm1_alpha=4.0, gemm1_clamp_limit=25.0
                        ),
                        should_fuse_routed_scaling_factor_in_topk=scale_in_topk,
                    )
                    owner = SimpleNamespace(
                        experts=experts,
                        _mega_top_k=2,
                        _mega_intermediate_size=8,
                        moe_hidden_size=4,
                        _mega_moe_buffer=lambda: buffer,
                        routed_scaling_factor=2.0,
                    )
                    deep_gemm = ModuleType("deep_gemm")
                    deep_gemm.mega_moe_pre_dispatch = pre_dispatch
                    deep_gemm.fp4_fp4_mega_moe = kernel
                    deep_gemm.fp8_fp4_mega_moe = kernel
                    deep_gemm.bf16_fp4_mega_moe = kernel
                    with (
                        patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
                        patch("sglang.srt.models.kimi_k3._is_sail", True),
                        patch.object(
                            sail_mega_moe, "_mega_moe_mma_type", return_value=mma_type
                        ),
                        patch.object(
                            sail_mega_moe,
                            "_configure_mega_moe_deep_gemm_num_sms",
                            return_value=nullcontext(),
                        ),
                    ):
                        for valid in (1, 0, 2):
                            valid_token_count.fill_(valid)
                            ids = torch.tensor([[0, 1]] * 3, dtype=torch.int32)
                            ids[valid:] = -1
                            weights = torch.tensor(
                                [[0.25, 0.75]] * 3, dtype=torch.float32
                            ) * (2.0 if scale_in_topk else 1.0)
                            weights[valid:] = float("nan")
                            topk = SimpleNamespace(topk_ids=ids, topk_weights=weights)
                            actual = _get_kimi_k3_moe_cls()._forward_mega_experts(
                                owner,
                                routed_input,
                                topk,
                                valid_token_count=valid_token_count,
                            )
                            expected = torch.zeros_like(routed_input)
                            expected[:valid] = routed_input[:valid] * 2
                            torch.testing.assert_close(actual, expected)
                            self.assertTrue(torch.isnan(routed_input[2]).all())
                        with self.assertRaisesRegex(AssertionError, "unnormalized"):
                            _get_kimi_k3_moe_cls()._forward_mega_experts(
                                owner, routed_input, topk, fuse_norm=True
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

    @unittest.skipIf(
        is_sail(),
        "the PPU MegaMoE path takes per-layer MMA types and its own DeepGEMM APIs",
    )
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

    @unittest.skipIf(
        is_sail(),
        "the PPU MegaMoE path takes per-layer MMA types and its own DeepGEMM APIs",
    )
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
                return_value=SimpleNamespace(
                    quant_config={}, set_quant_config=MagicMock()
                ),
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


if __name__ == "__main__":
    unittest.main()
