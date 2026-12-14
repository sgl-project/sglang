"""CPU regressions for routing and mode selection in eager Ascend paging."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.moe.paged_experts.executor import EagerExecutor
from sglang.srt.layers.moe.paged_experts.next_layer import NextLayerGate
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy
from sglang.srt.layers.moe.paged_experts.runners import CombiningContract
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _batch(mode):
    return forward_context(
        ForwardContext(attn_backend=None),
        forward_batch=SimpleNamespace(
            forward_mode=mode, moe_num_token_non_padded=None, moe_dp_real_rows=None
        ),
    )


class TestEagerNextLayer(unittest.TestCase):
    def test_same_input_decode_and_extend(self):
        gate = NextLayerGate(torch.eye(4, dtype=torch.bfloat16), 2, None)
        hidden = torch.tensor([[1, 8, 4, 2]], dtype=torch.bfloat16)
        counts = torch.tensor([1, 0, 0, 1, 0], dtype=torch.int32)
        for mode, predicted in (
            (ForwardMode.DECODE, [1, 2]),
            (ForwardMode.EXTEND, []),
            (ForwardMode.TARGET_VERIFY, []),
            (ForwardMode.IDLE, []),
        ):
            with self.subTest(mode=mode), _batch(mode):
                self.assertEqual(
                    gate.read_routes(hidden, counts), (counts.tolist(), predicted)
                )
        self.assertEqual(gate.read_routes(hidden, counts), (counts.tolist(), []))

    def test_demand_uses_real_routes_even_with_wrong_predictions(self):
        # Two compute rows plus one staging row. Each scalar weight is the expert ID.
        store = object.__new__(HostExpertStore)
        store.host = {"weight": torch.arange(6, dtype=torch.bfloat16)}
        ids = torch.tensor([[2, 3], [3, 4]], dtype=torch.int32)
        weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
        hidden = torch.ones((2, 1), dtype=torch.bfloat16)
        dispatch = StandardDispatchOutput(
            hidden, None, StandardTopKOutput(weights, ids, None)
        )
        expected = torch.tensor([[2.75], [3.5]], dtype=torch.bfloat16)
        for predict in (False, True):
            with self.subTest(predict=predict):
                events = []

                def combine(layer, dispatch_output):
                    events.append("compute")
                    topk = dispatch_output.topk_output
                    self.assertTrue(((topk.topk_ids >= 0) & (topk.topk_ids < 2)).all())
                    rows = layer.weight[topk.topk_ids.long()]
                    return SimpleNamespace(
                        hidden_states=(rows * topk.topk_weights).sum(1, keepdim=True)
                    )

                def executor():
                    layer = SimpleNamespace(weight=store.host["weight"][:3].clone())
                    ex = EagerExecutor(
                        base_method=SimpleNamespace(apply=combine),
                        store=store,
                        policy=LRUPolicy(2),
                        contract=CombiningContract(),
                        num_experts=6,
                        routed_scaling_factor=1.0,
                    )
                    # torch.cpu.Stream has no device kwarg. CPU copies complete synchronously.
                    with patch(
                        "sglang.srt.layers.moe.paged_experts.transfer._copy_streams",
                        return_value=(torch.cpu.Stream(), torch.cpu.Stream()),
                    ):
                        ex.enable_async(layer, 1)
                    self.addCleanup(ex.transfer.close)
                    return ex, layer

                current, layer = executor()
                target, next_layer = executor()
                if predict:
                    # Predict expert 5 for the next layer. Both layers really need 2, 3, 4.
                    gate_weight = torch.arange(6, dtype=torch.bfloat16).view(6, 1)
                    current.predict_next = NextLayerGate(gate_weight, 1, target)

                def prefetch(experts):
                    events.append("prefetch")
                    self.assertEqual(experts, [5, 5])
                    self.assertGreater(
                        current.transfer.snapshot()["demand_h2d_bytes"], 0
                    )
                    return target.transfer.prefetch(experts)

                with (
                    patch.object(target, "prefetch", side_effect=prefetch),
                    _batch(ForwardMode.DECODE),
                ):
                    self.assertTrue(
                        torch.equal(
                            current.run(layer, dispatch).hidden_states, expected
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            target.run(next_layer, dispatch).hidden_states, expected
                        )
                    )
                self.assertEqual(
                    events, (["prefetch"] if predict else []) + ["compute"] * 4
                )
                stats = target.transfer.snapshot()
                self.assertEqual(stats["demand_misses"], 3)
                self.assertEqual(stats["demand_h2d_bytes"], 3 * stats["page_bytes"])
                self.assertEqual(stats["prefetch_submitted"], int(predict))
                self.assertEqual(
                    stats["prefetch_h2d_bytes"], int(predict) * stats["page_bytes"]
                )
                self.assertEqual(stats["d2d_bytes"], 0)
                self.assertTrue(torch.equal(dispatch.topk_output.topk_ids, ids))
                self.assertTrue(torch.equal(dispatch.topk_output.topk_weights, weights))

    def test_ascend_runner_uses_active_prefix(self):
        from sglang.srt.hardware_backend.npu.moe.paged_experts import (
            AscendComputeSlots,
            AscendRunnerContract,
        )
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.paged_experts import method
        from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        layer = SimpleNamespace(
            w13_weight=torch.zeros(3, 4, 2, dtype=torch.bfloat16),
            w2_weight=torch.zeros(3, 2, 2, dtype=torch.bfloat16),
        )
        config = MoeRunnerConfig(num_experts=6, num_local_experts=6, layer=layer)
        base = MagicMock()
        base.runner.runner_backend = MoeRunnerBackend.ASCEND
        paged = method.PagedExpertsMoEMethod(
            base, UnquantizedFormat(), 6, 3, staging_slots=1
        )
        with (
            patch.object(method, "_loads_mapped_files", return_value=True),
            patch.object(method, "_host_rows", return_value=6),
            patch.object(
                method,
                "get_exec",
                return_value=SimpleNamespace(
                    deterministic=SimpleNamespace(enable_deterministic_inference=False)
                ),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.moe.paged_experts.cuda_graph_fully_disabled",
                return_value=True,
            ),
            patch.dict("os.environ", SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="1"),
        ):
            paged.create_moe_runner(layer, config)
        self.assertIsInstance(paged.contract, AscendRunnerContract)
        final = base.create_moe_runner.call_args.kwargs["moe_runner_config"]
        self.assertEqual((final.num_experts, final.num_local_experts), (2, 2))
        self.assertIs(final.layer, layer)
        self.assertFalse(final.no_combine)
        # CPU-only installs need not load the optional Ascend kernels to check the weight views.
        ascend_module = "sglang.srt.layers.moe.moe_runner.ascend"
        quant_module = sys.modules.get(
            ascend_module, SimpleNamespace(AscendQuantInfo=SimpleNamespace)
        )
        with patch.dict(sys.modules, {ascend_module: quant_module}):
            compute = AscendComputeSlots(base.runner, layer, 2)
        dispatch = object()
        compute.apply(layer, dispatch)
        actual_dispatch, weights = base.runner.run.call_args.args
        self.assertIs(actual_dispatch, dispatch)
        for name in ("w13_weight", "w2_weight"):
            table, view = getattr(layer, name), getattr(weights, name)
            self.assertEqual(table.shape[0], 3)
            self.assertEqual(view.shape[0], 2)
            self.assertEqual(view.data_ptr(), table.data_ptr())
        base.runner.runner_backend = MoeRunnerBackend.TRITON
        with self.assertRaisesRegex(RuntimeError, "require the Ascend MoE runner"):
            paged.create_moe_runner(layer, config)

    def test_ascend_rejects_unrepresentable_weights_and_graphs(self):
        from sglang.srt.hardware_backend.npu.moe import paged_experts as ascend
        from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat

        layer = SimpleNamespace(
            w13_weight=torch.zeros(3, dtype=torch.bfloat16),
            w2_weight=torch.zeros(3, dtype=torch.bfloat16),
        )
        contract = ascend.AscendRunnerContract()
        with self.assertRaisesRegex(RuntimeError, "unquantized BF16"):
            contract.check_layer(layer, object())
        with (
            patch.object(layer, "w2_weight", layer.w2_weight.float()),
            self.assertRaisesRegex(RuntimeError, "unquantized BF16"),
        ):
            contract.check_layer(layer, UnquantizedFormat())
        layer.w2_weight_bias = torch.zeros(3)
        with self.assertRaisesRegex(RuntimeError, "bias-free"):
            contract.check_layer(layer, UnquantizedFormat())
        config = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        for eager, problem in ((False, "eager execution"), (True, "ND weights")):
            with (
                self.subTest(eager=eager),
                patch.object(ascend, "cuda_graph_fully_disabled", return_value=eager),
                patch.dict("os.environ", SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="0"),
                self.assertRaisesRegex(RuntimeError, problem),
            ):
                contract.validate(config)

    def test_explicit_mode_argument_refusals(self):
        from sglang.srt.arg_groups import moe_hook

        base = dict(
            paged_experts_prefetch_mode="on-demand",
            enable_paged_experts=True,
            device="npu",
            moe_runner_backend="ascend",
            moe_a2a_backend="none",
            enable_torch_compile=False,
            speculative_algorithm=None,
            paged_experts_enable_disk=False,
            paged_experts_num_resident=32,
            paged_experts_staging_slots=2,
        )
        for key, value, reason in (
            ("enable_paged_experts", False, "enable-paged-experts"),
            ("device", "cuda", "device npu"),
            ("moe_runner_backend", "triton", "ascend runner"),
            ("moe_a2a_backend", "deepep", "a2a-backend none"),
            ("enable_torch_compile", True, "eager"),
            ("speculative_algorithm", "EAGLE", "non-speculative"),
            ("paged_experts_enable_disk", True, "disk tier off"),
            ("paged_experts_num_resident", None, "num-resident"),
            ("paged_experts_staging_slots", 0, "positive"),
        ):
            cfg = SimpleNamespace(**{**base, key: value})
            with (
                self.subTest(key=key),
                patch.object(moe_hook, "resolving_view", return_value=cfg),
                self.assertRaisesRegex(ValueError, reason),
            ):
                moe_hook.handle_moe_kernel_config(cfg)

    def test_clipped_slot_budget_and_topology(self):
        from sglang.srt.layers.moe.paged_experts import method
        from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat
        from sglang.srt.model_executor.cuda_graph_config import Backend

        layer = SimpleNamespace(
            num_local_experts=6, top_k=4, num_fused_shared_experts=0
        )
        cfg = SimpleNamespace(
            paged_experts_num_resident=32,
            paged_experts_prefetch_mode="next-layer",
            paged_experts_staging_slots=3,
            enable_eplb=False,
            enable_fused_moe_sum_all_reduce=False,
        )
        parallel = SimpleNamespace(tp_size=1, ep_size=1, pp_size=1, dp_size=1)
        with (
            patch.object(method, "get_exec", return_value=SimpleNamespace(moe=cfg)),
            patch.object(method, "format_for", return_value=UnquantizedFormat()),
            patch.object(method, "get_parallel", return_value=parallel),
            patch.object(
                method,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(method, "_load_format", return_value="safetensors"),
            patch.object(
                method,
                "check_cuda_graph_backend",
                side_effect=lambda phase, backend: backend == Backend.DISABLED,
            ),
            patch.object(method, "cuda_graph_fully_disabled", return_value=True),
        ):
            with self.assertRaisesRegex(
                ValueError, "resident count 6 minus staging count 3"
            ):
                method.make_for_layer(layer, object())
            cfg.paged_experts_staging_slots = 2
            self.assertEqual(method.make_for_layer(layer, object()).active_slots, 4)
            parallel.tp_size = 2
            with self.assertRaisesRegex(RuntimeError, "tp-size must be 1"):
                method.make_for_layer(layer, object())

    def test_startup_installs_only_selected_transfer_mode(self):
        from sglang.srt.arg_groups.fields.exec_ import ExecMoe
        from sglang.srt.layers.moe.paged_experts import next_layer, precopy
        from sglang.srt.model_executor.model_runner_components import (
            cuda_graph_setup as setup,
        )

        self.assertEqual(ExecMoe().paged_experts_prefetch_mode, "auto")
        for mode in ("auto", "on-demand", "next-layer"):
            runner = MagicMock(is_draft_worker=False, is_generation=False)
            runner.spec_algorithm.is_speculative.return_value = False
            moe = SimpleNamespace(
                enable_paged_experts=True, paged_experts_prefetch_mode=mode
            )
            with (
                self.subTest(mode=mode),
                patch.object(setup, "get_exec", return_value=SimpleNamespace(moe=moe)),
                patch.object(setup.GraphSharedOutput, "create_for_model_runner"),
                patch.object(setup, "EagerRunner"),
                patch.object(setup, "refresh_deep_gemm_layout_memory_budget"),
                patch.object(setup, "capture_prefill_graph"),
                patch.object(setup, "current_platform") as platform,
                patch.object(next_layer, "install") as prediction,
                patch.object(precopy, "install") as legacy,
            ):
                platform.capabilities.graph_capture = True
                setup.capture_cuda_graphs(model_runner=runner, finalize=False)
                self.assertEqual(prediction.call_count, int(mode == "next-layer"))
                self.assertEqual(legacy.call_count, int(mode == "auto"))


if __name__ == "__main__":
    unittest.main()
