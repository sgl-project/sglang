import logging
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.kernels.plugin_kernels.npu.spec import (
    Decline,
    MegakernelSpec,
    PreparationView,
)
from sglang.srt.kernel_plugins import npu
from sglang.srt.kernel_plugins.npu.binding import install_megakernels
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_LOG = "sglang.srt.kernel_plugins.npu.binding"


class TestInstallMegakernels(unittest.TestCase):
    def _runner(self, name="GlmMoeDsaForCausalLM", draft=False):
        return NS(
            server_args=NS(speculative_num_steps=3, speculative_num_draft_tokens=4),
            model=type(name, (), {})(),
            is_draft_worker=draft,
            runner_ids=NS(is_translating=False),
            token_to_kv_pool=object(),
            token_to_kv_pool_allocator=NS(hands_out_virtual_ids=False),
        )

    def _install(self, runner, prepare, *, role="target", peers=None, world=1):
        spec = MegakernelSpec(role, prepare)

        def gather(ranks, signature, group=None):
            ranks[:] = [signature] if peers is None else peers(signature)

        with (
            patch(
                "sglang.srt.kernel_plugins.npu.binding.find_spec",
                return_value=spec,
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.get_parallel",
                return_value=NS(tp_group=NS(cpu_group="cpu")),
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.dist.get_world_size",
                return_value=world,
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.dist.all_gather_object",
                side_effect=gather,
            ),
        ):
            return install_megakernels(runner)

    def test_prepare_receives_model_kv_pool_and_resolved_config(self):
        for role, name in (
            ("target", "GlmMoeDsaForCausalLM"),
            ("nextn", "GlmMoeDsaForCausalLMNextN"),
        ):
            for translating, virtual_ids, physical_slots in (
                (False, False, True),
                (True, False, False),
                (False, True, False),
            ):
                with self.subTest(
                    role=role, translating=translating, virtual_ids=virtual_ids
                ):
                    runner = self._runner(name=name, draft=role == "nextn")
                    runner.runner_ids.is_translating = translating
                    runner.token_to_kv_pool_allocator.hands_out_virtual_ids = (
                        virtual_ids
                    )
                    runner.server_args._resolved_overrides = [
                        ("test", {"speculative_num_steps": 5})
                    ]
                    binding = NS(role=role, draft_mode="fused", build=Mock())
                    prepare = Mock(
                        return_value=(
                            binding if physical_slots else Decline("virtual slots")
                        )
                    )

                    result = self._install(runner, prepare, role=role)

                    prepare.assert_called_once()
                    resources, cfg = prepare.call_args.args
                    self.assertIsInstance(resources, PreparationView)
                    self.assertIs(resources.model, runner.model)
                    self.assertIs(resources.token_to_kv_pool, runner.token_to_kv_pool)
                    self.assertIs(resources.physical_slots, physical_slots)
                    self.assertEqual(cfg.speculative_num_steps, 5)
                    if physical_slots:
                        self.assertIs(result, binding)
                        binding.build.assert_called_once_with(runner.model)
                    else:
                        self.assertIsNone(result)
                        binding.build.assert_not_called()

    def test_disabled_or_non_npu_skips_installation(self):
        for device, enabled in (("npu", False), ("cuda", True), ("cpu", True)):
            runner = NS(device=device)
            with (
                self.subTest(device=device),
                patch.object(npu, "get_exec") as get_exec,
                patch(f"{_LOG}.install_megakernels") as install,
            ):
                get_exec.return_value.kernel.enable_npu_megakernel = enabled
                npu.install_npu_megakernel(runner)
                install.assert_not_called()
                self.assertFalse(hasattr(runner, "npu_binding"))

    def test_peer_decline_prevents_local_build(self):
        binding = NS(role="target", draft_mode="stepwise", build=Mock())
        result = self._install(
            self._runner(),
            Mock(return_value=binding),
            peers=lambda local: [local, (None, None, Decline("layout", expected=True))],
            world=2,
        )
        self.assertIsNone(result)
        binding.build.assert_not_called()

    def test_build_failure_propagates(self):
        binding = NS(
            role="target",
            draft_mode="stepwise",
            build=Mock(side_effect=RuntimeError("build failed")),
        )
        with self.assertRaisesRegex(RuntimeError, "build failed"):
            self._install(self._runner(), Mock(return_value=binding))
        binding.build.assert_called_once()

    def test_expected_decline_logs_info_without_reading_the_text(self):
        declined = Decline("nextn: fused draft is off", expected=True)
        with self.assertLogs(_LOG, level="INFO") as logs:
            result = self._install(
                self._runner(name="GlmMoeDsaForCausalLMNextN", draft=True),
                lambda resources, cfg: declined,
                role="nextn",
            )
        self.assertIsNone(result)
        self.assertEqual(logs.records[0].levelno, logging.INFO)
        self.assertIn("fused draft is off", logs.output[0])
        self.assertNotIn("draft mode is native", logs.output[0])

    def test_non_binding_return_is_an_unexpected_decline(self):
        with self.assertLogs(_LOG, level="WARNING") as logs:
            result = self._install(self._runner(), lambda resources, cfg: object())
        self.assertIsNone(result)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)

    def test_phrase_does_not_make_a_refusal_expected(self):
        declined = Decline("target: draft mode is native", expected=False)
        with self.assertLogs(_LOG, level="WARNING") as logs:
            result = self._install(self._runner(), lambda resources, cfg: declined)
        self.assertIsNone(result)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)

    def test_missing_spec_and_role_mismatch_warn(self):
        with (
            patch(
                "sglang.srt.kernel_plugins.npu.binding.find_spec",
                return_value=None,
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.resolved_view",
                side_effect=lambda args: args,
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.get_parallel",
                return_value=NS(tp_group=NS(cpu_group="cpu")),
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.dist.get_world_size",
                return_value=1,
            ),
            patch(
                "sglang.srt.kernel_plugins.npu.binding.dist.all_gather_object",
                side_effect=lambda ranks, signature, group=None: ranks.__setitem__(
                    slice(None), [signature]
                ),
            ),
            self.assertLogs(_LOG, level="WARNING") as logs,
        ):
            self.assertIsNone(install_megakernels(self._runner()))
        self.assertIn("no megakernel spec", logs.output[0])

        with self.assertLogs(_LOG, level="WARNING") as logs:
            self.assertIsNone(
                self._install(self._runner(), lambda resources, cfg: None, role="nextn")
            )
        self.assertIn("does not match", logs.output[0])

    def test_binding_role_mismatch_fails_before_build(self):
        for role, returned in (("target", "nextn"), ("nextn", "target")):
            with self.subTest(role=role):
                binding = NS(role=returned, draft_mode="stepwise", build=Mock())
                with self.assertRaisesRegex(RuntimeError, "binding role"):
                    self._install(
                        self._runner(draft=role == "nextn"),
                        Mock(return_value=binding),
                        role=role,
                    )
                binding.build.assert_not_called()

    def test_prepare_exception_fails_preflight(self):
        def prepare(resources, cfg):
            raise ValueError("pool layout")

        with self.assertRaisesRegex(RuntimeError, "preflight failed"):
            self._install(self._runner(), prepare)

    def test_peer_disagreement_fails_preflight(self):
        npu_binding = NS(role="target", draft_mode="fused", build=Mock())

        def peers(signature):
            identity, error, decline = signature
            other = (identity[0], "nextn", *identity[2:])
            return [signature, (other, error, decline)]

        with self.assertRaisesRegex(RuntimeError, "preflight failed"):
            self._install(
                self._runner(),
                lambda resources, cfg: npu_binding,
                peers=peers,
                world=2,
            )

    def test_peer_error_fails_preflight(self):
        npu_binding = NS(role="target", draft_mode="fused", build=Mock())

        def peers(signature):
            bad = (None, "RuntimeError: boom", None)
            return [signature, bad]

        with self.assertRaisesRegex(RuntimeError, "boom"):
            self._install(
                self._runner(),
                lambda resources, cfg: npu_binding,
                peers=peers,
                world=2,
            )

    def test_peer_draft_mode_disagreement_fails_before_build(self):
        architecture = "GlmMoeDsaForCausalLMNextN"
        runner = self._runner(name=architecture, draft=True)
        binding = NS(role="nextn", draft_mode="fused", build=Mock())
        local_signature = (architecture, "nextn", "fused", 3, 4)
        peer_signature = (architecture, "nextn", "stepwise", 3, 4)

        def peers(local):
            self.assertEqual(local, (local_signature, None, None))
            return [local, (peer_signature, None, None)]

        with self.assertRaisesRegex(RuntimeError, "preflight failed"):
            self._install(
                runner, Mock(return_value=binding), role="nextn", peers=peers, world=2
            )
        binding.build.assert_not_called()


class TestKernelPluginStartup(unittest.TestCase):
    def _init_plugins(self, target, spec_worker=None, *, is_npu=True, enabled=True):
        from sglang.srt.managers import scheduler

        worker = NS(tp_worker=NS(model_runner=target), spec_worker=spec_worker)
        with (
            patch.object(scheduler, "_is_npu", is_npu),
            patch.object(scheduler, "get_exec") as get_exec,
        ):
            get_exec.return_value.kernel.enable_npu_megakernel = enabled
            scheduler.Scheduler.init_kernel_plugins(worker)

    def test_disabled_or_non_npu_skips_workers(self):
        target, spec_worker = Mock(), Mock()
        self._init_plugins(target, spec_worker, is_npu=False)
        self._init_plugins(target, spec_worker, enabled=False)
        target.init_kernel_plugins.assert_not_called()
        spec_worker.draft_model_runners.assert_not_called()

    def test_target_without_draft_runners(self):
        for spec_worker in (None, NS(draft_model_runners=lambda: ())):
            target = Mock()
            self._init_plugins(target, spec_worker)
            target.init_kernel_plugins.assert_called_once_with()

    def test_target_before_all_draft_runners(self):
        calls = []
        target = NS(init_kernel_plugins=lambda: calls.append("target"))
        runners = (
            NS(init_kernel_plugins=lambda: calls.append("draft0")),
            NS(init_kernel_plugins=lambda: calls.append("draft1")),
        )
        self._init_plugins(target, NS(draft_model_runners=lambda: runners))
        self.assertEqual(calls, ["target", "draft0", "draft1"])


class TestDecodeBackend(unittest.TestCase):
    def test_provider_selection_and_native_fallback(self):
        from sglang.srt.model_executor.runner_backend import utils

        module = "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend"
        native = Mock()
        runner = NS(model_runner=NS(device="npu"))
        with (
            patch.dict(sys.modules, {module: NS(NPUCudaGraphBackend=native)}),
            patch.object(utils, "get_exec") as get_exec,
        ):
            get_exec.return_value.graph.cuda_graph_config = None
            get_exec.return_value.features.enable_memory_saver = False
            self.assertIs(utils.resolve_decode_backend(runner), native.return_value)

            provider = Mock(return_value=None)
            runner.model_runner.npu_binding = NS(graph_backend=provider)
            self.assertIs(utils.resolve_decode_backend(runner), native.return_value)
            provider.assert_called_once_with(runner, False)

            provider.return_value = object()
            self.assertIs(utils.resolve_decode_backend(runner), provider.return_value)
            provider.side_effect = RuntimeError("backend failed")
            with self.assertRaisesRegex(RuntimeError, "backend failed"):
                utils.resolve_decode_backend(runner)
            self.assertEqual(native.call_count, 2)


if __name__ == "__main__":
    unittest.main()
