"""A runner's online weight update restores, loads and post-processes its
weights with the MoE choices its layers were built with, so a draft built with
its own MoE runner prepares reloaded weights for that runner."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
)
from sglang.srt.layers.moe.utils import (
    _fp4_allgather_disabled,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    initialize_moe_config,
    uses_speculative_a2a_workspace,
)
from sglang.srt.model_executor import model_runner as mr
from sglang.srt.model_executor.model_runner_components import (
    weight_updater as updater_module,
)
from sglang.srt.runtime_context import (
    ParallelContext,
    RuntimeContext,
    get_context,
    install_model_execution_configs,
    use_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (runner, all-to-all, FP4 allgather disabled, speculative workspace)
_TARGET_VIEW = ("triton", "none", False, False)
# A STANDALONE draft builds with its own runner and all-to-all backend.
_DRAFT_VIEW = ("cutlass", "none", True, True)


def _moe_view():
    return (
        get_moe_runner_backend().value,
        get_moe_a2a_backend().value,
        _fp4_allgather_disabled(),
        uses_speculative_a2a_workspace(),
    )


class TestWeightUpdateScope(CustomTestCase):
    def test_disk_source_is_checked_before_restore_and_keeps_its_first_tensor(self):
        """Lazy empty-checkpoint errors must precede storage restoration;
        checking the iterator must not consume the first valid weight."""
        for empty in (False, True):
            with self.subTest(empty=empty):
                _, updater = self._updater(False)
                updater = replace(
                    updater,
                    model_config=SimpleNamespace(model_path="old", dtype=torch.float32),
                )
                loader = mock.Mock(spec=updater_module.DefaultModelLoader)
                seen = []

                def weights(*args):
                    if empty:
                        raise ValueError("empty checkpoint")
                    yield "first", torch.ones(1)
                    yield "second", torch.ones(1)

                loader._get_weights_iterator.side_effect = weights
                loader.load_weights_and_postprocess.side_effect = (
                    lambda model, values, device: seen.extend(
                        name for name, _ in values
                    )
                )
                with (
                    mock.patch.object(updater_module, "assert_weight_cache_inactive"),
                    mock.patch.object(
                        updater_module,
                        "_unsupported_derived_weight_cache_error",
                        return_value=None,
                    ),
                    mock.patch.object(
                        updater_module, "get_available_gpu_memory", return_value=1.0
                    ),
                    mock.patch.object(
                        updater_module, "get_model_loader", return_value=loader
                    ),
                    mock.patch.object(updater_module, "_discard_pending_weight_halves"),
                    mock.patch.object(
                        updater_module.DefaultModelLoader.Source, "init_new"
                    ),
                    mock.patch.object(
                        updater_module.DefaultModelLoader,
                        "restore_weights_before_loading",
                    ) as restore,
                ):
                    success, _ = updater.update_weights_from_disk(
                        "checkpoint", "safetensors"
                    )
                self.assertEqual(success, not empty)
                self.assertEqual(restore.call_count, 0 if empty else 1)
                self.assertEqual(seen, [] if empty else ["first", "second"])

    def test_deferred_graph_recapture_reenters_the_owning_model_scope(self):
        """Moving recapture past load agreement must retain the target/draft
        MoE view used by the original in-loader recapture."""
        for is_draft, expected in ((False, _TARGET_VIEW), (True, _DRAFT_VIEW)):
            with self.subTest(is_draft=is_draft):
                _, updater = self._updater(is_draft)
                seen = []
                updater = replace(
                    updater,
                    device="cuda",
                    recapture_cuda_graph=lambda: seen.append(_moe_view()),
                )
                updater.recapture_cuda_graph_if_requested(False)
                self.assertEqual(seen, [])
                updater.recapture_cuda_graph_if_requested(True)
                self.assertEqual(seen, [expected])

    def setUp(self):
        enter_scope(self, use_context(RuntimeContext(ParallelContext())))
        override = get_context().override_server_args(
            moe_runner_backend="triton",
            moe_a2a_backend="none",
            speculative_moe_runner_backend="cutlass",
            speculative_algorithm="STANDALONE",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                role: ModelExecutionConfig(moe_backends=build_moe_backends(role))
                for role in (ModelRole.TARGET, ModelRole.DRAFT)
            }
        )

    def _updater(self, is_draft_worker):
        runner = mr.ModelRunner.__new__(mr.ModelRunner)
        runner.is_draft_worker = is_draft_worker
        runner.model = SimpleNamespace()
        return runner, updater_module.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: runner.model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: runner,
            weight_scope=runner.weight_update_scope,
        )

    def _session_runners(self, updater):
        seen = {}

        def record(name):
            def call(*args, **kwargs):
                seen[name] = _moe_view()

            return call

        loader = updater_module.DefaultModelLoader
        with (
            mock.patch.object(
                loader, "restore_weights_before_loading", record("restore")
            ),
            mock.patch.object(loader, "postprocess_weights", record("postprocess")),
            mock.patch.object(updater_module, "post_load_weights", record("post_load")),
            mock.patch.object(updater_module, "_discard_pending_weight_halves"),
            mock.patch.object(
                updater_module, "_unpaired_weight_halves_error", return_value=None
            ),
        ):
            updater.begin_weight_update()
            updater.end_weight_update(run_post_load=True)
        return seen

    def test_draft_update_post_processes_for_the_draft_choices(self):
        _, updater = self._updater(is_draft_worker=True)
        seen = self._session_runners(updater)
        self.assertEqual(
            seen,
            {
                "restore": _DRAFT_VIEW,
                "post_load": _DRAFT_VIEW,
                "postprocess": _DRAFT_VIEW,
            },
        )
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()

    def test_target_update_post_processes_for_the_target_choices(self):
        _, updater = self._updater(is_draft_worker=False)
        seen = self._session_runners(updater)
        self.assertEqual(
            seen,
            {
                "restore": _TARGET_VIEW,
                "post_load": _TARGET_VIEW,
                "postprocess": _TARGET_VIEW,
            },
        )

    def test_draft_tensor_update_loads_with_the_draft_choices(self):
        runner, updater = self._updater(is_draft_worker=True)
        seen = []
        runner.model = SimpleNamespace(
            load_weights=lambda named_tensors: seen.append(_moe_view())
        )
        with (
            mock.patch.object(
                updater_module,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            mock.patch.object(updater_module, "assert_weight_cache_inactive"),
            mock.patch.object(updater_module, "monkey_patch_torch_reductions"),
            mock.patch.object(updater_module, "_engine_rank", return_value=0),
            mock.patch.object(updater_module, "monkey_patch_torch_reductions"),
        ):
            ok, message = updater.update_weights_from_tensor(
                [("w", torch.zeros(1))], load_format=None
            )
        self.assertTrue(ok, message)
        self.assertEqual(seen, [_DRAFT_VIEW])
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()

    def test_a_failing_draft_update_restores_the_target_choices(self):
        _, updater = self._updater(is_draft_worker=True)
        failing = mock.Mock(side_effect=RuntimeError("restore failed"))
        with (
            mock.patch.object(
                updater_module.DefaultModelLoader,
                "restore_weights_before_loading",
                failing,
            ),
            mock.patch.object(updater_module, "_discard_pending_weight_halves"),
        ):
            with self.assertRaisesRegex(RuntimeError, "restore failed"):
                updater.begin_weight_update()
        failing.assert_called_once()
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()


if __name__ == "__main__":
    unittest.main()
