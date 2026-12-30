"""A runner's online weight update restores, loads and post-processes its
weights with the MoE choices its layers were built with, so a draft built with
its own MoE runner prepares reloaded weights for that runner."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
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
    get_parallel,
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
    def test_instanttensor_file_discovery_error_is_recoverable_before_entry(self):
        # File discovery precedes communicator creation and writes. A rejected
        # empty directory must return an error without restoring model storage.
        _, updater = self._updater(False)
        updater = replace(
            updater, model_config=SimpleNamespace(model_path="old", dtype=torch.float32)
        )
        loader = updater_module.DefaultModelLoader(
            updater_module.LoadConfig(load_format="instanttensor")
        )
        source = SimpleNamespace(
            model_or_path="empty",
            revision=None,
            fall_back_to_pt=False,
            allow_patterns_overrides=None,
            safetensors_index_file=None,
            model_config=None,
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
            mock.patch.object(updater_module, "get_model_loader", return_value=loader),
            mock.patch.object(updater_module, "prepare_instanttensor_load"),
            mock.patch.object(
                updater_module.DefaultModelLoader.Source,
                "init_new",
                return_value=source,
            ),
            mock.patch.object(
                loader,
                "_prepare_weights",
                side_effect=FileNotFoundError("empty checkpoint directory"),
            ),
            mock.patch.object(
                loader, "_get_weights_iterator", wraps=loader._get_weights_iterator
            ) as iterator,
            mock.patch.object(
                updater_module.DefaultModelLoader, "restore_weights_before_loading"
            ) as restore,
        ):
            success, message = updater.update_weights_from_disk(
                "empty", "instanttensor"
            )
        self.assertFalse(success)
        self.assertIn("empty checkpoint directory", message)
        self.assertEqual(updater.model_config.model_path, "old")
        iterator.assert_not_called()
        restore.assert_not_called()

    def test_disk_source_is_checked_before_restore_and_keeps_its_first_tensor(self):
        """Lazy empty-checkpoint errors must precede storage restoration;
        checking the iterator must not consume the first valid weight."""
        for empty, load_format in (
            (False, "safetensors"),
            (True, "safetensors"),
            (True, "instanttensor"),
            ("late", "instanttensor"),
        ):
            with self.subTest(empty=empty, load_format=load_format):
                _, updater = self._updater(False)
                updater = replace(
                    updater,
                    model_config=SimpleNamespace(model_path="old", dtype=torch.float32),
                )
                loader = mock.Mock(spec=updater_module.DefaultModelLoader)
                seen = []

                def get_loader(config, model_config):
                    loader.load_config = config
                    return loader

                def weights(*args, **kwargs):
                    if empty is True:
                        raise ValueError("empty checkpoint")
                    yield "first", torch.ones(1)
                    if empty == "late":
                        raise ValueError("empty checkpoint")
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
                        updater_module, "get_model_loader", side_effect=get_loader
                    ),
                    mock.patch.object(updater_module, "prepare_instanttensor_load"),
                    mock.patch.object(updater_module, "_discard_pending_weight_halves"),
                    mock.patch.object(
                        updater_module.DefaultModelLoader.Source, "init_new"
                    ),
                    mock.patch.object(
                        updater_module.DefaultModelLoader,
                        "restore_weights_before_loading",
                    ) as restore,
                ):
                    if load_format == "instanttensor":
                        # A peer may already be entering the distributed iterator;
                        # do not turn a local first-read exception into a load vote.
                        with self.assertRaisesRegex(ValueError, "empty checkpoint"):
                            updater.update_weights_from_disk("checkpoint", load_format)
                        success = False
                    else:
                        success, _ = updater.update_weights_from_disk(
                            "checkpoint", load_format
                        )
                self.assertEqual(success, not empty)
                self.assertEqual(restore.call_count, 0 if empty is True else 1)
                self.assertEqual(loader._get_weights_iterator.call_count, 1)
                self.assertEqual(
                    seen,
                    ["first"]
                    if empty == "late"
                    else []
                    if empty
                    else ["first", "second"],
                )

    def test_failed_disk_update_rolls_back_with_the_original_checkpoint_loader(self):
        """Preparation must preserve the old path and format: a failed new load
        must restore the original checkpoint rather than retrying the broken one."""
        for original_format in ("safetensors", "sharded_state"):
            with self.subTest(original_format=original_format):
                runner, updater = self._updater(False)
                runner.load_config = updater_module.LoadConfig(
                    load_format=original_format
                )
                updater = replace(
                    updater,
                    model_config=SimpleNamespace(model_path="old", dtype=torch.float32),
                )
                target = mock.Mock(spec=updater_module.DefaultModelLoader)
                original = mock.Mock(
                    spec=(
                        updater_module.ShardedStateLoader
                        if original_format == "sharded_state"
                        else updater_module.DefaultModelLoader
                    )
                )
                sources = []

                def select(config, model_config):
                    chosen = target if model_config.model_path == "broken" else original
                    chosen.load_config = config
                    return chosen

                def source(config, model):
                    sources.append(config.model_path)
                    return config.model_path

                target._get_weights_iterator.side_effect = lambda *args, **kw: iter(
                    [("weight", 2)]
                )
                target.load_weights_and_postprocess.side_effect = ValueError(
                    "broken weight"
                )
                restored = []
                if original_format != "sharded_state":
                    original._get_weights_iterator.side_effect = lambda *args, **kw: (
                        iter([("weight", 1)])
                    )
                    original.load_weights_and_postprocess.side_effect = (
                        lambda model, weights, device: restored.extend(weights)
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
                        updater_module, "get_model_loader", side_effect=select
                    ),
                    mock.patch.object(
                        updater_module.DefaultModelLoader.Source,
                        "init_new",
                        side_effect=source,
                    ),
                    mock.patch.object(updater_module, "_discard_pending_weight_halves"),
                    mock.patch.object(
                        updater_module.DefaultModelLoader,
                        "restore_weights_before_loading",
                    ),
                ):
                    success, message = updater.update_weights_from_disk(
                        "broken", "safetensors"
                    )
                self.assertFalse(success)
                self.assertIn("Rolled back to original weights", message)
                self.assertEqual(updater.model_config.model_path, "old")
                self.assertEqual(
                    original.load_config.load_format.value, original_format
                )
                if original_format == "sharded_state":
                    original.reload_weights.assert_called_once_with(
                        runner.model, updater.model_config
                    )
                    self.assertEqual(sources, ["broken"])
                else:
                    self.assertEqual(sources, ["broken", "old"])
                    self.assertEqual(restored, [("weight", 1)])
                self.assertIsNone(runner.model._weights_invalid_error)

    def test_successful_reload_becomes_the_next_rollback_checkpoint(self):
        """After A -> B succeeds, a partial C failure must restore B, for both
        target and draft runners; restoring A silently loses the accepted update."""
        for is_draft in (False, True):
            with self.subTest(is_draft=is_draft):

                def weights(config, path):
                    yield "weight", torch.tensor([{"A": 1.0, "B": 2.0, "C": 3.0}[path]])
                    if path == "C":
                        raise ValueError("corrupt later shard")

                runner, updater = self._disk_updater(weights, is_draft=is_draft)
                result = updater.update_weights_from_disk("B", "safetensors")
                self.assertTrue(result[0], result[1])
                self.assertEqual(runner.model.weight.item(), 2.0)
                success, message = updater.update_weights_from_disk("C", "safetensors")
                self.assertFalse(success)
                self.assertIn("Rolled back to original weights", message)
                self.assertEqual(runner.model.weight.item(), 2.0)
                self.assertEqual(updater.model_config.model_path, "B")
                self.assertIsNone(runner.model._weights_invalid_error)

    def test_disk_rollback_reads_distributed_checkpoints_without_collectives(self):
        """A rank failing after a write must restore locally: a peer can fail
        its first read and wait in outcome agreement without entering rollback."""
        for original_format, extra in (
            ("instanttensor", {"backend": "nccl"}),
            ("fastsafetensors", {"enable_gds": False}),
        ):
            with self.subTest(original_format=original_format):

                def weights(config, path):
                    if path == "A":
                        if config.load_format != updater_module.LoadFormat.SAFETENSORS:
                            raise RuntimeError("rollback entered a distributed loader")
                        self.assertIsNone(config.load_group)
                        self.assertEqual(config.model_loader_extra_config, {})
                    yield "weight", torch.tensor([1.0 if path == "A" else 3.0])
                    if path == "C":
                        raise ValueError("corrupt later shard")

                runner, updater = self._disk_updater(
                    weights, original_format=original_format, original_extra=extra
                )
                success, message = updater.update_weights_from_disk("C", "safetensors")
                self.assertFalse(success)
                self.assertIn("Rolled back to original weights", message)
                self.assertEqual(runner.model.weight.item(), 1.0)
                self.assertEqual(updater.model_config.model_path, "A")
                self.assertEqual(runner.load_config.load_format.value, original_format)
                self.assertIsNone(runner.model._weights_invalid_error)

    def _disk_updater(
        self,
        weights,
        *,
        is_draft=False,
        original_format="safetensors",
        original_extra=None,
    ):
        runner, updater = self._updater(is_draft)
        runner.model.weight = torch.tensor([1.0])
        runner.load_config = updater_module.LoadConfig(
            load_format=original_format, model_loader_extra_config=original_extra or {}
        )
        updater = replace(
            updater,
            model_config=SimpleNamespace(
                model_path="A", dtype=torch.float32, revision=None
            ),
            update_model_fields=runner.update_model_fields,
        )

        def apply(loader, model, iterator, device):
            for _, weight in iterator:
                model.weight.copy_(weight)

        def iterator(loader, source, **kwargs):
            yield from weights(loader.load_config, source.model_or_path)

        for patcher in (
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
                updater_module,
                "get_model_loader",
                side_effect=lambda config, model: updater_module.DefaultModelLoader(
                    config
                ),
            ),
            mock.patch.object(updater_module, "_discard_pending_weight_halves"),
            mock.patch.object(
                updater_module.DefaultModelLoader.Source,
                "init_new",
                side_effect=lambda config, model: (
                    updater_module.DefaultModelLoader.Source(
                        config.model_path, revision=None
                    )
                ),
            ),
            mock.patch.object(
                updater_module.DefaultModelLoader, "_get_weights_iterator", iterator
            ),
            mock.patch.object(
                updater_module.DefaultModelLoader, "restore_weights_before_loading"
            ),
            mock.patch.object(
                updater_module.DefaultModelLoader, "load_weights_and_postprocess", apply
            ),
            mock.patch.object(mr, "resolve_moe_skips_dp_pad_rows", return_value=False),
        ):
            self.enterContext(patcher)
        return runner, updater

    def test_single_rank_fast_shape_failure_restores_previous_checkpoint(self):
        """A single-rank FastSafetensors shape error has no peer to strand;
        it must restore the previous weights and leave the server recoverable."""

        def weights(config, path):
            yield (
                "weight",
                torch.tensor([1.0]) if path == "A" else torch.tensor([2.0, 3.0]),
            )

        runner, updater = self._disk_updater(weights)
        source = updater_module.DefaultModelLoader.Source("B", revision=None)
        resolved = updater_module.DefaultModelLoader.ResolvedSource(
            source=source,
            hf_folder="B",
            weight_files=("B/weight.safetensors",),
            use_safetensors=True,
        )
        with (
            mock.patch.object(
                updater_module,
                "prepare_fastsafetensors_load",
                return_value=(torch.device("cpu"), True),
            ),
            mock.patch.object(
                updater_module.DefaultModelLoader,
                "resolve_weight_source",
                return_value=resolved,
            ),
        ):
            success, message = updater.update_weights_from_disk("B", "fastsafetensors")
        self.assertFalse(success)
        self.assertIn("Rolled back to original weights", message)
        self.assertEqual(runner.model.weight.tolist(), [1.0])
        self.assertEqual(updater.model_config.model_path, "A")
        self.assertIsNone(runner.model._weights_invalid_error)

    def test_fast_preparation_rejects_a_pt_fallback_before_iterator_entry(self):
        """FastSafetensors must reject a directory resolved through the .pt
        fallback before admitting any rank to its native loader."""
        _, updater = self._disk_updater(lambda config, path: iter(()))
        validate = updater_module.prepare_fastsafetensors_load

        def prerequisites(files=()):
            # The CUDA boundary is outside this CPU source-format regression.
            return validate(files) if files else (torch.device("cpu"), True)

        with tempfile.TemporaryDirectory() as folder:
            torch.save({"weight": torch.ones(1)}, Path(folder) / "weights.pt")
            with mock.patch.object(
                updater_module,
                "prepare_fastsafetensors_load",
                side_effect=prerequisites,
            ):
                with self.assertRaisesRegex(ValueError, "safetensors"):
                    updater.prepare_weights_from_disk(folder, "fastsafetensors")
        self.assertEqual(updater.model_config.model_path, "A")

    def test_source_rejection_precedes_distributed_loader_admission(self):
        """A checkpoint schema refusal must be part of preparation, so a peer
        cannot enter its distributed iterator before learning of the refusal."""
        runner, updater = self._disk_updater(lambda config, path: iter(()))
        runner.model._validate_disk_weight_update_source = lambda path, revision: (
            "incompatible schema"
        )
        with self.assertRaisesRegex(ValueError, "incompatible schema"):
            updater.prepare_weights_from_disk("new", "safetensors")
        self.assertEqual(updater.model_config.model_path, "A")
        self.assertEqual(runner.model.weight.item(), 1.0)

    def test_disk_preparation_selects_the_loader_in_its_owning_model_scope(self):
        # Preparation runs directly from the scheduler, before update's model
        # scope. A draft must not prepare a loader with target execution choices.
        for is_draft in (False, True):
            with self.subTest(is_draft=is_draft):
                _, updater = self._updater(is_draft)
                updater = replace(
                    updater, model_config=SimpleNamespace(model_path="old")
                )
                target = mock.Mock(spec=updater_module.DefaultModelLoader)
                draft = mock.Mock(spec=updater_module.DefaultModelLoader)

                def select(config, model_config):
                    return draft if _moe_view() == _DRAFT_VIEW else target

                with mock.patch.object(
                    updater_module, "get_model_loader", side_effect=select
                ):
                    loader, _ = updater.prepare_weights_from_disk("new", "safetensors")
                self.assertIs(loader, draft if is_draft else target)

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
        enter_scope(
            self,
            get_parallel().override(
                tp_group=SimpleNamespace(
                    cpu_group=None, device_group=None, world_size=1
                )
            ),
        )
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
