"""A STANDALONE or multi-layer EAGLE draft is built with the MoE choices its
draft work then runs with: a STANDALONE draft with its own runner and
all-to-all backend, a multi-layer EAGLE draft with its own runner and the
target's all-to-all backend."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    draft_model_scope,
    model_role_scope,
)
from sglang.srt.layers.moe.utils import (
    current_moe_backends,
    initialize_moe_config,
)
from sglang.srt.runtime_context import (
    get_context,
    install_model_execution_configs,
)
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as multi_layer
from sglang.srt.speculative import standalone_worker_v2 as standalone
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _choices():
    seen = current_moe_backends()
    return (
        seen.runner_backend,
        seen.a2a_backend,
        seen.disable_fp4_allgather,
        seen.speculative_context,
    )


class _Built(Exception):
    """Stops a draft worker's constructor once its model would be built."""


class TestDraftBuildMatchesDraftWork(CustomTestCase):
    def _seed(self, algorithm, multi_layer_eagle):
        override = get_context().override_server_args(
            moe_runner_backend="triton",
            moe_a2a_backend="none",
            speculative_moe_runner_backend="cutlass",
            speculative_moe_a2a_backend="deepep",
            speculative_algorithm=algorithm,
            enable_multi_layer_eagle=multi_layer_eagle,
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
        # As the scheduler does: its own work describes the served model.
        self.enterContext(model_role_scope(ModelRole.TARGET))

    def _build(self, module, worker_cls):
        """The MoE choices a draft worker builds its draft model with."""
        built = {}

        def record_build(**kwargs):
            built["choices"] = _choices()
            raise _Built

        with (
            mock.patch.object(module, "TpModelWorker", side_effect=record_build),
            mock.patch.object(
                module, "resolve_draft_parallel_layout", return_value=None
            ),
            mock.patch.object(
                module, "draft_tp_context", lambda layout: contextlib.nullcontext()
            ),
            mock.patch.object(module, "draft_pp_context", contextlib.nullcontext),
            mock.patch.object(worker_cls, "_rebuild_topk1_chain_buffers"),
            self.assertRaises(_Built),
        ):
            worker_cls(
                server_args=None,
                gpu_id=0,
                nccl_port=0,
                target_worker=SimpleNamespace(
                    model_config=SimpleNamespace(vocab_size=8),
                    model_runner=SimpleNamespace(
                        model_config=SimpleNamespace(context_len=16)
                    ),
                ),
            )
        return built["choices"]

    def test_standalone_draft_is_built_with_what_it_runs_with(self):
        self._seed("STANDALONE", False)
        at_build = self._build(standalone, standalone.StandaloneDraftWorker)
        # Its captures and forwards are EagleDraftWorker's, in the draft scope.
        with draft_model_scope():
            at_run = _choices()
        self.assertEqual(at_build, at_run)
        self.assertEqual(at_build, _choices_of(build_moe_backends(ModelRole.DRAFT)))

    def test_multi_layer_eagle_draft_is_built_with_what_it_runs_with(self):
        self._seed("EAGLE", True)
        at_build = self._build(multi_layer, multi_layer.MultiLayerEagleDraftWorker)
        seen = {}

        def record(name, result=None):
            def call(*args, **kwargs):
                seen[name] = _choices()
                return result

            return call

        verify_input = SimpleNamespace(is_verify_input=lambda: True, iteration_ids=None)
        draft_worker = SimpleNamespace(
            last_draft_extend_staged=False,
            _draft_extend_for_prefill=record("draft_extend_for_prefill"),
            draft=record("draft", verify_input),
            _draft_extend_plan_for_decode=record("draft_extend_plan"),
            _draft_extend_for_decode=record("draft_extend_for_decode"),
        )
        target_output = SimpleNamespace(
            iteration_ids=None,
            logits_output=SimpleNamespace(hidden_states=None),
            next_token_ids=None,
            new_seq_lens=None,
        )
        worker = SimpleNamespace(
            draft_worker=draft_worker,
            target_worker=SimpleNamespace(
                forward_batch_generation=record("target", target_output)
            ),
            speculative_algorithm=SimpleNamespace(is_standalone=lambda: False),
            verify=record("verify", SimpleNamespace(new_seq_lens=None)),
        )
        prefill = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            is_extend_in_batch=True,
            seq_lens=None,
        )
        decode = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: False),
            is_extend_in_batch=False,
            spec_info=object(),
        )
        run = multi_layer.MultiLayerEagleWorkerV2.forward_batch_generation
        run(worker, prefill)
        run(worker, decode)

        target = _choices_of(build_moe_backends(ModelRole.TARGET))
        self.assertEqual(seen.pop("target"), target)
        self.assertEqual(seen.pop("verify"), target)
        for name, at_run in seen.items():
            with self.subTest(phase=name):
                self.assertEqual(at_run, at_build)
        self.assertEqual(at_build, _choices_of(build_moe_backends(ModelRole.DRAFT)))
        self.assertNotEqual(at_build, target)
        # Its own runner, and the target's all-to-all with its FP4-allgather and
        # workspace choices (--speculative-moe-a2a-backend does not apply).
        self.assertEqual(at_build[0].value, "cutlass")
        self.assertEqual(at_build[1:], target[1:])

    def test_registered_frozen_kv_algorithm_takes_both_draft_backends(self):
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo

        class _FrozenKvPlugin(CustomSpecAlgo):
            def is_frozen_kv_mtp(self):
                return True

        plugin = _FrozenKvPlugin("FROZEN_KV_TEST", lambda server_args: object)
        self.assertFalse(plugin.is_eagle())
        self.assertEqual(plugin.draft_builds_with_own_moe_backends(), (True, True))


class TestDraftGraphSetupFollowsTheDraftEntry(CustomTestCase):
    def test_sizing_and_autotune_see_the_backends_the_draft_runs_with(self):
        from sglang.srt.configs.model_execution import draft_moe_backend_names

        for algorithm, own in (("DFLASH", False), ("DSPARK", False), ("EAGLE", True)):
            with self.subTest(algorithm=algorithm):
                override = get_context().override_server_args(
                    moe_runner_backend="triton",
                    moe_a2a_backend="none",
                    speculative_moe_runner_backend="cutlass",
                    speculative_moe_a2a_backend="deepep",
                    speculative_algorithm=algorithm,
                )
                override.install()
                self.addCleanup(override.restore)
                initialize_moe_config()
                install_model_execution_configs(
                    {
                        role: ModelExecutionConfig(
                            moe_backends=build_moe_backends(role)
                        )
                        for role in (ModelRole.TARGET, ModelRole.DRAFT)
                    }
                )
                expected = ("cutlass", "deepep") if own else ("triton", "none")
                self.assertEqual(draft_moe_backend_names(), expected)
                override.restore()


class TestRunnerSelectsItsModelsMoeChoices(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            moe_runner_backend="triton",
            moe_a2a_backend="none",
            speculative_moe_runner_backend="cutlass",
            speculative_moe_a2a_backend="deepep",
            speculative_algorithm="EAGLE",
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        self.entries = {
            role: build_moe_backends(role)
            for role in (ModelRole.TARGET, ModelRole.DRAFT)
        }
        install_model_execution_configs(
            {
                role: ModelExecutionConfig(moe_backends=backends)
                for role, backends in self.entries.items()
            }
        )
        self.enterContext(model_role_scope(ModelRole.TARGET))

    @staticmethod
    def _runner(*, is_draft_worker):
        from sglang.srt.model_executor.model_runner import ModelRunner

        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = is_draft_worker
        runner.model = SimpleNamespace()
        return runner

    def test_each_runner_selects_its_roles_choices_and_restores(self):
        target = self._runner(is_draft_worker=False)
        draft = self._runner(is_draft_worker=True)
        ambient = current_moe_backends()
        with target.model_context():
            self.assertIs(current_moe_backends(), self.entries[ModelRole.TARGET])
            with draft.model_context():
                self.assertIs(current_moe_backends(), self.entries[ModelRole.DRAFT])
            self.assertIs(current_moe_backends(), self.entries[ModelRole.TARGET])
        self.assertEqual(current_moe_backends(), ambient)
        with self.assertRaisesRegex(RuntimeError, "draft forward failed"):
            with draft.model_context():
                raise RuntimeError("draft forward failed")
        self.assertEqual(current_moe_backends(), ambient)


class TestDraftExtendStaging(CustomTestCase):
    def test_no_staging_while_a_canary_checks_any_runner(self):
        """Staged draft-extend metadata makes the target's read-done event the
        scheduler's last fence, but each draft step's KV canary reads the
        request table in its draft extend after it: with a canary on any
        runner, nothing is staged and the barrier stays coarse."""
        staged = []
        worker = multi_layer.MultiLayerEagleDraftWorker.__new__(
            multi_layer.MultiLayerEagleDraftWorker
        )
        worker.cuda_graph_runner_for_draft_extend = SimpleNamespace(
            require_mlp_tp_gather=False,
            max_bs=8,
            disable_padding=False,
            capture_bs=[1, 2],
            stage_shared_reads=lambda **kwargs: staged.append(kwargs),
        )
        worker.draft_extend_attn_backend_list = [
            SimpleNamespace(
                supports_draft_extend_metadata_staging=True,
                draft_extend_metadata_captured_in_graph=lambda: False,
            )
        ]
        worker.topk = 1
        worker.speculative_num_draft_tokens = 4
        worker._compute_boundary_kv_locs_positions = lambda batch: (
            torch.zeros(8, dtype=torch.int64),
            None,
        )
        target = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(
                in_graph_metadata_prep_done=object()
            ),
            canary_manager=None,
        )
        worker.target_worker = SimpleNamespace(model_runner=target)
        worker.draft_runner_list = [
            SimpleNamespace(
                canary_manager=None,
                runner_ids=SimpleNamespace(
                    is_translating=False, plan=lambda **kwargs: None
                ),
            )
            for _ in range(3)
        ]
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            seq_lens=torch.tensor([3, 4]),
            req_pool_indices=torch.tensor([1, 2]),
        )
        self.assertTrue(worker._draft_extend_plan_for_decode(batch))
        self.assertEqual(len(staged), 1)
        for runner in (target, *worker.draft_runner_list):
            with self.subTest(runner=runner):
                staged.clear()
                runner.canary_manager = object()
                self.assertFalse(worker._draft_extend_plan_for_decode(batch))
                self.assertEqual(staged, [])
                runner.canary_manager = None


def _choices_of(backends):
    return (
        backends.runner_backend,
        backends.a2a_backend,
        backends.disable_fp4_allgather,
        backends.speculative_context,
    )


if __name__ == "__main__":
    unittest.main()
