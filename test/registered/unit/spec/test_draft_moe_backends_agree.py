"""A STANDALONE or multi-layer EAGLE draft is built with the MoE choices its
draft work then runs with: a STANDALONE draft with its own runner and
all-to-all backend, a multi-layer EAGLE draft with its own runner and the
target's all-to-all backend."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    draft_model_scope,
    model_execution_config,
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
from sglang.srt.speculative import draft_worker_common
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as multi_layer
from sglang.srt.speculative import spec_utils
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
            mock.patch.object(
                draft_worker_common,
                "_build_draft_model_config",
                return_value=SimpleNamespace(vocab_size=8),
            ),
            mock.patch.object(
                draft_worker_common,
                "_create_draft_model_runner",
                side_effect=record_build,
            ),
            mock.patch.object(
                module, "resolve_draft_parallel_layout", return_value=None
            ),
            mock.patch.object(
                spec_utils, "draft_tp_context", lambda layout: contextlib.nullcontext()
            ),
            mock.patch.object(spec_utils, "draft_pp_context", contextlib.nullcontext),
            mock.patch.object(
                eagle, "build_topk1_chain_buffers", return_value=(None, None)
            ),
            mock.patch.object(
                multi_layer, "build_topk1_chain_buffers", return_value=(None, None)
            ),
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
        at_build = self._build(standalone, standalone.StandaloneWorkerV2)
        # Its captures and forwards are EAGLEWorkerV2's, in the draft scope.
        with draft_model_scope():
            at_run = _choices()
        self.assertEqual(at_build, at_run)
        self.assertEqual(at_build, _choices_of(build_moe_backends(ModelRole.DRAFT)))

    def test_multi_layer_eagle_draft_is_built_with_what_it_runs_with(self):
        self._seed("EAGLE", True)
        at_build = self._build(multi_layer, multi_layer.MultiLayerEagleWorkerV2)
        seen = {}

        def record(name, result=None):
            def call(*args, **kwargs):
                seen[name] = _choices()
                return result

            return call

        verify_input = SimpleNamespace(is_verify_input=lambda: True, iteration_ids=None)
        target_output = SimpleNamespace(
            iteration_ids=None,
            logits_output=SimpleNamespace(hidden_states=None, mm_input_embeds=None),
            next_token_ids=None,
            new_seq_lens=None,
        )
        worker = SimpleNamespace(
            _wait_for_fused_hicache_load=lambda batch: None,
            last_draft_extend_staged=False,
            _draft_extend_for_prefill=record("draft_extend_for_prefill"),
            draft=record("draft", verify_input),
            _draft_extend_plan_for_decode=record("draft_extend_plan"),
            _draft_extend_for_decode=record("draft_extend_for_decode"),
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

        for algorithm, target, expected in (
            ("DFLASH", "triton", ("triton", "none")),
            ("DSPARK", "triton", ("triton", "none")),
            ("EAGLE", "triton", ("cutlass", "deepep")),
            ("DFLASH", "lora_marlin", ("cutlass", "none")),
            ("DSPARK", "lora_cutedsl", ("cutlass", "none")),
        ):
            with self.subTest(algorithm=algorithm, target=target):
                override = get_context().override_server_args(
                    moe_runner_backend=target,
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
        runner.execution_config = model_execution_config(runner.model_role)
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


def _choices_of(backends):
    return (
        backends.runner_backend,
        backends.a2a_backend,
        backends.disable_fp4_allgather,
        backends.speculative_context,
    )


if __name__ == "__main__":
    unittest.main()
