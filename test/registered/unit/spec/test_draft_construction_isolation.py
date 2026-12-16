"""A model owns its shared-expert layout across construction and execution."""

import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import ModelExecutionConfig
from sglang.srt.layers.moe.utils import (
    current_moe_backends,
    get_num_fused_shared_experts,
    resolve_shared_experts_config,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _draft_build():
    """Build as the speculative draft: select the draft role's MoE choices."""
    from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
    from sglang.srt.runtime_context import get_model

    return get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))


class _AlwaysDisables:
    """A model class whose checkpoint can never fuse."""

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return "stand-in: this checkpoint cannot fuse."


class _NoGate:
    """A model family without an auto-disable gate: it follows the intent."""


class _FusesOne:
    """A family that fuses one shared expert as a routed slot unless vetoed."""

    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return None

    @staticmethod
    def num_fusable_shared_experts(hf_config):
        return 1


class _AlwaysDisablesButCountsOne(_FusesOne):
    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return "stand-in: this checkpoint cannot fuse."


class _CountsOneWithoutGate:
    @staticmethod
    def num_fusable_shared_experts(hf_config):
        return 1


class TestSharedExpertsModelScope(CustomTestCase):
    """Target/draft construction and execution must select the same fixed layout."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disable_shared_experts_fusion=False
        )
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _model_class():
        from sglang.srt.layers.moe.topk import TopK

        class Model(torch.nn.Module):
            @staticmethod
            def shared_experts_fusion_disable_reason(hf_config, quant_config):
                return "checkpoint veto" if hf_config.disabled else None

            @staticmethod
            def num_fusable_shared_experts(hf_config):
                return hf_config.count

            def __init__(self, config, quant_config):
                super().__init__()
                self.topk = TopK(top_k=2, layer_id=0)
                self.built_config = get_model().shared_experts
                if config.fail:
                    raise RuntimeError("construction failed")

            def forward(self, input_ids, positions, batch):
                # Reads both the current model view and the layout retained at build.
                return (
                    input_ids
                    + get_num_fused_shared_experts()
                    + self.topk.topk_config.num_shared_topk_slots
                )

        return Model

    def _layout(self, count, *, disabled=False):
        """The layout a role's entry carries for this checkpoint."""
        return resolve_shared_experts_config(
            self._model_class(),
            SimpleNamespace(count=count, disabled=disabled),
            None,
        )

    def _build(self, count, *, disabled=False, fail=False):
        """Construct the model as the loader does, under the current scope."""
        from sglang.srt.model_loader import loader

        with mock.patch.object(
            loader,
            "get_model_architecture",
            return_value=(self._model_class(), "Model"),
        ):
            return loader._initialize_model(
                SimpleNamespace(
                    hf_config=SimpleNamespace(count=count, disabled=disabled, fail=fail)
                ),
                SimpleNamespace(draft_model_idx=None),
            )

    def _runner(self, model, layout):
        runner = ModelRunner.__new__(ModelRunner)
        runner.model = model
        runner._unresolved_role_config = ModelExecutionConfig(shared_experts=layout)
        runner.device = "cpu"
        runner.attn_backend = None
        runner.decode_cuda_graph_runner = None
        runner.prefill_cuda_graph_runner = None
        runner.hisparse_coordinator = None
        runner.hisparse_hicache_buffer = None
        runner._prepare_eager_forward_batch = lambda batch: None
        runner._maybe_execute_deferred_mamba_cow_and_clear = lambda batch: None
        runner.eager_runner = SimpleNamespace(
            execute=lambda batch, pp_proxy_tensors: runner.model.forward(
                batch.input_ids, batch.positions, batch
            )
        )
        return runner

    def _built_runner(self, count, *, disabled=False):
        layout = self._layout(count, disabled=disabled)
        runner = self._runner(None, layout)
        with runner.model_context():
            runner.model = self._build(count, disabled=disabled)
        return runner, layout

    def _run(self, runner):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.tensor([3]),
            positions=None,
            moe_num_token_non_padded=None,
            moe_dp_real_rows=None,
            global_num_tokens_cpu=None,
        )
        return runner._forward_raw(batch, None).logits_output

    def test_loader_builds_under_the_selected_layout(self):
        """The loader resolves nothing: it builds with the layout in scope."""
        chosen = self._layout(2)
        with get_model().override(shared_experts=chosen):
            model = self._build(1, disabled=True)
        self.assertIs(model.built_config, chosen)
        self.assertIs(model.topk.topk_config.shared_experts, chosen)

    def test_build_and_alternating_runners_keep_their_own_layout(self):
        ambient = get_model().shared_experts
        target_runner, target_layout = self._built_runner(2)
        with _draft_build():
            draft_runner, draft_layout = self._built_runner(1, disabled=True)
        self.assertIs(get_model().shared_experts, ambient)
        for runner, layout in (
            (target_runner, target_layout),
            (draft_runner, draft_layout),
        ):
            self.assertIs(runner.model.built_config, layout)
            self.assertIs(runner.model.topk.topk_config.shared_experts, layout)
        for runner, expected in (
            (target_runner, 7),
            (draft_runner, 3),
            (target_runner, 7),
        ):
            self.assertEqual(self._run(runner).item(), expected)
            self.assertIs(get_model().shared_experts, ambient)

    def test_nested_build_and_execution_restore_on_failure(self):
        target_runner, target_layout = self._built_runner(1)
        with target_runner.model_context():
            failing = self._runner(None, self._layout(2))
            with self.assertRaisesRegex(RuntimeError, "construction failed"):
                with failing.model_context():
                    self._build(2, fail=True)
            self.assertIs(get_model().shared_experts, target_layout)
            draft_runner, _ = self._built_runner(1, disabled=True)
            with mock.patch.object(
                draft_runner.model,
                "forward",
                side_effect=RuntimeError("forward failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "forward failed"):
                    self._run(draft_runner)
            self.assertIs(get_model().shared_experts, target_layout)
            self.assertEqual(self._run(target_runner).item(), 5)

    def test_resolution_preserves_intent_and_requires_both_hooks(self):
        from sglang.srt.runtime_context import get_exec

        ambient = get_model().shared_experts
        for cls, disabled, count in (
            (_NoGate, False, 0),
            (_CountsOneWithoutGate, False, 0),
            (_AlwaysDisablesButCountsOne, True, 0),
            (_FusesOne, False, 1),
        ):
            with self.subTest(cls=cls.__name__):
                config = resolve_shared_experts_config(cls, SimpleNamespace(), None)
                self.assertEqual(
                    (config.fusion_disabled, config.num_fused_shared_experts),
                    (disabled, count),
                )
        with get_exec().moe.override(disable_shared_experts_fusion=True):
            config = resolve_shared_experts_config(_FusesOne, SimpleNamespace(), None)
            self.assertTrue(config.fusion_disabled)
            self.assertEqual(config.num_fused_shared_experts, 0)
        with get_exec().moe.override(enable_waterfill=True):
            fused = resolve_shared_experts_config(_FusesOne, SimpleNamespace(), None)
            unfused = resolve_shared_experts_config(
                _AlwaysDisablesButCountsOne, SimpleNamespace(), None
            )
            self.assertEqual(
                (fused.num_fused_shared_experts, fused.num_shared_topk_slots), (1, 0)
            )
            self.assertTrue(fused.use_waterfill)
            self.assertFalse(unfused.use_waterfill)
        self.assertFalse(get_exec().moe.disable_shared_experts_fusion)
        self.assertIs(get_model().shared_experts, ambient)

    def test_warmup_and_direct_capture_bind_the_runner_layout(self):
        from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
        from sglang.srt.model_executor.runner.base_runner import BaseRunner
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        model_runner, layout = self._built_runner(1)
        ambient = get_model().shared_experts
        for entry, body in (
            (BaseRunner.warmup, "_warmup"),
            (DecodeCudaGraphRunner.capture, "_capture"),
            (PrefillCudaGraphRunner.capture, "_capture"),
            (CPUGraphRunner.capture, "_capture"),
        ):
            observed = []

            def capture():
                observed.append(get_model().shared_experts)
                raise RuntimeError("capture failed")

            graph_runner = SimpleNamespace(model_runner=model_runner, **{body: capture})
            graph_runner.model_context = MethodType(
                BaseRunner.model_context, graph_runner
            )
            with self.subTest(entry=entry.__qualname__):
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    entry(graph_runner)
                self.assertEqual(observed, [layout])
                self.assertIs(get_model().shared_experts, ambient)


class TestDraftWeightUpdateRecord(CustomTestCase):
    def _seed(self, **fields):
        override = get_context().override_server_args(**fields)
        server_args = override.install()
        self.addCleanup(override.restore)
        return server_args

    def _update(self, *, is_draft_worker: bool):
        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = is_draft_worker
        runner.update_model_fields(
            object(),
            model_path="/new/checkpoint",
            load_format="auto",
            load_config=object(),
        )

    def test_a_target_update_is_recorded(self):
        self._seed()
        self._update(is_draft_worker=False)
        self.assertEqual(get_model().model_path, "/new/checkpoint")

    def test_a_draft_update_keeps_the_targets_record(self):
        seeded = self._seed()
        self._update(is_draft_worker=True)
        self.assertEqual(get_model().model_path, seeded.model_path)


class TestDraftBoundaryPolicy(unittest.TestCase):
    def test_scope_restores_target_policy_after_nested_failure(self):
        from sglang.srt.runtime_context import (
            get_exec,
            get_spec,
            publish,
            reset_context,
        )
        from sglang.srt.server_args import ServerArgs

        reset_context()
        try:
            publish(
                ServerArgs(
                    model_path="dummy",
                    boundary_reduction="rs+rsv",
                ),
                role="test",
            )
            self.assertEqual(get_exec().comm.boundary_reduction, "rs+rsv")
            with (
                get_spec().override(speculative_boundary_reduction="ar"),
                self.assertRaisesRegex(RuntimeError, "draft failed"),
            ):
                with _draft_build():
                    self.assertEqual(current_moe_backends().boundary_reduction, "ar")
                    with _draft_build():
                        self.assertEqual(
                            current_moe_backends().boundary_reduction, "ar"
                        )
                    # The operator's value is never rewritten.
                    self.assertEqual(get_exec().comm.boundary_reduction, "rs+rsv")
                    raise RuntimeError("draft failed")
            self.assertEqual(current_moe_backends().boundary_reduction, "rs+rsv")
        finally:
            reset_context()


if __name__ == "__main__":
    unittest.main()
