"""Adaptive target resources must not inherit draft TP or MoE contexts, and every
tier must install the same kind of target backend that startup installs."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.model_executor.model_runner_components import (
    attention_backend_setup as setup,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _LeafBackend(AttentionBackend):
    """Records the workspace request its runner carried, as FlashInfer reads it."""

    def __init__(self, runner):
        super().__init__()
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.runner_ids = runner.runner_ids
        self.owns_workspace = runner.init_new_workspace


def _runner(*, is_draft_worker):
    runner = SimpleNamespace(
        device="cpu",
        is_draft_worker=is_draft_worker,
        draft_attention_backend=None,
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        model_config=SimpleNamespace(attention_arch=None),
        prefill_attention_backend_str="leaf",
        decode_attention_backend_str="leaf",
        token_to_kv_pool=object(),
        req_to_token_pool=object(),
        runner_ids=object(),
        init_new_workspace=False,
        decode_cuda_graph_runner=None,
    )
    runner._get_attention_backend = lambda init_new_workspace: (
        setup.get_attention_backend(
            model_runner=runner, init_new_workspace=init_new_workspace
        )
    )
    return runner


class TestEagleAdaptiveContext(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.active = []
        self.observed = []
        self.worker = object.__new__(eagle.EAGLEWorkerV2)
        worker = self.worker
        worker.speculative_num_steps = 5
        worker.speculative_num_draft_tokens = 6
        worker.device = "cpu"
        worker.gpu_id = 0
        worker._override_worker_state = lambda *args, **kwargs: self.scope(
            "worker_state"
        )
        worker.draft_runner = None
        worker.draft_parallel_layout = SimpleNamespace(tp_group=object())
        worker.init_attention_backend = Mock(
            side_effect=lambda: self.record("draft_backend")
        )
        worker._capture_cuda_graphs = Mock(
            side_effect=lambda: self.record("draft_graph")
        )
        worker.draft_attn_backend = object()
        worker.cuda_graph_runner = object()
        worker.draft_extend_attn_backend = object()
        worker.cuda_graph_runner_for_draft_extend = object()
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                init_new_workspace=False,
                attn_backend=object(),
                decode_cuda_graph_runner=object(),
                _get_attention_backend=Mock(
                    side_effect=lambda **kwargs: self.record("target_backend")
                ),
            )
        )
        worker.adaptive_controller = SimpleNamespace(
            register=Mock(),
            init_states=Mock(side_effect=self.build_states),
        )

    @contextlib.contextmanager
    def scope(self, name):
        self.active.append(name)
        try:
            yield
        finally:
            self.assertEqual(self.active.pop(), name)

    def record(self, phase, value=None):
        self.observed.append((phase, tuple(self.active)))
        return SimpleNamespace() if value is None else value

    def build_states(self, **kwargs):
        self.record("controller")
        self.worker.build_adaptive_runtime_state(0, 1, cuda_graph_bs=[16, 32, 48, 64])

    @contextlib.contextmanager
    def mocked_runtime(self):
        platform = SimpleNamespace(
            is_out_of_tree=Mock(return_value=False),
            capabilities=SimpleNamespace(graph_capture=True),
            get_graph_runner_cls=Mock(
                return_value=Mock(
                    side_effect=lambda *args, **kwargs: self.record("oot_target_graph")
                )
            ),
        )
        with (
            get_context().override_server_args(
                cuda_graph_bs_decode=[16, 32, 48, 64], disable_cuda_graph=False
            ),
            patch.object(
                spec_utils,
                "draft_pp_context",
                side_effect=lambda: self.scope("draft_pp"),
            ),
            patch.object(
                spec_utils,
                "draft_tp_context",
                side_effect=self.draft_tp_scope,
            ),
            patch.object(
                spec_utils,
                "draft_model_scope",
                side_effect=lambda: self.scope("draft_model"),
            ),
            patch.object(eagle, "get_available_gpu_memory", return_value=10.0),
            patch.object(
                graph_memory_usage, "get_available_gpu_memory", return_value=10.0
            ),
            patch.object(eagle, "check_cuda_graph_backend", return_value=False),
            patch.object(eagle, "_is_npu", False),
            patch.object(eagle, "current_platform", platform),
            patch.object(
                eagle,
                "DecodeCudaGraphRunner",
                side_effect=lambda *args, **kwargs: self.record("target_graph"),
            ),
            patch.object(eagle, "log_info_on_rank0"),
        ):
            yield platform

    def draft_tp_scope(self, layout):
        self.assertIs(layout, self.worker.draft_parallel_layout)
        return (
            self.scope("draft_tp")
            if layout.tp_group is not None
            else contextlib.nullcontext()
        )

    def test_only_draft_resources_use_draft_context(self):
        for separate_tp in (True, False):
            with self.subTest(separate_tp=separate_tp):
                self.observed.clear()
                self.worker.draft_parallel_layout = SimpleNamespace(
                    tp_group=object() if separate_tp else None
                )
                with self.mocked_runtime():
                    self.worker.init_cuda_graphs()
                draft_context = (
                    ("worker_state", "draft_pp")
                    + (("draft_tp",) if separate_tp else ())
                    + ("draft_model",)
                )
                self.assertEqual(
                    self.observed,
                    [
                        ("controller", ()),
                        ("draft_backend", draft_context),
                        ("draft_graph", draft_context),
                        ("target_backend", ("worker_state",)),
                        ("target_graph", ("worker_state",)),
                    ],
                )
                self.assertEqual(self.active, [])

    def test_failed_draft_capture_restores_context(self):
        self.worker._capture_cuda_graphs.side_effect = RuntimeError("capture failed")
        with (
            self.mocked_runtime(),
            self.assertRaisesRegex(RuntimeError, "capture failed"),
        ):
            self.worker.build_adaptive_runtime_state(0, 1)
        self.assertEqual(self.active, [])
        self.worker._target_worker.model_runner._get_attention_backend.assert_not_called()

    def build_tiers(self):
        """Startup at 3 steps, then the adaptive controller builds tiers 0 and 5."""
        worker = self.worker
        del worker._override_worker_state
        worker.speculative_num_steps, worker.speculative_num_draft_tokens = 3, 4
        worker.topk = 1
        worker.draft_runner = _runner(is_draft_worker=True)
        worker.draft_runner.attn_backend = worker.draft_extend_attn_backend
        worker.draft_runner.draft_attn_backend = worker.draft_attn_backend
        target = worker._target_worker.model_runner = _runner(is_draft_worker=False)
        target.attn_backend = setup.build_attention_backends(
            model_runner=target
        ).attn_backend
        target.decode_cuda_graph_runner = SimpleNamespace(
            attn_backend=target.attn_backend
        )
        policy = SimpleNamespace(
            candidate_steps=[0, 3, 5],
            set_cuda_graph_bs=lambda bs: None,
            cuda_graph_bs_for_step=lambda step: None,
        )
        controller = AdaptiveController(worker, policy)
        controller.register(
            eagle.SpecRuntimeState(
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                draft_attn_backend=worker.draft_attn_backend,
                cuda_graph_runner=worker.cuda_graph_runner,
                target_attn_backend=target.attn_backend,
                target_graph_runner=target.decode_cuda_graph_runner,
                draft_extend_attn_backend=worker.draft_extend_attn_backend,
                cuda_graph_runner_for_draft_extend=(
                    worker.cuda_graph_runner_for_draft_extend
                ),
            )
        )
        controller.init_states()
        return controller, target

    @contextlib.contextmanager
    def leaf_backend_runtime(self, *, tbo):
        with (
            self.mocked_runtime(),
            patch.dict(ATTENTION_BACKENDS, {"leaf": _LeafBackend}),
            patch.object(setup, "attn_backend_wrapper", lambda runner, full: full),
            patch.object(setup, "attention_backends", lambda: ("leaf", "leaf")),
            get_context().override_server_args(
                enable_two_batch_overlap=tbo,
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
            ),
            patch.object(
                eagle,
                "DecodeCudaGraphRunner",
                lambda model_runner, *, attn_backend, **kwargs: SimpleNamespace(
                    attn_backend=attn_backend
                ),
            ),
        ):
            yield

    def switch_tiers(self, controller, target):
        """Return each tier's target backend, asserting every revisit restores it."""
        startup = target.attn_backend
        by_steps = {3: startup}
        for steps in (5, 3, 0, 3, 5, 0, 5, 3):
            controller._activate(steps)
            backend = by_steps.setdefault(steps, target.attn_backend)
            self.assertEqual(self.worker.speculative_num_steps, steps)
            self.assertIs(target.attn_backend, backend)
            self.assertIs(target.decode_cuda_graph_runner.attn_backend, backend)
        return [by_steps[steps] for steps in (3, 0, 5)]

    def test_tier_switches_keep_the_tbo_dispatcher(self):
        """A switch replaces the target backend wholesale; two-batch overlap needs
        the dispatcher and both children in every tier, not only at startup.
        Steps 0 disables drafting, not the target's overlap."""
        with self.leaf_backend_runtime(tbo=True):
            controller, target = self.build_tiers()
            tiers = self.switch_tiers(controller, target)

        for backend in tiers:
            self.assertIsInstance(backend, TboAttnBackend)
            self.assertIs(backend.token_to_kv_pool, target.token_to_kv_pool)
            self.assertEqual(backend.prefill_attention_backend_str, "leaf")
            self.assertEqual(backend.decode_attention_backend_str, "leaf")

        # No leaf serves two roles or two tiers: each holds per-forward metadata.
        leaves = [leaf for tbo in tiers for leaf in (tbo.primary, *tbo.children)]
        self.assertEqual(len({id(leaf) for leaf in leaves}), 9)
        self.assertEqual(
            [leaf.owns_workspace for leaf in leaves], [False] * 3 + [True] * 6
        )
        self.assertFalse(target.init_new_workspace)

    def test_tier_switches_without_tbo_use_plain_backends(self):
        with self.leaf_backend_runtime(tbo=False):
            controller, target = self.build_tiers()
            tiers = self.switch_tiers(controller, target)

        for backend in tiers:
            self.assertIsInstance(backend, _LeafBackend)
        self.assertEqual(len({id(backend) for backend in tiers}), 3)
        self.assertEqual(
            [backend.owns_workspace for backend in tiers], [False, True, True]
        )

    def test_only_a_tbo_target_gets_the_dispatcher(self):
        for tbo, is_draft_worker in ((False, False), (True, True)):
            with (
                self.subTest(tbo=tbo, is_draft_worker=is_draft_worker),
                self.leaf_backend_runtime(tbo=tbo),
            ):
                runner = _runner(is_draft_worker=is_draft_worker)
                startup = setup.build_attention_backends(model_runner=runner)
                rebuilt = runner._get_attention_backend(init_new_workspace=True)
                self.assertIsInstance(startup.attn_backend, _LeafBackend)
                self.assertIsInstance(rebuilt, _LeafBackend)


if __name__ == "__main__":
    unittest.main()
