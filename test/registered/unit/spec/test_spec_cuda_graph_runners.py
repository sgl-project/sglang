"""Every spec worker lists the graph runners its init_cuda_graphs() captured, so
graceful shutdown can free them before the communicators go away."""

import inspect
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.clover_worker import CloverWorker
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2
from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
    FrozenKVMTPDraftWorker,
    FrozenKVMTPWorkerV2,
)
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
    MultiLayerEagleWorkerV2,
)
from sglang.srt.speculative.ngram_worker import NGRAMWorker
from sglang.srt.speculative.standalone_worker_v2 import (
    StandaloneDraftWorker,
    StandaloneWorkerV2,
)
from sglang.srt.speculative.uno_worker_v2 import UnoWorkerV2


def _bare(cls, **attrs):
    """A stand-in for a ``cls`` worker, whose constructor loads models: the
    attributes its cuda_graph_runners() reads, with that method and the class's
    draft_worker property evaluated on them. The spec makes a read of any other
    instance attribute fail."""
    worker = MagicMock(spec=cls, **attrs)
    draft_worker = inspect.getattr_static(cls, "draft_worker", None)
    if isinstance(draft_worker, property):
        worker.draft_worker = draft_worker.fget(worker)
    if hasattr(cls, "draft_model_runners"):
        worker.draft_model_runners = MethodType(cls.draft_model_runners, worker)
    worker.cuda_graph_runners = MethodType(cls.cuda_graph_runners, worker)
    return worker


def _model_runner(prefill=None, decode=None):
    return SimpleNamespace(
        prefill_cuda_graph_runner=prefill, decode_cuda_graph_runner=decode
    )


def _tp_worker(model_runner):
    return _bare(TpModelWorker, model_runner=model_runner)


def _eagle_draft(cls):
    # The breakable prefill graph sits on the draft model runner; the draft
    # decode and draft-extend graphs on the draft worker itself.
    return _bare(
        cls,
        draft_runner=_model_runner(prefill="draft prefill"),
        cuda_graph_runner="draft decode",
        cuda_graph_runner_for_draft_extend="draft extend",
    )


EAGLE_DRAFT = ["draft prefill", "draft decode", "draft extend"]

CASES = {
    "eagle": (
        EAGLEWorkerV2,
        lambda: {
            "_draft_worker": _eagle_draft(EagleDraftWorker),
            "adaptive_controller": None,
        },
        EAGLE_DRAFT,
    ),
    "standalone": (
        StandaloneWorkerV2,
        lambda: {
            "_draft_worker": _eagle_draft(StandaloneDraftWorker),
            "adaptive_controller": None,
        },
        EAGLE_DRAFT,
    ),
    "frozen_kv_mtp": (
        FrozenKVMTPWorkerV2,
        lambda: {
            "_draft_worker": _bare(
                FrozenKVMTPDraftWorker,
                draft_runner=_model_runner(prefill="draft prefill"),
                cuda_graph_runner="draft decode",
                cuda_graph_runner_for_draft_extend=None,
            ),
            "adaptive_controller": None,
        },
        ["draft prefill", "draft decode"],
    ),
    "multi_layer_eagle": (
        MultiLayerEagleWorkerV2,
        lambda: {
            "_draft_worker": _bare(
                MultiLayerEagleDraftWorker,
                draft_runner_list=[
                    _model_runner(prefill="step 0 prefill"),
                    _model_runner(prefill="step 1 prefill"),
                ],
                cuda_graph_runner=None,
                # A composite: the per-step runners hold the graphs.
                cuda_graph_runner_for_draft_extend=SimpleNamespace(
                    runners=["step 0 extend", None, "step 2 extend"]
                ),
            ),
        },
        ["step 0 prefill", "step 1 prefill", "step 0 extend", "step 2 extend"],
    ),
    "dflash": (
        DFlashWorkerV2,
        lambda: {
            "_hosts_draft": True,
            "draft_model_runner": _model_runner(decode="draft decode"),
            "_aux_graph_runner": "draft aux",
        },
        ["draft decode", "draft aux"],
    ),
    "dmtp": (
        DMTPWorkerV2,
        lambda: {
            "_hosts_draft": True,
            "draft_model_runner": _model_runner(decode="draft decode"),
            "_aux_graph_runner": "draft aux",
            "_mtp": _eagle_draft(EagleDraftWorker),
        },
        ["draft decode", "draft aux", *EAGLE_DRAFT],
    ),
    "clover": (
        CloverWorker,
        lambda: {"_draft_worker": None, "draft_graph": "clover draft"},
        ["clover draft"],
    ),
    "dspark_last_pp_stage": (
        DSparkWorkerV2,
        lambda: {
            "_draft_worker": None,
            "_hosts_draft": True,
            "draft_model_runner": _model_runner(decode="draft decode"),
        },
        ["draft decode"],
    ),
    "dspark_non_last_pp_stage": (
        DSparkWorkerV2,
        lambda: {"_draft_worker": None, "_hosts_draft": False},
        [],
    ),
    "dfly": (DFlyWorkerV2, lambda: {"_draft_worker": None}, []),
    "ngram": (NGRAMWorker, lambda: {}, []),
    "uno": (
        UnoWorkerV2,
        lambda: {"_uno_draft_cuda_graph_runner": "uno tree draft"},
        ["uno tree draft"],
    ),
}


def _captured(worker):
    return [runner for runner in worker.cuda_graph_runners() if runner is not None]


class TestSpecCudaGraphRunners(CustomTestCase):
    def test_each_spec_family_lists_its_draft_graphs(self):
        """Shutdown frees only what is listed here: a draft graph a family
        captures but does not list would outlive the distributed teardown."""
        for case, (cls, attrs, expected) in CASES.items():
            with self.subTest(case):
                self.assertEqual(_captured(_bare(cls, **attrs())), expected)

    def test_eagle_lists_every_adaptive_state(self):
        """Each adaptive step state captures its own draft, verify and
        draft-extend graphs; the workers hold only the active state's."""

        def state(steps):
            return SpecRuntimeState(
                speculative_num_steps=steps,
                speculative_num_draft_tokens=steps + 1,
                draft_attn_backend=None,
                cuda_graph_runner=f"draft decode {steps}",
                target_attn_backend=None,
                target_graph_runner=f"verify {steps}",
                draft_extend_attn_backend=None,
                cuda_graph_runner_for_draft_extend=f"draft extend {steps}",
            )

        controller = AdaptiveController(worker=None, policy=None)
        active = state(1)
        controller.register(active)
        controller.register(state(3))
        target = _tp_worker(_model_runner(decode=active.target_graph_runner))
        draft = _bare(
            EagleDraftWorker,
            draft_runner=_model_runner(prefill="draft prefill"),
            cuda_graph_runner=active.cuda_graph_runner,
            cuda_graph_runner_for_draft_extend=active.cuda_graph_runner_for_draft_extend,
        )
        worker = _bare(
            EAGLEWorkerV2,
            _target_worker=target,
            _draft_worker=draft,
            adaptive_controller=controller,
        )

        # Target owns the active verify runner; draft excludes it so usage sums stay disjoint.
        self.assertEqual(set(_captured(target)), {"verify 1"})
        self.assertEqual(
            set(_captured(worker)),
            {
                "draft prefill",
                "draft decode 1",
                "draft extend 1",
                "draft decode 3",
                "verify 3",
                "draft extend 3",
            },
        )
        self.assertTrue(set(_captured(target)).isdisjoint(_captured(worker)))

    def test_a_draft_worker_that_captured_nothing_lists_nothing(self):
        """The runner fields default to None, so a draft worker whose capture
        never set them does not fail shutdown."""
        for cls in (
            EagleDraftWorker,
            MultiLayerEagleDraftWorker,
            FrozenKVMTPDraftWorker,
        ):
            self.assertIsNone(cls.cuda_graph_runner)
            self.assertIsNone(cls.cuda_graph_runner_for_draft_extend)
        draft = _bare(
            EagleDraftWorker,
            draft_runner=_model_runner(),
            cuda_graph_runner=EagleDraftWorker.cuda_graph_runner,
            cuda_graph_runner_for_draft_extend=(
                EagleDraftWorker.cuda_graph_runner_for_draft_extend
            ),
        )
        worker = _bare(EAGLEWorkerV2, _draft_worker=draft, adaptive_controller=None)

        self.assertEqual(_captured(worker), [])


if __name__ == "__main__":
    unittest.main()
