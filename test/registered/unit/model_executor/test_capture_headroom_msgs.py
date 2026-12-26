"""Unit checks for the prefill capture activation-reserve signal + OOM hint.

Package: prs/83-ink2-chunk16k-prefill-headroom
Run against an ISOLATED worktree (bypasses the venv editable finder):

    .venv/bin/python results/pr-verify/iso_pytest.py <worktree> \
        prs/83-ink2-chunk16k-prefill-headroom/tests/test_capture_headroom_msgs.py

The bare `import sglang.srt.model_executor.model_runner_components.cuda_graph_setup`
at the top is itself the regression test for the new module edge
cuda_graph_setup -> runner.prefill_cuda_graph_runner (import cycle would fail
here, no GPU needed).

Geometry numbers are the measured Inkling2 / RTX PRO 5000 72GB (sm120) facts
from results/inkling2/sglang/jobs/sgl-008 (full-pool arm red at chunk 16384,
shrunk-pool arm green; 8192 chunk green), see evidence/EVIDENCE.md. They are
used only as realistic inputs: the assertions below are about the diagnostic
contract, not about predicting OOM from a tuned ratio.
"""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.arg_utils import NS, A, Arg
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.model_runner_components import (
    cuda_graph_setup as graph_setup,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    prefill_failure_msg,
)
from sglang.srt.runtime_context import get_context, reset_context

# Measured on the 72 GB card: free memory right before the red capture.
_SGL008_C16384_CAPTURE_BEGIN_GB = 10.51
# Measured on the same card after --max-total-tokens 131072 shrank the pool.
_SGL008_C16384_A2_CAPTURE_BEGIN_GB = 42.87
_SGL008_TOTAL_MEM_MIB = 71_120


@dataclasses.dataclass
class _FakeResolvedArgs:
    """Publishable fixture with a resolvable whitelist (real flat leaves).

    Field set mirrors test/registered/unit/test_runtime_context.py::_FakeResolvedArgs
    so get_context().set_server_args() can rebuild every config bag.
    """

    page_size: A[int | None, Arg(help="p", resolvable=True), NS("schedule")] = None
    sampling_backend: A[
        str | None, Arg(help="s", resolvable=True), NS("exec.kernel")
    ] = None
    attention_backend: A[str | None, Arg(help="ab"), NS("exec.kernel")] = None
    prefill_attention_backend: A[str | None, Arg(help="pab"), NS("exec.kernel")] = None
    decode_attention_backend: A[str | None, Arg(help="dab"), NS("exec.kernel")] = None
    disable_radix_cache: A[bool, Arg(help="drc"), NS("memory")] = False
    mamba_radix_cache_strategy: A[str, Arg(help="mrcs"), NS("exec.mamba")] = "auto"
    speculative_algorithm: A[str | None, Arg(help="sa"), NS("spec")] = None
    speculative_num_draft_tokens: A[int | None, Arg(help="d"), NS("spec")] = None
    speculative_adaptive: A[bool, Arg(help="a"), NS("spec")] = False
    speculative_adaptive_config: A[str | None, Arg(help="c"), NS("spec")] = None
    load_format: A[str, Arg(help="lf"), NS("model")] = "auto"
    remote_instance_weight_loader_backend: A[str, Arg(help="rb"), NS("model")] = "nccl"
    remote_instance_weight_loader_start_seed_via_transfer_engine: A[
        bool, Arg(help="rs"), NS("model")
    ] = False
    modelexpress_config: A[str | None, Arg(help="mx"), NS("model")] = None
    disaggregation_mode: A[str, Arg(help="dm"), NS("disagg")] = "null"
    max_running_requests: A[int | None, Arg(help="mrr"), NS("schedule")] = None
    chunked_prefill_size: A[int, Arg(help="cps"), NS("schedule")] = -1
    max_prefill_tokens: A[int, Arg(help="mpt"), NS("schedule")] = 16384
    enable_dynamic_chunking: A[bool, Arg(help="edc"), NS("schedule")] = False
    cuda_graph_config: A[object | None, Arg(help="cgc"), NS("exec.graph")] = None
    tp_size: A[int, Arg(help="tp"), NS("parallel")] = 1
    pp_size: A[int, Arg(help="pp"), NS("parallel")] = 1
    _resolved_overrides: list = dataclasses.field(default_factory=list)


def _umes():
    return SimpleNamespace(max_bs=0)


class _IsolatedServerArgs(unittest.TestCase):
    """Save/restore the published ServerArgs around each test."""

    def setUp(self):
        self._saved_server_args = get_context()._server_args

    def tearDown(self):
        if self._saved_server_args is None:
            reset_context()
        else:
            get_context().set_server_args(self._saved_server_args)


class TestCaptureHeadroomSignal(_IsolatedServerArgs):
    BS_16K = [
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
        256,
        288,
        320,
        352,
        384,
        416,
        448,
        480,
        512,
        576,
        640,
        704,
        768,
        832,
        896,
        960,
        1024,
        1280,
        1536,
        1792,
        2048,
        2304,
        2560,
        2816,
        3072,
        3328,
        3584,
        3840,
        4096,
        4608,
        5120,
        5632,
        6144,
        6656,
        7168,
        7680,
        8192,
        8704,
        9216,
        9728,
        10240,
        10752,
        11264,
        11776,
        12288,
        12800,
        13312,
        13824,
        14336,
        14848,
        15360,
        15872,
        16384,
    ]
    BS_8K = [b for b in BS_16K if b <= 8192]
    BS_2K = [b for b in BS_16K if b <= 2048]

    def _publish(self, chunk, bs):
        args = _FakeResolvedArgs(
            chunked_prefill_size=chunk,
            max_prefill_tokens=chunk,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(max_bs=8),
                prefill=SimpleNamespace(
                    backend=Backend.FULL, bs=bs, full_prefill_max_req=None
                ),
            ),
        )
        get_context().set_server_args(args)

    def _model_runner(self):
        layer_model = SimpleNamespace(
            layers=[object()],
            start_layer=0,
            end_layer=2,
            supports_hybrid_prefill_graph=False,
        )
        return SimpleNamespace(
            device="cuda",
            gpu_id=0,
            is_draft_worker=False,
            lora_manager=None,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            server_args=SimpleNamespace(),
            model=layer_model,
            model_config=SimpleNamespace(context_len=32768),
            req_to_token_pool=SimpleNamespace(size=4096),
            layer_info=SimpleNamespace(start_layer=0, end_layer=2),
            get_cuda_graph_layers=lambda lm: ([], [], {}, None, []),
        )

    def _run_capture_prefill_graph(
        self, chunk, bs, before_mem_gb, runner_ctor, total_mem_mib=_SGL008_TOTAL_MEM_MIB
    ):
        self._publish(chunk, bs)
        patches = [
            patch.object(graph_setup, "check_cuda_graph_backend", return_value=False),
            patch.object(
                graph_setup, "resolve_language_model", return_value=self._model
            ),
            patch.object(
                graph_setup,
                "index_attention_layers_by_global_id",
                lambda att, mha, lm: (att, mha),
            ),
            patch.object(
                graph_setup,
                "has_standard_gqa_for_all_local_layers",
                lambda **kw: True,
            ),
            patch.object(
                graph_setup,
                "get_available_gpu_memory",
                return_value=before_mem_gb,
            ),
            patch.object(
                graph_setup,
                "get_device_memory_capacity",
                return_value=total_mem_mib,
            ),
            patch.object(graph_setup, "PrefillCudaGraphRunner", runner_ctor),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return graph_setup.capture_prefill_graph(
            model_runner=self._model_runner(), eager_runner=object()
        )

    def setUp(self):
        super().setUp()
        self._model = self._model_runner().model

    def test_16k_full_pool_geometry_oom_is_wrapped(self):
        """sgl-008 red arm: 16384-chunk capture at 10.51 GB free. The estimate is
        logged next to avail mem, and the raw OOM re-raises with capture context
        plus actionable remedies. No predictive warning is emitted."""

        def boom(_):
            raise torch.OutOfMemoryError(
                "CUDA out of memory. Tried to allocate 558.00 MiB."
            )

        with self.assertLogs(graph_setup.logger, level="INFO") as logs:
            with self.assertRaises(RuntimeError) as ctx:
                self._run_capture_prefill_graph(
                    chunk=16384,
                    bs=self.BS_16K,
                    before_mem_gb=_SGL008_C16384_CAPTURE_BEGIN_GB,
                    runner_ctor=boom,
                )
        info = " ".join(l.getMessage() for l in logs.records if l.levelname == "INFO")
        # INFO: the activation reserve is printed once next to pre-capture avail mem.
        estimated_mb = 512 + 16384 * 1.5 + 128
        self.assertIn(f"activation reserve estimate={estimated_mb / 1024:.2f} GB", info)
        self.assertIn("avail mem=10.51 GB", info)
        # The diagnostic never predicts OOM from a tuned ratio, so it stays quiet
        # even on the geometry that did OOM.
        self.assertFalse([l for l in logs.records if l.levelname == "WARNING"])
        # The raw OOM is re-raised with capture context + actionable hints.
        msg = str(ctx.exception)
        self.assertIn("avail mem at capture begin=10.51 GB", msg)
        self.assertIn(f"activation reserve estimate={estimated_mb / 1024:.2f} GB", msg)
        self.assertIn("largest num_tokens bucket=16384", msg)
        self.assertIn("Tried to allocate 558.00 MiB", msg)
        self.assertIn("--max-total-tokens", msg)
        self.assertIsInstance(ctx.exception.__cause__, torch.OutOfMemoryError)

    def test_8k_full_pool_geometry_stays_quiet(self):
        """sgl-008 c8192 arm: capture succeeded at 10.51 GB free, so the
        diagnostic must not warn on this measured-green geometry."""

        dummy_runner = SimpleNamespace(is_prefill=True)
        with self.assertNoLogs(graph_setup.logger, level="WARNING"):
            capture = self._run_capture_prefill_graph(
                chunk=8192,
                bs=self.BS_8K,
                before_mem_gb=_SGL008_C16384_CAPTURE_BEGIN_GB,
                runner_ctor=lambda _mr: dummy_runner,
            )
        self.assertIs(capture.runner, dummy_runner)

    def test_16k_shrunk_pool_geometry_stays_quiet(self):
        """sgl-008 c16384-a2 arm: 42.87 GB free — the measured green path must
        not warn."""

        dummy_runner = SimpleNamespace(is_prefill=True)
        with self.assertNoLogs(graph_setup.logger, level="WARNING"):
            capture = self._run_capture_prefill_graph(
                chunk=16384,
                bs=self.BS_16K,
                before_mem_gb=_SGL008_C16384_A2_CAPTURE_BEGIN_GB,
                runner_ctor=lambda _mr: dummy_runner,
            )
        self.assertIs(capture.runner, dummy_runner)

    def test_kv_pool_remedy_reaches_every_backend(self):
        """--max-total-tokens lives in the shared message, so the default
        BREAKABLE backend and TC_PIECEWISE get it too, not just FULL."""
        for backend in (Backend.FULL, Backend.BREAKABLE, Backend.TC_PIECEWISE):
            with self.subTest(backend=backend):
                msg = prefill_failure_msg(backend)
                self.assertIn("--max-total-tokens", msg)
                self.assertIn("sized before prefill graph capture", msg)

    def test_full_backend_failure_hint_lists_the_remedies(self):
        msg = prefill_failure_msg(Backend.FULL)
        self.assertIn("--cuda-graph-backend-prefill=disabled", msg)
        self.assertIn("--mem-fraction-static to a smaller value", msg)
        self.assertIn("--max-total-tokens", msg)

    def test_unknown_device_memory_is_none_safe(self):
        """get_device_memory_capacity() returns None when the platform cannot
        report total memory; the estimate must still render."""
        dummy_runner = SimpleNamespace(is_prefill=True)
        with self.assertLogs(graph_setup.logger, level="INFO") as logs:
            self._run_capture_prefill_graph(
                chunk=16384,
                bs=self.BS_16K,
                before_mem_gb=_SGL008_C16384_CAPTURE_BEGIN_GB,
                runner_ctor=lambda _mr: dummy_runner,
                total_mem_mib=None,
            )
        info = " ".join(l.getMessage() for l in logs.records if l.levelname == "INFO")
        estimated_mb = 512 + 16384 * 1.5 + 128
        self.assertIn(f"activation reserve estimate={estimated_mb / 1024:.2f} GB", info)

    def test_large_gpu_floor_pins_the_estimate(self):
        """Documents a caveat of reusing the shipped heuristic: above 60 GB of
        device memory the reserve is floored at 10 GB, so a narrow chunk reports
        the floor rather than a chunk-scaled number."""
        dummy_runner = SimpleNamespace(is_prefill=True)
        with self.assertLogs(graph_setup.logger, level="INFO") as logs:
            self._run_capture_prefill_graph(
                chunk=2048,
                bs=self.BS_2K,
                before_mem_gb=_SGL008_C16384_CAPTURE_BEGIN_GB,
                runner_ctor=lambda _mr: dummy_runner,
            )
        info = " ".join(l.getMessage() for l in logs.records if l.levelname == "INFO")
        self.assertIn("activation reserve estimate=10.00 GB", info)


if __name__ == "__main__":
    unittest.main()
