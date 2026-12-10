"""CPU unit tests for --flashinfer-autotune-mode (tune / replay / off)."""

import contextlib
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_resources,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _FakeRunner(BaseRunner):
    def can_run_graph(self, forward_batch):
        return False

    def load_batch(self, forward_batch):
        return forward_batch

    def execute(self, forward_batch, **kwargs):
        return None

    def __init__(self, mr):
        self.model_runner = mr
        self._pre_initialize_flashinfer_allreduce_workspace = MagicMock()
        self._pre_initialize_fi_a2a_workspace = MagicMock()
        self._pre_initialize_dcp_push_combine = MagicMock()
        self._pre_initialize_pcie_ipc_workspace = MagicMock()
        self._prepare_capture_state = MagicMock()
        self._finalize_symm_workspaces = MagicMock()
        self._autotune_buffers = MagicMock(return_value=("buf", 16))
        self._flashinfer_autotune = MagicMock()
        self._decode_autotune_num_tokens = MagicMock(return_value=16)


class TestFlashInferAutotuneMode(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_server_args_mode_resolution_and_validation(self):
        # Default mode is "tune".
        args = ServerArgs(model_path="dummy")
        publish(args, role="test")
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "tune")
        self.assertFalse(get_exec().kernel.disable_flashinfer_autotune)

        # --disable-flashinfer-autotune maps to mode="off".
        reset_context()
        args = ServerArgs(model_path="dummy", disable_flashinfer_autotune=True)
        publish(args, role="test")
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "off")
        self.assertTrue(get_exec().kernel.disable_flashinfer_autotune)

        # --flashinfer-autotune-mode off sets disable_flashinfer_autotune=True.
        reset_context()
        args = ServerArgs(model_path="dummy", flashinfer_autotune_mode="off")
        publish(args, role="test")
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "off")
        self.assertTrue(get_exec().kernel.disable_flashinfer_autotune)

        # --flashinfer-autotune-mode replay keeps disable_flashinfer_autotune=False.
        reset_context()
        args = ServerArgs(model_path="dummy", flashinfer_autotune_mode="replay")
        publish(args, role="test")
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "replay")
        self.assertFalse(get_exec().kernel.disable_flashinfer_autotune)

    def test_invalid_replay_combinations_rejected(self):
        with self.assertRaisesRegex(ValueError, "disable-flashinfer-autotune"):
            ServerArgs(
                model_path="dummy",
                disable_flashinfer_autotune=True,
                flashinfer_autotune_mode="replay",
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "flashinfer_megamoe"):
            ServerArgs(
                model_path="dummy",
                flashinfer_autotune_mode="replay",
                moe_runner_backend="flashinfer_megamoe",
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "flashinfer_megamoe"):
            ServerArgs(
                model_path="dummy",
                flashinfer_autotune_mode="replay",
                speculative_moe_runner_backend="flashinfer_megamoe",
            ).resolve_once()

        with envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False):
            with self.assertRaisesRegex(ValueError, "SGLANG_FLASHINFER_AUTOTUNE_CACHE"):
                ServerArgs(
                    model_path="dummy", flashinfer_autotune_mode="replay"
                ).resolve_once()

    def test_base_runner_warmup_skips_tune_in_replay_mode(self):
        for mode in ("replay", "tune"):
            with self.subTest(mode=mode):
                reset_context()
                publish(
                    ServerArgs(model_path="dummy", flashinfer_autotune_mode=mode),
                    role="test",
                )
                mr = SimpleNamespace(
                    device="cuda",
                    model=SimpleNamespace(),
                    model_config=SimpleNamespace(),
                    model_context=contextlib.nullcontext,
                    spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
                    is_draft_worker=False,
                )
                runner = _FakeRunner(mr)
                with (
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.attach_flashinfer_managed_autotune_cache"
                    ) as mock_attach,
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.prepare_megakernel"
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.hybrid_gdn_config",
                        return_value=None,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.should_run_flashinfer_autotune",
                        return_value=True,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.maybe_flashinfer_autotune_extend"
                    ) as mock_ext,
                ):
                    runner.warmup()

                mock_attach.assert_called_once_with(mr)
                if mode == "replay":
                    runner._flashinfer_autotune.assert_not_called()
                    mock_ext.assert_not_called()
                else:
                    runner._flashinfer_autotune.assert_called_once_with(
                        buffers="buf", batch_size=16
                    )
                    mock_ext.assert_called_once_with(runner, decode_num_tokens=16)

    def test_replay_mode_disables_strict_capture_fallback_and_draft_tune(self):
        publish(
            ServerArgs(model_path="dummy", flashinfer_autotune_mode="replay"),
            role="test",
        )
        mr = SimpleNamespace(
            device="cuda",
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_speculative=lambda: True),
        )
        decode_runner = SimpleNamespace(
            model_runner=mr,
            backend=FullCudaGraphBackend.__new__(FullCudaGraphBackend),
            capture_forward_mode=ForwardMode.DECODE,
            enable_torch_compile=False,
        )
        with (
            patch.object(
                autotune,
                "uses_flashinfer_managed_autotune_cache",
                return_value=True,
            ),
            patch.object(autotune, "should_run_flashinfer_autotune", return_value=True),
        ):
            self.assertFalse(autotune.uses_flashinfer_capture_replay(decode_runner))

        draft_mr = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=SimpleNamespace(is_speculative=lambda: True),
        )
        draft_runner = SimpleNamespace(model_runner=draft_mr)
        forward_fn = MagicMock()
        with (
            patch.object(autotune, "should_run_flashinfer_autotune", return_value=True),
            patch.object(autotune, "run_flashinfer_autotune_forward") as mock_run,
        ):
            autotune.maybe_flashinfer_autotune_speculative_draft(
                draft_runner, forward_fn
            )
        mock_run.assert_not_called()
        forward_fn.assert_not_called()

    def test_replay_coverage_context_logs_hits_and_warns_on_misses(self):
        publish(
            ServerArgs(model_path="dummy", flashinfer_autotune_mode="replay"),
            role="test",
        )

        @dataclasses.dataclass
        class _FakeReplayCoverage:
            max_records: int = 64
            hits: int = 0
            misses: int = 0
            skipped: int = 0
            records: list = dataclasses.field(default_factory=list)

        fake_fi = ModuleType("flashinfer")
        fake_fi.ReplayCoverage = _FakeReplayCoverage
        seen_calls = []

        @contextlib.contextmanager
        def _fake_autotune_v2(**kwargs):
            seen_calls.append(kwargs)
            yield kwargs["replay_report"]

        fake_fi.autotune_v2 = _fake_autotune_v2

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mr = SimpleNamespace(device="cuda", is_draft_worker=False)
            self.addCleanup(setattr, get_resources(), "flashinfer_autotune_root", None)
            with (
                patch.dict(sys.modules, {"flashinfer": fake_fi}),
                patch.object(
                    autotune, "_process_managed_cache_root", return_value=root
                ),
                patch.object(
                    autotune, "should_run_flashinfer_autotune", return_value=True
                ),
            ):
                # 100% hit rate -> info log, no warning.
                with self.assertLogs(autotune.logger, level="INFO") as cm_ok:
                    with autotune.flashinfer_replay_coverage_context(
                        mr, phase="prefill"
                    ) as report:
                        report.hits = 12
                self.assertEqual(seen_calls[-1]["mode"], "replay")
                self.assertEqual(seen_calls[-1]["cache_root"], root)
                self.assertTrue(any("100.0% hit rate" in msg for msg in cm_ok.output))

                # Partial miss -> warning with missed_ops.
                with self.assertLogs(autotune.logger, level="WARNING") as cm_warn:
                    with autotune.flashinfer_replay_coverage_context(
                        mr, phase="decode"
                    ) as report:
                        report.hits = 4
                        report.misses = 2
                        report.records.append(
                            {"op": "flashinfer::mm_fp4", "status": "miss"}
                        )
                self.assertTrue(
                    any(
                        "misses=2" in msg and "flashinfer::mm_fp4" in msg
                        for msg in cm_warn.output
                    )
                )

    def test_attach_warns_when_managed_store_is_empty_in_replay_mode(self):
        publish(
            ServerArgs(model_path="dummy", flashinfer_autotune_mode="replay"),
            role="test",
        )
        fake_fi = ModuleType("flashinfer")

        @contextlib.contextmanager
        def _fake_autotune_v2(**kwargs):
            yield None

        fake_fi.autotune_v2 = _fake_autotune_v2

        with tempfile.TemporaryDirectory() as tmpdir:
            empty_root = Path(tmpdir) / "empty_store"
            mr = SimpleNamespace(device="cuda", is_draft_worker=False)
            with (
                patch.dict(sys.modules, {"flashinfer": fake_fi}),
                patch.object(
                    autotune,
                    "_process_managed_cache_root",
                    return_value=empty_root,
                ),
                patch.object(
                    autotune, "should_run_flashinfer_autotune", return_value=True
                ),
                get_parallel().override(max_world_size=2),
                self.assertLogs(autotune.logger, level="WARNING") as cm,
            ):
                autotune.attach_flashinfer_managed_autotune_cache(mr)
            self.assertTrue(any("is empty" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
