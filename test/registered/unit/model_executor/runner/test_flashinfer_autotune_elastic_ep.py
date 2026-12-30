"""Elastic-EP joiners skip only the solo FlashInfer autotune warmup forward.

A solo joiner loads existing per-rank tactics into AutoTuner without entering
the NIXL rendezvous. A target whose warmup is deferred to cohort recapture
still runs the autotune forward together with the primary.
"""

import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from flashinfer.autotuner import AutoTuner, _collect_metadata

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

# Runner imports below require sgl_kernel even on CPU CI.
maybe_stub_sgl_kernel()

from sglang.srt.model_executor.cuda_graph_config import (  # noqa: E402
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from sglang.srt.model_executor.runner import base_runner  # noqa: E402
from sglang.srt.model_executor.runner import (  # noqa: E402
    flashinfer_autotune as autotune,
)
from sglang.srt.runtime_context import get_context, get_exec, get_parallel  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeModelRunner:
    def __init__(self) -> None:
        self.device = "cuda"
        self.dtype = torch.bfloat16
        self.is_draft_worker = False
        self.live_scale = None
        self.model = SimpleNamespace()
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(), quantization=None
        )
        self.spec_algorithm = SpeculativeAlgorithm.NONE

    _elastic_cuda_graph_enabled = ModelRunner._elastic_cuda_graph_enabled
    _joiner_ready_is_deferred = ModelRunner._joiner_ready_is_deferred


class TestElasticEpJoinerFlashInferAutotune(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(
            get_parallel().override(
                tp_size=2,
                attn_dp_size=2,
                moe_ep_size=2,
                max_ep_size=4,
                pp_size=1,
                tp_rank=0,
                pp_rank=0,
                dp_rank=0,
            )
        )
        self.enterContext(
            get_exec().moe.override(
                elastic_ep_backend="mooncake",
                ep_join_mode="scale",
                is_ep_offset_joiner=True,
            )
        )
        self.mr = _FakeModelRunner()

        self.kernels = self.enterContext(
            patch.object(
                autotune, "_kernels_take_flashinfer_tactics", return_value=True
            )
        )
        self.enterContext(
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 0))
        )
        self.cache_root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_root)))
        self.enterContext(autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True))
        self.tuner = AutoTuner.get()
        self.tuner.clear_cache()
        self.addCleanup(self.tuner.clear_cache)

    def _write_cache(self, path: Path, key: str, tactic: int) -> None:
        path.write_text(
            json.dumps({"_metadata": _collect_metadata(), key: ["TestRunner", tactic]})
        )

    def _graph_config(self, decode):
        return CudaGraphConfig(
            decode=PhaseConfig(backend=decode, bs=[1, 2, 4]),
            prefill=PhaseConfig(backend=Backend.DISABLED, bs=[]),
        )

    def warmup(self, decode):
        runner = Mock(spec=base_runner.BaseRunner)
        runner.model_runner = self.mr
        runner._autotune_buffers.return_value = (object(), 1)
        with (
            get_exec().graph.override(cuda_graph_config=self._graph_config(decode)),
            patch.object(base_runner, "attach_flashinfer_managed_autotune_cache"),
            patch.object(base_runner, "prepare_megakernel"),
            patch.object(base_runner, "hybrid_gdn_config", return_value=None),
            patch.object(base_runner, "maybe_flashinfer_autotune_extend") as extend,
        ):
            base_runner.BaseRunner._warmup(runner)
        self.assertEqual(extend.call_count, runner._flashinfer_autotune.call_count)
        return runner._flashinfer_autotune

    def test_solo_joiner_loads_cache(self):
        path = autotune.flashinfer_autotune_cache_path(self.mr)
        self._write_cache(path, "solo_op", 7)
        with self.assertLogs(autotune.logger, level="INFO") as logs:
            self.warmup(Backend.DISABLED).assert_not_called()
        self.assertEqual(self.tuner._file_configs, {"solo_op": ("TestRunner", 7)})
        self.assertIn("loaded cached tactics", logs.output[0])

    def test_primary_and_deferred_joiner_both_tune(self):
        path = autotune.flashinfer_autotune_cache_path(self.mr)
        self._write_cache(path, "solo_op", 7)
        for joiner, decode in (
            (False, Backend.DISABLED),
            (False, Backend.FULL),
            (True, Backend.FULL),
        ):
            with (
                self.subTest(joiner=joiner, decode=decode),
                get_exec().moe.override(is_ep_offset_joiner=joiner),
                get_exec().graph.override(cuda_graph_config=self._graph_config(decode)),
            ):
                self.mr._kernel_warmed_up = False
                self.assertFalse(autotune.is_solo_elastic_ep_joiner_warmup(self.mr))
                self.assertTrue(autotune.should_run_flashinfer_autotune(self.mr))
                self.warmup(decode).assert_called_once()
                self.assertTrue(self.mr._kernel_warmed_up)
                self.assertEqual(self.tuner._file_configs, {})

    def test_speculative_draft_joiner_loads_draft_cache(self):
        target_path = autotune.flashinfer_autotune_cache_path(self.mr)
        self.mr.is_draft_worker = True
        self.mr.spec_algorithm = SpeculativeAlgorithm.EAGLE
        path = autotune.flashinfer_autotune_cache_path(self.mr)
        self.assertNotEqual(path, target_path)
        self._write_cache(path, "draft_op", 3)
        with (
            get_exec().graph.override(
                cuda_graph_config=self._graph_config(Backend.FULL)
            ),
            self.assertLogs(autotune.logger, level="INFO") as logs,
        ):
            self.assertTrue(autotune.is_solo_elastic_ep_joiner_warmup(self.mr))
            self.assertFalse(
                autotune.should_run_flashinfer_autotune(
                    self.mr, for_speculative_draft=True
                )
            )
            self.warmup(Backend.FULL).assert_not_called()
        self.kernels.assert_called_once_with(self.mr, for_speculative_draft=True)
        self.assertEqual(self.tuner._file_configs, {"draft_op": ("TestRunner", 3)})
        self.assertIn("loaded cached tactics", logs.output[0])
        self.assertIn(str(path), logs.output[0])

    def test_missing_cache_in_unwritable_directory(self):
        blocker = self.cache_root / "not_a_directory"
        blocker.write_text("")
        with (
            autotune.envs.SGLANG_CACHE_DIR.override(str(blocker)),
            self.assertLogs(autotune.logger, level="INFO") as logs,
        ):
            self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(self.mr))
        self.assertEqual(self.tuner._file_configs, {})
        self.assertEqual([record.levelno for record in logs.records], [logging.INFO])
        self.assertIn("serving with defaults", logs.output[0])

    def test_cache_load_fallbacks(self):
        path = autotune.flashinfer_autotune_cache_path(self.mr)
        meta = _collect_metadata()
        mismatched = json.dumps(
            {
                "_metadata": {
                    **meta,
                    "flashinfer_version": f"{meta['flashinfer_version']}-mismatch",
                },
                "stale_op": ["TestRunner", 5],
            }
        )
        for content, level, reason in (
            (mismatched, logging.INFO, "did not match"),
            ("{not valid json", logging.WARNING, "failed to load cached tactics"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertLogs(autotune.logger) as logs,
            ):
                self.tuner.clear_cache()
                path.write_text(content)
                self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(self.mr))
                self.assertEqual(self.tuner._file_configs, {})
                self.assertEqual([record.levelno for record in logs.records], [level])
                self.assertIn(reason, logs.output[0])

    def test_disabled_cache_or_autotune_skips_load(self):
        path = autotune.flashinfer_autotune_cache_path(self.mr)
        self._write_cache(path, "disabled_op", 9)
        for setting in (
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
            get_exec().kernel.override(disable_flashinfer_autotune=True),
            get_exec().deterministic.override(enable_deterministic_inference=True),
            get_parallel().override(enable_kv_cache_sharding=True),
        ):
            with self.subTest(setting=setting), setting:
                self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(self.mr))
                self.assertEqual(self.tuner._file_configs, {})


if __name__ == "__main__":
    unittest.main()
