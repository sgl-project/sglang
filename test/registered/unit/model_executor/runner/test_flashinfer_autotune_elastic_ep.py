"""Elastic-EP offset joiners skip solo FlashInfer autotune warmup forwards.

When decode CUDA graphs are disabled, an elastic-EP offset joiner runs
``EagerRunner.warmup`` alone after passing its ready barrier, while the primary
is not calling NIXL ``connect_ranks``. Running an autotune dummy forward there
dispatches through NIXL and deadlocks the rendezvous. Skipping the solo warmup
forward (while still loading any persisted per-rank JSON cache) avoids the
deadlock without breaking collective lockstep when decode CUDA graph capture is
deferred to ``_recapture_elastic_cuda_graphs``.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.runtime_context import get_context, get_exec, get_parallel
from sglang.test.test_utils import CustomTestCase


def _make_model_runner(*, is_draft_worker: bool = False):
    mr = ModelRunner.__new__(ModelRunner)
    mr.device = "cuda"
    mr.gpu_id = 0
    mr.dtype = torch.bfloat16
    mr.is_draft_worker = is_draft_worker
    mr._kernel_warmed_up = False
    mr.model = SimpleNamespace()
    mr.model_config = SimpleNamespace(hf_config=SimpleNamespace(), quantization=None)
    mr.spec_algorithm = SimpleNamespace(is_speculative=lambda: False)
    mr.model_context = contextlib.nullcontext
    return mr


def _decode_cg_config(decode_backend: str) -> CudaGraphConfig:
    return CudaGraphConfig(
        decode=PhaseConfig(backend=decode_backend, bs=[1, 2, 4]),
        prefill=PhaseConfig(backend=Backend.DISABLED, bs=[]),
    )


class _DummyRunner(BaseRunner):
    def __init__(self, model_runner):
        self.model_runner = model_runner
        self.dummy_runs = 0
        self.autotune_calls = 0

    def can_run_graph(self, forward_batch):
        return False

    def load_batch(self, forward_batch, pp_proxy_tensors=None, **kwargs):
        return forward_batch

    def execute(self, forward_batch, pp_proxy_tensors=None, **kwargs):
        return None

    def _autotune_buffers(self):
        return SimpleNamespace(), 1

    def _flashinfer_autotune(self, *, buffers, batch_size):
        self.autotune_calls += 1
        self._dummy_run(batch_size=batch_size, buffers=buffers)

    def _dummy_run(self, *args, **kwargs):
        self.dummy_runs += 1


class _PublishedConfig(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def enter(self, ctx):
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)


class TestElasticEpJoinerFlashInferAutotune(_PublishedConfig):
    def setUp(self):
        super().setUp()
        self.enter(
            patch.object(
                autotune, "_kernels_take_flashinfer_tactics", return_value=True
            )
        )

    def test_should_run_skips_solo_offset_joiner_and_keeps_primary(self):
        mr = _make_model_runner()
        with (
            get_exec().graph.override(
                cuda_graph_config=_decode_cg_config(Backend.DISABLED)
            ),
            get_parallel().override(
                tp_size=2, attn_dp_size=2, moe_ep_size=2, max_ep_size=4
            ),
        ):
            # Primary rank still runs FlashInfer autotune normally, and short-circuits
            # before consulting model_runner._joiner_ready_is_deferred().
            with get_exec().moe.override(
                elastic_ep_backend="mooncake",
                is_ep_offset_joiner=False,
            ):
                self.assertTrue(autotune.should_run_flashinfer_autotune(mr))
                self.assertFalse(
                    autotune.is_solo_elastic_ep_joiner_warmup(SimpleNamespace())
                )

            # Scale joiner and offset-recover joiner both skip solo autotune.
            for join_mode in ("scale", "recover"):
                with (
                    self.subTest(join_mode=join_mode),
                    get_exec().moe.override(
                        elastic_ep_backend="mooncake",
                        ep_join_mode=join_mode,
                        is_ep_offset_joiner=True,
                    ),
                ):
                    self.assertFalse(autotune.should_run_flashinfer_autotune(mr))

            # Offset-0 bare-fault recover is not an offset joiner.
            with get_exec().moe.override(
                elastic_ep_backend="mooncake",
                ep_join_mode="recover",
                is_ep_offset_joiner=False,
            ):
                self.assertTrue(autotune.should_run_flashinfer_autotune(mr))

    def test_should_run_keeps_lockstep_for_deferred_decode_graph_recapture(self):
        target_mr = _make_model_runner(is_draft_worker=False)
        draft_mr = _make_model_runner(is_draft_worker=True)
        with (
            get_exec().graph.override(
                cuda_graph_config=_decode_cg_config(Backend.FULL)
            ),
            get_parallel().override(
                tp_size=2, attn_dp_size=2, moe_ep_size=2, max_ep_size=4
            ),
            get_exec().moe.override(
                elastic_ep_backend="mooncake",
                ep_join_mode="scale",
                is_ep_offset_joiner=True,
            ),
        ):
            # Target joiner defers warmup into _recapture_elastic_cuda_graphs
            # where primary and joiner run together, so both must agree.
            self.assertTrue(autotune.should_run_flashinfer_autotune(target_mr))
            # Uninitialized ModelRunner inherits class default is_draft_worker=False.
            self.assertFalse(
                autotune.is_solo_elastic_ep_joiner_warmup(
                    ModelRunner.__new__(ModelRunner)
                )
            )
            # Delegating to ModelRunner._joiner_ready_is_deferred() keeps the
            # solo-warmup guard in sync if the deferral rule changes.
            with patch.object(
                target_mr, "_joiner_ready_is_deferred", return_value=False
            ):
                self.assertTrue(autotune.is_solo_elastic_ep_joiner_warmup(target_mr))
            # Draft workers never join _recapture_elastic_cuda_graphs.
            self.assertFalse(
                autotune.should_run_flashinfer_autotune(
                    draft_mr, for_speculative_draft=True
                )
            )

    def _run_warmup(self, mr, *, cache_path: Path, fake_tuner):
        runner = _DummyRunner(mr)
        fake_autotuner_mod = types.ModuleType("flashinfer.autotuner")
        fake_autotuner_mod.AutoTuner = SimpleNamespace(get=lambda: fake_tuner)
        fake_flashinfer_mod = types.ModuleType("flashinfer")
        fake_flashinfer_mod.autotuner = fake_autotuner_mod

        with (
            patch.object(
                autotune, "flashinfer_autotune_cache_path", return_value=cache_path
            ),
            patch.dict(
                sys.modules,
                {
                    "flashinfer": fake_flashinfer_mod,
                    "flashinfer.autotuner": fake_autotuner_mod,
                },
            ),
            patch(
                "sglang.srt.model_executor.runner.base_runner.attach_flashinfer_managed_autotune_cache"
            ),
            patch.object(runner, "_pre_initialize_flashinfer_allreduce_workspace"),
            patch.object(runner, "_pre_initialize_fi_a2a_workspace"),
            patch.object(runner, "_pre_initialize_dcp_push_combine"),
            patch.object(runner, "_pre_initialize_pcie_ipc_workspace"),
            patch.object(runner, "_prepare_capture_state"),
            patch("sglang.srt.model_executor.runner.base_runner.prepare_megakernel"),
            patch.object(runner, "_finalize_symm_workspaces"),
            patch(
                "sglang.srt.model_executor.runner.base_runner.hybrid_gdn_config",
                return_value=None,
            ),
            patch(
                "sglang.srt.model_executor.runner.base_runner.maybe_flashinfer_autotune_extend"
            ),
        ):
            runner.warmup()
        return runner

    def test_warmup_skips_dummy_run_and_loads_cached_tactics_on_solo_joiner(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            existing_cache = Path(tmpdir) / "rank_tp0_pp0_dp0.json"
            existing_cache.write_text(json.dumps({"op": ["Runner", 1]}))
            missing_cache = Path(tmpdir) / "missing.json"

            loaded = []

            def _load_ok(path):
                loaded.append(path)
                return True

            fake_tuner = SimpleNamespace(load_configs=_load_ok)

            with (
                get_exec().graph.override(
                    cuda_graph_config=_decode_cg_config(Backend.DISABLED)
                ),
                get_parallel().override(
                    tp_size=2, attn_dp_size=2, moe_ep_size=2, max_ep_size=4, pp_size=1
                ),
                get_exec().moe.override(
                    elastic_ep_backend="mooncake",
                    ep_join_mode="scale",
                    is_ep_offset_joiner=True,
                ),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
            ):
                # Existing cache file: 0 dummy runs, cached tactics loaded.
                mr_cached = _make_model_runner()
                runner_cached = self._run_warmup(
                    mr_cached, cache_path=existing_cache, fake_tuner=fake_tuner
                )
                self.assertTrue(mr_cached._kernel_warmed_up)
                self.assertEqual(runner_cached.dummy_runs, 0)
                self.assertEqual(runner_cached.autotune_calls, 0)
                self.assertEqual(loaded, [str(existing_cache)])

                # Missing cache file: 0 dummy runs, no load_configs call.
                loaded.clear()
                mr_missing = _make_model_runner()
                runner_missing = self._run_warmup(
                    mr_missing, cache_path=missing_cache, fake_tuner=fake_tuner
                )
                self.assertEqual(runner_missing.dummy_runs, 0)
                self.assertEqual(loaded, [])

                # Cache reuse disabled: 0 dummy runs, does not load cache.
                loaded.clear()
                with autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False):
                    mr_no_cache = _make_model_runner()
                    runner_no_cache = self._run_warmup(
                        mr_no_cache, cache_path=existing_cache, fake_tuner=fake_tuner
                    )
                self.assertEqual(runner_no_cache.dummy_runs, 0)
                self.assertEqual(loaded, [])

                # Explicit --disable-flashinfer-autotune: 0 dummy runs, no cache load.
                loaded.clear()
                with get_exec().kernel.override(disable_flashinfer_autotune=True):
                    mr_disabled = _make_model_runner()
                    runner_disabled = self._run_warmup(
                        mr_disabled, cache_path=existing_cache, fake_tuner=fake_tuner
                    )
                self.assertEqual(runner_disabled.dummy_runs, 0)
                self.assertEqual(loaded, [])

            # Primary rank still runs autotune warmup forward normally.
            loaded.clear()
            with (
                get_exec().graph.override(
                    cuda_graph_config=_decode_cg_config(Backend.DISABLED)
                ),
                get_parallel().override(
                    tp_size=2, attn_dp_size=2, moe_ep_size=2, max_ep_size=4, pp_size=1
                ),
                get_exec().moe.override(
                    elastic_ep_backend="mooncake",
                    is_ep_offset_joiner=False,
                ),
            ):
                mr_primary = _make_model_runner()
                runner_primary = self._run_warmup(
                    mr_primary, cache_path=existing_cache, fake_tuner=fake_tuner
                )
                self.assertEqual(runner_primary.autotune_calls, 1)
                self.assertEqual(runner_primary.dummy_runs, 1)

    def test_maybe_load_cache_handles_mismatch_errors_and_readonly_cache_dir(self):
        mr = _make_model_runner()
        fake_flashinfer_mod = types.ModuleType("flashinfer")
        fake_flashinfer_mod.__version__ = "0.7.6"
        fake_autotuner_mod = types.ModuleType("flashinfer.autotuner")
        fake_flashinfer_mod.autotuner = fake_autotuner_mod

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            get_exec().graph.override(
                cuda_graph_config=_decode_cg_config(Backend.DISABLED)
            ),
            get_parallel().override(
                tp_size=2,
                attn_dp_size=2,
                moe_ep_size=2,
                max_ep_size=4,
                pp_size=1,
                tp_rank=0,
                pp_rank=0,
                dp_rank=0,
            ),
            get_exec().moe.override(
                elastic_ep_backend="mooncake",
                ep_join_mode="scale",
                is_ep_offset_joiner=True,
            ),
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
            patch.dict(
                sys.modules,
                {
                    "flashinfer": fake_flashinfer_mod,
                    "flashinfer.autotuner": fake_autotuner_mod,
                },
            ),
        ):
            cache_file = Path(tmpdir) / "rank_tp0_pp0_dp0.json"
            cache_file.write_text(json.dumps({"op": ["Runner", 1]}))

            # Metadata/environment mismatch: load_configs returns False.
            fake_autotuner_mod.AutoTuner = SimpleNamespace(
                get=lambda: SimpleNamespace(load_configs=lambda _p: False)
            )
            with (
                patch.object(
                    autotune, "flashinfer_autotune_cache_path", return_value=cache_file
                ),
                self.assertLogs(autotune.logger, level="INFO") as logs,
            ):
                self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(mr))
            joined = "\n".join(logs.output)
            self.assertIn("did not match", joined)
            self.assertNotIn("loaded cached tactics", joined)

            # Corrupt JSON / OSError / ValueError: warns and returns False.
            for label, exc in (
                ("json_decode_error", json.JSONDecodeError("bad", "{", 1)),
                ("os_error", FileNotFoundError("vanished")),
                ("value_error", ValueError("invalid schema")),
            ):

                def _raise(_p, _exc=exc):
                    raise _exc

                fake_autotuner_mod.AutoTuner = SimpleNamespace(
                    get=lambda: SimpleNamespace(load_configs=_raise)
                )
                with (
                    self.subTest(error=label),
                    patch.object(
                        autotune,
                        "flashinfer_autotune_cache_path",
                        return_value=cache_file,
                    ),
                    self.assertLogs(autotune.logger, level="WARNING") as logs,
                ):
                    self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(mr))
                self.assertIn("failed to load cached tactics", "\n".join(logs.output))

            # Read-only SGLANG_CACHE_DIR with real flashinfer_autotune_cache_path(..., create_dir=False):
            # must not create directories or raise PermissionError.
            ro_dir = Path(tmpdir) / "ro_cache"
            ro_dir.mkdir()
            ro_dir.chmod(0o555)
            try:
                with (
                    autotune.envs.SGLANG_CACHE_DIR.override(str(ro_dir)),
                    patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    patch.object(Path, "mkdir") as mock_mkdir,
                ):
                    self.assertFalse(autotune.maybe_load_flashinfer_autotune_cache(mr))
                    mock_mkdir.assert_not_called()
                self.assertEqual(list(ro_dir.iterdir()), [])
            finally:
                ro_dir.chmod(0o755)


if __name__ == "__main__":
    unittest.main()
