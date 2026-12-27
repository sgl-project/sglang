"""Shipped Muse Spark FlashInfer MoE tactics (routed FP4 and BF16 records): preloaded in the
managed autotune path ahead of auto-saved store entries, skipped when cache reuse is off or
metadata mismatches, and scoped to Muse Spark target models."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import ast
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.muse_spark import flashinfer_moe_tactics as shipped
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase

_BACKEND = "flashinfer_trtllm"
_ALLOWED_BACKENDS = {
    "flashinfer_trtllm": (
        "flashinfer::trtllm_fp4_block_scale_moe",
        "flashinfer::trtllm_bf16_moe",
    ),
    "flashinfer_prims_ts": (
        "flashinfer::prims_ts_fp4_block_scale_moe",
        "flashinfer::prims_ts_fp4_block_scale_moe_partitioned",
        "flashinfer::prims_ts_bf16_moe",
        "flashinfer::prims_ts_bf16_moe_partitioned",
    ),
}
_KEY = "('flashinfer::trtllm_fp4_block_scale_moe', 'MoERunner', ((128, 0),), ('Module', 8))"
_DUMMY_OP = "sglang_test::muse_spark_shipped_tactics"
_DUMMY_TIMES = {-1: 4.0, 0: 3.0, 1: 1.0, 2: 2.0}


def _dummy_runner():
    from flashinfer.autotuner import TunableRunner

    class DummyRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    return DummyRunner()


def _parse_tactic_key(key: str):
    """Parse a FlashInfer autotune cache key string without executing arbitrary code.

    Partitioned ``flashinfer_prims_ts`` keys embed ``PreparedWeightLayout(...)`` repr
    expressions inside ``extras``; replace those call reprs with quoted strings so
    ``ast.literal_eval`` can safely parse the enclosing tuple.
    """
    sanitized = re.sub(
        r"PreparedWeightLayout\([^()]*\)",
        lambda m: repr(m.group(0)),
        key,
    )
    return ast.literal_eval(sanitized)


def _runner(model_type="muse_spark", is_draft_worker=False):
    return SimpleNamespace(
        device="cuda",
        forward_stream=torch.cuda.Stream(),
        is_draft_worker=is_draft_worker,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestShippedMoeTactics(CustomTestCase):
    def setUp(self):
        from flashinfer.autotuner import AutoTuner, _collect_metadata

        self.tuner = AutoTuner.get()
        self.tuner.clear_cache()
        self.addCleanup(self._reset_tuner)
        self.metadata = _collect_metadata()
        shipped._tried.clear()
        self.addCleanup(shipped._tried.clear)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        major, minor = torch.cuda.get_device_capability()
        self.file = self.dir / shipped.shipped_tactics_file_name(
            f"sm{major}{minor}", _BACKEND
        )
        for context in (
            patch.object(shipped, "TACTICS_DIR", self.dir),
            patch.object(
                shipped,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(moe_runner_backend=_BACKEND)
                ),
            ),
        ):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def _reset_tuner(self):
        self.tuner.clear_cache()
        self.tuner._managed_cache = None
        self.tuner._managed_stores.clear()

    def _write(self, path, metadata, entries):
        path.write_text(json.dumps({"_metadata": metadata, **entries}))

    def test_shipped_tactic_overrides_managed_store_and_respects_cache_disable(self):
        from flashinfer import autotune_v2_reload
        from flashinfer.autotuner import AutoTuner, TuningConfig

        runner = _runner()
        managed_root = self.dir / "managed"
        inputs = [torch.zeros(8, 16)]
        config = TuningConfig()
        profiled = []

        def fake_profile(_self, _runner_obj, _inputs, tactic, _cfg, **_kw):
            profiled.append(tactic)
            return float(_DUMMY_TIMES[tactic])

        with (
            patch.object(
                autotune, "_process_managed_cache_root", return_value=managed_root
            ),
            patch.object(
                autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
            ),
            patch.object(
                autotune,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(moe_runner_backend=_BACKEND),
                    deterministic=SimpleNamespace(enable_deterministic_inference=False),
                ),
            ),
            patch.object(
                autotune, "should_run_flashinfer_autotune", return_value=True
            ),
            patch.object(AutoTuner, "_profile_single_kernel", fake_profile),
            # TP 4 like the shipped file; a None CPU group keeps the timing reduction local.
            get_parallel().override(
                tp_group=SimpleNamespace(world_size=4, cpu_group=None)
            ),
        ):
            # 1. Seed the managed store on disk with auto-tuned winner tactic=1 (no shipped file).
            with autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True):
                autotune.attach_flashinfer_managed_autotune_cache(runner)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    _, chosen = self.tuner.choose_one(
                        _DUMMY_OP, [_dummy_runner()], config, inputs
                    )
                self.assertEqual(chosen, 1)
                self.assertTrue(profiled)

            # Read the exact cache key persisted to the managed store on disk.
            (entry_file,) = managed_root.rglob("entries/*.json")
            dummy_key = json.loads(entry_file.read_text())["key"]

            # 2. Simulate restart with a shipped file specifying tactic=2 for the same key.
            self._write(self.file, self.metadata, {dummy_key: ["DummyRunner", 2]})
            self._reset_tuner()
            autotune_v2_reload()
            shipped._tried.clear()
            profiled.clear()

            # Cache reuse on: shipped tactic (2) takes precedence over managed store (1),
            # without re-profiling, and persists into serving after the context exits.
            with autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True):
                autotune.attach_flashinfer_managed_autotune_cache(runner)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    _, chosen = self.tuner.choose_one(
                        _DUMMY_OP, [_dummy_runner()], config, inputs
                    )
                self.assertEqual(chosen, 2)
                self.assertFalse(profiled)
                _, served = self.tuner.choose_one(
                    _DUMMY_OP, [_dummy_runner()], config, inputs
                )
                self.assertEqual(served, 2)

            # 3. Cache reuse off: shipped tactics are bypassed and fresh tuning picks 1.
            self._reset_tuner()
            autotune_v2_reload()
            shipped._tried.clear()
            profiled.clear()
            fresh_root = self.dir / "managed_fresh"
            with (
                patch.object(
                    autotune, "_process_managed_cache_root", return_value=fresh_root
                ),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
            ):
                autotune.attach_flashinfer_managed_autotune_cache(runner)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    _, chosen = self.tuner.choose_one(
                        _DUMMY_OP, [_dummy_runner()], config, inputs
                    )
                self.assertEqual(chosen, 1)
                self.assertTrue(profiled)

    def test_disable_autotune_still_serves_shipped_tactics(self):
        from flashinfer import autotune_v2_reload
        from flashinfer.autotuner import AutoTuner, TuningConfig

        runner = _runner()
        inputs = [torch.zeros(8, 16)]
        uncovered_inputs = [torch.zeros(16, 16)]
        config = TuningConfig()
        dummy_key = AutoTuner._get_cache_key(
            _DUMMY_OP,
            _dummy_runner(),
            tuple(self.tuner._get_input_sizes(inputs)),
            config,
            _dummy_runner().get_cache_key_extras(inputs),
        ).file_key
        self._write(self.file, self.metadata, {dummy_key: ["DummyRunner", 2]})

        def _exec_cfg(*, deterministic: bool = False):
            return SimpleNamespace(
                moe=SimpleNamespace(moe_runner_backend=_BACKEND),
                kernel=SimpleNamespace(disable_flashinfer_autotune=True),
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=deterministic
                ),
            )

        # 1. --disable-flashinfer-autotune with cache reuse on: shipped tactics load
        #    for covered shapes; uncovered shapes fall back to default (-1).
        with (
            patch.object(autotune, "_process_managed_cache_root", return_value=None),
            patch.object(autotune, "get_exec", return_value=_exec_cfg()),
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
        ):
            autotune.attach_flashinfer_managed_autotune_cache(runner)
            _, chosen = self.tuner.choose_one(
                _DUMMY_OP, [_dummy_runner()], config, inputs
            )
            _, fallback = self.tuner.choose_one(
                _DUMMY_OP, [_dummy_runner()], config, uncovered_inputs
            )
        self.assertEqual(chosen, 2)
        self.assertEqual(fallback, -1)

        # 2. Deterministic inference skips shipped tactics even with cache reuse on.
        self._reset_tuner()
        autotune_v2_reload()
        shipped._tried.clear()
        with (
            patch.object(autotune, "_process_managed_cache_root", return_value=None),
            patch.object(
                autotune, "get_exec", return_value=_exec_cfg(deterministic=True)
            ),
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
        ):
            autotune.attach_flashinfer_managed_autotune_cache(runner)
            _, chosen = self.tuner.choose_one(
                _DUMMY_OP, [_dummy_runner()], config, inputs
            )
        self.assertEqual(chosen, -1)

        # 3. SGLANG_FLASHINFER_AUTOTUNE_CACHE=0 skips shipped tactics too.
        self._reset_tuner()
        autotune_v2_reload()
        shipped._tried.clear()
        with (
            patch.object(autotune, "_process_managed_cache_root", return_value=None),
            patch.object(autotune, "get_exec", return_value=_exec_cfg()),
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
        ):
            autotune.attach_flashinfer_managed_autotune_cache(runner)
            _, chosen = self.tuner.choose_one(
                _DUMMY_OP, [_dummy_runner()], config, inputs
            )
        self.assertEqual(chosen, -1)

    def test_metadata_mismatch_falls_back_to_autotune(self):
        self._write(
            self.file,
            {**self.metadata, "flashinfer_version": "0.0.0"},
            {_KEY: ["MoERunner", [16, 67]]},
        )
        with self.assertLogs(shipped.logger, level="WARNING") as logs:
            self.assertFalse(shipped.preload_shipped_moe_tactics(_runner(), self.tuner))
        self.assertIn("autotuning those shapes", logs.output[0])
        self.assertNotIn(_KEY, self.tuner._file_configs)
        # Reported once; later autotune passes do not retry the file.
        self.assertFalse(shipped.preload_shipped_moe_tactics(_runner(), self.tuner))

    def test_only_muse_spark_targets(self):
        self._write(self.file, self.metadata, {_KEY: ["MoERunner", [16, 67]]})
        self.assertIsNone(shipped.shipped_tactics_file(_runner(model_type="llama")))
        self.assertIsNone(shipped.shipped_tactics_file(_runner(is_draft_worker=True)))
        self.assertEqual(shipped.shipped_tactics_file(_runner()), self.file)
        with patch.object(
            shipped,
            "get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(moe_runner_backend="triton")
            ),
        ):
            self.assertIsNone(shipped.shipped_tactics_file(_runner()))


class TestShippedMoeTacticFiles(CustomTestCase):
    def test_files_are_muse_moe_records(self):
        files = sorted(shipped.TACTICS_DIR.glob("*.json"))
        self.assertTrue(files)
        for path in files:
            arch_part, sep, backend = path.stem.partition("_")
            self.assertEqual(sep, "_")
            self.assertTrue(arch_part.startswith("arch=sm"))
            self.assertIn(backend, _ALLOWED_BACKENDS)
            data = json.loads(path.read_text())
            self.assertIn("flashinfer_version", data.pop("_metadata"))
            self.assertTrue(data)
            for key, record in data.items():
                op, runner, shapes, extras = _parse_tactic_key(key)
                self.assertIn(op, _ALLOWED_BACKENDS[backend])
                self.assertEqual(record[0], runner)
                # Muse Spark: top-8 of 256 experts, local experts = 256 / EP.
                if backend == "flashinfer_prims_ts":
                    extras_map = dict(extras)
                    top_k = extras_map["top_k"]
                    local_num_experts = extras_map["num_local_experts"]
                    global_num_experts = extras_map["num_experts"]
                else:
                    top_k, local_num_experts, global_num_experts = extras[1:4]
                self.assertEqual((top_k, global_num_experts), (8, 256))
                self.assertGreater(local_num_experts, 0)
                self.assertEqual(global_num_experts % local_num_experts, 0)
                tile_n, config = record[1]
                self.assertIn(tile_n, (8, 16, 32, 64, 128, 192, 256, 512))

    @unittest.skipUnless(
        importlib.util.find_spec("flashinfer") is not None,
        "FlashInfer is not installed",
    )
    def test_files_match_installed_flashinfer_version(self):
        import flashinfer

        installed_version = flashinfer.__version__
        for path in sorted(shipped.TACTICS_DIR.glob("*.json")):
            metadata = json.loads(path.read_text()).get("_metadata", {})
            self.assertEqual(
                metadata.get("flashinfer_version"),
                installed_version,
                f"{path.name} targets FlashInfer {metadata.get('flashinfer_version')!r}, "
                f"but installed version is {installed_version!r}.",
            )


if __name__ == "__main__":
    unittest.main()
