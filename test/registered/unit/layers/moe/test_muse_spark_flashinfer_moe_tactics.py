"""Shipped Muse Spark FlashInfer MoE tactics (routed FP4 and BF16 records): preloaded ahead of
auto-saved user caches, skipped on a metadata mismatch, and only for Muse Spark target models."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import ast
import importlib.util
import json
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


def _parse_tactic_key(key: str):
    """Parse a FlashInfer autotune cache key string without executing arbitrary code.

    Partitioned ``flashinfer_prims_ts`` keys embed ``PreparedWeightLayout(...)`` repr
    nodes inside ``extras``; replace non-literal call expressions with their source text
    so ``ast.literal_eval`` can still parse the enclosing tuple safely.
    """
    tree = ast.parse(key, mode="eval")

    class _SanitizeCalls(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            return ast.Constant(value=ast.unparse(node))

    sanitized = ast.fix_missing_locations(_SanitizeCalls().visit(tree))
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
        self.addCleanup(self.tuner.clear_cache)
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

    def _write(self, path, metadata, entries):
        path.write_text(json.dumps({"_metadata": metadata, **entries}))

    def test_shipped_tactic_overrides_existing_user_cache(self):
        other_key = _KEY.replace("128", "256")
        self._write(self.file, self.metadata, {_KEY: ["MoERunner", [16, 67]]})
        user_cache = self.dir / "user.json"
        self._write(
            user_cache,
            self.metadata,
            {
                _KEY: ["MoERunner", [32, 109]],
                other_key: ["MoERunner", [64, 99]],
            },
        )
        runner = _runner()
        with (
            patch.object(
                autotune, "uses_flashinfer_managed_autotune_cache", return_value=False
            ),
            patch.object(
                autotune,
                "flashinfer_autotune_cache_path",
                return_value=user_cache,
            ),
            patch.object(autotune, "get_flashinfer_autotune_skip_ops", return_value=set()),
            patch.object(
                autotune,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(moe_runner_backend=_BACKEND)),
            ),
            autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
            # TP 4 like the shipped file; a None CPU group keeps the timing reduction local.
            get_parallel().override(tp_group=SimpleNamespace(world_size=4, cpu_group=None)),
        ):
            # Shipped tactic overrides the overlapping key while keeping other cached entries.
            with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                self.assertEqual(self.tuner._file_configs[_KEY], ("MoERunner", (16, 67)))
                self.assertEqual(
                    self.tuner._file_configs[other_key], ("MoERunner", (64, 99))
                )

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
                f"but installed version is {installed_version!r}; regenerate with "
                "benchmark/kernels/muse_spark/collect_flashinfer_moe_tactics.py",
            )


if __name__ == "__main__":
    unittest.main()
