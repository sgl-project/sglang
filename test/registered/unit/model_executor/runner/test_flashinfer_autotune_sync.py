"""FlashInfer autotune keeps loaded tactics across the target and draft phases.

Cross-rank agreement needs no gate here: over the TP group set by
``_autotune_process_group``, FlashInfer reduces the timings and checks every
cache hit, so a rank whose cache misses or disagrees makes every rank
re-profile that entry.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=22, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.test.test_utils import CustomTestCase


class TestFP4PrefillBuckets(CustomTestCase):
    def test_preserves_verify_profiles(self):
        buckets = autotune._fp4_prefill_buckets
        self.assertEqual(buckets(64, 1024), ())
        self.assertEqual(buckets(64, -1), ())
        self.assertEqual(
            buckets(1024, 8192), (1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096)
        )
        # Verify M=1100 already owns the 1280 cache key.
        self.assertEqual(buckets(1100, 1280), ())
        self.assertEqual(buckets(1100, 1600), (1536, 1600))
        self.assertEqual(buckets(4096, 8192), ())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA weights required")
    def test_distinct_loaded_shapes(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            packed_modules_mapping={},
        )

        def layer(n, k):
            linear = LinearBase(
                input_size=k,
                output_size=n,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
            )
            linear.weight = torch.empty((n, k // 2), device="cuda", dtype=torch.uint8)
            return linear

        gate, down = layer(512, 128), layer(128, 256)
        model = torch.nn.ModuleList(
            [gate, layer(512, 128), down, layer(0, 128), torch.nn.Linear(4, 4)]
        )
        self.assertEqual(list(autotune._distinct_fp4_layers(model)), [gate, down])

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
        "SM12x CUTLASS required",
    )
    def test_preserves_small_gemm_tactics(self):
        from flashinfer.autotuner import AutoTuner
        from flashinfer.autotuner import autotune as tune

        tuner = AutoTuner.get()
        tuner.clear_cache()
        self.addCleanup(tuner.clear_cache)
        layer = torch.nn.Module()
        layer.params_dtype = torch.bfloat16
        layer.weight = torch.zeros((256, 128), dtype=torch.uint8, device="cuda")
        layer.weight_scale_interleaved = torch.zeros(
            (256, 16), dtype=torch.float8_e4m3fn, device="cuda"
        )
        layer.alpha = torch.ones((), device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), tune(True):
            from flashinfer import mm_fp4

            mm_fp4(
                layer.weight,
                layer.weight.T,
                layer.weight_scale_interleaved,
                layer.weight_scale_interleaved.T,
                layer.alpha,
                layer.params_dtype,
                backend="cutlass",
            )
            before = dict(tuner.profiling_cache)
            self.assertTrue(before)
            autotune._tune_fp4_layers([layer], (1280, 1536))
            for key, value in before.items():
                self.assertEqual(tuner.profiling_cache[key], value)
            added = tuner.profiling_cache.keys() - before.keys()
            self.assertEqual({key.nearest_profile[0][0] for key in added}, {1280, 1536})


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneCachePhases(CustomTestCase):
    """Loaded target tactics survive draft warmup, unless cache reuse is off."""

    def test_target_and_draft_cache_reuse(self):
        from flashinfer.autotuner import AutoTuner, _collect_metadata

        tuner = AutoTuner.get()
        tuner.clear_cache()
        self.addCleanup(tuner.clear_cache)
        runner = SimpleNamespace(
            device="cuda", forward_stream=torch.cuda.Stream(), is_draft_worker=False
        )
        # The process-wide store decision this target records.
        self.addCleanup(setattr, get_resources(), "flashinfer_autotune_root", None)
        with tempfile.TemporaryDirectory() as directory:
            target, draft = (
                Path(directory) / name for name in ("target.json", "draft.json")
            )
            for path, key, tactic in (
                (target, "target_prefill", 7),
                (draft, "draft_decode", 3),
            ):
                path.write_text(
                    json.dumps(
                        {"_metadata": _collect_metadata(), key: ["TestRunner", tactic]}
                    )
                )
            with (
                # The per-rank JSON cache, which multi-rank and MegaMoE keep.
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    side_effect=[target, draft, draft],
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    self.assertEqual(
                        tuner._file_configs["target_prefill"], ("TestRunner", 7)
                    )
                # No profiling: this models a restart that loads tactics from disk.
                self.assertFalse(tuner.profiling_cache)
                with autotune.flashinfer_autotune_context(runner, run_lm_head=False):
                    pass
                saved = json.loads(draft.read_text())
                self.assertEqual(saved["target_prefill"], ["TestRunner", 7])
                self.assertEqual(saved["draft_decode"], ["TestRunner", 3])
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertNotIn("target_prefill", tuner._file_configs)
                    self.assertNotIn("draft_decode", tuner._file_configs)


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneProfileReplays(CustomTestCase):
    """SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS is forwarded uniformly to autotune."""

    def test_replays_forwarded_to_autotune(self):
        import contextlib

        import flashinfer.autotuner as fi_autotuner

        seen = []

        @contextlib.contextmanager
        def fake_autotune(*args, **kwargs):
            if "cuda_graph_profile_replays" in kwargs:
                seen.append(kwargs["cuda_graph_profile_replays"])
            yield

        orig_capture_stream = torch.cuda.graph.default_capture_stream
        torch.cuda.graph.default_capture_stream = None
        self.addCleanup(
            setattr, torch.cuda.graph, "default_capture_stream", orig_capture_stream
        )

        runner = SimpleNamespace(
            device="cuda",
            forward_stream=torch.cuda.Stream(),
            is_draft_worker=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "tactics.json"
            with (
                patch.object(
                    autotune,
                    "uses_flashinfer_managed_autotune_cache",
                    return_value=False,
                ),
                patch.object(
                    autotune,
                    "flashinfer_autotune_cache_path",
                    return_value=cache_path,
                ),
                patch.object(
                    autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
                ),
                patch.object(
                    autotune,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(moe_runner_backend="flashinfer_cutedsl")
                    ),
                ),
                patch.object(fi_autotuner, "autotune", side_effect=fake_autotune),
                autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False),
                get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
            ):
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        20
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
                with (
                    autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.override(
                        None
                    ),
                    autotune.flashinfer_autotune_context(runner, run_lm_head=False),
                ):
                    self.assertEqual(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
        self.assertEqual(seen, [20, None])


if __name__ == "__main__":
    unittest.main()
