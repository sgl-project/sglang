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
from sglang.srt.runtime_context import get_context, get_parallel, get_resources
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase


class TestGlmLoopAutotuneSkips(CustomTestCase):
    def test_cuda_warmup_keeps_moe_tuning_with_fixed_bf16_tactics(self):
        """CUDA startup must not depend on the retired BF16 autotune helper.

        The fixed BF16 tactics need no profiling, while a GLM FP8 MoE still
        needs its FlashInfer tuning pass before graph capture.
        """
        for backend, quantization, expected in (
            ("flashinfer_trtllm", "fp8", True),
            ("triton", None, False),
        ):
            runner = SimpleNamespace(
                device="cuda",
                model=torch.nn.Module(),
                model_config=SimpleNamespace(quantization=quantization),
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                is_draft_worker=False,
            )
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(
                    model_path="dummy",
                    moe_runner_backend=backend,
                    moe_a2a_backend="none",
                    bf16_gemm_backend="cutedsl",
                ),
                patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
            ):
                self.assertEqual(
                    autotune.should_run_flashinfer_autotune(runner), expected
                )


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
