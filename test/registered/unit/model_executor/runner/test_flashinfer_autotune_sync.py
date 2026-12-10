"""FlashInfer autotune must reach the same tactics on every TP rank.

Without a cross-rank reduction each rank's ``argmin`` follows local timing noise
(measured: 20/20 tuned MoE shapes diverged across 4 ranks on gpt-oss-120b). The
reduction holds only if ranks also enter tuning with the same cache, so these
cover that gate and the digest it decides on.
"""

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=22, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import json
import multiprocessing
import os
import tempfile
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    _autotune_cache_digest,
    _drop_diverged_autotune_cache,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase, find_available_port, run_in_child

ENV = {"flashinfer_version": "0.6.17", "gpu": "NVIDIA GB300"}


def _gate_worker(rank, world_size, master_port, cache_paths, writer):
    """Run the entry gate on one rank per cache; report which caches survived."""
    try:
        os.environ.update(
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            MASTER_ADDR="localhost",
            MASTER_PORT=str(master_port),
        )
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        kept = []
        for cache_path in cache_paths:
            _drop_diverged_autotune_cache(Path(cache_path), dist.group.WORLD, ENV)
            kept.append(Path(cache_path).is_file())
        writer.send(("ok", kept))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        writer.send(("error", f"{e}"))
    finally:
        writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


class TestAutotuneCacheDigest(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _write(self, name: str, configs) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(configs))
        return path

    def _digest(self, path: Path, env=ENV) -> str:
        return _autotune_cache_digest(path, env)

    def test_unusable_caches_read_as_empty(self):
        # Files yielding no loadable entries must digest alike, whichever way
        # they are unusable; a non-dict also has to not raise.
        self.assertEqual(self._digest(self.dir / "absent.json"), "")
        corrupt = self.dir / "corrupt.json"
        corrupt.write_text("{not json")
        self.assertEqual(self._digest(corrupt), "")
        self.assertEqual(self._digest(self._write("null.json", None)), "")
        self.assertEqual(self._digest(self._write("list.json", [])), "")

    def test_metadata_stamp_decides_whether_entries_load(self):
        # Equal tactics, different stamps: one rank loads them, the other
        # ignores the file.
        rank0 = self._write("rank0.json", {"_metadata": {"cublas": "12.8"}, "op": 7})
        rank1 = self._write("rank1.json", {"_metadata": {"cublas": "12.9"}, "op": 7})
        self.assertNotEqual(self._digest(rank0), self._digest(rank1))

    def test_environment_is_part_of_the_load_decision(self):
        # Same file, drifted environment on one rank: that rank loads nothing.
        cache = self._write("rank.json", {"_metadata": {"cublas": "12.8"}, "op": 7})
        self.assertNotEqual(
            self._digest(cache), self._digest(cache, {**ENV, "gpu": "NVIDIA B200"})
        )

    def test_key_order_does_not_matter(self):
        # Pins sort_keys: the same tactics must digest alike in any order.
        rank0 = self._write("rank0.json", {"a": 1, "b": 2})
        rank1 = self._write("rank1.json", {"b": 2, "a": 1})
        self.assertEqual(self._digest(rank0), self._digest(rank1))


class TestDropDivergedAutotuneCache(CustomTestCase):
    """The gate itself, over a real gloo group and real files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _run_gate(self, scenarios) -> list:
        """Gate each scenario's per-rank caches in one launch; return what each
        rank kept, per scenario."""
        world_size = len(scenarios[0])
        port = find_available_port(23456)
        # A forked child reuses this process's imports, but cannot reach the CUDA
        # driver once this process may have; a GPU host keeps spawn.
        ctx = multiprocessing.get_context(
            "spawn" if torch.cuda.is_available() else "fork"
        )
        procs, readers = [], []
        for rank in range(world_size):
            paths = []
            for index, per_rank_configs in enumerate(scenarios):
                path = self.dir / f"scenario{index}_rank{rank}.json"
                path.write_text(json.dumps(per_rank_configs[rank]))
                paths.append(str(path))
            reader, writer = ctx.Pipe(duplex=False)
            proc = ctx.Process(
                target=run_in_child,
                args=(_gate_worker, rank, world_size, port, paths, writer),
            )
            proc.start()
            writer.close()
            procs.append(proc)
            readers.append(reader)
        results = [r.recv() for r in readers]
        for proc in procs:
            proc.join(timeout=120)
        for status, value in results:
            self.assertEqual(status, "ok", msg=value)
        return [list(kept) for kept in zip(*(value for _, value in results))]

    def test_matching_caches_are_kept_and_diverged_ones_dropped_everywhere(self):
        # A rank that kept a diverged cache would skip profiles its peer still runs.
        meta = {"_metadata": {"cublas": "12.8"}}
        matching = {**meta, "op": 7}
        kept = self._run_gate(
            [[matching, matching], [{**meta, "op": 7}, {**meta, "op": 8}]]
        )
        self.assertEqual(kept, [[True, True], [False, False]])


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestAutotuneCachePhases(CustomTestCase):
    """Loaded target tactics survive draft warmup, unless cache reuse is off."""

    def test_target_and_draft_cache_reuse(self):
        from flashinfer.autotuner import AutoTuner, _collect_metadata

        tuner = AutoTuner.get()
        tuner.clear_cache()
        self.addCleanup(tuner.clear_cache)
        runner = SimpleNamespace(device="cuda", forward_stream=torch.cuda.Stream())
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
                    self.assertIs(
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
                    self.assertIs(
                        torch.cuda.graph.default_capture_stream,
                        runner.forward_stream,
                    )
                self.assertIsNone(torch.cuda.graph.default_capture_stream)
        self.assertEqual(seen, [20, None])


if __name__ == "__main__":
    unittest.main()
