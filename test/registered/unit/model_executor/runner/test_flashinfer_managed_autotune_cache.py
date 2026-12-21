"""Startups keep tuned tactics in FlashInfer's managed store.

The lifecycle cases drive SGLang's autotune context against FlashInfer's real
AutoTuner and store. Only the GPU timing is replaced, by a table, so each case
knows which tactic must win and can tell a profiled startup from one served by
the store. A restart drops every in-memory winner and re-reads the store, which
is what a new process attaching the same root sees.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_parallel,
    get_resources,
    override_platform,
)
from sglang.test.test_utils import CustomTestCase

OP = "sglang_test::managed_cache"
OTHER_OP = "sglang_test::managed_cache_other"
# Tactic 1 wins; -1 is FlashInfer's default, which races in every tuning pass.
TIMES = {-1: 4.0, 0: 3.0, 1: 1.0, 2: 2.0}
# A startup that profiled under these would pick 2, one served by the store 1.
SHIFTED_TIMES = {-1: 4.0, 0: 3.0, 1: 5.0, 2: 0.5}


def _dummy_runner():
    from flashinfer.autotuner import TunableRunner

    class DummyRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    return DummyRunner()


def _model_runner(is_draft_worker=False):
    return SimpleNamespace(
        device="cuda",
        gpu_id=torch.cuda.current_device() if torch.cuda.is_available() else 0,
        forward_stream=torch.cuda.Stream() if torch.cuda.is_available() else None,
        is_draft_worker=is_draft_worker,
        # Read by the JSON cache path only.
        dtype=torch.bfloat16,
        model_config=SimpleNamespace(hf_config=None, quantization=None),
    )


class _PublishedConfig(CustomTestCase):
    """A published single-rank configuration with cache reuse on."""

    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.enter(autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True))

    def enter(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestManagedAutotuneCache(_PublishedConfig):
    def setUp(self):
        super().setUp()
        from flashinfer import autotune_v2_reload
        from flashinfer.autotuner import AutoTuner, TuningConfig

        self.tuner = AutoTuner.get()
        self.config = TuningConfig()
        self.reload = autotune_v2_reload
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache_dir = Path(directory.name)
        for context in (
            # One rank; the JSON cache path names its file after these.
            get_parallel().override(
                tp_group=SimpleNamespace(world_size=1), tp_rank=0, pp_rank=0, dp_rank=0
            ),
            autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_dir)),
            # The store is validated per architecture; state that this GPU is.
            patch.object(
                autotune,
                "_MANAGED_AUTOTUNE_CACHE_SM_MAJORS",
                (torch.cuda.get_device_capability()[0],),
            ),
            # These runners stand in for ones whose warmup tunes.
            patch.object(autotune, "_supports_flashinfer_autotune", return_value=True),
            patch.object(AutoTuner, "_profile_single_kernel", self._profile),
        ):
            self.enter(context)

        self.times = dict(TIMES)
        self.profiled = []
        self.target = _model_runner()
        self.draft = _model_runner(is_draft_worker=True)
        self.tuner.clear_cache()
        self.addCleanup(self._detach)

    def _profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        self.profiled.append(tactic)
        return float(self.times[tactic])

    def _detach(self):
        # A process attaches one store for its lifetime; tests share a process.
        self.tuner.clear_cache()
        self.tuner._managed_cache = None
        self.tuner._managed_stores.clear()
        get_resources().flashinfer_autotune_root = None
        get_resources().flashinfer_autotune_run_id = None

    def _choose(self, op=OP):
        inputs = [torch.zeros(8, 16)]
        return self.tuner.choose_one(op, [_dummy_runner()], self.config, inputs)[1]

    def _tune(self, *ops, runner=None):
        with autotune.flashinfer_autotune_context(
            runner or self.target, run_lm_head=False
        ):
            return [self._choose(op) for op in ops or (OP,)]

    def _restart(self):
        self.tuner.clear_cache()
        self.reload()
        self.profiled.clear()
        autotune.attach_flashinfer_managed_autotune_cache(self.target)

    def _root(self):
        return autotune.flashinfer_managed_autotune_cache_root()

    def _entries(self):
        return sorted(self._root().glob("v2/*/entries/*.json"))

    def _entry_for(self, op):
        # The key holds the op's repr; the quotes keep OP from matching OTHER_OP.
        (path,) = [
            p for p in self._entries() if repr(op) in json.loads(p.read_text())["key"]
        ]
        return path

    def test_cold_start_publishes_and_serving_reads_the_store(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(), [1])
        self.assertEqual(sorted(self.profiled), [-1, 0, 1, 2])
        (entry,) = self._entries()
        self.assertEqual(json.loads(entry.read_text())["tactic"], 1)
        # Serving runs outside any autotune context.
        self.profiled.clear()
        self.assertEqual(self._choose(), 1)
        self.assertEqual(self.profiled, [])

    def test_warm_restart_serves_the_published_winner_without_profiling(self):
        self._tune()
        self.times = dict(SHIFTED_TIMES)
        for _ in range(2):
            self._restart()
            self.assertEqual(self._tune(), [1])
            self.assertEqual(self._choose(), 1)
            self.assertEqual(self.profiled, [])

    def test_a_solo_elastic_ep_joiner_serves_the_store_without_tuning(self):
        elastic = (
            get_parallel().override(max_world_size=4, max_ep_size=4),
            get_exec().moe.override(elastic_ep_backend="mooncake"),
        )
        for context in elastic:
            self.enter(context)
        # A rank of the primary tunes and publishes its winner.
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(), [1])
        # A new process: a scale joiner with the same local ranks and layout, whose
        # warmup runs alone (no deferred decode-graph recapture).
        self._detach()
        self.profiled.clear()
        self.times = dict(SHIFTED_TIMES)
        joiner = _model_runner()
        joiner._joiner_ready_is_deferred = lambda: False
        with (
            get_parallel().override(ep_join_rank_offset=2),
            get_exec().moe.override(is_ep_offset_joiner=True),
        ):
            # What BaseRunner._warmup runs for it.
            autotune.attach_flashinfer_managed_autotune_cache(joiner)
            self.assertFalse(autotune.should_run_flashinfer_autotune(joiner))
            self.assertTrue(autotune.maybe_load_flashinfer_autotune_cache(joiner))
            self.assertEqual(self._choose(), 1)
        self.assertEqual(self.profiled, [])

    def test_partial_store_tunes_only_the_missing_entry(self):
        self._tune(OP, OTHER_OP)
        self._entry_for(OTHER_OP).unlink()
        self.times = dict(SHIFTED_TIMES)
        self._restart()
        self.assertEqual(self._tune(OP, OTHER_OP), [1, 2])
        self.assertEqual(sorted(self.profiled), [-1, 0, 1, 2])
        self.assertEqual(json.loads(self._entry_for(OTHER_OP).read_text())["tactic"], 2)

    def test_corrupt_entry_is_retuned_and_republished(self):
        self._tune()
        entry = self._entry_for(OP)
        entry.write_text(entry.read_text()[:-7])
        self.times = dict(SHIFTED_TIMES)
        self._restart()
        self.assertEqual(self._tune(), [2])
        self.assertEqual(json.loads(self._entry_for(OP).read_text())["tactic"], 2)

    def test_reuse_off_tunes_a_fresh_store_and_leaves_the_canonical_one(self):
        self._tune()
        (canonical,) = self._entries()
        published = canonical.read_bytes()
        self.times = dict(SHIFTED_TIMES)
        with autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False):
            self._restart()
            fresh_root = self._root()
            self.assertEqual(fresh_root.parent.name, "runs")
            # Every tactic is profiled again, and the new winner kept apart.
            self.assertEqual(self._tune(), [2])
            self.assertEqual(sorted(self.profiled), [-1, 0, 1, 2])
            (fresh,) = fresh_root.glob("v2/*/entries/*.json")
            self.assertEqual(json.loads(fresh.read_text())["tactic"], 2)
        self.assertEqual(canonical.read_bytes(), published)
        # Reuse back on serves the canonical winner without profiling.
        self._restart()
        self.assertEqual(self._tune(), [1])
        self.assertEqual(self.profiled, [])

    def test_unwritable_root_still_serves_what_it_tuned(self):
        blocker = self.cache_dir / "not_a_directory"
        blocker.write_text("")
        with autotune.envs.SGLANG_CACHE_DIR.override(str(blocker)):
            self.assertEqual(self._tune(), [1])
            self.profiled.clear()
            self.assertEqual(self._choose(), 1)
            self.assertEqual(self.profiled, [])

    def test_skipped_op_is_neither_profiled_nor_published(self):
        with get_exec().kernel.override(flashinfer_autotune_skip_ops=[OP]):
            self._tune(OP)
            self.assertEqual(self.profiled, [])
            self.assertEqual(self._entries(), [])

    def test_draft_tuning_keeps_the_targets_winners(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(OP), [1])
        autotune.attach_flashinfer_managed_autotune_cache(self.draft)
        self.times = {**TIMES, 1: 5.0, 2: 0.5}
        self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [2])
        self.profiled.clear()
        self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
        self._restart()
        self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
        self.assertEqual(self.profiled, [])

    def _dp_attention_rank(self):
        """Rank 1 of two-way tensor parallelism with two attention-DP ranks."""
        return get_parallel().override(
            max_world_size=2,
            tp_size=2,
            tp_rank=1,
            dp_rank=1,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=2,
            attn_dp_rank=1,
            moe_tp_size=2,
            tp_group=SimpleNamespace(world_size=2, cpu_group=None),
        )

    def _narrowed_draft(self):
        """What patch_tensor_parallel_group installs for a draft that owns its
        attention."""
        return get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            moe_ep_size=1,
            moe_dp_size=1,
            moe_tp_size=1,
            tp_group=SimpleNamespace(world_size=1, cpu_group=None),
        )

    def test_a_draft_under_dp_attention_keeps_the_targets_store(self):
        with self._dp_attention_rank():
            target_root = self._root()
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
            self.assertEqual(self._tune(OP), [1])
            with self._narrowed_draft():
                self.assertNotEqual(self._root(), target_root)
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.times = {**TIMES, 1: 5.0, 2: 0.5}
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [2])
            # The target's lookups after the draft attached still read its winners.
            self.profiled.clear()
            self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
            self._restart()
            self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
            self.assertEqual(self.profiled, [])

    def test_a_draft_tunes_into_the_store_of_a_target_that_tunes_nothing(self):
        with self._dp_attention_rank():
            with patch.object(
                autotune, "_supports_flashinfer_autotune", return_value=False
            ):
                autotune.attach_flashinfer_managed_autotune_cache(self.target)
            with self._narrowed_draft():
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
            # The draft's winner is in the target's store.
            self.assertEqual(self._entries(), [self._entry_for(OTHER_OP)])

    def test_a_draft_follows_a_target_that_keeps_the_json_cache(self):
        # A GPU the managed store doesn't cover keeps the JSON cache.
        with patch.object(autotune, "_MANAGED_AUTOTUNE_CACHE_SM_MAJORS", ()):
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
        # Stands in for a draft whose own check would pick the managed store.
        self.assertTrue(autotune.uses_flashinfer_managed_autotune_cache())
        autotune.attach_flashinfer_managed_autotune_cache(self.draft)
        self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
        self.assertEqual(self._entries(), [])
        self.assertIsNone(self.tuner._managed_cache)

    def test_a_draft_on_the_last_pipeline_stage_tunes_into_that_stages_store(self):
        # The last of two pipeline stages, where an EAGLE draft runs.
        with get_parallel().override(max_world_size=2, pp_size=2, pp_rank=1):
            stage_root = self._root()
            self.assertEqual(stage_root.name, "rank_tp0_pp1_dp0")
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
            self.assertEqual(self._tune(OP), [1])
            # What draft_pp_context installs: one pipeline stage, which names
            # another store.
            with get_parallel().override(pp_size=1, pp_rank=0):
                draft_root = self._root()
                self.assertNotEqual(draft_root, stage_root)
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
            self.assertEqual(
                sorted(self._entries()), sorted(map(self._entry_for, (OP, OTHER_OP)))
            )
            self.assertEqual(list(draft_root.glob("v2/*/entries/*.json")), [])

    def test_a_rebuilt_engine_draft_does_not_reuse_the_earlier_store(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(OP), [1])
        # The next engine in this process; its target tunes nothing.
        self.enter(
            autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_dir / "next"))
        )
        with patch.object(
            autotune, "_supports_flashinfer_autotune", return_value=False
        ):
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
        autotune.attach_flashinfer_managed_autotune_cache(self.draft)
        self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
        # The draft's winner is in the new engine's store, not the earlier one.
        self.assertEqual(self._entries(), [self._entry_for(OTHER_OP)])

    def _two_ranks(self, tp_rank=0, cpu_group=None):
        """One rank of a two-way tensor-parallel group, attention and MoE alike."""
        return get_parallel().override(
            max_world_size=2,
            tp_size=2,
            attn_tp_size=2,
            moe_tp_size=2,
            tp_rank=tp_rank,
            attn_tp_rank=tp_rank,
            tp_group=SimpleNamespace(world_size=2, cpu_group=cpu_group),
        )

    def test_each_rank_of_a_multi_rank_deployment_has_its_own_store(self):
        self.assertFalse(self._root().name.startswith("rank_"))
        roots = []
        for tp_rank in (0, 1):
            with self._two_ranks(tp_rank):
                roots.append(self._root().name)
        self.assertEqual(roots, ["rank_tp0_pp0_dp0", "rank_tp1_pp0_dp0"])

    def test_managed_tuning_agrees_over_the_tp_group(self):
        from flashinfer.autotuner import get_autotune_process_group

        group = object()
        with self._two_ranks(cpu_group=group):
            with autotune.flashinfer_autotune_context(self.target, run_lm_head=False):
                self.assertIs(get_autotune_process_group(), group)
        self.assertIsNone(get_autotune_process_group())

    def test_megamoe_prepares_its_profiles_in_either_cache_pass(self):
        # Outside the profile context, MegaMoE serves untuned workspaces silently.
        from sglang.srt.layers.moe import flashinfer_megamoe_autotune as megamoe

        self.target.max_running_requests = 4
        self.target.max_decode_logits_rows = lambda: 8
        self.target.decode_num_tokens_per_req = lambda num_draft_tokens: 1
        with get_exec().moe.override(moe_runner_backend="flashinfer_megamoe"):
            for managed in (False, True):
                with (
                    self.subTest(managed=managed),
                    patch.object(
                        autotune,
                        "uses_flashinfer_managed_autotune_cache",
                        return_value=managed,
                    ),
                ):
                    self._detach()
                    with autotune.flashinfer_autotune_context(
                        self.target, run_lm_head=False
                    ):
                        self.assertEqual(megamoe._active_context.decode_num_tokens, 8)
                    self.assertIsNone(megamoe._active_context)

    def test_megamoe_knobs_survive_a_restart_in_either_cache(self):
        # A restart that finds the knobs builds no temporary layer to tune them.
        from sglang.srt.layers.moe import flashinfer_megamoe_autotune as megamoe

        self.target.max_running_requests = 4
        self.target.max_decode_logits_rows = lambda: 8
        self.target.decode_num_tokens_per_req = lambda num_draft_tokens: 1
        knobs = {"num_stages": 2, "cluster_shape": [2, 1]}
        with get_exec().moe.override(moe_runner_backend="flashinfer_megamoe"):
            for managed in (False, True):
                key = f"geometry:{managed}:64"
                with (
                    self.subTest(managed=managed),
                    patch.object(
                        autotune,
                        "uses_flashinfer_managed_autotune_cache",
                        return_value=managed,
                    ),
                ):
                    self._detach()
                    with autotune.flashinfer_autotune_context(
                        self.target, run_lm_head=False
                    ):
                        self.assertIsNone(megamoe._active_context.lookup(key))
                        megamoe._active_context.publish(key, knobs)
                    self._detach()
                    with autotune.flashinfer_autotune_context(
                        self.target, run_lm_head=False
                    ):
                        self.assertEqual(megamoe._active_context.lookup(key), knobs)

    def test_json_and_managed_caches_select_the_same_winners(self):
        tables = [
            TIMES,
            SHIFTED_TIMES,
            {-1: 0.5, 0: 1.0, 1: 2.0, 2: 3.0},  # the default wins
            {-1: 2.0, 0: 1.0, 1: 1.0, 2: 1.0},  # a three-way tie
        ]
        winners = {}
        for managed in (False, True):
            with patch.object(
                autotune,
                "uses_flashinfer_managed_autotune_cache",
                return_value=managed,
            ):
                for i, table in enumerate(tables):
                    self._detach()
                    self.times = dict(table)
                    self.profiled.clear()
                    op = f"{OP}_{i}"
                    winners[managed, i] = (self._tune(op), sorted(self.profiled))
        for i in range(len(tables)):
            self.assertEqual(winners[False, i], winners[True, i], tables[i])


class TestManagedAutotuneCacheEligibility(_PublishedConfig):
    """Which processes use the managed store; the rest keep the JSON cache."""

    def setUp(self):
        super().setUp()
        self.enter(override_platform(has_flashinfer=True, device_capability=(10, 0)))

    def assert_managed(self, expected):
        self.assertEqual(autotune.uses_flashinfer_managed_autotune_cache(), expected)

    def test_multi_rank_layouts(self):
        # Tensor and expert parallelism, data-parallel replicas of them, and
        # pipeline stages, on one node or across several.
        for nnodes in (1, 2):
            with self.subTest(nnodes=nnodes):
                with get_parallel().override(max_world_size=8, nnodes=nnodes):
                    self.assert_managed(True)
                with get_parallel().override(
                    max_world_size=8, nnodes=nnodes, attn_dp_enabled=True
                ):
                    self.assert_managed(True)
                with get_parallel().override(
                    max_world_size=8, nnodes=nnodes, pp_size=2
                ):
                    self.assert_managed(True)

        # Elastic EP: the primary with its capacity, and an offset joiner.
        with (
            get_parallel().override(max_world_size=4, max_ep_size=4),
            get_exec().moe.override(elastic_ep_backend="mooncake"),
        ):
            self.assert_managed(True)
            with get_parallel().override(ep_join_rank_offset=2):
                self.assert_managed(True)

    def test_reuse_off_takes_the_same_path(self):
        # Reuse off tunes into a fresh managed store, not the JSON cache.
        with autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False):
            self.assert_managed(True)
            with get_parallel().override(max_world_size=8, pp_size=2):
                self.assert_managed(True)
            with get_parallel().override(max_world_size=4, max_ep_size=4):
                self.assert_managed(True)


if __name__ == "__main__":
    unittest.main()
