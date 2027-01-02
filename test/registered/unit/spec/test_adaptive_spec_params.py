import json
import os
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from transformers import PretrainedConfig

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    adaptive_unsupported_reason,
    resolve_candidate_steps_from_config,
)
from sglang.srt.speculative.dspark_components import dspark_block_tiers
from sglang.srt.speculative.dspark_components.dspark_block_tiers import (
    DSparkBlockPolicy,
    DSparkBlockTiers,
    dspark_adaptive_graph_bs,
    dspark_default_adaptive_config,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestAdaptiveStepSlot(CustomTestCase):
    def _make_slot(self, initial_steps: int, **overrides):
        cfg = {
            "candidate_steps": [1, 3, 7],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
            **overrides,
        }
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=cfg)

    def test_initial_steps_snaps_to_middle_when_missing(self):
        params = AdaptiveStepSlot(initial_steps=2, cfg={"candidate_steps": [1, 3, 7]})

        self.assertEqual(params.candidate_steps, [1, 3, 7])
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_update_respects_warmup_and_interval(self):
        params = self._make_slot(3, warmup_batches=1, update_interval=2)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_empty_batches_do_not_consume_warmup_or_shift_steps(self):
        params = self._make_slot(3, warmup_batches=1)

        self.assertFalse(params.update([]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_update_scales_up_across_candidates(self):
        params = self._make_slot(1, up_hysteresis=0.0)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_update_can_scale_down_across_candidates_in_one_recompute(self):
        params = self._make_slot(7)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_exact_rise_threshold_does_not_upshift(self):
        params = self._make_slot(3, up_hysteresis=0.0)

        self.assertFalse(params.update([2, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_exact_drop_threshold_does_downshift(self):
        params = self._make_slot(3, down_hysteresis=0.0, up_hysteresis=0.5)

        self.assertTrue(params.update([0, 1]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.5)

    def test_hysteresis_can_prevent_premature_upshift(self):
        params = self._make_slot(3, up_hysteresis=0.75)

        self.assertFalse(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)

    def test_down_hysteresis_can_prevent_premature_downshift(self):
        params = self._make_slot(7, down_hysteresis=-0.75)

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 7)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

    def test_multi_batch_sequence_can_ramp_up_then_back_down(self):
        params = self._make_slot(
            3, ema_alpha=0.5, up_hysteresis=0.0, down_hysteresis=0.0
        )

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.ema_accept_len, 3.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 1.5)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.75)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.375)

    def test_zero_step_mixed_slot_drops_probes_and_rechecks(self):
        params = self._make_slot(3, candidate_steps=[0, 3], down_hysteresis=0.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

    def test_ceiling_coeff_caps_steps(self):
        params = self._make_slot(7, ceiling_coeff=1.0)
        # Force low ema to trigger ceiling
        params.ema_accept_len = 1.0
        self.assertTrue(params.update([1, 1]))
        # ceiling = ceil(1.0 * 1.0) = 1, target capped to 1
        self.assertEqual(params.current_steps, 1)


class TestAdaptiveSpeculativeParams(CustomTestCase):
    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5], "up_hysteresis": 0.3},
                    "32": {"candidate_steps": [1, 2]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=5, cfg_path=f.name)
        self.assertEqual(params._bs_list, [1, 32])
        # Slots are built straight from the config; the launch flag never pollutes
        # them. initial_steps just selects the smallest slot's starting step.
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[1].up_hysteresis, 0.3)
        self.assertEqual(params._slots[32].candidate_steps, [1, 2])

    def test_launch_flag_not_injected_into_slots(self):
        # initial_steps lives only in a larger slot. It must NOT be merged into
        # any other slot's candidates: slots come straight from the config.
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [1, 3, 7]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=7, cfg_path=f.name)
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[8].candidate_steps, [1, 3, 7])
        # The slot that does not own initial_steps starts at its own median.
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[8].current_steps, 7)

    def test_invalid_config_raises(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"not_a_bs": "bad"}, f)
            f.flush()
            with self.assertRaises(ValueError):
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)

    def test_entry_hysteresis_overrides_global(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "up_hysteresis": 0.5,
                    "1": {"candidate_steps": [1, 3], "up_hysteresis": 0.1},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)
        self.assertEqual(params._slots[1].up_hysteresis, 0.1)


class TestBatchSizeRouting(CustomTestCase):
    """BS-aware routing: batch size selects the slot, CUDA-graph BS pads first."""

    def _params(self):
        # Slots: bs=1 -> [1,3,5,7], bs=8 -> [0,1,3], bs=32 -> [0,1].
        return AdaptiveSpeculativeParams(initial_steps=3)

    def test_routes_to_floor_slot_without_cuda_graph(self):
        params = self._params()
        # A batch maps to the largest slot BS <= batch (floor), capped at the top slot.
        self.assertEqual(params._route(1).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(7).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(8).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(31).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(32).candidate_steps, [0, 1])
        self.assertEqual(params._route(1000).candidate_steps, [0])

    def test_cuda_graph_bs_pads_batch_up_before_routing(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # bs=5 pads up to the captured graph BS 8 -> slot bs=8.
        self.assertEqual(params._route(5).candidate_steps, [0, 1, 3])
        # bs=17 pads up to 32 -> slot bs=32.
        self.assertEqual(params._route(17).candidate_steps, [0, 1])
        # A batch larger than every captured BS keeps its own value -> top slot.
        self.assertEqual(params._route(100).candidate_steps, [0])

    def test_cuda_graph_bs_for_step_prunes_unreachable_graphs(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # step=1 is reachable from every slot.
        self.assertEqual(params.cuda_graph_bs_for_step(1), [4, 8, 16, 32])
        # step=3 lives in the bs=1 and bs=8 slots: graphs 4,8,16 floor into them.
        self.assertEqual(params.cuda_graph_bs_for_step(3), [4, 8, 16])
        # step=5 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(5), [4])
        # step=7 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(7), [4])

    def test_cuda_graph_bs_for_step_returns_none_when_disabled(self):
        params = self._params()
        self.assertIsNone(params.cuda_graph_bs_for_step(7))
        params.set_cuda_graph_bs(None)
        self.assertIsNone(params.cuda_graph_bs_for_step(7))

    def test_observe_verify_feeds_the_routed_slot(self):
        params = self._params()
        # Drive the bs=1 slot up with perfect acceptance; the bs=32 slot is
        # untouched and stays at its single candidate step.
        for _ in range(40):
            params.on_verify_complete([7, 7, 7], batch_size=1)
        self.assertGreater(params.get_steps_for_batch(1), 1)
        self.assertEqual(params.get_steps_for_batch(32), 1)


class TestResolveCandidateSteps(CustomTestCase):
    def test_default_config(self):
        steps = resolve_candidate_steps_from_config()
        self.assertEqual(steps, [0, 1, 3, 5, 7])

    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [2, 4]}}, f)
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [2, 4])

    def test_unions_and_dedups_across_slots(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [3, 5, 7]},
                },
                f,
            )
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [1, 3, 5, 7])


# Decode graph sizes of a V4.1 decode server (bs 1..8, then a coarser ladder).
_DSPARK_GRAPH_BS = [*range(1, 9), *range(10, 41, 2), *range(44, 65, 4), 72, 80, 88, 96]


def _dspark_tiers(cfg=None, *, launch=5):
    return DSparkBlockTiers.from_config(
        cfg or dspark_default_adaptive_config(launch), launch_block=launch
    )


class TestDSparkBlockTiers(CustomTestCase):
    """DSPARK reads the config as block lengths by the busiest attention-DP rank's requests."""

    def test_default_table_keeps_the_block_between_tiers(self):
        """The launch block up to 43 requests, block 3 from 48, no switch from 44 to 47."""
        policy = DSparkBlockPolicy(tiers=_dspark_tiers(), launch_block=5)
        for busiest, block in ((1, 5), (43, 5), (44, 5), (47, 5), (48, 3), (47, 3), (44, 3), (43, 5), (96, 3), (0, 5)):  # fmt: skip
            self.assertEqual(policy.get_steps_for_batch(busiest), block, busiest)
        self.assertEqual(policy.switch_ct, 4)
        # A launch block no longer than the short one runs fixed.
        self.assertEqual(_dspark_tiers(launch=2).candidate_blocks, [2])

    _WALK = (1, 43, 44, 48, 64, 65, 80, 100, 65, 64, 48, 44, 43, 1)

    def _walk(self, policy):
        return [policy.get_steps_for_batch(n) for n in self._WALK]

    def test_default_table_unchanged_when_the_graphs_cover_every_request(self):
        """With graphs up to the per-rank running limit (256 running over 4 ranks, graphs to 64) no step runs
        eagerly, so the table stays 1 / 44 / 48."""
        policy = DSparkBlockPolicy(tiers=_dspark_tiers(), launch_block=5)
        policy.keep_launch_block_past_graphs(largest_graph=64, max_requests=64)
        reference = DSparkBlockPolicy(tiers=_dspark_tiers(), launch_block=5)
        self.assertEqual(self._walk(policy), self._walk(reference))

    def test_default_table_keeps_the_launch_block_past_the_largest_graph(self):
        """Above the largest verify graph a step runs eagerly, where block 3 saves no step time: the launch
        block runs there, and block 3 again once the busiest rank is back within the graphs."""
        policy = DSparkBlockPolicy(tiers=_dspark_tiers(), launch_block=5)
        policy.keep_launch_block_past_graphs(largest_graph=64, max_requests=128)
        self.assertEqual(self._walk(policy), [5, 5, 5, 3, 3, 5, 5, 5, 5, 3, 3, 3, 5, 5])

    def test_bad_tables_raise(self):
        for cfg in (
            {},
            {"1": {"candidate_steps": [5]}, "ema_alpha": 0.2},
            {"1": {"candidate_steps": [5], "up_hysteresis": 0.0}},
            {"1": {"candidate_steps": []}},
            {"1": {"candidate_steps": [5, 0]}},
            # KV pools are sized for the launch block: no candidate may be longer.
            {"1": {"candidate_steps": [5]}, "8": {"candidate_steps": [7]}},
            {"1": {"candidate_steps": [3]}},
        ):
            with self.assertRaises(ValueError, msg=cfg):
                DSparkBlockTiers.from_config(cfg, launch_block=5)

    def test_every_step_pads_to_a_graph_of_its_block(self):
        """A shorter block captures only the graph sizes its tiers reach; no step may miss one."""
        bucket = lambda n: min(b for b in _DSPARK_GRAPH_BS if b >= n)
        rng = random.Random(0)
        for cfg in (
            None,
            {"1": {"candidate_steps": [5]}, "13": {"candidate_steps": [3]}},
            {
                "1": {"candidate_steps": [5]},
                "4": {"candidate_steps": [4, 5]},
                "17": {"candidate_steps": [3, 4]},
                "40": {"candidate_steps": [3]},
            },
        ):
            tiers = _dspark_tiers(cfg)
            graphs = {
                b: tiers.graph_bs(_DSPARK_GRAPH_BS, block=b)
                for b in tiers.candidate_blocks
            }
            policy, seen = DSparkBlockPolicy(tiers=tiers, launch_block=5), set()
            for _ in range(40000):
                n = rng.randint(1, 96)
                block = policy.get_steps_for_batch(n)
                self.assertIn(bucket(n), graphs[block], (cfg, n))
                seen.add((block, bucket(n)))
            # A shorter block captures no graph that no step reaches; the launch block keeps every size.
            self.assertEqual(
                {(b, g) for b, g in seen if b != 5},
                {(b, g) for b, gs in graphs.items() if b != 5 for g in gs},
                cfg,
            )
            self.assertEqual(graphs[5], _DSPARK_GRAPH_BS, cfg)

    # The block-5 decode graph sizes of a V4.1 decode server on H200, 1P1D (TP4 / attention DP4) and TP8.
    _V41_H200_GRAPH_BS = [*range(1, 9), *range(10, 33, 2), *range(40, 65, 4)]

    def test_start_up_runs_every_shape_of_a_fixed_block_server(self):
        """Kernels that specialize on the row count (MoE tiles) are built in the start-up's graph captures:
        the adaptive server must capture every (graph size, width) a fixed launch-block server captures,
        for the target verify (block + 1 rows per request) and the draft (block rows per request)."""
        for cfg in (
            None,
            {"1": {"candidate_steps": [5]}, "13": {"candidate_steps": [3]}},
            {"1": {"candidate_steps": [5]}, "40": {"candidate_steps": [3]}},
        ):
            tiers = _dspark_tiers(cfg)
            for ladder in (_DSPARK_GRAPH_BS, self._V41_H200_GRAPH_BS):
                for per_req in (6, 5):  # target verify, draft
                    fixed = {bs * per_req for bs in ladder}
                    adaptive = {
                        bs * (block + per_req - 5)
                        for block in tiers.candidate_blocks
                        for bs in tiers.graph_bs(ladder, block=block)
                    }
                    self.assertLessEqual(fixed, adaptive, (cfg, ladder, per_req))

    def _resolve(self, *, attn_dp, running=None, graph_max=64, table=None, decode=None):
        """handle_speculative_decoding in launch order, with a stand-in draft checkpoint."""
        draft = SimpleNamespace(
            architectures=["DSparkDraftModel"],
            layer_types=["sliding_attention"] * 5,
            sliding_window=2048,
            num_hidden_layers=5,
            dflash_config={"mask_token_id": 1, "target_layer_ids": [1, 2, 3, 4, 5]},
        )
        ladder = [s for s in self._V41_H200_GRAPH_BS if s < graph_max] + [graph_max]
        with tempfile.TemporaryDirectory() as draft_path:
            args = ServerArgs(
                model_path="dummy",
                device="cuda",
                tp_size=attn_dp,
                attn_dp_size=attn_dp,
                enable_dp_lm_head=True,
                moe_a2a_backend="megamoe",
                max_running_requests=running,
                speculative_algorithm="DSPARK",
                speculative_draft_model_path=draft_path,
                speculative_num_draft_tokens=6,
                speculative_adaptive=True,
                speculative_adaptive_config=table,
                cuda_graph_config=CudaGraphConfig.from_dict(
                    {"decode": decode or {"bs": ladder}}
                ),
            )
            arch = SimpleNamespace(
                hf_config=PretrainedConfig(architectures=["DeepseekV4ForCausalLM"])
            )
            with (
                mock.patch.object(
                    speculative_hook, "current_platform", CudaSRTPlatform()
                ),
                mock.patch.object(
                    dspark_block_tiers, "current_platform", CudaSRTPlatform()
                ),
                mock.patch.object(
                    speculative_hook, "_load_draft_hf_config", lambda cfg: draft
                ),
                mock.patch.object(
                    speculative_hook, "model_config_of", lambda args: arch
                ),
                mock.patch(
                    "sglang.srt.speculative.dspark_components.dspark_config.load_dspark_hf_config",
                    lambda *args, **kwargs: draft,
                ),
            ):
                speculative_hook.handle_speculative_decoding(args)
        return resolved_view(args).speculative_adaptive

    def test_default_table_runs_fixed_when_no_rank_reaches_the_short_block(self):
        """A rank that never reaches 48 requests in a decode graph never leaves the launch block (44 to 47 keeps
        the current one): the built-in table then runs it fixed (adaptive off at resolution) instead of
        capturing block 3 for nothing. DSPARK's default running limit (48 to 128 over the attention-DP ranks) is such a case."""
        for attn_dp, running, graph_max, adaptive in (
            (4, None, 64, False),
            (8, None, 64, False),
            (4, 256, 64, True),
            (8, 256, 64, False),
            (4, 256, 32, False),
            (4, 256, 44, False),
            (4, 176, 64, False),
            (4, 192, 64, True),
            (4, 256, 48, True),
        ):
            self.assertEqual(
                self._resolve(attn_dp=attn_dp, running=running, graph_max=graph_max),
                adaptive,
                (attn_dp, running, graph_max),
            )
        # Decode graphs off: every step runs eagerly.
        self.assertFalse(
            self._resolve(attn_dp=4, running=256, decode={"backend": "disabled"})
        )
        # A table given by the user is used as written.
        table = self._write_table(
            {"1": {"candidate_steps": [5]}, "44": {"candidate_steps": [3]}}
        )
        self.assertTrue(self._resolve(attn_dp=4, table=table))

    def _write_table(self, cfg):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        self.addCleanup(os.unlink, f.name)
        json.dump(cfg, f)
        f.close()
        return f.name

    def test_runner_prunes_by_its_own_width(self):
        override = get_context().override_server_args(
            tp_size=4,
            dp_size=1,
            attn_dp_size=4,
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            speculative_adaptive=True,
        )
        override.install()
        self.addCleanup(override.restore)
        for ladder in (_DSPARK_GRAPH_BS, self._V41_H200_GRAPH_BS):
            self.assertEqual(
                dspark_adaptive_graph_bs(ladder, num_draft_tokens=6), ladder
            )
            self.assertEqual(
                dspark_adaptive_graph_bs(ladder, num_draft_tokens=4),
                [s for s in ladder if s >= 44],
            )

    def test_arguments_that_rule_out_adaptive(self):
        base = dict(
            model_path="dummy",
            speculative_algorithm="DSPARK",
            speculative_adaptive=True,
            tp_size=4,
            attn_dp_size=4,
        )

        def reason_on(platform, **change):
            with mock.patch.object(dspark_block_tiers, "current_platform", platform):
                return adaptive_unsupported_reason(ServerArgs(**{**base, **change}))

        self.assertIsNone(reason_on(CudaSRTPlatform()))
        # The start-up warm-up drives the CUDA attention backend; HIP's has another interface.
        self.assertIsNotNone(reason_on(RocmSRTPlatform()))
        for change in (
            dict(attn_dp_size=1),
            dict(attn_dp_size=2),
            dict(pp_size=2),
            dict(disaggregation_mode="prefill"),
            dict(enable_two_batch_overlap=True),
            dict(forward_hooks=[{"target_modules": ["model"], "hook_factory": "x"}]),
        ):
            self.assertIsNotNone(reason_on(CudaSRTPlatform(), **change), change)


if __name__ == "__main__":
    unittest.main()
