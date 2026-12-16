import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    adaptive_unsupported_reason,
    resolve_candidate_steps_from_config,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestAdaptiveStepSlot(CustomTestCase):
    def _make_params_from_config(self, initial_steps: int, config: dict):
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=config)

    def test_initial_steps_snaps_to_middle_when_missing(self):
        params = self._make_params_from_config(2, {"candidate_steps": [1, 3, 7]})

        self.assertEqual(params.candidate_steps, [1, 3, 7])
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_update_respects_warmup_and_interval(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 2,
            },
        )

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_empty_batches_do_not_consume_warmup_or_shift_steps(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 1,
            },
        )

        self.assertFalse(params.update([]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_update_scales_up_across_candidates(self):
        params = self._make_params_from_config(
            1,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_update_can_scale_down_across_candidates_in_one_recompute(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_exact_rise_threshold_does_not_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertFalse(params.update([2, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_exact_drop_threshold_does_downshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
                "up_hysteresis": 0.5,
            },
        )

        self.assertTrue(params.update([0, 1]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.5)

    def test_hysteresis_can_prevent_premature_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.75,
            },
        )

        self.assertFalse(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)

    def test_down_hysteresis_can_prevent_premature_downshift(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.75,
            },
        )

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 7)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

    def test_multi_batch_sequence_can_ramp_up_then_back_down(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
                "down_hysteresis": 0.0,
            },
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
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [0, 3],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
            },
        )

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
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "ceiling_coeff": 1.0,
            },
        )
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

    def test_invalid_config_edge_cases_raise(self):
        invalid_configs = [
            ["not", "a", "dict"],
            {"0": {"candidate_steps": [1, 3]}},
            {"1": "not_a_dict"},
            {"1": {"candidate_steps": [True, 3]}},
            {"1": {"candidate_steps": [-1, 3]}},
            {"1": {"candidate_steps": []}},
        ]
        for bad_cfg in invalid_configs:
            with self.subTest(bad_cfg=bad_cfg):
                with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
                    json.dump(bad_cfg, f)
                    f.flush()
                    with self.assertRaises(ValueError):
                        resolve_candidate_steps_from_config(cfg_path=f.name)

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


class TestAdaptiveSupportAndNgramArgs(CustomTestCase):
    def _fake_server_args(self, **overrides):
        defaults = dict(
            speculative_algorithm="NGRAM",
            speculative_eagle_topk=None,
            speculative_num_steps=None,
            speculative_num_draft_tokens=None,
            speculative_adaptive=True,
            speculative_adaptive_config=None,
            speculative_ngram_max_bfs_breadth=10,
            speculative_ngram_external_corpus_path=None,
            speculative_ngram_external_sam_budget=0,
            speculative_ngram_external_corpus_max_tokens=10000000,
            enable_multi_layer_eagle=False,
            enable_two_batch_overlap=False,
            enable_dp_attention=False,
            dp_size=1,
            device="cuda",
            max_running_requests=None,
            enable_mixed_chunk=True,
            page_size=1,
            attention_backend="triton",
            enable_lora=False,
            cuda_graph_config=None,
            dcp_size=1,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _run_unsupported_check(self, sa, *, attn_dp=False):
        with (
            patch(
                "sglang.srt.speculative.adaptive_spec_params.resolving_view",
                return_value=sa,
            ),
            patch(
                "sglang.srt.speculative.adaptive_spec_params.resolved_view",
                return_value=sa,
            ),
            patch(
                "sglang.srt.speculative.adaptive_spec_params.attn_dp_enabled_of",
                return_value=attn_dp,
            ),
            patch(
                "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.get_platform_worker_cls",
                return_value=None,
            ),
        ):
            return adaptive_unsupported_reason(sa)

    def test_ngram_is_supported_even_with_multi_branch_topk(self):
        sa = self._fake_server_args(
            speculative_algorithm="NGRAM",
            speculative_eagle_topk=10,
            enable_multi_layer_eagle=True,
        )
        self.assertIsNone(self._run_unsupported_check(sa))

    def test_eagle_still_requires_topk_1_and_single_layer(self):
        sa_ok = self._fake_server_args(
            speculative_algorithm="EAGLE3", speculative_eagle_topk=1
        )
        self.assertIsNone(self._run_unsupported_check(sa_ok))

        sa_bad_topk = self._fake_server_args(
            speculative_algorithm="EAGLE", speculative_eagle_topk=4
        )
        self.assertIn("topk=1", self._run_unsupported_check(sa_bad_topk))

        sa_ml = self._fake_server_args(
            speculative_algorithm="EAGLE3",
            speculative_eagle_topk=1,
            enable_multi_layer_eagle=True,
        )
        self.assertIn("multi_layer_eagle", self._run_unsupported_check(sa_ml))

    def test_unsupported_algorithms_and_incompatible_features(self):
        sa_dflash = self._fake_server_args(speculative_algorithm="DFLASH")
        self.assertIn("EAGLE/EAGLE3/NGRAM", self._run_unsupported_check(sa_dflash))

        sa_ngram = self._fake_server_args(speculative_algorithm="NGRAM")
        self.assertIn("attention DP", self._run_unsupported_check(sa_ngram, attn_dp=True))

        sa_tbo = self._fake_server_args(
            speculative_algorithm="NGRAM", enable_two_batch_overlap=True
        )
        self.assertIn("two_batch_overlap", self._run_unsupported_check(sa_tbo))

    def test_full_prefill_cuda_graph_and_dcp_are_unsupported(self):
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )

        full_prefill_cg = CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.FULL),
            decode=PhaseConfig(backend=Backend.FULL),
        )
        breakable_prefill_cg = CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.BREAKABLE),
            decode=PhaseConfig(backend=Backend.FULL),
        )
        disabled_prefill_cg = CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED),
            decode=PhaseConfig(backend=Backend.FULL),
        )

        for algo in ("NGRAM", "EAGLE3"):
            topk = 10 if algo == "NGRAM" else 1
            sa_full = self._fake_server_args(
                speculative_algorithm=algo,
                speculative_eagle_topk=topk,
                cuda_graph_config=full_prefill_cg,
            )
            self.assertIn("prefill.backend='full'", self._run_unsupported_check(sa_full))

            for ok_cg in (breakable_prefill_cg, disabled_prefill_cg):
                sa_ok = self._fake_server_args(
                    speculative_algorithm=algo,
                    speculative_eagle_topk=topk,
                    cuda_graph_config=ok_cg,
                )
                self.assertIsNone(self._run_unsupported_check(sa_ok))

            sa_dcp = self._fake_server_args(
                speculative_algorithm=algo,
                speculative_eagle_topk=topk,
                dcp_size=2,
            )
            self.assertIn("dcp_size > 1", self._run_unsupported_check(sa_dcp))

    def _run_ngram_resolution(self, sa):
        from sglang.srt.arg_groups import speculative_hook

        def _fake_declare(target, _source, **kwargs):
            for k, v in kwargs.items():
                setattr(target, k, v)

        with (
            patch.object(speculative_hook, "resolving_view", return_value=sa),
            patch.object(speculative_hook, "resolved_view", return_value=sa),
            patch.object(speculative_hook, "declare_resolution", side_effect=_fake_declare),
            patch.object(speculative_hook, "attn_dp_enabled_of", return_value=False),
            patch.object(
                speculative_hook,
                "attention_backends_of",
                return_value=[sa.attention_backend],
            ),
            patch(
                "sglang.srt.arg_groups.model_override_base.resolving_view",
                return_value=sa,
            ),
        ):
            speculative_hook._init_adaptive_speculative_params(sa)
            speculative_hook._handle_ngram(sa)
        return sa

    def test_ngram_adaptive_default_and_draft_token_inference(self):
        # Default config [0, 1, 3, 5, 7] -> median step 3, draft_tokens 4, topk 10.
        sa = self._run_ngram_resolution(self._fake_server_args())
        self.assertEqual(sa.speculative_num_steps, 3)
        self.assertEqual(sa.speculative_num_draft_tokens, 4)
        self.assertEqual(sa.speculative_eagle_topk, 10)

        # Explicit --speculative-num-draft-tokens 8 infers steps=7.
        sa8 = self._run_ngram_resolution(
            self._fake_server_args(speculative_num_draft_tokens=8)
        )
        self.assertEqual(sa8.speculative_num_steps, 7)
        self.assertEqual(sa8.speculative_num_draft_tokens, 8)
        self.assertEqual(sa8.speculative_eagle_topk, 10)

        # Explicit --speculative-num-steps 0 -> draft_tokens=1.
        sa0 = self._run_ngram_resolution(
            self._fake_server_args(speculative_num_steps=0)
        )
        self.assertEqual(sa0.speculative_num_steps, 0)
        self.assertEqual(sa0.speculative_num_draft_tokens, 1)

    def test_ngram_adaptive_custom_config_and_validation_errors(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [0, 3, 7, 15]}}, f)
            f.flush()
            sa = self._run_ngram_resolution(
                self._fake_server_args(
                    speculative_adaptive_config=f.name,
                    speculative_num_draft_tokens=16,
                )
            )
            self.assertEqual(sa.speculative_num_steps, 15)
            self.assertEqual(sa.speculative_num_draft_tokens, 16)

        # Invalid draft_token_num not in candidate_steps + 1.
        with self.assertRaisesRegex(ValueError, "valid --speculative-num-draft-tokens"):
            self._run_ngram_resolution(
                self._fake_server_args(speculative_num_draft_tokens=16)
            )

        # Non-positive draft_token_num.
        with self.assertRaisesRegex(ValueError, ">= 1"):
            self._run_ngram_resolution(
                self._fake_server_args(speculative_num_draft_tokens=0)
            )

        # Inconsistent steps and draft_token_num.
        with self.assertRaisesRegex(ValueError, "speculative_num_steps \\+ 1"):
            self._run_ngram_resolution(
                self._fake_server_args(
                    speculative_num_steps=3, speculative_num_draft_tokens=12
                )
            )

    def test_ngram_adaptive_external_sam_budget_uses_max_tier(self):
        # Default config has initial step=3 (draft=4) but max step=7 (max_draft=8).
        # SAM budget=6 exceeds initial draft-1 (3) but fits max_draft-1 (7).
        sa_ok = self._run_ngram_resolution(
            self._fake_server_args(
                speculative_ngram_external_corpus_path="/tmp/fake.jsonl",
                speculative_ngram_external_sam_budget=6,
            )
        )
        self.assertEqual(sa_ok.speculative_num_draft_tokens, 4)

        with self.assertRaisesRegex(ValueError, "speculative_ngram_external_sam_budget"):
            self._run_ngram_resolution(
                self._fake_server_args(
                    speculative_ngram_external_corpus_path="/tmp/fake.jsonl",
                    speculative_ngram_external_sam_budget=8,
                )
            )

    def test_lora_with_adaptive_ngram_is_rejected(self):
        from sglang.srt.arg_groups import lora_hook

        sa = self._fake_server_args(
            speculative_algorithm="NGRAM",
            speculative_adaptive=True,
            enable_lora=True,
        )
        with patch.object(lora_hook, "resolving_view", return_value=sa):
            with self.assertRaisesRegex(ValueError, "--speculative-adaptive"):
                lora_hook.check_lora_speculative_compatibility(sa)

    def test_ngram_trtllm_mha_requires_breadth_1(self):
        with self.assertRaisesRegex(ValueError, "trtllm_mha"):
            self._run_ngram_resolution(
                self._fake_server_args(
                    attention_backend="trtllm_mha",
                    speculative_ngram_max_bfs_breadth=10,
                )
            )
        sa_ok = self._run_ngram_resolution(
            self._fake_server_args(
                attention_backend="trtllm_mha",
                speculative_ngram_max_bfs_breadth=1,
            )
        )
        self.assertEqual(sa_ok.speculative_eagle_topk, 1)

    def test_ngram_decode_ahead_is_invariant_across_adaptive_steps(self):
        from sglang.srt.mem_cache import allocation_sizing

        for steps in (0, 1, 3, 7):
            spec = SimpleNamespace(
                speculative_algorithm="NGRAM",
                speculative_num_steps=steps,
                speculative_eagle_topk=10,
                speculative_num_draft_tokens=steps + 1,
            )
            with (
                patch.object(allocation_sizing, "get_spec", return_value=spec),
                patch.object(
                    allocation_sizing,
                    "max_speculative_num_draft_tokens",
                    return_value=8,
                ),
                patch.object(allocation_sizing, "get_alloc_page_size", return_value=1),
            ):
                # NGRAM has no draft KV: ahead must stay 2 * max_draft_tokens = 16
                # regardless of active step or max_bfs_breadth=10.
                self.assertEqual(allocation_sizing.get_decode_ahead(), 16)


if __name__ == "__main__":
    unittest.main()
