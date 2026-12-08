"""Local DSpark contracts; no model loading or accelerator required."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local import role_switch_dspark as dspark
from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
    decode_reserve,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def scheduler_fixture():
    head = NS(tp_size=1)
    table = object()
    runner = NS(model=NS(lm_head=head), req_to_token_pool=table)
    draft_runner = NS(req_to_token_pool=table, decode_cuda_graph_captured=False)
    sync = SpecTpSync(NS(world_size=4))
    worker = NS(
        _hosts_draft=True,
        _draft_is_moe=True,
        _verify_planner=NS(mode_value="static", _tp_sync=sync),
        _verify_executor=NS(_tp_sync=sync),
        _proposer=NS(_tp_sync=sync),
        _tp_sync=sync,
        _verify_epilogue=None,
        _deferred_draft_kv=None,
        _sampling_accept_graph=None,
        draft_parallel_layout=NS(local_dp=False),
        draft_model=NS(lm_head=head),
        draft_model_runner=draft_runner,
        model_runner=runner,
        verify_num_draft_tokens=6,
    )
    return NS(
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        draft_worker=worker,
        disagg_carry_queue=[],
        disaggregation_mode=DisaggregationMode.PREFILL,
        tp_worker=NS(get_decode_cuda_graph_bs=lambda: [1, 2, 4]),
    )


class DSparkLifecycleTests(CustomTestCase):
    def test_config_is_narrow_and_never_broadens_other_algorithms(self):
        from sglang.srt.environ import envs

        cfg = NS(
            speculative_algorithm="DSPARK",
            enable_dp_lm_head=True,
            model_path="bundled",
            speculative_draft_model_path="bundled",
            speculative_moe_a2a_backend=None,
            moe_a2a_backend="deepep",
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_SIMULATE_ACC_LEN.override(0),
        ):
            self.assertIsNone(dspark.config_reject_reason(cfg))
            for field, value, reason in (
                ("speculative_algorithm", "EAGLE", "other than DSPARK"),
                ("enable_dp_lm_head", False, "enable-dp-lm-head"),
                ("speculative_draft_model_path", "external", "bundled"),
                ("speculative_moe_a2a_backend", "none", "fixed DeepEP"),
            ):
                with self.subTest(field=field), patch.object(cfg, field, value):
                    self.assertIn(reason, dspark.config_reject_reason(cfg))
            with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
                self.assertIn("static", dspark.config_reject_reason(cfg))
            with envs.SGLANG_SIMULATE_ACC_LEN.override(3):
                self.assertIn("simulated", dspark.config_reject_reason(cfg))

    def test_sync_preserves_collaborator_identity_and_dp_isolation(self):
        s = scheduler_fixture()
        w = s.draft_worker
        sync = w._tp_sync
        cp = NS(world_size=4, rank_in_group=0)
        singleton = NS(world_size=1, rank_in_group=0)
        with get_context().override_server_args():
            for role, dp in (("decode", True), ("prefill", False), ("decode", True)):
                with get_parallel().override(
                    tp_size=4,
                    moe_ep_size=4,
                    moe_tp_size=1,
                    attn_dp_enabled=dp,
                    attn_dp_size=4 if dp else 1,
                    attn_cp_size=1 if dp else 4,
                    attn_cp_group=singleton if dp else cp,
                    attn_tp_size=1,
                    attn_tp_group=singleton,
                    tp_group=cp,
                    enable_prefill_cp=not dp,
                ):
                    dspark.sync_role_state(s, role)
                self.assertIs(w._tp_sync, sync)
                self.assertIs(w._verify_planner._tp_sync, sync)
                self.assertIs(w._verify_executor._tp_sync, sync)
                self.assertIs(w._proposer._tp_sync, sync)
                self.assertEqual(w._proposer._dp_moe_sync, dp)
                self.assertEqual(w._proposer._base_logits_layout.local_dp, dp)
                self.assertIs(sync._tp_group, singleton if dp else cp)
                if dp:
                    self.assertFalse(sync.enabled(SpecTpSyncSite.DSPARK_TARGET))
        self.assertEqual(set(w._pd_dspark_sync_states), {"prefill", "decode"})

    def test_target_graph_alone_is_not_ready_and_draft_capture_is_idempotent(self):
        s = scheduler_fixture()
        self.assertFalse(dspark.decode_graphs_ready(s))
        s.disaggregation_mode = DisaggregationMode.DECODE
        captures = []
        s.tp_worker.ensure_decode_cuda_graphs = lambda bs: None

        def capture():
            captures.append("draft")
            s.draft_worker.draft_model_runner.decode_cuda_graph_captured = True

        s.draft_worker.init_cuda_graphs = capture
        with patch.object(dspark, "_draft_capture_headroom", return_value=2.0):
            dspark.ensure_decode_graphs(s, [1, 2, 4])
        self.assertTrue(dspark.decode_graphs_ready(s))
        dspark.ensure_decode_graphs(s, [1, 2, 4])
        self.assertEqual(captures, ["draft"])

    def test_failed_draft_capture_never_publishes_ready(self):
        s = scheduler_fixture()
        s.disaggregation_mode = DisaggregationMode.DECODE
        s.tp_worker.ensure_decode_cuda_graphs = lambda bs: None
        s.draft_worker.init_cuda_graphs = lambda: None
        with (
            patch.object(dspark, "_draft_capture_headroom", return_value=2.0),
            self.assertRaisesRegex(RuntimeError, "did not complete"),
        ):
            dspark.ensure_decode_graphs(s, [1])
        self.assertFalse(dspark.decode_graphs_ready(s))

    def test_low_all_rank_headroom_refuses_before_draft_capture(self):
        s = scheduler_fixture()
        s.disaggregation_mode = DisaggregationMode.DECODE
        s.tp_worker.ensure_decode_cuda_graphs = lambda bs: None
        captures = []
        s.draft_worker.init_cuda_graphs = lambda: captures.append("draft")
        with (
            patch.object(dspark, "_draft_capture_headroom", return_value=0.9),
            self.assertRaisesRegex(RuntimeError, "all-rank"),
        ):
            dspark.ensure_decode_graphs(s, [1])
        self.assertEqual(captures, [])
        self.assertFalse(dspark.decode_graphs_ready(s))

    def test_carry_preflight_refuses_missing_kv_or_bonus_before_mutation(self):
        s = scheduler_fixture()
        good = NS(kv=NS(holds_kv=True, req_pool_idx=3), output_ids=[42])
        s.disagg_carry_queue = [good]
        self.assertTrue(dspark.preflight_ready(s))
        for kv, ids in ((False, [42]), (True, []), (True, [42, 43])):
            with self.subTest(kv=kv, ids=ids):
                bad = NS(kv=NS(holds_kv=kv, req_pool_idx=4), output_ids=ids)
                s.disagg_carry_queue = [good, bad]
                self.assertFalse(dspark.preflight_ready(s))
                self.assertEqual(s.disagg_carry_queue, [good, bad])

    def test_verify_windows_are_page_rounded_per_owner(self):
        reqs = [
            NS(origin_input_ids=[0] * 256, sampling_params=NS(max_new_tokens=1))
            for _ in range(5)
        ]
        self.assertEqual(decode_reserve(reqs, 256, 4), 0)
        extra = dspark.decode_extra_tokens(scheduler_fixture())
        self.assertEqual(extra, 12)
        self.assertEqual(decode_reserve(reqs, 256, 4, extra_tokens=extra), 512)

    def test_reserve_tracks_static_worker_verify_width(self):
        s = scheduler_fixture()
        for width in (2, 6, 12):
            with self.subTest(width=width):
                s.draft_worker.verify_num_draft_tokens = width
                self.assertEqual(dspark.decode_extra_tokens(s), 2 * width)
                req = NS(
                    origin_input_ids=[0] * 256, sampling_params=NS(max_new_tokens=1)
                )
                self.assertEqual(
                    decode_reserve(
                        [req], 256, 4, extra_tokens=dspark.decode_extra_tokens(s)
                    ),
                    256,
                )

    def test_native_dspark_relay_seeds_bonus_and_lengths_without_prefill(self):
        from sglang.srt.speculative.dspark_disaggregation import (
            build_dspark_disagg_draft_input,
        )

        batch = NS(
            seq_lens=torch.tensor([1024, 16384]), req_pool_indices=torch.tensor([3, 7])
        )
        with get_context().override_server_args(disable_overlap_schedule=True):
            result = build_dspark_disagg_draft_input(
                batch, torch.tensor([42, 99]), None
            )
        self.assertEqual(result.bonus_tokens.tolist(), [42, 99])
        self.assertEqual(result.new_seq_lens.tolist(), [1024, 16384])
        self.assertIs(result.new_seq_lens, batch.seq_lens)


if __name__ == "__main__":
    unittest.main()
