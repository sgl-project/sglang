"""Unit tests for DFlashWorkerV2 observer/budget hooks on non-draft PP stages."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.configs.draft_parallel import (
    DraftParallelLayout,
    DraftParallelSpec,
    DraftTPExecution,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def _make_non_draft_worker() -> DFlashWorkerV2:
    """Construct a DFlashWorkerV2 through __init__ on a PP>1 non-last stage."""
    target_worker = SimpleNamespace(
        device="cpu",
        random_seed=0,
        model_runner=SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_aux_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config={})
            ),
        ),
    )
    parallel = SimpleNamespace(
        tp_rank=0,
        pp_size=2,
        pp_group=SimpleNamespace(is_last_rank=False, world_size=2, rank_in_group=0),
        attn_tp_size=1,
        attn_dp_enabled=False,
        attn_cp_size=1,
        enable_prefill_cp=False,
    )
    dp_tp_group = SimpleNamespace(world_size=1, rank_in_group=0)

    def _forbid_draft_load(*args, **kwargs):
        raise AssertionError("Non-last PP stage must not load the draft model")

    with (
        mock.patch.object(
            dflash_worker_v2,
            "get_schedule",
            return_value=SimpleNamespace(page_size=1),
        ),
        mock.patch.object(
            dflash_worker_v2,
            "get_spec",
            return_value=SimpleNamespace(speculative_draft_window_size=None),
        ),
        mock.patch.object(
            dflash_worker_v2,
            "get_serving",
            return_value=SimpleNamespace(enable_streaming_session=False),
        ),
        mock.patch.object(
            dflash_worker_v2,
            "get_dp_tp_group",
            return_value=dp_tp_group,
        ),
        mock.patch.object(
            dflash_worker_v2,
            "get_parallel",
            return_value=parallel,
        ),
        mock.patch.object(
            dflash_worker_v2,
            "dspark_split_accept_group",
            return_value=None,
        ),
        mock.patch.object(
            dflash_worker_v2,
            "model_draft_parallel_spec",
            return_value=DraftParallelSpec(
                tp_execution=DraftTPExecution.SINGLE_GROUP,
            ),
        ),
        mock.patch.object(
            dflash_worker_v2,
            "resolve_draft_parallel_layout",
            return_value=DraftParallelLayout(tp_group=None, attn_tp_size=1),
        ),
        mock.patch.object(
            dflash_worker_v2,
            "build_draft_tp_worker",
            side_effect=_forbid_draft_load,
        ),
    ):
        return DFlashWorkerV2(
            server_args=SimpleNamespace(),
            gpu_id=0,
            nccl_port=0,
            target_worker=target_worker,
        )


class TestDFlashNonDraftPPRank(CustomTestCase):
    def test_observer_and_budget_hooks_return_noop_on_non_draft_stage(self):
        worker = _make_non_draft_worker()

        self.assertFalse(worker._hosts_draft)
        self.assertIsNone(worker._verify_planner)
        self.assertIsNone(worker._info_dumper)
        self.assertIsNone(worker._sparse_verify)
        self.assertEqual(worker.weight_update_runners(), [])
        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()
        self.assertIsNone(worker.sparse_verify_ct)
        self.assertIsNone(worker.get_confidence_budget_prepare())
        worker.set_dspark_forced_budget_frac(0.5)

    def test_class_defaults_guard_minimal_non_draft_instance(self):
        self.assertIsNone(DFlashWorkerV2._verify_planner)
        self.assertIsNone(DFlashWorkerV2._info_dumper)
        self.assertIsNone(DFlashWorkerV2._sparse_verify)

        worker = _make_non_draft_worker()
        del worker._verify_planner
        del worker._info_dumper
        del worker._sparse_verify

        self.assertIsNone(worker.dump_info_records())
        worker.clear_info_records()
        self.assertIsNone(worker.sparse_verify_ct)
        self.assertIsNone(worker.get_confidence_budget_prepare())
        worker.set_dspark_forced_budget_frac(0.25)

    def test_internal_state_collector_get_server_info_on_non_draft_stage(self):
        worker = _make_non_draft_worker()
        scheduler = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            draft_worker=worker,
            metrics_reporter=SimpleNamespace(
                spec_total_num_forward_ct=0,
                spec_total_num_accept_tokens=0,
            ),
            metrics_collector=None,
        )
        controller = SchedulerInternalStateController(
            scheduler=scheduler,
            record_step_time=False,
        )

        state = {}
        controller._add_speculative(state)

        self.assertNotIn("dspark_info_record", state)
        self.assertNotIn("dflash_sparse_verify_ct", state)


if __name__ == "__main__":
    unittest.main()
