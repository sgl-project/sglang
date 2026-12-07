"""Scheduler admission of a /scale_elastic_ep request: the resend of a pending target
and the joiner widths a recover grow must match."""

import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.parallel_hook import handle_elastic_ep
from sglang.srt.elastic_ep import elastic_ep as eep
from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.layers.moe.token_dispatcher.mooncake import EPBuffer
from sglang.srt.managers.io_struct import ScaleElasticEPReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

LAUNCH_EP = 4


def _scheduler():
    return SimpleNamespace(
        server_args=SimpleNamespace(
            elastic_ep_backend="mooncake",
            elastic_ep_initial_size=LAUNCH_EP,
            tp_size=LAUNCH_EP,
        ),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(eplb_manager=None)),
    )


def _admit(new_ep_size, *, effective, scaling=False, pending=None, widths=None):
    """Run the scheduler's admission at ``effective``; slots past it are retired."""
    parallel = SimpleNamespace(max_world_size=8, attn_tp_size=1, attn_cp_size=1)
    active = [1] * effective + [0] * (LAUNCH_EP - effective)
    with ExitStack() as stack:
        for target in (
            "sglang.srt.managers.scheduler.get_parallel",
            "sglang.srt.elastic_ep.topology.get_parallel",
        ):
            stack.enter_context(patch(target, return_value=parallel))
        for name, value in {
            "get_effective_ep_size": effective,
            "is_scaling": scaling,
            "get_inactive_ranks": (),
            "get_pending_ep_size": pending,
            "get_scale_phase": "pending" if scaling else "idle",
            "instance": SimpleNamespace(active_ranks_cpu=active),
        }.items():
            stack.enter_context(
                patch.object(ElasticEPStateManager, name, return_value=value)
            )
        request_scale = stack.enter_context(
            patch.object(ElasticEPStateManager, "request_scale", return_value=True)
        )
        stack.enter_context(
            patch.object(eep, "announced_recover_widths", return_value=widths)
        )
        result = Scheduler.handle_scale_elastic_ep(
            _scheduler(), ScaleElasticEPReqInput(new_ep_size=new_ep_size)
        )
    return result, request_scale


class TestPendingResend(CustomTestCase):
    def test_resend_of_the_pending_target_is_accepted_without_requeueing(self):
        """A rejection here would fail the call while peers wait on this rank."""
        result, request_scale = _admit(4, effective=2, scaling=True, pending=4)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.pending_ep_size, 4)
        request_scale.assert_not_called()

    def test_a_different_target_while_pending_is_still_rejected(self):
        result, request_scale = _admit(3, effective=2, scaling=True, pending=4)
        self.assertFalse(result.success)
        self.assertIn("has not completed yet", result.message)
        request_scale.assert_not_called()


class TestRecoverWidths(CustomTestCase):
    def test_a_target_past_the_announced_width_is_rejected(self):
        """The joiner sizes its map to 3, so a grow to 4 would kill it."""
        result, request_scale = _admit(4, effective=2, widths={3})
        self.assertFalse(result.success)
        self.assertIn("Grow to 3 first", result.message)
        request_scale.assert_not_called()

    def test_a_target_below_the_announced_width_names_it(self):
        result, request_scale = _admit(3, effective=2, widths={4})
        self.assertFalse(result.success)
        self.assertEqual(result.required_ep_size, 4)
        request_scale.assert_not_called()

    def test_no_announcement_asks_for_a_retry(self):
        result, request_scale = _admit(4, effective=2, widths=None)
        self.assertFalse(result.success)
        self.assertTrue(result.retry_when_joiner_announces)
        request_scale.assert_not_called()


class TestMooncakeScaleAdmission(CustomTestCase):
    def test_shrink_rejects_elastic_mooncake_but_allows_nixl(self):
        """Reject an unsafe Mooncake shrink without blocking NIXL admission."""
        parallel = SimpleNamespace(
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
            attn_tp_size=1,
            elastic_ep_initial_size=LAUNCH_EP,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        for backend in ("mooncake", "nixl"):
            with (
                self.subTest(backend=backend),
                patch.dict(sys.modules, modules),
                patch.object(
                    eep,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(
                            moe_a2a_backend=backend, elastic_ep_backend="mooncake"
                        )
                    ),
                ),
                patch.object(eep, "get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.runtime_context.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="null"),
                ),
                patch(
                    "sglang.srt.runtime_context.get_serving",
                    return_value=SimpleNamespace(tokenizer_worker_num=1),
                ),
                patch(
                    "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                    return_value=None,
                ),
                patch.object(EPBuffer, "is_elastic_ep_enabled", return_value=True),
            ):
                result, request_scale = _admit(2, effective=LAUNCH_EP)
                if backend == "mooncake":
                    self.assertFalse(result.success)
                    self.assertIn("does not support scale-down", result.message)
                    request_scale.assert_not_called()
                else:
                    self.assertTrue(result.success, result.message)
                    request_scale.assert_called_once_with(2, [])

    def test_recover_rejects_only_elastic_mooncake_buffer(self):
        """Recover stays valid for legacy buffers, including fixed capacity."""
        cases = (
            ("mooncake", None, None, 0, False),
            ("mooncake", 4, None, 0, False),
            ("mooncake", 8, 8, 4, False),
            ("mooncake", 8, None, 0, True),
            ("mooncake", 8, 4, 0, True),
            ("nixl", 8, 4, 0, False),
        )
        for backend, capacity, initial, offset, rejected in cases:
            with self.subTest(backend=backend, capacity=capacity, initial=initial):
                args = ServerArgs(
                    model_path="dummy",
                    elastic_ep_backend="mooncake",
                    moe_a2a_backend=backend,
                    ep_join_mode="recover",
                    ep_join_rank_offset=offset,
                    max_ep_size=capacity,
                    elastic_ep_initial_size=initial,
                    tp_size=4,
                    ep_size=4,
                    attn_dp_size=4,
                    moe_dense_tp_size=1,
                    enable_dp_lm_head=True,
                    load_balance_method="round_robin",
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(), prefill=PhaseConfig()
                    ),
                )
                with patch.object(
                    envs.SGLANG_SYNC_TOKEN_IDS_ACROSS_TP, "get", return_value=False
                ):
                    if rejected:
                        with self.assertRaisesRegex(
                            AssertionError, "join-mode recover"
                        ):
                            handle_elastic_ep(args)
                    else:
                        handle_elastic_ep(args)


if __name__ == "__main__":
    unittest.main()
