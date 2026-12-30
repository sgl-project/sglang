import concurrent.futures
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import torch.distributed as dist

from sglang.srt import runtime_context as rc  # noqa: E402
from sglang.srt.arg_groups.pd_disaggregation_hook import validate_pd_role_switch_config
from sglang.srt.disaggregation import role_switch  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.distributed.parallel_state import init_world_group
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    PdRoleSwitchReqInput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import fork_ranks

register_cpu_ci(est_time=21, suite="base-a-test-cpu")


def _switch_role(scheduler, role, **options):
    return Scheduler.handle_pd_role_switch(
        scheduler, PdRoleSwitchReqInput(new_role=role, **options)
    )


class TestHandlePdRoleSwitch(unittest.TestCase):
    """Cover the control-plane contract of Scheduler.handle_pd_role_switch.

    Only the role-flip *decision* logic is exercised here (no GPU): the heavy
    teardown/rebuild is mocked, so this asserts the guard branches and the
    orchestration order without standing up a model.
    """

    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def _scheduler(self, mode, *, idle=True, server_args=None):
        s = Scheduler.__new__(Scheduler)
        sa = server_args or ServerArgs(
            model_path="dummy",
            disaggregation_mode=mode.value,
            enable_pd_role_switch=True,
        )
        rc.get_context().set_server_args(sa)
        s.server_args = sa
        s.max_running_requests = 8
        s.require_mlp_sync = False
        s.is_fully_idle = MagicMock(return_value=idle)
        s.request_lists = MagicMock(return_value={})
        teardown_patcher = patch.object(role_switch, "teardown_disaggregation")
        s.teardown_disaggregation = teardown_patcher.start()
        self.addCleanup(teardown_patcher.stop)
        s.init_disaggregation = MagicMock()
        s.tree_cache = MagicMock()
        s.disable_radix_cache = s.tree_cache.disable = False
        s.tree_cache.supports_prefix_sharing.side_effect = lambda: (
            not s.tree_cache.disable
        )
        s.enable_hierarchical_cache = s.enable_hisparse = s.is_hybrid_swa = False
        s.gc_controller = MagicMock()
        s._event_loop_should_restart = False
        s._pd_role_switch_in_progress = False
        s._pd_role_switch_unhealthy = False
        s.tp_worker = MagicMock()
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = False
        s.tp_worker.compute_decode_cuda_graph_capture_bs.return_value = [1, 2]
        return s

    def test_decode_admission_uses_the_live_tree_at_queue_creation(self):
        """Decode must see the tree's prefix policy before allocating any KV."""
        for disabled, compressed in ((False, False), (True, False), (False, True)):
            with self.subTest(disabled=disabled, compressed=compressed):
                s = self._scheduler(DisaggregationMode.PREFILL)
                s.disable_radix_cache = s.tree_cache.disable = disabled
                s.is_hybrid_swa = compressed
                s.model_config = SimpleNamespace(is_compressed_kv_arch=compressed)
                s.tp_worker.model_runner.token_to_kv_pool = SimpleNamespace(
                    supports_decode_radix_cache=False
                )
                observed = []
                s.init_disaggregation.side_effect = lambda: observed.append(
                    rc.get_disagg().disaggregation_decode_enable_radix_cache
                )
                for role in ("decode", "prefill", "decode"):
                    out = Scheduler.handle_pd_role_switch(
                        s, PdRoleSwitchReqInput(new_role=role)
                    )
                    self.assertTrue(out.success, out.message)
                    self.assertEqual(
                        s.tree_cache.disable, rc.get_memory().disable_radix_cache
                    )
                    if role == "prefill":
                        self.assertEqual(s.tree_cache.disable, disabled)
                enabled = not disabled and not compressed
                self.assertEqual(observed, [enabled, False, enabled])

    def test_decode_graph_is_captured_once_unless_disabled(self):
        from sglang.srt.arg_groups.cuda_graph_hook import (
            apply_cuda_graph_disaggregation_roles,
            parse_cuda_graph_config,
        )
        from sglang.srt.managers.tp_worker import TpModelWorker

        for kwargs in (
            {},
            {"disable_cuda_graph": True},
            {"disable_decode_cuda_graph": True},
            {"cuda_graph_config": {"decode": {"backend": "disabled"}}},
        ):
            with self.subTest(**kwargs):
                sa = ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    enable_pd_role_switch=True,
                    **kwargs,
                )
                parse_cuda_graph_config(sa)
                apply_cuda_graph_disaggregation_roles(sa)
                s = self._scheduler(DisaggregationMode.PREFILL, server_args=sa)
                s.device = "cuda"
                worker = s.tp_worker
                worker.server_args = sa
                worker.model_runner.decode_cuda_graph_captured = False
                worker.needs_decode_cuda_graph_capture.side_effect = lambda: (
                    TpModelWorker.needs_decode_cuda_graph_capture(worker)
                )
                worker.ensure_decode_cuda_graphs.side_effect = lambda _: setattr(
                    worker.model_runner, "decode_cuda_graph_captured", True
                )
                request = PdRoleSwitchReqInput(
                    new_role="decode",
                    decode_cuda_graph_memory_gb=None if kwargs else 1.0,
                )
                with patch.object(
                    role_switch, "get_available_gpu_memory", return_value=2.0
                ) as memory:
                    for target in ("decode", "prefill", "decode"):
                        request.new_role = target
                        out = Scheduler.handle_pd_role_switch(s, request)
                        self.assertTrue(out.success, out.message)
                        request.decode_cuda_graph_memory_gb = None
                self.assertEqual(memory.call_count, int(not kwargs))
                self.assertEqual(
                    worker.ensure_decode_cuda_graphs.call_count, int(not kwargs)
                )

    def test_role_switch_filters_buckets_with_startup_row_multiplier(self):
        from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
        from sglang.srt.managers.tp_worker import TpModelWorker

        for backend, arch, gathered, multiplier, expected in (
            ("deepep", "DeepseekV4ForCausalLM", False, (1, 1), 128),
            ("megamoe", "DeepseekV4ForCausalLM", True, (2, 2), 128),
            ("megamoe", ERNIE5_5_MOE_ARCH, True, (1, 2), 256),
            ("megamoe", ERNIE5_5_MOE_ARCH, False, (4, 2), 64),
        ):
            with self.subTest(backend=backend, arch=arch, gathered=gathered):
                args = ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="prefill",
                    enable_pd_role_switch=True,
                    tp_size=4,
                    ep_size=4,
                    attn_dp_size=2,
                    moe_a2a_backend=backend,
                    moe_dense_tp_size=1,
                    enable_dp_lm_head=True,
                    disable_attn_tp_gather=not gathered,
                )
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[arch])
                )
                rc.get_context().set_server_args(args)
                self.assertEqual(
                    rc.get_exec().graph.mega_moe_decode_row_multiplier, multiplier
                )
                runner = MagicMock(server_args=args)
                runner.req_to_token_pool.size = 512
                runner.decode_num_tokens_per_req.return_value = 1
                runner.decode_graph_gather_requirements.return_value = (gathered, False)
                worker = SimpleNamespace(model_runner=runner)
                with (
                    envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
                    envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                        128
                    ),
                ):
                    buckets = TpModelWorker.compute_decode_cuda_graph_capture_bs(
                        worker, [512]
                    )
                self.assertEqual(buckets, [expected])

    def test_deepep_eager_decode_capacity_is_independent_of_graph_capture(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.require_mlp_sync = True
        group = MagicMock()
        group.all_gather_object.side_effect = lambda record: [record, record]
        request = PdRoleSwitchReqInput(
            new_role="decode",
            prepare_only=True,
            decode_cuda_graph_bs=[2],
            decode_cuda_graph_memory_gb=1.0,
        )
        with (
            rc.get_context().override_server_args(
                disaggregation_mode="prefill", moe_a2a_backend="deepep"
            ),
            patch.object(
                role_switch,
                "get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_size=2, tp_group=group, attn_tp_size=2
                ),
            ),
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(9),
            patch.object(role_switch, "get_available_gpu_memory", return_value=2.0),
        ):
            needs_capture = s.tp_worker.needs_decode_cuda_graph_capture
            for capture in (True, False):
                needs_capture.return_value = capture
                with self.subTest(capture=capture):
                    s.max_running_requests = 9
                    result = Scheduler.handle_pd_role_switch(s, request)
                    self.assertFalse(result.success)
                    self.assertTrue(result.safe_to_restore)
                    self.assertIn("required=10, capacity=9", result.message)
                    needs_capture.assert_not_called()

                    s.max_running_requests = 7
                    result = Scheduler.handle_pd_role_switch(s, request)
                    self.assertTrue(result.success, result.message)
                    needs_capture.assert_called_once()
                    needs_capture.reset_mock()
        s.teardown_disaggregation.assert_not_called()
        s.init_disaggregation.assert_not_called()

    def test_ep_capture_error_is_fatal(self):
        self._check_ep_capture_failure(RuntimeError("capture failed"), "capture failed")
        self._check_ep_capture_failure(None, "capture produced no graphs")

    def _check_ep_capture_failure(self, error, message):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = True
        s.tp_worker.ensure_decode_cuda_graphs.side_effect = error
        s.tp_worker.get_decode_cuda_graph_bs.return_value = []
        group = MagicMock()
        group.all_gather_object.side_effect = lambda record: [record, record]
        with (
            patch.object(
                role_switch,
                "get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_size=2,
                    tp_group=group,
                ),
            ),
            rc.get_context().override_server_args(
                disaggregation_mode="prefill", moe_a2a_backend="deepep"
            ),
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
            patch.object(role_switch, "get_available_gpu_memory", return_value=2.0),
            patch.object(role_switch.torch.cuda, "synchronize"),
            self.assertRaisesRegex(RuntimeError, message),
        ):
            Scheduler.handle_pd_role_switch(
                s,
                PdRoleSwitchReqInput(
                    new_role="decode",
                    decode_cuda_graph_bs=[1, 2],
                    decode_cuda_graph_memory_gb=1.0,
                ),
            )
        self.assertFalse(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)

    def test_non_ep_preflight_exception_rejects_switch(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.is_fully_idle.side_effect = RuntimeError("idle check failed")
        out = Scheduler.handle_pd_role_switch(
            s, PdRoleSwitchReqInput(new_role="decode")
        )
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("idle check failed", out.message)
        self.assertFalse(s._pd_role_switch_unhealthy)
        s.teardown_disaggregation.assert_not_called()

    def test_non_ep_capture_error_after_teardown_requires_restart(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = True
        s.tp_worker.ensure_decode_cuda_graphs.side_effect = RuntimeError(
            "capture failed"
        )
        with patch.object(role_switch, "get_available_gpu_memory", return_value=2.0):
            out = Scheduler.handle_pd_role_switch(
                s,
                PdRoleSwitchReqInput(new_role="decode", decode_cuda_graph_memory_gb=1),
            )
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertIn("capture failed", out.message)

    def test_ep_uses_only_the_agreed_capture_plan(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = True
        group = MagicMock()
        group.all_gather_object.side_effect = lambda record: [record] * 2
        self.enterContext(
            patch.object(
                role_switch,
                "get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_size=2, tp_group=group, moe_ep_group=group
                ),
            )
        )
        self.enterContext(
            patch.object(role_switch, "get_available_gpu_memory", return_value=2.0)
        )
        req = PdRoleSwitchReqInput(
            new_role="decode",
            decode_cuda_graph_bs=[1, 256],
            decode_cuda_graph_memory_gb=1.0,
        )
        compute_bs = s.tp_worker.compute_decode_cuda_graph_capture_bs
        with (
            rc.get_context().override_server_args(
                disaggregation_mode="prefill", moe_a2a_backend="deepep"
            ),
            patch.object(role_switch.torch.cuda, "synchronize"),
        ):
            compute_bs.return_value = []
            out = Scheduler.handle_pd_role_switch(s, req)
            self.assertFalse(out.success)
            self.assertTrue(out.safe_to_restore)
            s.teardown_disaggregation.assert_not_called()
            compute_bs.reset_mock()
            compute_bs.return_value = [1]
            s.tp_worker.get_decode_cuda_graph_bs.return_value = [1]
            out = Scheduler.handle_pd_role_switch(s, req)
            self.assertTrue(out.success, out.message)
            compute_bs.assert_called_once_with((1, 256))
            group.all_gather_object.assert_called_with((None, ("prefill", (1,))))
            s.tp_worker.ensure_decode_cuda_graphs.assert_called_once_with((1,))

    def test_rejected_when_not_idle(self):
        s = self._scheduler(DisaggregationMode.PREFILL, idle=False)
        out = _switch_role(s, "decode")
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("not idle", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_while_a_retract_pause_holds_requests(self):
        s = self._scheduler(DisaggregationMode.DECODE)
        # is_fully_idle skips held requests, so it still reports idle.
        held = IndexedReqList(ListKind.PD_HELD)
        move([MagicMock(owner_list=None)], held)
        s.request_lists.return_value = {ListKind.PD_HELD: held}
        out = _switch_role(s, "prefill")
        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_missing(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = True
        out = _switch_role(s, "decode")

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("decode_cuda_graph_memory_gb is required", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_decode_graph_headroom_is_insufficient(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.device = "cuda"
        s.tp_worker.needs_decode_cuda_graph_capture.return_value = True
        with patch.object(role_switch, "get_available_gpu_memory", return_value=0.5):
            out = _switch_role(s, "decode", decode_cuda_graph_memory_gb=1.0)

        self.assertFalse(out.success)
        self.assertTrue(out.safe_to_restore)
        self.assertIn("insufficient decode CUDA graph headroom", out.message)
        s.teardown_disaggregation.assert_not_called()
        self.assertEqual(rc.get_disagg().disaggregation_mode, "prefill")

    def test_rejected_when_switch_in_progress(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_in_progress = True
        out = _switch_role(s, "decode")
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("in progress", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rejected_when_unhealthy(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        s._pd_role_switch_unhealthy = True
        out = _switch_role(s, "decode")
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        s.teardown_disaggregation.assert_not_called()

    def test_rebuild_failure_marks_unhealthy_and_notifies(self):
        s = self._scheduler(DisaggregationMode.PREFILL)
        # Rebuild of the new role fails after the old role was torn down.
        s.init_disaggregation = MagicMock(side_effect=RuntimeError("boom"))

        out = _switch_role(s, "decode")

        # Fail loud (notify), mark unhealthy, no in-place rollback attempt.
        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown + rebuild attempted exactly once (no rollback).
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        self.assertEqual(s.init_disaggregation.call_count, 1)
        # The override stands: every reader sees the new role.
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.DECODE)
        # A subsequent switch is rejected because the instance is unhealthy.
        out2 = _switch_role(s, "prefill")
        self.assertFalse(out2.success)
        self.assertIn("unhealthy", out2.message)

    def test_teardown_failure_marks_unhealthy(self):
        """Teardown, the role flip and rebuild are one atomic step: a failure
        during teardown (not only rebuild) must also mark the instance unhealthy
        and must not proceed to rebuild."""
        s = self._scheduler(DisaggregationMode.PREFILL)
        s.teardown_disaggregation.side_effect = RuntimeError("boom")

        out = _switch_role(s, "decode")

        self.assertFalse(out.success)
        self.assertFalse(out.safe_to_restore)
        self.assertIn("unhealthy", out.message)
        self.assertIn("restart", out.message)
        self.assertTrue(s._pd_role_switch_unhealthy)
        self.assertFalse(s._event_loop_should_restart)
        self.assertFalse(s._pd_role_switch_in_progress)
        # Teardown raised, so rebuild is never attempted.
        self.assertEqual(s.teardown_disaggregation.call_count, 1)
        s.init_disaggregation.assert_not_called()
        self.assertEqual(s.disaggregation_mode, DisaggregationMode.PREFILL)


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class TestPdRoleSwitchAcrossEpRanks(unittest.TestCase):
    @staticmethod
    def _run_role_switch_checks_on_rank(rank, rendezvous):
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=30),
        )
        try:
            parallel = SimpleNamespace(moe_ep_size=2)
            worker = MagicMock()
            worker.needs_decode_cuda_graph_capture.return_value = True
            worker.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
            scheduler = SimpleNamespace(
                server_args=ServerArgs(model_path="dummy", enable_pd_role_switch=True),
                device="cuda",
                disaggregation_mode=DisaggregationMode.PREFILL,
                max_running_requests=8,
                require_mlp_sync=False,
                _pd_role_switch_unhealthy=False,
                _pd_role_switch_in_progress=False,
                is_fully_idle=MagicMock(),
                request_lists=dict,
                tp_worker=worker,
            )
            rc.get_context().set_server_args(scheduler.server_args)
            group = init_world_group(ranks=[0, 1], local_rank=rank, backend="gloo")
            req = PdRoleSwitchReqInput(
                new_role="decode", prepare_only=True, decode_cuda_graph_memory_gb=1.0
            )
            with (
                patch.object(role_switch, "get_parallel", return_value=parallel),
                patch.object(
                    role_switch, "get_available_gpu_memory", return_value=2.0
                ) as memory,
                patch.object(role_switch, "teardown_disaggregation") as teardown,
                envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128),
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(128),
            ):
                for backend in ("deepep", "megamoe"):
                    parallel.tp_group = group if backend == "deepep" else None
                    parallel.moe_ep_group = group if backend == "megamoe" else None
                    with rc.get_context().override_server_args(moe_a2a_backend=backend):
                        scheduler.is_fully_idle.return_value = rank == 0
                        worker.compute_decode_cuda_graph_capture_bs.return_value = (
                            [1, 2] if rank else [1]
                        )
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert not out.success and out.safe_to_restore, (backend, out)
                        assert "EP rank 1: instance is not idle" in out.message

                        scheduler.is_fully_idle.return_value = True
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert not out.success and out.safe_to_restore, (backend, out)
                        assert "inconsistent" in out.message

                        if rank == 1:
                            scheduler.disaggregation_mode = DisaggregationMode.DECODE
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert not out.success and not out.safe_to_restore, (
                            backend,
                            out,
                        )
                        assert "inconsistent" in out.message
                        scheduler.is_fully_idle.return_value = False
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert not out.success and not out.safe_to_restore, out
                        assert "EP rank 0: instance is not idle" in out.message
                        scheduler.is_fully_idle.return_value = True
                        scheduler.disaggregation_mode = DisaggregationMode.PREFILL

                        worker.compute_decode_cuda_graph_capture_bs.return_value = [
                            1,
                            2,
                        ]
                        if rank == 1:
                            memory.side_effect = RuntimeError("memory query failed")
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert not out.success and out.safe_to_restore, (backend, out)
                        assert (
                            "EP rank 1: role switch check failed: memory query failed"
                            in out.message
                        )

                        memory.side_effect = None
                        out = role_switch.handle_pd_role_switch(scheduler, req)
                        assert out.success and out.message == "ready", (backend, out)
                teardown.assert_not_called()
        finally:
            dist.destroy_process_group()

    def test_all_ranks_get_the_same_switch_result(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            fork_ranks(
                self._run_role_switch_checks_on_rank, args=(rendezvous,), nprocs=2
            )


class TestPdRoleSwitchStartupValidation(unittest.TestCase):
    @staticmethod
    def _args(**kwargs):
        return ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            enable_pd_role_switch=True,
            **kwargs,
        )

    def test_allows_fixed_ep_backends(self):
        for backend in ("deepep", "megamoe"):
            with self.subTest(backend=backend):
                validate_pd_role_switch_config(
                    self._args(
                        tp_size=2,
                        ep_size=2,
                        moe_a2a_backend=backend,
                        deepep_mode="auto",
                    )
                )

    def test_rejects_unsupported_configurations(self):
        dp_control = dict(
            tp_size=2, attn_dp_size=2, enable_dp_attention_local_control_broadcast=True
        )
        for fields, error in (
            (dp_control, "local control broadcast"),
            (dict(ep_size=2), "expert parallelism"),
            (
                dict(moe_a2a_backend="deepep", deepep_mode="normal"),
                "--deepep-mode auto",
            ),
            (
                dict(moe_a2a_backend="deepep", deepep_mode="low_latency"),
                "--deepep-mode auto",
            ),
            (
                dict(moe_a2a_backend="deepep", elastic_ep_backend="nixl"),
                "elastic expert",
            ),
            (dict(moe_a2a_backend="mori"), "MoE all-to-all"),
            (dict(pp_size=2), "pipeline parallelism"),
            (dict(dcp_size=2), "decode context parallelism"),
            (dict(speculative_algorithm="EAGLE"), "speculative decoding"),
        ):
            with self.subTest(**fields), self.assertRaisesRegex(ValueError, error):
                validate_pd_role_switch_config(self._args(**fields))


# --- teardown: transfer-worker thread-leak fix + prefix-cache release (radix ON) ---
import threading  # noqa: E402
import time  # noqa: E402

import zmq  # noqa: E402

try:
    from sglang.srt.disaggregation.common.utils import (  # noqa: E402,F811
        FastQueue as _FQ,
    )
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager  # noqa: E402

    _HAS_MOONCAKE = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_MOONCAKE = False

try:
    _HAS_ROLE_SWITCH = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_ROLE_SWITCH = False


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeTeardownNoThreadLeak(unittest.TestCase):
    """teardown() must stop+join the transfer workers it started, so a P->D->P
    flip loop does not leak transfer threads per cycle."""

    def setUp(self):
        patcher = patch(
            "sglang.srt.disaggregation.mooncake.conn.get_parallel",
            return_value=SimpleNamespace(
                enable_dsa_cache_layer_split=False,
                enable_cp_tp_group_sharing=False,
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _manager(self):
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m.disaggregation_mode = DisaggregationMode.PREFILL
        m._stopped = False
        m.enable_trace = False
        m._worker_threads = []
        m.transfer_queues = [_FQ() for _ in range(3)]
        m.executors = [concurrent.futures.ThreadPoolExecutor(1) for _ in range(3)]
        m.server_socket = MagicMock()
        m._zmq_ctx = MagicMock()
        m._socket_lock = threading.Lock()
        m._socket_cache = {}
        m._monitor_cache = {}
        m.transport = MagicMock()
        m._tp_up_scratch = MagicMock()
        m.request_status = MagicMock(spec=PPConsensusStore)
        # Built from KVArgs' own annotations: teardown walks several ptr/len
        # pairs, and hardcoding them here goes stale every time one is added.
        from sglang.srt.disaggregation.base.conn import KVArgs

        m.kv_args = SimpleNamespace(**{name: [] for name in KVArgs.__annotations__})
        return m

    def test_teardown_joins_transfer_workers(self):
        m = self._manager()
        for i, (q, ex) in enumerate(zip(m.transfer_queues, m.executors)):
            t = threading.Thread(
                target=m.transfer_worker, args=(q, ex, None, i), daemon=True
            )
            t.start()
            m._worker_threads.append(t)
        started = list(m._worker_threads)
        time.sleep(0.05)  # let workers park in FastQueue.get()
        for t in started:
            self.assertTrue(t.is_alive())

        MooncakeKVManager.teardown(m)

        for t in started:
            self.assertFalse(t.is_alive(), "transfer worker survived teardown (leak)")
        self.assertEqual(m._worker_threads, [])
        self.assertEqual(m.transfer_queues, [])
        self.assertEqual(m.executors, [])
        m.request_status.close.assert_called_once_with()
        # The gather scratch is registered with the engine, not the transport.
        m._tp_up_scratch.close.assert_called_once_with()

    def test_teardown_pins_the_gather_scratch_of_a_worker_that_outlives_the_join(self):
        """A worker still running after the join may read its gather scratch, so it
        stays registered and allocated after the manager is discarded."""
        from sglang.srt.disaggregation.mooncake import tp_up_gather

        class _ShortJoinThread(threading.Thread):
            # Shortens teardown's 3 s join; the worker is held either way.
            def join(self, timeout=None):
                super().join(timeout=0.05)

        def _buffer(size, device, gpu_id, custom_mem_pool=None):
            return MagicMock(
                get_ptr=MagicMock(return_value=0x1000),
                get_size=MagicMock(return_value=size),
            )

        m = self._manager()
        engine = MagicMock()
        engine.try_register.return_value = True
        pool = tp_up_gather.GatherScratchPool(engine=engine, gpu_id=0)
        m._tp_up_scratch = pool
        holding, release = threading.Event(), threading.Event()
        seen = {}

        def worker():
            # Hold the scratch mid-send across teardown, then ask for a larger one.
            seen["scratch"] = pool.get(64)
            holding.set()
            release.wait(10)
            seen["pinned"] = any(
                s is seen["scratch"] for s in tp_up_gather._PINNED_SCRATCH
            )
            try:
                pool.get(tp_up_gather.STATE_SCRATCH_MIN_BYTES * 2)
            except RuntimeError as e:
                seen["regrow"] = e

        pinned = len(tp_up_gather._PINNED_SCRATCH)
        t = _ShortJoinThread(target=worker, daemon=True)
        with (
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
            patch(
                "sglang.srt.disaggregation.common.staging_buffer.StagingBuffer",
                side_effect=_buffer,
            ),
        ):
            try:
                t.start()
                self.assertTrue(holding.wait(10))
                m._worker_threads = [t]
                MooncakeKVManager.teardown(m)
                self.assertTrue(t.is_alive())
                release.set()
                threading.Thread.join(t, timeout=10)
                self.assertFalse(t.is_alive())
                self.assertTrue(seen["pinned"])
                self.assertRegex(str(seen["regrow"]), "torn down")
                engine.batch_deregister.assert_not_called()
                engine.try_register.assert_called_once()
            finally:
                release.set()
                del tp_up_gather._PINNED_SCRATCH[pinned:]


@unittest.skipUnless(_HAS_MOONCAKE, "mooncake not importable in this environment")
class TestMooncakeBootstrapThreadRobustness(unittest.TestCase):
    """The prefill bootstrap loop moved from a blocking recv_multipart() to a
    500ms poll + _stopped check (so teardown, i.e. a runtime role switch, can
    stop it). That loop runs on every mooncake PD instance, so pin the
    contract with real ZMQ traffic driven through the ABORT -> ABORT_ACK
    path: no message loss while idle or bursting, and prompt exit once
    _stopped is set. Unlike mori, the loop has no try/except around recv: a
    recv error terminates the thread (see test_recv_error_kills_thread).
    """

    class _FlakySocket(zmq.Socket):
        """Real PULL socket whose next recv can be forced to fail once,
        emulating a transient ZMQ error between poll() and recv()."""

        fail_next_recv = False

        def recv_multipart(self, *args, **kwargs):
            if type(self).fail_next_recv:
                type(self).fail_next_recv = False
                raise RuntimeError("transient recv failure")
            return super().recv_multipart(*args, **kwargs)

    def setUp(self):
        self._FlakySocket.fail_next_recv = False
        self._ctx = zmq.Context()
        sock = self._FlakySocket(self._ctx, zmq.PULL)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        m = MooncakeKVManager.__new__(MooncakeKVManager)
        m._stopped = False
        m._worker_threads = []
        m.server_socket = sock
        # The receive path is gated on this flag: role switch must be on for
        # the poll-with-timeout loop these tests exercise.
        m.server_args = SimpleNamespace(enable_pd_role_switch=True)
        # Read by the receive loop; off keeps these tests on the plain ACK path.
        m.enable_deferred_decode_kv_release = False
        # ABORT for an unknown room takes the "ignoring" branch and still
        # ACKs, giving a side-effect-free probe of the receive loop.
        m.request_status = {}
        m._socket_send_locks = {}

        def _connect(endpoint, is_ipv6=False):
            m._socket_send_locks.setdefault(endpoint, threading.Lock())
            return m._connect.return_value

        m._connect = MagicMock(side_effect=_connect)
        self.m = m
        self._push = self._ctx.socket(zmq.PUSH)
        self._push.connect(f"tcp://127.0.0.1:{port}")

    def tearDown(self):
        self.m._stopped = True
        for t in self.m._worker_threads:
            t.join(timeout=3.0)
        self._push.close(linger=0)
        self.m.server_socket.close(linger=0)
        self._ctx.destroy(linger=0)

    def _start(self):
        MooncakeKVManager.start_prefill_thread(self.m)
        (thread,) = self.m._worker_threads
        return thread

    def _send_abort(self, room):
        self._push.send_multipart(
            [b"ABORT", str(room).encode("ascii"), b"127.0.0.1", b"9999"]
        )

    def _wait_acks(self, n, timeout=10.0):
        send = self.m._connect.return_value.send_multipart
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if send.call_count >= n:
                return
            time.sleep(0.02)
        self.fail(f"expected {n} ABORT_ACKs, got {send.call_count}")

    def test_messages_processed_across_idle_poll_timeouts(self):
        self._start()
        self._send_abort(1)
        self._wait_acks(1)
        # Idle past a full poll timeout, then traffic must still flow: the
        # empty-poll -> continue path must not disturb the socket.
        time.sleep(0.8)
        self._send_abort(2)
        self._wait_acks(2)

    def test_no_message_loss_under_burst(self):
        self._start()
        n = 200
        for i in range(n):
            self._send_abort(i)
        # Two-step poll+recv must consume every queued message exactly once.
        self._wait_acks(n)

    def test_recv_error_kills_thread(self):
        # No try/except guards recv() in the mooncake loop (unlike mori): a
        # recv error terminates the thread and the loop stops processing.
        # Pin that contract so adding error handling stays a deliberate,
        # reviewed change rather than a silent behavior shift.
        thread = self._start()
        self._FlakySocket.fail_next_recv = True
        self._send_abort(3)
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread survived recv error")
        self.assertFalse(self._FlakySocket.fail_next_recv)  # fault consumed

    def test_exits_promptly_when_stopped_while_idle(self):
        thread = self._start()
        self.m._stopped = True
        # Poll timeout is 500ms, so the flag must be observed within ~1 cycle
        # (this is what keeps teardown / role switch from hanging).
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "bootstrap thread leaked past stop")


class TestDPRoleSwitch(unittest.IsolatedAsyncioTestCase):
    async def test_all_workers_must_be_ready_before_switching(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(dp_size, attn_dp_size)

    async def test_insufficient_headroom_prevents_switching_all_workers(self):
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                await self._check_preflight(
                    dp_size, attn_dp_size, insufficient_memory=True
                )

    async def _check_preflight(self, dp_size, attn_dp_size, insufficient_memory=False):
        from sglang.srt.managers import tokenizer_control_mixin as control

        fixture = TestHandlePdRoleSwitch()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.addCleanup(fixture.doCleanups)
        schedulers = [fixture._scheduler(DisaggregationMode.PREFILL) for _ in range(2)]
        available_memory = [2.0, 2.0]
        for scheduler in schedulers:
            scheduler.device = "cuda"
            scheduler.tp_worker.get_decode_cuda_graph_bs.return_value = (
                [] if insufficient_memory else [1]
            )
            scheduler.tp_worker.needs_decode_cuda_graph_capture.return_value = (
                insufficient_memory
            )
        # The workers share this process's context, so each one's role is kept
        # here and published before its handler runs.
        roles = [DisaggregationMode.PREFILL.value] * len(schedulers)

        async def fanout(req):
            results = []
            for index, scheduler in enumerate(schedulers):
                rc.get_context().set_server_args(scheduler.server_args)
                rc.get_context().override("test.role", disaggregation_mode=roles[index])
                with patch.object(
                    role_switch,
                    "get_available_gpu_memory",
                    return_value=available_memory[index],
                ):
                    results.append(role_switch.handle_pd_role_switch(scheduler, req))
                roles[index] = rc.get_disagg().disaggregation_mode
            if req.prepare_only:
                for scheduler in schedulers:
                    scheduler.init_disaggregation.assert_not_called()
            return results

        manager = SimpleNamespace(
            server_args=SimpleNamespace(enable_pd_role_switch=True),
            auto_create_handle_loop=MagicMock(),
            pd_role_switch_communicator=AsyncMock(side_effect=fanout),
            record_config_updates=MagicMock(),
            disaggregation_mode=DisaggregationMode.PREFILL,
        )
        req = PdRoleSwitchReqInput(
            new_role="decode",
            decode_cuda_graph_memory_gb=1.0 if insufficient_memory else None,
        )
        with patch.object(
            control,
            "get_parallel",
            return_value=SimpleNamespace(
                dp_size=dp_size,
                attn_dp_size=attn_dp_size,
                num_dp_ranks=dp_size * attn_dp_size,
            ),
        ):
            if insufficient_memory:
                available_memory[1] = 0.5
            else:
                schedulers[1].is_fully_idle.return_value = False
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertFalse(out.success)
            self.assertTrue(out.safe_to_restore)
            self.assertIn(
                "insufficient" if insufficient_memory else "not idle", out.message
            )
            manager.pd_role_switch_communicator.assert_awaited_once()
            self.assertTrue(
                manager.pd_role_switch_communicator.call_args.args[0].prepare_only
            )
            manager.record_config_updates.assert_not_called()
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_not_called()
                scheduler.teardown_disaggregation.assert_not_called()
            self.assertEqual(roles, ["prefill"] * len(schedulers))

            available_memory[1] = 2.0
            schedulers[1].is_fully_idle.return_value = True
            out = await control.TokenizerControlMixin.pd_role_switch(manager, req)
            self.assertTrue(out.success)
            self.assertEqual(manager.disaggregation_mode, DisaggregationMode.DECODE)
            for scheduler in schedulers:
                scheduler.init_disaggregation.assert_called_once()
            self.assertEqual(roles, ["decode"] * len(schedulers))


if __name__ == "__main__":
    unittest.main()
