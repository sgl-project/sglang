"""A cold joining rank must not make live peers time out in a GPU receive."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.layers.moe.token_dispatcher import nixl
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.model_executor import model_runner
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _info(**kwargs):
    return dp_attn.MLPSyncBatchInfo(
        num_dp_ranks=3,
        tp_size=1,
        cp_size=1,
        num_tokens=0,
        num_tokens_for_logprob=0,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=True,
        is_extend_in_batch=False,
        local_can_run_tbo=True,
        local_forward_mode=ForwardMode.IDLE.value,
        **kwargs,
    )


class TestWarmupMetadata(unittest.TestCase):
    def test_idle_peers_observe_cold_rank_and_keep_departure_and_drain_columns(self):
        for use_all_reduce in (False, True):
            with self.subTest(use_all_reduce=use_all_reduce):
                info = _info(drain_state=4)
                rows = torch.stack(
                    [
                        info._get_local_tensor("cpu"),
                        info._get_fallback_tensor("cpu"),
                        _info(elastic_kernel_warmup=True)._get_local_tensor("cpu"),
                    ]
                )
                rows[2, 0] = 6
                rows[2, -1] = 1  # Pending retirement still has its own column.
                parallel = SimpleNamespace(
                    tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(3))
                )
                with (
                    patch.object(dp_attn, "get_parallel", return_value=parallel),
                    patch.object(
                        dp_attn,
                        "exchange_sync_rows",
                        side_effect=lambda out, *_args, **_kwargs: out.copy_(
                            rows.flatten()
                        ),
                    ),
                    patch.object(torch.distributed, "get_rank", return_value=0),
                    patch.object(
                        torch.distributed,
                        "all_reduce",
                        side_effect=lambda out, **_kwargs: out.copy_(rows.view_as(out)),
                    ),
                    patch(
                        "sglang.srt.elastic_ep.elastic_ep.departure_observe"
                    ) as departure,
                ):
                    info.all_gather("cpu", object(), use_all_reduce=use_all_reduce)
                self.assertTrue(info.elastic_kernel_warmup)
                self.assertEqual(info.global_num_tokens, [0, 0, 6])
                self.assertEqual(info.tp0_info_cpu[:, 12].tolist(), [4, 8, 0])
                departure.assert_called_once_with(False)
                batch = SimpleNamespace()
                dp_attn._update_gather_batch(batch, info, True)
                self.assertTrue(batch.elastic_kernel_warmup)
                self.assertFalse(batch.can_run_decode_cuda_graph)
                self.assertFalse(batch.can_run_dp_draft_cuda_graph)
                self.assertFalse(batch.can_run_dp_prefill_cuda_graph)

    def test_warm_forward_preserves_graph_votes(self):
        info = _info()
        info.finalize_local()
        batch = SimpleNamespace()
        dp_attn._update_gather_batch(batch, info, True)
        self.assertFalse(batch.elastic_kernel_warmup)
        self.assertTrue(batch.can_run_decode_cuda_graph)
        self.assertTrue(batch.can_run_dp_prefill_cuda_graph)


class TestWarmupTransport(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(dispatch_ep_size=3, num_local_experts=44)
        self.events = []
        self.buffer = SimpleNamespace(
            dispatch=lambda *_args, **_kwargs: (
                self.events.append("dispatch"),
                None,
                None,
                None,
                None,
            ),
            combine=lambda **_kwargs: (self.events.append("combine"), None, None),
        )
        self.dispatcher = nixl._NixlEPDispatcherImpl.__new__(nixl._NixlEPDispatcherImpl)
        self.dispatcher._get_buffer = lambda: self.buffer
        self.dispatcher.num_max_dispatch_tokens_per_rank = 1024
        self.dispatcher.return_recv_hook = True
        for scope in (
            patch.object(nixl.NixlEPBuffer, "_state", return_value=self.state),
            patch.object(nixl, "live_cohort_size", return_value=3),
            patch.object(
                nixl,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(elastic_ep_scale_timeout=300)
                ),
            ),
        ):
            scope.start()
            self.addCleanup(scope.stop)

    def test_fence_precedes_each_cold_exchange_and_hot_forward_skips_store(self):
        def vote(*args, **kwargs):
            self.assertEqual(args, (True, 3))
            self.assertEqual(kwargs["timeout_s"], 300)
            self.events.append("CPU fence")
            return True

        with patch.object(nixl, "cohort_vote_via_store", side_effect=vote) as store:
            with get_forward().scoped(
                forward_batch=SimpleNamespace(elastic_kernel_warmup=True)
            ):
                self.dispatcher._dispatch_core(None, None)
                self.dispatcher._combine_core(None, None, None)
            self.assertEqual(
                self.events, ["CPU fence", "dispatch", "CPU fence", "combine"]
            )
            self.dispatcher._dispatch_core(None, None)
            self.dispatcher._combine_core(None, None, None)
            self.assertEqual(store.call_count, 2)
            self.assertEqual(self.events[-2:], ["dispatch", "combine"])

    def test_failed_fence_never_enters_gpu_receive(self):
        with (
            get_forward().scoped(
                forward_batch=SimpleNamespace(elastic_kernel_warmup=True)
            ),
            patch.object(nixl, "cohort_vote_via_store", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "warmup rendezvous failed"):
                self.dispatcher._dispatch_core(None, None)
        self.assertEqual(self.events, [])


class TestLocalWarmupTracking(unittest.TestCase):
    def _runner(self):
        runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
        runner._elastic_warmed_forward_modes = set()
        runner.forward_pass_id = 0
        for name in ("msprobe_debugger", "canary_manager", "eplb_manager"):
            setattr(runner, name, None)
        runner.is_draft_worker = False
        runner.enable_elastic_ep = False
        runner.model = SimpleNamespace()
        runner._reset_new_request_rows = Mock()
        runner._forward_raw = Mock(return_value=SimpleNamespace(logits_output=None))
        return runner

    def test_idle_work_does_not_warm_real_local_mode_and_failed_forward_does_not_count(
        self,
    ):
        runner = self._runner()
        recorder = SimpleNamespace(
            with_forward_pass=lambda *_args: contextlib.nullcontext({})
        )
        with (
            patch.object(
                model_runner,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                model_runner,
                "get_forward",
                return_value=SimpleNamespace(
                    scoped=lambda **_kwargs: contextlib.nullcontext()
                ),
            ),
            patch.object(
                model_runner,
                "forward_nvtx_range",
                return_value=contextlib.nullcontext(),
            ),
            patch.object(model_runner, "build_step_span_name", return_value="test"),
            patch.object(
                model_runner,
                "get_schedule",
                return_value=SimpleNamespace(disable_overlap_schedule=True),
            ),
            patch.object(model_runner, "dumper", SimpleNamespace(may_enable=False)),
            patch.object(
                model_runner, "get_global_experts_capturer", return_value=None
            ),
            patch.object(
                model_runner, "get_global_indexer_capturer", return_value=None
            ),
            patch.object(
                model_runner.KvWeightVersionRecord, "maybe_capture", return_value=None
            ),
            patch.object(
                model_runner,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(elastic_ep_backend=None)
                ),
            ),
        ):
            for mode, tokens in (
                (ForwardMode.IDLE, 0),
                (ForwardMode.EXTEND, 6),
                (ForwardMode.DECODE, 1),
            ):
                batch = SimpleNamespace(
                    forward_mode=mode,
                    input_ids=torch.zeros(tokens, dtype=torch.int64),
                    apply_deprecated_skip_attn_backend_init=lambda *_args: None,
                )
                runner.forward(batch)
                self.assertEqual(
                    mode.value in runner._elastic_warmed_forward_modes, tokens > 0
                )
            runner._elastic_warmed_forward_modes.clear()
            runner._forward_raw.side_effect = RuntimeError("failed forward")
            with self.assertRaisesRegex(RuntimeError, "failed forward"):
                runner.forward(batch)
            self.assertEqual(runner._elastic_warmed_forward_modes, set())


if __name__ == "__main__":
    unittest.main()
