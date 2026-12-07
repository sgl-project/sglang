import datetime
import socket
import time
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    run_in_child,
)

maybe_stub_sgl_kernel()

import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import Backend  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=61, suite="base-a-test-cpu")

# The TP group's two process groups, told apart by identity.
_DEVICE_GROUP = object()
_CPU_GROUP = object()


class TestDPBalanceStats(CustomTestCase):
    def _prepare_dp2_batch(
        self,
        forward_mode,
        local_tokens: int,
        peer_tokens: int,
        *,
        reqs: Optional[list] = None,
        peer_attention_pairs: Optional[int] = None,
        peer_health_check: bool = False,
        get_idle_batch=None,
        sync_wait_carry=None,
        wait_seconds=None,
        runs_ahead_of_forwards=False,
        disable_overlap_schedule=True,
    ):
        if reqs is None:
            # One-token rows, the shortest a decode row can be.
            reqs = [
                SimpleNamespace(rid=f"req-{i}", seqlen=1) for i in range(local_tokens)
            ]
        batch = SimpleNamespace(
            forward_mode=forward_mode,
            batch_size=lambda: local_tokens,
            spec_info=None,
            reqs=list(reqs),
            # Spec batches carry no CPU seq_lens at schedule time.
            seq_lens_cpu=None,
            dp_balance_stats=None,
        )
        gathered_mode = forward_mode or ForwardMode.IDLE
        tbo_preparer = Mock()
        tbo_preparer.prepare_all_gather.return_value = (True, gathered_mode.value)
        tbo_preparer.compute_output.return_value = (None, gathered_mode)

        def fake_all_gather_single(output, local, group, **_):
            peer = local.clone()
            peer[0] = peer[1] = peer_tokens  # num_tokens, num_tokens_for_logprob
            peer[9] = int(peer_health_check)
            # attention_pairs; one-token rows unless the test says otherwise.
            peer[10] = (
                peer_tokens if peer_attention_pairs is None else peer_attention_pairs
            )
            output.copy_(torch.stack([local, peer]).flatten())

        # all_gather reads the clock once before and once after the collective.
        clock = (
            patch.object(dp_attn.time, "perf_counter", side_effect=[0.0, wait_seconds])
            if wait_seconds is not None
            else patch.object(
                dp_attn.time, "perf_counter", wraps=dp_attn.time.perf_counter
            )
        )
        with (
            clock,
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
            patch.object(dp_attn, "_ENABLE_METRICS_DP_ATTENTION", True),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=2,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    tp_group=SimpleNamespace(
                        device_group=_DEVICE_GROUP,
                        device="cpu",
                        cpu_group=_CPU_GROUP,
                        active_ranks_cpu=torch.ones(2, dtype=torch.int64),
                    ),
                ),
            ),
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
            patch.object(
                dp_attn,
                "get_schedule",
                return_value=SimpleNamespace(
                    runs_ahead_of_forwards=runs_ahead_of_forwards,
                    disable_overlap_schedule=disable_overlap_schedule,
                ),
            ),
            patch.object(
                dp_attn, "exchange_sync_rows", side_effect=fake_all_gather_single
            ),
        ):
            return dp_attn.prepare_mlp_sync_batch_raw(
                batch if forward_mode is not None else None,
                model_runner=SimpleNamespace(
                    prefill_cuda_graph_runner=None,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model_config=object(),
                ),
                get_idle_batch=get_idle_batch
                or Mock(side_effect=AssertionError("local batch must not be replaced")),
                disable_cuda_graph=False,
                require_mlp_tp_gather=True,
                offload_tags=set(),
                sync_wait_carry=sync_wait_carry,
            )

    def test_attached_to_batch_after_dp_gather(self):
        result = self._prepare_dp2_batch(
            ForwardMode.DECODE, local_tokens=4, peer_tokens=8
        )

        self.assertEqual(result.global_num_tokens, [4, 8])
        stats = result.dp_balance_stats
        self.assertEqual(
            (stats.local_tokens, stats.max_tokens, stats.sum_tokens, stats.num_ranks),
            (4, 8, 12, 2),
        )
        self.assertEqual(stats.imbalance_tokens, 4)
        self.assertAlmostEqual(stats.max_over_mean, 8 * 2 / 12)
        self.assertGreater(stats.sync_wait_seconds, 0)

    def test_gather_group_follows_forwards_in_flight(self):
        """The MLP-sync gather rides the device group only when overlap is disabled
        and no forward runs ahead; every other config gathers on the CPU group."""
        loops = {
            # name: (runs_ahead_of_forwards, disable_overlap_schedule, group)
            "normal": (False, True, _DEVICE_GROUP),
            "overlap": (True, False, _CPU_GROUP),
            "pp2": (True, True, _CPU_GROUP),
            "mlx_overlap": (False, False, _CPU_GROUP),
        }
        for name, (runs_ahead, overlap_off, group) in loops.items():
            with (
                self.subTest(loop=name),
                patch.object(
                    dp_attn.MLPSyncBatchInfo,
                    "all_gather",
                    autospec=True,
                    side_effect=dp_attn.MLPSyncBatchInfo.all_gather,
                ) as all_gather,
            ):
                self._prepare_dp2_batch(
                    ForwardMode.DECODE,
                    local_tokens=4,
                    peer_tokens=8,
                    runs_ahead_of_forwards=runs_ahead,
                    disable_overlap_schedule=overlap_off,
                )
                self.assertIs(all_gather.call_args.kwargs["group"], group)

    def test_attention_pairs_follow_context_not_rows(self):
        """Fewer rows with longer contexts is the busier rank in pairs.

        Rows and pairs are gathered side by side, so the two series can
        disagree on which rank is the busiest; this is the case the pair
        series exists for.
        """
        reqs = [SimpleNamespace(rid=f"req-{n}", seqlen=n) for n in (1000, 3000)]
        result = self._prepare_dp2_batch(
            ForwardMode.DECODE,
            local_tokens=2,
            peer_tokens=8,
            reqs=reqs,
            peer_attention_pairs=800,
        )

        stats = result.dp_balance_stats
        self.assertEqual((stats.local_tokens, stats.imbalance_tokens), (2, 6))
        self.assertEqual(
            (stats.local_attention_pairs, stats.max_attention_pairs), (4000, 4000)
        )
        self.assertEqual(stats.imbalance_attention_pairs, 0)
        self.assertAlmostEqual(stats.max_over_mean, 8 * 2 / 10)

    def test_attention_pairs_gathered_without_the_metrics_flag(self):
        """The pair column must not depend on a per-process flag: a rank with
        the flag off would gather zeros and trip the pair-count guard on its
        flag-on peers."""
        with patch.object(dp_attn, "_ENABLE_METRICS_DP_ATTENTION", False):
            info = dp_attn.MLPSyncBatchInfo(
                num_dp_ranks=2,
                tp_size=1,
                cp_size=1,
                num_tokens=2,
                num_tokens_for_logprob=2,
                can_run_decode_cuda_graph=True,
                can_run_draft_cuda_graph=True,
                can_run_prefill_cuda_graph=False,
                is_extend_in_batch=False,
                local_can_run_tbo=False,
                local_forward_mode=ForwardMode.DECODE.value,
                attention_pairs=dp_attn._local_attention_pairs(
                    SimpleNamespace(
                        forward_mode=ForwardMode.DECODE,
                        seq_lens_cpu=None,
                        reqs=[SimpleNamespace(seqlen=5), SimpleNamespace(seqlen=7)],
                    )
                ),
            )
        self.assertEqual(info._get_local_tensor(device="cpu")[10].item(), 12)

    def test_decode_pairs_from_seq_lens_cpu_match_request_lengths(self):
        """The prepared seq_lens_cpu fast path and the committed-length
        fallback count the same pairs, so the series has no discontinuity when
        a batch switches between them."""
        lens = [3, 5, 9]
        fast = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor(lens),
            reqs=[],
        )
        slow = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=None,
            reqs=[SimpleNamespace(seqlen=n) for n in lens],
        )
        self.assertEqual(
            dp_attn._local_attention_pairs(fast), dp_attn._local_attention_pairs(slow)
        )
        self.assertEqual(dp_attn._local_attention_pairs(fast), 17)

    def _adapter(self):
        return dp_attn.SchedulerDPAttnAdapter(
            model_runner=object(),
            req_to_token_pool=object(),
            token_to_kv_pool_allocator=object(),
            tree_cache=object(),
            offload_tags=set(),
            model_config=object(),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
        )

    def test_batchless_gathers_carry_wait_until_recorded_or_idle(self):
        adapter = self._adapter()
        carry = adapter.sync_wait_carry
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE, reqs=[], dp_balance_stats=None
        )

        def batchless_gather(wait_seconds):
            result = self._prepare_dp2_batch(
                None,
                local_tokens=0,
                peer_tokens=0,
                get_idle_batch=Mock(return_value=idle_batch),
                sync_wait_carry=carry,
                wait_seconds=wait_seconds,
            )
            self.assertIsNone(result)

        batchless_gather(0.001)
        batchless_gather(0.002)
        self.assertAlmostEqual(carry.seconds, 0.003)
        result = self._prepare_dp2_batch(
            ForwardMode.DECODE,
            local_tokens=4,
            peer_tokens=8,
            sync_wait_carry=carry,
            wait_seconds=0.0005,
        )
        self.assertAlmostEqual(result.dp_balance_stats.sync_wait_seconds, 0.0035)
        self.assertEqual(carry.seconds, 0.0)

        # An iteration that ends without a batch drops what it carried.
        batchless_gather(0.004)
        adapter.drop_sync_wait_carry()
        self.assertEqual(carry.seconds, 0.0)


class TestPrefillCudaGraphVote(CustomTestCase):
    def _vote(self, mode, *, mm=None):
        runner_cls = dp_attn.PrefillCudaGraphRunner
        runner = Mock(spec=runner_cls)
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._qwen_bcg_hc_sidechannel = True
        runner._backend_vote_prefill_cuda_graph = None
        runner.can_replay_locally.side_effect = lambda **kwargs: (
            not kwargs["contains_mm_inputs"]
            or runner_cls.can_replay_locally(self=runner, **kwargs)
        )
        batch = SimpleNamespace(
            forward_mode=mode,
            extend_num_tokens=4,
            multimodal_inputs=mm,
            input_embeds=None,
            replace_embeds=None,
            prefix_lens=[1, 1],
            return_logprob=False,
            batch_size=lambda: 2,
        )
        vote = dp_attn._local_prefill_cuda_graph_vote(
            local_batch=batch,
            num_tokens=4,
            prefill_graph_runner=runner,
            coordinated_prefill=True,
            breakable_prefill=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=object(),
        )
        return vote, runner

    def _runner_with_decode_policy(self):
        class StopSetup(Exception):
            pass

        class ModelRunner:
            @property
            def attn_backend(self):
                raise StopSetup

        runner = dp_attn.PrefillCudaGraphRunner.__new__(dp_attn.PrefillCudaGraphRunner)
        # Execute the real constructor policy, stopping before GPU/backend setup.
        with (
            patch.object(
                runner_module.BaseCudaGraphRunner, "__init__", return_value=None
            ),
            patch.object(
                runner_module,
                "get_schedule",
                return_value=SimpleNamespace(enable_mixed_chunk=False),
            ),
            self.assertRaises(StopSetup),
        ):
            dp_attn.PrefillCudaGraphRunner.__init__(runner, ModelRunner())
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.can_replay_locally = Mock(return_value=True)
        return runner

    def test_decode_conversion_respects_sm90_mega_mhc_phase_switches(self):
        for sm90 in (False, True):
            for prefill, decode in (
                (False, False),
                (True, True),
                (True, False),
                (False, True),
            ):
                for mode in (ForwardMode.DECODE, ForwardMode.EXTEND):
                    batch = SimpleNamespace(
                        forward_mode=mode,
                        input_embeds=None,
                        replace_embeds=None,
                        prefix_lens=[1, 1],
                        return_logprob=False,
                        has_grammar=False,
                        reqs=[SimpleNamespace(beam_group=None)],
                        multimodal_inputs=None,
                        batch_size=lambda: 2,
                        is_extend_in_batch=True,
                        global_num_tokens=[2, 4],
                        convert_decode_to_extend=Mock(),
                    )
                    with (
                        self.subTest(
                            sm90=sm90, prefill=prefill, decode=decode, mode=mode
                        ),
                        envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(prefill),
                        envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(decode),
                        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(False),
                        patch.object(
                            runner_module,
                            "get_platform",
                            return_value=SimpleNamespace(is_sm90=sm90),
                        ),
                        patch.object(dp_attn, "get_cp_strategy", return_value=None),
                        patch.object(
                            dp_attn,
                            "get_moe_a2a_backend",
                            return_value=SimpleNamespace(is_none=lambda: True),
                        ),
                        patch.object(dp_attn, "uses_ssm_state", return_value=False),
                        patch.object(
                            dp_attn,
                            "get_memory",
                            return_value=SimpleNamespace(enable_hisparse=False),
                        ),
                        patch.object(
                            dp_attn,
                            "get_exec",
                            return_value=SimpleNamespace(
                                overlap=SimpleNamespace(enable_two_batch_overlap=False)
                            ),
                        ),
                    ):
                        runner = self._runner_with_decode_policy()
                        self.assertEqual(
                            runner.allow_decode_to_extend,
                            not (sm90 and prefill != decode),
                        )
                        expected = not (sm90 and prefill != decode and mode.is_decode())
                        with (
                            patch.object(
                                envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL,
                                "get",
                                side_effect=AssertionError(
                                    "prefill flag read in DP vote"
                                ),
                            ),
                            patch.object(
                                envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE,
                                "get",
                                side_effect=AssertionError(
                                    "decode flag read in DP vote"
                                ),
                            ),
                            patch.object(
                                runner_module,
                                "get_platform",
                                side_effect=AssertionError("platform read in DP vote"),
                            ),
                        ):
                            for peer_prefilling in (False, True):
                                for _ in range(3):
                                    batch.is_extend_in_batch = peer_prefilling
                                    batch.convert_decode_to_extend.reset_mock()
                                    vote = dp_attn._local_prefill_cuda_graph_vote(
                                        local_batch=batch,
                                        num_tokens=2,
                                        prefill_graph_runner=runner,
                                        coordinated_prefill=True,
                                        breakable_prefill=True,
                                        spec_algorithm=SpeculativeAlgorithm.NONE,
                                        model_config=object(),
                                    )
                                    self.assertEqual(vote, expected)
                                    # Simulate the DP2 minimum with an eligible peer.
                                    batch.can_run_dp_prefill_cuda_graph = vote
                                    dp_attn.SchedulerDPAttnAdapter.maybe_convert_decode_to_extend(
                                        None, batch
                                    )
                                    self.assertEqual(
                                        batch.convert_decode_to_extend.called,
                                        expected
                                        and mode.is_decode()
                                        and peer_prefilling,
                                    )

    def test_batch_over_captured_metadata_bound_votes_eager(self):
        """An extend or mixed batch over the captured attention metadata's
        request bound votes eager, so no dp rank replays while another falls
        back at forward time."""
        runner_cls = dp_attn.PrefillCudaGraphRunner
        runner = Mock(spec=runner_cls)
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._qwen_bcg_hc_sidechannel = False
        runner._backend_vote_prefill_cuda_graph = None
        runner._is_full_backend = False
        runner._captured_attn_metadata_max_bs = 2
        runner.prefer_eager_mixed_prefill = False
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.has_mha_companion_layers = False
        runner._has_uncapturable_chunked_prefix.return_value = False
        runner.max_num_tokens = 64
        runner.capture_num_tokens = [64]
        runner._pad_to_bucket = runner_cls._pad_to_bucket
        runner.can_replay_locally.side_effect = lambda **kwargs: (
            runner_cls.can_replay_locally(self=runner, **kwargs)
        )

        def vote(mode, batch_size):
            batch = SimpleNamespace(
                forward_mode=mode,
                extend_num_tokens=48,
                multimodal_inputs=None,
                input_embeds=None,
                replace_embeds=None,
                prefix_lens=[0] * batch_size,
                return_logprob=False,
                batch_size=lambda: batch_size,
            )
            return dp_attn._local_prefill_cuda_graph_vote(
                local_batch=batch,
                num_tokens=48,
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
            )

        # Mixed batches (--enable-mixed-chunk) count their decode rows too.
        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            with self.subTest(mode=mode):
                self.assertTrue(vote(mode, batch_size=2))
                self.assertFalse(vote(mode, batch_size=3))


# The ring path (2), primes, an even non-power-of-two, and two powers of two
# with different gather / broadcast tree depths. The hosted CPU runner's
# memory caps the largest world.
class TestDPShutdownVote(CustomTestCase):
    """A ShutdownReq honored on one attention-DP rank reaches every rank
    through that step's MLP-sync gather."""

    def _prepare(self, *, local_stop: bool, peer_stop: bool):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 1,
            spec_info=None,
            reqs=[SimpleNamespace(rid="req-0", seqlen=1)],
            seq_lens_cpu=None,
            dp_balance_stats=None,
        )
        tbo_preparer = Mock()
        tbo_preparer.prepare_all_gather.return_value = (True, ForwardMode.DECODE.value)
        tbo_preparer.compute_output.return_value = (None, ForwardMode.DECODE)

        def fake_exchange(output, local, group, **_):
            self.sent_before_gather = adapter.shutdown_vote_sent.value
            peer = local.clone()
            peer[11] = int(peer_stop)
            output.copy_(torch.stack([local, peer]).flatten())

        on_peer_shutdown = Mock()
        adapter = dp_attn.SchedulerDPAttnAdapter(
            model_runner=SimpleNamespace(
                prefill_cuda_graph_runner=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
            ),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            offload_tags=set(),
            model_config=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
            get_shutting_down=lambda: local_stop,
            on_peer_shutdown=on_peer_shutdown,
        )
        self.last_adapter = adapter
        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=2,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    dwdp_size=1,
                    tp_group=SimpleNamespace(
                        device_group=object(),
                        device="cpu",
                        cpu_group=object(),
                        active_ranks_cpu=torch.ones(2, dtype=torch.int64),
                    ),
                ),
            ),
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
            patch.object(dp_attn, "cuda_graph_fully_disabled", return_value=True),
            patch.object(dp_attn, "require_mlp_tp_gather", return_value=True),
            patch.object(
                dp_attn,
                "get_schedule",
                return_value=SimpleNamespace(
                    runs_ahead_of_forwards=False, disable_overlap_schedule=True
                ),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            adapter.prepare_mlp_sync_batch(batch)
        return on_peer_shutdown

    def test_peer_shutdown_stops_this_rank(self):
        self._prepare(local_stop=False, peer_stop=True).assert_called_once_with()

    def test_local_shutdown_is_gathered(self):
        info = dp_attn.MLPSyncBatchInfo(
            num_dp_ranks=1,
            tp_size=1,
            cp_size=1,
            num_tokens=0,
            num_tokens_for_logprob=0,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=False,
            local_forward_mode=ForwardMode.IDLE.value,
            is_shutting_down=True,
        )
        self.assertEqual(info._get_local_tensor(device="cpu")[11].item(), 1)
        self.assertEqual(info._get_fallback_tensor(device="cpu")[11].item(), 0)
        info.finalize_local()
        self.assertTrue(info.any_shutting_down)


_EXCHANGE_WORLDS = (2, 3, 4, 5, 6, 8)
_EXCHANGE_ROUNDS = 4


def _exchange_worker(rank, world, port, out_q):
    """One gloo rank: every sub-world below runs the one-hop exchange and the
    real `MLPSyncBatchInfo.all_gather` for several rounds, each rank arriving
    after a random delay and a random amount of preceding CPU work."""
    import random

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        for sub in _EXCHANGE_WORLDS:
            group = dist.new_group(list(range(sub)))
            if rank >= sub:
                continue
            rng = random.Random(1000 * sub + rank)
            for round_idx in range(_EXCHANGE_ROUNDS):
                info = dp_attn.MLPSyncBatchInfo(
                    num_dp_ranks=sub,
                    tp_size=1,
                    cp_size=1,
                    num_tokens=3 + rank + 100 * round_idx,
                    num_tokens_for_logprob=3 + rank,
                    can_run_decode_cuda_graph=rank != round_idx % sub,
                    can_run_draft_cuda_graph=True,
                    can_run_prefill_cuda_graph=True,
                    is_extend_in_batch=False,
                    local_can_run_tbo=False,
                    local_forward_mode=ForwardMode.DECODE.value,
                    attention_pairs=1000 * (rank + 1) + round_idx,
                    # In the last round only the last rank (not the gather
                    # root) honored a ShutdownReq.
                    is_shutting_down=(
                        round_idx == _EXCHANGE_ROUNDS - 1 and rank == sub - 1
                    ),
                    drain_state=(rank + round_idx) % 8,
                )
                local = info._get_local_tensor(device="cpu")
                reference = torch.zeros(sub * local.numel(), dtype=torch.int64)
                dp_attn.all_gather_single(reference, local, group=group)
                # Skewed arrival: a random sleep plus preceding work of a
                # random length (tens of microseconds to ~100 ms).
                time.sleep(rng.uniform(0.0, 0.05))
                busy_until = time.perf_counter() + rng.uniform(0.0, 0.05)
                while time.perf_counter() < busy_until:
                    pass
                exchanged = torch.zeros_like(reference)
                dp_attn.exchange_sync_rows(exchanged, local, group=group)
                parallel = SimpleNamespace(
                    tp_group=SimpleNamespace(
                        active_ranks_cpu=torch.ones(sub, dtype=torch.int64)
                    )
                )
                with patch.object(dp_attn, "get_parallel", return_value=parallel):
                    info.all_gather(device="cpu", group=group)
                out_q.put(
                    (
                        sub,
                        round_idx,
                        rank,
                        torch.equal(exchanged, reference),
                        info.global_num_tokens,
                        info.global_attention_pairs,
                        info.can_run_decode_cuda_graph,
                        info.any_shutting_down,
                        info.tp0_info_cpu[:, 12].tolist(),
                    )
                )
    finally:
        dist.destroy_process_group()


class TestSyncRowExchangeGloo(CustomTestCase):
    def test_one_hop_exchange_matches_all_gather_on_every_rank(self):
        """The gloo exchange agrees bitwise with the ring all-gather on every
        rank of worlds 2..8 (primes, an even non-power-of-two, powers of two),
        over several rounds with random per-rank arrival skew."""
        world = max(_EXCHANGE_WORLDS)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        # Fork: a fresh interpreter per rank would import the whole package
        # before it exchanges a single row.
        ctx = mp.get_context("fork")
        out_q = ctx.Queue()
        procs = [
            ctx.Process(
                target=run_in_child, args=(_exchange_worker, r, world, port, out_q)
            )
            for r in range(world)
        ]
        results = {}
        try:
            for proc in procs:
                proc.start()
            for _ in range(sum(_EXCHANGE_WORLDS) * _EXCHANGE_ROUNDS):
                sub, round_idx, rank, same, tokens, pairs, graph, stop, drain = (
                    out_q.get(timeout=240)
                )
                results[(sub, round_idx, rank)] = (
                    same,
                    tokens,
                    pairs,
                    graph,
                    stop,
                    drain,
                )
            for proc in procs:
                proc.join(timeout=60)
                self.assertEqual(proc.exitcode, 0)
        finally:
            # An init-phase death must not park the shard on the gloo timeout.
            for proc in procs:
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=10)
        for sub in _EXCHANGE_WORLDS:
            for round_idx in range(_EXCHANGE_ROUNDS):
                for rank in range(sub):
                    same, tokens, pairs, graph, stop, drain = results[
                        (sub, round_idx, rank)
                    ]
                    self.assertTrue(
                        same, f"world {sub} round {round_idx} rank {rank} differs"
                    )
                    self.assertEqual(
                        tokens, [3 + r + 100 * round_idx for r in range(sub)]
                    )
                    self.assertEqual(
                        pairs, [1000 * (r + 1) + round_idx for r in range(sub)]
                    )
                    # One rank votes eager each round; the min reaches every rank.
                    self.assertFalse(graph)
                    # One rank's ShutdownReq reaches every rank in the same step.
                    self.assertEqual(stop, round_idx == _EXCHANGE_ROUNDS - 1)
                    # Every rank's drain state, one row per DP rank.
                    self.assertEqual(drain, [(r + round_idx) % 8 for r in range(sub)])


if __name__ == "__main__":
    unittest.main()
