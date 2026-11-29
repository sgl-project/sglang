import datetime
import socket
import time
import traceback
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
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.logits_processor import (  # noqa: E402
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import Backend  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (  # noqa: E402
    PrefillCudaGraphRunner,
)
from sglang.srt.observability.metrics_collector import DPBalanceStats  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=61, suite="base-a-test-cpu")


class TestDPAttnSchedulerMetadata(CustomTestCase):
    def test_dp1_skip_preserves_local_tbo_metadata(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 4,
            spec_info=None,
            reqs=[],
            seq_lens_cpu=torch.ones(4, dtype=torch.int64),
        )
        tbo_preparer = Mock()
        tbo_preparer.prepare_all_gather.return_value = (
            True,
            ForwardMode.DECODE.value,
        )
        tbo_preparer.compute_output.return_value = (2, ForwardMode.DECODE)

        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=1,
                    attn_tp_size=4,
                    attn_cp_size=1,
                    tp_group=SimpleNamespace(
                        device_group=object(), device="cpu", cpu_group=object()
                    ),
                ),
            ),
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
            patch.object(dp_attn.MLPSyncBatchInfo, "all_gather") as all_gather,
        ):
            result = dp_attn.prepare_mlp_sync_batch_raw(
                batch,
                model_runner=SimpleNamespace(
                    prefill_cuda_graph_runner=None,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model_config=object(),
                ),
                get_idle_batch=Mock(
                    side_effect=AssertionError("DP1 must not emit idle batch")
                ),
                disable_cuda_graph=False,
                require_mlp_tp_gather=False,
                disable_overlap_schedule=True,
                offload_tags=set(),
            )

        all_gather.assert_not_called()
        self.assertEqual(result.global_num_tokens, [4])
        self.assertEqual(result.tbo_split_seq_index, 2)
        self.assertEqual(result.global_forward_mode, ForwardMode.DECODE)
        self.assertEqual(result.recv_skipper_forward_mode, ForwardMode.DECODE)
        self.assertEqual(
            tbo_preparer.compute_output.call_args.args[0].tolist(),
            [[1, ForwardMode.DECODE.value]],
        )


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
                        device_group=object(),
                        device="cpu",
                        cpu_group=object(),
                        active_ranks_cpu=torch.ones(2, dtype=torch.int64),
                    ),
                ),
            ),
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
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
                disable_overlap_schedule=True,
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

    def test_prefill_chunk_pairs_are_causal(self):
        """A chunk after prefix p reads p keys per query plus the causal
        triangle inside the chunk; a one-token chunk after prefix p therefore
        costs the same as a decode row of length p + 1."""
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, prefix_lens=[10, 6], extend_lens=[4, 1]
        )
        decode = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=None,
            reqs=[SimpleNamespace(seqlen=7)],
        )
        self.assertEqual(dp_attn._local_attention_pairs(extend), (10 * 4 + 10) + 7)
        self.assertEqual(dp_attn._local_attention_pairs(decode), 7)
        self.assertEqual(dp_attn._local_attention_pairs(None), 0)
        self.assertEqual(
            dp_attn._local_attention_pairs(
                SimpleNamespace(forward_mode=ForwardMode.IDLE)
            ),
            0,
        )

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
            enable_overlap=False,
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

    def test_unrecorded_batch_steps_do_not_carry_wait(self):
        carry = self._adapter().sync_wait_carry
        carry.seconds = 0.003
        # A prebuilt batch with no work anywhere runs a step but records nothing.
        result = self._prepare_dp2_batch(
            ForwardMode.PREBUILT,
            local_tokens=0,
            peer_tokens=0,
            sync_wait_carry=carry,
            wait_seconds=0.001,
        )
        self.assertIsNone(result.dp_balance_stats)
        self.assertEqual(carry.seconds, 0.0)

    def test_health_check_probe_steps_not_recorded(self):
        probe = SimpleNamespace(rid=f"{HEALTH_CHECK_RID_PREFIX}-0", seqlen=1)
        result = self._prepare_dp2_batch(
            ForwardMode.DECODE, local_tokens=1, peer_tokens=0, reqs=[probe]
        )
        self.assertIsNone(result.dp_balance_stats)

        # The gathered flag skips the step on the ranks that only ran idle.
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE, reqs=[], dp_balance_stats=None
        )
        result = self._prepare_dp2_batch(
            None,
            local_tokens=0,
            peer_tokens=1,
            peer_health_check=True,
            get_idle_batch=Mock(return_value=idle_batch),
        )
        self.assertIs(result, idle_batch)
        self.assertIsNone(result.dp_balance_stats)

    def test_create_rejects_steps_without_tokens_or_pairs(self):
        with self.assertRaises(ValueError):
            DPBalanceStats.create(
                local_tokens=0,
                global_num_tokens=[0, 0],
                local_attention_pairs=0,
                global_attention_pairs=[0, 0],
                sync_wait_seconds=0.0,
            )
        # Rows without pairs cannot come from a correct gather.
        with self.assertRaises(ValueError):
            DPBalanceStats.create(
                local_tokens=0,
                global_num_tokens=[0, 8],
                local_attention_pairs=0,
                global_attention_pairs=[0, 0],
                sync_wait_seconds=0.0,
            )


class TestDecodeToExtendConversionVote(CustomTestCase):
    """A decode batch votes for the prefill graph only when its 1-token extend
    view can represent every row. Beam requests cannot: the converted batch
    takes the prefill result path, which commits them per-req instead of
    through the batch decode fold, and member rows carry no req."""

    def _vote(self, *, beam):
        runner = Mock(spec=dp_attn.PrefillCudaGraphRunner)
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.can_replay_locally.return_value = True
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 2,
            return_logprob=False,
            has_grammar=False,
            multimodal_inputs=None,
            reqs=[
                SimpleNamespace(beam_group=Mock() if beam else None),
                SimpleNamespace(beam_group=None),
            ],
        )
        with (
            patch.object(
                dp_attn, "get_moe_a2a_backend", return_value=Mock(is_none=lambda: True)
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
            patch.object(dp_attn, "get_cp_strategy", return_value=None),
        ):
            return dp_attn._local_prefill_cuda_graph_vote(
                local_batch=batch,
                num_tokens=2,
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
            )

    def test_plain_decode_batch_votes_for_conversion(self):
        self.assertTrue(self._vote(beam=False))

    def test_beam_request_blocks_conversion(self):
        self.assertFalse(self._vote(beam=True))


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

    def test_extend_batch_votes_for_prefill_graph(self):
        vote, runner = self._vote(ForwardMode.EXTEND)

        self.assertTrue(vote)
        runner.can_replay_locally.assert_called_once()
        self.assertFalse(runner.can_replay_locally.call_args.kwargs["is_mixed"])

    def test_mixed_batch_delegates_to_runner_policy(self):
        vote, runner = self._vote(ForwardMode.MIXED)

        self.assertTrue(vote)
        runner.can_replay_locally.assert_called_once()
        self.assertTrue(runner.can_replay_locally.call_args.kwargs["is_mixed"])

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

    @patch.object(dp_attn, "get_parallel")
    @patch.object(dp_attn, "exchange_sync_rows")
    def test_multimodal_ranks_vote_eager(self, gather, parallel):
        infos = [
            dp_attn.MLPSyncBatchInfo(
                num_dp_ranks=2,
                tp_size=1,
                cp_size=1,
                num_tokens=4,
                num_tokens_for_logprob=1,
                can_run_decode_cuda_graph=False,
                can_run_draft_cuda_graph=False,
                can_run_prefill_cuda_graph=self._vote(ForwardMode.EXTEND, mm=mm)[0],
                is_extend_in_batch=True,
                local_can_run_tbo=False,
                local_forward_mode=ForwardMode.EXTEND.value,
            )
            for mm in ([SimpleNamespace(contains_mm_input=lambda: True)], None)
        ]
        values = torch.cat([i._get_local_tensor(device="cpu") for i in infos])
        gather.side_effect = lambda output, *a, **kw: output.copy_(values)
        parallel.return_value.tp_group.active_ranks_cpu = torch.ones(2)
        for info in infos:
            info.all_gather(device="cpu", group=None)
            self.assertFalse(info.can_run_prefill_cuda_graph)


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
            enable_overlap=False,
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
                return_value=SimpleNamespace(disable_overlap_schedule=True),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            adapter.prepare_mlp_sync_batch(batch)
        return on_peer_shutdown

    def test_peer_shutdown_stops_this_rank(self):
        self._prepare(local_stop=False, peer_stop=True).assert_called_once_with()

    def test_own_shutdown_does_not_report_a_peer(self):
        self._prepare(local_stop=True, peer_stop=False).assert_not_called()
        self._prepare(local_stop=True, peer_stop=True).assert_not_called()

    def test_no_shutdown_keeps_running(self):
        self._prepare(local_stop=False, peer_stop=False).assert_not_called()

    def test_own_vote_goes_out_with_the_gather(self):
        self._prepare(local_stop=True, peer_stop=False)
        self.assertFalse(self.sent_before_gather)
        self.assertTrue(self.last_adapter.shutdown_vote_sent.value)
        self._prepare(local_stop=False, peer_stop=True)
        self.assertFalse(self.last_adapter.shutdown_vote_sent.value)

    def test_a_vote_is_pending_only_where_a_cross_dp_gather_carries_it(self):
        adapter = dp_attn.SchedulerDPAttnAdapter(
            model_runner=None,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            offload_tags=set(),
            model_config=None,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
            get_shutting_down=lambda: True,
        )
        for num_dp_ranks, skip_gather, pending in (
            (2, False, True),
            (1, False, False),
            (2, True, False),
        ):
            with (
                envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(skip_gather),
                patch.object(
                    dp_attn,
                    "get_parallel",
                    return_value=SimpleNamespace(num_dp_ranks=num_dp_ranks),
                ),
            ):
                self.assertIs(adapter.shutdown_vote_pending(), pending)

    def test_scheduler_wires_the_vote_to_its_exit(self):
        # The adapter reads the scheduler's own exit flag, a peer's vote sets it,
        # and the rank keeps one gather pending until its own vote went out.
        from sglang.srt.managers.scheduler import Scheduler

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.tp_worker = SimpleNamespace(model_runner=Mock())
        scheduler.req_to_token_pool = Mock()
        scheduler.token_to_kv_pool_allocator = Mock()
        scheduler.tree_cache = Mock()
        scheduler.weight_updater = SimpleNamespace(offload_tags=set())
        scheduler.model_config = Mock()
        scheduler.enable_overlap = False
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.require_mlp_sync = True
        scheduler.gracefully_exit = False
        scheduler.rust_server = None
        Scheduler.init_dp_attn_adapter(scheduler)
        adapter = scheduler.dp_attn_adapter
        adapter.on_peer_shutdown()
        self.assertTrue(scheduler.gracefully_exit)
        self.assertTrue(adapter.get_shutting_down())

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


class TestDPDrainColumn(CustomTestCase):
    """Every attention-DP group's listener drain state rides each step's
    MLP-sync gather to every listener."""

    def _gather(self, *, local_state: int, peer_state: int, skip_gather=False):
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
            peer = local.clone()
            peer[12] = peer_state
            output.copy_(torch.stack([local, peer]).flatten())

        on_drain_rows = Mock()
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
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
            get_drain_state=lambda: local_state,
            on_drain_rows=on_drain_rows,
        )
        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(skip_gather),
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
                return_value=SimpleNamespace(disable_overlap_schedule=True),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            adapter.prepare_mlp_sync_batch(batch)
        return on_drain_rows

    def test_every_listener_row_reaches_the_callback(self):
        self._gather(local_state=5, peer_state=1).assert_called_once_with([5, 1])

    def test_no_callback_without_gathered_metadata(self):
        self._gather(local_state=1, peer_state=1, skip_gather=True).assert_not_called()

    def test_column_defaults(self):
        # Python mode gathers 0; an inactive slot decodes as no listener.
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
        )
        self.assertEqual(info._get_local_tensor(device="cpu")[12].item(), 0)
        self.assertEqual(
            info._get_fallback_tensor(device="cpu")[12].item(),
            dp_attn.DRAIN_STATE_NO_LISTENER,
        )
        info.drain_state = 5
        info.finalize_local()
        self.assertEqual(info.tp0_info_cpu[:, 12].tolist(), [5])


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
        # Every rank would otherwise be a fresh interpreter importing the whole
        # package before it exchanges a single row; forking the ranks from one
        # preloaded server keeps the test cheap on a small CPU runner.
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload([__name__])
        out_q = ctx.Queue()
        procs = [
            ctx.Process(target=_exchange_worker, args=(r, world, port, out_q))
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


class TestTwoRankDPScorePrefillGraph(CustomTestCase):
    def test_two_rank_dp_mis_vote_and_post_forward_trim(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload([__name__])
        out_q = ctx.Queue()
        procs = [
            ctx.Process(target=_dp_score_worker, args=(r, 2, port, out_q))
            for r in range(2)
        ]
        results = {}
        try:
            for proc in procs:
                proc.start()
            for _ in range(2):
                rank, outcome = out_q.get(timeout=120)
                results[rank] = outcome
            for proc in procs:
                proc.join(timeout=60)
                self.assertEqual(proc.exitcode, 0)
        finally:
            for proc in procs:
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=10)

        for rank, expected_tokens, expected_items in ((0, 10, 3), (1, 14, 4)):
            outcome = results[rank]
            self.assertNotIn("error", outcome, outcome.get("error"))
            self.assertTrue(outcome["local_vote"])
            self.assertTrue(outcome["agreed_prefill_graph"])
            self.assertEqual(outcome["global_num_tokens"], [10, 14])
            self.assertEqual(outcome["positions_len"], expected_tokens)
            self.assertIsNone(outcome["next_token_logits"])
            self.assertEqual(outcome["hidden_rows"], expected_tokens)
            self.assertEqual(outcome["score_shape"], (expected_items, 2))
            self.assertTrue(outcome["scores_finite"])


def _dp_score_worker(rank, world, port, out_q):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        group = dist.new_group([0, 1])
        num_tokens = 10 if rank == 0 else 14
        delims = (
            torch.tensor([4, 7, 9], dtype=torch.int64)
            if rank == 0
            else torch.tensor([5, 8, 11, 13], dtype=torch.int64)
        )

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.enable_lora = False
        runner._capture_chunked_prefix = False
        runner._captured_attn_metadata_max_bs = None
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = False
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.has_mha_companion_layers = False
        runner.prefer_eager_mixed_prefill = False
        runner._backend_vote_prefill_cuda_graph = None
        runner._backend_can_run_prefill_cuda_graph = None
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.capture_num_tokens = [16]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.max_num_tokens = 16

        schedule_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=lambda: 1,
            extend_num_tokens=num_tokens,
            input_embeds=None,
            replace_embeds=None,
            prefix_lens=[0],
            return_logprob=False,
            multimodal_inputs=None,
            reqs=[
                SimpleNamespace(
                    multi_item_delimiter_indices=delims.tolist(),
                    token_indices_to_pool=None,
                    decision_layout=None,
                )
            ],
        )
        local_vote = dp_attn._local_prefill_cuda_graph_vote(
            local_batch=schedule_batch,
            num_tokens=num_tokens,
            prefill_graph_runner=runner,
            coordinated_prefill=True,
            breakable_prefill=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            model_config=None,
        )

        info = dp_attn.MLPSyncBatchInfo(
            num_dp_ranks=2,
            tp_size=1,
            cp_size=1,
            num_tokens=num_tokens,
            num_tokens_for_logprob=num_tokens,
            can_run_decode_cuda_graph=False,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=local_vote,
            is_extend_in_batch=True,
            local_can_run_tbo=False,
            local_forward_mode=ForwardMode.EXTEND.value,
            attention_pairs=num_tokens * num_tokens,
        )
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(active_ranks_cpu=torch.ones(2, dtype=torch.int64))
        )
        with patch.object(dp_attn, "get_parallel", return_value=parallel):
            info.all_gather(device="cpu", group=group)

        padded_tokens = max(info.global_num_tokens)
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(num_tokens, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
            out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens_sum=num_tokens,
            positions=torch.arange(num_tokens, dtype=torch.int64),
            seq_lens_cpu=torch.tensor([num_tokens], dtype=torch.int32),
            extend_seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
            extend_start_loc=torch.zeros(1, dtype=torch.int32),
            extend_seq_lens_cpu=[num_tokens],
            extend_prefix_lens_cpu=[0],
            extend_logprob_start_lens_cpu=[0],
            multi_item_delimiter_indices=[delims],
            is_prefill_only=True,
            return_logprob=True,
            top_logprobs_nums=[0],
            token_ids_logprobs=[[1, 2]],
            global_forward_mode=ForwardMode.EXTEND,
            global_num_tokens_cpu=info.global_num_tokens,
        )
        mock_runner = SimpleNamespace(
            attn_backend=SimpleNamespace(
                get_cuda_graph_seq_len_fill_value=lambda: 1,
                get_cpu_graph_seq_len_fill_value=lambda: 1,
            )
        )
        fb._original_batch_size = fb.batch_size
        fb._pad_inputs_to_size(mock_runner, num_tokens=padded_tokens, bs=1)

        padded_hidden = torch.linspace(
            -0.5, 0.5, steps=padded_tokens * 4, dtype=torch.float32
        ).reshape(padded_tokens, 4)
        vocab_weight = torch.linspace(
            -0.3, 0.3, steps=8 * 4, dtype=torch.float32
        ).reshape(8, 4)
        with published_topology():
            logits_metadata = LogitsMetadata.from_forward_batch(fb)
            processor = LogitsProcessor(SimpleNamespace(vocab_size=8))
            with patch.object(
                processor,
                "_get_logits",
                side_effect=lambda states, *args, **kwargs: states @ vocab_weight.T,
            ):
                out = processor.compute_logprobs_for_multi_item_scoring(
                    input_ids=fb.input_ids,
                    hidden_states=padded_hidden,
                    lm_head=None,
                    logits_metadata=logits_metadata,
                    multi_item_delimiter_indices=fb.multi_item_delimiter_indices,
                )
        out = LogitsProcessorOutput(
            next_token_logits=out.next_token_logits,
            input_token_logprobs=out.input_token_logprobs,
            input_top_logprobs_val=out.input_top_logprobs_val,
            input_top_logprobs_idx=out.input_top_logprobs_idx,
            input_token_ids_logprobs_val=out.input_token_ids_logprobs_val,
            input_token_ids_logprobs_idx=out.input_token_ids_logprobs_idx,
            hidden_states=padded_hidden,
            mm_input_embeds=out.mm_input_embeds,
        )
        fb.post_forward_mlp_sync_batch(out)

        vals = out.input_token_ids_logprobs_val[0]
        out_q.put(
            (
                rank,
                {
                    "local_vote": local_vote,
                    "agreed_prefill_graph": info.can_run_prefill_cuda_graph,
                    "global_num_tokens": info.global_num_tokens,
                    "positions_len": int(fb.positions.shape[0]),
                    "next_token_logits": out.next_token_logits,
                    "hidden_rows": int(out.hidden_states.shape[0]),
                    "score_shape": tuple(vals.shape),
                    "scores_finite": bool(torch.isfinite(vals).all()),
                },
            )
        )
    except BaseException:
        out_q.put((rank, {"error": traceback.format_exc()}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
