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

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import Backend  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.runner import (  # noqa: E402
    DecodeCudaGraphRunner,
    EagerRunner,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=76, suite="base-a-test-cpu")

# The TP group's two process groups, told apart by identity.
_DEVICE_GROUP = object()
_CPU_GROUP = object()


class TestDPAttnSchedulerMetadata(CustomTestCase):
    def test_short_and_long_replicas_both_admit_decode_graph(self):
        """A short row must not disable graph admission on another replica."""
        long_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, seq_lens_cpu=torch.tensor([4096])
        )
        short_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, seq_lens_cpu=torch.tensor([128])
        )
        votes = [
            dp_attn._local_decode_cuda_graph_vote(
                local_batch=batch, disable_cuda_graph=False
            )
            for batch in (long_batch, short_batch)
        ]
        infos = [
            dp_attn.MLPSyncBatchInfo(
                num_dp_ranks=2,
                tp_size=1,
                cp_size=1,
                num_tokens=1,
                num_tokens_for_logprob=1,
                can_run_decode_cuda_graph=vote,
                can_run_draft_cuda_graph=True,
                can_run_prefill_cuda_graph=False,
                is_extend_in_batch=False,
                local_can_run_tbo=True,
                local_forward_mode=ForwardMode.DECODE.value,
            )
            for vote in votes
        ]
        rows = torch.stack([info._get_local_tensor("cpu") for info in infos])
        with (
            dp_attn.get_parallel().override(
                tp_group=SimpleNamespace(
                    active_ranks_cpu=torch.ones(2, dtype=torch.int64)
                )
            ),
            patch.object(
                dp_attn,
                "exchange_sync_rows",
                side_effect=lambda output, local, group: output.copy_(rows.flatten()),
            ),
        ):
            for info in infos:
                info.all_gather(device="cpu", group=object())
                self.assertTrue(info.can_run_decode_cuda_graph)
                self.assertEqual(info.global_num_tokens, [1, 1])
        self.assertEqual(votes, [True, True])
        self.assertTrue(
            dp_attn._local_decode_cuda_graph_vote(
                local_batch=None, disable_cuda_graph=False
            )
        )

    def test_skip_all_gather_policy(self):
        with envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False):
            self.assertTrue(dp_attn.should_skip_scheduler_all_gather(num_dp_ranks=1))
            self.assertFalse(dp_attn.should_skip_scheduler_all_gather(num_dp_ranks=2))
        with envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(True):
            self.assertTrue(dp_attn.should_skip_scheduler_all_gather(num_dp_ranks=2))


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
        extension_word=None,
        peer_extension_word: int = 0,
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
            peer[16] = peer_extension_word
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
            patch.object(dp_attn, "dp_gather_slot", return_value=0),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=2,
                    attn_dp_rank=0,
                    pp_size=1,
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
                    live_scale=None,
                    prefill_cuda_graph_runner=None,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model_config=object(),
                    decode_cuda_graph_runner=None,
                ),
                get_idle_batch=get_idle_batch
                or Mock(side_effect=AssertionError("local batch must not be replaced")),
                disable_cuda_graph=False,
                require_mlp_tp_gather=True,
                offload_tags=set(),
                sync_wait_carry=sync_wait_carry,
                extension_word=extension_word,
            )

    def test_extension_word_carries_every_rank_word(self):
        """The gather hands an extension each rank's word and token count, its
        own DP row and the batch the metadata went to; sglang reads none of it."""
        word = dp_attn.DPExtensionWord(5)
        batch = self._prepare_dp2_batch(
            ForwardMode.DECODE,
            local_tokens=2,
            peer_tokens=0,
            extension_word=word,
            peer_extension_word=9,
        )
        self.assertEqual(word.words.tolist(), [[5], [9]])
        self.assertEqual(word.num_tokens.tolist(), [[2], [0]])
        self.assertEqual(word.own_dp_rank, 0)
        self.assertIs(word.batch, batch)
        self.assertEqual(batch.global_num_tokens, [2, 0])

    def test_extension_word_defaults_to_zero(self):
        info = dp_attn.MLPSyncBatchInfo(
            num_dp_ranks=2,
            tp_size=1,
            cp_size=1,
            num_tokens=1,
            num_tokens_for_logprob=1,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=True,
            local_forward_mode=ForwardMode.DECODE.value,
        )
        self.assertEqual(info._get_local_tensor(device="cpu")[16].item(), 0)
        self.assertEqual(info._get_fallback_tensor(device="cpu")[16].item(), 0)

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
        runner._captured_mha_companion = False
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
                reqs=[],
                has_bidir_reqs=False,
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

    def test_decode_vote_judges_the_converted_prefix(self):
        """A runner whose captured breaks went through the MHA companion
        replays only prefix-free batches. The vote used to judge a decode batch
        with no prefix, so this rank voted to replay and, once converted to a
        prefix-carrying extend, ran eager at forward time while its peers
        replayed. Other runners never read the prefix, so the vote does not
        build it on their scheduler hot path."""
        runner_cls = dp_attn.PrefillCudaGraphRunner
        runner = Mock(spec=runner_cls)
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._qwen_bcg_hc_sidechannel = False
        runner._backend_vote_prefill_cuda_graph = None
        runner._is_full_backend = False
        runner._captured_attn_metadata_max_bs = None
        runner.prefer_eager_mixed_prefill = False
        runner._has_uncapturable_chunked_prefix.return_value = False
        runner.capture_hidden_mode = None
        runner.max_num_tokens = 64
        runner.capture_num_tokens = [2, 64]
        runner._pad_to_bucket = runner_cls._pad_to_bucket
        runner.can_replay_locally.side_effect = lambda **kwargs: (
            runner_cls.can_replay_locally(self=runner, **kwargs)
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 2,
            return_logprob=False,
            has_grammar=False,
            multimodal_inputs=None,
            reqs=[SimpleNamespace(beam_group=None), SimpleNamespace(beam_group=None)],
            decode_to_extend_prefix_lens=Mock(return_value=[4, 6]),
        )

        def vote(companion):
            runner._captured_mha_companion = companion
            runner.captured_mha_companion = companion
            with (
                patch.object(
                    dp_attn,
                    "get_moe_a2a_backend",
                    return_value=Mock(is_none=lambda: True),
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

        self.assertFalse(vote(companion=True))
        self.assertEqual(
            runner.can_replay_locally.call_args.kwargs["prefix_lens"], [4, 6]
        )
        batch.decode_to_extend_prefix_lens.reset_mock()
        self.assertTrue(vote(companion=False))
        batch.decode_to_extend_prefix_lens.assert_not_called()
        self.assertIsNone(runner.can_replay_locally.call_args.kwargs["prefix_lens"])


class TestDPShutdownVote(CustomTestCase):
    """A ShutdownReq honored on one attention-DP rank reaches every rank
    through that step's MLP-sync gather."""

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


class TestDPStepCounter(CustomTestCase):
    """A step that every attention-DP rank launches together gets the same id
    on every rank, from that step's MLP-sync gather."""

    @staticmethod
    def _adapter(last_step_id: int = 0, **callbacks):
        adapter = dp_attn.SchedulerDPAttnAdapter(
            model_runner=SimpleNamespace(
                live_scale=None,
                prefill_cuda_graph_runner=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
                decode_cuda_graph_runner=None,
            ),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            offload_tags=set(),
            model_config=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
            **callbacks,
        )
        adapter.step_counter.last = last_step_id
        return adapter

    @staticmethod
    def _batch(forward_mode, num_reqs: int = 1, dp_step_id=None):
        return SimpleNamespace(
            forward_mode=forward_mode,
            batch_size=lambda: num_reqs,
            spec_info=None,
            reqs=[SimpleNamespace(rid=f"req-{i}", seqlen=1) for i in range(num_reqs)],
            seq_lens_cpu=None,
            dp_balance_stats=None,
            inner_idle_batch=None,
            dp_step_id=dp_step_id,
        )

    def _gather(
        self,
        adapter,
        batch,
        *,
        peer_tokens: int,
        peer_last_step_id: int,
        peer_active: bool = True,
        num_dp_ranks: int = 2,
        attn_dp_size: int = 2,
        pp_size: int = 1,
        skip_gather: bool = False,
        world_gather: bool = False,
        peer_mode: ForwardMode = ForwardMode.DECODE,
        slot: int = 0,
    ):
        """One rank's gather against a peer row built from its own row."""
        tbo_preparer = Mock()
        tbo_preparer.prepare_all_gather.return_value = (True, ForwardMode.DECODE.value)
        tbo_preparer.compute_output.return_value = (None, ForwardMode.DECODE)

        def peer_row(local):
            peer = local.clone()
            peer[0] = peer[1] = peer_tokens
            peer[5] = peer_mode.value
            peer[13] = peer_last_step_id
            return peer

        def fake_exchange(output, local, group, **_):
            output.copy_(torch.stack([local, peer_row(local)]).flatten())

        def fake_all_reduce(tensor, op, group):
            rows = tensor.view(2, -1)
            rows[1] += peer_row(rows[0])

        cpu_group = SimpleNamespace(
            device_group=object(),
            device="cpu",
            cpu_group=object(),
            active_ranks_cpu=torch.tensor([1, int(peer_active)]),
        )
        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(skip_gather),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=world_gather),
            patch.object(dp_attn, "dp_gather_slot", return_value=slot),
            patch.object(
                dp_attn, "_resolve_elastic_world_num_dp_ranks", return_value=2
            ),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=num_dp_ranks,
                    attn_dp_size=attn_dp_size,
                    pp_size=pp_size,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    dwdp_size=1,
                    tp_group=cpu_group,
                    world_group=cpu_group,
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
            patch.object(
                dp_attn.SchedulerDPAttnAdapter,
                "get_idle_batch",
                return_value=self._batch(ForwardMode.IDLE, num_reqs=0),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            return adapter.prepare_mlp_sync_batch(batch)

    def test_ranks_whose_counts_differ_number_the_step_alike(self):
        # One rank is behind (a replacement process that rejoined its slot);
        # each sees the other's count in the gathered rows. The rank without
        # requests runs an idle batch.
        behind, ahead = self._adapter(3), self._adapter(10)
        for expected in (11, 12):
            sent_behind = behind.step_counter.last
            sent_ahead = ahead.step_counter.last
            busy = self._gather(
                behind,
                self._batch(ForwardMode.DECODE, num_reqs=2),
                peer_tokens=0,
                peer_last_step_id=sent_ahead,
            )
            idle = self._gather(
                ahead, None, peer_tokens=2, peer_last_step_id=sent_behind
            )
            self.assertTrue(idle.forward_mode.is_idle())
            self.assertEqual((busy.dp_step_id, idle.dp_step_id), (expected, expected))

    def test_a_gather_that_launches_no_step_uses_no_id(self):
        # An idle engine keeps gathering, and with speculative decoding one
        # iteration can gather twice: only the gather that launches numbers.
        adapter = self._adapter()
        self.assertIsNone(
            self._gather(adapter, None, peer_tokens=0, peer_last_step_id=0)
        )
        launched = self._gather(
            adapter, self._batch(ForwardMode.DECODE), peer_tokens=0, peer_last_step_id=0
        )
        self.assertEqual(launched.dp_step_id, 1)

    def test_prebuilt_batch_carries_the_id_only_when_peers_launch_too(self):
        # The scheduler runs and reports the prebuilt batch, not the inner
        # idle batch that syncs with the peers; and the batch object outlives a
        # step, so an id from an earlier step must not stay on it.
        adapter = self._adapter(5)
        batch = self._batch(ForwardMode.PREBUILT, dp_step_id=5)
        self._gather(adapter, batch, peer_tokens=0, peer_last_step_id=5)
        self.assertIsNone(batch.inner_idle_batch)
        self.assertIsNone(batch.dp_step_id)
        self._gather(adapter, batch, peer_tokens=3, peer_last_step_id=5)
        self.assertTrue(batch.inner_idle_batch.forward_mode.is_idle())
        self.assertEqual(batch.dp_step_id, 6)

    def test_no_id_without_a_gather_across_attention_dp_ranks(self):
        # No other rank is known to launch the same step, so a consumer must
        # not be told to pair it: the batch loses the id of its previous step
        # and no id is used up.
        for name, config in (
            ("one DP rank", dict(num_dp_ranks=1, attn_dp_size=1)),
            ("gather skipped by configuration", dict(skip_gather=True)),
            ("replicas of a non-attention DP deployment", dict(attn_dp_size=1)),
            ("pipeline parallel", dict(pp_size=2)),
            ("elastic WORLD gather", dict(world_gather=True)),
        ):
            with self.subTest(name):
                adapter = self._adapter(4)
                batch = self._gather(
                    adapter,
                    self._batch(ForwardMode.DECODE, dp_step_id=4),
                    peer_tokens=1,
                    peer_last_step_id=9,
                    **config,
                )
                self.assertIsNone(batch.dp_step_id)
                self.assertEqual(adapter.step_counter.last, 4)

    def test_gang_batch_sums_request_counts_only_when_every_rank_decodes(self):
        # The gathered column is a request count for a decode rank and 0 for
        # an idle or prebuilt one, but tokens for an extending rank. The batch
        # object outlives its step, so each gather rebinds the sum; only the
        # rank in gather slot 0 (an elastic joiner's local rank 0 is not), only
        # with several DP ranks and not under PP.
        adapter = self._adapter()
        batch = self._batch(ForwardMode.DECODE, num_reqs=3)
        for peer_mode, peer_tokens, expected in (
            (ForwardMode.DECODE, 5, 8),
            (ForwardMode.PREBUILT, 0, 3),
            (ForwardMode.EXTEND, 512, None),
            (ForwardMode.IDLE, 0, 3),
        ):
            with self.subTest(peer_mode.name):
                self._gather(
                    adapter,
                    batch,
                    peer_tokens=peer_tokens,
                    peer_last_step_id=0,
                    peer_mode=peer_mode,
                )
                self.assertEqual(batch.dp_gang_decode_reqs, expected)
        for kwargs in (
            dict(num_dp_ranks=1, attn_dp_size=1),
            dict(slot=1),
            dict(pp_size=2),
        ):
            with self.subTest(**kwargs):
                batch.dp_gang_decode_reqs = 8
                self._gather(
                    adapter, batch, peer_tokens=5, peer_last_step_id=0, **kwargs
                )
                self.assertIsNone(batch.dp_gang_decode_reqs)


class TestDPAlignedProfilerDecodeWindow(CustomTestCase):
    @staticmethod
    def _run(rank1_mode):
        """Two ranks over 6 numbered steps; rank 1 gets /start_profile a step
        later and runs ``rank1_mode`` batches. Returns each rank's events."""
        from sglang.srt.managers.scheduler_components import profiler_manager

        manager_cls = profiler_manager.SchedulerProfilerManager
        events = ([], [])
        step = rank = 0

        def start(mgr, stage=None):
            mgr.profile_in_progress = True
            events[rank].append((f"start {stage.name}", step))

        def stop(mgr, stage=None):
            mgr.profile_in_progress = False
            events[rank].append((f"stop {stage.name}", step))

        group = SimpleNamespace(cpu_group=None)
        with (
            envs.SGLANG_PROFILE_V2.override(False),
            dp_attn.get_parallel().override(
                tp_group=group, attn_tp_group=group, attn_dp_enabled=True
            ),
            patch.object(manager_cls, "_start_profile", start),
            patch.object(manager_cls, "_stop_profile", stop),
            patch.object(
                profiler_manager.torch.distributed,
                "barrier",
                lambda group: events[rank].append(("barrier", step)),
            ),
        ):
            managers = [manager_cls(get_forward_ct=lambda: 0) for _ in range(2)]
            for step in range(1, 7):
                for rank, mgr in enumerate(managers):
                    if step == rank + 1:
                        mgr._init_profile(
                            "/tmp", None, 2, ["CPU"], False, False, True, "test"
                        )
                batches = [
                    SimpleNamespace(
                        forward_mode=mode, batch_size=lambda: 1, dp_step_id=step
                    )
                    for mode in (ForwardMode.DECODE, rank1_mode)
                ]
                any_hold = any(
                    mgr._holds_dp_decode_start(b) for mgr, b in zip(managers, batches)
                )
                for rank, (mgr, batch) in enumerate(zip(managers, batches)):
                    mgr._on_dp_decode_hold(step, any_hold)
                    mgr._profile_batch_predicate(batch)
                    # A step only this rank launches does not count.
                    mgr._profile_batch_predicate(
                        SimpleNamespace(forward_mode=ForwardMode.IDLE, dp_step_id=None)
                    )
        return events

    def test_ranks_ready_at_different_steps_start_and_stop_together(self):
        expected = [("start DECODE", 2), ("barrier", 2), ("stop DECODE", 4)]
        self.assertEqual(self._run(ForwardMode.DECODE), (expected, expected))

    def test_idle_rank_holds_the_start_only_under_the_min_bs_gate(self):
        expected = [("start DECODE", 2), ("barrier", 2), ("stop DECODE", 4)]
        self.assertEqual(self._run(ForwardMode.IDLE), (expected, expected))
        with envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.override(1):
            self.assertEqual(self._run(ForwardMode.IDLE), ([], []))


class TestDsv41GraphMaxSeqLenColumn(CustomTestCase):
    """On ROCm the DSV4.1 candidate graph bound rides the MLP-sync gather, so
    every attention-DP rank selects the same graph variant."""

    def _variants(self, verify_extra_tokens=0):
        from sglang.srt.layers.attention.graph_variants import (
            DSV41_CANDIDATE_FILTERED,
            Dsv41CandidateGraphVariants,
        )

        return Dsv41CandidateGraphVariants(
            graph_limits=(("candidate_unfiltered", 16384),),
            capture_labels=("candidate_unfiltered", DSV41_CANDIDATE_FILTERED),
            verify_extra_tokens=verify_extra_tokens,
        )

    def _gather(
        self,
        batch,
        *,
        peer_value: int,
        peer_tokens: int = 0,
        variants=None,
        is_hip=True,
        num_dp_ranks=2,
        disable_overlap_schedule=True,
        runs_ahead_of_forwards=False,
        get_idle_batch=None,
    ):
        tbo_preparer = Mock()
        tbo_preparer.prepare_all_gather.return_value = (True, ForwardMode.DECODE.value)
        tbo_preparer.compute_output.return_value = (None, ForwardMode.DECODE)
        self.sent = None

        def fake_exchange(output, local, group, **_):
            self.sent = int(local[17])
            peer = local.clone()
            if peer_tokens:
                peer[0] = peer_tokens
                peer[5] = ForwardMode.DECODE.value
            peer[17] = peer_value
            output.copy_(torch.stack([local, peer]).flatten())

        adapter = dp_attn.SchedulerDPAttnAdapter(
            model_runner=SimpleNamespace(
                prefill_cuda_graph_runner=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                model_config=object(),
                live_scale=None,
                decode_cuda_graph_runner=Mock(
                    spec=DecodeCudaGraphRunner, attention_graph_variants=variants
                ),
            ),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            offload_tags=set(),
            model_config=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: True,
        )
        with (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
            patch.object(dp_attn, "_is_hip", is_hip),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
            patch.object(dp_attn, "dp_gather_slot", return_value=1),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=num_dp_ranks,
                    attn_dp_size=num_dp_ranks,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    pp_size=1,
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
            patch.object(dp_attn, "cuda_graph_fully_disabled", return_value=False),
            patch.object(dp_attn, "require_mlp_tp_gather", return_value=True),
            patch.object(
                dp_attn,
                "get_schedule",
                return_value=SimpleNamespace(
                    disable_overlap_schedule=disable_overlap_schedule,
                    runs_ahead_of_forwards=runs_ahead_of_forwards,
                ),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            if get_idle_batch is not None:
                with patch.object(
                    dp_attn.SchedulerDPAttnAdapter,
                    "get_idle_batch",
                    side_effect=get_idle_batch,
                ):
                    return adapter.prepare_mlp_sync_batch(batch)
            return adapter.prepare_mlp_sync_batch(batch)

    @staticmethod
    def _decode_batch(seq_lens, reqs=()):
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: len(seq_lens),
            spec_info=None,
            reqs=list(reqs),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
            dp_balance_stats=None,
        )

    def test_decode_bound_is_the_max_over_ranks(self):
        batch = self._decode_batch([30, 70])
        out = self._gather(batch, peer_value=500, variants=self._variants())
        self.assertEqual(self.sent, 70)
        self.assertEqual(out.dp_graph_max_seq_len, 500)
        out = self._gather(
            self._decode_batch([900]), peer_value=0, variants=self._variants()
        )
        self.assertEqual(out.dp_graph_max_seq_len, 900)

    def test_verify_bound_by_schedule_mode(self):
        req = SimpleNamespace(
            rid="r",
            seqlen=12,
            origin_input_ids=[0] * 10,
            sampling_params=SimpleNamespace(max_new_tokens=32768),
        )
        batch = self._decode_batch([1000], reqs=[req])
        # Synchronous mode uses committed seq_lens_cpu max instead of budget.
        out_sync = self._gather(
            batch,
            peer_value=750,
            variants=self._variants(6),
            disable_overlap_schedule=True,
        )
        self.assertEqual(self.sent, 1000)
        self.assertEqual(out_sync.dp_graph_max_seq_len, 1000)
        # Overlap mode uses conservative request budget.
        out_ov = self._gather(
            batch,
            peer_value=0,
            variants=self._variants(6),
            disable_overlap_schedule=False,
        )
        self.assertEqual(self.sent, 10 + 32768 + 6)
        self.assertEqual(out_ov.dp_graph_max_seq_len, 10 + 32768 + 6)
        req.to_finish = object()
        self._gather(
            batch,
            peer_value=0,
            variants=self._variants(6),
            disable_overlap_schedule=False,
        )
        self.assertEqual(self.sent, dp_attn.DSV41_UNKNOWN_MAX_SEQ_LEN)

    def test_unbounded_decode_rank_forces_the_fallback(self):
        batch = self._decode_batch([5])
        batch.seq_lens_cpu = None
        out = self._gather(batch, peer_value=0, variants=self._variants())
        self.assertEqual(out.dp_graph_max_seq_len, dp_attn.DSV41_UNKNOWN_MAX_SEQ_LEN)

    def test_idle_rank_sends_zero_and_takes_the_peer_bound(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            batch_size=lambda: 0,
            spec_info=None,
            reqs=[],
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            dp_balance_stats=None,
        )
        out = self._gather(batch, peer_value=321, variants=self._variants())
        self.assertEqual(self.sent, 0)
        self.assertEqual(out.dp_graph_max_seq_len, 321)

    def test_absent_rank_creates_idle_batch_with_busy_peer_bound(self):
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            batch_size=lambda: 0,
            spec_info=None,
            reqs=[],
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            dp_balance_stats=None,
        )
        get_idle = Mock(return_value=idle_batch)
        out = self._gather(
            None,
            peer_value=100,
            peer_tokens=1,
            variants=self._variants(),
            get_idle_batch=get_idle,
        )
        get_idle.assert_called_once()
        self.assertEqual(out.dp_graph_max_seq_len, 100)
        self.assertEqual(self._variants().select(out), "candidate_unfiltered")
        out_long = self._gather(
            None,
            peer_value=20000,
            peer_tokens=1,
            variants=self._variants(),
            get_idle_batch=Mock(return_value=idle_batch),
        )
        self.assertEqual(self._variants().select(out_long), "candidate_filtered")

    def test_variants_come_only_from_a_decode_graph_runner(self):
        variants = self._variants()
        graph_runner = Mock(
            spec=DecodeCudaGraphRunner, attention_graph_variants=variants
        )
        with patch.object(dp_attn, "_is_hip", True):
            self.assertIs(
                dp_attn._dsv41_candidate_variants(
                    SimpleNamespace(decode_cuda_graph_runner=graph_runner)
                ),
                variants,
            )
            for runner in (None, Mock(spec=EagerRunner)):
                self.assertIsNone(
                    dp_attn._dsv41_candidate_variants(
                        SimpleNamespace(decode_cuda_graph_runner=runner)
                    ),
                    runner,
                )

    def test_other_configs_keep_local_selection(self):
        for kwargs in (
            dict(variants=None),
            dict(variants=self._variants(), is_hip=False),
            dict(variants=object()),
        ):
            out = self._gather(self._decode_batch([70]), peer_value=0, **kwargs)
            self.assertEqual(self.sent, 0, kwargs)
            self.assertIsNone(out.dp_graph_max_seq_len, kwargs)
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
        self.assertEqual(info._get_fallback_tensor(device="cpu")[17].item(), 0)
        info.graph_max_seq_len = 77
        info.finalize_local()
        self.assertEqual(info.global_graph_max_seq_len, 77)
        self.assertEqual(info.tp0_info_cpu[:, 17].tolist(), [77])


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
                    last_step_id=10 * rank + round_idx,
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
                        info.tp0_info_cpu[:, 13].tolist(),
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
                key = out_q.get(timeout=240)
                results[key[:3]] = key[3:]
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
                    same, tokens, pairs, graph, stop, drain, step_ids = results[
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
                    # Every rank's last step id, likewise.
                    self.assertEqual(step_ids, [10 * r + round_idx for r in range(sub)])


if __name__ == "__main__":
    unittest.main()
