"""Decode graph variants under DP attention: every rank replays the variant of the
step's agreed longest sequence (the MLP-sync bound), never reading device lengths,
and a DSA target-verify capture holds a single graph."""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer
from sglang.srt.layers.attention import graph_variants as gv
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _NoDeviceRead:
    """Stands in for device lengths: select() must not touch them."""

    def __getattr__(self, name):
        raise AssertionError(f"select() read a device length tensor ({name})")


def _batch(mode, bound, seq_lens_cpu=None):
    return SimpleNamespace(
        forward_mode=mode,
        dp_decode_graph_max_seq_len=bound,
        seq_lens_cpu=_NoDeviceRead() if seq_lens_cpu is None else seq_lens_cpu,
        seq_lens=_NoDeviceRead(),
        spec_info=None,
    )


class TestDsaGraphVariantsUnderDP(CustomTestCase):
    def setUp(self):
        self.variants = gv.DsaGraphVariants(index_topk=2048)

    def test_ranks_with_different_lengths_pick_one_variant(self):
        for local in (torch.tensor([7]), torch.tensor([9000])):
            self.assertEqual(
                self.variants.select(_batch(ForwardMode.DECODE, 2048, local)),
                gv.DSA_DENSE,
            )
            self.assertEqual(
                self.variants.select(_batch(ForwardMode.DECODE, 2049, local)),
                gv.DSA_SPARSE,
            )

    def test_idle_rank_follows_the_bound(self):
        # Without the bound an idle rank always replays sparse, unlike a busy
        # short-context peer that replays dense.
        self.assertEqual(
            self.variants.select(_batch(ForwardMode.IDLE, 100)), gv.DSA_DENSE
        )
        self.assertEqual(
            self.variants.select(_batch(ForwardMode.IDLE, 0)), gv.DSA_DENSE
        )

    def test_without_sync_keeps_the_local_rule(self):
        self.assertEqual(
            self.variants.select(
                _batch(ForwardMode.DECODE, None, torch.tensor([5, 2055]))
            ),
            gv.DSA_SPARSE,
        )
        self.assertEqual(
            self.variants.select(
                _batch(ForwardMode.DECODE, None, torch.tensor([5, 9]))
            ),
            gv.DSA_DENSE,
        )

    def test_target_verify_capture_holds_one_graph(self):
        # Dense only skips the decode/idle indexer logits; verify runs the full
        # indexer in both, so a pair would only double the captures.
        with (
            patch("sglang.srt.utils.is_hip", return_value=True),
            patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
            patch(
                "sglang.srt.configs.model_config.get_dsa_index_kpool", return_value=1
            ),
            patch(
                "sglang.srt.configs.model_config.get_dsa_index_topk", return_value=2048
            ),
        ):
            hf_config = SimpleNamespace()
            self.assertIsNone(
                gv.create_attention_graph_variants(hf_config, ForwardMode.TARGET_VERIFY)
            )
            self.assertIsInstance(
                gv.create_attention_graph_variants(hf_config, ForwardMode.DECODE),
                gv.DsaGraphVariants,
            )
            self.assertIsInstance(
                gv.create_attention_graph_variants(hf_config), gv.DsaGraphVariants
            )


class TestDraftSamplingVariantUnderDP(CustomTestCase):
    """Under rejection sampling the draft graphs come in a greedy and a sampling
    variant; under attention DP every rank replays the one the MLP sync agreed on,
    so a greedy or idle rank next to a sampling peer takes the sampling graph."""

    def _variant(self, *, dp_all_greedy, local_all_greedy):
        from sglang.srt.speculative import eagle_draft_cuda_graph_runner as runner

        sampling_info = (
            None
            if local_all_greedy is None
            else SimpleNamespace(facts=SimpleNamespace(all_greedy=local_all_greedy))
        )
        batch = SimpleNamespace(
            dp_draft_all_greedy=dp_all_greedy, sampling_info=sampling_info
        )
        spec = SimpleNamespace(speculative_use_rejection_sampling=True)
        with patch.object(runner, "get_spec", return_value=spec):
            return runner.EAGLEDraftCudaGraphRunner._sampling_variant(None, batch)

    def test_greedy_and_idle_ranks_follow_a_sampling_peer(self):
        self.assertIsNone(self._variant(dp_all_greedy=False, local_all_greedy=True))
        self.assertIsNone(self._variant(dp_all_greedy=False, local_all_greedy=None))

    def test_idle_rank_follows_all_greedy_peers(self):
        self.assertEqual(
            self._variant(dp_all_greedy=True, local_all_greedy=None), "greedy"
        )

    def test_without_the_sync_the_local_batch_decides(self):
        self.assertEqual(
            self._variant(dp_all_greedy=None, local_all_greedy=True), "greedy"
        )
        self.assertIsNone(self._variant(dp_all_greedy=None, local_all_greedy=None))


class TestMLPSyncDecodeBound(CustomTestCase):
    def _info(self, bound):
        return dp_attn.MLPSyncBatchInfo(
            num_dp_ranks=1,
            tp_size=1,
            cp_size=1,
            num_tokens=3,
            num_tokens_for_logprob=3,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=False,
            local_forward_mode=ForwardMode.DECODE.value,
            decode_graph_max_seq_len=bound,
        )

    def test_sync_row_carries_the_bound(self):
        info = self._info(1234)
        local, fallback = (
            info._get_local_tensor("cpu"),
            info._get_fallback_tensor("cpu"),
        )
        self.assertEqual(local.numel(), fallback.numel())
        # Column 15, the index all_gather reads; departure_pending stays last.
        self.assertEqual(int(local[15]), 1234)
        self.assertEqual(int(fallback[15]), 0)
        info.finalize_local()
        self.assertEqual(info.global_decode_graph_max_seq_len, 1234)

    def test_gathered_bound_is_the_maximum_over_ranks(self):
        bounds = (10, 3000, 0, 512)
        info = dataclasses.replace(self._info(bounds[0]), num_dp_ranks=len(bounds))
        rows = torch.cat([self._info(b)._get_local_tensor("cpu") for b in bounds])

        def exchange(flat, local, group):
            flat.copy_(rows)

        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(
                active_ranks_cpu=torch.ones(len(bounds), dtype=torch.int32)
            )
        )
        with (
            patch.object(dp_attn, "exchange_sync_rows", side_effect=exchange),
            patch.object(dp_attn, "get_parallel", return_value=parallel),
        ):
            info.all_gather(device="cpu", group=None)
        self.assertEqual(info.global_decode_graph_max_seq_len, 3000)

    def test_local_bound(self):
        local = dp_attn._local_decode_graph_max_seq_len
        none, eagle = SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.EAGLE
        decode = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 2,
            seq_lens_cpu=torch.tensor([9, 4000]),
            reqs=[],
        )
        self.assertEqual(local(decode, eagle), 4000)
        # Without the host mirror: committed lengths plus two steps' width.
        decode.seq_lens_cpu = None
        decode.reqs = [SimpleNamespace(seqlen=100), SimpleNamespace(seqlen=3990)]
        with patch.object(dp_attn, "max_speculative_num_draft_tokens", return_value=4):
            self.assertEqual(local(decode, eagle), 3998)
        with patch.object(
            dp_attn, "max_speculative_num_draft_tokens", return_value=None
        ):
            self.assertEqual(local(decode, eagle), 3992)
        # Plain decode advances one token a step and never reads the spec config.
        with patch.object(
            dp_attn,
            "max_speculative_num_draft_tokens",
            side_effect=AssertionError("spec config read without speculation"),
        ):
            self.assertEqual(local(decode, none), 3992)
        idle = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            batch_size=lambda: 0,
            seq_lens_cpu=None,
            reqs=[],
        )
        self.assertEqual(local(idle, eagle), 0)
        self.assertEqual(local(None, eagle), 0)
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=lambda: 2,
            seq_lens_cpu=torch.tensor([9]),
            reqs=[],
        )
        self.assertEqual(local(extend, eagle), 0)

    def _gather_votes(self, votes, *, vote_used):
        infos = [
            dataclasses.replace(
                self._info(0), draft_all_greedy=v, draft_vote_used=vote_used
            )
            for v in votes
        ]
        rows = torch.cat([i._get_local_tensor("cpu") for i in infos])
        info = dataclasses.replace(infos[0], num_dp_ranks=len(votes))

        def exchange(flat, local, group):
            flat.copy_(rows)

        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(
                active_ranks_cpu=torch.ones(len(votes), dtype=torch.int32)
            )
        )
        with (
            patch.object(dp_attn, "exchange_sync_rows", side_effect=exchange),
            patch.object(dp_attn, "get_parallel", return_value=parallel),
        ):
            info.all_gather(device="cpu", group=None)
        return info.global_draft_all_greedy

    def test_gathered_draft_all_greedy_is_the_minimum_over_ranks(self):
        self.assertIs(self._gather_votes((1, 0, 1, 1), vote_used=True), False)
        self.assertIs(self._gather_votes((1, 1, 1, 1), vote_used=True), True)
        # Without a reader the agreement is True without reducing the column.
        self.assertIs(self._gather_votes((1, 0, 1, 1), vote_used=False), True)

    def test_draft_vote_used(self):
        used = dp_attn._draft_vote_used
        eagle = SpeculativeAlgorithm.EAGLE
        for rejection_sampling in (True, False):
            spec = SimpleNamespace(
                speculative_use_rejection_sampling=rejection_sampling
            )
            with patch.object(dp_attn, "get_spec", return_value=spec):
                self.assertIs(used(eagle), rejection_sampling)
        with patch.object(
            dp_attn, "get_spec", side_effect=AssertionError("spec read without spec")
        ):
            self.assertFalse(used(SpeculativeAlgorithm.NONE))

    def test_local_draft_all_greedy(self):
        local = dp_attn._local_draft_all_greedy

        def batch(*top_ks):
            # Stale launch facts must not matter: the vote reads the requests.
            return SimpleNamespace(
                reqs=[
                    SimpleNamespace(sampling_params=SimpleNamespace(top_k=k))
                    for k in top_ks
                ],
                sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            )

        self.assertEqual(local(batch(1, 1), vote_used=True), 1)
        self.assertEqual(local(batch(1, 1 << 30), vote_used=True), 0)
        # A rank without requests does not vote.
        self.assertEqual(local(batch(), vote_used=True), 1)
        self.assertEqual(local(None, vote_used=True), 1)
        # No draft graph reads the vote: no scan (these requests carry no params).
        unscannable = SimpleNamespace(reqs=[SimpleNamespace()])
        self.assertEqual(local(unscannable, vote_used=False), 1)

    def test_update_gather_batch_puts_the_bound_on_the_batch(self):
        info = self._info(1234)
        info.finalize_local()
        batch = SimpleNamespace()
        dp_attn._update_gather_batch(batch, info, require_mlp_tp_gather=True)
        self.assertEqual(batch.dp_decode_graph_max_seq_len, 1234)
        self.assertIs(batch.dp_draft_all_greedy, True)
        dp_attn._update_gather_batch(
            batch, info, require_mlp_tp_gather=True, skip_global_metadata=True
        )
        self.assertIsNone(batch.dp_decode_graph_max_seq_len)
        self.assertIsNone(batch.dp_draft_all_greedy)


class TestBoundReachesTheRunner(CustomTestCase):
    """The bound rides the ScheduleBatch, its copy (what overlap scheduling hands to
    the result queue), the ForwardBatch built from it, and each TBO child."""

    def test_schedule_batch_copy_keeps_the_bound(self):
        batch = ScheduleBatch(
            reqs=[],
            req_to_token_pool=SimpleNamespace(),
            token_to_kv_pool_allocator=SimpleNamespace(state_slots=SimpleNamespace()),
            model_config=SimpleNamespace(is_encoder_decoder=False),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            req_pool_indices=torch.zeros(0, dtype=torch.int64),
            req_pool_indices_cpu=torch.zeros(0, dtype=torch.int64),
            dp_decode_graph_max_seq_len=3000,
            dp_draft_all_greedy=False,
        )
        self.assertEqual(batch.copy().dp_decode_graph_max_seq_len, 3000)
        self.assertIs(batch.copy().dp_draft_all_greedy, False)

    def test_forward_batch_takes_the_bound(self):
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
        )
        seq_lens = torch.tensor([9, 3000])
        batch = ScheduleBatch(
            reqs=[],
            device="cpu",
            model_config=SimpleNamespace(is_encoder_decoder=False, is_matryoshka=False),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.zeros(2, dtype=torch.int64),
            req_pool_indices=torch.arange(2),
            req_pool_indices_cpu=torch.arange(2),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_sum=int(seq_lens.sum()),
            orig_seq_lens=seq_lens,
            out_cache_loc=torch.arange(2),
            dp_decode_graph_max_seq_len=3000,
            dp_draft_all_greedy=False,
        )
        # Decode positions come from a fused op whose JIT path wants GPU tensors.
        with (
            get_context().override_server_args(device="cpu"),
            patch.object(
                forward_batch_info,
                "clamp_position",
                lambda seq_lens: torch.clamp(seq_lens - 1, min=0),
            ),
        ):
            forward = ForwardBatch.init_new(
                batch,
                runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
            )
        self.assertEqual(forward.dp_decode_graph_max_seq_len, 3000)
        self.assertIs(forward.dp_draft_all_greedy, False)

    def test_tbo_children_keep_the_bound(self):
        parent = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            input_ids=torch.zeros(4, dtype=torch.long),
            positions=torch.zeros(4, dtype=torch.long),
            out_cache_loc=torch.zeros(4, dtype=torch.long),
            req_pool_indices=torch.zeros(4, dtype=torch.long),
            seq_lens=torch.full((4,), 3000, dtype=torch.int32),
            seq_lens_cpu=torch.full((4,), 3000, dtype=torch.int32),
            seq_lens_sum=12000,
            spec_info=None,
            dp_decode_graph_max_seq_len=3000,
            dp_draft_all_greedy=False,
        )
        with (
            get_context().override_server_args(
                attention_backend="fa3", moe_dense_tp_size=None
            ),
            get_parallel().override(attn_tp_size=1),
        ):
            for lo, hi in ((0, 2), (2, 4)):
                child = TboForwardBatchPreparer.filter_batch(
                    parent,
                    start_token_index=lo,
                    end_token_index=hi,
                    start_seq_index=lo,
                    end_seq_index=hi,
                    out_num_token_non_padded=torch.tensor(hi - lo),
                )
                self.assertEqual(child.dp_decode_graph_max_seq_len, 3000)
                self.assertIs(child.dp_draft_all_greedy, False)


class TestDsaDirectRegistrationPolicy(CustomTestCase):
    """Custom AR binds graph inputs directly only while every DSA DP rank replays the
    same graph (HIP, with the scheduler's all-gather). Without the agreed bound, or on
    CUDA where kernel-plugin variants select per rank, ranks can replay different
    graphs and directly bound peer pointers read stale data."""

    def _policy(self, *, skip_all_gather, is_hip=True):
        from sglang.srt.distributed.device_communicators import custom_all_reduce

        with (
            patch.object(custom_all_reduce, "_is_hip", is_hip),
            patch.object(
                custom_all_reduce.envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH,
                "get",
                return_value=False,
            ),
            patch.object(
                custom_all_reduce.envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER,
                "get",
                return_value=skip_all_gather,
            ),
            patch(
                "sglang.srt.runtime_context.get_context",
                return_value=SimpleNamespace(
                    is_config_namespace_published=lambda name: True
                ),
            ),
            patch(
                "sglang.srt.runtime_context.attention_backends",
                return_value=("dsa", "dsa"),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=True),
            ),
        ):
            return custom_all_reduce._enable_register_for_capturing()

    def test_dsa_dp_registers_directly_with_the_gathered_bound(self):
        self.assertTrue(self._policy(skip_all_gather=False))

    def test_dsa_dp_copies_in_without_the_gathered_bound(self):
        self.assertFalse(self._policy(skip_all_gather=True))

    def test_dsa_dp_on_cuda_keeps_copy_in(self):
        self.assertFalse(self._policy(skip_all_gather=False, is_hip=False))


if __name__ == "__main__":
    unittest.main()
