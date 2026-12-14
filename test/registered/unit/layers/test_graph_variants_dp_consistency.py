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
        # indexer in both, so ranks that must agree capture one verify graph.
        from sglang.srt.distributed.device_communicators import custom_all_reduce

        agree = patch.object(
            custom_all_reduce, "dsa_dp_ranks_replay_one_graph", return_value=True
        )
        with (
            agree,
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
            # Without the agreement the verify capture keeps both, as on main.
            with patch.object(
                custom_all_reduce, "dsa_dp_ranks_replay_one_graph", return_value=False
            ):
                self.assertIsInstance(
                    gv.create_attention_graph_variants(
                        hf_config, ForwardMode.TARGET_VERIFY
                    ),
                    gv.DsaGraphVariants,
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
            decode_bound_used=True,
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

    def test_copy_in_leaves_the_variant_to_each_rank(self):
        # Under copy-in no graph reads the bound: the batch carries None, so each
        # rank selects from its own lengths as without the sync.
        info = dataclasses.replace(self._info(1234), decode_bound_used=False)
        info.finalize_local()
        self.assertIsNone(info.global_decode_graph_max_seq_len)

    def test_local_bound(self):
        local = dp_attn._local_decode_graph_max_seq_len
        decode = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 2,
            seq_lens_cpu=torch.tensor([9, 4000]),
            reqs=[],
        )
        self.assertEqual(local(decode), 4000)
        # Without the host mirror every rank must take the variant serving any length.
        decode.seq_lens_cpu = None
        decode.reqs = [SimpleNamespace(seqlen=100), SimpleNamespace(seqlen=3990)]
        self.assertGreater(local(decode), 1 << 20)
        self.assertEqual(
            gv.DsaGraphVariants(index_topk=2048).select(
                _batch(ForwardMode.DECODE, local(decode))
            ),
            gv.DSA_SPARSE,
        )
        idle = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            batch_size=lambda: 0,
            seq_lens_cpu=None,
            reqs=[],
        )
        self.assertEqual(local(idle), 0)
        self.assertEqual(local(None), 0)
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=lambda: 2,
            seq_lens_cpu=torch.tensor([9]),
            reqs=[],
        )
        self.assertEqual(local(extend), 0)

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
        # A retired slot's all-reduce garbage is not a greedy vote.
        self.assertIs(self._gather_votes((1, -7, 1, 1), vote_used=True), False)
        # Without a reader there is no agreement: each draft runner reads its batch.
        self.assertIsNone(self._gather_votes((1, 0, 1, 1), vote_used=False))

    def test_draft_vote_used(self):
        used = dp_attn._draft_vote_used
        eagle = SpeculativeAlgorithm.EAGLE
        for rejection_sampling in (True, False):
            spec = SimpleNamespace(
                speculative_use_rejection_sampling=rejection_sampling
            )
            with patch.object(dp_attn, "get_spec", return_value=spec):
                self.assertIs(used(eagle, must_agree=True), rejection_sampling)
        with patch.object(
            dp_attn, "get_spec", side_effect=AssertionError("spec read without spec")
        ):
            self.assertFalse(used(SpeculativeAlgorithm.NONE, must_agree=True))
            # Under copy-in each rank keeps its own draft variant.
            self.assertFalse(used(eagle, must_agree=False))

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
        info = dataclasses.replace(self._info(1234), draft_vote_used=True)
        info.finalize_local()
        batch = SimpleNamespace()
        dp_attn._update_gather_batch(batch, info, require_mlp_tp_gather=True)
        self.assertEqual(batch.dp_decode_graph_max_seq_len, 1234)
        self.assertIs(batch.dp_draft_all_greedy, True)
        # Without a draft graph reading the vote, each draft runner reads its batch.
        unused = self._info(1234)
        unused.finalize_local()
        dp_attn._update_gather_batch(batch, unused, require_mlp_tp_gather=True)
        self.assertIsNone(batch.dp_draft_all_greedy)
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
    """HIP custom collectives bind graph inputs directly only while every DSA DP rank
    replays the same graph (with the scheduler's all-gather and the opt switch on).
    Otherwise ranks can replay different graphs and directly bound peer pointers
    read stale data, so they copy in and the ranks stop agreeing on variants."""

    def _policy(
        self,
        *,
        skip_all_gather=False,
        is_hip=True,
        direct_register=True,
        backend="dsa",
        attn_dp=True,
        lora=False,
    ):
        from sglang.srt.distributed.device_communicators import custom_all_reduce

        with (
            patch.object(custom_all_reduce, "_is_hip", is_hip),
            patch.object(
                custom_all_reduce.envs.SGLANG_OPT_DSA_DP_DIRECT_REGISTER,
                "get",
                return_value=direct_register,
            ),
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
                return_value=(backend, backend),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=attn_dp),
            ),
            patch(
                "sglang.srt.runtime_context.get_lora",
                return_value=SimpleNamespace(enable_lora=lora),
            ),
        ):
            return custom_all_reduce._enable_register_for_capturing()

    def test_dsa_dp_registers_directly_with_the_gathered_bound(self):
        self.assertTrue(self._policy(skip_all_gather=False))

    def test_dsa_dp_copies_in_without_the_gathered_bound(self):
        self.assertFalse(self._policy(skip_all_gather=True))

    def test_dsa_dp_on_cuda_keeps_copy_in(self):
        self.assertFalse(self._policy(skip_all_gather=False, is_hip=False))

    def test_opt_out_keeps_copy_in(self):
        self.assertFalse(self._policy(skip_all_gather=False, direct_register=False))

    def test_lora_keeps_copy_in(self):
        # LoRA dual graphs are selected per rank.
        self.assertFalse(self._policy(lora=True))


class TestDsaDpGraphAgreement(CustomTestCase):
    """Ranks agree on graph variants exactly when the TP group's built communicator
    registers graph inputs by pointer on a HIP DSA DP-attention run; everywhere else
    each rank keeps selecting its own variant, as on main."""

    def _agree(self, comm, *, is_hip=True, backend="dsa", attn_dp=True):
        from sglang.srt.distributed.device_communicators import custom_all_reduce

        parallel = SimpleNamespace(
            attn_dp_enabled=attn_dp, tp_group=SimpleNamespace(ca_comm=comm)
        )
        with (
            patch.object(custom_all_reduce, "_is_hip", is_hip),
            patch(
                "sglang.srt.runtime_context.get_context",
                return_value=SimpleNamespace(
                    is_config_namespace_published=lambda name: True
                ),
            ),
            patch(
                "sglang.srt.runtime_context.attention_backends",
                return_value=(backend, backend),
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        ):
            return custom_all_reduce.dsa_dp_ranks_replay_one_graph()

    @staticmethod
    def _comm(*, registers=True, disabled=False):
        return SimpleNamespace(
            disabled=disabled, enable_register_for_capturing=registers
        )

    def test_agree_under_direct_registration(self):
        self.assertTrue(self._agree(self._comm()))

    def test_each_rank_selects_alone_otherwise(self):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        self.assertFalse(self._agree(self._comm(registers=False)))
        self.assertFalse(self._agree(self._comm(disabled=True)))
        self.assertFalse(self._agree(None))
        self.assertFalse(self._agree(MagicMock(spec=CustomAllReduceV2)))
        self.assertFalse(self._agree(self._comm(), is_hip=False))
        self.assertFalse(self._agree(self._comm(), backend="aiter"))
        self.assertFalse(self._agree(self._comm(), attn_dp=False))

if __name__ == "__main__":
    unittest.main()
