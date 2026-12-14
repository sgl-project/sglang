import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class TestAcceptTailParity(CustomTestCase):
    def _run(self, simulated_num_correct_drafts, verify_lens):
        candidates, logits, prefix_lens = _greedy_inputs()
        draft_tokens = candidates[:, 1:].contiguous()

        graph_sync = _RecordingTpSync()
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=graph_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        epilogue._accept(
            candidates=candidates,
            logits=logits,
            draft_tokens=draft_tokens,
            seq_lens=prefix_lens,
            cutoff_verify_lens=verify_lens,
        )
        graph = epilogue.read_accept(BS)

        eager_sync = _RecordingTpSync()
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="test")
                )
            ),
            random_seed=0,
        )
        executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=eager_sync,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
        )
        eager = executor.accept_and_finalize(
            folded_accept=False,
            bs=BS,
            verify_ids_2d=candidates,
            target_logits=logits,
            draft_block=DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=None,
                greedy_mask=torch.ones(BS, dtype=torch.bool),
                temperatures=torch.ones(BS),
                greedy_draft=True,
            ),
            sampling_info=SamplingBatchInfo.greedy(BS, vocab_size=VOCAB, device="cpu"),
            draft_input=None,
            layout=None
            if verify_lens is None
            else SimpleNamespace(verify_lens=verify_lens),
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
        )

        got, want = msgspec.structs.asdict(graph), msgspec.structs.asdict(eager)
        for field, value in want.items():
            self.assertTrue(
                torch.equal(got[field].cpu().long(), value.cpu().long()), field
            )
        self.assertEqual(
            [site for site, _ in graph_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3,
        )
        self.assertEqual(
            [site for site, _ in eager_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GREEDY] * 3,
        )
        for (_, graph_values), (_, eager_values) in zip(
            graph_sync.calls, eager_sync.calls
        ):
            self.assertTrue(torch.equal(graph_values, eager_values))

    def test_graph_accept_matches_eager_greedy(self):
        # Row 1 has a 2-token budget, so its 2 correct drafts are capped to 1.
        ragged = torch.tensor([STRIDE, 2, 3], dtype=torch.int64)
        for simulated in (None, 1):
            for verify_lens in (None, ragged):
                with self.subTest(simulated=simulated, ragged=verify_lens is not None):
                    simulated_num_correct_drafts = (
                        None if simulated is None else torch.tensor([simulated])
                    )
                    self._run(simulated_num_correct_drafts, verify_lens)


class TestSimulatedBonusReusesAcceptProbs(CustomTestCase):
    """SGLANG_SIMULATE_ACC_LEN with truncating sampling: the simulated bonus is drawn
    from the rows the eager accept built; a served step never asks for them."""

    def _run(self, simulated, facts=SamplingFacts(need_top_p=True)):
        candidates, logits, prefix_lens = _greedy_inputs()
        draft_tokens = candidates[:, 1:].contiguous()
        hot = torch.randint(0, VOCAB, (BS, STRIDE))
        self.asked = asked = []

        def core(*, return_target_probs, **_):
            asked.append(return_target_probs)
            target_probs = None
            if return_target_probs:
                # One-hot rows: a draw from row r can only be hot[:, r].
                target_probs = torch.zeros(BS, STRIDE, VOCAB)
                target_probs.scatter_(-1, hot.unsqueeze(-1), 1.0)
            zeros = torch.zeros(BS, dtype=torch.int32)
            accept_index = torch.zeros(BS, STRIDE, dtype=torch.int64)
            predicts = torch.full((BS * STRIDE,), VOCAB - 1, dtype=torch.int32)
            return zeros, zeros, accept_index, predicts, target_probs

        executor = TargetVerifyExecutor(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_text_config=SimpleNamespace(model_type="test")
                    )
                ),
                random_seed=0,
            ),
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=_RecordingTpSync(),
            simulated_num_correct_drafts=simulated,
        )
        executor._simulated_bonus_seed = 0
        sampling_info = SimpleNamespace(temperatures=torch.ones(BS), facts=facts)
        with (
            patch.object(dspark_accept, "_accept_sampling_core", core),
            patch.object(
                dspark_verify,
                "build_speculative_verify_target_probs",
                side_effect=AssertionError("the simulated row was rebuilt"),
            ),
        ):
            accept = executor.accept_and_finalize(
                folded_accept=False,
                bs=BS,
                verify_ids_2d=candidates,
                target_logits=logits,
                draft_block=DraftBlockResult(
                    draft_tokens=draft_tokens,
                    corrected_logits=None,
                    greedy_mask=torch.zeros(BS, dtype=torch.bool),
                    temperatures=torch.ones(BS),
                    greedy_draft=True,
                ),
                sampling_info=sampling_info,
                draft_input=None,
                layout=None,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                simulate_bonus_sampling_info=(
                    None if simulated is None else sampling_info
                ),
            )
        return accept.bonus_tokens.long(), hot

    def test_simulated_bonus_is_drawn_from_the_accept_rows(self):
        bonus, hot = self._run(torch.tensor([2]))
        self.assertEqual(self.asked, [True])
        self.assertTrue(torch.equal(bonus, hot[:, 2]))

    def test_served_accept_does_not_ask_for_the_probs(self):
        bonus, _ = self._run(None)
        self.assertEqual(self.asked, [False])
        self.assertTrue(torch.equal(bonus, torch.full((BS,), VOCAB - 1)))

    def test_min_p_rebuilds_the_simulated_row(self):
        facts = SamplingFacts(need_top_p=True, need_min_p=True)
        with self.assertRaisesRegex(AssertionError, "rebuilt"):
            self._run(torch.tensor([2]), facts)
        self.assertEqual(self.asked, [False])


class TestNativeStaticCommit(CustomTestCase):
    def test_static_commit_is_immediate_gated_and_preserves_inkling_state(self):
        candidates, logits, prefix_lens = _greedy_inputs()
        for bs in (1, BS):
            for armed in (False, True):
                for folds_draft in (False, True):
                    with self.subTest(bs=bs, armed=armed, folds_draft=folds_draft):
                        full = SimpleNamespace(key="full", write=None)
                        runner = SimpleNamespace(
                            runner_ids=SimpleNamespace(space=lambda _: full)
                        )
                        injector = SimpleNamespace(
                            model_runner=runner,
                            draft_model_runner=runner,
                            swa_ring_size=32,
                            inject_target_hidden=Mock(),
                        )
                        draft = SimpleNamespace(
                            folds_static_verify_commit=folds_draft,
                            store_verify_commit=Mock(),
                        )
                        pool = SimpleNamespace(
                            set_swa_key_buffer_radix_fused_norm_rope=object()
                        )
                        epilogue = DsparkVerifyEpilogue(
                            max_bs=BS,
                            verify_num_draft_tokens=STRIDE,
                            device="cpu",
                            tp_sync=_RecordingTpSync(),
                            commit_ctx=CommitInjectCtx(
                                draft_model=draft,
                                block_pos_offsets=torch.arange(STRIDE),
                                resolve_pool=lambda: pool,
                                resolve_req_to_token=lambda: None,
                                kv_injector=injector,
                            ),
                        )
                        verify_lens = torch.tensor([STRIDE, 0, STRIDE])[:bs]
                        epilogue.begin_step(verify_lens, armed=armed)
                        batch = SimpleNamespace(
                            batch_size=bs,
                            input_ids=candidates[:bs].reshape(-1),
                            seq_lens=prefix_lens[:bs],
                            req_pool_indices=torch.tensor([2, 0, 7])[:bs],
                            out_cache_loc=torch.arange(bs * STRIDE),
                            positions=torch.arange(bs * STRIDE),
                        )
                        out = SimpleNamespace(
                            next_token_logits=logits[: bs * STRIDE],
                            hidden_states=torch.randn(bs * STRIDE, 4),
                        )
                        epilogue._static_epilogue(out, batch)
                        injector.inject_target_hidden.assert_called_once()
                        writes = injector.inject_target_hidden.call_args.kwargs
                        self.assertIs(writes["target_hidden"], out.hidden_states)
                        self.assertIs(writes["cache_loc"], batch.out_cache_loc)
                        self.assertIs(writes["positions"], batch.positions)
                        self.assertTrue(writes["state_slot"].is_contiguous())
                        expected = torch.tensor([1, 0, STRIDE])[:bs] * int(armed)
                        self.assertTrue(torch.equal(writes["commit_lens"], expected))
                        self.assertTrue(
                            torch.equal(
                                writes["state_slot"].view(bs, STRIDE)[:, 0],
                                batch.req_pool_indices,
                            )
                        )
                        self.assertEqual(
                            draft.store_verify_commit.call_count, int(folds_draft)
                        )
                        if folds_draft:
                            stored = draft.store_verify_commit.call_args.kwargs
                            self.assertIs(stored["verify_hidden"], out.hidden_states)
                            self.assertTrue(torch.equal(stored["valid"], expected > 0))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSimBonusSharedLength(CustomTestCase):
    def test_a_stride_0_view_of_the_shared_length_reads_like_a_full_tensor(self):
        """The simulated bonus takes the one shared length as expand(bs) of its [1]
        buffer (no copy in the graph); the partials equal those of a [bs] tensor."""
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
        )

        bs, rows = 8, 6
        shared = torch.tensor([2], dtype=torch.int64, device="cuda")
        args = dict(
            target_logits=torch.randn(bs * rows, 9000, device="cuda"),
            temperatures=torch.ones(bs, device="cuda"),
            seed=torch.tensor([77], dtype=torch.int32, device="cuda"),
            bs=bs,
            rows_per_request=rows,
        )
        view = simulated_bonus_partials_graph(correct_len=shared.expand(bs), **args)
        full = simulated_bonus_partials_graph(correct_len=shared.repeat(bs), **args)
        self.assertTrue(torch.equal(view[0], full[0]))
        self.assertTrue(torch.equal(view[1], full[1]))


if __name__ == "__main__":
    unittest.main()
