"""The worker's selector accept with replayed graphs returns the eager accept's
bits and leaves the CUDA generator where the eager accept does, step after step,
with batches the graphs cannot serve interleaved."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_selector_accept_graph import SelectorAcceptGraphs
from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# A bare "cuda" device has no index; the graphs must still find the chain buffers.
DEVICE = torch.device("cuda")


def _batch(*, bs, block, vocab, selector_top_k, top_k, generator):
    gamma = block - 1

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=DEVICE)

    candidate_ids = torch.stack(
        [
            torch.randperm(vocab, generator=generator, device=DEVICE)[:selector_top_k]
            for _ in range(bs * gamma)
        ]
    ).view(bs, gamma, selector_top_k)
    q_rows = rand(bs, gamma, selector_top_k)
    q_rows = q_rows / q_rows.sum(-1, keepdim=True)
    # Drafts from the selector's candidates, so some are accepted.
    pick = torch.randint(
        selector_top_k, (bs, gamma, 1), generator=generator, device=DEVICE
    )
    candidates = torch.cat(
        [
            torch.randint(vocab, (bs, 1), generator=generator, device=DEVICE),
            candidate_ids.gather(-1, pick).squeeze(-1),
        ],
        dim=1,
    )
    logits = rand(bs * block, vocab) * 8
    # Put target mass on the drafts so acceptance runs past the first row.
    logits.view(bs, block, vocab)[:, :-1].scatter_add_(
        -1, candidates[:, 1:, None], torch.full((bs, gamma, 1), 6.0, device=DEVICE)
    )
    top_ks = torch.full((bs,), top_k or TOP_K_ALL, dtype=torch.int32, device=DEVICE)
    draft_input = DFlashDraftInputV2.create_idle_input(DEVICE)
    draft_input.max_top_k = top_k or TOP_K_ALL
    draft_input.uniform_top_k_value = top_k or TOP_K_ALL
    return dict(
        candidates=candidates,
        next_token_logits=logits,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        sampling_info=SamplingBatchInfo(
            vocab_size=vocab,
            device=DEVICE,
            temperatures=0.5 + rand(bs, 1),
            top_ks=top_ks,
            facts=SamplingFacts(need_top_k=top_k is not None),
        ),
        draft_input=draft_input,
        cutoff_verify_lens=None,
    )


def _worker(graphs, draft_probs):
    return SimpleNamespace(
        _selector_accept_graphs=graphs,
        _draft_probs_buf=draft_probs,
        _block_verification=False,
    )


def _run(worker, batches, seed):
    torch.cuda.manual_seed(seed)
    steps = []
    for batch in batches:
        outputs = DFlashWorkerV2._selector_sampling_accept(worker, **batch)
        # The correct-draft count is the chain-verify buffer, which the next step rewrites.
        steps.append(
            (tuple(t.clone() for t in outputs), torch.cuda.get_rng_state().clone())
        )
    return steps


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestDFlashSelectorAcceptGraph(CustomTestCase):
    def _check(self, *, block, vocab, selector_top_k, max_bs, top_k):
        logits = torch.zeros((max_bs * block, vocab), device=DEVICE)
        # Sized past max_bs first, as the pre-warm does, so an eager batch above
        # the graphs does not regrow the buffers the graphs hold.
        _get_or_create_chain_verify_buffers(
            bs=max_bs + 1, draft_token_num=block, device=logits.device
        )
        draft_probs = torch.zeros((max_bs, block - 1, vocab), device=DEVICE)
        graphs = SelectorAcceptGraphs(
            top_k=top_k,
            max_bs=max_bs,
            block_size=block,
            vocab_size=vocab,
            selector_top_k=selector_top_k,
            device=DEVICE,
            draft_probs=draft_probs,
            logits=logits,
            batched_small_copy=True,
            log_eager_reasons=False,
        )
        rng_before = torch.cuda.get_rng_state()
        graphs.capture()
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng_before))
        self.assertEqual(graphs.captured_batch_sizes, list(range(1, max_bs + 1)))

        generator = torch.Generator(device=DEVICE).manual_seed(0)
        sizes = [*range(1, max_bs + 1), max_bs + 1, max_bs, 1, max_bs + 1, 2]
        batches = [
            _batch(
                bs=bs,
                block=block,
                vocab=vocab,
                selector_top_k=selector_top_k,
                top_k=top_k,
                generator=generator,
            )
            for bs in sizes
        ]
        eager = _run(_worker(None, None), batches, seed=7)
        replay, did_replay = graphs.replay, []

        def counting_replay(**batch):
            outputs = replay(**batch)
            did_replay.append(outputs is not None)
            return outputs

        graphs.replay = counting_replay
        replayed = _run(_worker(graphs, draft_probs), batches, seed=7)
        # Covered batches must replay, or the parity below compares eager with eager.
        self.assertEqual(did_replay, [bs <= max_bs for bs in sizes])
        for step, (bs, (want, want_rng), (got, got_rng)) in enumerate(
            zip(sizes, eager, replayed)
        ):
            with self.subTest(top_k=top_k, step=step, bs=bs):
                for g, w in zip(got, want):
                    self.assertEqual(g.dtype, w.dtype)
                    self.assertTrue(torch.equal(g, w))
                self.assertTrue(torch.equal(got_rng, want_rng))
        self.assertFalse(draft_probs.any())

    def test_replay_matches_the_eager_accept_bitwise(self):
        for top_k in (None, 8):
            self._check(block=4, vocab=256, selector_top_k=4, max_bs=3, top_k=top_k)

    def test_replay_matches_the_eager_accept_bitwise_at_a_serving_shape(self):
        # Muse Spark DFlash2: block 8, selector top 16, a 202048-token vocabulary.
        for top_k in (None, 64):
            self._check(block=8, vocab=202048, selector_top_k=16, max_bs=8, top_k=top_k)


if __name__ == "__main__":
    unittest.main()
