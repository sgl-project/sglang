"""A replayed DFLASH selector accept graph returns the eager accept's bits and
advances the CUDA generator as far, for every captured batch size."""

import unittest

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_selector_accept_graph import (
    SelectorAcceptGraphs,
    selector_sampling_accept,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

DEVICE = torch.device("cuda")
BLOCK, VOCAB, SELECTOR_TOP_K, MAX_BS = 4, 256, 4, 3


def _batch(bs, top_k, generator):
    gamma = BLOCK - 1

    def rand(*shape):
        return torch.rand(*shape, generator=generator, device=DEVICE)

    candidate_ids = torch.stack(
        [
            torch.randperm(VOCAB, generator=generator, device=DEVICE)[:SELECTOR_TOP_K]
            for _ in range(bs * gamma)
        ]
    ).view(bs, gamma, SELECTOR_TOP_K)
    q_rows = rand(bs, gamma, SELECTOR_TOP_K)
    q_rows = q_rows / q_rows.sum(-1, keepdim=True)
    # Drafts from the selector's candidates, so some are accepted.
    pick = torch.randint(
        SELECTOR_TOP_K, (bs, gamma, 1), generator=generator, device=DEVICE
    )
    candidates = torch.cat(
        [
            torch.randint(VOCAB, (bs, 1), generator=generator, device=DEVICE),
            candidate_ids.gather(-1, pick).squeeze(-1),
        ],
        dim=1,
    )
    logits = rand(bs * BLOCK, VOCAB) * 8
    # Put target mass on the drafts so acceptance runs past the first row.
    logits.view(bs, BLOCK, VOCAB)[:, :-1].scatter_add_(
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
            vocab_size=VOCAB,
            device=DEVICE,
            temperatures=0.5 + rand(bs, 1),
            top_ks=top_ks,
            facts=SamplingFacts(need_top_k=top_k is not None),
        ),
        draft_input=draft_input,
        cutoff_verify_lens=None,
    )


def _eager(batch):
    bs = batch["candidates"].shape[0]
    outputs = selector_sampling_accept(
        draft_probs=torch.zeros((bs, BLOCK - 1, VOCAB), device=DEVICE),
        block_verification=False,
        **batch,
    )
    # The accept length is the chain-verify buffer, which the replay rewrites.
    return tuple(t.clone() for t in outputs)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestDFlashSelectorAcceptGraph(CustomTestCase):
    def test_replay_matches_the_eager_accept_bitwise(self):
        for top_k in (None, 8):
            draft_probs = torch.zeros((MAX_BS, BLOCK - 1, VOCAB), device=DEVICE)
            graphs = SelectorAcceptGraphs(
                top_k=top_k,
                max_bs=MAX_BS,
                block_size=BLOCK,
                vocab_size=VOCAB,
                selector_top_k=SELECTOR_TOP_K,
                device=DEVICE,
                draft_probs=draft_probs,
                logits=torch.zeros((MAX_BS * BLOCK, VOCAB), device=DEVICE),
                batched_small_copy=True,
                log_eager_reasons=False,
            )
            graphs.capture()
            self.assertEqual(graphs.captured_batch_sizes, list(range(1, MAX_BS + 1)))
            generator = torch.Generator(device=DEVICE).manual_seed(0)
            for bs in range(1, MAX_BS + 1):
                for seed in range(4):
                    with self.subTest(top_k=top_k, bs=bs, seed=seed):
                        batch = _batch(bs, top_k, generator)
                        torch.cuda.manual_seed(seed)
                        expected = _eager(batch)
                        expected_rng = torch.cuda.get_rng_state()
                        torch.cuda.manual_seed(seed)
                        replayed = graphs.replay(**batch)
                        self.assertIsNotNone(replayed)
                        for got, want in zip(replayed, expected):
                            self.assertEqual(got.dtype, want.dtype)
                            self.assertTrue(torch.equal(got, want))
                        self.assertTrue(
                            torch.equal(torch.cuda.get_rng_state(), expected_rng)
                        )
                        self.assertFalse(draft_probs.any())


if __name__ == "__main__":
    unittest.main()
