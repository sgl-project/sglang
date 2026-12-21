"""Bitwise parity tests for launches removed from a DFlash step: the selector's
sampling accept gathers its bonus with one kernel on the device, and the
selector's walk writes the draft sampler's buffers itself."""

import contextlib
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_BLOCK = 8
_VOCAB = 4096


def _determined_step(device, num_correct, seed):
    """A selector draft with a one-hot q on each drawn token and a target that
    puts all its mass on one token a row: request r accepts num_correct[r]
    drafts and takes the target's token of its next row as the bonus."""
    bs = num_correct.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    candidates = torch.randint(0, _VOCAB, (bs, _BLOCK), generator=g, device=device)
    drafts = candidates[:, 1:]
    candidate_ids = torch.stack((drafts, (drafts + 1) % _VOCAB), dim=-1)
    q_rows = torch.zeros(candidate_ids.shape, device=device)
    q_rows[..., 0] = 1.0
    # Row j verifies draft j + 1; the last row only yields a bonus.
    verified = torch.cat((drafts, candidates[:, :1]), dim=1)
    rows = torch.arange(_BLOCK, device=device)[None, :]
    target_tokens = torch.where(
        rows < num_correct[:, None], verified, (verified + 7) % _VOCAB
    )
    target_logits = torch.zeros(bs * _BLOCK, _VOCAB, device=device)
    target_logits.scatter_(1, target_tokens.reshape(-1, 1), 100.0)
    bonus = target_tokens.gather(1, num_correct[:, None].long()).squeeze(1)
    return candidates, candidate_ids, q_rows, target_logits, bonus


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP GPU required")
class TestDFlashStepTailBitwise(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def _selector_accept(self, *, step, seed, torch_gather):
        """(the accept, launches of the Triton gather, launches of the torch one)
        of the worker's selector accept, as dispatched or held to the torch
        gather."""
        candidates, candidate_ids, q_rows, target_logits = step
        # What DFlashWorkerV2's selector accept reads.
        worker = types.SimpleNamespace(
            _draft_probs_buf=None, _block_verification=False, _split_accept_group=None
        )
        sampling_info = types.SimpleNamespace(
            temperatures=torch.ones(candidates.shape[0], 1, device=self.device),
            facts=SamplingFacts(),
        )
        dispatch = (
            mock.patch.object(
                worker_mod.AcceptSampling, "execute", dspark_accept.accept_sampling
            )
            if torch_gather
            else contextlib.nullcontext()
        )
        torch.manual_seed(seed)
        with (
            dispatch,
            mock.patch.object(
                dspark_accept,
                "gather_two_level_bonus_triton",
                wraps=dspark_accept.gather_two_level_bonus_triton,
            ) as triton_gather_fn,
            mock.patch.object(
                dspark_accept,
                "_gather_two_level_bonus_torch",
                wraps=dspark_accept._gather_two_level_bonus_torch,
            ) as torch_gather_fn,
        ):
            accept = worker_mod.DFlashWorkerV2._selector_sampling_accept(
                worker,
                candidates=candidates,
                next_token_logits=target_logits,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                sampling_info=sampling_info,
                draft_input=None,
            )
        # The lengths are a view of a buffer the next accept rewrites.
        accept = tuple(tensor.clone() for tensor in accept)
        return accept, triton_gather_fn.call_count, torch_gather_fn.call_count

    def test_selector_sampling_accept_gathers_the_bonus_bitwise(self):
        dev = self.device
        for bs in (1, 2, 7):
            # Every count of correct drafts, from none to all of them.
            for shift in range(_BLOCK if bs <= 2 else 1):
                num_correct = ((torch.arange(bs, device=dev) * 3 + shift) % _BLOCK).to(
                    torch.int32
                )
                *step, bonus = _determined_step(dev, num_correct, seed=bs + shift)
                msg = f"bs={bs} shift={shift}"
                got, triton_launches, torch_launches = self._selector_accept(
                    step=step, seed=shift, torch_gather=False
                )
                # Device tensors take the one-launch gather.
                self.assertEqual((triton_launches, torch_launches), (1, 0), msg)
                want, triton_launches, torch_launches = self._selector_accept(
                    step=step, seed=shift, torch_gather=True
                )
                self.assertEqual((triton_launches, torch_launches), (0, 1), msg)
                for got_tensor, want_tensor in zip(got, want):
                    self.assertEqual(got_tensor.dtype, want_tensor.dtype, msg)
                    self.assertTrue(torch.equal(got_tensor, want_tensor), msg)
                self.assertTrue(torch.equal(got[0], num_correct), msg)
                self.assertTrue(torch.equal(got[1], bonus), msg)

    def test_selector_walk_fills_the_sampler_buffers_bitwise(self):
        """The selector's walk leaves in the views it is handed the tokens and q
        it returns when it allocates them, and writes no row past the batch."""
        dev = self.device
        slots, top_k, max_bs = _BLOCK - 1, 4, 8
        # The walk on device tensors reads none of the selector's weights.
        selector = CandidateSelector(
            hidden_size=4, vocab_size=_VOCAB, state_rank=2, top_k=top_k
        )
        for bs in (1, 2, 7):
            g = torch.Generator(device=dev).manual_seed(bs)
            walk = dict(
                candidate_ids=torch.randint(
                    0, _VOCAB, (bs, slots, top_k), generator=g, device=dev
                ),
                scores=torch.randn((bs, slots, top_k, top_k), generator=g, device=dev),
                uniforms=torch.rand((bs, slots), generator=g, device=dev),
                temperatures=torch.rand((bs,), generator=g, device=dev) + 0.5,
                # Sampled and greedy rows in one batch.
                greedy_mask=torch.arange(bs, device=dev) % 2 == 1,
            )
            want_tokens, want_q = selector.sample_path(**walk)
            # The draft sampler's buffers, sized for max_bs requests.
            tokens_buf = torch.full((max_bs * slots,), -1, device=dev)
            q_buf = torch.full((max_bs, slots, top_k), -1.0, device=dev)
            selector.sample_path(
                **walk, out=(tokens_buf[: bs * slots].view(bs, slots), q_buf[:bs])
            )
            msg = f"bs={bs}"
            self.assertTrue(
                torch.equal(tokens_buf[: bs * slots], want_tokens.view(-1)), msg
            )
            self.assertTrue(torch.equal(q_buf[:bs], want_q), msg)
            self.assertTrue(torch.all(tokens_buf[bs * slots :] == -1).item(), msg)
            self.assertTrue(torch.all(q_buf[bs:] == -1.0).item(), msg)


if __name__ == "__main__":
    unittest.main()
