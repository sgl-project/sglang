"""DFLASH under confidence-scheduled verify on the device: sampling acceptance
stops at the planned verify length, and the lagged confidence relay resolves
the same copy on every rank."""

import types
import unittest

import torch

from sglang.srt.managers import overlap_utils
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

DEVICE = torch.device(get_device())


def _hold_stream_busy(stream) -> None:
    device_module = torch.get_device_module(DEVICE)
    with device_module.stream(stream):
        if DEVICE.type == "cuda":
            torch.cuda._sleep(100_000_000)
        else:
            x = torch.randn(4096, 4096, device=DEVICE)
            for _ in range(20):
                x = x @ x


def _selector_accept(candidates, target_tokens, cutoff_verify_lens):
    """Selector sampling acceptance with a one-hot draft q on each drawn token
    and a target that puts all of its mass on target_tokens, so every
    acceptance and bonus is determined."""
    bs, block = candidates.shape
    vocab = 32
    other = (candidates[:, 1:] + 1) % vocab
    candidate_ids = torch.stack((candidates[:, 1:], other), dim=-1)
    q_rows = torch.zeros(candidate_ids.shape, device=DEVICE)
    q_rows[..., 0] = 1.0
    target_logits = torch.zeros(bs * block, vocab, device=DEVICE)
    target_logits.scatter_(1, target_tokens.reshape(-1, 1), 100.0)

    worker = types.SimpleNamespace(
        _selector_sample=(candidate_ids, q_rows),
        _draft_probs_buf=None,
        _block_verification=False,
        _tp_sync=types.SimpleNamespace(sync=lambda site, tensor: tensor),
        _use_triton_accept_bonus=False,
        _split_accept_group=None,
        block_size=block,
    )
    worker._selector_sampling_accept = types.MethodType(
        worker_mod.DFlashWorkerV2._selector_sampling_accept, worker
    )
    return worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=candidates,
        next_token_logits=target_logits,
        sampling_info=types.SimpleNamespace(
            temperatures=torch.ones(bs, 1, device=DEVICE),
            facts=SamplingFacts(),
        ),
        draft_input=None,
        prefix_lens=torch.zeros(bs, dtype=torch.int64, device=DEVICE),
        bs=bs,
        cutoff_verify_lens=cutoff_verify_lens,
    )


class TestDFlashRaggedVerify(CustomTestCase):
    def test_selector_sampling_accept_stops_at_planned_verify_len(self):
        # Rows 0 and 2 draft the target's tokens; row 1 misses its second draft.
        candidates = torch.tensor(
            [[9, 1, 2, 3, 4], [9, 5, 6, 7, 8], [9, 10, 11, 12, 13]], device=DEVICE
        )
        target_tokens = torch.tensor(
            [[1, 2, 3, 4, 20], [5, 21, 7, 8, 22], [10, 11, 12, 13, 23]],
            device=DEVICE,
        )

        full = _selector_accept(candidates, target_tokens, None)
        self.assertEqual(full.num_correct_drafts.tolist(), [4, 1, 4])
        self.assertEqual(full.bonus_tokens.tolist(), [20, 21, 23])

        accept = _selector_accept(
            candidates,
            target_tokens,
            torch.tensor([3, 5, 1], dtype=torch.int32, device=DEVICE),
        )
        # Each request accepts at most verify_len - 1 drafts and takes its bonus
        # from its last verified row; the cutoff trims the rest.
        self.assertEqual(accept.num_correct_drafts.tolist(), [2, 1, 0])
        self.assertEqual(accept.bonus_tokens.tolist(), [3, 21, 10])
        self.assertEqual(accept.cap_trim_lens.tolist(), [2, 0, 4])
        self.assertEqual(accept.accept_lens.tolist(), [3, 2, 1])
        self.assertEqual(accept.tokens[0, :3].tolist(), [1, 2, 3])

    def test_relay_resolves_the_lagged_copy_while_it_is_in_flight(self):
        lag = overlap_utils.CONFIDENCE_RELAY_RING_LAG
        relay = overlap_utils.ConfidenceRelay(
            device=DEVICE,
            req_pool_size=4,
            pool=types.SimpleNamespace(
                req_generation=torch.zeros(4, dtype=torch.int64)
            ),
        )
        device_module = torch.get_device_module(DEVICE)
        side = device_module.Stream()
        indices = torch.tensor([1, 2], device=DEVICE)
        ready = None
        for step in range(lag):
            relay.scatter(indices, torch.full((2, 3), step + 1.0, device=DEVICE))
            ready = device_module.Event()
            ready.record()
            # Hold the ring copy in flight behind a busy side stream.
            _hold_stream_busy(side)
            relay.issue_ring_copy(stream=side, publish_ready=ready)

        batch = types.SimpleNamespace(
            spec_info=types.SimpleNamespace(future_indices=torch.tensor([0])),
            req_pool_indices_cpu=torch.tensor([1, 2]),
        )
        # The copy of the first step is still queued: resolving waits for it
        # rather than returning nothing, and the next scatter did not overwrite
        # the buffer it reads.
        resolved = relay.resolve(batch, stream=side, publish_ready=ready)
        self.assertIsNotNone(resolved)
        torch.testing.assert_close(resolved.confidence, torch.full((2, 3), 1.0))
        device_module.synchronize()


if __name__ == "__main__":
    unittest.main()
