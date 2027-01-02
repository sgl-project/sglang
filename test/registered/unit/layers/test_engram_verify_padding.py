"""Target-verify tail padding tests for EngramHasher.forward."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from sglang.srt.layers.engram import EngramHasher
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _make_hasher(slots: int, pad_id: int = 0, device: str = "cpu") -> EngramHasher:
    h = nn.Module.__new__(EngramHasher)
    nn.Module.__init__(h)
    h.max_ngram_size, h.pad_id = 4, pad_id
    h.image_token_id = h._cpu_hash_params = None
    primes = [[[10007, 10009], [10037, 10039], [10061, 10067]]]
    offsets = [[0, 10007, 20016, 30053, 40092, 50153]]
    h.register_buffer("token_map", torch.arange(256, device=device), persistent=False)
    h.register_buffer("multipliers", torch.tensor([[3, 5, 7, 11]], device=device))
    h.register_buffer("primes", torch.tensor(primes, device=device))
    h.register_buffer("offsets", torch.tensor(offsets, device=device))
    h.init_history(slots, device=device)
    g = torch.Generator().manual_seed(17)
    hist = torch.randint(1, 256, (slots, 3), generator=g, dtype=torch.int32)
    h.history[:slots].copy_(hist.to(device))
    return h


def _batch(slots: torch.Tensor, pos: torch.Tensor, block: int) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=slots,
        ragged_verify_layout=None,
        spec_info=SimpleNamespace(draft_token_num=block),
        positions=pos,
        out_cache_loc=None,
    )


class TestEngramVerifyTailPadding(CustomTestCase):
    def _check(self, device: str, pad_id: int) -> None:
        bs, block, pad, n_real = 133, 6, 2, 133 * 6
        h = _make_hasher(bs, pad_id=pad_id, device=device)
        hist0 = h.history.clone()
        g = torch.Generator().manual_seed(42)
        slots = torch.randperm(bs, generator=g).to(device)
        ids = torch.randint(1, 256, (n_real,), generator=g).to(device)
        pos = torch.randint(0, 1024, (n_real,), generator=g).to(device)
        exact = h(ids, _batch(slots, pos, block))
        p_ids = torch.cat([ids, torch.tensor([19, 200], device=device)])
        p_pos = torch.cat([pos, torch.tensor([500, 999], device=device)])
        padded = h(p_ids, _batch(slots, p_pos, block))
        self.assertEqual(padded.shape, (n_real + pad, 1, 6))
        self.assertTrue(torch.equal(padded[:n_real], exact))
        z = torch.zeros((pad, 4), dtype=torch.int64, device=device)
        m = torch.ones((pad, 4), dtype=torch.bool, device=device)
        tail, _ = h.hash_windows(z, m)
        self.assertTrue(torch.equal(padded[n_real:], tail))
        if pad_id == 0:
            want = h.offsets.unsqueeze(0).expand(pad, -1, -1)
            self.assertTrue(torch.equal(padded[n_real:], want))
        self.assertTrue(torch.equal(h.history, hist0))

    def test_tail_padding_cpu_and_cuda(self) -> None:
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for pad_id in (0, 7):
                with self.subTest(device=device, pad_id=pad_id):
                    self._check(device, pad_id)

    def test_rejects_short_verify_batch(self) -> None:
        bs, block, n_short = 133, 6, 133 * 6 - 1
        h = _make_hasher(bs)
        with self.assertRaisesRegex(AssertionError, "at least one equal block"):
            h(
                torch.ones(n_short, dtype=torch.int64),
                _batch(torch.arange(bs), torch.arange(n_short), block),
            )


if __name__ == "__main__":
    unittest.main()
