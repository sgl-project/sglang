import unittest

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.models.deepseek_v4 import (
    _finalize_dspark_aux,
    _scatter_tail_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _tail(**overrides):
    fields = dict(
        token_indices=torch.tensor([1, 3]),
        positions=torch.tensor([1, 3]),
        extend_seq_lens=torch.tensor([4]),
        extend_seq_lens_cpu=[4],
        swa_out_cache_loc=torch.tensor([1, 3]),
    )
    fields.update(overrides)
    return LateLayerTail(**fields)


class TestScatterTailRows(unittest.TestCase):
    def test_zero_fills_rows_outside_the_tail(self):
        out = _scatter_tail_rows(
            _tail(), torch.tensor([[10.0], [20.0]]), num_tokens=4, zero=True
        )
        self.assertEqual(tuple(out.shape), (4, 1))
        self.assertEqual(out[1, 0].item(), 10.0)
        self.assertEqual(out[3, 0].item(), 20.0)
        self.assertEqual(out[[0, 2]].abs().sum().item(), 0.0)

    def test_zero_fills_rows_before_a_contiguous_tail(self):
        out = _scatter_tail_rows(
            _tail(contiguous_start=2), torch.tensor([[10.0], [20.0]]), 4, zero=True
        )
        self.assertEqual(out[:2].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(out[2:], torch.tensor([[10.0], [20.0]])))


class TestFinalizeDsparkAux(unittest.TestCase):
    def _packer(self):
        packer = AuxHiddenStatePacker(2)
        packer.append(torch.tensor([[10.0], [20.0]]))
        packer.append(torch.tensor([[11.0], [21.0]]))
        return packer

    def test_packed_payload_is_scattered_with_the_tail_rows(self):
        out = _finalize_dspark_aux(self._packer(), _tail(), 4, cuda_cp_tail=True)
        self.assertEqual(tuple(out.shape), (4, 2))
        self.assertTrue(torch.equal(out[1], torch.tensor([10.0, 11.0])))
        self.assertTrue(torch.equal(out[3], torch.tensor([20.0, 21.0])))
        self.assertEqual(out[[0, 2]].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
