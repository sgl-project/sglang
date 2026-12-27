"""Tests for DeepseekSparseAttnBackend.verify_mask unread QLEN_ONLY chain path."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _unread_mask(
    *,
    is_draft_worker: bool = False,
    skip_prefill: bool = False,
    topk: int = 1,
    num_draft_tokens: int | None = 4,
    max_kv_len: int = 1048576,
):
    backend = SimpleNamespace(
        _is_draft_worker=is_draft_worker,
        _skip_prefill=skip_prefill,
        topk=topk,
        speculative_num_draft_tokens=num_draft_tokens,
        max_kv_len=max_kv_len,
        device="cpu",
    )
    return DeepseekSparseAttnBackend._unread_verify_mask(backend, 8)


class TestDsaVerifyMask(unittest.TestCase):
    def test_unread_qlen_only_mask_for_topk1_target(self):
        vm = _unread_mask(topk=1, num_draft_tokens=4, max_kv_len=1048576)
        self.assertIsNotNone(vm)
        self.assertEqual(vm.mode, TreeMaskMode.QLEN_ONLY)
        self.assertFalse(vm.is_read)
        self.assertTrue(vm.fits(1))
        self.assertTrue(vm.fits(8))
        self.assertFalse(vm.fits(9))
        # QLEN_ONLY stays compact (8 * 4 * 4 = 128 bools) even at 1M context.
        self.assertEqual(vm.buffer.numel(), 8 * 4 * 4)
        self.assertEqual(vm.buffer.dtype, torch.bool)

    def test_draft_worker_and_tree_topk_stay_none(self):
        for kwargs in (
            {"is_draft_worker": True, "topk": 1, "num_draft_tokens": 4},
            {"skip_prefill": True, "topk": 1, "num_draft_tokens": 4},
            {"is_draft_worker": False, "topk": 2, "num_draft_tokens": 4},
            {"is_draft_worker": False, "topk": 1, "num_draft_tokens": None},
        ):
            self.assertIsNone(_unread_mask(**kwargs), msg=f"expected None for {kwargs}")


if __name__ == "__main__":
    unittest.main()
