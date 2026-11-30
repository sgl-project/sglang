import unittest

import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.environ import envs
from sglang.srt.layers.attention import trtllm_mha_backend
from sglang.srt.layers.attention.verify_mask import (
    VerifyMask,
    maybe_create_verify_mask,
    tree_mask_numel,
)
from sglang.srt.speculative.eagle_utils import default_tree_mask_mode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_MAX_BS = 4
_DRAFT = 3
_MAX_KV_LEN = 128


def _create(**overrides):
    kwargs = dict(
        is_draft_runner=False,
        skip_prefill=False,
        max_bs=_MAX_BS,
        max_kv_len=_MAX_KV_LEN,
        num_draft_tokens=_DRAFT,
        device="cpu",
        is_read=True,
    )
    kwargs.update(overrides)
    return maybe_create_verify_mask(**kwargs)


class TestVerifyMaskSizing(CustomTestCase):
    def test_read_mask_covers_its_layouts_write_bound(self):
        """Whichever layout a reader gets must cover what the kernel writes:
        FULL_MASK spans the context, QLEN_ONLY is bs * draft**2."""
        mask = _create()

        if mask.mode == TreeMaskMode.FULL_MASK:
            bound = _MAX_BS * _DRAFT * (_MAX_KV_LEN + _DRAFT)
        else:
            bound = _MAX_BS * _DRAFT * _DRAFT
        self.assertEqual(mask.mode, default_tree_mask_mode())
        self.assertGreaterEqual(mask.buffer.numel(), bound)

    def test_unread_mask_drops_the_context_dimension(self):
        """Nothing interprets an unread layout, so it takes the compact one --
        paying for the context dimension would be pure waste."""
        mask = _create(is_read=False)

        self.assertEqual(mask.mode, TreeMaskMode.QLEN_ONLY)
        self.assertGreaterEqual(mask.buffer.numel(), _MAX_BS * _DRAFT * _DRAFT)
        self.assertLess(mask.buffer.numel(), _MAX_KV_LEN)


class TestVerifyMaskCapacity(CustomTestCase):
    """A batch past the captured max_bs must not silently reuse the buffer."""

    def test_compact_layout_does_not_fit_beyond_max_bs(self):
        mask = _create(is_read=False)
        self.assertFalse(mask.fits(_MAX_BS + 1))

    def test_full_mask_does_not_fit_beyond_max_bs(self):
        """FULL_MASK's context dimension is per-request slack, not spare room
        for extra requests -- it must not be exempt from the check. Built
        explicitly because default_tree_mask_mode() is host-dependent."""
        mask = VerifyMask(
            buffer=torch.zeros(
                tree_mask_numel(TreeMaskMode.FULL_MASK, _MAX_BS, _DRAFT, _MAX_KV_LEN),
                dtype=torch.bool,
            ),
            mode=TreeMaskMode.FULL_MASK,
            max_bs=_MAX_BS,
        )

        self.assertTrue(mask.fits(_MAX_BS))
        self.assertFalse(mask.fits(_MAX_BS + 1))


class TestVerifyMaskGate(CustomTestCase):
    def test_skipped_when_nothing_verifies(self):
        for label, overrides in (
            ("draft runner never verifies", {"is_draft_runner": True}),
            ("decode-only target never verifies", {"skip_prefill": True}),
            ("no spec -> no tree", {"num_draft_tokens": None}),
            ("zero draft tokens", {"num_draft_tokens": 0}),
        ):
            with self.subTest(label):
                self.assertIsNone(_create(**overrides))


def _mask(numel, **kwargs):
    return VerifyMask(
        buffer=torch.zeros(numel, dtype=torch.bool),
        mode=TreeMaskMode.QLEN_ONLY,
        max_bs=_MAX_BS,
        **kwargs,
    )


class TestTrtllmMhaVerifyMask(CustomTestCase):
    """TRT-LLM MHA's target verify reads no tree mask. With
    SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY, a topk-1 target declares an unread mask, which
    builds the chain without one; a tree, a draft runner, or a server without the
    switch keeps SGLang's default."""

    def _mask(self, *, topk=1, chain_tree=True, draft=False):
        backend = trtllm_mha_backend.TRTLLMHAAttnBackend.__new__(
            trtllm_mha_backend.TRTLLMHAAttnBackend
        )
        backend.__dict__.update(
            topk=topk,
            is_draft_runner=draft,
            skip_prefill=False,
            max_kv_len=_MAX_KV_LEN,
            speculative_num_draft_tokens=_DRAFT,
            device="cpu",
        )
        with envs.SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY.override(chain_tree):
            return backend._unread_verify_mask(_MAX_BS)

    def test_only_a_topk1_target_with_the_switch_declares_an_unread_mask(self):
        mask = self._mask()
        self.assertEqual(
            (mask.mode, mask.is_read, mask.max_bs),
            (TreeMaskMode.QLEN_ONLY, False, _MAX_BS),
        )
        for case in (dict(topk=2), dict(chain_tree=False), dict(draft=True)):
            with self.subTest(**case):
                self.assertIsNone(self._mask(**case))


class TestTreeMaskNumel(CustomTestCase):
    def test_rejects_layouts_it_cannot_size(self):
        """A packed layout must raise, not silently take FULL_MASK's size."""
        with self.assertRaises(NotImplementedError):
            tree_mask_numel(TreeMaskMode.QLEN_ONLY_BITPACKING, 1, _DRAFT, _MAX_KV_LEN)


if __name__ == "__main__":
    unittest.main()
