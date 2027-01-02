"""Two-batch overlap splits a target-verify batch into two children, each with its own
requests' slice of the algorithm's verify input, in the type the parent carried."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.batch_overlap.two_batch_overlap import (
    TboCudaGraphRunnerPlugin,
    TboForwardBatchPreparer,
    split_spec_info,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds, TokenSpan
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _dflash_input(bs: int, width: int, **overrides) -> DFlashVerifyInput:
    fields = dict(
        draft_token=torch.arange(bs * width),
        positions=torch.arange(bs * width) + 1000,
        draft_token_num=width,
        live_seq_lens_cpu=torch.arange(bs) + 10,
        candidate_max_seq_len_upper_bound=99,
    )
    return DFlashVerifyInput(**{**fields, **overrides})


def _split(spec_info, *, start: int, end: int):
    width = spec_info.draft_token_num
    return split_spec_info(
        spec_info,
        start_seq_index=start,
        end_seq_index=end,
        start_token_index=start * width,
        end_token_index=end * width,
    )


def _verify_batch(spec_info, bs: int) -> ForwardBatch:
    num_tokens = bs * spec_info.draft_token_num
    return ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        input_ids=torch.arange(num_tokens),
        positions=torch.arange(num_tokens) + 1000,
        out_cache_loc=torch.arange(num_tokens) + 100,
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.arange(bs, dtype=torch.int32) + 10,
        seq_lens_cpu=torch.arange(bs, dtype=torch.int32) + 10,
        seq_lens_sum=int((torch.arange(bs) + 10).sum()),
        spec_info=spec_info,
    )


def _backend():
    return SimpleNamespace(
        token_to_kv_pool=None, req_to_token_pool=None, runner_ids=None
    )


def _iteration_ids(bs: int, width: int) -> IterationIds:
    full = IdSpace(key=(IdSpaceKind.FULL, None))
    runner_ids = RunnerIds(
        req_to_token=torch.zeros((bs, 64), dtype=torch.int32),
        token_to_kv_pool_allocator=None,
        token_to_kv_pool=SimpleNamespace(id_spaces=lambda: {IdSpaceKind.FULL: full}),
        page_size=1,
        device="cpu",
    )
    return IterationIds(
        source=runner_ids,
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.arange(bs) + 10,
        seq_lens_cpu=None,
        write_virtual=torch.arange(bs * width) + 100,
    )


class TestSplitDFlashVerifyInput(CustomTestCase):
    def test_children_carry_their_own_requests(self):
        for bs, width, split in ((4, 8, 2), (5, 4, 2), (3, 7, 1), (1, 8, 0)):
            with self.subTest(bs=bs, width=width, split=split):
                parent = _dflash_input(bs, width)
                for start, end in ((0, split), (split, bs)):
                    child = _split(parent, start=start, end=end)
                    tokens = list(range(start * width, end * width))
                    self.assertIs(type(child), DFlashVerifyInput)
                    self.assertTrue(child.is_verify_input())
                    self.assertEqual(child.draft_token.tolist(), tokens)
                    self.assertEqual(
                        child.positions.tolist(), [t + 1000 for t in tokens]
                    )
                    self.assertEqual(
                        child.live_seq_lens_cpu.tolist(),
                        [r + 10 for r in range(start, end)],
                    )
                    self.assertEqual(child.draft_token_num, width)
                    self.assertEqual(child.num_tokens_per_req, width)
                    self.assertEqual(child.num_tokens_for_logprob_per_req, width)
                    self.assertEqual(child.candidate_max_seq_len_upper_bound, 99)
                self.assertEqual(parent.draft_token.numel(), bs * width)

    def test_planned_window_is_split_with_the_tokens(self):
        plan = _iteration_ids(3, 4)
        parent = _dflash_input(3, 4, iteration_ids=plan)
        for start, end, span in ((1, 3, (4, 12)), (2, 4, (8, 12))):
            child = _split(parent, start=start, end=end)
            self.assertIs(child.iteration_ids, plan)
            self.assertEqual(child.iteration_cols, TokenSpan(*span))

    def test_padded_replay_rows_have_no_live_entries(self):
        """A graph replay splits the padded bucket (8) of a smaller batch (3)."""
        parent = _dflash_input(3, 4)
        left, right = _split(parent, start=0, end=4), _split(parent, start=4, end=8)
        self.assertEqual(left.live_seq_lens_cpu.tolist(), [10, 11, 12])
        self.assertEqual(left.draft_token.tolist(), list(range(12)))
        self.assertEqual(right.live_seq_lens_cpu.numel(), 0)
        self.assertEqual(right.draft_token.numel(), 0)

    def test_capture_mask_buffer_is_shared_but_a_live_mask_is_refused(self):
        """Capture and idle replay pass the whole static mask buffer, which has no
        per-request layout to slice; a live mask passed whole would be misread."""
        mask = torch.ones(64, dtype=torch.bool)
        for draft_token in (None, torch.empty(0, dtype=torch.int64)):
            parent = _dflash_input(
                2,
                4,
                draft_token=draft_token,
                positions=draft_token,
                live_seq_lens_cpu=None,
                custom_mask=mask,
            )
            self.assertIs(_split(parent, start=1, end=2).custom_mask, mask)
        with self.assertRaisesRegex(NotImplementedError, "custom mask"):
            _split(_dflash_input(2, 4, custom_mask=mask), start=0, end=1)

    def test_ragged_layout_is_refused(self):
        layout = RaggedVerifyLayout(
            verify_lens=torch.tensor([4, 1], dtype=torch.int32),
            graph_num_tokens=5,
            extend_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            qo_indptr_device=torch.tensor([0, 4, 5], dtype=torch.int32),
        )
        parent = _dflash_input(2, 4, ragged_verify_layout=layout)
        with self.assertRaisesRegex(NotImplementedError, "SGLANG_RAGGED_VERIFY_MODE"):
            _split(parent, start=0, end=1)


class TestSplitEagleVerifyInput(CustomTestCase):
    def test_tree_and_packed_mask_follow_their_requests(self):
        width, seq_lens = 2, [3, 5, 4]
        block_sizes = [(n + width) * width for n in seq_lens]
        parent = EagleVerifyInput(
            draft_token=torch.arange(6),
            custom_mask=torch.repeat_interleave(
                torch.arange(3), torch.tensor(block_sizes)
            ),
            positions=torch.arange(6) + 1000,
            retrieve_index=torch.arange(6).view(3, 2),
            retrieve_next_token=torch.arange(6).view(3, 2) + 10,
            retrieve_next_sibling=torch.arange(6).view(3, 2) + 20,
            retrieve_cum_len=None,
            spec_steps=1,
            topk=1,
            draft_token_num=width,
            capture_hidden_mode=None,
            seq_lens_sum=sum(seq_lens),
            seq_lens_cpu=torch.tensor(seq_lens),
        )
        child = _split(parent, start=1, end=3)
        self.assertIs(type(child), EagleVerifyInput)
        self.assertEqual(child.draft_token.tolist(), [2, 3, 4, 5])
        self.assertEqual(child.positions.tolist(), [1002, 1003, 1004, 1005])
        self.assertEqual(
            child.custom_mask.tolist(), [1] * block_sizes[1] + [2] * block_sizes[2]
        )
        self.assertEqual(child.retrieve_index.tolist(), [[2, 3], [4, 5]])
        self.assertEqual(child.retrieve_next_token.tolist(), [[12, 13], [14, 15]])
        self.assertEqual(child.retrieve_next_sibling.tolist(), [[22, 23], [24, 25]])
        self.assertEqual(child.seq_lens_cpu.tolist(), [5, 4])
        self.assertEqual(int(child.seq_lens_sum), 9)


class TestTboDFlashVerifyBatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            attention_backend="triton", moe_dense_tp_size=None
        )
        config.install()
        self.addCleanup(config.restore)
        topology = get_parallel().override(attn_tp_size=1)
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        moe = get_flags().moe
        self.addCleanup(setattr, moe, "tbo_enabled", moe.tbo_enabled)
        moe.tbo_enabled = True

    def _capture(self, plugin, batch, backend):
        with forward_context(ForwardContext(attn_backend=backend)):
            plugin.capture_one_batch_size(batch, num_tokens=len(batch.input_ids))

    def test_eager_split_of_an_odd_batch(self):
        batch = _verify_batch(_dflash_input(5, 4), bs=5)
        batch.tbo_split_seq_index = 2
        tbo = TboAttnBackend(_backend(), [_backend(), _backend()])
        with forward_context(ForwardContext(attn_backend=tbo)):
            TboForwardBatchPreparer.prepare(batch)
        left, right = batch.tbo_children
        self.assertEqual((left.batch_size, right.batch_size), (2, 3))
        for child in (left, right):
            self.assertEqual(
                child.input_ids.tolist(), child.spec_info.draft_token.tolist()
            )
            self.assertEqual(
                child.positions.tolist(), child.spec_info.positions.tolist()
            )
            self.assertEqual(
                child.seq_lens_cpu.tolist(), child.spec_info.live_seq_lens_cpu.tolist()
            )

    def test_graph_capture_splits_the_target_and_not_the_draft(self):
        """A DFlash draft captures its block as TARGET_VERIFY on the target's runner
        class, but runs on a plain backend that has no children to split onto."""
        spec_info = _dflash_input(
            4, 4, draft_token=None, positions=None, live_seq_lens_cpu=None
        )
        target = _verify_batch(spec_info, bs=4)
        tbo = TboAttnBackend(_backend(), [_backend(), _backend()])
        self._capture(TboCudaGraphRunnerPlugin(), target, tbo)
        self.assertEqual([c.batch_size for c in target.tbo_children], [2, 2])
        for child in target.tbo_children:
            self.assertIs(type(child.spec_info), DFlashVerifyInput)

        draft = _verify_batch(spec_info, bs=4)
        self._capture(TboCudaGraphRunnerPlugin(is_draft_worker=True), draft, _backend())
        self.assertIsNone(draft.tbo_children)


if __name__ == "__main__":
    unittest.main()
