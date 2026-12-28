# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.dflash_tree_commit import (
    accept_tree,
    compact_tree,
    verify_tree,
)
from sglang.srt.speculative.dflash_tree_validation import validate_tree_sampling
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


def tree_batch(device):
    # Root children are 1, 2 and 3 (visited in reverse order). Node 2
    # continues to 4 and 5. Node 1 shares token 7 with 4 on a different path.
    def rows(values):
        return torch.tensor([values] * 2, device=device, dtype=torch.int32)

    return SimpleNamespace(
        tokens=rows([0, 7, 3, 8, 7, 6])[:, 1:].long(),
        first_child=rows([3, -1, 4, -1, 5, -1]),
        next_sibling=rows([-1, -1, 1, 2, -1, -1]),
    )


def sampling(**changes):
    flags = {
        "all_greedy": True,
        "any_greedy": True,
        "edits_logits": False,
        "truncates": False,
    }
    flags.update(changes)
    return SimpleNamespace(
        facts=SimpleNamespace(**flags), sampling_mask_batch_indices=None
    )


class TestDFlashTreeCommit(CustomTestCase):
    def check_branch(self, device, fuse=True, track=True):
        tree = tree_batch(device)
        draws = torch.tensor([3, 0, 7, 1, 6, 9, 6, 1, 2, 3, 4, 5], device=device)
        logits = torch.nn.functional.one_hot(draws, 10).float()
        tokens, lengths, path = verify_tree(tree, logits, sampling(), draws)
        self.assertEqual(tokens.dtype, torch.int32)
        self.assertEqual(lengths.dtype, torch.int32)
        self.assertEqual(path.dtype, torch.int64)
        self.assertEqual(tokens.tolist(), [[3, 7, 6, 9, 0, 0], [6, 0, 0, 0, 0, 0]])
        self.assertEqual(lengths.tolist(), [4, 1])
        self.assertEqual(path.tolist(), [[0, 2, 4, 5, 0, 0], [0] * 6])

        # Non-monotone physical slots across pages, overlapping logical
        # source/destination 2, distinct K/V widths, strided hidden rows.
        locations = torch.tensor(
            [[9, 2, 8, 5, 1, 6], [0, 3, 4, 7, 10, 11]], device=device
        )

        def data(*shape):
            return (
                torch.arange(torch.Size(shape).numel(), device=device)
                .float()
                .view(shape)
            )

        k, v = data(2, 3, 4, 1, 131), data(2, 3, 4, 1, 65)
        hidden = data(12, 258)[:, :257]
        expected = [t.clone() for t in (k, v, hidden)]
        for t in expected[:2]:
            slots = t.flatten(1, 2)
            slots[:, [2, 8, 5]] = slots[:, [8, 1, 6]]
        expected[2][1:4] = expected[2][[2, 4, 5]]
        pool = SimpleNamespace(
            full_kv_pool=SimpleNamespace(get_hicache_transfer_buffers=lambda: (k, v))
        )
        if device == "npu" and fuse:
            # Cross both copy tile boundaries and keep an untouched conv prefix.
            snapshots = data(2, 3, 6, 2, 33, 64)
            windows = data(2, 3, 6, 513, 3)
            temporal = torch.full((2, 5, 2, 33, 64), -1.0, device=device)
            conv = torch.full((2, 5, 8, 513), -1.0, device=device)
            cache = SimpleNamespace(
                intermediate_ssm=snapshots,
                intermediate_conv_window=[windows],
                temporal=temporal,
                conv=[conv],
            )
            state = (
                cache,
                torch.tensor([3, 1], device=device),
                torch.tensor([2, 4], device=device),
                torch.tensor([1, -1], device=device),
            )
            selections = [(3, 0, 5), (1, 1, 0)]
            if track:
                selections.append((2, 0, 2))
            else:
                state = (cache, state[1], None, None)
            self.assertTrue(
                compact_tree(pool, locations, hidden, path, lengths, state, fuse=fuse)
            )
            for slot, req, node in selections:
                torch.testing.assert_close(temporal[:, slot], snapshots[:, req, node])
                torch.testing.assert_close(
                    conv[:, slot, -3:], windows[:, req, node].transpose(-1, -2)
                )
            self.assertTrue((conv[:, :, :-3] == -1).all())
            self.assertTrue((temporal[:, 4] == -1).all())
            self.assertTrue((conv[:, 4] == -1).all())
        else:
            if not fuse:
                pool = SimpleNamespace(k_buffer=list(k), v_buffer=list(v))
            self.assertFalse(
                compact_tree(pool, locations, hidden, path, lengths, fuse=fuse)
            )
        for actual, want in zip((k, v, hidden), expected):
            torch.testing.assert_close(actual, want)

        # Slot 1 was read by request 0 but lies outside its committed prefix.
        # Reuse it for request 1's second child, with fresh data and a new path.
        locations[0, 4] = 4
        locations[1, 2] = 1
        next_path = torch.zeros_like(path)
        next_path[1, 1] = 2
        next_lengths = torch.tensor([1, 2], dtype=torch.int32, device=device)
        for actual, want in zip((k, v), expected[:2]):
            actual.flatten(1, 2)[:, 1].fill_(123)
            want.flatten(1, 2)[:, [1, 3]] = 123
        expected[2][7] = expected[2][8]
        next_state = None
        if device == "npu" and fuse:
            # Reassign the working slots too. The second request must select
            # its own snapshot even though slot 3 previously belonged to row 0.
            next_state = (cache, state[1].flip(0), None, None)
        compact_tree(
            pool, locations, hidden, next_path, next_lengths, next_state, fuse=fuse
        )
        for actual, want in zip((k, v, hidden), expected):
            torch.testing.assert_close(actual, want)
        if next_state is not None:
            torch.testing.assert_close(temporal[:, 3], snapshots[:, 1, 2])
            torch.testing.assert_close(
                conv[:, 3, -3:], windows[:, 1, 2].transpose(-1, -2)
            )

    def test_scheduler_block_and_physical_path(self):
        from sglang.srt.sampling.verify_accept import BlockAccept

        tree = tree_batch("cpu")
        draws = torch.tensor([3, 0, 7, 1, 6, 9, 6, 1, 2, 3, 4, 5])
        hidden = torch.arange(16).view(16, 1)
        pool = SimpleNamespace(
            k_buffer=torch.arange(12).view(1, 12, 1),
            v_buffer=torch.arange(12).view(1, 12, 1),
        )
        accept, commit = accept_tree(
            tree,
            torch.nn.functional.one_hot(draws, 10).float(),
            sampling(),
            torch.arange(12),
            torch.tensor([17, 20], dtype=torch.int32),
            hidden,
            torch.arange(12),
            tp_group=None,
            kv_pool=pool,
            fuse=False,
        )
        self.assertIsInstance(accept, BlockAccept)
        self.assertEqual(accept.accept_lens.tolist(), [4, 1])
        self.assertEqual(accept.num_correct_drafts.tolist(), [3, 0])
        self.assertEqual(accept.bonus_tokens.tolist(), [9, 6])
        self.assertEqual(accept.new_seq_lens.tolist(), [21, 21])
        self.assertEqual(accept.accept_tokens()[0, :4].tolist(), [3, 7, 6, 9])
        self.assertFalse(commit.compact())
        self.assertEqual(commit.path[0, :4].tolist(), [0, 2, 4, 5])
        for buf in (hidden, pool.k_buffer, pool.v_buffer):
            self.assertEqual(buf.flatten()[:4].tolist(), [0, 2, 4, 5])
        self.assertEqual(hidden.flatten()[6:].tolist(), list(range(6, 16)))

    def test_branch(self):
        self.check_branch("cpu")
        self.check_branch("cpu", fuse=False)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend"
    )
    def test_fused_branch(self):
        self.check_branch("npu")
        self.check_branch("npu", track=False)
        self.check_branch("npu", fuse=False)

    def test_tp_follows_broadcast_before_selecting_cache_rows(self):
        # Local draws always miss. Rank zero follows root -> 2 -> 4 -> 5.
        def broadcast(ids, src):
            self.assertEqual(src, 0)
            ids[:6] = ids.new_tensor([3, 0, 7, 1, 6, 9])

        group = SimpleNamespace(world_size=2, broadcast=broadcast)
        logits = torch.full((12, 10), -torch.inf)
        logits[:, 0] = 0
        for greedy in (True, False):
            with self.subTest(greedy=greedy):
                info = sampling(all_greedy=greedy, any_greedy=greedy)
                info.temperatures = torch.ones(2, 1)
                info.top_ks = torch.full((2,), 1 if greedy else 100)
                info.sampling_seeds = None
                tokens, lengths, path = verify_tree(
                    tree_batch("cpu"), logits, info, torch.arange(12), tp_group=group
                )
                self.assertEqual(lengths.tolist(), [4, 1])
                self.assertEqual(tokens[0, :4].tolist(), [3, 7, 6, 9])
                self.assertEqual(path[0, :4].tolist(), [0, 2, 4, 5])

    def test_temperature_and_mixed_greedy(self):
        info = sampling(all_greedy=False)
        info.temperatures = torch.tensor([[1.0], [2.0]])
        info.top_ks = torch.tensor([1, 100])
        info.top_ps = torch.ones(2)
        info.min_ps = torch.zeros(2)
        info.sampling_seeds = None
        logits = torch.tensor([[0.0, 2.0]] * 12)
        with patch(
            "torch.multinomial", return_value=torch.zeros(12, 1, dtype=torch.long)
        ) as draw:
            tokens, lengths, _ = verify_tree(
                tree_batch("cpu"), logits, info, torch.arange(12)
            )
        self.assertEqual(tokens[:, 0].tolist(), [1, 0])
        self.assertEqual(lengths.tolist(), [1, 1])
        expected = (logits / info.temperatures.repeat_interleave(6, 0)).softmax(-1)
        torch.testing.assert_close(draw.call_args.args[0], expected)

    def test_seed_uses_logical_positions(self):
        info = sampling(all_greedy=False, any_greedy=False)
        info.temperatures = torch.ones(2, 1)
        info.top_ks = torch.full((2,), 100)
        info.top_ps = torch.ones(2)
        info.min_ps = torch.zeros(2)
        info.sampling_seeds = torch.tensor([13, 19])
        positions = torch.tensor([10, 11, 11, 11, 12, 13, 20, 21, 21, 21, 22, 23])
        with patch(
            "sglang.kernels.ops.sampling.murmur_hash.murmur_hash32",
            return_value=torch.tensor([[0, -1] + [0] * 8] * 12, dtype=torch.int32),
        ) as draw:
            tokens, _, _ = verify_tree(
                tree_batch("cpu"), torch.zeros(12, 10), info, positions
            )
        self.assertEqual(tokens[:, 0].tolist(), [1, 1])
        seeds, actual_positions, _ = draw.call_args.args
        torch.testing.assert_close(seeds, info.sampling_seeds.repeat_interleave(6))
        torch.testing.assert_close(actual_positions, positions)

    def test_request_admission(self):
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.dflash_tree_validation import validate_tree_request

        request = GenerateReqInput(text="hello")
        validate_tree_request(request, SamplingParams(temperature=0))
        validate_tree_request(request, SamplingParams(temperature=0.7, top_k=-1))
        for kwargs in (
            dict(top_k=2),
            dict(top_p=0.9),
            dict(min_p=0.05),
            dict(min_new_tokens=1),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_tree_request(request, SamplingParams(**kwargs))
        request.return_logprob = True
        with self.assertRaisesRegex(ValueError, "logprobs"):
            validate_tree_request(request, SamplingParams(temperature=0))

    def test_reject_unsupported_sampling(self):
        with self.assertRaisesRegex(ValueError, "penalties"):
            validate_tree_sampling(sampling(edits_logits=True))
        info = sampling()
        info.sampling_mask_batch_indices = torch.tensor([0])
        with self.assertRaisesRegex(ValueError, "mask"):
            validate_tree_sampling(info)


if __name__ == "__main__":
    unittest.main()
