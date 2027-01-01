import unittest

import torch

from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    sgl_build_tree_kernel_triton,
)
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=12, suite="extra-a-test-1-gpu-small-amd")

FULL_MASK, QLEN_ONLY, PACKED_MASK = tuple(TreeMaskMode)


def _i64(data, dev):
    return torch.tensor(data, dtype=torch.int64, device=dev)


def _run_tree(par, sel, seq, cfg, mode, mask=None):
    """Build a tree straight from raw kernel inputs (no organizer)."""
    topk, depth, dtn = cfg
    bs, dev = seq.numel(), seq.device
    draft = torch.zeros(bs, dtn - 1, dtype=torch.int64, device=dev)
    bonus = torch.zeros(bs, dtype=torch.int32, device=dev)
    return build_tree_kernel_efficient(
        bonus, par, sel, draft, seq, int(seq.sum()), topk, depth, dtn, mode, mask
    )


def _run_tree_triton(par, sel, seq, mask, cfg, mode):
    bs, dev = seq.numel(), seq.device
    buf = torch.full((3, bs, cfg[2]), -1, dtype=torch.int64, device=dev)
    pos = torch.empty(bs * cfg[2], dtype=torch.int64, device=dev)
    sgl_build_tree_kernel_triton(par, sel, seq, mask, pos, *buf, *cfg, mode)
    return (pos, *buf)


def _unpack_mask(mask, bs, dtn):
    """Little-endian packed mask bytes -> [bs, dtn, dtn] bool tree mask."""
    n = mask.numel() // (bs * dtn)
    cells = mask.contiguous().view(torch.uint8).view(bs, dtn, n, 1)
    bits = cells.to(torch.int64) >> torch.arange(8, device=mask.device)
    return (bits.reshape(bs, dtn, n * 8)[:, :, :dtn] & 1).bool()


def _depth_one_mask(n, device):
    mask = torch.eye(n, dtype=torch.bool, device=device)
    mask[:, 0] = True
    return mask


class TestBuildEagleTree(unittest.TestCase):
    """Unit tests for build_eagle_tree functionality."""

    def test_build_tree_kernel_efficient(self):
        """Test the build_tree_kernel_efficient function with known inputs and expected outputs."""
        bonus_tokens = torch.tensor([29974, 13], device=get_device(), dtype=torch.int32)
        score_list = [
            torch.tensor(
                [
                    [[7.1127e-01, 2.8292e-01, 2.2995e-03, 1.7357e-03]],
                    [[9.7476e-01, 2.2219e-02, 6.5031e-04, 1.3212e-04]],
                ],
                dtype=torch.float32,
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        [6.9142e-01, 1.2863e-02, 1.6873e-03, 1.1871e-03],
                        [2.4787e-01, 1.8818e-02, 1.4204e-02, 9.2235e-04],
                        [2.2971e-03, 1.6700e-06, 1.8737e-07, 8.3146e-08],
                        [1.2771e-03, 2.4374e-04, 1.7832e-04, 1.1947e-05],
                    ],
                    [
                        [8.4832e-02, 6.6068e-02, 5.8304e-02, 5.7851e-02],
                        [2.3616e-03, 1.1243e-03, 5.4368e-04, 2.7768e-04],
                        [2.5286e-04, 1.5578e-04, 2.8817e-05, 1.2888e-05],
                        [1.2834e-04, 2.5417e-06, 1.1279e-06, 1.6088e-08],
                    ],
                ],
                dtype=torch.float32,
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        [6.6438e-01, 2.6997e-02, 2.4236e-05, 4.0821e-06],
                        [2.4402e-01, 2.8409e-03, 5.0935e-04, 2.9022e-04],
                        [1.6178e-02, 2.0567e-03, 4.5892e-04, 3.0034e-05],
                        [1.3023e-02, 5.0497e-04, 3.6371e-04, 8.7750e-05],
                    ],
                    [
                        [2.3263e-02, 2.0054e-02, 9.3990e-03, 2.7783e-03],
                        [6.4156e-02, 5.5506e-04, 1.0429e-04, 9.7211e-05],
                        [4.9950e-02, 5.0630e-03, 9.0068e-04, 3.3656e-04],
                        [7.5817e-03, 8.5731e-04, 6.9972e-04, 6.0793e-04],
                    ],
                ],
                dtype=torch.float32,
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        [6.6420e-01, 1.0525e-04, 6.5864e-05, 1.2253e-06],
                        [1.3019e-01, 1.0461e-01, 5.2083e-03, 1.6777e-03],
                        [2.0103e-02, 6.7335e-03, 1.2625e-04, 1.0364e-05],
                        [1.5142e-02, 7.0819e-04, 9.6595e-05, 8.7951e-05],
                    ],
                    [
                        [5.8608e-02, 1.8840e-03, 7.8535e-04, 4.4400e-04],
                        [1.2185e-02, 2.0684e-03, 1.7418e-03, 1.4327e-03],
                        [6.2455e-03, 6.1487e-03, 2.6862e-03, 1.8034e-03],
                        [1.8590e-03, 1.6151e-03, 1.2481e-03, 3.6038e-04],
                    ],
                ],
                dtype=torch.float32,
                device=get_device(),
            ),
        ]
        token_list = [
            torch.tensor(
                [[29896, 29906, 29900, 29945], [13, 2, 29871, 28956]],
                dtype=torch.int64,
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        29889,
                        29974,
                        29945,
                        29900,
                        29974,
                        29922,
                        29930,
                        29958,
                        29889,
                        29974,
                        29930,
                        29945,
                        29974,
                        29922,
                        29930,
                        29958,
                    ],
                    [
                        22550,
                        4136,
                        16492,
                        8439,
                        29871,
                        2,
                        3001,
                        13,
                        2,
                        13,
                        29906,
                        29946,
                        2,
                        13,
                        29871,
                        259,
                    ],
                ],
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        29946,
                        29945,
                        29953,
                        29906,
                        29896,
                        29945,
                        29900,
                        29906,
                        29896,
                        29945,
                        29906,
                        29953,
                        29896,
                        29945,
                        29906,
                        29946,
                    ],
                    [
                        29871,
                        2,
                        29901,
                        29889,
                        29871,
                        2,
                        395,
                        259,
                        29901,
                        29871,
                        2,
                        29889,
                        3001,
                        1234,
                        7146,
                        2186,
                    ],
                ],
                device=get_device(),
            ),
            torch.tensor(
                [
                    [
                        29946,
                        29974,
                        29945,
                        29930,
                        29889,
                        29922,
                        29974,
                        29930,
                        29974,
                        29946,
                        29930,
                        29922,
                        29889,
                        29974,
                        29945,
                        29922,
                    ],
                    [
                        29941,
                        29906,
                        2,
                        29946,
                        29871,
                        450,
                        319,
                        14990,
                        29946,
                        29941,
                        2,
                        29906,
                        29871,
                        2,
                        3001,
                        13,
                    ],
                ],
                device=get_device(),
            ),
        ]
        parents_list = [
            torch.tensor(
                [[-1, 0, 1, 2, 3], [-1, 0, 1, 2, 3]],
                dtype=torch.int64,
                device=get_device(),
            ),
            torch.tensor(
                [[4, 8, 9, 10], [4, 5, 6, 7]], dtype=torch.int64, device=get_device()
            ),
            torch.tensor(
                [[20, 24, 21, 28], [24, 28, 20, 21]],
                dtype=torch.int64,
                device=get_device(),
            ),
            torch.tensor(
                [[36, 40, 41, 44], [36, 40, 44, 45]],
                dtype=torch.int64,
                device=get_device(),
            ),
        ]
        seq_lens = torch.tensor([5, 10], dtype=torch.int64, device=get_device())
        topk = 4
        depth = 4
        num_draft_token = 8

        parent_list, top_scores_index, draft_tokens = organize_draft_results(
            score_list, token_list, parents_list, num_draft_token
        )

        (
            tree_mask,
            position,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            draft_tokens,
        ) = build_tree_kernel_efficient(
            bonus_tokens=bonus_tokens,
            parent_list=parent_list,
            top_scores_index=top_scores_index,
            draft_tokens=draft_tokens,
            seq_lens=seq_lens,
            seq_lens_sum=torch.sum(seq_lens).item(),
            topk=topk,
            spec_steps=depth,
            num_verify_tokens=num_draft_token,
        )

        # Verify expected outputs
        self.assertEqual(
            position.tolist(),
            [5, 6, 6, 7, 7, 8, 8, 9, 10, 11, 12, 12, 12, 12, 13, 14],
            "Position tensor does not match expected values",
        )
        self.assertEqual(
            retrieve_index.tolist(),
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [8, 9, 10, 11, 12, 13, 14, 15],
            ],
            "Retrieve index tensor does not match expected values",
        )
        self.assertEqual(
            retrieve_next_token.tolist(),
            [
                [1, 3, 4, 5, 6, 7, -1, -1],
                [1, 2, -1, 6, -1, -1, 7, -1],
            ],
            "Retrieve next token tensor does not match expected values",
        )
        self.assertEqual(
            retrieve_next_sibling.tolist(),
            [
                [-1, 2, -1, -1, -1, -1, -1, -1],
                [-1, -1, 3, 4, 5, -1, -1, -1],
            ],
            "Retrieve next sibling tensor does not match expected values",
        )
        self.assertEqual(
            draft_tokens.tolist(),
            [
                29974,
                29896,
                29906,
                29889,
                29974,
                29946,
                29896,
                29946,
                13,
                13,
                22550,
                4136,
                16492,
                8439,
                29871,
                29941,
            ],
            "Draft tokens tensor does not match expected values",
        )

    def test_skip_prefix_fill_preserves_tree_blocks(self):
        """fill_prefix_mask=False must leave every kernel-written cell intact.

        The fill only supplies the [0, seq_len) prefix columns; the qlen x qlen
        tree block comes from the kernel and must be identical either way.
        """
        device = get_device()
        bs, topk, spec_steps, num_draft_token = 2, 1, 3, 4
        seq_lens = torch.tensor([5, 10], dtype=torch.int64, device=device)
        seq_lens_sum = int(seq_lens.sum().item())
        # topk=1 chain: token i descends from i-1; index 0 is the root.
        parent_list = torch.tensor([[0, 0, 1]] * bs, dtype=torch.int64, device=device)
        top_scores_index = torch.tensor(
            [[0, 1, 2]] * bs, dtype=torch.int64, device=device
        )
        draft_tokens = torch.arange(
            bs * (num_draft_token - 1), dtype=torch.int64, device=device
        ).view(bs, -1)
        bonus_tokens = torch.tensor([101, 102], dtype=torch.int32, device=device)
        mask_numel = seq_lens_sum * num_draft_token + num_draft_token**2 * bs

        def build(fill_prefix_mask):
            # All-False start matches the real preallocated scratch: a skipped
            # fill leaves the prefix stale-False.
            tree_mask_buf = torch.zeros((mask_numel,), dtype=torch.bool, device=device)
            return build_tree_kernel_efficient(
                bonus_tokens=bonus_tokens,
                parent_list=parent_list,
                top_scores_index=top_scores_index,
                draft_tokens=draft_tokens,
                seq_lens=seq_lens,
                seq_lens_sum=seq_lens_sum,
                topk=topk,
                spec_steps=spec_steps,
                num_verify_tokens=num_draft_token,
                tree_mask_buf=tree_mask_buf,
                fill_prefix_mask=fill_prefix_mask,
            )

        def split_rows(tree_mask):
            """Flat mask -> (all prefix columns, all tree-block cells)."""
            prefixes, blocks = [], []
            offset = 0
            for seq_len in seq_lens.tolist():
                row_len = seq_len + num_draft_token
                for tid in range(num_draft_token):
                    row = tree_mask[
                        offset + row_len * tid : offset + row_len * (tid + 1)
                    ]
                    prefixes.append(row[:seq_len])
                    blocks.append(row[seq_len:])
                offset += row_len * num_draft_token
            return torch.cat(prefixes), torch.cat(blocks)

        filled = build(fill_prefix_mask=True)
        skipped = build(fill_prefix_mask=False)

        filled_prefix, filled_blocks = split_rows(filled[0])
        skipped_prefix, skipped_blocks = split_rows(skipped[0])

        self.assertTrue(
            torch.equal(filled_blocks, skipped_blocks),
            "Tree blocks diverged: the kernel must write every tree cell "
            "regardless of the prefix fill",
        )
        # Anti-vacuous: proves the two runs really differ on the prefix.
        self.assertTrue(filled_prefix.all(), "Fill did not mark the prefix columns")
        self.assertFalse(
            skipped_prefix.any(), "Skipped fill unexpectedly touched the prefix columns"
        )

        for idx, name in enumerate(
            (
                "positions",
                "retrieve_index",
                "retrieve_next_token",
                "retrieve_next_sibling",
                "draft_tokens",
            ),
            start=1,
        ):
            self.assertTrue(
                torch.equal(filled[idx], skipped[idx]),
                f"{name} diverged between filled and skipped runs",
            )

    def test_bounds_isolation_and_triton_parity(self):
        """Orphan nodes, cross-request overreads, sentinel tails, triton parity."""
        dev, bs = get_device(), 2
        seq = _i64([5, 6], dev)
        par = _i64([[-1, 3, 0, 0], [-1, 2, 0, 0]], dev)
        for dtn in (8, 16, 32):
            cfg = (1, 4, dtn)
            # Request 0's non-root parents point at token 3, present only in
            # request 1's row; request 1's point at token 2, present only past
            # the batch. A row-bounded lookup must see neither.
            sel = torch.zeros((bs + 1, dtn - 1), dtype=torch.int64, device=dev)
            sel[0, :2] = _i64([0, 1], dev)
            sel[0, -1] = sel[1, -1] = 1
            sel[1, 0] = 3
            sel[bs, 0] = 2
            ref_qlen = None
            for mode in (QLEN_ONLY, FULL_MASK, PACKED_MASK):
                # Packed cases exercise exactly 8, 16 and 32 bits per row.
                width = dtn // 8 if mode == PACKED_MASK else dtn
                size = bs * dtn * width
                if mode == FULL_MASK:
                    size += int(seq.sum()) * dtn
                buf = torch.zeros(size + 32, dtype=torch.uint8, device=dev)
                buf[size:] = 0x5A
                mask, *got = _run_tree(par, sel[:bs], seq, cfg, mode, buf[:size])
                self.assertTrue((buf[size:] == 0x5A).all(), f"tail {mode=} {dtn=}")
                if mode == PACKED_MASK:
                    got_mask = _unpack_mask(mask, bs, dtn)
                    want, want_mask = ref_qlen[1:5], ref_qlen[0]
                else:
                    want_mask = torch.ones(size, dtype=torch.bool, device=dev)
                    want = _run_tree_triton(par, sel[:bs], seq, want_mask, cfg, mode)
                    got_mask = mask.bool()
                    if mode == QLEN_ONLY:
                        ref_qlen = (got_mask.view(bs, dtn, dtn), *got[:4])
                self.assertTrue(torch.equal(got_mask, want_mask), f"mask {dtn=}")
                for a, b in zip(got, want):
                    self.assertTrue(torch.equal(a, b), f"links {dtn=}")

    def test_negative_cyclic_depth1_and_single_token(self):
        """Malformed/edge trees must terminate and not alias the root."""
        dev = get_device()
        # A parent cycle must hit the depth bound instead of looping forever.
        cyc = (_i64([[-1, 2, 1]], dev), _i64([[1, 2, 1, 0]], dev), _i64([7], dev))
        mask, pos, *_ = _run_tree(*cyc, (1, 3, 5), QLEN_ONLY)
        self.assertEqual(pos.tolist(), [7, 10, 10, 10, 8])
        rows = mask.view(5, 5).int().tolist()
        self.assertEqual(rows[1], [1, 1, 1, 0, 0])
        self.assertEqual(rows[4], [1, 0, 0, 0, 1])
        # Negative selected_index must not truncate toward the root index 0.
        seq = _i64([3], dev)
        neg = (_i64([[-1, 0, 1]], dev), _i64([[-1, -1, 0]], dev), seq)
        _, pos, _, nxt, sib, _ = _run_tree(*neg, (2, 2, 4), QLEN_ONLY)
        self.assertEqual(pos.tolist(), [3, 4, 4, 4])
        self.assertEqual(nxt.tolist(), [[3, -1, -1, -1]])
        self.assertTrue(sib.eq(-1).all())
        # depth == 1: parent_list has width 0 and must never be dereferenced.
        empty = torch.empty((1, 0), dtype=torch.int64, device=dev)
        d1 = (empty, _i64([[1, 0, 1]], dev), seq)
        mask, pos, *_ = _run_tree(*d1, (2, 1, 4), QLEN_ONLY)
        self.assertEqual(pos.tolist(), [3, 4, 4, 4])
        self.assertTrue(torch.equal(mask.view(4, 4), _depth_one_mask(4, dev)))
        # Out-of-range step-0 selections are skipped, not dereferenced.
        _, _, _, nxt, _, _ = _run_tree(
            empty, _i64([[2, 0, 4]], dev), seq, (2, 1, 4), QLEN_ONLY
        )
        self.assertEqual(nxt.tolist(), [[2, -1, -1, -1]])
        # draft_token_num == 1: one root per request, nothing to link.
        e2 = torch.empty((2, 0), dtype=torch.int64, device=dev)
        res = _run_tree(e2, e2, _i64([3, 4], dev), (2, 1, 1), FULL_MASK)
        mask, pos, ridx, nxt, sib, _ = res
        self.assertEqual(pos.tolist(), [3, 4])
        self.assertTrue(mask.all() and ridx.tolist() == [[0], [1]])
        self.assertTrue(nxt.eq(-1).all() and sib.eq(-1).all())

    def test_retrieval_links_across_warps(self):
        # Thread 0 links siblings whose slots are initialized by other warps.
        dev = get_device()
        n = 65
        parents = torch.empty((2, 0), dtype=torch.int64, device=dev)
        selected = torch.arange(n - 1, device=dev).repeat(2, 1)
        _, _, indices, children, siblings, _ = _run_tree(
            parents, selected, _i64([3, 4], dev), (n - 1, 1, n), QLEN_ONLY
        )
        self.assertEqual(indices.flatten().tolist(), list(range(2 * n)))
        self.assertEqual(children.tolist(), [[1] + [-1] * (n - 1)] * 2)
        self.assertEqual(siblings.tolist(), [[-1, *range(2, n), -1]] * 2)

    def test_full_mask_int64_above_2gib(self):
        """FULL_MASK offsets past 2 GiB must stay 64-bit (L4: ~2.03 GiB)."""
        dev = get_device()
        bs, dtn, seq_len = 260, 64, 131072
        need = bs * dtn * (seq_len + dtn)
        if torch.cuda.mem_get_info()[0] < need + (1 << 30):
            self.skipTest("insufficient GPU memory for >2 GiB mask")
        seq = torch.full((bs,), seq_len, dtype=torch.int64, device=dev)
        empty = torch.empty((bs, 0), dtype=torch.int64, device=dev)
        sel = torch.zeros((bs, dtn - 1), dtype=torch.int64, device=dev)
        # Host sanity: a FULL_MASK buffer below bs*dtn*dtn must be rejected.
        tiny = torch.zeros(bs * dtn, dtype=torch.bool, device=dev)
        with self.assertRaises(RuntimeError):
            _run_tree(empty, sel, seq, (1, 1, dtn), FULL_MASK, tiny)
        mask, pos, *_ = _run_tree(empty, sel, seq, (1, 1, dtn), FULL_MASK)
        torch.cuda.synchronize()
        self.assertTrue(mask.numel() == need and need > 2**31)
        # Prefix columns are pre-filled True; depth == 1 marks the root column
        # plus each node's own column in its tree block.
        self.assertEqual(int(mask.sum()), int(seq.sum()) * dtn + bs * (2 * dtn - 1))
        tail = mask[(bs - 1) * dtn * (seq_len + dtn) :].view(dtn, seq_len + dtn)
        self.assertTrue(tail[:, :seq_len].all())
        self.assertTrue(torch.equal(tail[:, seq_len:], _depth_one_mask(dtn, dev)))
        rows = pos.view(bs, dtn)
        self.assertTrue((rows[:, 0] == seq_len).all())
        self.assertTrue((rows[:, 1:] == seq_len + 1).all())


if __name__ == "__main__":
    unittest.main()
