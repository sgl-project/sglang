import unittest
from types import SimpleNamespace

import torch
from sglang.srt.hardware_backend.npu.speculative import build_compact_chain_tree
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestCompactChainVerify(unittest.TestCase):
    def test_prefix_independent_causal_layout(self):
        for width in (5, 6):
            for prefixes in ([127], [1, 65, 65536, 131072]):
                with self.subTest(width=width, prefixes=prefixes):
                    bs = len(prefixes)
                    tokens = torch.arange(bs * width).view(bs, width)
                    mask, positions, indices, children, siblings, flat_tokens = (
                        build_compact_chain_tree(
                            tokens[:, 0].int(),
                            tokens[:, 1:],
                            torch.tensor(prefixes, dtype=torch.int32),
                        )
                    )
                    torch.testing.assert_close(flat_tokens, tokens.flatten())
                    self.assertEqual(
                        positions.view(bs, width).tolist(),
                        [list(range(prefix, prefix + width)) for prefix in prefixes],
                    )
                    torch.testing.assert_close(indices, tokens)
                    self.assertEqual(
                        children.tolist(), [list(range(1, width)) + [-1]] * bs
                    )
                    self.assertEqual(siblings.tolist(), [[-1] * width] * bs)
                    self.assertEqual(mask.dtype, torch.bool)
                    self.assertEqual(mask.numel(), bs * width**2)
                    for req_mask in mask.view(bs, width, width):
                        torch.testing.assert_close(
                            req_mask, torch.ones(width, width, dtype=torch.bool).tril()
                        )

    def test_ascend_full_mask_and_greedy_parity(self):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            self.skipTest("requires torch_npu")
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("requires Ascend hardware")

        from sglang.kernels.ops.speculative.spec_tree import (
            TreeMaskMode,
            verify_tree_greedy_func,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input

        backend = SimpleNamespace(verify_mask=None, supports_compact_chain_verify=True)
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=backend,
                server_args=SimpleNamespace(enable_two_batch_overlap=False),
            )
        )
        for width in (5, 6):
            bs = width
            prefixes = [63, 64, 65, 4096, 16384, 65536][:bs]
            candidates = torch.arange(10, 10 + bs * width).view(bs, width)
            expected_lens = torch.arange(1, width + 1, dtype=torch.int32)
            selected = torch.arange(width - 1, device="npu").repeat(bs, 1)
            parents = torch.arange(-1, width - 2, device="npu").repeat(bs, 1)
            for _ in range(3):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    seq_lens=torch.tensor(prefixes, dtype=torch.int64, device="npu"),
                    seq_lens_sum=sum(prefixes),
                )
                draft_input = SimpleNamespace(bonus_tokens=candidates[:, 0].to("npu"))

                trees = []
                for use_compact in (False, True):
                    backend.supports_compact_chain_verify = use_compact
                    trees.append(
                        build_eagle_verify_input(
                            batch,
                            draft_input,
                            parents,
                            selected,
                            candidates[:, 1:].to("npu"),
                            None,
                            target_worker=worker,
                            topk=1,
                            num_steps=width - 1,
                            num_draft_tokens=width,
                            tree_mask_mode=TreeMaskMode.FULL_MASK,
                            device="npu",
                        )
                    )

                ref, compact = trees
                self.assertTrue(compact.compact_chain_mask)
                self.assertFalse(ref.compact_chain_mask)
                for field in (
                    "draft_token",
                    "positions",
                    "retrieve_index",
                    "retrieve_next_token",
                    "retrieve_next_sibling",
                ):
                    torch.testing.assert_close(
                        getattr(compact, field), getattr(ref, field)
                    )
                offset = 0
                for row, prefix in enumerate(prefixes):
                    span = width * (prefix + width)
                    ref_rows = ref.custom_mask[offset : offset + span].view(width, -1)
                    torch.testing.assert_close(
                        compact.custom_mask.view(bs, width, width)[row],
                        ref_rows[:, prefix:].contiguous(),
                    )
                    offset += span

                # Each row rejects after a different number of matches. The
                # bonus is EOS, including at the end of a fully accepted chain.
                eos = 2
                target = torch.cat([candidates[:, 1:], torch.full((bs, 1), eos)], dim=1)
                target[torch.arange(bs), expected_lens.long() - 1] = eos

                outputs = []
                for tree in trees:
                    predicts = torch.full(
                        (bs * width,), -1, device="npu", dtype=torch.int32
                    )
                    indices = torch.full(
                        (bs, width), -1, device="npu", dtype=torch.int32
                    )
                    lengths = torch.empty((bs,), device="npu", dtype=torch.int32)
                    verify_tree_greedy_func(
                        predicts,
                        indices,
                        lengths,
                        tree.draft_token.view(bs, width),
                        tree.retrieve_index,
                        tree.retrieve_next_token,
                        tree.retrieve_next_sibling,
                        target.to("npu"),
                    )
                    outputs.append((predicts.cpu(), indices.cpu(), lengths.cpu()))

                expected, got = outputs
                torch.testing.assert_close(got, expected)
                predicts, indices, num_correct_drafts = got
                torch.testing.assert_close(num_correct_drafts + 1, expected_lens)
                last = indices[torch.arange(bs), expected_lens.long() - 1].long()
                self.assertEqual(predicts[last].tolist(), [eos] * bs)
                prefixes = [p + n for p, n in zip(prefixes, expected_lens.tolist())]
                candidates += bs * width


if __name__ == "__main__":
    unittest.main()
