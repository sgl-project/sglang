"""Single-GPU check of the decode indexer's top-k in attention order
(``SGLANG_MINIMAX_M3_TOPK_ROW_LAYOUT``, SM100 only).

The reference is the MSA-v1 top-k on the same ``[head, query, page]`` scores
followed by the permute to ``[query, head, 16]`` that the attention plan's
strided copy does. The ids must be equal in every slot, for the three kernel
families (16 pages or fewer, one warp per row, one CTA per row) and for rows
whose own page count is far below the launch's. Needs the MSA-v1 package.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEADS = 4


def _sm100() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import inference.msa_v1  # noqa: F401 - the reference selection
    except ImportError:
        return False
    return True


def _reference(scores, lengths):
    from inference.msa_v1.indexer._common.topk_select.interface import _topk_select

    heads, queries, pages = scores.shape
    out = torch.empty(heads * queries, 16, dtype=torch.int32, device=scores.device)
    # compact_grid only drops idle CTAs; the ids are the same either way.
    for compact in (False, True):
        _topk_select(scores.view(-1, pages), lengths, out=out, compact_grid=compact)
    return out.view(heads, queries, 16).permute(1, 0, 2).contiguous()


@unittest.skipUnless(_sm100(), "needs an SM100 GPU and the MSA-v1 package")
class TestMsaTopkRows(unittest.TestCase):
    def _check(self, queries, pages, seed, spread):
        from sglang.kernels.ops.attention.minimax_msa_topk_rows import msa_topk_rows

        dev = torch.device("cuda")
        gen = torch.Generator(device=dev).manual_seed(seed)
        scores = torch.randn(HEADS, queries, pages, device=dev, generator=gen)
        if spread == "ties":
            # Few distinct values: the key's id half decides.
            scores = torch.round(scores * 2)
        elif spread == "wide":
            scores = scores * 1e4
        lengths = torch.randint(
            1, pages + 1, (HEADS * queries,), device=dev, generator=gen
        ).to(torch.int32)
        lengths[0] = pages
        lengths[-1] = 1
        if lengths.numel() > 4:
            lengths[1] = min(pages, 16)
            lengths[2] = min(pages, 17)
        want = _reference(scores, lengths)
        got = torch.full((queries, HEADS, 16), -7, dtype=torch.int32, device=dev)
        msa_topk_rows(scores, lengths, got)
        torch.cuda.synchronize()
        differing = int((got != want).sum().item())
        self.assertEqual(
            differing, 0, f"queries={queries} pages={pages} {spread} seed={seed}"
        )

    def test_matches_msa_topk(self):
        cases = 0
        for pages in (1, 9, 16, 17, 33, 100, 257, 258, 700, 2049, 6000, 9000, 16384):
            for queries in (1, 3, 8, 96, 128, 200):
                if pages > 6000 and queries > 96:
                    continue
                for spread in ("normal", "ties", "wide"):
                    self._check(queries, pages, 1000 + cases, spread)
                    cases += 1
        self.assertGreater(cases, 150)


if __name__ == "__main__":
    unittest.main()
