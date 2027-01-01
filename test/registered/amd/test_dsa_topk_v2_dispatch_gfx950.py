"""gfx950 DSA top-k v2 through DSATopKBackend.topk_transform.

A k-pool model's HIP default turns SGLANG_OPT_USE_TOPK_V2 on, so besides the
k-pool top-k its short-sequence path takes the generic v2 PAGED (decode and
verify) and RAGGED (extend) branches. page_table_1 is None here, which the
legacy branches assert on, so a pass means v2 served the call.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

TOPK, PAGE = 2048, 64
# around top-k, the k-pool short-sequence bound (top-k * 4) and v2's 8192 / 16384 levels
LENS = [0, 1, 100, 2047, 2048, 2049, 5000, 8191, 8193, 16385, 20000]


def _distinct_scores(lens):
    width = (max(lens) + 63) // 64 * 64
    return torch.stack([torch.randperm(width, device="cuda") for _ in lens]).float()


def _top_positions(scores, lens):
    return [
        torch.topk(scores[r, :n], min(n, TOPK)).indices.tolist() if n else []
        for r, n in enumerate(lens)
    ]


def _transform(scores, lens, method, attn_metadata, **kwargs):
    with (
        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
    ):
        return DSATopKBackend.SGL_KERNEL.topk_transform(
            logits=scores,
            lengths=torch.tensor(lens, dtype=torch.int32, device="cuda"),
            topk=TOPK,
            topk_transform_method=method,
            attn_metadata=attn_metadata,
            **kwargs,
        )


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestDsaTopkV2DispatchGfx950(CustomTestCase):
    def _assert_rows(self, out, want):
        self.assertEqual(out.shape, (len(want), TOPK))
        for r, slots in enumerate(want):
            got = out[r].tolist()
            self.assertEqual(
                sorted(v for v in got if v >= 0), sorted(slots), f"row {r}"
            )
            self.assertEqual(got.count(-1), TOPK - len(slots), f"row {r}")

    @torch.no_grad()
    def test_paged(self):
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        torch.manual_seed(0)
        scores = _distinct_scores(LENS)
        pages = scores.shape[1] // PAGE
        page_table = (
            torch.randperm(len(LENS) * pages, device="cuda")
            .view(len(LENS), pages)
            .int()
        )
        lens = torch.tensor(LENS, dtype=torch.int32, device="cuda")
        attn_metadata = SimpleNamespace(
            real_page_table=page_table,
            page_size=PAGE,
            topk_v2_plan=plan_topk_v2(lens),
            page_table_1=None,
        )
        out = _transform(
            scores.clone(),
            LENS,
            TopkTransformMethod.PAGED,
            attn_metadata,
            cu_seqlens_q_topk=torch.arange(
                len(LENS) + 1, dtype=torch.int32, device="cuda"
            ),
        )
        table = page_table.tolist()
        want = [
            [table[r][p // PAGE] * PAGE + p % PAGE for p in row]
            for r, row in enumerate(_top_positions(scores, LENS))
        ]
        self._assert_rows(out, want)

    @torch.no_grad()
    def test_ragged(self):
        torch.manual_seed(1)
        scores = _distinct_scores(LENS)
        bases = [0]
        for n in LENS[:-1]:
            bases.append(bases[-1] + n)
        out = _transform(
            scores.clone(),
            LENS,
            TopkTransformMethod.RAGGED,
            SimpleNamespace(page_table_1=None),
            topk_indices_offset=torch.tensor(bases, dtype=torch.int32, device="cuda"),
        )
        want = [
            [p + bases[r] for p in row]
            for r, row in enumerate(_top_positions(scores, LENS))
        ]
        self._assert_rows(out, want)

    @torch.no_grad()
    def test_short_sequence_zero_scores(self):
        """IndexerKPool._full_topk_for_short_sequence: all-zero scores, top-k wide."""
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        lens = [0, 1, 64, 1000, 2047, 2048]
        scores = torch.zeros(len(lens), TOPK, device="cuda")
        page_table = torch.arange(
            len(lens) * (TOPK // PAGE), dtype=torch.int32, device="cuda"
        ).view(len(lens), -1)
        lens_t = torch.tensor(lens, dtype=torch.int32, device="cuda")
        out = _transform(
            scores,
            lens,
            TopkTransformMethod.PAGED,
            SimpleNamespace(
                real_page_table=page_table,
                page_size=PAGE,
                topk_v2_plan=plan_topk_v2(lens_t),
                page_table_1=None,
            ),
            cu_seqlens_q_topk=torch.arange(
                len(lens) + 1, dtype=torch.int32, device="cuda"
            ),
        )
        self._assert_rows(
            out, [list(range(r * TOPK, r * TOPK + n)) for r, n in enumerate(lens)]
        )


if __name__ == "__main__":
    unittest.main()
