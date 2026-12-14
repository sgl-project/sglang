"""gfx950 DSA top-k v2 through DSATopKBackend.topk_transform.

A k-pool model's HIP default turns SGLANG_OPT_USE_TOPK_V2 on, so besides the
k-pool top-k its short-sequence path takes the generic v2 PAGED (decode and
verify) and RAGGED (extend) branches. page_table_1 is None here, which the
legacy branches assert on, so a pass means v2 served the call.

The k-pool top-k itself goes through topk_from_pooled_history_logits; its
planned kernel takes the split entry only under the kpool_topk_split capture.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import topk as topk_ops
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    topk_from_pooled_history_logits,
)
from sglang.srt.layers.attention.graph_variants import (
    KPOOL_TOPK_ONE_BLOCK,
    KPOOL_TOPK_SPLIT,
)
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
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


class _EntrySpy:
    """The top-k v2 JIT module, recording the entry points it hands out."""

    def __init__(self, module):
        self._module = module
        self.entries = []

    def __getattr__(self, name):
        self.entries.append(name)
        return getattr(self._module, name)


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

    @torch.no_grad()
    def test_kpool_split_only_under_its_capture_label(self):
        """Only the long-context verify graph's capture may launch the split
        k-pool top-k, and only on the planned kernel; every other capture, eager
        runs and the ragged kernel keep one block per row."""
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        kpool, groups, width = 4, TOPK // 4, 262144
        # One request's six verify rows at 600K tokens, padded to eight.
        seq = [600001 + j for j in range(6)]
        pools = [s // kpool for s in seq]
        scores = torch.stack(
            [torch.randperm(width, device="cuda") for _ in seq]
        ).float()
        pool_lens = torch.tensor(pools, dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor(seq, dtype=torch.int32, device="cuda")
        plan = plan_topk_v2(pool_lens)
        torch.cuda.synchronize()
        spy = _EntrySpy(topk_ops._jit_topk_v2_module())

        split, one_block, ragged = (
            "topk_transform_kpool_split",
            "topk_transform_kpool",
            "topk_transform_kpool_ragged",
        )
        for label, planned, entry in (
            (KPOOL_TOPK_SPLIT, True, split),
            (KPOOL_TOPK_ONE_BLOCK, True, one_block),
            (None, True, one_block),
            (KPOOL_TOPK_SPLIT, False, ragged),
        ):
            with self.subTest(label=label, planned=planned):
                spy.entries.clear()
                _set_capture_attention_variant(label)
                try:
                    with (
                        envs.SGLANG_OPT_USE_TOPK_V2.override(True),
                        patch.object(topk_ops, "_jit_topk_v2_module", return_value=spy),
                    ):
                        out = topk_from_pooled_history_logits(
                            logits=scores.clone(),
                            group_lengths=pool_lens,
                            kpool=kpool,
                            topk=TOPK,
                            seq_lens=seq_lens,
                            out_rows=8,
                            topk_v2_plan=plan if planned else None,
                        )
                        torch.cuda.synchronize()
                finally:
                    _set_capture_attention_variant(None)
                self.assertEqual(spy.entries, [entry])
                out = out.cpu()
                self.assertEqual(out.shape, (8, TOPK + kpool - 1))
                self.assertTrue((out[6:] == -1).all())
                for row, (n, s) in enumerate(zip(pools, seq)):
                    want = torch.topk(scores[row, :n], groups).indices.cpu()
                    want = (want[:, None] * kpool + torch.arange(kpool)).flatten()
                    self.assertEqual(
                        sorted(out[row, :TOPK].tolist()),
                        sorted(want.tolist()),
                        f"row {row}",
                    )
                    tail = list(range(n * kpool, s))
                    tail += [-1] * (kpool - 1 - len(tail))
                    self.assertEqual(out[row, TOPK:].tolist(), tail, f"row {row}")


if __name__ == "__main__":
    unittest.main()
