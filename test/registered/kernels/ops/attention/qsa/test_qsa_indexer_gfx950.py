"""gfx950 Gluon QSA indexer through ``QSAIndexer.select_decode_tokens``.

``QSAIndexer`` takes the ported gfx950 Gluon block scorer and radix top-k in
``kernels/ops/attention/qsa_indexer_gluon_gfx950.py`` for decode rows under ``SGLANG_ROCM_GFX950_QSA_INDEXER``.
Each case checks the same block selection as the in-tree scorer and top-k on the same inputs.
"""

import unittest

import torch
import triton
from packaging.version import Version

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()
_HAS_TRITON_38 = Version(triton.__version__) >= Version("3.8")
# Qwen3.8-Flash-Next indexer: 4 index heads of 128, top-512 compressed blocks of 4 tokens,
# 16 compressed rows per KV page; decode queries arrive padded to 16 heads on gfx950.
_HEADS, _DIM, _PAGE, _TOPK, _RATIO, _PADDED_HEADS = 4, 128, 16, 512, 4, 16


class _IndexerStub:
    """Decode-path attrs only; skips QSAIndexer.__init__ (config/RoPE/Linear)."""

    select_decode_tokens = qsa_indexer.QSAIndexer.select_decode_tokens
    _gfx950_select_decode_blocks = qsa_indexer.QSAIndexer._gfx950_select_decode_blocks

    def __init__(self):
        self.index_n_heads = _HEADS
        self.block_topk = _TOPK
        self.compress_ratio = _RATIO
        self.token_topk = _TOPK * _RATIO


def _indexer():
    return _IndexerStub()


def _decode_inputs(requests, rows_per_request, max_blocks, seed, base=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages = -(-max_blocks // _PAGE)
    rows = requests * rows_per_request
    page_ids = torch.randperm(requests * pages + 1, generator=gen, device="cuda")
    request_pages = page_ids[: requests * pages].view(requests, pages).to(torch.int32)
    cache = torch.randn(
        requests * pages + 1, _PAGE, 1, _DIM, generator=gen, device="cuda"
    ).to(torch.bfloat16)
    q = torch.zeros(rows, _PADDED_HEADS, _DIM, device="cuda", dtype=torch.bfloat16)
    q[:, :_HEADS] = torch.randn(rows, _HEADS, _DIM, generator=gen, device="cuda")
    # The verify rows of a request see one more compressed block each, at most.
    if base is None:
        base = torch.randint(
            1,
            max_blocks - rows_per_request + 2,
            (requests,),
            generator=gen,
            device="cuda",
        )
    else:
        base = torch.tensor(base, device="cuda")
    step = torch.arange(rows_per_request, device="cuda").repeat(requests)
    lengths = (base.repeat_interleave(rows_per_request) + step).to(torch.int32)
    page_table = request_pages.repeat_interleave(rows_per_request, dim=0)
    positions = lengths.long() * _RATIO - 1
    return q, cache, page_table.contiguous(), lengths, pages * _PAGE, positions


def _select(enabled, inputs, rows_per_request):
    q, cache, page_table, lengths, max_len, positions = inputs
    qsa_indexer._gfx950_indexer_enabled.cache_clear()
    with envs.SGLANG_ROCM_GFX950_QSA_INDEXER.override(enabled):
        return _indexer().select_decode_tokens(
            q,
            cache,
            page_table,
            lengths,
            max_len,
            positions,
            lengths * _RATIO,
            defer_expansion=True,
            rows_per_request=rows_per_request,
        )


@unittest.skipUnless(_ON_GFX950 and _HAS_TRITON_38, "gfx950 and Triton 3.8 required")
class TestQSAIndexerGfx950(CustomTestCase):
    def tearDown(self):
        qsa_indexer._gfx950_indexer_enabled.cache_clear()

    def _assert_same_blocks(
        self, requests, rows_per_request, max_blocks, seed, base=None
    ):
        inputs = _decode_inputs(requests, rows_per_request, max_blocks, seed, base)
        actual = _select(True, inputs, rows_per_request)
        self._assert_in_tree_blocks(actual, inputs, rows_per_request)

    def _assert_in_tree_blocks(self, actual, inputs, rows_per_request):
        expected = _select(False, inputs, rows_per_request)
        self.assertEqual(actual.shape, expected.shape)
        lengths = inputs[3].tolist()
        for row, length in enumerate(lengths):
            chosen = actual[row][actual[row] >= 0].tolist()
            self.assertEqual(len(chosen), min(length, _TOPK))
            self.assertEqual(sorted(chosen), chosen, "blocks must be in column order")
            self.assertEqual(
                set(chosen), set(expected[row][expected[row] >= 0].tolist())
            )

    def test_verify_rows_select_the_in_tree_blocks(self):
        self._assert_same_blocks(
            requests=8, rows_per_request=4, max_blocks=5000, seed=0
        )

    def test_draft_rows_select_the_in_tree_blocks(self):
        self._assert_same_blocks(
            requests=16, rows_per_request=1, max_blocks=5000, seed=1
        )

    def test_rows_within_topk_select_every_block(self):
        self._assert_same_blocks(requests=6, rows_per_request=4, max_blocks=400, seed=2)

    def test_lengths_around_topk_select_the_in_tree_blocks(self):
        base = [0, 1, 511, 512, 513]
        self._assert_same_blocks(
            requests=5, rows_per_request=1, max_blocks=528, seed=3, base=base
        )

    def test_verify_group_that_crosses_topk_selects_the_in_tree_blocks(self):
        # The rows of the second request have 511, 512, 513, and 514 blocks.
        self._assert_same_blocks(
            requests=3, rows_per_request=4, max_blocks=2000, seed=4, base=[7, 511, 1500]
        )

    def test_graph_captured_with_short_rows_replays_long_rows(self):
        inputs = _decode_inputs(
            requests=3, rows_per_request=4, max_blocks=2000, seed=5, base=[1, 100, 508]
        )
        _select(True, inputs, rows_per_request=4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = _select(True, inputs, rows_per_request=4)
        lengths = inputs[3]
        for added_blocks in (0, 4, 1400):
            lengths += added_blocks
            graph.replay()
            self._assert_in_tree_blocks(actual, inputs, rows_per_request=4)


class TestQSAIndexerGfx950Switch(CustomTestCase):
    def tearDown(self):
        qsa_indexer._gfx950_indexer_enabled.cache_clear()

    def test_switch_off_keeps_the_in_tree_indexer(self):
        qsa_indexer._gfx950_indexer_enabled.cache_clear()
        with envs.SGLANG_ROCM_GFX950_QSA_INDEXER.override(False):
            self.assertFalse(qsa_indexer._gfx950_indexer_enabled())


if __name__ == "__main__":
    unittest.main()
