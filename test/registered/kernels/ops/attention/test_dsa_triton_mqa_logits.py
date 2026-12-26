"""The Triton DSA indexer MQA logits (``--dsa-paged-mqa-logits-backend triton``).

DeepGEMM's kernels need SM90, so the references here are a float64 evaluation of
the formula and a float32 torch evaluation, both from the decoded e4m3 values.
The kernels read raw bytes, so this runs on any CUDA GPU from SM80.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa.triton_mqa_logits import (
    triton_fp8_mqa_logits,
    triton_fp8_paged_mqa_logits,
)
from sglang.srt.layers.attention.dsa import paged_mqa_logits_backend as backend_mod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
HEADS, DIM, BLOCK = 32, 128, 64


def _e4m3(shape, g, scale=40.0):
    x = torch.randn(shape, device="cuda", generator=g) * scale
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def _logits_f64(q, k, k_scale, w):
    """q [n, H, D], k [R, D], k_scale [R], w [n, H] -> [n, R] in float64."""
    s = torch.einsum("nhd,rd->nhr", q.double(), k.double()).relu()
    return (s * w.double()[:, :, None]).sum(1) * k_scale.double()[None]


def _paged_case(rows, pages, table_cols, max_len, seed, table_width=None):
    """A random index-K cache and page tables. ``table_width > table_cols`` gives a
    sliced, non-contiguous table; unused entries are -1."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    raw = torch.zeros(pages, BLOCK * (DIM + 4), dtype=torch.uint8, device="cuda")
    k = _e4m3((pages, BLOCK, DIM), g)
    scale = torch.rand(pages, BLOCK, device="cuda", generator=g) * 1e-3
    raw[:, : BLOCK * DIM] = k.view(torch.uint8).view(pages, BLOCK * DIM)
    raw[:, BLOCK * DIM :] = scale.view(torch.uint8).view(pages, BLOCK * 4)
    cache = raw.view(pages, BLOCK, 1, DIM + 4).view(torch.float8_e4m3fn)
    full = torch.randint(
        0,
        pages,
        (rows, table_width or table_cols),
        device="cuda",
        generator=g,
        dtype=torch.int32,
    )
    full[:, table_cols:] = -1
    tables = full[:, :table_cols]
    lens = torch.randint(
        0, max_len + 1, (rows,), device="cuda", generator=g, dtype=torch.int32
    )
    lens[0] = 0
    lens[-1] = max_len
    q = _e4m3((rows, 1, HEADS, DIM), g)
    w = torch.randn(rows, HEADS, device="cuda", generator=g) * 1e-3
    return q, cache, w, lens, tables, k, scale


def _ragged_case(segments, kpool, seed):
    """Causal chunked prefill over several requests: ``segments`` is a list of
    (prefix_tokens, chunk_tokens). The keys are the requests' pooled histories laid
    end to end; query token p of a request sees that request's pooled keys
    [segment_start, segment_start + (p + 1) // kpool)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    starts, ends, base = [], [], 0
    for prefix, chunk in segments:
        p = torch.arange(prefix, prefix + chunk, device="cuda")
        starts.append(torch.full((chunk,), base, device="cuda"))
        ends.append(base + (p + 1) // kpool)
        base += (prefix + chunk) // kpool
    starts = torch.cat(starts).to(torch.int32)
    ends = torch.cat(ends).to(torch.int32)
    q = _e4m3((starts.numel(), HEADS, DIM), g)
    k = _e4m3((base, DIM), g)
    k_scale = torch.rand(base, device="cuda", generator=g) * 1e-3
    w = torch.randn(starts.numel(), HEADS, device="cuda", generator=g) * 1e-3
    return q, k, k_scale, w, starts, ends


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestTritonPagedMqaLogits(CustomTestCase):
    def test_matches_reference(self):
        # A page table as wide as a long context with real lengths far shorter,
        # a zero-length row, a full-length row and a sliced table.
        for rows, cols, max_len in (
            (6, 7, 7 * 64),
            (84, 1024, 3000),
            (96, 1024, 9000),
            (2, 300, 300 * 64),
        ):
            with self.subTest(rows=rows, cols=cols, max_len=max_len):
                q, cache, w, lens, tables, k, scale = _paged_case(
                    rows, 4096, cols, max_len, seed=rows + cols, table_width=cols + 5
                )
                got = triton_fp8_paged_mqa_logits(
                    q, cache, w, lens[:, None], tables, cols * BLOCK
                )
                self.assertEqual(got.shape, (rows, cols * BLOCK))
                pos = torch.arange(cols * BLOCK, device="cuda")[None]
                self.assertTrue((got[pos >= lens[:, None]] == 0).all())
                for b in (1, rows // 2, rows - 1):
                    n = int(lens[b])
                    if n == 0:
                        continue
                    page_ids = tables[b].clamp(min=0).long()
                    ref = _logits_f64(
                        q[b].float(),
                        k[page_ids].reshape(-1, DIM).float(),
                        scale[page_ids].reshape(-1),
                        w[b : b + 1],
                    )[0, :n]
                    torch.testing.assert_close(
                        got[b, :n], ref.float(), rtol=1e-4, atol=1e-6
                    )

    def test_empty_batch_and_table(self):
        q, cache, w, lens, tables, _, _ = _paged_case(4, 16, 5, 200, seed=3)
        out = triton_fp8_paged_mqa_logits(q[:0], cache, w[:0], lens[:0], tables[:0], 64)
        self.assertEqual(out.shape, (0, 64))
        out = triton_fp8_paged_mqa_logits(q, cache, w, lens, tables[:, :0], 64)
        self.assertEqual(out.shape, (4, 64))
        self.assertTrue((out == 0).all())

    def test_cuda_graph_replay_follows_new_lengths(self):
        # Decode graphs are captured once at the widest shapes; a replay must
        # follow the lengths written into the captured tensor.
        q, cache, w, lens, tables, _, _ = _paged_case(4, 16, 5, 5 * 64, seed=7)
        lens_buf = torch.full((4, 1), 200, dtype=torch.int32, device="cuda")
        eager = triton_fp8_paged_mqa_logits(q, cache, w, lens_buf, tables, 5 * 64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = triton_fp8_paged_mqa_logits(q, cache, w, lens_buf, tables, 5 * 64)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))
        lens_buf.copy_(lens[:, None])
        graph.replay()
        torch.cuda.synchronize()
        want = triton_fp8_paged_mqa_logits(q, cache, w, lens[:, None], tables, 5 * 64)
        self.assertTrue(torch.equal(out, want))


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestTritonRaggedMqaLogits(CustomTestCase):
    def _check(self, q, k, k_scale, w, starts, ends):
        got = triton_fp8_mqa_logits(q, k, k_scale, w, starts, ends)
        self.assertEqual(got.shape, (q.shape[0], k.shape[0]))
        self.assertEqual(got.stride(0) % 4, 0)  # topk_v2 needs an aligned stride
        pos = torch.arange(k.shape[0], device="cuda")[None]
        valid = (pos >= starts[:, None]) & (pos < ends[:, None])
        self.assertTrue((got[~valid] == float("-inf")).all())
        want = _logits_f64(q.float(), k.float(), k_scale, w).float()
        torch.testing.assert_close(got[valid], want[valid], rtol=1e-4, atol=1e-6)
        return got

    def test_matches_reference(self):
        for segments in (
            [(0, 37)],  # rows not a multiple of ROWS, keys under one tile
            [(0, 2048)],  # a first chunk
            [(4096, 1024)],  # a later chunk: keys beyond the chunk's own
            [(0, 500), (1500, 333), (0, 5), (3000, 610)],  # mixed batch
        ):
            with self.subTest(segments=segments):
                self._check(
                    *_ragged_case(
                        segments, kpool=4, seed=len(segments) + segments[0][1]
                    )
                )

    def test_edges(self):
        # Empty ranges, ranges ending on a tile edge and on the last key.
        g = torch.Generator(device="cuda").manual_seed(11)
        n, keys = 9, 1100
        q = _e4m3((n, HEADS, DIM), g)
        k = _e4m3((keys, DIM), g)
        k_scale = torch.rand(keys, device="cuda", generator=g) * 1e-3
        w = torch.randn(n, HEADS, device="cuda", generator=g) * 1e-3
        starts = torch.tensor(
            [0, 5, 64, 0, 1024, 1099, 300, 0, 7], dtype=torch.int32, device="cuda"
        )
        ends = torch.tensor(
            [0, 5, 128, 1100, 1100, 1100, 1024, 1, 1030],
            dtype=torch.int32,
            device="cuda",
        )
        got = self._check(q, k, k_scale, w, starts, ends)
        self.assertTrue((got[:2] == float("-inf")).all())  # empty rows

    def test_empty(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        q = _e4m3((3, HEADS, DIM), g)
        k = _e4m3((10, DIM), g)
        k_scale = torch.ones(10, device="cuda")
        w = torch.ones(3, HEADS, device="cuda")
        z = torch.zeros(3, dtype=torch.int32, device="cuda")
        self.assertEqual(
            triton_fp8_mqa_logits(q[:0], k, k_scale, w[:0], z[:0], z[:0]).shape,
            (0, 10),
        )
        self.assertEqual(
            triton_fp8_mqa_logits(q, k[:0], k_scale[:0], w, z, z).shape, (3, 0)
        )


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestKpoolIndexerRaggedDispatch(CustomTestCase):
    def test_ragged_logits_use_triton_when_selected(self):
        from sglang.srt.layers.attention.dsa import dsa_indexer_kpool

        q, k, k_scale, w, starts, ends = _ragged_case([(0, 37)], kpool=4, seed=5)
        with (
            patch.object(dsa_indexer_kpool, "use_triton_mqa_logits", return_value=True),
            patch.object(dsa_indexer_kpool, "is_hip", return_value=False),
        ):
            got = dsa_indexer_kpool.IndexerKPool._fp8_mqa_logits(
                q, k, k_scale, w, starts, ends, clean_logits=False
            )
        want = triton_fp8_mqa_logits(q, k, k_scale, w, starts, ends)
        self.assertTrue(torch.equal(got, want))


class TestTritonBackendResolve(CustomTestCase):
    def _resolve(self, value, *, hip=False, below_sm90=False):
        with (
            patch.object(backend_mod, "is_hip", return_value=hip),
            patch.object(backend_mod, "_cuda_below_sm90", return_value=below_sm90),
        ):
            return DSAPagedMQALogitsBackend.resolve(value)

    def test_explicit_triton(self):
        backend = self._resolve("triton")
        self.assertTrue(backend.is_triton())
        self.assertFalse(backend.is_aiter() or backend.is_cutedsl())

    def test_auto_keeps_deepgemm_from_sm90(self):
        self.assertEqual(self._resolve("auto"), DSAPagedMQALogitsBackend.DEEPGEMM)
        self.assertEqual(
            self._resolve("deepgemm", below_sm90=True),
            DSAPagedMQALogitsBackend.DEEPGEMM,
        )

    def test_auto_picks_triton_below_sm90(self):
        self.assertTrue(self._resolve("auto", below_sm90=True).is_triton())

    def test_rocm_refuses_triton(self):
        with self.assertRaises(ValueError):
            self._resolve("triton", hip=True)


if __name__ == "__main__":
    unittest.main()
