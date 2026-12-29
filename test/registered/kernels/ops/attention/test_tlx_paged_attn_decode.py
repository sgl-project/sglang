"""Vendored gfx950 paged_attention_decode against an FP32 reference, with and without the folded norm-gate.

The kernel uses TLX primitives, so it runs only where Triton has the uTLX plugin (or on fbtriton)."""

import importlib.util
import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HQ, HK, D, PAGE = 16, 2, 64, 16
CONTEXT, MAX_CONTEXT, EPS = 3000, 8192, 1e-6


def _has_tlx() -> bool:
    try:
        return importlib.util.find_spec("triton.language.extra.tlx") is not None
    except ModuleNotFoundError:
        return False


def _reference(q, kc, vc, bt, window, gate, context=CONTEXT):
    rows, d = q.shape[0], kc.shape[-1]
    lo = max(0, context - window) if window else 0
    pages = bt[:rows, : (context + PAGE - 1) // PAGE].long()
    k = kc[pages].float().reshape(rows, -1, HK, d)[:, lo:context]
    v = vc[pages].float().reshape(rows, -1, HK, d)[:, lo:context]
    qf = q.float().view(rows, HK, HQ // HK, d)
    p = torch.softmax(torch.einsum("bgqd,bkgd->bgqk", qf, k) * d**-0.5, dim=-1)
    o = torch.einsum("bgqk,bkgd->bgqd", p, v).reshape(rows, HQ, d)
    if gate is not None:
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
        o = o * torch.sigmoid(gate.float()).view(rows, HQ, d)
    return o.reshape(rows, HQ * d)


def _inputs(rows, d, pages, table_pages, g):
    """FP8 caches of ``rows * pages`` blocks, a ``[rows + 4, table_pages]`` page table over them, and a BF16 query."""
    if isinstance(g, int):
        g = torch.Generator(device="cuda").manual_seed(g)
    blocks = rows * pages
    kc, vc = (
        (torch.randn(blocks, PAGE, HK, d, device="cuda", generator=g) * 0.5).to(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    )
    # CUDA-graph decode passes the whole page-table buffer: more rows than the batch.
    bt = torch.zeros(rows + 4, table_pages, dtype=torch.int32, device="cuda")
    perm = torch.randperm(blocks, device="cuda", generator=g)
    bt[:rows, :pages] = perm.to(torch.int32).view(rows, pages)
    q = torch.randn(rows, HQ * d, device="cuda", dtype=torch.bfloat16, generator=g)
    return kc, vc, bt, q


def _decode(q, kc, vc, bt, seq, window, max_context, gate=None, out=None):
    from sglang.kernels.ops.attention.tlx import paged_attention_decode

    rows, d = q.shape[0], kc.shape[-1]
    one = torch.ones(1, device="cuda")
    out = torch.empty_like(q) if out is None else out
    paged_attention_decode(
        q.view(rows, HQ, d), kc, vc, out.view(rows, HQ, d), seq, bt, d**-0.5,
        window, max_context, one, one, out_gate=gate, out_norm_eps=EPS,
    )  # fmt: skip
    return out


def _bf16_close(out, ref) -> bool:
    """Within one BF16 ulp of the largest output (the kernel rounds P and the output to BF16)."""
    err = (out.float() - ref).abs().max().item()
    return err <= 2**-7 * ref.abs().max().item()


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported() and _has_tlx(),
    "gfx950 and Triton with TLX (uTLX or fbtriton)",
)
class TestTlxPagedAttentionDecode(CustomTestCase):
    @torch.inference_mode()
    def test_matches_fp32_reference(self):
        from sglang.kernels.ops.attention.tlx import paged_attention_decode_supported

        pages = (CONTEXT + PAGE - 1) // PAGE
        for rows in (1, 4, 16):
            for window in (2048, 0):
                for norm_gate in (False, True):
                    with self.subTest(rows=rows, window=window, norm_gate=norm_gate):
                        g = torch.Generator(device="cuda").manual_seed(rows)
                        kc, vc, bt, q = _inputs(rows, D, pages, MAX_CONTEXT // PAGE, g)
                        seq = torch.full((rows,), CONTEXT, device="cuda")
                        gate = (
                            torch.randn(
                                rows,
                                HQ * D,
                                device="cuda",
                                dtype=torch.bfloat16,
                                generator=g,
                            )
                            if norm_gate
                            else None
                        )
                        self.assertTrue(
                            paged_attention_decode_supported(
                                q.view(rows, HQ, D), kc, vc, bt
                            )
                        )
                        out = _decode(q, kc, vc, bt, seq, window, MAX_CONTEXT, gate)
                        ref = _reference(q, kc, vc, bt, window, gate)
                        self.assertTrue(_bf16_close(out, ref))

    @torch.inference_mode()
    def test_invisible_nan_values_stay_out(self):
        nan = torch.tensor(float("nan")).to(torch.float8_e4m3fn)
        pages = (CONTEXT + PAGE - 1) // PAGE
        # NaNs in the last page's unused slots, then (with a window) only before the window.
        cases = [
            (d, rows, window, norm_gate, place)
            for d, rows in ((64, 4), (64, 16), (128, 16))
            for window in (2048, 0)
            for norm_gate in ((False, True) if d == 64 else (False,))
            for place in (("tail", "before_window") if window else ("tail",))
        ]
        for d, rows, window, norm_gate, place in cases:
            with self.subTest(
                d=d, rows=rows, window=window, norm_gate=norm_gate, place=place
            ):
                kc, vc, bt, q = _inputs(rows, d, pages, MAX_CONTEXT // PAGE, rows + d)
                for c in (kc, vc):
                    if place == "tail":
                        c[bt[:rows, CONTEXT // PAGE].long(), CONTEXT % PAGE :] = nan
                    else:
                        lo = CONTEXT - window
                        c[bt[:rows, : lo // PAGE].long()] = nan
                        c[bt[:rows, lo // PAGE].long(), : lo % PAGE] = nan
                gate = torch.randn_like(q) if norm_gate else None
                seq = torch.full((rows,), CONTEXT, device="cuda")
                out = _decode(q, kc, vc, bt, seq, window, MAX_CONTEXT, gate)
                ref = _reference(q, kc, vc, bt, window, gate)
                self.assertTrue(torch.isfinite(ref).all())
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(_bf16_close(out, ref))

    @torch.inference_mode()
    def test_eager_workspace_plateaus_over_page_table_widths(self):
        rows, d, widths = 16, 64, range(129, 2049)
        kc, vc, bt, q = _inputs(rows, d, widths[-1], widths[-1], 7)
        out = torch.empty_like(q)
        # The reference's first matmul allocates a BLAS workspace that stays allocated; take it before measuring.
        _reference(q, kc, vc, bt, 0, None, PAGE)
        for window in (2048, 0):
            with self.subTest(window=window):
                live = []
                for w in widths:
                    context = w * PAGE - PAGE // 2
                    seq = torch.full((rows,), context, device="cuda")
                    _decode(q, kc, vc, bt[:, :w], seq, window, w * PAGE, out=out)
                    live.append(torch.cuda.memory_allocated())
                    if w % 256 == 0 or w == widths[0] or w == widths[-1]:
                        ref = _reference(q, kc, vc, bt, window, None, context)
                        self.assertTrue(_bf16_close(out, ref), f"width {w}")
                # Retaining a buffer per width grows by ~1 MiB per width; the shared scratch only grows to the
                # largest plan (16 splits here).
                self.assertLessEqual(live[-1] - live[0], 4 << 20)
                self.assertEqual(live[-1], live[len(live) // 2])

    @torch.inference_mode()
    def test_head_dims_share_one_process(self):
        rows, window = 16, 2048
        pages = (CONTEXT + PAGE - 1) // PAGE
        seq = torch.full((rows,), CONTEXT, device="cuda")
        for order in ((64, 128), (128, 64)):
            for d in order:
                with self.subTest(order=order, d=d):
                    kc, vc, bt, q = _inputs(rows, d, pages, MAX_CONTEXT // PAGE, d)
                    out = _decode(q, kc, vc, bt, seq, window, MAX_CONTEXT)
                    self.assertTrue(
                        _bf16_close(out, _reference(q, kc, vc, bt, window, None))
                    )

    @torch.inference_mode()
    def test_concurrent_streams_match_serialized(self):
        rows, d, window = 16, 64, 2048
        pages = (CONTEXT + PAGE - 1) // PAGE
        kc, vc, bt, q = _inputs(rows, d, pages, MAX_CONTEXT // PAGE, 3)
        vcs = [torch.full_like(vc, c) for c in (0.5, 2.0)]
        seq = torch.full((rows,), CONTEXT, device="cuda")
        expected = [_decode(q, kc, v, bt, seq, window, MAX_CONTEXT) for v in vcs]
        streams = [torch.cuda.Stream() for _ in vcs]
        outs = [torch.empty_like(q) for _ in vcs]
        for _ in range(20):
            # Hold both streams behind one sleep so their launches start together and overlap.
            torch.cuda._sleep(2_000_000)
            for s in streams:
                s.wait_stream(torch.cuda.current_stream())
            for _ in range(4):
                for s, v, o in zip(streams, vcs, outs):
                    with torch.cuda.stream(s):
                        _decode(q, kc, v, bt, seq, window, MAX_CONTEXT, out=o)
            for s in streams:
                torch.cuda.current_stream().wait_stream(s)
            for o, e in zip(outs, expected):
                self.assertTrue(torch.equal(o, e))

    @torch.inference_mode()
    def test_graph_replays_after_eager_scratch_grows(self):
        import sglang.kernels.ops.attention.tlx as tlx_ops

        rows, d, window, width = 4, 64, 0, 64
        context = width * PAGE - 3
        kc, vc, bt, q = _inputs(rows, d, width, width, 11)
        seq = torch.full((rows,), context, device="cuda")
        out = torch.empty_like(q)
        # Capture on a side stream after an eager call there, as the graph runner does.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _decode(q, kc, vc, bt, seq, window, width * PAGE, out=out)
        torch.cuda.current_stream().wait_stream(stream)
        sizes = []
        real = tlx_ops._paged_decode_workspace

        def record(device, shapes):
            ws = real(device, shapes)
            sizes.extend(t.numel() for t in ws or ())
            return ws

        graph = torch.cuda.CUDAGraph()
        with mock.patch.object(tlx_ops, "_paged_decode_workspace", record):
            with torch.cuda.graph(graph, stream=stream):
                _decode(q, kc, vc, bt, seq, window, width * PAGE, out=out)
        self.assertTrue(sizes)
        # A larger eager plan on the capturing stream regrows its scratch; tensors allocated there afterwards take
        # the memory it released, and the replay must not write them.
        big = _inputs(16, 128, 2048, 2048, 12)
        big_seq = torch.full((16,), 2048 * PAGE, device="cuda")
        with torch.cuda.stream(stream):
            _decode(big[3], big[0], big[1], big[2], big_seq, 0, 2048 * PAGE)
            probes = [
                torch.full((n,), float("nan"), device="cuda")
                for n in sizes
                for _ in range(4)
            ]
        torch.cuda.synchronize()
        q.copy_(torch.randn_like(q))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            _bf16_close(out, _reference(q, kc, vc, bt, window, None, context))
        )
        self.assertTrue(all(p.isnan().all().item() for p in probes))


if __name__ == "__main__":
    unittest.main()
