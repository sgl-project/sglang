import json
import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as B
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

SHAPES = [(5120, 4096), (4608, 4096), (4096, 2048), (2560, 4096), (4096, 1024)]
MS = (1, 3, 4, 8, 9, 16, 17, 24, 32)
# Split-K stress: graph replays per (N, K, M). CI runs the default; set
# SGLANG_SMALLM_FP8_BS_STRESS_REPLAYS=5000 for the full run.
STRESS_REPLAYS = int(os.environ.get("SGLANG_SMALLM_FP8_BS_STRESS_REPLAYS", "200"))
if STRESS_REPLAYS < 1:
    raise ValueError(
        f"SGLANG_SMALLM_FP8_BS_STRESS_REPLAYS must be >= 1, got {STRESS_REPLAYS}"
    )
STRESS_CALLS = 4  # kernel launches per graph, alternating two inputs
# the M the split-K bands serve (GLM-5.3 TP4 decode and verify), band edges included
STRESS_SHAPES = (
    (128, 6144, (1, 5, 10, 16, 17, 20, 30, 40, 48, 60, 64, 90, 96)),
    (2624, 6144, (9, 10, 16, 20, 30, 32, 33, 40, 48, 65, 90, 96)),
    (6144, 4096, (17, 20, 30, 32, 33, 40, 48)),
)


def _x(m, k):
    # per-group magnitudes differ so every 128-wide group gets its own scale
    g = torch.rand(m, k // 128, 1, device="cuda") * 8
    return (torch.randn(m, k // 128, 128, device="cuda") * g).view(m, k).bfloat16()


def _partials(n, k, stream):
    """The fp32 split-K partials of the last call of (n, k) on stream."""
    return B._split_ws[
        (torch.device("cuda", torch.cuda.current_device()), stream.cuda_stream, n, k)
    ]


def _w(w):
    from aiter.ops.shuffle import shuffle_weight

    wq = shuffle_weight(w.to(torch.float8_e4m3fn), (16, 16))
    wq.is_shuffled = True
    return wq


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_bpreshuffle_gfx95
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    "gfx950 (MI35x) with AITER bpreshuffle only",
)
class TestSmallMFp8BlockscaleGfx950(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_matches_aiter(self):
        from aiter import gemm_a8w8_blockscale_bpreshuffle as gemm

        materialize = fp8_utils.materialize_bpreshuffle_fp8_scale
        q = fp8_utils.aiter_per1x128_quant

        for n, k in SHAPES:
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand(n // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            for m in MS:
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = gemm(xq, wq, materialize(xs), ws, dtype=torch.bfloat16)
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_quant_bit_exact(self):
        # one-hot weights, unit scales: out[m, n] = bf16(q[m, k] * xs[m, k // 128])
        q = fp8_utils.aiter_per1x128_quant
        for n, k in SHAPES:
            col = torch.arange(n, device="cuda") % k
            wq = _w(torch.nn.functional.one_hot(col, k).float())
            ws = torch.ones(n // 128, k // 128, device="cuda")
            for m in MS:
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = (xq.float() * xs.repeat_interleave(128, 1))[:, col].bfloat16()
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                self.assertTrue(torch.equal(out, ref), f"{n=} {m=}")

    def test_fallback(self):
        wq = _w(torch.zeros(4096, 2048, device="cuda"))
        ws = torch.ones(32, 16, device="cuda")
        x = _x(4, 2048)
        unaligned = torch.randn(4, 2052, device="cuda").bfloat16()[:, :2048]
        for bad_x, bad_w in (
            (_x(0, 2048), wq),
            (_x(33, 2048), wq),
            (x.half(), wq),
            (unaligned, wq),
            (x, wq.view(torch.uint8).view(wq.dtype)),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, ws))
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))

    def test_split_k_shapes_match_aiter(self):
        # GLM-5.3 TP4 attention linears: split-K bands, a partial last N scale block
        # (N = 2624) and the bands sent to the fallback GEMM (None)
        from aiter import gemm_a8w8_blockscale_bpreshuffle as gemm

        materialize = fp8_utils.materialize_bpreshuffle_fp8_scale
        q = fp8_utils.aiter_per1x128_quant
        for n, k, ms in (
            (128, 6144, (1, 16, 17, 64, 96)),
            (2624, 6144, (1, 8, 9, 32, 33, 48, 65, 96)),
            (6144, 4096, (1, 16, 17, 32, 33, 48)),
        ):
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            for m in ms:
                x = _x(m, k)
                xq, xs = q(x, quant_dtype=torch.float8_e4m3fn, transpose_scale=False)
                ref = gemm(xq, wq, materialize(xs), ws, dtype=torch.bfloat16)
                out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
                # the split-K reduce runs in a fixed order: run to run bitwise equal
                self.assertTrue(torch.equal(out, B.try_smallm_fp8_bs_linear(x, wq, ws)))
            for m in (49, 64) if n == 2624 else (97,) if n == 128 else (49,):
                self.assertIsNone(B.try_smallm_fp8_bs_linear(_x(m, k), wq, ws))

    def test_split_k_graph_replay(self):
        wq = _w(torch.randn(2624, 6144, device="cuda") * 0.5)
        ws = torch.rand(21, 48, device="cuda") * 1e-2
        x = _x(32, 6144)
        eager = B.try_smallm_fp8_bs_linear(x, wq, ws)  # allocates the workspace
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))

    def test_split_k_capture_on_a_new_stream(self):
        # first call of the shape on this stream is captured: the workspace needs
        # no initialization, so the graph replays right whatever it held before
        wq = _w(torch.randn(6144, 4096, device="cuda") * 0.5)
        ws = torch.rand(48, 32, device="cuda") * 1e-2
        x = _x(24, 4096)
        eager = B.try_smallm_fp8_bs_linear(x, wq, ws)
        s = torch.cuda.Stream()
        dev = torch.device("cuda", torch.cuda.current_device())
        B._split_ws.pop((dev, s.cuda_stream, 6144, 4096), None)  # pooled streams recur
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        for _ in range(3):
            B._split_ws[(dev, s.cuda_stream, 6144, 4096)].fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, eager))

    def test_split_k_off_in_deterministic_inference(self):
        # a shape with a split-K band changes kernel and split with the M band:
        # under deterministic inference all its bands, split or not, take the fallback
        def weights(n, k):
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2
            return _w(torch.randn(n, k, device="cuda") * 0.5), ws

        qkv_a, o_proj, idx_wk = (
            weights(2624, 6144),
            weights(6144, 4096),
            weights(128, 6144),
        )
        cases = (
            (32, qkv_a),  # split-K band
            (8, qkv_a),  # non-split band of a split-K shape
            (16, o_proj),  # non-split band of a split-K shape
            (1, idx_wk),
        )
        with mock.patch.dict(
            os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}
        ):
            for m, (wq, ws) in cases:
                n, k = wq.shape
                self.assertIsNone(
                    B.try_smallm_fp8_bs_linear(_x(m, k), wq, ws), f"{n=} {m=}"
                )
                self.assertFalse(B.prefers_bf16_input(m, n, k), f"{n=} {m=}")
            # a shape without a split-K band is unchanged
            self.assertIsNotNone(
                B.try_smallm_fp8_bs_linear(_x(4, 4096), *weights(5120, 4096))
            )
        for m, (wq, ws) in cases:
            self.assertIsNotNone(B.try_smallm_fp8_bs_linear(_x(m, wq.shape[1]), wq, ws))

    def test_split_k_workspace_per_stream(self):
        # the same shape on two streams at once: each stream has its own workspace
        wq = _w(torch.randn(128, 6144, device="cuda") * 0.5)
        ws = torch.rand(1, 48, device="cuda") * 1e-2
        x = _x(40, 6144)
        ref = B.try_smallm_fp8_bs_linear(x, wq, ws)
        streams = (torch.cuda.Stream(), torch.cuda.Stream())
        outs = []
        for s in streams:
            s.wait_stream(torch.cuda.current_stream())
        for _ in range(50):
            for s in streams:
                with torch.cuda.stream(s):
                    outs.append(B.try_smallm_fp8_bs_linear(x, wq, ws))
        torch.cuda.synchronize()
        dev = torch.device("cuda", torch.cuda.current_device())
        for s in streams:
            self.assertIn((dev, s.cuda_stream, 128, 6144), B._split_ws)
        self.assertTrue(all(torch.equal(o, ref) for o in outs))

    def test_split_k_stress(self):
        """Every split-K band at the M it serves: graph replays beside a competing
        GEMM on the same GPU, each output compared bitwise with the reference: the
        same fp32 split partials summed in the same fixed order by separate torch
        ops. The workspace is poisoned (NaN) before every launch, so a partial
        read before it is written shows as a mismatch. A race shows here, not in
        a single call."""
        cap, side = torch.cuda.Stream(), torch.cuda.Stream()
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        side.wait_stream(torch.cuda.current_stream())
        # the GEMM library's first call cannot be captured
        with torch.cuda.stream(side):
            a @ a
        torch.cuda.synchronize()
        load = torch.cuda.CUDAGraph()
        with torch.cuda.graph(load, stream=side):
            a @ a
        report = []
        for n, k, ms in STRESS_SHAPES:
            wq = _w(torch.randn(n, k, device="cuda") * 0.5)
            ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
            bad = torch.zeros((), dtype=torch.int64, device="cuda")
            for m in ms:
                splits = B._config(m, n, k)[3]
                self.assertGreater(splits, 1, f"{n=} {k=} {m=} is not a split-K band")
                xs = [_x(m, k) for _ in range(2)]
                refs = []
                cap.wait_stream(torch.cuda.current_stream())
                # eager on the capture stream: allocates its workspace
                with torch.cuda.stream(cap):
                    for x in xs:
                        out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                        p = _partials(n, k, cap)[: splits * m * n].view(splits, m, n)
                        acc = torch.zeros(m, n, device="cuda")
                        for ks in range(splits):
                            acc = acc + p[ks]
                        refs.append(acc.bfloat16())
                        self.assertTrue(torch.equal(out, refs[-1]), f"{n=} {m=} eager")
                    part = _partials(n, k, cap)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap):
                    for i in range(STRESS_CALLS):
                        part.fill_(float("nan"))
                        out = B.try_smallm_fp8_bs_linear(xs[i % 2], wq, ws)
                        bad += (
                            out.view(torch.int16) != refs[i % 2].view(torch.int16)
                        ).sum()
                before = bad.item()
                for _ in range(STRESS_REPLAYS):
                    with torch.cuda.stream(side):
                        load.replay()
                    with torch.cuda.stream(cap):
                        g.replay()
                torch.cuda.synchronize()
                report.append(
                    {
                        "N": n,
                        "K": k,
                        "M": m,
                        "splits": splits,
                        "replays": STRESS_REPLAYS,
                        "launches": STRESS_REPLAYS * STRESS_CALLS,
                        "mismatched_elements": bad.item() - before,
                    }
                )
        print("smallm_fp8_bs split-K stress:", json.dumps(report), flush=True)
        self.assertEqual(sum(r["mismatched_elements"] for r in report), 0, report)

    def test_graph_replay(self):
        wq = _w(torch.randn(5120, 4096, device="cuda") * 0.5)
        ws = torch.rand(40, 32, device="cuda") * 1e-2
        x = _x(4, 4096)
        eager = B.try_smallm_fp8_bs_linear(x, wq, ws)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = B.try_smallm_fp8_bs_linear(x, wq, ws)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))


if __name__ == "__main__":
    unittest.main()
