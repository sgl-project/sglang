"""CUDA unit tests for SM12x 128x128 block-FP8 small-M MoE GEMV kernel."""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.sm120_fp8_block128_moe import (
    SM120_FP8_BLOCK128_MOE_MAX_M,
    sm120_fp8_block128_moe,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fused_moe_mod
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.device import is_sm120, is_sm120_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _quantize_block128_3d(w_fp32: torch.Tensor):
    e, n, k = w_fp32.shape
    blocks = w_fp32.view(e, n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-6)
    scale = (amax / 448.0).to(torch.float32).contiguous()
    w_q = (
        (blocks / scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .reshape(e, n, k)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    return w_q, scale


def _dequant_block128_2d(w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return w_q.float() * scale.repeat_interleave(128, dim=0).repeat_interleave(
        128, dim=1
    )


def _ref_fp8_block128_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor=None,
) -> torch.Tensor:
    m, h = hidden_states.shape
    e = w1.shape[0]
    i = w2.shape[2]
    k_top = topk_ids.shape[1]
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)

    x_f = hidden_states.float()
    out = torch.zeros((m, h), dtype=torch.float32, device=hidden_states.device)
    ids_cpu = topk_ids.cpu().tolist()
    wts_cpu = topk_weights.float().cpu().tolist()

    # Cache dequantized experts touched in this test case to keep large-H refs fast.
    w1_cache = {}
    w2_cache = {}
    for t in range(m):
        for slot in range(k_top):
            exp = int(ids_cpu[t][slot])
            if exp < 0 or exp >= e:
                continue
            if exp not in w1_cache:
                w1_cache[exp] = _dequant_block128_2d(w1[exp], w1_scale[exp])
                w2_cache[exp] = _dequant_block128_2d(w2[exp], w2_scale[exp])
            w1_e = w1_cache[exp]
            w2_e = w2_cache[exp]
            gate = x_f[t] @ w1_e[:i].t()
            up = x_f[t] @ w1_e[i:].t()
            act = (F.silu(gate) * up).to(torch.bfloat16).float()
            partial = wts_cpu[t][slot] * (act @ w2_e.t())
            # Path B (M > 1) materializes per-route BF16 partials before FP32 combine.
            out[t] += partial.to(torch.bfloat16).float() if m > 1 else partial
    return (out * scale).to(torch.bfloat16)


def _assert_moe_close(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    rtol: float = 2e-2,
    atol: float = 2e-2,
    min_cosine: float = 0.9999,
    max_norm_err: float = 0.05,
) -> None:
    torch.testing.assert_close(actual, ref, rtol=rtol, atol=atol)
    a = actual.float().reshape(-1)
    b = ref.float().reshape(-1)
    ref_max = b.abs().max().item()
    if ref_max > 1e-4:
        max_abs = (a - b).abs().max().item()
        norm_err = max_abs / ref_max
        assert norm_err < max_norm_err, (
            f"Normalized max error {norm_err:.6f} >= {max_norm_err} "
            f"(max_abs={max_abs:.6f}, ref_max={ref_max:.6f})"
        )
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        assert cos > min_cosine, f"Cosine similarity {cos:.8f} <= {min_cosine}"


def _make_moe_tensors(
    m: int,
    e: int,
    i: int,
    h: int,
    k_top: int,
    *,
    seed: int = 0,
    ids_dtype: torch.dtype = torch.int32,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # Unit-variance inputs + scaled weights yield O(1) (sigma ~ 1.0) MoE outputs
    # so atol=2e-2 and relative/cosine checks exercise genuine precision.
    hidden_states = torch.randn(
        (m, h), generator=gen, device="cuda", dtype=torch.float32
    ).to(torch.bfloat16)
    w1_f = torch.randn((e, 2 * i, h), generator=gen, device="cuda") * (1.25 / (h**0.5))
    w2_f = torch.randn((e, h, i), generator=gen, device="cuda") * (
        (k_top**0.5) / (i**0.5)
    )
    w1, w1s = _quantize_block128_3d(w1_f)
    w2, w2s = _quantize_block128_3d(w2_f)
    logits = torch.randn((m, e), generator=gen, device="cuda")
    probs = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, k=k_top, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(
        torch.float32
    )
    topk_ids = topk_ids.to(ids_dtype).contiguous()
    return hidden_states, w1, w2, w1s, w2s, topk_ids, topk_weights


@unittest.skipUnless(
    is_sm120_supported(),
    "Requires NVIDIA SM12x GPU (sm_120 / sm_121)",
)
class TestSm120Fp8Block128Moe(CustomTestCase):
    def test_model_shapes_and_batch_sizes(self):
        cases = [
            # Qwen4 / Qwen3.5 full + TP=2 / TP=4
            (16, 512, 2048, 8, (1, 2, 4, 8, 16)),
            (16, 256, 2048, 8, (1, 2, 8)),
            (16, 128, 2048, 8, (1, 2, 8)),
            # Non-power-of-2 I (nkb = 3) and non-256-multiple H (B4 tail mask + grp >= nkb)
            (12, 384, 384, 4, (1, 4)),
            (8, 128, 128, 2, (1, 2, 4)),
            # Minimum Path B route count R = 2 (M = 2, K_top = 1)
            (4, 128, 256, 1, (2,)),
            # Qwen3-235B (I = 1536, H = 4096)
            (16, 1536, 4096, 8, (1, 4)),
            # DeepSeek-V3 (I = 2048, H = 7168)
            (8, 2048, 7168, 8, (1, 4)),
            # Small-E Mixtral-like (heavy expert overlap across tokens)
            (8, 512, 4096, 2, (1, 2, 8, 16)),
        ]
        for idx, (e, i, h, k_top, ms) in enumerate(cases):
            _, w1, w2, w1s, w2s, _, _ = _make_moe_tensors(
                1, e, i, h, k_top, seed=100 + idx
            )
            for m in ms:
                with self.subTest(e=e, i=i, h=h, k_top=k_top, m=m):
                    gen = torch.Generator(device="cuda").manual_seed(200 + idx * 17 + m)
                    hs = torch.randn((m, h), generator=gen, device="cuda").to(
                        torch.bfloat16
                    )
                    logits = torch.randn((m, e), generator=gen, device="cuda")
                    probs = torch.softmax(logits, dim=-1)
                    wts, ids = torch.topk(probs, k=k_top, dim=-1)
                    wts = (wts / wts.sum(dim=-1, keepdim=True)).to(torch.float32)
                    ids = ids.to(torch.int32).contiguous()

                    ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
                    out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
                    _assert_moe_close(out, ref)

                    hs_in = hs.clone()
                    out_in = sm120_fp8_block128_moe(
                        hs_in, w1, w2, w1s, w2s, ids, wts, inplace=True
                    )
                    self.assertIs(out_in, hs_in)
                    _assert_moe_close(out_in, ref)

    def test_multi_chunk_stress_max_routes_and_exact_47kb_smem(self):
        # Multi-chunk + multi-K-slab stress: E=2, K_top=2, M=10 -> 10 routes/expert (> kMaxChunkM=8)
        # with H=2560 (> slab=2048) and I=2560 (> slab=2048), exercising <8, false>, multi-chunk
        # WAR barriers, and multi-slab k0 > 0 barriers in both B2 and B3.
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
            10, 2, 2560, 2560, 2, seed=301
        )
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

        # Sub-warp I=128 (kSubWarpLanes=8) with cnt=7 (exercising <8, false> remainder).
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(7, 2, 128, 384, 2, seed=304)
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

        # Max R = 256 (M = 16, K_top = 16): exercises tid == 255 is_last_valid and expert_offsets[256]
        # for both U = 256 (all unique) and U = 1 (all routes mapped to expert 0).
        hs, w1, w2, w1s, w2s, _, wts = _make_moe_tensors(
            16, 256, 128, 128, 16, seed=305
        )
        ids_uniq = torch.arange(256, dtype=torch.int32, device="cuda").view(16, 16)
        ref_u = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_uniq, wts)
        out_u = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_uniq, wts)
        _assert_moe_close(out_u, ref_u)

        ids_same = torch.zeros((16, 16), dtype=torch.int32, device="cuda")
        ref_s = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_same, wts)
        out_s = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_same, wts)
        _assert_moe_close(out_s, ref_s)

        # Deterministic expert histograms hitting every Path B switch(cnt) branch
        # (cnt = 1, 2, 3, 4, 5, 8) plus multi-chunk cnt = 9 (8 + 1) across all B3 sub-warp widths.
        cnt_ids = (
            torch.tensor(
                [0] * 1 + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 5 + [5] * 8 + [6] * 9,
                dtype=torch.int32,
                device="cuda",
            )
            .view(4, 8)
            .t()
            .contiguous()
        )
        for i_dim in (128, 256, 512):
            with self.subTest(switch_cnt_i=i_dim):
                hs, w1, w2, w1s, w2s, _, wts = _make_moe_tensors(
                    8, 8, i_dim, 512, 4, seed=310 + i_dim
                )
                ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, cnt_ids, wts)
                out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, cnt_ids, wts)
                _assert_moe_close(out, ref)

        # Multi-K-slab large dimensions in Path B (K-slabbing caps dynamic SMEM at <= 16 KB).
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
            4, 2, 6144, 6144, 2, seed=302
        )
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

        # Very large H=24576 in Path B (12 K-slabs, still <= 16 KB dynamic SMEM).
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
            2, 2, 128, 24576, 2, seed=306
        )
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

        # Exact M=1 K1 47 KB dynamic SMEM launch boundary (H=24064 -> smem1 = 48128 B == 47 * 1024;
        # plus 1024 B compiler-reserved static SMEM = exact 48 KB default CUDA limit).
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
            1, 1, 128, 24064, 1, seed=307
        )
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

        # Exact M=1 K2 SMEM boundary (K_top=8, I=2944 -> 47168 B <= 48128 B).
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(1, 8, 2944, 512, 8, seed=303)
        ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
        _assert_moe_close(out, ref)

    def test_id_dtypes_odd_topk_duplicates_aliasing_and_scaling(self):
        for ids_dtype in (torch.int32, torch.int64):
            for k_top in (1, 3):
                for m in (1, 4):
                    for scale in (None, 0.0, 1.0, 2.5):
                        with self.subTest(
                            ids_dtype=ids_dtype, k_top=k_top, m=m, scale=scale
                        ):
                            hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
                                m,
                                8,
                                256,
                                512,
                                k_top,
                                seed=400 + m + k_top,
                                ids_dtype=ids_dtype,
                            )
                            ref = _ref_fp8_block128_moe(
                                hs,
                                w1,
                                w2,
                                w1s,
                                w2s,
                                ids,
                                wts,
                                routed_scaling_factor=scale,
                            )
                            out = sm120_fp8_block128_moe(
                                hs,
                                w1,
                                w2,
                                w1s,
                                w2s,
                                ids,
                                wts,
                                routed_scaling_factor=scale,
                            )
                            if scale == 0.0:
                                self.assertTrue(torch.equal(out, torch.zeros_like(out)))
                            else:
                                _assert_moe_close(out, ref)

        # Duplicate expert IDs + out=hs / out=hs.view_as(hs) aliasing with inplace=False.
        for m in (1, 4):
            hs, w1, w2, w1s, w2s, _, wts = _make_moe_tensors(
                m, 8, 256, 512, 4, seed=450 + m
            )
            dup_ids = torch.full((m, 4), 3, dtype=torch.int32, device="cuda")
            ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, dup_ids, wts)
            out = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, dup_ids, wts)
            _assert_moe_close(out, ref)

            hs_alias = hs.clone()
            out_a = sm120_fp8_block128_moe(
                hs_alias, w1, w2, w1s, w2s, dup_ids, wts, out=hs_alias
            )
            self.assertIs(out_a, hs_alias)
            _assert_moe_close(out_a, ref)

            hs_view = hs.clone()
            out_v = sm120_fp8_block128_moe(
                hs_view, w1, w2, w1s, w2s, dup_ids, wts, out=hs_view.view_as(hs_view)
            )
            _assert_moe_close(out_v, ref)

            # 2B-aligned (non-16B) contiguous `out` is valid (only x/w1/w2 require 16B alignment).
            out_2b = torch.empty(m * 512 + 1, dtype=torch.bfloat16, device="cuda")[
                1:
            ].view(m, 512)
            self.assertTrue(out_2b.is_contiguous())
            self.assertNotEqual(out_2b.data_ptr() % 16, 0)
            sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, dup_ids, wts, out=out_2b)
            _assert_moe_close(out_2b, ref)

    def test_dropped_routes_int64_overflow_and_silu_extremes(self):
        e, i, h, k_top = 8, 256, 512, 4
        for m in (1, 4):
            hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
                m, e, i, h, k_top, seed=500 + m
            )
            # Partial dropped (-1 and >= E) plus an all-invalid row.
            ids_mixed = ids.clone()
            ids_mixed[0, 0] = -1
            ids_mixed[0, 2] = e
            if m > 1:
                ids_mixed[1].fill_(-1)
                ids_mixed[2, 1] = e + 7

            ref_mixed = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_mixed, wts)
            out_poison = torch.full_like(hs, float("nan"))
            self.assertTrue(torch.isnan(out_poison).all().item())
            sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_mixed, wts, out=out_poison)
            _assert_moe_close(out_poison, ref_mixed)
            if m > 1:
                self.assertTrue(
                    torch.equal(out_poison[1], torch.zeros_like(out_poison[1]))
                )

            # NaN topk_weights on dropped (-1 / >= E) slots must never poison valid outputs.
            wts_nan = wts.clone()
            wts_nan[0, 0] = float("nan")
            wts_nan[0, 2] = float("nan")
            if m > 1:
                wts_nan[1].fill_(float("nan"))
                wts_nan[2, 1] = float("nan")
            out_nan_dropped = sm120_fp8_block128_moe(
                hs, w1, w2, w1s, w2s, ids_mixed, wts_nan
            )
            self.assertTrue(torch.isfinite(out_nan_dropped).all().item())
            self.assertTrue(torch.equal(out_nan_dropped, out_poison))

            # int64 out-of-range values that would wrap into [0, E) if truncated to int32.
            ids_i64 = ids.to(torch.int64)
            ids_i64[0, 0] = 1 << 32
            ids_i64[0, 1] = -(1 << 63)
            ref_i64 = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_i64, wts)
            out_i64 = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids_i64, wts)
            _assert_moe_close(out_i64, ref_i64)

            # All routes invalid (-1) for both inplace=False and inplace=True.
            ids_all_neg = torch.full_like(ids, -1)
            out_poison2 = torch.full_like(hs, float("nan"))
            self.assertTrue(torch.isnan(out_poison2).all().item())
            sm120_fp8_block128_moe(
                hs, w1, w2, w1s, w2s, ids_all_neg, wts, out=out_poison2
            )
            self.assertTrue(torch.equal(out_poison2, torch.zeros_like(hs)))

            hs_in = hs.clone()
            sm120_fp8_block128_moe(
                hs_in, w1, w2, w1s, w2s, ids_all_neg, wts, inplace=True
            )
            self.assertTrue(torch.equal(hs_in, torch.zeros_like(hs)))

        # Extreme SiLU inputs (-100, 0, +100) for both Path A (M=1) and Path B (M=4).
        for m in (1, 4):
            hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
                m, 4, 128, 256, 2, seed=555 + m
            )
            if m == 1:
                hs[0].fill_(-100.0)
            else:
                hs[0].fill_(-100.0)
                hs[1].fill_(0.0)
                hs[2].fill_(100.0)
            w1s.fill_(0.01)
            w2s.fill_(0.01)
            ref_ext = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
            out_ext = sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
            self.assertTrue(torch.isfinite(out_ext).all().item())
            _assert_moe_close(out_ext, ref_ext)

    def test_pdl_chained_cuda_graph_on_alt_stream(self):
        # Exercises moe_fused_gate (early PDL trigger) -> sm120_fp8_block128_moe
        # -> consumer inside a CUDA Graph captured on a non-default stream (alt_stream),
        # covering both E=32 (_router_triton_kernel) and E=256 (moe_route_warp/radix),
        # and both inplace=True and inplace=False.
        i, h, k_top = 256, 512, 8
        alt_stream = torch.cuda.Stream()

        for e, inplace in ((32, True), (256, True), (256, False)):
            _, w1, w2, w1s, w2s, _, _ = _make_moe_tensors(
                1, e, i, h, k_top, seed=600 + e + int(inplace)
            )
            for m in (1, 4, 8):
                with self.subTest(e=e, inplace=inplace, m=m):
                    gen = torch.Generator(device="cuda").manual_seed(610 + e + m)
                    static_logits = torch.randn((m, e), generator=gen, device="cuda")
                    static_hs = torch.randn((m, h), generator=gen, device="cuda").to(
                        torch.bfloat16
                    )
                    static_buf = torch.empty_like(static_hs)
                    static_out = torch.empty_like(static_hs)
                    static_consumer = torch.empty_like(static_hs)

                    # Synchronize producer init on default stream into alt_stream before warmup.
                    alt_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(alt_stream):
                        static_buf.copy_(static_hs)
                        wts, ids = moe_fused_gate(
                            static_logits,
                            None,
                            topk=k_top,
                            scoring_func="softmax",
                            renormalize=True,
                        )
                        if inplace:
                            sm120_fp8_block128_moe(
                                static_buf, w1, w2, w1s, w2s, ids, wts, inplace=True
                            )
                            static_consumer.copy_(static_buf * 2.0 + 1.0)
                        else:
                            sm120_fp8_block128_moe(
                                static_buf, w1, w2, w1s, w2s, ids, wts, out=static_out
                            )
                            static_consumer.copy_(static_out * 2.0 + 1.0)
                    alt_stream.synchronize()

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=alt_stream):
                        static_buf.copy_(static_hs)
                        wts_g, ids_g = moe_fused_gate(
                            static_logits,
                            None,
                            topk=k_top,
                            scoring_func="softmax",
                            renormalize=True,
                        )
                        if inplace:
                            sm120_fp8_block128_moe(
                                static_buf, w1, w2, w1s, w2s, ids_g, wts_g, inplace=True
                            )
                            static_consumer.copy_(static_buf * 2.0 + 1.0)
                        else:
                            sm120_fp8_block128_moe(
                                static_buf,
                                w1,
                                w2,
                                w1s,
                                w2s,
                                ids_g,
                                wts_g,
                                out=static_out,
                            )
                            static_consumer.copy_(static_out * 2.0 + 1.0)

                    # Replay on alt_stream with mutated inputs and compare against eager reference.
                    for _ in range(3):
                        new_logits = torch.randn((m, e), generator=gen, device="cuda")
                        new_hs = torch.randn((m, h), generator=gen, device="cuda").to(
                            torch.bfloat16
                        )
                        static_logits.copy_(new_logits)
                        static_hs.copy_(new_hs)
                        alt_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(alt_stream):
                            graph.replay()
                        alt_stream.synchronize()

                        ref_wts, ref_ids = moe_fused_gate(
                            new_logits,
                            None,
                            topk=k_top,
                            scoring_func="softmax",
                            renormalize=True,
                        )
                        ref_moe = _ref_fp8_block128_moe(
                            new_hs, w1, w2, w1s, w2s, ref_ids, ref_wts
                        )
                        ref_consumer = ref_moe * 2.0 + 1.0
                        _assert_moe_close(
                            static_consumer, ref_consumer, rtol=2e-2, atol=4e-2
                        )

    def test_fused_experts_parity_and_torch_compile(self):
        e, i, h, k_top = 16, 256, 1024, 8
        auto_dispatches = is_sm120()
        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            get_parallel().override(tp_group=None),
        ):
            for m in (1, 4):
                hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(
                    m, e, i, h, k_top, seed=700 + m
                )
                ref = _ref_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)
                topk_output = StandardTopKOutput(
                    topk_weights=wts, topk_ids=ids, router_logits=None
                )
                for inplace in (False, True):
                    cfg = MoeRunnerConfig(
                        num_experts=e,
                        num_local_experts=e,
                        top_k=k_top,
                        inplace=inplace,
                        activation="silu",
                        is_gated=True,
                    )
                    with (
                        envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(False),
                        mock.patch.object(
                            fused_moe_mod,
                            "sm120_fp8_block128_moe",
                            wraps=fused_moe_mod.sm120_fp8_block128_moe,
                        ) as spy_off,
                    ):
                        triton_out = fused_experts(
                            hs.clone(),
                            w1,
                            w2,
                            topk_output,
                            cfg,
                            use_fp8_w8a8=True,
                            w1_scale=w1s,
                            w2_scale=w2s,
                            block_shape=[128, 128],
                        )
                    self.assertEqual(spy_off.call_count, 0)

                    if auto_dispatches:
                        # Forbid silent fallback to Triton MoE during live SM120 E2E check.
                        def _forbid_triton_moe(*args, **kwargs):
                            raise AssertionError(
                                "Unexpected Triton MoE fallback during live SM120 MoE E2E"
                            )

                        with (
                            envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(True),
                            mock.patch.object(
                                fused_moe_mod,
                                "sm120_fp8_block128_moe",
                                wraps=fused_moe_mod.sm120_fp8_block128_moe,
                            ) as spy_on,
                            mock.patch.object(
                                fused_moe_mod,
                                "_fused_moe_kernel_sequence",
                                side_effect=_forbid_triton_moe,
                            ),
                        ):
                            fast_out = fused_experts(
                                hs.clone(),
                                w1,
                                w2,
                                topk_output,
                                cfg,
                                use_fp8_w8a8=True,
                                w1_scale=w1s,
                                w2_scale=w2s,
                                block_shape=[128, 128],
                            )
                        self.assertEqual(spy_on.call_count, 1)
                        _assert_moe_close(fast_out, ref)
                        # Triton W8A8 double-quantizes BF16 activations to FP8 E4M3; check tight
                        # cosine + normalized error alongside elementwise FP8 tail tolerance.
                        _assert_moe_close(
                            fast_out,
                            triton_out,
                            rtol=2e-1,
                            atol=4e-1,
                            min_cosine=0.995,
                            max_norm_err=0.12,
                        )
                    else:
                        with (
                            envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(True),
                            mock.patch.object(
                                fused_moe_mod,
                                "sm120_fp8_block128_moe",
                                wraps=fused_moe_mod.sm120_fp8_block128_moe,
                            ) as spy_on,
                        ):
                            fast_out = fused_experts(
                                hs.clone(),
                                w1,
                                w2,
                                topk_output,
                                cfg,
                                use_fp8_w8a8=True,
                                w1_scale=w1s,
                                w2_scale=w2s,
                                block_shape=[128, 128],
                            )
                        # Auto-dispatch excludes non-(12, 0) SM12x (e.g. GB10 sm_121).
                        self.assertEqual(spy_on.call_count, 0)
                        self.assertTrue(torch.equal(fast_out, triton_out))

            # Real-entrypoint torch.compile(fullgraph=True, dynamic=True) over fused_experts:
            # verifies single FX graph containing the registered custom op across dynamic M
            # (crossing both the SM120 fast-path and Triton fallback boundary) + Inductor parity.
            _, w1_c, w2_c, w1s_c, w2s_c, _, _ = _make_moe_tensors(
                1, e, i, h, k_top, seed=740
            )
            fallback_m = SM120_FP8_BLOCK128_MOE_MAX_M + 1
            for inplace in (False, True):
                cfg = MoeRunnerConfig(
                    num_experts=e,
                    num_local_experts=e,
                    top_k=k_top,
                    inplace=inplace,
                    activation="silu",
                    is_gated=True,
                )
                op_name = (
                    "inplace_fused_experts" if inplace else "outplace_fused_experts"
                )
                op_overload = getattr(torch.ops.sglang, op_name)
                expected_targets = {op_overload, op_overload.default}
                captured_graphs = []

                def _capture_backend(gm, example_inputs, _graphs=captured_graphs):
                    _graphs.append(gm)
                    return gm.forward

                def _rt_fn(x, w1_, w2_, w1s_, w2s_, ids_, wts_, _cfg=cfg, _in=inplace):
                    inp = x.clone() if _in else x
                    return fused_experts(
                        inp,
                        w1_,
                        w2_,
                        StandardTopKOutput(
                            topk_weights=wts_, topk_ids=ids_, router_logits=None
                        ),
                        _cfg,
                        use_fp8_w8a8=True,
                        w1_scale=w1s_,
                        w2_scale=w2s_,
                        block_shape=[128, 128],
                    )

                torch._dynamo.reset()
                try:
                    compiled_fx = torch.compile(
                        _rt_fn,
                        fullgraph=True,
                        dynamic=True,
                        backend=_capture_backend,
                    )
                    with envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(True):
                        # Start with m=3 (distinct from static e/k_top/scale dims) so Dynamo
                        # binds dim 0 to an independent symbolic size across m=3,4,8,9,16.
                        for m in (3, 4, 8, fallback_m, 16, 1):
                            gen = torch.Generator(device="cuda").manual_seed(745 + m)
                            hs_m = torch.randn((m, h), generator=gen, device="cuda").to(
                                torch.bfloat16
                            )
                            probs = torch.softmax(
                                torch.randn((m, e), generator=gen, device="cuda"),
                                dim=-1,
                            )
                            wts_m, ids_m = torch.topk(probs, k=k_top, dim=-1)
                            wts_m = (wts_m / wts_m.sum(dim=-1, keepdim=True)).to(
                                torch.float32
                            )
                            ids_m = ids_m.to(torch.int32).contiguous()
                            if m > 1:
                                for t in (hs_m, ids_m, wts_m):
                                    torch._dynamo.mark_dynamic(t, 0)
                            ref_m = _ref_fp8_block128_moe(
                                hs_m, w1_c, w2_c, w1s_c, w2s_c, ids_m, wts_m
                            )
                            with mock.patch.object(
                                fused_moe_mod,
                                "sm120_fp8_block128_moe",
                                wraps=fused_moe_mod.sm120_fp8_block128_moe,
                            ) as spy_m:
                                out_m = compiled_fx(
                                    hs_m, w1_c, w2_c, w1s_c, w2s_c, ids_m, wts_m
                                )
                            uses_fast_path = (
                                auto_dispatches and m <= SM120_FP8_BLOCK128_MOE_MAX_M
                            )
                            self.assertEqual(
                                spy_m.call_count, 1 if uses_fast_path else 0
                            )
                            if uses_fast_path:
                                _assert_moe_close(out_m, ref_m)
                            else:
                                _assert_moe_close(
                                    out_m,
                                    ref_m,
                                    rtol=2e-1,
                                    atol=4e-1,
                                    min_cosine=0.995,
                                    max_norm_err=0.12,
                                )
                            if m == 16:
                                # M = 3, 4, 8, MAX_M + 1, and 16 share one dynamic symbolic FX graph.
                                self.assertEqual(len(captured_graphs), 1)

                    self.assertGreaterEqual(len(captured_graphs), 1)
                    for gm in captured_graphs:
                        self.assertTrue(
                            any(n.target in expected_targets for n in gm.graph.nodes),
                            f"Missing {op_name} custom op in FX graph:\n{gm.graph}",
                        )

                    torch._dynamo.reset()
                    compiled_inductor = torch.compile(
                        _rt_fn, fullgraph=True, dynamic=True
                    )
                    with envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(True):
                        for m in (4, fallback_m, 1):
                            gen = torch.Generator(device="cuda").manual_seed(770 + m)
                            hs_m = torch.randn((m, h), generator=gen, device="cuda").to(
                                torch.bfloat16
                            )
                            probs = torch.softmax(
                                torch.randn((m, e), generator=gen, device="cuda"),
                                dim=-1,
                            )
                            wts_m, ids_m = torch.topk(probs, k=k_top, dim=-1)
                            wts_m = (wts_m / wts_m.sum(dim=-1, keepdim=True)).to(
                                torch.float32
                            )
                            ids_m = ids_m.to(torch.int32).contiguous()
                            ref_m = _ref_fp8_block128_moe(
                                hs_m, w1_c, w2_c, w1s_c, w2s_c, ids_m, wts_m
                            )
                            with mock.patch.object(
                                fused_moe_mod,
                                "sm120_fp8_block128_moe",
                                wraps=fused_moe_mod.sm120_fp8_block128_moe,
                            ) as spy_m:
                                out_m = compiled_inductor(
                                    hs_m, w1_c, w2_c, w1s_c, w2s_c, ids_m, wts_m
                                )
                            uses_fast_path = (
                                auto_dispatches and m <= SM120_FP8_BLOCK128_MOE_MAX_M
                            )
                            self.assertEqual(
                                spy_m.call_count, 1 if uses_fast_path else 0
                            )
                            if uses_fast_path:
                                _assert_moe_close(out_m, ref_m)
                            else:
                                _assert_moe_close(
                                    out_m,
                                    ref_m,
                                    rtol=2e-1,
                                    atol=4e-1,
                                    min_cosine=0.995,
                                    max_norm_err=0.12,
                                )
                finally:
                    torch._dynamo.reset()

        # Direct sm120_fp8_block128_moe wrapper torch.compile(fullgraph=True, dynamic=True):
        # verifies custom op node in captured FX graph, dynamic M reuse, and Inductor parity.
        _, w1_d, w2_d, w1s_d, w2s_d, _, _ = _make_moe_tensors(
            1, 8, 256, 512, 4, seed=780
        )
        for inplace in (False, True):
            op_name = (
                "sm120_fp8_block128_moe_inplace"
                if inplace
                else "sm120_fp8_block128_moe_out"
            )
            op_overload = getattr(torch.ops.sglang, op_name)
            expected_targets = {op_overload, op_overload.default}
            captured_graphs = []

            def _capture_direct(gm, example_inputs, _graphs=captured_graphs):
                _graphs.append(gm)
                return gm.forward

            def _direct_fn(x, w1_, w2_, w1s_, w2s_, ids_, wts_, _in=inplace):
                if _in:
                    y = x.clone()
                    return sm120_fp8_block128_moe(
                        y, w1_, w2_, w1s_, w2s_, ids_, wts_, inplace=True
                    )
                return sm120_fp8_block128_moe(x, w1_, w2_, w1s_, w2s_, ids_, wts_)

            torch._dynamo.reset()
            try:
                compiled_fx = torch.compile(
                    _direct_fn,
                    fullgraph=True,
                    dynamic=True,
                    backend=_capture_direct,
                )
                for m in (3, 4, 8, 2, 1):
                    gen = torch.Generator(device="cuda").manual_seed(785 + m)
                    hs_m = torch.randn((m, 512), generator=gen, device="cuda").to(
                        torch.bfloat16
                    )
                    probs = torch.softmax(
                        torch.randn((m, 8), generator=gen, device="cuda"), dim=-1
                    )
                    wts_m, ids_m = torch.topk(probs, k=4, dim=-1)
                    wts_m = (wts_m / wts_m.sum(dim=-1, keepdim=True)).to(torch.float32)
                    ids_m = ids_m.to(torch.int32).contiguous()
                    if m > 1:
                        for t in (hs_m, ids_m, wts_m):
                            torch._dynamo.mark_dynamic(t, 0)
                    ref_m = _ref_fp8_block128_moe(
                        hs_m, w1_d, w2_d, w1s_d, w2s_d, ids_m, wts_m
                    )
                    out_m = compiled_fx(hs_m, w1_d, w2_d, w1s_d, w2s_d, ids_m, wts_m)
                    _assert_moe_close(out_m, ref_m)
                    if m == 2:
                        # Path B dynamic shapes (M = 3, 4, 8, 2) share one symbolic FX graph.
                        self.assertEqual(len(captured_graphs), 1)

                for gm in captured_graphs:
                    self.assertTrue(
                        any(n.target in expected_targets for n in gm.graph.nodes),
                        f"Missing {op_name} custom op in FX graph:\n{gm.graph}",
                    )

                torch._dynamo.reset()
                compiled_inductor = torch.compile(
                    _direct_fn, fullgraph=True, dynamic=True
                )
                for m in (4, 8, 1):
                    gen = torch.Generator(device="cuda").manual_seed(795 + m)
                    hs_m = torch.randn((m, 512), generator=gen, device="cuda").to(
                        torch.bfloat16
                    )
                    probs = torch.softmax(
                        torch.randn((m, 8), generator=gen, device="cuda"), dim=-1
                    )
                    wts_m, ids_m = torch.topk(probs, k=4, dim=-1)
                    wts_m = (wts_m / wts_m.sum(dim=-1, keepdim=True)).to(torch.float32)
                    ids_m = ids_m.to(torch.int32).contiguous()
                    ref_m = _ref_fp8_block128_moe(
                        hs_m, w1_d, w2_d, w1s_d, w2s_d, ids_m, wts_m
                    )
                    out_m = compiled_inductor(
                        hs_m, w1_d, w2_d, w1s_d, w2s_d, ids_m, wts_m
                    )
                    _assert_moe_close(out_m, ref_m)
            finally:
                torch._dynamo.reset()

    def test_invalid_inputs_rejected(self):
        hs, w1, w2, w1s, w2s, ids, wts = _make_moe_tensors(2, 8, 256, 512, 2, seed=801)

        # inplace=True + distinct out
        with self.assertRaises(ValueError):
            sm120_fp8_block128_moe(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                ids,
                wts,
                inplace=True,
                out=torch.empty_like(hs),
            )
        # M == 0
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                torch.zeros((0, 512), dtype=torch.bfloat16, device="cuda"),
                w1,
                w2,
                w1s,
                w2s,
                torch.zeros((0, 2), dtype=torch.int32, device="cuda"),
                torch.ones((0, 2), dtype=torch.float32, device="cuda"),
            )
        # M > 16
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                torch.zeros((17, 512), dtype=torch.bfloat16, device="cuda"),
                w1,
                w2,
                w1s,
                w2s,
                torch.zeros((17, 2), dtype=torch.int32, device="cuda"),
                torch.ones((17, 2), dtype=torch.float32, device="cuda"),
            )
        # K_top > 16
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                hs[:1],
                w1,
                w2,
                w1s,
                w2s,
                torch.zeros((1, 17), dtype=torch.int32, device="cuda"),
                torch.ones((1, 17), dtype=torch.float32, device="cuda"),
            )
        # Wrong scale shape
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1, w2, w1s[:, :1, :], w2s, ids, wts)
        # Contiguous misaligned hidden_states, w1, and w2 (exercises ensure_alignment(16))
        hs_bad = torch.zeros(2 * 512 + 1, dtype=torch.bfloat16, device="cuda")[1:].view(
            2, 512
        )
        self.assertTrue(hs_bad.is_contiguous())
        self.assertNotEqual(hs_bad.data_ptr() % 16, 0)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs_bad, w1, w2, w1s, w2s, ids, wts)

        w1_bad = (
            torch.zeros(8 * 512 * 512 + 1, dtype=torch.uint8, device="cuda")[1:]
            .view(8, 512, 512)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w1_bad.is_contiguous())
        self.assertNotEqual(w1_bad.data_ptr() % 16, 0)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1_bad, w2, w1s, w2s, ids, wts)

        w2_bad = (
            torch.zeros(8 * 512 * 256 + 1, dtype=torch.uint8, device="cuda")[1:]
            .view(8, 512, 256)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w2_bad.is_contiguous())
        self.assertNotEqual(w2_bad.data_ptr() % 16, 0)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1, w2_bad, w1s, w2s, ids, wts)

        # CPU tensor inputs (hidden_states on CPU, or weight on CPU)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs.cpu(), w1, w2, w1s, w2s, ids, wts)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1.cpu(), w2, w1s, w2s, ids, wts)

        # Mismatched out shape
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                ids,
                wts,
                out=torch.empty((2, 640), dtype=torch.bfloat16, device="cuda"),
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                ids,
                wts,
                out=torch.empty((3, 512), dtype=torch.bfloat16, device="cuda"),
            )
        # Wrong dtypes (fp16 hidden, int16 ids, bf16 topk_weights)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs.to(torch.float16), w1, w2, w1s, w2s, ids, wts)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids.to(torch.int16), wts)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts.to(torch.bfloat16))
        # H or I not multiple of 128
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                torch.zeros((1, 192), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((2, 256, 192), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.zeros((2, 192, 128), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((2, 2, 1), dtype=torch.float32, device="cuda"),
                torch.ones((2, 1, 1), dtype=torch.float32, device="cuda"),
                torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
                torch.ones((1, 1), dtype=torch.float32, device="cuda"),
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((2, 384, 128), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.zeros((2, 128, 192), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((2, 3, 1), dtype=torch.float32, device="cuda"),
                torch.ones((2, 1, 1), dtype=torch.float32, device="cuda"),
                torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
                torch.ones((1, 1), dtype=torch.float32, device="cuda"),
            )
        # M=1 dynamic SMEM > 47 KB (48128 B): K_top=8 I=3072 (49216 B), H=24192 (48384 B),
        # and H=24576 (49152 B).
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_moe(
                torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((1, 6144, 128), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.zeros((1, 128, 3072), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((1, 48, 1), dtype=torch.float32, device="cuda"),
                torch.ones((1, 1, 24), dtype=torch.float32, device="cuda"),
                torch.zeros((1, 8), dtype=torch.int32, device="cuda"),
                torch.ones((1, 8), dtype=torch.float32, device="cuda"),
            )
        for bad_h in (24192, 24576):
            with self.subTest(bad_m1_h=bad_h):
                with self.assertRaises(RuntimeError):
                    sm120_fp8_block128_moe(
                        torch.zeros((1, bad_h), dtype=torch.bfloat16, device="cuda"),
                        torch.zeros(
                            (1, 256, bad_h), dtype=torch.float8_e4m3fn, device="cuda"
                        ),
                        torch.zeros(
                            (1, bad_h, 128), dtype=torch.float8_e4m3fn, device="cuda"
                        ),
                        torch.ones(
                            (1, 2, bad_h // 128), dtype=torch.float32, device="cuda"
                        ),
                        torch.ones(
                            (1, bad_h // 128, 1), dtype=torch.float32, device="cuda"
                        ),
                        torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
                        torch.ones((1, 1), dtype=torch.float32, device="cuda"),
                    )


if __name__ == "__main__":
    unittest.main()
