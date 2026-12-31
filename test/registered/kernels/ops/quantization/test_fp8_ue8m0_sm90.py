"""Verification suite for SM90 UE8M0 fused quant + FlashInfer small-M GEMM.

Covers:
1. CPU exhaustive 32,640 non-negative finite BF16 amax patterns verifying BOTH
   sufficiency (448 * scale >= amax) and minimality (224 * scale < amax).
2. GPU exhaustive 32,640 BF16 bit-parity vs SGLang CUDA oracle + exact stride,
   alignment, storage_offset, and dtype assertions.
3. Dedicated RTNE ties-to-even halfway and signed-zero (-0.0) bit-exactness test.
4. Non-zero sentinel tail padding zero-fill verification across M = 1,2,3,4,5,6,7,31.
5. Guard matrix (M=0, M=32, non-128 K, non-64 N, non-contiguous strides,
   requires_grad, bias mismatch, wrong output shape, storage & byte-interval
   aliasing, direct_output mismatch, and CUDA < 12.8 capability probe).
6. Arbitrary K = 128*G (G in {1, 2, 3, 4, 5, 7, 12, 16, 48, 56}) and partial-N
   (N=2624, N % 128 == 64) bit-exact GEMM equivalence vs Native DeepGEMM,
   including positive bias verification.
7. Separate real `torch.cuda.CUDAGraph()` capture + 4x mutated-input replay per M
   with NaN-prefilled output buffer, pointer identity check, and allocator churn.
"""

from __future__ import annotations

import importlib
import math
import os
import struct
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

_CI_REGISTER_MOD = "sglang.test.ci.ci_register"
try:
    from sglang.test.ci.ci_register import register_cuda_ci  # type: ignore
except ModuleNotFoundError as exc:
    if not exc.name or not (
        _CI_REGISTER_MOD == exc.name or _CI_REGISTER_MOD.startswith(exc.name + ".")
    ):
        raise

    def register_cuda_ci(*args, **kwargs):
        return None


register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None  # type: ignore


def _import_sibling_or_upstream(upstream_mod: str, local_name: str):
    try:
        return importlib.import_module(upstream_mod)
    except ModuleNotFoundError as exc:
        if not exc.name or not (
            upstream_mod == exc.name or upstream_mod.startswith(exc.name + ".")
        ):
            raise
    if __package__:
        return importlib.import_module(f".{local_name}", __package__)
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(local_name)


def _import_integration():
    return _import_sibling_or_upstream(
        "sglang.srt.layers.quantization.fp8_utils_sm90_ue8m0",
        "fp8_utils_integration",
    )


def _import_quant():
    return _import_sibling_or_upstream(
        "sglang.kernels.ops.quantization.fp8_ue8m0_sm90",
        "fp8_ue8m0_sm90",
    )


_HAS_TORCH = torch is not None
_IS_SM90 = (
    _HAS_TORCH
    and torch.version.cuda is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
)


def cpu_reference_ue8m0_scale_exponent(amax_f32: float) -> int:
    """Pure IEEE-754 FP32 oracle matching SGLang per_token_group_quant_8bit_v2."""
    floor_f32 = struct.unpack("<f", struct.pack("<f", 1.0e-10))[0]
    clamped = max(amax_f32, floor_f32)
    inv448 = struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]
    v = struct.unpack("<f", struct.pack("<f", clamped * inv448))[0]
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    exp = ((bits >> 23) & 0xFF) - 127
    mant = bits & 0x007FFFFF
    return exp + (1 if mant != 0 else 0)


class CpuScaleContractTests(unittest.TestCase):
    def test_exhaustive_32640_nonnegative_finite_bf16_patterns(self):
        """Verify BOTH sufficiency (448*scale >= amax) and minimality (224*scale < amax)."""
        floor_f32 = struct.unpack("<f", struct.pack("<f", 1.0e-10))[0]
        exps = []
        for bf16_bits in range(0x7F80):
            val = struct.unpack("<f", struct.pack("<I", bf16_bits << 16))[0]
            e = cpu_reference_ue8m0_scale_exponent(val)
            scale = math.ldexp(1.0, e)
            amax = max(val, floor_f32)
            self.assertGreaterEqual(448.0 * scale, amax)
            self.assertLess(224.0 * scale, amax)
            exps.append(e)
        self.assertEqual(len(exps), 32640)
        self.assertEqual(min(exps), -42)
        self.assertEqual(max(exps), 120)

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_guard_rejects_cpu_tensors(self):
        can_use_sm90_ue8m0_fi = _import_integration().can_use_sm90_ue8m0_fi

        x = torch.zeros((6, 6144), dtype=torch.bfloat16)
        w = torch.zeros((2624, 6144), dtype=torch.float8_e4m3fn)
        ws = torch.zeros((21, 48), dtype=torch.float32)
        self.assertFalse(can_use_sm90_ue8m0_fi(x, w, ws, (128, 128)))

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_byte_ranges_overlap_matrix(self):
        overlap = _import_integration()._byte_ranges_overlap

        base = torch.arange(32, dtype=torch.bfloat16)
        # Adjacent non-overlapping slices on the same storage must return False
        self.assertFalse(overlap(base[:16], base[16:32]))
        # Overlapping offset slices on the same storage must return True
        self.assertTrue(overlap(base[:20], base[12:32]))
        # Empty views must return False even when sharing storage
        self.assertFalse(overlap(base[:0], base[:16]))
        self.assertFalse(overlap(base[:0], base[:0]))
        # Disjoint 1D same-stride views (even vs odd) must return False
        self.assertFalse(overlap(base[0::2], base[1::2]))
        # Overlapping 1D strided views with different base offsets must return True
        self.assertTrue(overlap(base[0::2], base[2::2]))
        # Distinct allocations must return False
        other = torch.arange(32, dtype=torch.bfloat16)
        self.assertFalse(overlap(base, other))

    @unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
    def test_capability_probe_negative_and_multidevice_cache_isolation(self):
        integ = _import_integration()

        def fake_fi_good(
            a,
            b,
            *,
            input_scale,
            weight_scale,
            out=None,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        ):
            return out

        def fake_fi_bad_sig(a, b):
            return None

        fake_pkg = types.ModuleType("flashinfer")
        fake_gemm = types.ModuleType("flashinfer.gemm")
        fake_gemm.fp8_blockscale_gemm_sm90 = fake_fi_good
        fake_pkg.gemm = fake_gemm

        try:
            # 1) CUDA < 12.8 must return False
            integ.clear_sm90_ue8m0_fi_capability_cache()
            with (
                mock.patch.object(torch.version, "cuda", "12.6"),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ),
                mock.patch.dict(
                    sys.modules, {"flashinfer": fake_pkg, "flashinfer.gemm": fake_gemm}
                ),
            ):
                self.assertFalse(integ._supports_sm90_ue8m0_fi())

            # 2) Incompatible FlashInfer signature must return False
            integ.clear_sm90_ue8m0_fi_capability_cache()
            fake_gemm.fp8_blockscale_gemm_sm90 = fake_fi_bad_sig
            with (
                mock.patch.object(torch.version, "cuda", "12.8"),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ),
                mock.patch.dict(
                    sys.modules, {"flashinfer": fake_pkg, "flashinfer.gemm": fake_gemm}
                ),
            ):
                self.assertFalse(integ._supports_sm90_ue8m0_fi())

            # 3) Missing flashinfer module must return False
            integ.clear_sm90_ue8m0_fi_capability_cache()
            with (
                mock.patch.object(torch.version, "cuda", "12.8"),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ),
                mock.patch.dict(
                    sys.modules, {"flashinfer": None, "flashinfer.gemm": None}
                ),
            ):
                self.assertFalse(integ._supports_sm90_ue8m0_fi())

            # 4) Heterogeneous multi-GPU: dev 0 = SM80 (False) MUST NOT poison dev 1 = SM90 (True)
            integ.clear_sm90_ue8m0_fi_capability_cache()
            fake_gemm.fp8_blockscale_gemm_sm90 = fake_fi_good
            caps = {0: (8, 0), 1: (9, 0), 2: (10, 0)}
            with (
                mock.patch.object(torch.version, "cuda", "12.8"),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(
                    torch.cuda, "get_device_capability", side_effect=lambda d=0: caps[d]
                ),
                mock.patch.dict(
                    sys.modules, {"flashinfer": fake_pkg, "flashinfer.gemm": fake_gemm}
                ),
            ):
                self.assertFalse(
                    integ._supports_sm90_ue8m0_fi()
                )  # current_device=0 (SM80)
                self.assertFalse(integ._supports_sm90_ue8m0_fi(torch.device("cuda:0")))
                self.assertTrue(integ._supports_sm90_ue8m0_fi(torch.device("cuda:1")))
                self.assertTrue(integ._supports_sm90_ue8m0_fi(1))
                self.assertFalse(integ._supports_sm90_ue8m0_fi(torch.device("cuda:2")))
                self.assertFalse(integ._supports_sm90_ue8m0_fi(torch.device("cpu")))
                ok1, fn1 = integ.probe_flashinfer_sm90_ue8m0_support(1)
                self.assertTrue(ok1)
                self.assertIs(fn1, fake_fi_good)
        finally:
            integ.clear_sm90_ue8m0_fi_capability_cache()


@unittest.skipUnless(_IS_SM90, "Requires Hopper SM90 CUDA GPU")
class CudaSm90Ue8m0Tests(unittest.TestCase):
    def test_01_exhaustive_32640_bf16_gpu_bit_parity_and_layout(self):
        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        per_token_group_quant_fp8_ue8m0_tma = (
            _import_quant().per_token_group_quant_fp8_ue8m0_tma
        )

        dev = torch.device("cuda:0")
        v = (
            torch.arange(0x7F80, device=dev, dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
        )
        x = v[:, None].expand(-1, 128).clone()
        x[:, 1] = -v
        x[:, 2] = -0.0
        x = x.view(510, 8192).contiguous()

        q_ref, s_ref = u.sglang_per_token_group_quant_fp8(x, 128, scale_ue8m0=True)
        s_ref_tma = u.deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(s_ref)
        q_new, s_new = per_token_group_quant_fp8_ue8m0_tma(x)
        torch.cuda.synchronize()

        self.assertTrue(q_new.is_contiguous())
        self.assertEqual(q_new.dtype, torch.float8_e4m3fn)
        self.assertEqual(s_new.shape, (510, 64))
        self.assertEqual(s_new.stride(), (1, 512))
        self.assertEqual(s_new.dtype, torch.float32)
        self.assertEqual(s_new.storage_offset(), 0)
        self.assertEqual(s_new.data_ptr() % 16, 0)
        self.assertTrue(torch.equal(q_ref.view(torch.uint8), q_new.view(torch.uint8)))
        self.assertTrue(
            torch.equal(
                s_ref_tma.contiguous().view(torch.int32),
                s_new.contiguous().view(torch.int32),
            )
        )

    def test_02_rtne_ties_to_even_and_signed_zero(self):
        per_token_group_quant_fp8_ue8m0_tma = (
            _import_quant().per_token_group_quant_fp8_ue8m0_tma
        )

        x = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x[0, :7] = torch.tensor(
            [448.0, 1.0625, 1.1875, -1.0625, -1.1875, 0.0, -0.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        q, s = per_token_group_quant_fp8_ue8m0_tma(x)
        torch.cuda.synchronize()
        self.assertEqual(s[0, 0].item(), 1.0)
        self.assertEqual(
            q.view(torch.uint8)[0, :7].tolist(),
            [0x7E, 0x38, 0x3A, 0xB8, 0xBA, 0x00, 0x80],
        )

    def test_03_tail_padding_slots_deterministically_zeroed(self):
        _ue128_tma_kernel = _import_quant()._ue128_tma_kernel

        dev = torch.device("cuda:0")
        for m in (1, 2, 3, 4, 5, 6, 7, 31):
            g = 12
            ld = (m + 3) & -4
            x = torch.randn((m, g * 128), device=dev, dtype=torch.bfloat16)
            q = torch.empty((m, g * 128), device=dev, dtype=torch.float8_e4m3fn)
            s_backing = torch.full((g, ld), 12345.0, device=dev, dtype=torch.float32)
            _ue128_tma_kernel[(g, m)](x, q, s_backing, num_warps=1, num_stages=1)
            torch.cuda.synchronize()
            if ld > m:
                self.assertTrue(torch.all(s_backing[:, m:ld] == 0.0))

    def test_04_guard_matrix_and_aliasing(self):
        integ = _import_integration()
        can_use_sm90_ue8m0_fi = integ.can_use_sm90_ue8m0_fi

        dev = torch.device("cuda:0")
        x = torch.randn((6, 6144), device=dev, dtype=torch.bfloat16)
        w = torch.zeros((2624, 6144), device=dev, dtype=torch.float8_e4m3fn)
        ws = torch.ones((21, 48), device=dev, dtype=torch.float32)
        out = torch.empty((6, 2624), device=dev, dtype=torch.bfloat16)
        bias = torch.zeros((2624,), device=dev, dtype=torch.bfloat16)

        self.assertTrue(can_use_sm90_ue8m0_fi(x, w, ws, (128, 128)))
        self.assertTrue(
            can_use_sm90_ue8m0_fi(
                x, w, ws, (128, 128), bias=bias, output=out, direct_output=True
            )
        )
        # Boundary rejections (M, K, N, strides, grad, direct_output, output shape, bias)
        self.assertFalse(
            can_use_sm90_ue8m0_fi(
                torch.empty((0, 6144), device=dev, dtype=torch.bfloat16),
                w,
                ws,
                (128, 128),
            )
        )
        self.assertFalse(
            can_use_sm90_ue8m0_fi(
                torch.empty((32, 6144), device=dev, dtype=torch.bfloat16),
                w,
                ws,
                (128, 128),
            )
        )
        # Invalid K (not multiple of 128)
        x_badk = torch.randn((6, 6140), device=dev, dtype=torch.bfloat16)
        w_badk = torch.zeros((2624, 6140), device=dev, dtype=torch.float8_e4m3fn)
        self.assertFalse(can_use_sm90_ue8m0_fi(x_badk, w_badk, ws, (128, 128)))
        # Invalid N (not multiple of 64)
        w_badn = torch.zeros((2600, 6144), device=dev, dtype=torch.float8_e4m3fn)
        self.assertFalse(can_use_sm90_ue8m0_fi(x, w_badn, ws, (128, 128)))
        # Non-contiguous strides
        self.assertFalse(
            can_use_sm90_ue8m0_fi(
                torch.randn((6144, 6), device=dev, dtype=torch.bfloat16).t(),
                w,
                ws,
                (128, 128),
            )
        )
        self.assertFalse(
            can_use_sm90_ue8m0_fi(x.clone().requires_grad_(True), w, ws, (128, 128))
        )
        self.assertFalse(
            can_use_sm90_ue8m0_fi(x, w, ws, (128, 128), output=out, direct_output=False)
        )
        self.assertFalse(
            can_use_sm90_ue8m0_fi(
                x, w, ws, (128, 128), output=out.view(2624, 6), direct_output=True
            )
        )
        self.assertFalse(can_use_sm90_ue8m0_fi(x, w, ws, (128, 128), bias=bias.float()))
        # Aliasing rejection (output shares storage or overlaps byte range with input_2d)
        w_sq = torch.zeros((6144, 6144), device=dev, dtype=torch.float8_e4m3fn)
        ws_sq = torch.ones((48, 48), device=dev, dtype=torch.float32)
        self.assertFalse(
            can_use_sm90_ue8m0_fi(
                x, w_sq, ws_sq, (128, 128), output=x, direct_output=True
            )
        )
        # On Hopper SM90 + CUDA >= 12.8 with FlashInfer installed, capability probe MUST be True
        ok_sup, fi_fn = integ.probe_flashinfer_sm90_ue8m0_support(dev)
        self.assertTrue(ok_sup)
        self.assertIsNotNone(fi_fn)
        self.assertTrue(integ._supports_sm90_ue8m0_fi(dev))

    def test_04b_stock_sglang_ue8m0_tma_produces_int32_incompatible_with_sm90_flashinfer(
        self,
    ):
        """Regression evidence: stock SGLang column_major+tma+ue8m0 returns packed int32 scales,
        which SM90 FlashInfer rejects (requiring float32 power-of-two TMA scales) across M in {1,6,16,32,64}."""
        from flashinfer.gemm import fp8_blockscale_gemm_sm90 as fi  # type: ignore

        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        dev = torch.device("cuda:0")
        w = torch.zeros((2624, 6144), device=dev, dtype=torch.float8_e4m3fn)
        ws = torch.ones((21, 48), device=dev, dtype=torch.float32)
        for m in (1, 6, 16, 32, 64):
            with self.subTest(M=m):
                x = torch.randn((m, 6144), device=dev, dtype=torch.bfloat16)
                q_stock, s_stock = u.sglang_per_token_group_quant_fp8(
                    x,
                    128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                self.assertEqual(s_stock.dtype, torch.int32)
                with self.assertRaisesRegex(Exception, "float32|int32"):
                    fi(
                        q_stock,
                        w,
                        input_scale=s_stock,
                        weight_scale=ws,
                        out_dtype=torch.bfloat16,
                        backend="deepgemm",
                    )

    def test_05_arbitrary_k_and_partial_n_gemm_bit_parity(self):
        from flashinfer.gemm import fp8_blockscale_gemm_sm90 as fi  # type: ignore

        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        integ = _import_integration()
        can_use_sm90_ue8m0_fi = integ.can_use_sm90_ue8m0_fi
        run_sm90_ue8m0_fi_gemm = integ.run_sm90_ue8m0_fi_gemm

        dev = torch.device("cuda:0")
        torch.manual_seed(42)
        shapes = [
            (2624, 6144),  # partial N block (N % 128 == 64)
            (6144, 128),  # G=1
            (6144, 256),  # G=2 (TP8 shared down)
            (6144, 384),  # G=3 (odd G)
            (6144, 512),  # G=4 (TP4 shared down)
            (6144, 640),  # G=5
            (6144, 896),  # G=7
            (512, 6144),  # small N
            (3072, 6144),  # TP8 dense gate/up
            (6144, 1536),  # TP8 dense down
            (2048, 2048),  # Q-B
            (6144, 7168),  # G=56
        ]
        dg = u.deepgemm_w8a8_block_fp8_linear_with_fallback
        for n, k in shapes:
            w = (
                (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5)
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
            )
            ws = (
                torch.rand(
                    ((n + 127) // 128, k // 128), device=dev, dtype=torch.float32
                )
                * 0.05
                + 1e-3
            )
            for m in (1, 6, 16, 31):
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                self.assertTrue(can_use_sm90_ue8m0_fi(x, w, ws, (128, 128)))
                y_ref = dg(x, w, [128, 128], ws, act_scale_ue8m0=True)
                y_new = run_sm90_ue8m0_fi_gemm(x, w, ws, fi_gemm_fn=fi)
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(y_ref.view(torch.int16), y_new.view(torch.int16)),
                    f"Bit mismatch at M={m}, N={n}, K={k}",
                )
            # Positive bias addition bit-exactness check on M=6
            bias_v = torch.randn((n,), device=dev, dtype=torch.bfloat16)
            xb = torch.randn((6, k), device=dev, dtype=torch.bfloat16)
            yb_ref = dg(xb, w, [128, 128], ws, bias=bias_v, act_scale_ue8m0=True)
            yb_new = run_sm90_ue8m0_fi_gemm(xb, w, ws, fi_gemm_fn=fi, bias=bias_v)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(yb_ref.view(torch.int16), yb_new.view(torch.int16)),
                f"Bias bit mismatch at N={n}, K={k}",
            )

    def test_06_cuda_graph_capture_and_mutated_replay(self):
        from flashinfer.gemm import fp8_blockscale_gemm_sm90 as fi  # type: ignore

        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        run_sm90_ue8m0_fi_gemm = _import_integration().run_sm90_ue8m0_fi_gemm

        dev = torch.device("cuda:0")
        dg = u.deepgemm_w8a8_block_fp8_linear_with_fallback
        torch.manual_seed(99)
        n, k = 2624, 6144
        w = (
            (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        ws = (
            torch.rand(((n + 127) // 128, k // 128), device=dev, dtype=torch.float32)
            * 0.05
            + 1e-3
        )

        for m in (1, 3, 4, 6, 31):
            x_buf = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
            out_buf = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            out_ptr = out_buf.data_ptr()

            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(device=dev))
            with torch.cuda.stream(side):
                run_sm90_ue8m0_fi_gemm(
                    x_buf, w, ws, fi_gemm_fn=fi, output=out_buf, direct_output=True
                )
            torch.cuda.current_stream(device=dev).wait_stream(side)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_sm90_ue8m0_fi_gemm(
                    x_buf, w, ws, fi_gemm_fn=fi, output=out_buf, direct_output=True
                )

            # Force allocator churn between capture and replay
            _churn = [torch.empty((1024, 1024), device=dev) for _ in range(4)]
            del _churn

            for step in range(4):
                x_new = torch.randn_like(x_buf) * (step + 1.25)
                x_buf.copy_(x_new)
                out_buf.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                self.assertEqual(out_buf.data_ptr(), out_ptr)
                self.assertTrue(torch.isfinite(out_buf).all().item())
                y_ref = dg(x_new, w, [128, 128], ws, act_scale_ue8m0=True)
                self.assertTrue(
                    torch.equal(out_buf.view(torch.int16), y_ref.view(torch.int16))
                )

    def test_07_bias_direct_output_and_cross_device_context(self):
        """Verify bias + direct_output=True bit-exactness, M=1/31/32 boundaries,
        and CUDA device-context isolation across both quant and FlashInfer GEMM."""
        from flashinfer.gemm import fp8_blockscale_gemm_sm90 as fi  # type: ignore

        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        integ = _import_integration()
        dg = u.deepgemm_w8a8_block_fp8_linear_with_fallback
        target_dev = torch.device(
            "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
        )
        n, k = 2624, 6144

        # Keep current CUDA device on cuda:0 while executing on target_dev (cuda:1 on multi-GPU).
        torch.cuda.set_device(0)
        torch.manual_seed(123)
        w = (
            (torch.randn((n, k), device=target_dev, dtype=torch.float32) * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        ws = (
            torch.rand(
                ((n + 127) // 128, k // 128), device=target_dev, dtype=torch.float32
            )
            * 0.05
            + 1e-3
        )
        bias = torch.randn((n,), device=target_dev, dtype=torch.bfloat16)

        for m in (1, 31):
            x = torch.randn((m, k), device=target_dev, dtype=torch.bfloat16)
            out_buf = torch.empty((m, n), device=target_dev, dtype=torch.bfloat16)
            out_ptr = out_buf.data_ptr()
            self.assertTrue(
                integ.can_use_sm90_ue8m0_fi(
                    x, w, ws, (128, 128), bias=bias, output=out_buf, direct_output=True
                )
            )
            seen_devices = []
            orig_q = integ._default_quant_fn()

            def _wrapped_q(t, _seen=seen_devices, _orig_q=orig_q):
                _seen.append(("quant", torch.cuda.current_device()))
                return _orig_q(t)

            def _wrapped_fi(*args, _seen=seen_devices, _fi=fi, **kwargs):
                _seen.append(("fi", torch.cuda.current_device()))
                return _fi(*args, **kwargs)

            ret = integ.run_sm90_ue8m0_fi_gemm(
                x,
                w,
                ws,
                fi_gemm_fn=_wrapped_fi,
                quant_fn=_wrapped_q,
                bias=bias,
                output=out_buf,
                direct_output=True,
            )
            torch.cuda.synchronize(target_dev)
            self.assertEqual(
                seen_devices, [("quant", target_dev.index), ("fi", target_dev.index)]
            )
            self.assertEqual(torch.cuda.current_device(), 0)
            self.assertIs(ret, out_buf)
            self.assertEqual(ret.data_ptr(), out_ptr)
            # Compute upstream DeepGEMM reference on cuda:0 because deep_gemm's
            # in-process get_mn_major_tma_aligned_tensor driver kernel handle is
            # bound to the device context where it was first compiled (cuda:0 in
            # earlier tests) and raises CUDA_ERROR_INVALID_HANDLE on cuda:1.
            ref_dev = torch.device("cuda:0")
            if target_dev == ref_dev:
                y_ref = dg(x, w, [128, 128], ws, bias=bias, act_scale_ue8m0=True)
                torch.cuda.synchronize(target_dev)
                self.assertTrue(
                    torch.equal(ret.view(torch.int16), y_ref.view(torch.int16))
                )
            else:
                with torch.cuda.device(ref_dev):
                    y_ref = dg(
                        x.to(ref_dev),
                        w.to(ref_dev),
                        [128, 128],
                        ws.to(ref_dev),
                        bias=bias.to(ref_dev),
                        act_scale_ue8m0=True,
                    )
                torch.cuda.synchronize(ref_dev)
                self.assertTrue(
                    torch.equal(
                        ret.to(ref_dev).view(torch.int16), y_ref.view(torch.int16)
                    )
                )

        # M=32 must be rejected by guard
        x32 = torch.randn((32, k), device=target_dev, dtype=torch.bfloat16)
        self.assertFalse(integ.can_use_sm90_ue8m0_fi(x32, w, ws, (128, 128)))

    def test_08_real_patched_dispatcher_policy_and_fallback(self):
        """Regression test against real patched SGLang dispatcher + fallback when wired."""
        from unittest import mock

        from sglang.srt.environ import envs  # type: ignore
        from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

        if not hasattr(envs, "SGLANG_ENABLE_SM90_UE8M0_FI"):
            self.skipTest(
                "Running standalone without patched SGLang environ/fp8_utils wiring"
            )

        dg = u.deepgemm_w8a8_block_fp8_linear_with_fallback
        # 1. Flag OFF -> no use_sm90_ue8m0_fi
        with mock.patch.dict(
            os.environ,
            {"SGLANG_ENABLE_SM90_UE8M0_FI": "0", "SGLANG_ENABLE_FP8_BLOCK_GEMV": "0"},
        ):
            fn_off = u.dispatch_w8a8_block_fp8_linear([128, 128], act_scale_ue8m0=True)
            self.assertIs(getattr(fn_off, "func", fn_off), dg)
            self.assertFalse(
                getattr(fn_off, "keywords", {}).get("use_sm90_ue8m0_fi", False)
            )

        # 2. Flag ON (auto backend) -> preserves callable identity & sets use_sm90_ue8m0_fi=True
        #    for both list [128, 128] and tuple (128, 128) weight_block_size
        with mock.patch.dict(
            os.environ,
            {"SGLANG_ENABLE_SM90_UE8M0_FI": "1", "SGLANG_ENABLE_FP8_BLOCK_GEMV": "0"},
        ):
            fn_on = u.dispatch_w8a8_block_fp8_linear([128, 128], act_scale_ue8m0=True)
            self.assertIs(getattr(fn_on, "func", fn_on), dg)
            self.assertTrue(
                getattr(fn_on, "keywords", {}).get("use_sm90_ue8m0_fi", False)
            )

            fn_on_tup = u.dispatch_w8a8_block_fp8_linear(
                (128, 128), act_scale_ue8m0=True
            )
            self.assertIs(getattr(fn_on_tup, "func", fn_on_tup), dg)
            self.assertTrue(
                getattr(fn_on_tup, "keywords", {}).get("use_sm90_ue8m0_fi", False)
            )

            # Non-UE8M0 negative control
            fn_non = u.dispatch_w8a8_block_fp8_linear([128, 128], act_scale_ue8m0=False)
            self.assertFalse(
                getattr(fn_non, "keywords", {}).get("use_sm90_ue8m0_fi", False)
            )

        # 3. GEMV opt-out (via SGLANG_ENABLE_FP8_BLOCK_GEMV=1) must disable use_sm90_ue8m0_fi
        with mock.patch.dict(
            os.environ,
            {"SGLANG_ENABLE_SM90_UE8M0_FI": "1", "SGLANG_ENABLE_FP8_BLOCK_GEMV": "1"},
        ):
            fn_gemv = u.dispatch_w8a8_block_fp8_linear([128, 128], act_scale_ue8m0=True)
            self.assertFalse(
                getattr(fn_gemv, "keywords", {}).get("use_sm90_ue8m0_fi", False)
            )

        # 4. Deterministic / batch-invariant opt-out (if _h20_swapab_opt_out present) must disable use_sm90_ue8m0_fi
        if hasattr(u, "_h20_swapab_opt_out"):
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_ENABLE_SM90_UE8M0_FI": "1",
                        "SGLANG_ENABLE_FP8_BLOCK_GEMV": "0",
                    },
                ),
                mock.patch.object(u, "_h20_swapab_opt_out", return_value=True),
            ):
                fn_det = u.dispatch_w8a8_block_fp8_linear(
                    [128, 128], act_scale_ue8m0=True
                )
                self.assertFalse(
                    getattr(fn_det, "keywords", {}).get("use_sm90_ue8m0_fi", False)
                )

        # 5. Live patched execution across M=1, 31, 32 + bias + direct output + torch.compiler.is_compiling() fallback
        dev = torch.device("cuda:0")
        n, k = 2624, 6144
        w = (
            (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        ws = (
            torch.rand(((n + 127) // 128, k // 128), device=dev, dtype=torch.float32)
            * 0.05
            + 1e-3
        )
        bias = torch.randn((n,), device=dev, dtype=torch.bfloat16)
        with mock.patch.dict(
            os.environ,
            {"SGLANG_ENABLE_SM90_UE8M0_FI": "1", "SGLANG_ENABLE_FP8_BLOCK_GEMV": "0"},
        ):
            fn_on = u.dispatch_w8a8_block_fp8_linear([128, 128], act_scale_ue8m0=True)
            for m in (1, 31, 32):
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                out_buf = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
                y_on = fn_on(x, w, [128, 128], ws, bias=bias, output=out_buf)
                y_ref = dg(x, w, [128, 128], ws, bias=bias, act_scale_ue8m0=True)
                torch.cuda.synchronize()
                self.assertIs(y_on, out_buf)
                self.assertTrue(
                    torch.equal(y_on.view(torch.int16), y_ref.view(torch.int16))
                )

            # Compiling fallback must not invoke run_sm90_ue8m0_fi_gemm
            integ = _import_integration()
            x6 = torch.randn((6, k), device=dev, dtype=torch.bfloat16)
            with (
                mock.patch.object(torch.compiler, "is_compiling", return_value=True),
                mock.patch.object(
                    integ,
                    "run_sm90_ue8m0_fi_gemm",
                    side_effect=AssertionError("Must not call FI while compiling"),
                ),
            ):
                y_comp = fn_on(x6, w, [128, 128], ws)
                y_ref6 = dg(x6, w, [128, 128], ws, act_scale_ue8m0=True)
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(y_comp.view(torch.int16), y_ref6.view(torch.int16))
                )

    def test_09_non_finite_inf_no_sign_flip(self):
        """Verify +-Inf does not underflow inv_scale bitcast to -Inf for finite neighbors."""
        quant_fn = _import_quant().per_token_group_quant_fp8_ue8m0_tma
        dev = torch.device("cuda:0")
        x = torch.ones((2, 128), device=dev, dtype=torch.bfloat16)
        x[0, 0] = float("inf")
        x[1, 0] = float("-inf")
        q, s = quant_fn(x)
        torch.cuda.synchronize()
        self.assertTrue(torch.isinf(s[0, 0]).item())
        self.assertTrue(torch.isinf(s[1, 0]).item())
        # Finite entries in the same group must scale by 0.0 -> 0.0 (never -Inf / NaN)
        q_finite_neighbors = q[:, 1:].to(torch.float32)
        self.assertTrue(torch.isfinite(q_finite_neighbors).all().item())
        self.assertTrue((q_finite_neighbors == 0.0).all().item())


if __name__ == "__main__":
    unittest.main()
