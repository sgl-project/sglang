"""The gfx950 native MXFP8 GEMV and the native / aiter dense routes against fp64 and the bf16-dequant route: within one bf16 ulp, repeatable, batch-invariant."""

import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import mxfp8_aiter_gfx95
from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import bf16_dequant_blockscaled_linear
from sglang.kernels.ops.gemm.mxfp8_native_amd_gfx95 import (
    mxfp8_gemv,
    mxfp8_native_blockscaled_linear,
    prepare_mxfp8_native_weight,
)
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
    Fp8GridActivation,
    Mxfp8Activation,
    dequant_block_fp8_weight_to_bf16,
    fake_quant_fp8_activation,
    fp8_grid_quantize,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_hip, fp8_utils
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    dispatch_block_fp8_mxfp8_linear,
    unshuffle_aiter_fp8_weight,
)
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


# (N, K): a TP4 projection and the TP4 shared-expert down projection (K = 576, whose tail short
# of a 128-wide step is zero-padded in the weight and masked in the activation).
SHAPES = [
    (1792, 5120),
    (5120, 576),
]


def _quant_weight_block32(w: torch.Tensor):
    """fp8 e4m3 weight with one ue8m0 (power of two, fp32) scale per 32x32 block, ceil rule;
    a last row block short of 32 rows gets its own scale, as in a checkpoint."""
    n, k = w.shape
    row_blocks = -(-n // 32)
    padded = torch.nn.functional.pad(w.float(), (0, 0, 0, row_blocks * 32 - n))
    blocks = padded.view(row_blocks, 32, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (blocks / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(row_blocks * 32, k)[:n], torch.exp2(e).view(row_blocks, k // 32)


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 scaled-MFMA kernel")
class TestMxfp8GemvGfx95(CustomTestCase):
    def _make(self, n, k, m, seed=0):
        torch.manual_seed(seed)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        w = w * torch.exp2(torch.randint(-4, 3, (n, 1), device="cuda").float()).to(
            w.dtype
        )
        wq, ws = _quant_weight_block32(w)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        x = x * torch.exp2(torch.randint(-3, 4, (m, 1), device="cuda").float()).to(
            x.dtype
        )
        return wq, ws, x

    def test_matches_fp64_reference_and_both_encodings_agree(self):
        for n, k in SHAPES:
            for m in (1, 17):
                wq, ws, x = self._make(n, k, m)
                w_sh, ws8 = prepare_mxfp8_native_weight(wq, ws, [32, 32])
                xq, xs = fp8_grid_quantize(x)
                x_fq = fake_quant_fp8_activation(x)
                w_deq = dequant_block_fp8_weight_to_bf16(wq, ws, [32, 32])
                ref = x_fq.double() @ w_deq.double().t()

                out_fp8 = mxfp8_gemv(xq, w_sh, ws8, xs)
                out_bf16 = mxfp8_gemv(x, w_sh, ws8)
                out_grid = mxfp8_gemv(x_fq, w_sh, ws8)
                self.assertTrue(torch.equal(out_fp8, out_bf16), (n, k, m))
                self.assertTrue(torch.equal(out_fp8, out_grid), (n, k, m))
                # fp32 accumulation vs fp64: within bf16 output rounding of the reference.
                err = (out_fp8.double() - ref).abs()
                tol = 2.0**-7 * ref.abs() + 2.0**-7 * ref.abs().max()
                self.assertTrue(
                    bool((err <= tol).all()), (n, k, m, (err / tol).max().item())
                )

    def test_non_finite_activations_encode_alike(self):
        """A NaN or +-inf in a bf16 activation quantizes in the GEMV as fp8_grid_quantize does
        (codes clamped to +-448, NaN to -448), so the input encoding cannot decide whether
        the row turns into NaN."""
        n, k = 96, 384
        wq, ws, _ = self._make(n, k, 1)
        w_sh, ws8 = prepare_mxfp8_native_weight(wq, ws, [32, 32])
        for bad in (float("nan"), float("inf"), float("-inf")):
            x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
            x[0, 5] = bad
            xq, xs = fp8_grid_quantize(x)
            out_bf16 = mxfp8_gemv(x, w_sh, ws8)
            out_fp8 = mxfp8_gemv(xq, w_sh, ws8, xs)
            self.assertTrue(
                torch.equal(out_bf16.view(torch.int16), out_fp8.view(torch.int16)), bad
            )


ROUTE_SHAPES = [(1792, 5120), (5120, 576)]
# the dot_scaled tiles of the 64-row and 4096-row buckets (the gemv test covers M <= 32)
MS = (33, 1025)


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 native MXFP8 route")
class TestMxfp8NativeRouteGfx95(CustomTestCase):
    def _weights(self, n, k, seed=0):
        torch.manual_seed(seed)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        wq, ws = _quant_weight_block32(w)
        w_sh, ws8 = prepare_mxfp8_native_weight(wq, ws, [32, 32])
        w_bf16 = dequant_block_fp8_weight_to_bf16(wq, ws, [32, 32])
        return w_sh, ws8, w_bf16

    def test_within_one_bf16_ulp_of_the_bf16_route(self):
        for n, k in ROUTE_SHAPES:
            w_sh, ws8, w_bf16 = self._weights(n, k)
            for m in MS:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                # groups whose amax is below the 1e-10 floor, where a quantizer off the CUDA rule diverges
                x[0] *= 1e-13
                ref = bf16_dequant_blockscaled_linear(x, w_bf16)
                out = mxfp8_native_blockscaled_linear(x, w_sh, ws8)
                # same products, different fp32 summation order: within one bf16 ulp of the row's largest output
                row_max = ref.float().abs().amax(dim=1, keepdim=True).clamp(min=1.0)
                ulp_of_row_max = torch.exp2(torch.floor(torch.log2(row_max)) - 7)
                diff = (out.float() - ref.float()).abs()
                self.assertTrue(
                    bool((diff <= ulp_of_row_max).all()),
                    (n, k, m, (diff / ulp_of_row_max).max().item()),
                )
                # the fp8-grid input and the fp8 + scales input must give the same result as the plain bf16 input
                out_grid = mxfp8_native_blockscaled_linear(
                    fake_quant_fp8_activation(x), w_sh, ws8
                )
                self.assertTrue(torch.equal(out_grid, out), (n, k, m))
                xq, xs = fp8_grid_quantize(x)
                out_q = mxfp8_native_blockscaled_linear(xq, w_sh, ws8, input_scale=xs)
                self.assertTrue(torch.equal(out_q, out), (n, k, m))


def _aiter_mxfp8_gemm_available() -> bool:
    try:
        from aiter.ops.triton.gemm.basic import (  # noqa: F401
            gemm_a8w8_blockscale_group32,
        )
    except ImportError:
        return False
    return True


def _can_test_preshuffled_mxfp8(w_scale_block: str = "32x32") -> bool:
    if not (is_hip() and is_gfx95_supported() and _aiter_mxfp8_gemm_available()):
        return False
    return mxfp8_aiter_gfx95.aiter_has_preshuffled_mxfp8(w_scale_block)


def _quant_weight_1x32(w: torch.Tensor):
    n, k = w.shape
    blocks = w.float().view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (blocks / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn)
    scale_u8 = (e.to(torch.int32) + 127).to(torch.uint8).view(n, k // 32)
    return q.view(n, k), scale_u8


def _dequant_weight_1x32(wq: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    n, k = wq.shape
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (
        (wq.float().view(n, k // 32, 32) * scale_f32.unsqueeze(-1))
        .to(torch.bfloat16)
        .view(n, k)
    )


# decode / verify rows and the dot_scaled buckets the native test covers
AITER_MS = (1, 6, 33, 1025)


@unittest.skipUnless(
    is_hip() and is_gfx95_supported() and _aiter_mxfp8_gemm_available(),
    "gfx950 aiter MXFP8 route (ROCm/aiter#5750)",
)
class TestMxfp8AiterRouteGfx95(CustomTestCase):
    def _route(self, wq, ws):
        """apply_dense of a layer on the aiter route, its weights processed as at load time."""
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(wq.clone(), requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(ws.clone(), requires_grad=False)
        layer.block_fp8_mxfp8_ready = True
        backend = Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER
        method = types.SimpleNamespace(
            mxfp8_dense_backend=backend,
            weight_block_size=[32, 32],
            w8a8_mxfp8_linear=dispatch_block_fp8_mxfp8_linear(backend),
        )
        fp8_hip.process_dense_weights(method, layer, None)
        route = lambda x: fp8_hip.apply_dense(method, layer, x, None)
        route.layer = layer
        return route

    def test_within_one_bf16_ulp_of_the_bf16_route(self):
        self._check_route(AITER_MS)

    @unittest.skipUnless(
        _can_test_preshuffled_mxfp8(), "aiter FlyDSL MXFP8 GEMM (ROCm/aiter#5896)"
    )
    def test_preshuffled_weight_within_one_bf16_ulp_of_the_bf16_route(self):
        # 2049: a prefill row count, which the preshuffled weight also serves
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(True):
            self._check_route(AITER_MS + (2049,), preshuffled=True)

    def _check_route(self, ms, preshuffled=False):
        for n, k in ROUTE_SHAPES:
            torch.manual_seed(0)
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
            wq, ws = _quant_weight_block32(w)
            w_bf16 = dequant_block_fp8_weight_to_bf16(wq, ws, [32, 32])
            route = self._route(wq, ws)
            self.assertEqual(route.layer.mxfp8_aiter_preshuffled, preshuffled, (n, k))
            for m in ms:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                ref = bf16_dequant_blockscaled_linear(x, w_bf16)
                out = route(x)
                row_max = ref.float().abs().amax(dim=1, keepdim=True).clamp(min=1.0)
                ulp_of_row_max = torch.exp2(torch.floor(torch.log2(row_max)) - 7)
                diff = (out.float() - ref.float()).abs()
                self.assertTrue(
                    bool((diff <= ulp_of_row_max).all()),
                    (n, k, m, (diff / ulp_of_row_max).max().item()),
                )
                # the producers' fp8-grid and fp8 + scales operands quantize to the same codes
                out_grid = route(Fp8GridActivation(fake_quant_fp8_activation(x)))
                self.assertTrue(torch.equal(out_grid, out), (n, k, m))
                xq, xs = fp8_grid_quantize(x)
                out_q = route(Mxfp8Activation(xq, xs))
                self.assertTrue(torch.equal(out_q, out), (n, k, m))


@unittest.skipUnless(
    is_hip() and is_gfx95_supported() and _can_test_preshuffled_mxfp8("1x32"),
    "gfx950 aiter 1x32 preshuffled MXFP8 GEMM",
)
class TestMxfp8Aiter1x32RouteGfx95(CustomTestCase):
    def _method(self):
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

        backend = Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER_1X32
        with mock.patch.object(
            fp8_utils, "resolve_mxfp8_dense_gemm_backend", return_value=backend
        ):
            return Fp8LinearMethod(
                Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
            )

    def _route(self, wq: torch.Tensor, scale_u8: torch.Tensor):
        method = self._method()
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(wq.clone(), requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(
            scale_u8.clone(), requires_grad=False
        )
        fp8_hip.process_dense_weights(method, layer, None)
        return method, layer

    def _assert_close(self, out, ref, msg):
        row_max = ref.float().abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        ulp = torch.exp2(torch.floor(torch.log2(row_max)) - 7)
        diff = (out.float() - ref.float()).abs()
        self.assertTrue(bool((diff <= ulp).all()), (msg, (diff / ulp).max().item()))

    def _check_shape(self, n: int, k: int, ms: tuple[int, ...], preshuffled: bool):
        torch.manual_seed(0)
        wq, scale_u8 = _quant_weight_1x32(
            torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        )
        w_bf16 = _dequant_weight_1x32(wq, scale_u8)
        method, layer = self._route(wq, scale_u8)
        self.assertEqual(layer.mxfp8_aiter_preshuffled, preshuffled, (n, k))
        self.assertEqual(layer.aiter_bpreshuffled, preshuffled, (n, k))
        if preshuffled:
            self.assertTrue(
                torch.equal(unshuffle_aiter_fp8_weight(layer.weight.data), wq), (n, k)
            )
        for m in ms:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            out = fp8_hip.apply_dense(method, layer, x, None)
            self._assert_close(
                out, bf16_dequant_blockscaled_linear(x, w_bf16), (n, k, m)
            )
            grid = Fp8GridActivation(fake_quant_fp8_activation(x))
            self.assertTrue(
                torch.equal(fp8_hip.apply_dense(method, layer, grid, None), out)
            )
            act = Mxfp8Activation(*fp8_grid_quantize(x))
            self.assertTrue(
                torch.equal(fp8_hip.apply_dense(method, layer, act, None), out)
            )

    def test_preshuffled_1x32_tp8_decode_and_prefill(self):
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(None):
            self._check_shape(1536, 7168, (4, 64, 256), preshuffled=True)

    def test_preshuffled_1x32_reload_does_not_double_shuffle(self):
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(None):
            torch.manual_seed(1)
            wq, scale_u8 = _quant_weight_1x32(
                torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
            )
            method, layer = self._route(wq, scale_u8)
            shuffled_once = layer.weight.data.clone()
            fp8_hip.process_dense_weights(method, layer, None)
            self.assertTrue(torch.equal(layer.weight.data, shuffled_once))
            method.restore_weights_before_loading(layer)
            self.assertFalse(layer.aiter_bpreshuffled or layer.weight.is_shuffled)
            self.assertTrue(torch.equal(layer.weight.data, wq))
            fp8_hip.process_dense_weights(method, layer, None)
            self.assertTrue(torch.equal(layer.weight.data, shuffled_once))

    def test_keep_plain_weight_layout_stays_unshuffled(self):
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(None):
            torch.manual_seed(2)
            wq, scale_u8 = _quant_weight_1x32(
                torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
            )
            method = self._method()
            layer = torch.nn.Module()
            layer.keep_plain_weight_layout = True
            layer.weight = torch.nn.Parameter(wq.clone(), requires_grad=False)
            layer.weight_scale_inv = torch.nn.Parameter(scale_u8, requires_grad=False)
            fp8_hip.process_dense_weights(method, layer, None)
            self.assertFalse(layer.aiter_bpreshuffled or layer.mxfp8_aiter_preshuffled)
            self.assertTrue(layer.mxfp8_aiter_use_dot_scaled)
            self.assertTrue(torch.equal(layer.weight.data, wq))
            x = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
            self._assert_close(
                fp8_hip.apply_dense(method, layer, x, None),
                bf16_dequant_blockscaled_linear(x, _dequant_weight_1x32(wq, scale_u8)),
                "keep_plain",
            )

    def test_unaligned_n_1x32_falls_back_to_plain(self):
        with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(None):
            self._check_shape(130, 512, (4, 64), preshuffled=False)


if __name__ == "__main__":
    unittest.main()
