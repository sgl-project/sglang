"""Invariants for gfx1250 native 1x32 MXFP8 dense GEMM: dispatch policy,
rank-uniform update guard, online/serialized GPU parity (split-K, untiled N/K
fallback with mixed bias, strided M=1, plain layout), CP-TP decode context,
and torch.compile fullgraph."""

import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
    _block_quant_stack_applies,
)
from sglang.srt.environ import envs
from sglang.srt.layers.cp import cp_decode_attn_tp
from sglang.srt.layers.cp.cp_decode_attn_tp import CpDecodeAttnTpContext
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization import fp8_utils, mxfp8_input
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    Fp8GemmRunnerBackend,
    Mxfp8DenseGemmBackend,
    resolve_mxfp8_dense_gemm_backend,
)
from sglang.srt.layers.quantization.mxfp8_block_convert import (
    dequant_mxfp8_2d_to_bf16,
)
from sglang.srt.layers.utils.common import linear_accepts_fp8_tuple
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


def _mxfp8_config(*, serialized: bool = True) -> Fp8Config:
    return Fp8Config(
        is_checkpoint_fp8_serialized=serialized,
        activation_scheme="dynamic",
        weight_block_size=[1, 32] if serialized else None,
        scale_fmt="ue8m0",
        use_mxfp8=True,
    )


@contextmanager
def _gfx1250_dispatch(
    *,
    native: bool = True,
    runner: Fp8GemmRunnerBackend = Fp8GemmRunnerBackend.AUTO,
    deterministic: bool = False,
):
    with (
        patch.object(fp8_utils, "_is_hip", True),
        patch.object(fp8_utils, "_is_gfx95_supported", False),
        patch.object(fp8_utils, "_is_gfx1250_supported", True),
        patch.object(fp8_utils, "_use_aiter_native_mxfp8_gfx1250", native),
        patch.object(
            mxfp8_input,
            "batch_invariant_or_deterministic",
            return_value=deterministic,
        ),
        patch.object(fp8_utils, "get_fp8_gemm_runner_backend", return_value=runner),
        patch.object(fp8_mod, "_is_hip", True),
        patch.object(fp8_mod, "_mxfp8_to_block_fp8_required", False),
        envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.override(False),
    ):
        yield


class TestGfx1250NativeMxfp8Dispatch(CustomTestCase):
    def test_dispatch_policy_and_config_guard(self):
        R, B = Fp8GemmRunnerBackend, Mxfp8DenseGemmBackend
        cases = [
            (True, R.AUTO, False, B.GFX1250_MXFP8_NATIVE),
            (True, R.AITER, False, B.GFX1250_MXFP8_NATIVE),
            (True, R.TRITON, False, B.GFX95_DOT_SCALED),
            (True, R.AUTO, True, B.GFX95_DOT_SCALED),
            (False, R.AUTO, False, B.GFX95_DOT_SCALED),
        ]
        for native, runner, det, expected in cases:
            with self.subTest(native=native, runner=runner, det=det):
                with _gfx1250_dispatch(native=native, runner=runner, deterministic=det):
                    self.assertEqual(resolve_mxfp8_dense_gemm_backend(), expected)

        with _gfx1250_dispatch(native=True):
            self.assertIsNotNone(_mxfp8_config().derived_weight_cache_error)
        with _gfx1250_dispatch(native=True, runner=R.TRITON):
            self.assertIsNone(_mxfp8_config().derived_weight_cache_error)

        with _gfx1250_dispatch(native=False, runner=R.AITER):
            with self.assertRaises(RuntimeError):
                resolve_mxfp8_dense_gemm_backend()
        with _gfx1250_dispatch(native=True, runner=R.AITER, deterministic=True):
            with self.assertRaises(ValueError):
                resolve_mxfp8_dense_gemm_backend()


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_hip()
    and is_gfx1250_supported()
    and fp8_utils._use_aiter_native_mxfp8_gfx1250,
    "Requires AMD gfx1250 GPU with native AITER MXFP8 ASM support",
)
class TestGfx1250NativeMxfp8Gpu(CustomTestCase):
    def _build_layer(
        self,
        method: Fp8LinearMethod,
        n: int,
        k: int,
        *,
        keep_plain: bool = False,
        serialized: bool = True,
    ):
        torch.manual_seed(42)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
        layer = torch.nn.Module()
        layer.tp_group = None
        layer.keep_plain_weight_layout = keep_plain
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
        )
        layer.to("cuda")
        return self._load_and_process(layer, method, w, serialized=serialized)

    def _load_and_process(
        self,
        layer: torch.nn.Module,
        method: Fp8LinearMethod,
        w: torch.Tensor,
        *,
        serialized: bool = True,
    ):
        if serialized:
            wq, ws = fp8_utils.aiter_per_group_quant(
                w,
                quant_dtype=fp8_utils.aiter_dtypes.fp8,
                group_size=32,
                scale_type=fp8_utils.aiter_dtypes.fp8_e8m0,
                scale_layout_m32k4=False,
            )
            ws = ws.view(torch.uint8)
            layer.weight.data.copy_(wq)
            layer.weight_scale_inv.data.copy_(ws)
            w_ref = dequant_mxfp8_2d_to_bf16(wq, ws).float()
        else:
            layer.weight.data.copy_(w)
            wq, ws = None, None
            w_ref = w.float()
        method.process_weights_after_loading(layer)
        return layer, wq, ws, w_ref

    def _quant_ref(
        self, x: torch.Tensor, w_ref: torch.Tensor, bias=None
    ) -> torch.Tensor:
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        xq, xs = fp8_utils.aiter_per_group_quant(
            x2d,
            quant_dtype=fp8_utils.aiter_dtypes.fp8,
            group_size=32,
            scale_type=fp8_utils.aiter_dtypes.fp8_e8m0,
            scale_layout_m32k4=False,
        )
        x_dq = dequant_mxfp8_2d_to_bf16(xq, xs.view(torch.uint8)).float()
        ref = x_dq @ w_ref.t()
        if bias is not None:
            ref = ref + bias.float()
        return ref.reshape(*x.shape[:-1], w_ref.shape[0])

    def _assert_parity(self, out: torch.Tensor, ref: torch.Tensor, tol: float = 5e-3):
        self.assertEqual(tuple(out.shape), tuple(ref.shape))
        rel_l2 = (
            (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        ).item()
        self.assertLess(rel_l2, tol)

    def test_gpu_parity_layouts_and_edges(self):
        with envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.override(False):
            method = Fp8LinearMethod(_mxfp8_config(serialized=True))
            self.assertEqual(
                method.mxfp8_dense_backend, Mxfp8DenseGemmBackend.GFX1250_MXFP8_NATIVE
            )

            # Tiled K=4096 exercises split-K=8 (M<=64 when flydsl present) and CSV path (M>64).
            for keep_plain in (False, True):
                layer, wq, ws, w_ref = self._build_layer(
                    method, 2112, 4096, keep_plain=keep_plain
                )
                if not keep_plain:
                    layer.quant_method = method
                    self.assertFalse(linear_accepts_fp8_tuple(layer))
                    self.assertFalse(_block_quant_stack_applies(wkv_linears=[layer]))
                else:
                    torch.testing.assert_close(
                        layer.weight.data.view(torch.uint8), wq.view(torch.uint8)
                    )
                    torch.testing.assert_close(layer.weight_scale_inv.data, ws)
                for m in (1, 64, 128):
                    with self.subTest(keep_plain=keep_plain, m=m):
                        x = torch.randn((m, 4096), device="cuda", dtype=torch.bfloat16)
                        b = torch.randn((2112,), device="cuda", dtype=torch.bfloat16)
                        self._assert_parity(
                            method.apply(layer, x, bias=b), self._quant_ref(x, w_ref, b)
                        )

            # Online MXFP8 quantization path.
            online_m = Fp8LinearMethod(_mxfp8_config(serialized=False))
            olayer, _, _, ow_ref = self._build_layer(
                online_m, 512, 1024, serialized=False
            )
            ox = torch.randn((8, 1024), device="cuda", dtype=torch.bfloat16)
            self._assert_parity(
                online_m.apply(olayer, ox), (ox.float() @ ow_ref.t()), tol=0.05
            )

            # Both untiled branches (N % 32 != 0 and K % 128 != 0) vs independent w_ref + mixed bias.
            for n_u, k_u in ((48, 1024), (128, 96)):
                with self.subTest(untiled=(n_u, k_u)):
                    ulayer, _, _, w_u = self._build_layer(method, n_u, k_u)
                    xu = torch.randn((4, k_u), device="cuda", dtype=torch.float16)
                    bias_u = torch.randn((n_u,), device="cuda", dtype=torch.float32)
                    out_u = method.apply(ulayer, xu, bias=bias_u)
                    self.assertEqual(out_u.dtype, torch.float16)
                    self._assert_parity(out_u, xu.float() @ w_u.t() + bias_u, tol=5e-3)

            # 3D, FP16+FP32 bias, M=1 strided row, offset-1 unaligned, M=0, and K mismatch.
            layer, _, _, w_ref = self._build_layer(method, 512, 1024)
            x3d = torch.randn((2, 3, 1024), device="cuda", dtype=torch.bfloat16)
            self._assert_parity(method.apply(layer, x3d), self._quant_ref(x3d, w_ref))

            x16 = torch.randn((4, 1024), device="cuda", dtype=torch.float16)
            b32 = torch.randn((512,), device="cuda", dtype=torch.float32)
            out16 = method.apply(layer, x16, bias=b32)
            self.assertEqual(out16.dtype, torch.float16)
            self._assert_parity(out16, self._quant_ref(x16, w_ref, b32), tol=0.01)

            x_m1_strided = torch.randn((1, 1032), device="cuda", dtype=torch.bfloat16)[
                :, :1024
            ]
            self.assertEqual(x_m1_strided.stride(), (1032, 1))
            self._assert_parity(
                method.apply(layer, x_m1_strided), self._quant_ref(x_m1_strided, w_ref)
            )

            x_unaligned = torch.randn(
                (4 * 1024 + 1,), device="cuda", dtype=torch.bfloat16
            )[1:].view(4, 1024)
            self.assertNotEqual(x_unaligned.data_ptr() % 32, 0)
            self._assert_parity(
                method.apply(layer, x_unaligned), self._quant_ref(x_unaligned, w_ref)
            )

            empty = method.apply(
                layer, torch.empty((0, 1024), device="cuda", dtype=torch.bfloat16)
            )
            self.assertEqual(tuple(empty.shape), (0, 512))
            with self.assertRaises(ValueError):
                method.apply(
                    layer, torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
                )

    def test_gpu_cp_tp_and_fullgraph_compile(self):
        with envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.override(False):
            qcfg = _mxfp8_config(serialized=True)
            fwd_batch = types.SimpleNamespace(forward_mode=ForwardMode.DECODE)

            # Real ColumnParallelLinear / RowParallelLinear with maybe_use_decode_attn_tp.
            for cls, n, k, dim in (
                (ColumnParallelLinear, 512, 1024, 0),
                (RowParallelLinear, 512, 1024, 1),
                (ColumnParallelLinear, 48, 1024, 0),
            ):
                torch.manual_seed(42)
                w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
                layer = cls(
                    k,
                    n,
                    bias=False,
                    quant_config=qcfg,
                    params_dtype=torch.bfloat16,
                    parallel_group="replicated",
                ).to("cuda")
                layer, _, _, w_ref = self._load_and_process(
                    layer, layer.quant_method, w, serialized=True
                )
                orig_w = layer.weight.data.clone()
                for rank in (0, 1):
                    parallel = types.SimpleNamespace(
                        cp_decode_attn_mode="tp", attn_cp_rank=rank, attn_cp_size=2
                    )
                    with patch.object(
                        cp_decode_attn_tp, "get_parallel", return_value=parallel
                    ):
                        ctx = CpDecodeAttnTpContext()
                    chunk = w_ref.shape[dim] // 2
                    w_shard = w_ref.narrow(dim, rank * chunk, chunk)
                    x = torch.randn(
                        (4, w_shard.shape[1]), device="cuda", dtype=torch.bfloat16
                    )
                    with (
                        patch.object(
                            cp_decode_attn_tp, "dsa_use_prefill_cp", return_value=False
                        ),
                        ctx.maybe_use_decode_attn_tp(fwd_batch, [layer]),
                    ):
                        out = layer.quant_method.apply(layer, x)
                    ref = (
                        x.float() @ w_shard.t()
                        if layer._use_mxfp8_dequant_weight
                        else self._quant_ref(x, w_shard)
                    )
                    self._assert_parity(out, ref, tol=0.01)
                torch.testing.assert_close(layer.weight.data, orig_w)

            # torch.compile(fullgraph=True) parity vs eager.
            method = Fp8LinearMethod(qcfg)
            layer, _, _, _ = self._build_layer(method, 512, 1024)
            x = torch.randn((8, 1024), device="cuda", dtype=torch.bfloat16)
            compiled = torch.compile(lambda t: method.apply(layer, t), fullgraph=True)
            torch.testing.assert_close(
                compiled(x), method.apply(layer, x), rtol=1e-2, atol=1e-2
            )


if __name__ == "__main__":
    unittest.main()
