"""gfx950 test: one AITER ASM FP4 GEMM over a packed Qwen3.5 GDN in_proj
(qkvz in ASM layout + in_proj_ba as a padded tail) against the separate
qkvz ASM GEMM and an exact reference for the in_proj_ba rows, and the
warm-up gates that decide whether Qwen3_5GatedDeltaNet packs at all."""

import gc
import os
import types
import unittest
from unittest import mock

import torch

from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_RUNNABLE = is_hip() and is_gfx95_supported() and get_bool_env_var("SGLANG_USE_AITER")


def _make_layer(scheme, n, k, gen):
    layer = torch.nn.Module()
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    # E8M0 2^-7..2^0 keeps the outputs well inside bf16 range.
    scale = torch.randint(120, 128, (n, k // 32), dtype=torch.uint8, generator=gen)
    layer.weight = torch.nn.Parameter(weight.cuda(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.cuda(), requires_grad=False)
    raw = (weight.cuda(), scale.cuda())
    scheme.process_weights_after_loading(layer)
    return layer, raw


def _dequant(codes, scale, values):
    """Row-major fp4x2 codes and E8M0 scales to float32."""
    rows, k_packed = codes.shape
    lut = torch.tensor(values, dtype=torch.float32, device=codes.device)
    vals = torch.empty(rows, k_packed * 2, dtype=torch.float32, device=codes.device)
    vals[:, 0::2] = lut[(codes & 0xF).long()]
    vals[:, 1::2] = lut[(codes >> 4).long()]
    scale = torch.exp2(scale.view(torch.uint8).float() - 127.0)
    return (vals.view(rows, -1, 32) * scale.unsqueeze(-1)).view(rows, -1)


def _unswizzle_scale(scale):
    rows, cols = scale.shape
    return (
        scale.view(torch.uint8)
        .view(rows // 32, cols // 8, 4, 16, 2, 2, 1)
        .permute(0, 5, 3, 1, 4, 2, 6)
        .reshape(rows, cols)
    )


def _make_gdn(out_dtype=torch.bfloat16):
    """GDN stand-in with Quark MXFP4 in_proj at the Qwen3.8-27B TP2 shape."""
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    gen = torch.Generator().manual_seed(0)
    scheme = quark_w4a4_mxfp4.QuarkW4A4MXFP4({}, {})
    scheme.out_dtype = out_dtype
    projections = torch.nn.ModuleDict()
    with mock.patch.object(quark_w4a4_mxfp4, "_use_aiter_asm_fp4_gemm", True):
        for name, rows in (("in_proj_qkvz", 8192), ("in_proj_ba", 48)):
            layer, _ = _make_layer(scheme, rows, 5120, gen)
            layer.scheme, layer.bias, layer.quant_method = scheme, None, object()
            layer.forward = lambda x, m=layer: (scheme.apply_weights(m, x), None)
            projections[name] = layer
    gdn = types.SimpleNamespace(
        config=types.SimpleNamespace(model_type="qwen3_5_text"),
        in_proj_qkvz=projections["in_proj_qkvz"],
        in_proj_ba=projections["in_proj_ba"],
        _fused_in_proj_weight=None,
        _fused_in_proj_scale=None,
        _fused_in_proj_mxfp4=False,
        _fused_in_proj_sources=None,
        alt_stream=None,
        _fused_input_proj_cpu_enabled=types.SimpleNamespace(value=False),
    )
    for name in (
        "finalize_fused_in_proj",
        "_finalize_fused_fp8_in_proj",
        "_finalize_fused_mxfp4_in_proj",
        "_packed_mxfp4_in_proj",
        "_fused_fp8_in_proj_sources_valid",
        "_forward_input_proj",
    ):
        method = getattr(Qwen3_5GatedDeltaNet, name)
        setattr(gdn, name, types.MethodType(method, gdn))
    return gdn, projections


def _finalize(gdn, memory_saver=False, deterministic=False, te_seed=False):
    from sglang.srt.models import qwen3_5

    exec_config = types.SimpleNamespace(
        features=types.SimpleNamespace(enable_memory_saver=memory_saver),
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic
        ),
    )
    model_config = types.SimpleNamespace(
        remote_instance_weight_loader_start_seed_via_transfer_engine=te_seed,
        load_format="auto",
    )
    lora = types.SimpleNamespace(enable_lora=False, lora_paths=None)
    parallel = types.SimpleNamespace(pp_size=1)
    with (
        mock.patch.object(qwen3_5, "get_exec", return_value=exec_config),
        mock.patch.object(qwen3_5, "get_model", return_value=model_config),
        mock.patch.object(qwen3_5, "get_lora", return_value=lora),
        mock.patch.object(qwen3_5, "get_parallel", return_value=parallel),
        mock.patch.dict(os.environ, {"SGLANG_QWEN35_PACKED_IN_PROJ": "1"}),
    ):
        gdn.finalize_fused_in_proj()


@unittest.skipUnless(_RUNNABLE, "requires HIP gfx950 with SGLANG_USE_AITER=1")
class TestPackedMxfp4InProjGates(CustomTestCase):
    def test_packing_eligibility(self):
        from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
            register_memory_region,
        )

        engine = types.SimpleNamespace(register_memory=lambda address, size: 0)
        for case, out_dtype, kwargs, packs in (
            ("default", torch.bfloat16, {}, True),
            ("transfer_engine_seed", torch.bfloat16, {"te_seed": True}, False),
            ("memory_saver", torch.bfloat16, {"memory_saver": True}, False),
            ("deterministic", torch.bfloat16, {"deterministic": True}, False),
            ("fp16", torch.float16, {}, False),
        ):
            with self.subTest(case=case):
                gdn, projections = _make_gdn(out_dtype)
                published = register_memory_region(projections, engine)
                gc.collect()  # the earlier cases' fakes are reference cycles
                allocated = torch.cuda.memory_allocated()
                _finalize(gdn, **kwargs)
                live = {
                    name: (param.data_ptr(), param.numel(), param.element_size())
                    for name, param in projections.named_parameters()
                }
                self.assertEqual(gdn._fused_in_proj_weight is not None, packs)
                self.assertEqual(hasattr(gdn, "_derived_weight_cache_error"), packs)
                if packs:
                    self.assertNotEqual(live, published)
                else:
                    self.assertEqual(live, published)
                    self.assertEqual(torch.cuda.memory_allocated(), allocated)

    def test_deterministic_rows_do_not_depend_on_batch_size(self):
        gdn, _ = _make_gdn()
        # in_proj_ba row 0 reads only lane 1 of each activation row, where the
        # packed and separate activation quantizers round 0.375 differently.
        gdn.in_proj_ba.weight.data[0] = 0
        gdn.in_proj_ba.weight.data[0, 0] = 0x20  # lane 1 = 1.0, lane 0 = 0
        gdn.in_proj_ba.weight_scale.data[0] = 127  # E8M0 2^0
        _finalize(gdn, deterministic=True)
        x = torch.zeros(65, 5120, dtype=torch.bfloat16, device="cuda")
        x[:, 0], x[:, 1] = 6.5, 0.375
        small = gdn._forward_input_proj(x[:64])[1]
        large = gdn._forward_input_proj(x)[1]
        self.assertEqual(small[0, 0].item(), large[0, 0].item())


@unittest.skipUnless(_RUNNABLE, "requires HIP gfx950 with SGLANG_USE_AITER=1")
class TestPackedMxfp4InProjGpu(CustomTestCase):
    def test_packed_gemm_matches_separate_projections(self):
        from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4

        # Qwen3.8-27B GDN in_proj per rank: K=5120, in_proj_qkvz N=16384 and
        # in_proj_ba N=96 at TP1, half of each at TP2.
        k = 5120
        gen = torch.Generator().manual_seed(0)
        scheme = quark_w4a4_mxfp4.QuarkW4A4MXFP4({}, {})
        scheme.out_dtype = torch.bfloat16
        out_ref = torch.empty(0, dtype=torch.bfloat16, device="cuda")
        for n_qkvz, n_ba in ((16384, 96), (8192, 48)):
            with mock.patch.object(quark_w4a4_mxfp4, "_use_aiter_asm_fp4_gemm", True):
                qkvz, _ = _make_layer(scheme, n_qkvz, k, gen)
                ba, (ba_w, ba_s) = _make_layer(scheme, n_ba, k, gen)
            self.assertTrue(qkvz.use_aiter_asm_fp4_gemm)
            self.assertFalse(ba.use_aiter_asm_fp4_gemm)

            weight, scale = quark_w4a4_mxfp4.pack_asm_fp4_weight_tail(
                qkvz.weight.data,
                qkvz.weight_scale.data,
                ba.weight.data,
                ba.weight_scale.data,
            )
            ba_ref_w = _dequant(ba_w, ba_s, quark_w4a4_mxfp4._MXFP4_VALUES)
            for m in (1, 2, 7, 16, 33, 64):
                with self.subTest(n_qkvz=n_qkvz, m=m):
                    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                    x_q, x_scales = quark_w4a4_mxfp4.per_1x32_f4_quant(x)
                    packed = quark_w4a4_mxfp4.gemm_a4w4(
                        x_q, weight, x_scales, scale, out_ref
                    )
                    # The separate ASM GEMM quantizes x the same way; only the
                    # kernel config (tuned per N) may change the summation order.
                    qkvz_out = scheme.apply_weights(qkvz, x)
                    torch.testing.assert_close(
                        packed[:, :n_qkvz].float(),
                        qkvz_out.float(),
                        rtol=1e-2,
                        atol=1e-3 * qkvz_out.float().abs().max().item(),
                    )
                    # in_proj_ba rows: exact dequantized operands, fp32 matmul.
                    x_ref = _dequant(
                        x_q.view(torch.uint8),
                        _unswizzle_scale(x_scales)[:m, : k // 32],
                        quark_w4a4_mxfp4._MXFP4_VALUES,
                    )
                    ba_ref = x_ref @ ba_ref_w.t()
                    torch.testing.assert_close(
                        packed[:, n_qkvz : n_qkvz + n_ba].float(),
                        ba_ref,
                        rtol=1e-2,
                        atol=1e-3 * ba_ref.abs().max().item(),
                    )
                    self.assertTrue(bool((packed[:, n_qkvz + n_ba :] == 0).all()))


if __name__ == "__main__":
    unittest.main()
