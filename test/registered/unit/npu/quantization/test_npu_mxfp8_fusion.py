import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")

import sglang.srt.hardware_backend.npu.quantization.dtype_utils as dtype_utils

# Initialize the quantization registry as in model-config loading.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.compile_backend import (
    _register_npu_mxfp8_fusion_patterns,
)
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    npu_w8a8_mxfp8_linear,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.layer_boundary.residual.add_norm import _norm_quant_kernel
from sglang.srt.utils import is_npu


def _is_arch35_hardware() -> bool:
    if not is_npu():
        return False
    try:
        return is_npu_arch35()
    except ImportError:
        return False


class TestNPUMXFP8Fusion(CustomTestCase):
    def test_prequantized_mxfp8_tuple_skips_dynamic_quant(self):
        qx = torch.empty((6, 128), dtype=torch.float8_e4m3fn)
        xs = torch.empty((6, 2, 2), dtype=torch.uint8)
        weight = torch.empty((128, 64), dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty((2, 64, 2), dtype=torch.uint8)
        matmul_out = torch.randn((6, 64), dtype=torch.bfloat16)

        import sglang.srt.hardware_backend.npu.quantization.linear_method_npu as lm_mod

        quant_ops = MagicMock()
        matmul_ops = MagicMock()
        matmul_ops.quant_matmul.return_value = matmul_out
        with (
            patch.object(lm_mod, "npu_quant_ops", quant_ops, create=True),
            patch.object(lm_mod, "npu_matmul_ops", matmul_ops, create=True),
        ):
            out = npu_w8a8_mxfp8_linear(
                qx,
                weight,
                [64, 128],
                weight_scale,
                input_scale=xs,
            )

        quant_ops.dynamic_mx_quant.assert_not_called()
        matmul_ops.quant_matmul.assert_called_once()
        self.assertIs(matmul_ops.quant_matmul.call_args.args[0], qx)
        self.assertIs(matmul_ops.quant_matmul.call_args.kwargs["pertoken_scale"], xs)
        self.assertEqual(out.shape, (6, 64))

    def test_dtype_utils_keeps_tensor_dtype_separate_from_npu_enum(self):
        old_cache = dtype_utils._E8M0_DTYPE
        try:
            dtype_utils._E8M0_DTYPE = None
            fake_torch_npu = SimpleNamespace(float8_e8m0fnu=293)
            with (
                patch("sglang.srt.utils.is_npu", return_value=True),
                patch.dict("sys.modules", {"torch_npu": fake_torch_npu}),
            ):
                # _get_float8_e8m0fnu_dtype() must remain a real torch.dtype for tensor.view(...)
                view_dtype = dtype_utils._get_float8_e8m0fnu_dtype()
                self.assertEqual(view_dtype, getattr(torch, "float8_e8m0fnu", None))
                self.assertNotIsInstance(view_dtype, int)
                # _require_e8m0_dtype() resolves the NPU enum for operator scale_dtype args
                self.assertEqual(dtype_utils._require_e8m0_dtype(), 293)

            dtype_utils._E8M0_DTYPE = None
            with patch("sglang.srt.utils.is_npu", return_value=False):
                resolved = dtype_utils._get_float8_e8m0fnu_dtype()
            self.assertEqual(resolved, getattr(torch, "float8_e8m0fnu", None))
        finally:
            dtype_utils._E8M0_DTYPE = old_cache

    def test_add_norm_npu_mxfp8_respects_fp16_and_native_gemma_override(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        fn = _norm_quant_kernel("npu_mxfp8")
        plain_out = torch.randn((4, 64), dtype=torch.float16)
        norm = MagicMock(
            weight=torch.ones(64, dtype=torch.float16), variance_epsilon=1e-6
        )
        norm.return_value = plain_out
        x_fp16 = torch.randn((4, 64), dtype=torch.float16)

        npu_ops = MagicMock()
        with patch.object(torch.ops, "npu", npu_ops, create=True):
            out_fp16, res_fp16 = fn(norm, x_fp16, None, None)
        npu_ops.npu_rms_norm_dynamic_mx_quant.assert_not_called()
        self.assertIs(out_fp16, plain_out)
        self.assertIs(res_fp16, x_fp16)

        # GemmaRMSNorm with SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM=1 must stay on plain path
        gemma = GemmaRMSNorm(64, eps=1e-6).to(torch.bfloat16)
        x_bf16 = torch.randn((4, 64), dtype=torch.bfloat16)
        r_bf16 = torch.randn((4, 64), dtype=torch.bfloat16)
        with (
            patch.object(torch.ops, "npu", npu_ops, create=True),
            patch.object(
                envs.SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM,
                "get",
                return_value=True,
            ),
            patch.object(gemma, "forward", return_value=x_bf16) as mock_fwd,
        ):
            out_g, _ = fn(gemma, x_bf16, None, None)
        npu_ops.npu_rms_norm_dynamic_mx_quant.assert_not_called()
        mock_fwd.assert_called_once()
        self.assertIs(out_g, x_bf16)

        # Global SGLANG_FORCE_FUSED_OP_BACKEND=torch must fall back to plain read
        # for both RMSNorm and GemmaRMSNorm (with and without residual).
        from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.layers.layernorm import RMSNorm

        rms = RMSNorm(64, eps=1e-6).to(torch.bfloat16)
        prev_forced = get_fused_op_backend()
        set_fused_op_backend(KernelBackend.TORCH)
        try:
            with (
                patch.object(torch.ops, "npu", npu_ops, create=True),
                patch.object(
                    gemma, "forward_native", wraps=gemma.forward_native
                ) as mock_gemma_native,
                patch.object(
                    rms, "forward_native", wraps=rms.forward_native
                ) as mock_rms_native,
            ):
                out_g_torch, res_g_torch = fn(gemma, x_bf16, r_bf16, None)
                out_r_torch, res_r_torch = fn(rms, x_bf16, None, None)
            npu_ops.npu_rms_norm_dynamic_mx_quant.assert_not_called()
            npu_ops.npu_add_rms_norm_dynamic_mx_quant.assert_not_called()
            mock_gemma_native.assert_called_once()
            mock_rms_native.assert_called_once()
            self.assertIsInstance(out_g_torch, torch.Tensor)
            self.assertIsInstance(res_g_torch, torch.Tensor)
            self.assertIsInstance(out_r_torch, torch.Tensor)
            self.assertIs(res_r_torch, x_bf16)
        finally:
            set_fused_op_backend(prev_forced)

        # Explicitly pinned forward_native norm must also stay on plain read
        # (including while torch.compile swaps _forward_method).
        gemma_pinned = GemmaRMSNorm(64, eps=1e-6).to(torch.bfloat16)
        gemma_pinned._forward_method = gemma_pinned.forward_native
        with (
            patch.object(torch.ops, "npu", npu_ops, create=True),
            patch.object(
                gemma_pinned, "forward", return_value=(x_bf16, r_bf16)
            ) as mock_pinned_fwd,
        ):
            out_p, res_p = fn(gemma_pinned, x_bf16, r_bf16, None)
            gemma_pinned.enter_torch_compile(num_tokens=4)
            try:
                out_pc, res_pc = fn(gemma_pinned, x_bf16, r_bf16, None)
            finally:
                gemma_pinned.leave_torch_compile()
        npu_ops.npu_add_rms_norm_dynamic_mx_quant.assert_not_called()
        self.assertEqual(mock_pinned_fwd.call_count, 2)
        self.assertIs(out_p, x_bf16)
        self.assertIs(out_pc, x_bf16)
        self.assertIs(res_p, r_bf16)
        self.assertIs(res_pc, r_bf16)

    def test_qwen3_5_online_mxfp8_declares_quantizing_ffn_readout(self):
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            NORM_QUANT_READOUT,
            NORM_READOUT,
            PLAIN_ADD,
        )
        from sglang.srt.models import qwen3_5

        # Dense BF16 checkpoint with runtime online MXFP8 has quantization_config=None
        # on the HF config; _qwen3_5_stage_facts must still declare NORM_QUANT_READOUT
        # for FFN so quantized FFN reads do not hit NotImplementedError in NormReadout.
        dense_online_cfg = SimpleNamespace(
            model_type="qwen3_5_text",
            hidden_size=128,
            num_experts=None,
            quantization_config=None,
        )
        with patch.object(
            qwen3_5, "_npu_mxfp8_norm_quant_available", return_value=True
        ):
            attn_decl, ffn_decl = qwen3_5._qwen3_5_stage_facts(dense_online_cfg, 0)
        self.assertIs(attn_decl.read, NORM_QUANT_READOUT)
        self.assertIs(ffn_decl.read, NORM_QUANT_READOUT)

        # Executing the declared readout with quant_format="npu_mxfp8" must succeed
        # instead of raising NotImplementedError.
        x = torch.randn((4, 128), dtype=torch.bfloat16)
        r = torch.randn((4, 128), dtype=torch.bfloat16)
        norm = SimpleNamespace(
            weight=torch.ones(128, dtype=torch.bfloat16), variance_epsilon=1e-6
        )
        qx = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
        xs = torch.empty((4, 2, 2), dtype=torch.uint8)
        npu_ops = MagicMock()
        npu_ops.npu_add_rms_norm_dynamic_mx_quant.return_value = (qx, r, xs, None)
        with patch.object(torch.ops, "npu", npu_ops, create=True):
            out, res_out = ffn_decl.read.update_and_read(
                PLAIN_ADD, x, r, norm, quant_format="npu_mxfp8"
            )
        self.assertEqual(out, (qx, xs))
        self.assertIs(res_out, r)

        # Belt-and-suspenders guard: plain NORM_READOUT boundaries report False.
        self.assertTrue(
            qwen3_5._boundary_supports_quant_read(
                SimpleNamespace(declaration=SimpleNamespace(read=NORM_QUANT_READOUT))
            )
        )
        self.assertFalse(
            qwen3_5._boundary_supports_quant_read(
                SimpleNamespace(declaration=SimpleNamespace(read=NORM_READOUT))
            )
        )

    def test_lora_wrapped_linear_disables_npu_mxfp8_readout(self):
        from sglang.srt.models import qwen3_5

        lora_wrapped = SimpleNamespace(
            base_layer=SimpleNamespace(),
            quant_method=SimpleNamespace(
                w8a8_block_fp8_linear=npu_w8a8_mxfp8_linear,
            ),
        )
        with patch.object(qwen3_5, "_is_npu", True):
            self.assertFalse(qwen3_5._linear_uses_npu_mxfp8(lora_wrapped))

    def test_qwen2_moe_mlp_honors_native_silu_selection(self):
        from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.environ import envs
        from sglang.srt.layers import activation as act_mod
        from sglang.srt.models import qwen2_moe

        gate_up = torch.randn((4, 128), dtype=torch.bfloat16)
        x_in = torch.randn((4, 64), dtype=torch.bfloat16)
        qx = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
        xs = torch.empty((4, 1, 2), dtype=torch.uint8)
        out_tensor = torch.randn((4, 64), dtype=torch.bfloat16)

        def _build_mlp(act_fn):
            mlp = qwen2_moe.Qwen2MoeMLP.__new__(qwen2_moe.Qwen2MoeMLP)
            torch.nn.Module.__init__(mlp)
            mlp.gate_up_proj = MagicMock(return_value=(gate_up, None))
            mlp.down_proj = MagicMock(return_value=(out_tensor, None))
            mlp.down_proj.quant_method = SimpleNamespace(
                w8a8_block_fp8_linear=npu_w8a8_mxfp8_linear
            )
            del mlp.down_proj.base_layer
            mlp.act_fn = act_fn
            mlp._enable_silu_fp4_quant_fusion = False
            mlp._enable_npu_swiglu_mx_quant = None
            return mlp

        fake_exec_on_policy = SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target="fsdp")
        )
        fake_exec_default = SimpleNamespace(
            deterministic=SimpleNamespace(rl_on_policy_target=None)
        )
        npu_ops = MagicMock()
        npu_ops.npu_swiglu_mx_quant.return_value = (qx, xs)

        with (
            patch.object(act_mod, "publish_role", return_value="target"),
            patch.object(act_mod, "get_exec", return_value=fake_exec_on_policy),
        ):
            native_act = act_mod.SiluAndMul()
        self.assertEqual(native_act._forward_method, native_act.forward_native)

        with (
            patch.object(act_mod, "publish_role", return_value="target"),
            patch.object(act_mod, "get_exec", return_value=fake_exec_default),
        ):
            default_act = act_mod.SiluAndMul()
        self.assertIsNone(default_act._forward_method)

        mlp_on_policy = _build_mlp(native_act)
        mlp_default = _build_mlp(default_act)

        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(envs.SGLANG_NPU_ENABLE_MXFP8_FUSION, "get", return_value=True),
            patch.object(torch.ops, "npu", npu_ops, create=True),
        ):
            # Pinned native activation (rl_on_policy_target) must skip fused kernel.
            self.assertFalse(mlp_on_policy._can_run_npu_swiglu_mx_quant(gate_up))
            with patch.object(
                native_act, "forward_native", wraps=native_act.forward_native
            ) as mock_native:
                native_act._forward_method = mock_native
                res = mlp_on_policy.forward(x_in)
            self.assertIs(res, out_tensor)
            npu_ops.npu_swiglu_mx_quant.assert_not_called()
            mock_native.assert_called_once_with(gate_up)
            self.assertIsInstance(
                mlp_on_policy.down_proj.call_args.args[0], torch.Tensor
            )
            native_act._forward_method = native_act.forward_native

            # Default unpinned activation routes to the fused NPU SwiGLU+MXFP8 kernel.
            self.assertTrue(mlp_default._can_run_npu_swiglu_mx_quant(gate_up))
            res_fused = mlp_default.forward(x_in)
            self.assertIs(res_fused, out_tensor)
            npu_ops.npu_swiglu_mx_quant.assert_called_once()
            self.assertEqual(mlp_default.down_proj.call_args.args[0], (qx, xs))

            # torch.compile swap must still honor pre-compile pinning without
            # blocking unpinned fusion.
            native_act.enter_torch_compile(num_tokens=4)
            default_act.enter_torch_compile(num_tokens=4)
            try:
                self.assertFalse(mlp_on_policy._can_run_npu_swiglu_mx_quant(gate_up))
                self.assertTrue(mlp_default._can_run_npu_swiglu_mx_quant(gate_up))
            finally:
                native_act.leave_torch_compile()
                default_act.leave_torch_compile()

            # Global SGLANG_FORCE_FUSED_OP_BACKEND=torch also disables the fusion.
            prev_forced = get_fused_op_backend()
            set_fused_op_backend(KernelBackend.TORCH)
            try:
                self.assertFalse(mlp_default._can_run_npu_swiglu_mx_quant(gate_up))
            finally:
                set_fused_op_backend(prev_forced)

    def test_add_norm_npu_mxfp8_dispatch(self):
        fn = _norm_quant_kernel("npu_mxfp8")
        self.assertIsNotNone(fn)

        norm = SimpleNamespace(
            weight=torch.ones(64, dtype=torch.bfloat16), variance_epsilon=1e-6
        )
        x = torch.randn((4, 64), dtype=torch.bfloat16)
        r = torch.randn((4, 64), dtype=torch.bfloat16)
        qx = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
        xs = torch.empty((4, 1, 2), dtype=torch.uint8)

        npu_ops = MagicMock()
        npu_ops.npu_rms_norm_dynamic_mx_quant.return_value = (qx, xs, None)
        npu_ops.npu_add_rms_norm_dynamic_mx_quant.return_value = (qx, r, xs, None)
        with patch.object(torch.ops, "npu", npu_ops, create=True):
            out_no_res, res_out = fn(norm, x, None, None)
            self.assertIs(out_no_res[0], qx)
            self.assertIs(out_no_res[1], xs)
            self.assertIs(res_out, x)
            npu_ops.npu_rms_norm_dynamic_mx_quant.assert_called_once()

            out_res, res_out2 = fn(norm, x, r, None)
            self.assertIs(out_res[0], qx)
            self.assertIs(out_res[1], xs)
            self.assertIs(res_out2, r)
            npu_ops.npu_add_rms_norm_dynamic_mx_quant.assert_called_once()

    def test_compile_backend_skips_mxfp8_registration_on_non_arch35(self):
        _register_npu_mxfp8_fusion_patterns.cache_clear()
        try:
            with patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ):
                # Must no-op cleanly without importing npugraph_ex or touching FakeTensorMode
                _register_npu_mxfp8_fusion_patterns()
        finally:
            _register_npu_mxfp8_fusion_patterns.cache_clear()

    @unittest.skipUnless(
        _is_arch35_hardware(), "Requires Ascend 950 (arch35) NPU hardware"
    )
    def test_npu_swiglu_and_add_rmsnorm_mx_quant_match_unfused(self):
        torch.manual_seed(0)
        x = torch.randn((32, 256), device="npu", dtype=torch.bfloat16)
        r = torch.randn((32, 256), device="npu", dtype=torch.bfloat16)
        w = torch.ones((256,), device="npu", dtype=torch.bfloat16)
        gate_up = torch.randn((32, 512), device="npu", dtype=torch.bfloat16)

        qx_f, xs_f = torch.ops.npu.npu_swiglu_mx_quant(
            gate_up, activate_dim=-1, activate_left=True, dst_type=torch.float8_e4m3fn
        )
        y_ref = torch.ops.npu.npu_swiglu(gate_up)
        qx_r, xs_r = torch.ops.npu.npu_dynamic_mx_quant(
            y_ref, dst_type=torch.float8_e4m3fn
        )
        self.assertTrue(torch.equal(qx_f.view(torch.uint8), qx_r.view(torch.uint8)))
        self.assertTrue(torch.equal(xs_f.view(torch.uint8), xs_r.view(torch.uint8)))

        qx_n, res_n, xs_n, _ = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
            r, x, w, epsilon=1e-6, dst_type=torch.float8_e4m3fn
        )
        y_n, _, res_ref = torch.ops.npu.npu_add_rms_norm(r, x, w, 1e-6)
        qx_nr, xs_nr = torch.ops.npu.npu_dynamic_mx_quant(
            y_n, dst_type=torch.float8_e4m3fn
        )
        torch.testing.assert_close(res_n, res_ref, atol=1e-3, rtol=1e-3)
        self.assertTrue(torch.equal(qx_n.view(torch.uint8), qx_nr.view(torch.uint8)))
        self.assertTrue(torch.equal(xs_n.view(torch.uint8), xs_nr.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
