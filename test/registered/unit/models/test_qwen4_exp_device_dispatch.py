"""Check NPU dispatch when transfer_to_npu aliases is_cuda."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.kernels.ops.elementwise import qwen4_gate
from sglang.kernels.ops.embeddings import qwen4_ngram
from sglang.kernels.ops.mamba import qwen4_short_conv
from sglang.srt.layers import hyperconnection
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNPUDeviceDispatch(CustomTestCase):
    def test_gated_residual_skips_cuda_stream_on_npu(self):
        config = NS(
            hc_count=4,
            hidden_size=2560,
            hc_per_branch_norm=True,
            hc_lowrank=320,
            params_dtype=torch.bfloat16,
            rms_norm_eps=1e-6,
            mtp_hc=False,
        )
        with (
            patch.object(hyperconnection, "_is_npu", True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda, "get_device_capability", side_effect=AssertionError
            ),
        ):
            layer = hyperconnection.GatedResidual(config)
            self.assertIsNone(layer._gate_stream)

    def test_attention_gate_keeps_native_math_with_cuda_alias(self):
        class AliasedTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        x = torch.randn(3, 8, dtype=torch.bfloat16)
        gate = torch.randn(3, 2, 8, dtype=torch.bfloat16)[..., ::2]
        layer = NS(
            is_qsa=False,
            _prepare_qkv_gate=lambda **kw: (None, None, None, gate),
            attn=lambda *a, **kw: x.as_subclass(AliasedTensor),
            o_proj=lambda value: (value, None),
        )
        with patch.object(qwen4_exp, "fused_sigmoid_mul", side_effect=AssertionError):
            actual = qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention(
                layer, None, None, None
            )
        torch.testing.assert_close(
            actual.as_subclass(torch.Tensor), x * gate.reshape_as(x).sigmoid()
        )

    def test_ple_fusion_rejects_npu_before_cuda_contract_checks(self):
        # Non-CUDA inputs must short-circuit before inspecting dtype/shape.
        class AliasedNPU:
            is_cuda = True
            ndim = 0
            device = NS(type="npu")

            @property
            def dtype(self):
                raise AssertionError("NPU entered CUDA fusion contract")

        checks = (
            qwen4_ngram.can_fuse_qwen4_ngram_hash,
            qwen4_gate.can_fuse_qwen4_gate_value,
            qwen4_gate.can_fuse_qwen4_gate_reduce,
            qwen4_short_conv.can_fuse_qwen4_short_conv_state,
            qwen4_short_conv.can_fuse_qwen4_varlen_conv,
            qwen4_short_conv.can_fuse_qwen4_verify_conv,
        )
        for check in checks:
            with self.subTest(name=check.__name__):
                self.assertFalse(
                    check(*[AliasedNPU() for _ in range(check.__code__.co_argcount)])
                )


if __name__ == "__main__":
    unittest.main()
