"""A compressed-tensors per-channel W8A8-FP8 linear on aiter must accept the
(fp8, per-token scale) tuple that GLM-4.x's fused RMSNorm + FP8 quant emits
(ROCM-31378: AssertionError in apply_fp8_linear during CUDA graph capture),
keep the activation's leading shape, and honour a torch.dtype third element as
the output dtype (a tensor third element is the DSA bf16 payload, ignored)."""

import os
import unittest

os.environ.setdefault("SGLANG_USE_AITER", "1")

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


def _build_channel_fp8_layer(n: int, k: int):
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8,
    )

    scheme = CompressedTensorsW8A8Fp8(
        weight_quant=QuantizationArgs(
            num_bits=8,
            type=QuantizationType.FLOAT,
            strategy=QuantizationStrategy.CHANNEL,
            symmetric=True,
            dynamic=False,
        ),
        is_static_input_scheme=False,
    )
    layer = torch.nn.Module()
    scheme.create_weights(
        layer,
        input_size_per_partition=k,
        output_partition_sizes=[n],
        input_size=k,
        output_size=n,
        params_dtype=torch.bfloat16,
        weight_loader=None,
    )
    w = torch.randn(n, k, device="cuda") / k**0.5
    w_scale = w.abs().amax(dim=1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    w_fp8 = (w / w_scale).to(torch.float8_e4m3fn)
    layer.weight.data = w_fp8
    layer.weight_scale.data = w_scale.float()
    # The reference uses the checkpoint values, before any fnuz/shuffle rewrite.
    w_ref = w_fp8.float() * w_scale.float()
    scheme.process_weights_after_loading(layer)
    return scheme, layer, w_ref


def _quantize(x: torch.Tensor):
    """Real fused RMSNorm + FP8 per-token quant of a 2-D bf16 activation:
    (fp8 [M, K], fp32 scale [M, 1]) and its dequantized value [M, K]."""
    from sglang.srt.layers.layer_boundary.residual.add_norm import (
        _fused_rmsnorm_fp8_per_token_quant,
    )

    m, k = x.shape
    norm_weight = torch.ones(k, device=x.device, dtype=torch.bfloat16)
    q, scale = _fused_rmsnorm_fp8_per_token_quant(x, norm_weight, 1e-6)
    scale = scale.reshape(m, 1)
    return q, scale, q.float() * scale.float()


_ATOL = 2e-2
_RTOL = 2e-2


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm GPU required")
class TestW8A8Fp8PerTokenTuple(CustomTestCase):
    N, K = 512, 1024

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.scheme, cls.layer, cls.w_ref = _build_channel_fp8_layer(cls.N, cls.K)

    def _inputs(self, m: int, seed: int = 0):
        torch.manual_seed(seed)
        x = torch.randn(m, self.K, device="cuda", dtype=torch.bfloat16)
        return _quantize(x)

    def _check(self, out, dtype, shape, expected):
        # Exact dtype and shape first: comparing through .float() alone would
        # accept a bf16 output for an fp16 hint, or a flattened [M, N].
        self.assertIs(out.dtype, dtype)
        self.assertEqual(tuple(out.shape), tuple(shape))
        torch.testing.assert_close(
            out.float(), expected.reshape(shape), atol=_ATOL, rtol=_RTOL
        )

    def test_fused_norm_per_token_tuple_matches_reference(self):
        """M > 1 tokens: the tuple path must not assert and must match the math."""
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            _fused_rmsnorm_fp8_per_token_quant,
        )

        torch.manual_seed(0)
        n, k, m = 512, 1024, 24
        scheme, layer, w_ref = _build_channel_fp8_layer(n, k)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        norm_weight = torch.ones(k, device="cuda", dtype=torch.bfloat16)

        q, scale = _fused_rmsnorm_fp8_per_token_quant(x, norm_weight, 1e-6)
        self.assertEqual(tuple(scale.reshape(m, -1).shape), (m, 1))

        out = scheme.apply_weights(layer, (q, scale))

        x_ref = q.float() * scale.float().reshape(m, 1)
        expected = x_ref @ w_ref.T
        self._check(out, torch.bfloat16, (m, n), expected)

    def test_dtype_hint_fp16(self):
        """(q[6, K], scale[6, 1], torch.float16) returns exactly fp16 [6, N]."""
        q, scale, x_ref = self._inputs(6)
        out = self.scheme.apply_weights(self.layer, (q, scale, torch.float16))
        self._check(out, torch.float16, (6, self.N), x_ref @ self.w_ref.T)

    def test_rank3_keeps_leading_shape(self):
        """(q[2, 3, K], scale[6, 1]) returns bf16 [2, 3, N]."""
        q, scale, x_ref = self._inputs(6)
        out = self.scheme.apply_weights(self.layer, (q.view(2, 3, self.K), scale))
        self._check(out, torch.bfloat16, (2, 3, self.N), x_ref @ self.w_ref.T)

    def test_rank3_with_fp16_hint(self):
        q, scale, x_ref = self._inputs(6)
        out = self.scheme.apply_weights(
            self.layer, (q.view(2, 3, self.K), scale, torch.float16)
        )
        self._check(out, torch.float16, (2, 3, self.N), x_ref @ self.w_ref.T)

    def test_dsa_bf16_payload_is_ignored(self):
        """A tensor third element (DSA's unquantized bf16 input) is accepted,
        not taken as a dtype, and gives the 2-tuple result."""
        torch.manual_seed(1)
        x = torch.randn(6, self.K, device="cuda", dtype=torch.bfloat16)
        q, scale, x_ref = _quantize(x)
        two = self.scheme.apply_weights(self.layer, (q, scale))
        three = self.scheme.apply_weights(self.layer, (q, scale, x))
        self._check(three, torch.bfloat16, (6, self.N), x_ref @ self.w_ref.T)
        torch.testing.assert_close(three, two, atol=0, rtol=0)

    def test_apply_weights_into_caller_output(self):
        """The non-block apply_weights_into fills and returns the caller's storage."""
        q, scale, x_ref = self._inputs(6)
        output = torch.full(
            (6, self.N), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out = self.scheme.apply_weights_into(self.layer, (q, scale), output)
        self.assertIs(out, output)
        self._check(output, torch.bfloat16, (6, self.N), x_ref @ self.w_ref.T)

    def test_cuda_graph_replay(self):
        """Warm up, capture the tuple path, change the static inputs, replay."""
        for hint in ((), (torch.float16,)):
            with self.subTest(hint=hint):
                dtype = hint[0] if hint else torch.bfloat16
                q0, s0, _ = self._inputs(8, seed=2)
                q_static, s_static = q0.clone(), s0.clone()

                def run():
                    return self.scheme.apply_weights(
                        self.layer, (q_static.view(2, 4, self.K), s_static, *hint)
                    )

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        run()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_static = run()

                q1, s1, x_ref1 = self._inputs(8, seed=3)
                q_static.copy_(q1)
                s_static.copy_(s1)
                graph.replay()
                torch.cuda.synchronize()
                self._check(out_static, dtype, (2, 4, self.N), x_ref1 @ self.w_ref.T)


if __name__ == "__main__":
    unittest.main()
