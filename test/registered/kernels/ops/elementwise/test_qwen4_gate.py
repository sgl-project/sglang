"""Correctness coverage for Qwen4 PLE norm + gate kernels."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.elementwise import qwen4_gate as qwen4_gate_mod
from sglang.kernels.ops.elementwise.qwen4_gate import (
    can_fuse_qwen4_gate_reduce,
    can_fuse_qwen4_gate_value,
    can_fuse_qwen4_norm_gate_norm,
    fused_qwen4_gate_reduce,
    fused_qwen4_gate_value,
    fused_qwen4_norm_gate_norm,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    x_f32 = x.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    w_f32 = weight.float().view(1, x.shape[1], x.shape[2]) + 1.0
    return (x_f32 * torch.rsqrt(var + eps) * w_f32).to(x.dtype)


def _reference_norm_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    w_key: torch.Tensor,
    w_query: torch.Tensor,
    w_conv: torch.Tensor,
    *,
    key_eps: float,
    query_eps: float,
    conv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_size = key.shape[-1]
    key_normed = _grouped_gemma_rmsnorm(key, w_key, key_eps)
    query_normed = _grouped_gemma_rmsnorm(query, w_query, query_eps)
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
        hidden_size
    )
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gate = torch.sigmoid(gate)
    gated_value = gate * value.unsqueeze(-2)
    gated_value_normed = _grouped_gemma_rmsnorm(gated_value, w_conv, conv_eps)
    return gated_value, gated_value_normed


def _bf16_ordered_int(x: torch.Tensor) -> torch.Tensor:
    """Map finite bf16 bit patterns monotonically onto signed integers (+0 == -0)."""
    bits = x.view(torch.uint16).to(torch.int32)
    is_neg = (bits & 0x8000) != 0
    return torch.where(is_neg, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)


def _assert_bf16_ulp(
    testcase: unittest.TestCase,
    actual: torch.Tensor,
    expected: torch.Tensor,
    max_ulp: int,
) -> None:
    testcase.assertEqual(actual.shape, expected.shape)
    testcase.assertEqual(actual.dtype, torch.bfloat16)
    testcase.assertEqual(expected.dtype, torch.bfloat16)
    if actual.numel() == 0:
        return
    testcase.assertTrue(
        torch.equal(torch.isnan(actual), torch.isnan(expected)),
        "NaN mask mismatch",
    )
    finite = ~torch.isnan(actual)
    if not finite.any():
        return
    diff = (
        (_bf16_ordered_int(actual[finite]) - _bf16_ordered_int(expected[finite]))
        .abs()
        .max()
        .item()
    )
    testcase.assertLessEqual(
        diff,
        max_ulp,
        f"max bf16 ULP diff {diff} exceeds limit {max_ulp}",
    )


def _make_ple_layer_stub(
    hidden_size: int,
    hc_count: int,
    generator: torch.Generator,
    *,
    init_weights: bool = True,
) -> torch.nn.Module:
    channels = hidden_size * hc_count

    class _PLELayerStub(torch.nn.Module):
        _apply_ple_norm = qwen4_exp.Qwen4ExpPLELayer._apply_ple_norm
        forward = qwen4_exp.Qwen4ExpPLELayer.forward

    layer = _PLELayerStub()
    layer.layer_id = 0
    layer.hidden_size = hidden_size
    layer.hc_count = hc_count
    layer.conv_channels = channels
    layer.short_conv_dilation = 1
    layer._prefetch_state = None
    layer.norm_key = qwen4_exp.Qwen4ExpPLEGroupedNorm(
        channels, eps=1e-6, group_size=hidden_size
    ).to(device="cuda", dtype=torch.bfloat16)
    layer.norm_query = qwen4_exp.Qwen4ExpPLEGroupedNorm(
        channels, eps=1e-6, group_size=hidden_size
    ).to(device="cuda", dtype=torch.bfloat16)
    layer.norm_conv = qwen4_exp.Qwen4ExpPLEGroupedNorm(
        channels, eps=1e-6, group_size=hidden_size
    ).to(device="cuda", dtype=torch.bfloat16)
    if init_weights:
        for norm in (layer.norm_key, layer.norm_query, layer.norm_conv):
            norm.weight.data.normal_(generator=generator)
    layer.conv1d = SimpleNamespace(
        weight=torch.zeros((channels, 1, 1), device="cuda", dtype=torch.bfloat16)
    )
    return layer


@requires_cuda
class TestQwen4Gate(CustomTestCase):
    def test_norm_gate_norm_matches_unfused_reference(self):
        generator = torch.Generator(device="cuda").manual_seed(42)
        for hc_count, hidden_size in (
            (4, 2048),
            (4, 2560),
            (1, 2048),
            (1, 2560),
            (2, 768),
            (2, 1536),
            (2, 4096),
            (1, 8192),
        ):
            for weight_dtype in (torch.bfloat16, torch.float32):
                for tokens in (0, 1, 7, 65):
                    with self.subTest(
                        hc_count=hc_count,
                        hidden_size=hidden_size,
                        weight_dtype=weight_dtype,
                        tokens=tokens,
                    ):
                        key = torch.randn(
                            (tokens, hc_count, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        query = torch.randn(
                            (tokens, hc_count, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        value = torch.randn(
                            (tokens, hidden_size),
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        w_key = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )
                        w_query = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )
                        w_conv = torch.randn(
                            (hc_count * hidden_size,),
                            device="cuda",
                            dtype=weight_dtype,
                            generator=generator,
                        )

                        expected_gv, expected_normed = _reference_norm_gate_norm(
                            key,
                            query,
                            value,
                            w_key,
                            w_query,
                            w_conv,
                            key_eps=1e-5,
                            query_eps=1e-3,
                            conv_eps=1e-2,
                        )
                        actual_gv, actual_normed = fused_qwen4_norm_gate_norm(
                            key,
                            query,
                            value,
                            w_key,
                            w_query,
                            w_conv,
                            key_eps=1e-5,
                            query_eps=1e-3,
                            conv_eps=1e-2,
                        )
                        # Four chained bf16 stages include sqrt(|gate|), whose slope
                        # near zero can amplify a 1-ULP reduction-order diff to 2 ULP.
                        _assert_bf16_ulp(self, actual_gv, expected_gv, max_ulp=2)
                        _assert_bf16_ulp(
                            self, actual_normed, expected_normed, max_ulp=2
                        )

    def test_zero_weights_and_edge_gates(self):
        """Verify Gemma (1 + w) offset with zero-init weights, zero/negative/NaN gates."""
        tokens, hc_count, hidden_size = 4, 4, 2048
        generator = torch.Generator(device="cuda").manual_seed(123)
        key = torch.randn(
            (tokens, hc_count, hidden_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        query = torch.randn(
            (tokens, hc_count, hidden_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        value = torch.randn(
            (tokens, hidden_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        # Row 0: zero gate; Row 1: strongly negative gate; Row 2: NaN propagation.
        key[0].zero_()
        query[1] = -key[1]
        key[2, 0, 0] = float("nan")

        w_zero = torch.zeros(
            (hc_count * hidden_size,), device="cuda", dtype=torch.bfloat16
        )
        expected_gv, expected_normed = _reference_norm_gate_norm(
            key,
            query,
            value,
            w_zero,
            w_zero,
            w_zero,
            key_eps=1e-6,
            query_eps=1e-6,
            conv_eps=1e-6,
        )
        actual_gv, actual_normed = fused_qwen4_norm_gate_norm(
            key, query, value, w_zero, w_zero, w_zero
        )
        _assert_bf16_ulp(self, actual_gv, expected_gv, max_ulp=2)
        _assert_bf16_ulp(self, actual_normed, expected_normed, max_ulp=2)

    def test_norm_gate_norm_matches_grouped_gemma_rmsnorm_seam(self):
        """Compare against the production grouped_gemma_rmsnorm + gate chain."""
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )

        generator = torch.Generator(device="cuda").manual_seed(99)
        for hc_count, hidden_size in ((4, 2048), (4, 2560), (1, 2048)):
            with self.subTest(hc_count=hc_count, hidden_size=hidden_size):
                tokens = 16
                key = torch.randn(
                    (tokens, hc_count, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                query = torch.randn(
                    (tokens, hc_count, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                value = torch.randn(
                    (tokens, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                w_key = torch.randn(
                    (hc_count * hidden_size,),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                w_query = torch.randn(
                    (hc_count * hidden_size,),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                w_conv = torch.randn(
                    (hc_count * hidden_size,),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )

                key_normed = grouped_gemma_rmsnorm(
                    key.flatten(-2), w_key, hidden_size, 1e-6
                ).reshape_as(key)
                query_normed = grouped_gemma_rmsnorm(
                    query.flatten(-2), w_query, hidden_size, 1e-6
                ).reshape_as(query)
                gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (
                    math.sqrt(hidden_size)
                )
                gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
                ref_gv = gate * value.unsqueeze(-2)
                ref_normed = grouped_gemma_rmsnorm(
                    ref_gv.flatten(-2), w_conv, hidden_size, 1e-6
                ).reshape_as(ref_gv)

                actual_gv, actual_normed = fused_qwen4_norm_gate_norm(
                    key, query, value, w_key, w_query, w_conv
                )
                _assert_bf16_ulp(self, actual_gv, ref_gv, max_ulp=2)
                _assert_bf16_ulp(self, actual_normed, ref_normed, max_ulp=2)

    def test_gate_reduce_preserves_main_contract(self):
        generator = torch.Generator(device="cuda").manual_seed(7)
        key = torch.randn(
            (16, 4, 2560),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        query = torch.randn(
            (16, 4, 2560),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        value = torch.randn(
            (16, 2560),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        self.assertTrue(can_fuse_qwen4_gate_reduce(key, query, value))
        actual_reduce = fused_qwen4_gate_reduce(key, query, value)

        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(2560)
        gate_ref = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        expected = torch.sigmoid(gate_ref) * value.unsqueeze(-2)
        _assert_bf16_ulp(self, actual_reduce, expected, max_ulp=1)

        # Keep main's fixed (4, 2560) shape guard so HIP H=2048 stays eager.
        k2048 = torch.empty((16, 4, 2048), device="cuda", dtype=torch.bfloat16)
        v2048 = torch.empty((16, 2048), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_fuse_qwen4_gate_reduce(k2048, k2048, v2048))

    def test_predicates_and_value_errors_reject_invalid_inputs(self):
        key = torch.randn((4, 4, 2048), device="cuda", dtype=torch.bfloat16)
        query = torch.randn((4, 4, 2048), device="cuda", dtype=torch.bfloat16)
        value = torch.randn((4, 2048), device="cuda", dtype=torch.bfloat16)
        w = torch.zeros((4 * 2048,), device="cuda", dtype=torch.bfloat16)
        key_2560 = torch.randn((4, 4, 2560), device="cuda", dtype=torch.bfloat16)
        query_2560 = torch.randn((4, 4, 2560), device="cuda", dtype=torch.bfloat16)
        value_2560 = torch.randn((4, 2560), device="cuda", dtype=torch.bfloat16)

        self.assertTrue(can_fuse_qwen4_norm_gate_norm(key, query, value, w, w, w))
        self.assertFalse(can_fuse_qwen4_gate_reduce(key, query, value))
        self.assertTrue(can_fuse_qwen4_gate_reduce(key_2560, query_2560, value_2560))

        # Unsupported dtypes (fp32, fp16)
        for bad_dtype in (torch.float32, torch.float16):
            self.assertFalse(
                can_fuse_qwen4_norm_gate_norm(
                    key.to(bad_dtype),
                    query.to(bad_dtype),
                    value.to(bad_dtype),
                    w,
                    w,
                    w,
                )
            )
            self.assertFalse(
                can_fuse_qwen4_gate_reduce(
                    key_2560.to(bad_dtype),
                    query_2560.to(bad_dtype),
                    value_2560.to(bad_dtype),
                )
            )

        # Non-contiguous inputs and weights
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(
                key.transpose(0, 1), query.transpose(0, 1), value, w, w, w
            )
        )
        self.assertFalse(
            can_fuse_qwen4_gate_reduce(
                key_2560.transpose(0, 1), query_2560.transpose(0, 1), value_2560
            )
        )
        w_strided = torch.zeros((8 * 2048,), device="cuda", dtype=torch.bfloat16)[::2]
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(key, query, value, w_strided, w, w)
        )

        # Mismatched weight shape, CPU weight, hidden_size > 8192
        self.assertFalse(can_fuse_qwen4_norm_gate_norm(key, query, value, w[:-1], w, w))
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(key, query, value, w.cpu(), w, w)
        )
        big_k = torch.empty((1, 1, 8193), device="cuda", dtype=torch.bfloat16)
        big_v = torch.empty((1, 8193), device="cuda", dtype=torch.bfloat16)
        big_w = torch.empty((8193,), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_fuse_qwen4_gate_reduce(big_k, big_k, big_v))
        self.assertFalse(
            can_fuse_qwen4_norm_gate_norm(big_k, big_k, big_v, big_w, big_w, big_w)
        )

        # Entry points raise ValueError on invalid inputs
        with self.assertRaises(ValueError):
            fused_qwen4_gate_value(
                torch.empty((4, 4, 1), device="cuda", dtype=torch.float16), value.half()
            )
        with self.assertRaises(ValueError):
            fused_qwen4_gate_reduce(key.half(), query.half(), value.half())
        with self.assertRaises(ValueError):
            fused_qwen4_norm_gate_norm(key, query, value, w[:-1], w, w)
        self.assertFalse(
            can_fuse_qwen4_gate_value(
                torch.empty((4, 4, 1), device="cuda", dtype=torch.bfloat16), value
            )
        )
        with patch.object(qwen4_gate_mod, "_IS_NVIDIA_CUDA", False):
            self.assertFalse(
                can_fuse_qwen4_norm_gate_norm(key, query, value, w, w, w)
            )

    def test_cuda_graph_capture_and_replay(self):
        key = torch.randn((8, 4, 2048), device="cuda", dtype=torch.bfloat16)
        query = torch.randn((8, 4, 2048), device="cuda", dtype=torch.bfloat16)
        value = torch.randn((8, 2048), device="cuda", dtype=torch.bfloat16)
        w_key = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)
        w_query = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)
        w_conv = torch.randn((8192,), device="cuda", dtype=torch.bfloat16)

        fused_qwen4_norm_gate_norm(key, query, value, w_key, w_query, w_conv)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_gv, out_normed = fused_qwen4_norm_gate_norm(
                key, query, value, w_key, w_query, w_conv
            )

        key.normal_()
        query.normal_()
        value.normal_()
        graph.replay()
        ref_gv, ref_normed = fused_qwen4_norm_gate_norm(
            key, query, value, w_key, w_query, w_conv
        )
        self.assertTrue(torch.equal(out_gv, ref_gv))
        self.assertTrue(torch.equal(out_normed, ref_normed))

    def test_ple_layer_forward_dispatches_and_matches_unfused(self):
        """Verify Qwen4ExpPLELayer.forward engages fused_qwen4_norm_gate_norm."""
        generator = torch.Generator(device="cuda").manual_seed(314)
        hidden_size, hc_count = 2560, 4
        channels = hidden_size * hc_count

        layer = _make_ple_layer_stub(hidden_size, hc_count, generator)

        # Isolate the norm-gate-norm seam by returning 0 from _short_conv while
        # capturing its input (gated_value_normed); layer output equals gated_value.
        captured_normed: list[torch.Tensor] = []

        def _capture_short_conv(x, forward_batch, batch):
            captured_normed.append(x.clone())
            return torch.zeros_like(x)

        layer._short_conv = _capture_short_conv

        tokens = 4
        emb_key = torch.randn(
            (tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        emb_val = torch.randn(
            (tokens, hidden_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        hs = torch.randn(
            (tokens, channels), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        layer.key_proj = lambda _e: (emb_key, None)
        layer.value_proj = lambda _e: (emb_val, None)

        for mode in (
            ForwardMode.DECODE,
            ForwardMode.EXTEND,
            ForwardMode.TARGET_VERIFY,
        ):
            with self.subTest(mode=mode):
                fb = SimpleNamespace(
                    _original_forward_mode=None,
                    forward_mode=mode,
                )
                batch = qwen4_exp._PLEBatch(
                    mode=mode,
                    use_decode_fast_path=(mode == ForwardMode.DECODE),
                    physical_tokens=tokens,
                    processed_tokens=tokens,
                    lengths=torch.ones(tokens, device="cuda", dtype=torch.long),
                    valid_rows=torch.ones(tokens, device="cuda", dtype=torch.bool),
                    tokens_per_seq=1,
                    req_indices=torch.arange(tokens, device="cuda", dtype=torch.long),
                    token_offsets=torch.zeros(tokens, device="cuda", dtype=torch.long),
                    valid_tokens=torch.ones(tokens, device="cuda", dtype=torch.bool),
                    state_indices=torch.arange(
                        1, tokens + 1, device="cuda", dtype=torch.long
                    ),
                    query_start_loc=None,
                    ngram_context=None,
                    ngram_eos_token_id=None,
                )
                # Patch verify-conv predicate off so TARGET_VERIFY also exercises
                # the _short_conv capture seam without needing a KV pool.
                with (
                    patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
                    patch.object(
                        qwen4_exp,
                        "get_token_to_kv_pool",
                        return_value=SimpleNamespace(
                            layer_router=SimpleNamespace(
                                read=lambda *_: SimpleNamespace(
                                    view=SimpleNamespace(
                                        layer_cache=lambda _: torch.empty(
                                            (1, channels, 0),
                                            device="cuda",
                                            dtype=torch.bfloat16,
                                        ),
                                        layer_intermediate_cache=lambda _: None,
                                    ),
                                    view_layer_id=0,
                                )
                            )
                        ),
                    ),
                    patch(
                        "sglang.kernels.ops.mamba.qwen4_short_conv.can_fuse_qwen4_verify_conv",
                        return_value=False,
                    ),
                    patch.object(
                        qwen4_exp,
                        "can_fuse_qwen4_norm_gate_norm",
                        wraps=qwen4_exp.can_fuse_qwen4_norm_gate_norm,
                    ) as mock_can_fuse,
                    patch.object(
                        qwen4_gate_mod,
                        "can_fuse_qwen4_norm_gate_norm",
                        wraps=qwen4_gate_mod.can_fuse_qwen4_norm_gate_norm,
                    ) as mock_mod_can_fuse,
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_norm_gate_norm",
                        wraps=qwen4_exp.fused_qwen4_norm_gate_norm,
                    ) as mock_fused,
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_gate_reduce",
                        wraps=qwen4_exp.fused_qwen4_gate_reduce,
                    ) as mock_reduce,
                ):
                    captured_normed.clear()
                    layer.ple_embedding = Mock(return_value=emb_val)
                    out_on = layer(hs, fb, batch)
                    normed_on = captured_normed[-1]
                    self.assertEqual(mock_fused.call_count, 1)
                    self.assertEqual(mock_reduce.call_count, 0)
                    # Applicability check runs once in forward; launcher skips re-validation.
                    self.assertEqual(mock_can_fuse.call_count, 1)
                    self.assertEqual(mock_mod_can_fuse.call_count, 0)

                    captured_normed.clear()
                    with (
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_norm_gate_norm",
                            return_value=False,
                        ),
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_gate_reduce",
                            return_value=False,
                        ),
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_gate_value",
                            return_value=False,
                        ),
                    ):
                        out_off = layer(hs, fb, batch)
                    normed_off = captured_normed[-1]
                    self.assertEqual(mock_fused.call_count, 1)
                    self.assertEqual(mock_reduce.call_count, 0)

                    _assert_bf16_ulp(self, out_on, out_off, max_ulp=2)
                    _assert_bf16_ulp(self, normed_on, normed_off, max_ulp=2)

        # Custom/mocked norm falls back to main's decode gate_value path.
        orig_norm_key = layer.norm_key
        layer.norm_key = torch.nn.Identity()
        try:
            fb = SimpleNamespace(
                _original_forward_mode=None, forward_mode=ForwardMode.DECODE
            )
            batch = qwen4_exp._PLEBatch(
                mode=ForwardMode.DECODE,
                use_decode_fast_path=True,
                physical_tokens=tokens,
                processed_tokens=tokens,
                lengths=torch.ones(tokens, device="cuda", dtype=torch.long),
                valid_rows=torch.ones(tokens, device="cuda", dtype=torch.bool),
                tokens_per_seq=1,
                req_indices=torch.arange(tokens, device="cuda", dtype=torch.long),
                token_offsets=torch.zeros(tokens, device="cuda", dtype=torch.long),
                valid_tokens=torch.ones(tokens, device="cuda", dtype=torch.bool),
                state_indices=torch.arange(
                    1, tokens + 1, device="cuda", dtype=torch.long
                ),
                query_start_loc=None,
                ngram_context=None,
                ngram_eos_token_id=None,
            )
            with (
                patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
                patch.object(
                    qwen4_exp,
                    "fused_qwen4_norm_gate_norm",
                    wraps=qwen4_exp.fused_qwen4_norm_gate_norm,
                ) as mock_fused,
                patch.object(
                    qwen4_exp,
                    "fused_qwen4_gate_value",
                    wraps=qwen4_exp.fused_qwen4_gate_value,
                ) as mock_gate_val,
                patch.object(
                    qwen4_exp,
                    "fused_qwen4_gate_reduce",
                    wraps=qwen4_exp.fused_qwen4_gate_reduce,
                ) as mock_reduce,
            ):
                layer.ple_embedding = Mock(return_value=emb_val)
                layer(hs, fb, batch)
                self.assertEqual(mock_fused.call_count, 0)
                self.assertEqual(mock_gate_val.call_count, 1)
                self.assertEqual(mock_reduce.call_count, 0)
        finally:
            layer.norm_key = orig_norm_key

        # Simulated HIP/ROCm (_is_cuda=False, _IS_NVIDIA_CUDA=False):
        # decode keeps fused_qwen4_gate_value and target verify keeps
        # portable fused_qwen4_gate_reduce, each validating only once.
        for mode, expected_target in (
            (ForwardMode.DECODE, "gate_value"),
            (ForwardMode.TARGET_VERIFY, "gate_reduce"),
        ):
            with self.subTest(hip_mode=mode):
                fb = SimpleNamespace(
                    _original_forward_mode=None,
                    forward_mode=mode,
                )
                batch = qwen4_exp._PLEBatch(
                    mode=mode,
                    use_decode_fast_path=(mode == ForwardMode.DECODE),
                    physical_tokens=tokens,
                    processed_tokens=tokens,
                    lengths=torch.ones(tokens, device="cuda", dtype=torch.long),
                    valid_rows=torch.ones(tokens, device="cuda", dtype=torch.bool),
                    tokens_per_seq=1,
                    req_indices=torch.arange(tokens, device="cuda", dtype=torch.long),
                    token_offsets=torch.zeros(tokens, device="cuda", dtype=torch.long),
                    valid_tokens=torch.ones(tokens, device="cuda", dtype=torch.bool),
                    state_indices=torch.arange(
                        1, tokens + 1, device="cuda", dtype=torch.long
                    ),
                    query_start_loc=None,
                    ngram_context=None,
                    ngram_eos_token_id=None,
                )
                with (
                    patch.object(qwen4_exp, "_is_cuda", False),
                    patch.object(qwen4_gate_mod, "_IS_NVIDIA_CUDA", False),
                    patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
                    patch.object(
                        qwen4_exp,
                        "get_token_to_kv_pool",
                        return_value=SimpleNamespace(
                            layer_router=SimpleNamespace(
                                read=lambda *_: SimpleNamespace(
                                    view=SimpleNamespace(
                                        layer_cache=lambda _: torch.empty(
                                            (1, channels, 0),
                                            device="cuda",
                                            dtype=torch.bfloat16,
                                        ),
                                        layer_intermediate_cache=lambda _: None,
                                    ),
                                    view_layer_id=0,
                                )
                            )
                        ),
                    ),
                    patch(
                        "sglang.kernels.ops.mamba.qwen4_short_conv.can_fuse_qwen4_verify_conv",
                        return_value=False,
                    ),
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_norm_gate_norm",
                        wraps=qwen4_exp.fused_qwen4_norm_gate_norm,
                    ) as mock_fused,
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_gate_reduce",
                        wraps=qwen4_exp.fused_qwen4_gate_reduce,
                    ) as mock_reduce,
                    patch.object(
                        qwen4_exp,
                        "fused_qwen4_gate_value",
                        wraps=qwen4_exp.fused_qwen4_gate_value,
                    ) as mock_gate_val,
                ):
                    layer.ple_embedding = Mock(return_value=emb_val)
                    out_hip = layer(hs, fb, batch)
                    self.assertEqual(mock_fused.call_count, 0)
                    if expected_target == "gate_value":
                        self.assertEqual(mock_gate_val.call_count, 1)
                        self.assertEqual(mock_reduce.call_count, 0)
                    else:
                        self.assertEqual(mock_reduce.call_count, 1)
                        self.assertEqual(mock_gate_val.call_count, 0)
                    with (
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_gate_reduce",
                            return_value=False,
                        ),
                        patch.object(
                            qwen4_exp,
                            "can_fuse_qwen4_gate_value",
                            return_value=False,
                        ),
                    ):
                        out_ref = layer(hs, fb, batch)
                    _assert_bf16_ulp(self, out_hip, out_ref, max_ulp=2)

        # Simulated HIP/ROCm at H=2048: TARGET_VERIFY stays eager, matching main.
        hidden_2048 = 2048
        channels_2048 = hidden_2048 * hc_count
        layer_2048 = _make_ple_layer_stub(
            hidden_2048, hc_count, generator, init_weights=False
        )
        layer_2048._short_conv = lambda x, fb, b: torch.zeros_like(x)
        emb_key_2048 = torch.randn(
            (tokens, channels_2048),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        emb_val_2048 = torch.randn(
            (tokens, hidden_2048),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        hs_2048 = torch.randn(
            (tokens, channels_2048),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        layer_2048.key_proj = lambda _e: (emb_key_2048, None)
        layer_2048.value_proj = lambda _e: (emb_val_2048, None)
        fb_ver = SimpleNamespace(
            _original_forward_mode=None, forward_mode=ForwardMode.TARGET_VERIFY
        )
        batch_ver = qwen4_exp._PLEBatch(
            mode=ForwardMode.TARGET_VERIFY,
            use_decode_fast_path=False,
            physical_tokens=tokens,
            processed_tokens=tokens,
            lengths=torch.ones(tokens, device="cuda", dtype=torch.long),
            valid_rows=torch.ones(tokens, device="cuda", dtype=torch.bool),
            tokens_per_seq=1,
            req_indices=torch.arange(tokens, device="cuda", dtype=torch.long),
            token_offsets=torch.zeros(tokens, device="cuda", dtype=torch.long),
            valid_tokens=torch.ones(tokens, device="cuda", dtype=torch.bool),
            state_indices=torch.arange(1, tokens + 1, device="cuda", dtype=torch.long),
            query_start_loc=None,
            ngram_context=None,
            ngram_eos_token_id=None,
        )
        with (
            patch.object(qwen4_exp, "_is_cuda", False),
            patch.object(qwen4_gate_mod, "_IS_NVIDIA_CUDA", False),
            patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(
                    layer_router=SimpleNamespace(
                        read=lambda *_: SimpleNamespace(
                            view=SimpleNamespace(
                                layer_cache=lambda _: torch.empty(
                                    (1, channels_2048, 0),
                                    device="cuda",
                                    dtype=torch.bfloat16,
                                ),
                                layer_intermediate_cache=lambda _: None,
                            ),
                            view_layer_id=0,
                        )
                    )
                ),
            ),
            patch(
                "sglang.kernels.ops.mamba.qwen4_short_conv.can_fuse_qwen4_verify_conv",
                return_value=False,
            ),
            patch.object(
                qwen4_exp,
                "fused_qwen4_norm_gate_norm",
                wraps=qwen4_exp.fused_qwen4_norm_gate_norm,
            ) as mock_fused,
            patch.object(
                qwen4_exp,
                "fused_qwen4_gate_reduce",
                wraps=qwen4_exp.fused_qwen4_gate_reduce,
            ) as mock_reduce,
        ):
            layer_2048.ple_embedding = Mock(return_value=emb_val_2048)
            layer_2048(hs_2048, fb_ver, batch_ver)
            self.assertEqual(mock_fused.call_count, 0)
            self.assertEqual(mock_reduce.call_count, 0)


if __name__ == "__main__":
    unittest.main()
