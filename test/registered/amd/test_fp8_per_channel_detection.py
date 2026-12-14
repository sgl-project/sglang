"""CPU unit tests for AMD fp8 weight-scale handling (no GPU required).

Independent regression surfaces, guarded cheaply without a nightly run:

- ``_is_block_scale_fp8``: distinguishes block-scale fp8 (weight_scale [N, K/128],
  compatible with fused gfx95 group-quant kernels) from per-channel fp8
  (weight_scale [N, 1], must use the plain bf16 path).
- ``Fp8LinearMethod.process_weights_after_loading`` on the e4m3fnuz aiter
  per-token path: a static activation input_scale must be doubled alongside
  weight_scale (see TestFnuzAiterPerTokenInputScale).
- LoRA on the gfx95 fused fp8 paths: a LoRA wrapper exposes no weight scale, so
  ``_is_block_scale_fp8`` keeps it on bf16, and an adapter on ``kv_b_proj``
  keeps the absorbed V output bf16 (see TestKvBLoraKeepsVOutputBf16 and
  TestQkvALoraTakesBf16Input).
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-a-test-1-gpu-small-amd")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")


def _make_proj(
    weight_dtype,
    weight_scale_shape=None,
    scale_name="weight_scale",
    weight_block_size=None,
):
    """Create a fake projection module with the given weight/scale configuration."""
    proj = SimpleNamespace()
    proj.weight = torch.empty(64, 512, dtype=weight_dtype)
    if weight_scale_shape is not None:
        scale = torch.empty(*weight_scale_shape, dtype=torch.float32)
        setattr(proj, scale_name, scale)
    if weight_block_size is not None:
        proj.quant_method = SimpleNamespace(weight_block_size=weight_block_size)
    return proj


class TestIsBlockScaleFp8(unittest.TestCase):
    """Unit tests for _is_block_scale_fp8 detection helper."""

    def setUp(self):
        from sglang.srt.models.deepseek_common.utils import _is_block_scale_fp8

        self.fn = _is_block_scale_fp8

    def test_block_scale_fp8_returns_true(self):
        """Block-scale fp8: weight_scale [N, K/128] — should return True."""
        proj = _make_proj(torch.float8_e4m3fn, weight_scale_shape=(64, 4))
        self.assertTrue(self.fn(proj))

    def test_per_channel_fp8_returns_false(self):
        """Per-channel fp8: weight_scale [N, 1] — should return False."""
        proj = _make_proj(torch.float8_e4m3fn, weight_scale_shape=(64, 1))
        self.assertFalse(self.fn(proj))

    def test_non_fp8_weight_returns_false(self):
        """bf16 weight is not fp8 at all — should return False."""
        proj = _make_proj(torch.bfloat16, weight_scale_shape=(64, 4))
        self.assertFalse(self.fn(proj))

    def test_uint8_mxfp4_returns_false(self):
        """uint8 mxfp4 weight — should return False (handled separately)."""
        proj = _make_proj(torch.uint8, weight_scale_shape=(64, 4))
        self.assertFalse(self.fn(proj))

    def test_no_weight_scale_returns_false(self):
        """No weight_scale attribute — should return False gracefully."""
        proj = _make_proj(torch.float8_e4m3fn)  # no weight_scale
        self.assertFalse(self.fn(proj))

    def test_1d_weight_scale_returns_false(self):
        """1D weight_scale [N] (not yet reshaped) — should return False."""
        proj = _make_proj(torch.float8_e4m3fn, weight_scale_shape=(64,))
        self.assertFalse(self.fn(proj))

    def test_block_scale_inv_fp8_returns_true(self):
        """Fp8LinearMethod block quant: fp32 weight_scale_inv [N/128, K/128]."""
        proj = _make_proj(torch.float8_e4m3fn)
        proj.weight_scale_inv = torch.empty(1, 4, dtype=torch.float32)
        proj.quant_method = SimpleNamespace(weight_block_size=[128, 128])
        self.assertTrue(self.fn(proj))

    def test_block_32_scale_inv_fp8_returns_false(self):
        """[32, 32] blocks need K/32 activation scales; the fused kernels emit K/128."""
        proj = _make_proj(torch.float8_e4m3fn)
        proj.weight_scale_inv = torch.empty(2, 16, dtype=torch.float32)
        proj.quant_method = SimpleNamespace(weight_block_size=[32, 32])
        self.assertFalse(self.fn(proj))

    def test_scale_inv_without_block_size_returns_false(self):
        """weight_scale_inv with no known block size stays on the unfused path."""
        proj = _make_proj(torch.float8_e4m3fn)
        proj.weight_scale_inv = torch.empty(1, 4, dtype=torch.float32)
        self.assertFalse(self.fn(proj))

    def test_mxfp8_scale_inv_returns_false(self):
        """MXFP8 keeps uint8 e8m0 scales in weight_scale_inv [N, K/32]."""
        proj = _make_proj(torch.float8_e4m3fn)
        proj.weight_scale_inv = torch.empty(64, 16, dtype=torch.uint8)
        self.assertFalse(self.fn(proj))

    def test_no_weight_attribute_returns_false(self):
        """No weight attribute — should return False gracefully."""
        proj = SimpleNamespace()
        self.assertFalse(self.fn(proj))

    def test_per_channel_fp8_weight_scale_inv_returns_false(self):
        """Per-channel under the _inv name: weight_scale_inv [N, 1]: False."""
        proj = _make_proj(
            torch.float8_e4m3fn,
            weight_scale_shape=(64, 1),
            scale_name="weight_scale_inv",
        )
        self.assertFalse(self.fn(proj))

    def test_non_fp8_weight_with_weight_scale_inv_returns_false(self):
        """bf16 weight is not fp8 regardless of the scale name: False."""
        proj = _make_proj(
            torch.bfloat16,
            weight_scale_shape=(64, 4),
            scale_name="weight_scale_inv",
        )
        self.assertFalse(self.fn(proj))

    def test_non_128_block_k_returns_false(self):
        """A weight_scale block_k other than the fused group size is rejected
        (K/64 here); only Fp8LinearMethod's weight_scale_inv has a block size."""
        proj = _make_proj(torch.float8_e4m3fn, weight_scale_shape=(64, 8))
        self.assertFalse(self.fn(proj))

    def test_lora_wrapped_block_fp8_returns_false(self):
        """A LoRA wrapper mirrors the weight but no scale, so the fused paths
        hand its LoRA kernels bf16 instead of an (fp8, scale) tuple."""
        from sglang.srt.lora.layers import (
            ReplicatedLinearWithLoRA,
            RowParallelLinearWithLoRA,
        )

        for wrapper_cls in (ReplicatedLinearWithLoRA, RowParallelLinearWithLoRA):
            proj = _make_proj(
                torch.float8_e4m3fn,
                weight_scale_shape=(1, 4),
                scale_name="weight_scale_inv",
                weight_block_size=[128, 128],
            )
            proj.output_size = 64
            with self.subTest(wrapper=wrapper_cls.__name__):
                self.assertTrue(self.fn(proj))
                self.assertFalse(self.fn(wrapper_cls(proj, SimpleNamespace())))


class TestDetectGfx95QuantFormat(CustomTestCase):
    """Fp8LinearMethod's `weight_scale_inv` is final only after weight loading,
    so `__init__` leaves those layers "fp8_pending" and the first forward
    decides with `_is_block_scale_fp8`, then caches the result."""

    def setUp(self):
        import sglang.srt.models.deepseek_v2 as dsv2

        patcher = mock.patch.object(dsv2, "_is_gfx95_supported", True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.layer_cls = dsv2.DeepseekV2DecoderLayer

    def _formats(self, proj):
        """The format after __init__ and after the first forward."""
        layer = SimpleNamespace(
            self_attn=SimpleNamespace(fused_qkv_a_proj_with_mqa=proj)
        )
        layer._gfx95_quant_format = self.layer_cls._detect_gfx95_quant_format(layer)
        at_init = layer._gfx95_quant_format
        return at_init, self.layer_cls._resolve_gfx95_quant_format(layer)

    def test_native_block_fp8_weight_scale_inv_decided_on_first_forward(self):
        proj = _make_proj(
            torch.float8_e4m3fn,
            weight_scale_shape=(1, 4),
            scale_name="weight_scale_inv",
            weight_block_size=[128, 128],
        )
        self.assertEqual(self._formats(proj), ("fp8_pending", "fp8"))

    def test_per_channel_weight_scale_inv_resolves_to_bf16(self):
        proj = _make_proj(
            torch.float8_e4m3fn,
            weight_scale_shape=(64, 1),
            scale_name="weight_scale_inv",
        )
        self.assertEqual(self._formats(proj), ("fp8_pending", ""))

    def test_no_scale_resolves_to_bf16(self):
        proj = _make_proj(torch.float8_e4m3fn)
        self.assertEqual(self._formats(proj), ("fp8_pending", ""))

    def test_mxfp4_uint8_weight_detected_as_mxfp4(self):
        proj = _make_proj(torch.uint8, weight_scale_shape=(64, 4))
        self.assertEqual(self._formats(proj), ("mxfp4", "mxfp4"))

    def test_resolved_format_reads_no_module(self):
        """After the first forward, a forward reads only the cached format."""
        layer = SimpleNamespace(_gfx95_quant_format="fp8")
        self.assertEqual(self.layer_cls._resolve_gfx95_quant_format(layer), "fp8")


def _process_with_fnuz_aiter_per_token(activation_scheme, input_scale_value):
    """Drive the fnuz + aiter-per-token weight-processing path and return the
    resulting ``layer.input_scale`` (the value apply_fp8_linear would consume)."""
    from sglang.srt.layers.quantization import fp8

    method = fp8.Fp8LinearMethod.__new__(fp8.Fp8LinearMethod)
    method.block_quant = False
    method.use_mxfp8 = False
    method.cutlass_fp8_supported = False
    method.use_marlin = False
    method.is_checkpoint_fp8_serialized = True
    method.use_aiter_fp8_per_token = True
    method.use_per_token_if_dynamic = False
    method.quant_config = SimpleNamespace(
        activation_scheme=activation_scheme, weight_block_size=None
    )

    n, k = 32, 64
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(n, k).to(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.tensor([0.5], dtype=torch.float32), requires_grad=False
    )
    if input_scale_value is None:
        layer.input_scale = None
    else:
        layer.input_scale = torch.nn.Parameter(
            torch.tensor([input_scale_value], dtype=torch.float32), requires_grad=False
        )
    layer.logical_widths = [n]

    # Force the fnuz + aiter per-token branch deterministically regardless of the
    # runner's arch/env, and neutralize the real aiter weight shuffle.
    with (
        mock.patch.object(fp8, "_is_fp8_fnuz", True),
        mock.patch.object(fp8, "_use_aiter", True),
        mock.patch.object(fp8, "_is_cpu", False),
        mock.patch.object(fp8, "use_aiter_bpreshuffle_gemm", return_value=False),
    ):
        method.process_weights_after_loading(layer)

    return layer


class TestFnuzAiterPerTokenInputScale(unittest.TestCase):
    """Regression: the aiter per-token path forces dynamic per-token activation
    quant (use_per_token_if_dynamic), which is incompatible with a static
    per-tensor input_scale. Fp8LinearMethod.process_weights_after_loading must
    drop a static input_scale here so apply_fp8_linear (and the fused
    RMSNorm+quant path) quantize activations per token; keeping it would run
    static per-tensor quant and, on fnuz, against an un-doubled (2x-overrange)
    scale -> wrong GEMM results. weight_scale is still fnuz-doubled.
    """

    def test_static_input_scale_is_dropped(self):
        """A static input_scale must be dropped (None) on the per-token path."""
        layer = _process_with_fnuz_aiter_per_token(
            activation_scheme="static", input_scale_value=0.5
        )
        # Dropped so activations go through dynamic per-token quant. Pre-fix it
        # was kept (0.5, un-doubled); an earlier fix kept it doubled (1.0).
        self.assertIsNone(layer.input_scale)
        # weights still need the fnuz reinterpretation (0.5 -> 1.0).
        self.assertAlmostEqual(layer.weight_scale.flatten()[0].item(), 1.0, places=6)

    def test_dynamic_input_scale_stays_none(self):
        """Dynamic activation (input_scale is None) must not crash or be set."""
        layer = _process_with_fnuz_aiter_per_token(
            activation_scheme="dynamic", input_scale_value=None
        )
        self.assertIsNone(layer.input_scale)


def _absorb_v(*, kv_b_lora, bmm_into_buffer):
    """``rocm_absorb_v_bmm`` with a block-FP8 ``o_proj`` on the gfx95 fused path,
    the fused quant modelled on CPU; returns (output, bf16 reference)."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla_rocm,
    )

    torch.manual_seed(0)
    rows, heads, rank, v_dim = 3, 4, 8, 128
    attn_output = torch.randn(rows, heads, rank, dtype=torch.bfloat16)
    attn = SimpleNamespace(
        num_local_heads=heads,
        w_kc=torch.empty(heads, 1, rank, dtype=torch.bfloat16),
        w_vc=torch.randn(heads, rank, v_dim, dtype=torch.bfloat16),
        w_scale=1.0,
        o_proj=_make_proj(
            torch.float8_e4m3fn,
            weight_scale_shape=(64, 4),
            scale_name="weight_scale_inv",
            weight_block_size=[128, 128],
        ),
        kv_b_proj=SimpleNamespace(set_lora=kv_b_lora),
    )

    def fused_quant(x, group_size, dtype_quant, transpose_scale):
        flat = x.flatten(1, 2)
        return flat, torch.ones(flat.shape[0], flat.shape[1] // group_size)

    with (
        mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", True),
        mock.patch.object(forward_mla_rocm, "_use_aiter_bpreshuffle_gfx95", False),
        mock.patch.object(
            forward_mla_rocm, "fused_flatten_fp8_group_quant", fused_quant, create=True
        ),
        mock.patch.object(
            forward_mla_rocm, "emit_transposed_bpreshuffle_scale", return_value=False
        ),
        mock.patch.object(
            forward_mla_rocm,
            "is_in_tc_piecewise_cuda_graph",
            return_value=not bmm_into_buffer,
        ),
        mock.patch.object(
            forward_mla_rocm,
            "get_exec",
            return_value=SimpleNamespace(
                kernel=SimpleNamespace(enable_amd_monokernel=False)
            ),
        ),
    ):
        got = forward_mla_rocm.rocm_absorb_v_bmm(attn, attn_output)
    want = torch.bmm(attn_output.transpose(0, 1), attn.w_vc).transpose(0, 1)
    return got, want.flatten(1, 2)


class TestKvBLoraKeepsVOutputBf16(CustomTestCase):
    """The kv_b_proj LoRA correction adds into the absorbed V output with
    ``.view()``; a fused (fp8, scale) tuple there raises AttributeError, so with
    an adapter the output stays bf16 and o_proj quantizes it afterwards."""

    def test_v_output_with_and_without_adapter(self):
        for bmm_into_buffer in (True, False):
            for kv_b_lora in (False, True):
                with self.subTest(bmm_into_buffer=bmm_into_buffer, kv_b_lora=kv_b_lora):
                    got, want = _absorb_v(
                        kv_b_lora=kv_b_lora, bmm_into_buffer=bmm_into_buffer
                    )
                    self.assertEqual(isinstance(got, tuple), not kv_b_lora)
                    torch.testing.assert_close(got[0] if not kv_b_lora else got, want)


class TestQkvALoraTakesBf16Input(CustomTestCase):
    """The QKV-A LoRA kernels assert on tensor methods of their input
    (``x.is_contiguous()``), so the norm in front of a LoRA-wrapped
    fused_qkv_a_proj_with_mqa must emit bf16, not a (quantized, scale) tuple.
    LoRA wraps the projection after __init__ and before the first forward."""

    def test_wrapped_projection_resolves_to_bf16(self):
        from sglang.srt.lora.layers import ReplicatedLinearWithLoRA
        from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer

        for wrapped in (False, True):
            proj = _make_proj(
                torch.float8_e4m3fn,
                weight_scale_shape=(1, 4),
                scale_name="weight_scale_inv",
                weight_block_size=[128, 128],
            )
            if wrapped:
                proj.output_size = 64
                proj = ReplicatedLinearWithLoRA(proj, SimpleNamespace())
                proj.set_lora_info(torch.zeros(1, 4, 8), torch.zeros(1, 8, 4))
            layer = SimpleNamespace(
                _gfx95_quant_format="fp8_pending",
                self_attn=SimpleNamespace(fused_qkv_a_proj_with_mqa=proj),
            )
            with self.subTest(wrapped=wrapped):
                self.assertEqual(
                    DeepseekV2DecoderLayer._resolve_gfx95_quant_format(layer),
                    "" if wrapped else "fp8",
                )


if __name__ == "__main__":
    unittest.main()
