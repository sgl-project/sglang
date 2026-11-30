"""Unit tests for kimi_k3_rocm_quant, kimi_k3_amd.kda_inproj and the K3 weight-merge guard."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.quark.quark import QuarkConfig, QuarkLinearMethod
from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models import kimi_k3_rocm_quant
from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, _is_unquantized_mergeable
from sglang.srt.models.kimi_k3_amd.kda_inproj import (
    KimiK3KdaInprojFp8Hip,
    k3_kda_inproj_fp8_tail_rows,
    k3_merge_kda_inproj_fp8,
)
from sglang.srt.models.kimi_k3_rocm_quant import (
    _k3_channel_fp8_to_bf16,
    k3_fused_decode_f_b_weight,
    k3_kv_b_for_absorb,
)
from sglang.test.test_utils import CustomTestCase


def _per_channel_fp8(out_features: int, in_features: int):
    torch.manual_seed(0)
    dense = torch.randn(out_features, in_features, dtype=torch.float32)
    # Spread the per-channel magnitudes so a wrongly-broadcast scale cannot
    # coincidentally reproduce the right answer.
    dense *= torch.logspace(-1, 1, out_features).unsqueeze(1)
    scale = dense.abs().amax(dim=1, keepdim=True) / 448.0
    weight = (dense / scale).to(torch.float8_e4m3fn)
    return weight, scale, dense


class TestChannelFp8ToBf16(CustomTestCase):
    """The absorb's BF16 kv_b and the in-proj's f_b scale each channel by its own."""

    def test_dequantizes_every_channel_with_its_own_scale(self):
        weight, scale, dense = _per_channel_fp8(out_features=8, in_features=16)
        module = SimpleNamespace(weight_scale=scale.squeeze(1))

        out = _k3_channel_fp8_to_bf16(module, weight)

        self.assertEqual(out.dtype, torch.bfloat16)
        # Only the original fp8 rounding plus the bf16 cast separate this from
        # the checkpoint's own values; no second quantization.
        exact = weight.to(torch.float32) * scale
        torch.testing.assert_close(out.float(), exact, rtol=0.01, atol=0.0)
        # Guard the failure this replaced: one shared scale would leave the
        # low-magnitude channels far from their true values.
        worst = ((out.float() - dense).abs().sum(1) / dense.abs().sum(1)).max()
        self.assertLess(worst.item(), 0.05)


class TestMergeDtypeGuard(CustomTestCase):
    """``_merge_weights_as_views`` cats ``.weight`` alone, so fusing a quantized
    projection silently drops the scale tensors that give its integer payload
    meaning. Only dtypes that carry their full value in ``.weight`` may fuse."""

    def test_rejects_float32(self):
        """The merged buffer is only built for the two half dtypes the fused
        KDA/MoE kernels read; fp32 must not slip in through a dtype-agreement
        check that only asks whether the operands match each other."""
        weights = [torch.zeros(4, 4, dtype=torch.float32) for _ in range(2)]
        self.assertFalse(_is_unquantized_mergeable(weights))


_FORWARD_MLA_ROCM = (
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"
)


@mock.patch(f"{_FORWARD_MLA_ROCM}._use_aiter_gfx95", True)
class TestKvBForAbsorb(CustomTestCase):
    """The MLA absorb BMMs take one scalar w_scale, so with the opt-in on gfx950 +
    AITER kv_b is requantized to per-tensor FP8; by default it is dequantized to BF16."""

    def setUp(self):
        stack = contextlib.ExitStack()
        stack.enter_context(envs.SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8.override(True))
        self.addCleanup(stack.close)

    def test_opt_in_requantizes_to_one_tensor_scale(self):
        module = _quark_fp8_linear(8)
        weight, scale = module.weight, module.weight_scale.view(-1, 1)

        q, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

        self.assertEqual((q.dtype, q.shape), (weight.dtype, weight.shape))
        self.assertEqual(tensor_scale.numel(), 1)
        # The largest channel spans the full FP8 range, so nothing clips.
        self.assertEqual(q.float().abs().max().item(), torch.finfo(q.dtype).max)
        # Error is bounded by one FP8 step at the tensor-wide scale.
        exact = weight.float() * scale
        err = (q.float() * tensor_scale - exact).abs().max()
        self.assertLess(err.item(), 0.07 * exact.abs().max().item())

    def test_reload_refreshes_the_scale_in_place(self):
        """A captured graph keeps reading the first scale tensor, so a reload must
        write the new scale into it rather than hand back a fresh tensor."""
        first = _quark_fp8_linear(8)
        _, scale_1 = k3_kv_b_for_absorb(module=first, w_scale=1.0)
        second = _quark_fp8_linear(8)
        second.weight_scale = second.weight_scale * 4
        _, want = k3_kv_b_for_absorb(module=second, w_scale=1.0)
        self.assertFalse(torch.equal(scale_1, want))

        _, got = k3_kv_b_for_absorb(module=second, w_scale=scale_1)

        self.assertIs(got, scale_1)
        torch.testing.assert_close(scale_1, want, rtol=0, atol=0)

    def test_off_keeps_the_bf16_dequant(self):
        module = _quark_fp8_linear(8)

        with envs.SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8.override(False):
            out, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

        self.assertIsNone(tensor_scale)
        torch.testing.assert_close(out, _k3_channel_fp8_to_bf16(module, module.weight))

    def test_the_opt_in_is_off_when_unset(self):
        module = _quark_fp8_linear(8)

        with envs.SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8.override(None):
            envs.SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8.clear()
            _, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

        self.assertIsNone(tensor_scale)

    def test_no_requant_of_a_layout_it_does_not_recognize(self):
        """Under the opt-in, a per-channel FP8 kv_b not in a Quark layout stays BF16."""
        module = _quark_fp8_linear(8)
        module.quant_method = None

        out, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

        self.assertIsNone(tensor_scale)
        torch.testing.assert_close(out, _k3_channel_fp8_to_bf16(module, module.weight))

    def test_no_requant_where_the_absorb_has_no_fp8_kernel(self):
        """Off gfx950 + AITER the absorb dequantizes an FP8 w_kc/w_vc to BF16,
        so a requant would add its error for no speedup."""
        module = _quark_fp8_linear(8)

        with mock.patch(f"{_FORWARD_MLA_ROCM}._use_aiter_gfx95", False):
            out, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

        self.assertIsNone(tensor_scale)
        torch.testing.assert_close(out, _k3_channel_fp8_to_bf16(module, module.weight))

    def test_restored_processed_state_matches_the_checkpoint(self):
        """A restored processed kv_b (transposed, maybe preshuffled) must give
        the same absorb weights as the checkpoint layout."""
        for preshuffle in (False, True):
            module = _quark_fp8_linear(32, in_features=64)
            want_q, want_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)
            with (
                self.subTest(preshuffle=preshuffle),
                _quark_processing(fnuz=False, preshuffle=preshuffle),
            ):
                module.scheme.process_weights_after_loading(module)
                got_q, got_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

                self.assertEqual(got_q.shape, want_q.shape)
                self.assertTrue(
                    torch.equal(got_q.view(torch.uint8), want_q.view(torch.uint8))
                )
                torch.testing.assert_close(got_scale, want_scale, rtol=0, atol=0)


_QUARK_FP8 = "sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8"


def _aiter_shuffle_16x16(weight: torch.Tensor) -> torch.Tensor:
    # AITER's shuffle_weight(layout=(16, 16)) for a one-byte [N, K] weight.
    n, k = weight.shape
    return (
        weight.view(n // 16, 16, k // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
    )


@contextlib.contextmanager
def _quark_processing(*, fnuz: bool, preshuffle: bool = False):
    # QuarkW8A8Fp8.process_weights_after_loading as an fnuz or OCP GPU runs it;
    # narrow partitions stay FP8, as K3's 128-row f_a does.
    with (
        mock.patch(f"{_QUARK_FP8}._is_hip", False),
        mock.patch(f"{_QUARK_FP8}._is_fp8_fnuz", fnuz),
        # Both copies of the predicate, so the unshuffle sees what was shuffled.
        mock.patch(f"{_QUARK_FP8}.use_aiter_bpreshuffle_gemm", return_value=preshuffle),
        mock.patch(
            "sglang.srt.layers.quantization.fp8_utils.use_aiter_bpreshuffle_gemm",
            return_value=preshuffle,
        ),
        mock.patch(
            f"{_QUARK_FP8}.shuffle_weight",
            lambda weight, layout: _aiter_shuffle_16x16(weight),
            create=True,
        ),
    ):
        yield


def _quark_fp8_linear(out_features: int, in_features: int = 16):
    scheme = QuarkW8A8Fp8(
        {"qscheme": "per_channel"}, {"qscheme": "per_channel", "is_dynamic": True}
    )
    scheme.out_dtype = torch.bfloat16
    weight, scale, _ = _per_channel_fp8(out_features, in_features)
    return SimpleNamespace(
        weight=weight,
        weight_scale=scale.squeeze(1),
        scheme=scheme,
        quant_method=mock.Mock(spec=QuarkLinearMethod),
    )


def _dequant(linear) -> torch.Tensor:
    return linear.weight.float() * linear.weight_scale.view(-1, 1)


class _QuarkFp8Config(QuarkConfig):
    # Quark per-channel FP8 for every linear not excluded by prefix or class name;
    # Quark's layer_type_quant_config matches the class name.

    def __init__(self, excluded=()):
        self.excluded = excluded

    def get_quant_method(self, layer, prefix):
        if prefix in self.excluded or type(layer).__name__ in self.excluded:
            return UnquantizedLinearMethod()
        layer.scheme = _quark_fp8_linear(1).scheme
        return QuarkLinearMethod(None)


# KDA in-proj of a toy layer: head_dim 8, 3 local heads, so [q,k,v,g] = 96 rows.
_HEAD_DIM, _HEADS = 8, 3
_QKVG_SIZES = [72, 24]


def _pin_kda_inproj_fusion_on(test: CustomTestCase) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.override(True))
    test.addCleanup(stack.close)


def _tail_rows(quant_config=None) -> int:
    return k3_kda_inproj_fp8_tail_rows(
        quant_config=quant_config or _QuarkFp8Config(),
        prefix="kda",
        hidden_size=16,
        head_dim=_HEAD_DIM,
        local_num_heads=_HEADS,
        head_tp_size=1,
    )


def _kda_inproj_linears(tail: int = None) -> dict:
    # [q,k,v,g] = 96 rows plus the tail k3_kda_inproj_fp8_tail_rows reserves.
    tail = _tail_rows() if tail is None else tail
    return dict(
        qkvg_proj=_quark_fp8_linear(96 + tail),
        qkvg_sizes=_QKVG_SIZES,
        f_a_proj=_quark_fp8_linear(_HEAD_DIM),
        b_proj=_quark_fp8_linear(_HEADS),
        f_b_proj=_quark_fp8_linear(_HEAD_DIM * _HEADS, in_features=_HEAD_DIM),
    )


class TestKdaInprojFp8TailRows(CustomTestCase):
    """[f_a | b] rows are reserved only when all four in-proj linears are Quark FP8."""

    def setUp(self):
        _pin_kda_inproj_fusion_on(self)

    def test_tail_pads_the_merged_width_to_64(self):
        # 96 + 8 + 3 = 107 rows; N % 64 == 0 keeps AITER's preshuffled FP8 GEMM.
        self.assertEqual(96 + _tail_rows(), 128)

    def test_global_output_sizes_shard_to_the_reserved_tail(self):
        """fused_qkvg_proj shards each global size by head TP;
        every rank must get exactly the per-rank tail the merge fills."""
        tp = 4
        helper = KimiK3KdaInprojFp8Hip.build(
            quant_config=_QuarkFp8Config(),
            prefix="kda",
            hidden_size=16,
            head_dim=_HEAD_DIM,
            local_num_heads=_HEADS,
            head_tp_size=tp,
        )

        sizes = helper.qkvg_output_sizes(projection_size=24 * tp)

        self.assertEqual(sizes, [rows * tp for rows in [24] * 4 + [_tail_rows()]])

    def test_no_tail_when_any_linear_is_not_quark_fp8(self):
        """Each linear is resolved by its own prefix: [q,k,v,g] kept BF16 while
        f_a/b/f_b are FP8 (or the reverse) must keep the split projection."""
        for name in ("fused_qkvg_proj", "f_a_proj", "b_proj", "f_b_proj"):
            with self.subTest(name=name):
                quant_config = _QuarkFp8Config(excluded=(f"kda.{name}",))
                self.assertEqual(_tail_rows(quant_config), 0)

    def test_tail_follows_the_quant_config_of_each_real_class(self):
        """A config that resolves linears by class name must see each one's own class,
        or the tail is sized for layers that do not load as FP8."""
        for cls in (
            "MergedColumnParallelLinear",
            "ReplicatedLinear",
            "ColumnParallelLinear",
        ):
            with self.subTest(cls=cls):
                self.assertEqual(_tail_rows(_QuarkFp8Config(excluded=(cls,))), 0)

    def test_env_disables_the_tail(self):
        with envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.override(False):
            self.assertEqual(_tail_rows(), 0)

    def test_other_quant_configs_are_not_probed(self):
        """The probe is a linear without weights or parallel state; only Quark's
        get_quant_method is known to resolve it, so other configs must not see it."""
        other = mock.Mock(spec=["get_quant_method"])
        other.get_quant_method.side_effect = AssertionError("probed")
        self.assertEqual(_tail_rows(other), 0)


class TestMergeKdaInprojFp8(CustomTestCase):
    """The merged buffer has to carry every projection's channel scales; a raw
    row-cat of FP8 payloads would silently drop them."""

    def setUp(self):
        _pin_kda_inproj_fusion_on(self)

    def test_merged_rows_keep_every_channel_scale(self):
        mods = _kda_inproj_linears()
        expected = torch.cat(
            [
                _dequant(mods["qkvg_proj"])[:96],
                _dequant(mods["f_a_proj"]),
                _dequant(mods["b_proj"]),
            ]
        )

        sizes, f_b = k3_merge_kda_inproj_fp8(**mods)

        # Checkpoint layout, [out, in] and [out], for the loader to process.
        merged = _dequant(mods["qkvg_proj"])
        torch.testing.assert_close(merged[:107], expected)
        self.assertEqual(merged[107:].abs().max().item(), 0.0)
        self.assertEqual(sizes, [72, 24, 8, 3, 21])
        torch.testing.assert_close(f_b, _dequant(mods["f_b_proj"]).to(torch.bfloat16))

    def test_merge_fills_the_reserved_rows_in_place(self):
        """Swapping in a new, slightly wider buffer would free the wide weight
        and strand caching-allocator segments on every KDA layer."""
        mods = _kda_inproj_linears()
        weight, scale = mods["qkvg_proj"].weight, mods["qkvg_proj"].weight_scale
        ptrs = (weight.data_ptr(), scale.data_ptr())

        k3_merge_kda_inproj_fp8(**mods)

        self.assertIs(mods["qkvg_proj"].weight, weight)
        self.assertIs(mods["qkvg_proj"].weight_scale, scale)
        self.assertEqual((weight.data_ptr(), scale.data_ptr()), ptrs)

    def test_projection_without_a_channel_scale_skips_the_merge(self):
        """A BF16 or block-FP8 Kimi-K3 checkpoint has no per-channel weight_scale;
        loading it must skip the FP8 merge instead of raising."""
        mods = {
            name: SimpleNamespace(
                weight=torch.zeros(rows, cols, dtype=torch.bfloat16), quant_method=None
            )
            for name, rows, cols in (
                ("qkvg_proj", 96, 16),
                ("f_a_proj", 8, 16),
                ("b_proj", 3, 16),
                ("f_b_proj", 24, 8),
            )
        }
        self.assertIsNone(k3_merge_kda_inproj_fp8(qkvg_sizes=_QKVG_SIZES, **mods))

    @staticmethod
    def _process(linear) -> None:
        # What QuarkW8A8Fp8.process_weights_after_loading leaves: an [in, out] view.
        linear.weight = linear.weight.t()
        linear.weight_scale = linear.weight_scale.view(-1, 1)

    @classmethod
    def _restored_processed_state(cls) -> dict:
        # A ShardedStateLoader restore: processed modules holding a merged tail.
        mods = _kda_inproj_linears()
        k3_merge_kda_inproj_fp8(**mods)
        for name in ("qkvg_proj", "f_a_proj", "b_proj", "f_b_proj"):
            cls._process(mods[name])
        return mods

    def test_processed_state_keeps_the_restored_tail(self):
        mods = self._restored_processed_state()
        weight = mods["qkvg_proj"].weight
        before = weight.float().clone()

        sizes, f_b = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [72, 24, 8, 3, 21])
        self.assertIsNone(f_b)
        self.assertIs(mods["qkvg_proj"].weight, weight)
        torch.testing.assert_close(weight.float(), before, rtol=0, atol=0)

    def test_processed_state_from_an_fnuz_gpu_keeps_the_restored_tail(self):
        """On e4m3fnuz GPUs (MI300) processing doubles every channel scale, the
        merged pad rows' included; a correctly saved state must still restore."""
        mods = _kda_inproj_linears()
        k3_merge_kda_inproj_fp8(**mods)
        with _quark_processing(fnuz=True):
            for name in ("qkvg_proj", "f_a_proj", "b_proj", "f_b_proj"):
                mods[name].scheme.process_weights_after_loading(mods[name])

        sizes, f_b = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [72, 24, 8, 3, 21])
        self.assertIsNone(f_b)

    def test_processed_tail_that_was_never_merged_raises(self):
        """A state saved without the tail loads into a narrowed view and leaves the
        reserved rows uninitialized; serving them would corrupt f_a and beta."""
        mods = self._restored_processed_state()
        mods["qkvg_proj"].weight_scale[96:].normal_()

        with self.assertRaisesRegex(RuntimeError, "same"):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_tail_with_stale_b_scales_raises(self):
        """A restored tail whose b scales differ from b_proj's serves a wrong beta."""
        mods = self._restored_processed_state()
        mods["qkvg_proj"].weight_scale[104:107] *= 2

        with self.assertRaisesRegex(RuntimeError, "same"):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_narrow_b_proj_dequantized_to_bf16(self):
        mods = self._restored_processed_state()
        b_proj = mods["b_proj"]
        b_proj.weight = b_proj.weight.t().to(torch.bfloat16).t()
        b_proj.weight_scale = None

        sizes, _ = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [72, 24, 8, 3, 21])

    def test_mixed_processed_and_checkpoint_layouts_raise(self):
        mods = _kda_inproj_linears()
        self._process(mods["qkvg_proj"])
        with self.assertRaises(RuntimeError):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_state_without_a_tail_skips_the_merge(self):
        mods = _kda_inproj_linears(tail=0)
        for name in ("qkvg_proj", "f_a_proj", "b_proj", "f_b_proj"):
            self._process(mods[name])
        self.assertIsNone(k3_merge_kda_inproj_fp8(**mods))


class TestKdaAttentionInprojFp8(CustomTestCase):
    """KimiK3DeltaAttention's post-load merge and forward through KimiK3KdaInprojFp8Hip."""

    def setUp(self):
        _pin_kda_inproj_fusion_on(self)

    @staticmethod
    def _kda_attention(mods: dict = None) -> torch.nn.Module:
        mods = mods or _kda_inproj_linears()
        attn = torch.nn.Module()
        attn.__dict__.update(
            use_full_rank_gate=True,
            fused_qkvg_proj=mods["qkvg_proj"],
            split_sizes=mods["qkvg_sizes"],
            f_a_proj=mods["f_a_proj"],
            b_proj=mods["b_proj"],
            f_b_proj=mods["f_b_proj"],
            _kda_inproj_fp8_hip=KimiK3KdaInprojFp8Hip(
                tail_rows=_tail_rows(), head_tp_size=1
            ),
            _bfa_f_b_w=None,
            _derived_weight_cache_error=None,
            o_norm=SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16)),
        )
        return attn

    def test_merged_layer_rejects_online_weight_updates(self):
        """f_a/b rows moved into fused_qkvg_proj and the cached BF16 f_b would
        not follow a reload, so the updater must refuse before writing."""
        attn = self._kda_attention()
        model = torch.nn.Sequential(attn)
        self.assertIsNone(_unsupported_derived_weight_cache_error(model))

        KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertEqual(attn.fused_qkvg_proj.weight.shape[0], 128)
        self.assertIsNotNone(attn._bfa_f_b_w)
        self.assertIn(
            "SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ=0",
            _unsupported_derived_weight_cache_error(model),
        )

    def test_processed_state_runs_f_b_on_its_projection(self):
        attn = self._kda_attention(TestMergeKdaInprojFp8._restored_processed_state())

        KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertEqual(attn._kda_inproj_fp8_hip.sizes, [72, 24, 8, 3, 21])
        self.assertIsNone(attn._bfa_f_b_w)
        fused = torch.randn(4, 128)
        gate = object()
        received = []
        attn.__dict__.update(
            fused_qkvg_proj=lambda x: (fused, None),
            f_b_proj=lambda f_a: (received.append(f_a) or gate, None),
        )

        _, _, forget_gate, _ = KimiK3DeltaAttention.forward_qkvbfg_fused(
            attn, torch.randn(4, 16)
        )

        self.assertIs(forget_gate, gate)
        torch.testing.assert_close(received[0], fused[:, 96:104], rtol=0, atol=0)

    def test_fp16_activations_run_f_b_on_its_projection(self):
        """The cached f_b is BF16 and the BF16-only tiny GEMM rejects FP16 f_a, so
        --dtype float16 must leave no cache and fall through to f_b_proj."""
        attn = self._kda_attention()
        attn.o_norm.weight = torch.ones(8, dtype=torch.float16)

        KimiK3DeltaAttention._merge_bfa_weights(attn)
        self.assertIsNone(attn._bfa_f_b_w)
        self.assertIsNone(attn._kda_inproj_fp8_hip.f_b_weight)

        bf16 = self._kda_attention()
        KimiK3DeltaAttention._merge_bfa_weights(bf16)
        self.assertEqual(bf16._bfa_f_b_w.dtype, torch.bfloat16)

    def test_reserved_tail_missing_after_load_raises(self):
        """A layer built with the tail runs the merged forward, which has no split
        without those rows; the load must fail with the same-setting hint instead."""
        attn = self._kda_attention(_kda_inproj_linears(tail=0))

        with self.assertRaisesRegex(RuntimeError, "same"):
            KimiK3DeltaAttention._merge_bfa_weights(attn)

    def test_rerun_keeps_the_merge(self):
        """A second post_load_weights must keep the FP8 merge, not fall back to the
        BF16 merge over weights that no longer have the checkpoint layout."""
        attn = self._kda_attention()
        KimiK3DeltaAttention._merge_bfa_weights(attn)
        sizes, f_b = attn._kda_inproj_fp8_hip.sizes, attn._bfa_f_b_w
        TestMergeKdaInprojFp8._process(attn.fused_qkvg_proj)

        KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertIs(attn._kda_inproj_fp8_hip.sizes, sizes)
        self.assertIs(attn._bfa_f_b_w, f_b)


class TestFusedDecodeFbWeight(CustomTestCase):
    """The fused KDA decode takes a dense f_b with no scale argument,
    so a Quark per-channel FP8 f_b must reach it with every channel's scale applied."""

    def test_post_processed_quark_f_b_disables_fused_decode_instead_of_crashing(self):
        """Sharded and remote loaders transpose the FP8 f_b before post_load_weights;
        that weight must not crash the load."""
        weight, scale, _ = _per_channel_fp8(out_features=32, in_features=16)
        scheme = QuarkW8A8Fp8(
            {"qscheme": "per_channel"},
            {"qscheme": "per_channel", "is_dynamic": True},
        )
        f_b = torch.nn.Module()
        f_b.weight = torch.nn.Parameter(weight, requires_grad=False)
        f_b.weight_scale = torch.nn.Parameter(scale.squeeze(1), requires_grad=False)
        f_b.quant_method = mock.Mock(spec=QuarkLinearMethod)
        f_b.scheme = scheme
        scheme.process_weights_after_loading(f_b)

        with mock.patch.object(kimi_k3_rocm_quant, "print_warning_once") as warn:
            self.assertIsNone(k3_fused_decode_f_b_weight(f_b))
        warn.assert_called_once()


if __name__ == "__main__":
    unittest.main()
