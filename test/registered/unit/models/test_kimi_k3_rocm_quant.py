"""Unit tests for kimi_k3_rocm_quant, kimi_k3_amd.kda_inproj and the K3 weight-merge guard."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.quantization.quark.quark import QuarkConfig, QuarkLinearMethod
from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models import kimi_k3, kimi_k3_rocm_quant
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
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase


def _per_channel_fp8(out_features: int, in_features: int, seed: int = 0):
    torch.manual_seed(seed)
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
        """A captured graph keeps reading the first scale tensor,
        so a reload must write the new scale into it, not hand back a new tensor."""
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
        """A restored processed kv_b, transposed and maybe preshuffled,
        must give the same absorb weights as the checkpoint layout."""
        for preshuffle in (False, True):
            module = _quark_fp8_linear(64, in_features=64)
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

    def test_restored_static_activation_kv_b_dequantizes_in_the_checkpoint_layout(self):
        """Static-activation Quark kv_b is never requantized, but processing transposes it too,
        so its restored BF16 dequant must undo that, not scale the wrong axis."""
        for preshuffle in (False, True):
            module = _quark_fp8_linear(64, in_features=32)
            module.scheme = QuarkW8A8Fp8(
                {"qscheme": "per_channel"},
                {"qscheme": "per_tensor", "is_dynamic": False},
            )
            module.scheme.out_dtype = torch.bfloat16
            module.input_scale = torch.tensor([0.5])
            want = _k3_channel_fp8_to_bf16(module, module.weight)
            with (
                self.subTest(preshuffle=preshuffle),
                _quark_processing(fnuz=False, preshuffle=preshuffle),
            ):
                module.scheme.process_weights_after_loading(module)
                got, tensor_scale = k3_kv_b_for_absorb(module=module, w_scale=1.0)

                self.assertIsNone(tensor_scale)
                self.assertTrue(torch.equal(got, want))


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
def _quark_processing(*, fnuz: bool, preshuffle: bool = False, hip: bool = False):
    # QuarkW8A8Fp8.process_weights_after_loading on an fnuz or OCP GPU;
    # with hip, N % 16 != 0 partitions become BF16; AITER preshuffles only N % 64 == 0.
    def shuffles(rows):
        return preshuffle and rows % 64 == 0

    with (
        mock.patch(f"{_QUARK_FP8}._is_hip", hip),
        mock.patch(f"{_QUARK_FP8}._is_fp8_fnuz", fnuz),
        # Both copies of the predicate, so the unshuffle sees what was shuffled.
        mock.patch(f"{_QUARK_FP8}.use_aiter_bpreshuffle_gemm", side_effect=shuffles),
        mock.patch(
            "sglang.srt.layers.quantization.fp8_utils.use_aiter_bpreshuffle_gemm",
            side_effect=shuffles,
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


# KDA in-proj of a toy layer: head_dim 8, 3 local heads, so [q,k,v,g] = 96 rows;
# hidden 32 meets AITER's preshuffle K % 32 == 0.
_HIDDEN, _HEAD_DIM, _HEADS = 32, 8, 3
_QKVG_SIZES = [72, 24]
# Restores use head_dim 32, so f_b has K % 32 == 0 for the preshuffle;
# ROCm Quark keeps f_a, b and f_b in FP8 at 16 heads, and b in BF16 at 2 (as K3's 12 per rank).
_FP8_TAIL = dict(head_dim=32, heads=16)
_BF16_B = dict(head_dim=32, heads=2)
_LINEARS = ("qkvg_proj", "f_a_proj", "b_proj", "f_b_proj")


def _pin_kda_inproj_fusion_on(test: CustomTestCase) -> None:
    stack = contextlib.ExitStack()
    stack.enter_context(envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.override(True))
    test.addCleanup(stack.close)


def _tail_rows(quant_config=None, *, head_dim=_HEAD_DIM, heads=_HEADS) -> int:
    return k3_kda_inproj_fp8_tail_rows(
        quant_config=quant_config or _QuarkFp8Config(),
        prefix="kda",
        hidden_size=_HIDDEN,
        head_dim=head_dim,
        local_num_heads=heads,
        head_tp_size=1,
    )


def _kda_inproj_linears(*, head_dim=_HEAD_DIM, heads=_HEADS, tail=None) -> dict:
    # k3_merge_kda_inproj_fp8 arguments: [q,k,v,g] plus `tail` rows (default: the reserved tail).
    proj = head_dim * heads
    tail_rows = _tail_rows(head_dim=head_dim, heads=heads)
    tail = tail_rows if tail is None else tail
    return dict(
        qkvg_proj=_quark_fp8_linear(4 * proj + tail, in_features=_HIDDEN),
        qkvg_sizes=[3 * proj, proj],
        tail_rows=tail_rows,
        hidden_size=_HIDDEN,
        head_dim=head_dim,
        local_num_heads=heads,
        f_a_proj=_quark_fp8_linear(head_dim, in_features=_HIDDEN),
        b_proj=_quark_fp8_linear(heads, in_features=_HIDDEN),
        f_b_proj=_quark_fp8_linear(proj, in_features=head_dim),
    )


def _quark_restore(mods: dict, *, names=_LINEARS) -> dict:
    # What a ShardedStateLoader restore hands post_load_weights: ROCm Quark's processed modules.
    with _quark_processing(fnuz=False, hip=True):
        for name in names:
            mods[name].scheme.process_weights_after_loading(mods[name])
    return mods


def _bf16_dequant(linear) -> None:
    # A processed FP8 linear as a scale-less BF16 [in, out] view.
    dense = linear.weight.t().float() * linear.weight_scale.view(-1, 1)
    linear.weight, linear.weight_scale = dense.to(torch.bfloat16).t(), None


class TestKdaInprojFp8TailRows(CustomTestCase):
    """[f_a | b] rows are reserved only when all four in-proj linears are Quark FP8."""

    def setUp(self):
        _pin_kda_inproj_fusion_on(self)

    def test_tail_pads_the_merged_width_to_64(self):
        # N % 64 == 0 keeps AITER's preshuffled FP8 GEMM; an aligned width gets no pad.
        aligned = k3_kda_inproj_fp8_tail_rows(
            quant_config=_QuarkFp8Config(),
            prefix="kda",
            hidden_size=_HIDDEN,
            head_dim=16,
            local_num_heads=48,
            head_tp_size=1,
        )
        self.assertEqual(aligned, 16 + 48)
        # 96 + 8 + 3 = 107 rows, padded up to 128.
        self.assertEqual(96 + _tail_rows(), 128)

    def test_no_tail_when_any_linear_is_not_quark_fp8(self):
        """Each linear is resolved by its own prefix;
        [q,k,v,g] in BF16 with FP8 f_a/b/f_b, or the reverse, keeps the split projection."""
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

    def test_no_tail_when_the_padded_gemm_cannot_preshuffle(self):
        """The pad makes AITER preshuffle the wide weight, which needs K % 32 == 0."""
        tail = k3_kda_inproj_fp8_tail_rows(
            quant_config=_QuarkFp8Config(),
            prefix="kda",
            hidden_size=48,
            head_dim=_HEAD_DIM,
            local_num_heads=_HEADS,
            head_tp_size=1,
        )
        self.assertEqual(tail, 0)

    def test_env_disables_the_tail(self):
        with envs.SGLANG_OPT_HIP_K3_FUSE_KDA_INPROJ.override(False):
            self.assertEqual(_tail_rows(), 0)

    def test_other_quant_configs_are_not_probed(self):
        """The probe is a linear without weights or parallel state;
        only Quark's get_quant_method is known to resolve it, so others must not see it."""
        other = mock.Mock(spec=["get_quant_method"])
        other.get_quant_method.side_effect = AssertionError("probed")
        self.assertEqual(_tail_rows(other), 0)


_PROCESSED_LAYOUT_ERROR = "not the processed Quark per-channel FP8 layout"


class TestMergeKdaInprojFp8(CustomTestCase):
    """The merged buffer has to carry every projection's channel scales;
    a raw row-cat of FP8 payloads would silently drop them."""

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
        """Swapping in a new, slightly wider buffer frees the wide weight,
        which strands caching-allocator segments on every KDA layer."""
        mods = _kda_inproj_linears()
        weight, scale = mods["qkvg_proj"].weight, mods["qkvg_proj"].weight_scale
        ptrs = (weight.data_ptr(), scale.data_ptr())

        k3_merge_kda_inproj_fp8(**mods)

        self.assertIs(mods["qkvg_proj"].weight, weight)
        self.assertIs(mods["qkvg_proj"].weight_scale, scale)
        self.assertEqual((weight.data_ptr(), scale.data_ptr()), ptrs)

    def test_fresh_load_rejects_shapes_it_was_not_sized_for(self):
        """The merge writes head_dim f_a rows, one b row per head and their [N] scales,
        and the forget gate needs f_b as [head_dim * heads, head_dim]."""
        scale_2d = _kda_inproj_linears()
        qkvg = scale_2d["qkvg_proj"]
        qkvg.weight_scale = qkvg.weight_scale.view(-1, 1)
        short_b = _quark_fp8_linear(_HEADS - 1, in_features=_HIDDEN)
        wide_k64 = _quark_fp8_linear(96 + _tail_rows(), in_features=2 * _HIDDEN)
        for name, mods in (
            ("other_width", {**_kda_inproj_linears(), "tail_rows": _tail_rows() + 64}),
            (
                "other_hidden_size",
                {**_kda_inproj_linears(), "hidden_size": 2 * _HIDDEN},
            ),
            ("wide_input_width", {**_kda_inproj_linears(), "qkvg_proj": wide_k64}),
            ("one_b_row_short", {**_kda_inproj_linears(), "b_proj": short_b}),
            (
                "other_f_b_shape",
                {**_kda_inproj_linears(), "f_b_proj": _quark_fp8_linear(64, 32)},
            ),
            ("qkvg_scale_2d", scale_2d),
        ):
            with (
                self.subTest(name),
                self.assertRaisesRegex(RuntimeError, "layout it was sized for"),
            ):
                k3_merge_kda_inproj_fp8(**mods)

    @staticmethod
    def _restored(config=_FP8_TAIL) -> dict:
        # A merged fresh load, restored as ROCm Quark's processed modules.
        mods = _kda_inproj_linears(**config)
        k3_merge_kda_inproj_fp8(**mods)
        return _quark_restore(mods)

    def test_processed_state_keeps_the_restored_tail(self):
        """A restored merged state must load as is; re-merging would read the processed weights."""
        mods = self._restored()
        weight = mods["qkvg_proj"].weight
        before = weight.view(torch.uint8).clone()

        sizes, _ = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [1536, 512, 32, 16, 16])
        self.assertIs(mods["qkvg_proj"].weight, weight)
        self.assertTrue(torch.equal(weight.view(torch.uint8), before))

    def test_processed_tail_with_stale_b_scales_raises(self):
        """A restored tail whose b scales differ from b_proj's serves a wrong beta."""
        mods = self._restored()
        mods["qkvg_proj"].weight_scale.view(-1)[2080:2096] *= 2

        with self.assertRaisesRegex(RuntimeError, "same"):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_tail_with_stale_f_a_bytes_raises(self):
        """Tail f_a bytes that differ from f_a_proj's serve a wrong forget gate,
        even when every scale matches."""
        mods = self._restored()
        mods["qkvg_proj"].weight.view(torch.uint8)[:, 2048:2080].bitwise_xor_(1)

        with self.assertRaisesRegex(RuntimeError, "same"):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_narrow_b_proj_dequantized_to_bf16(self):
        """The same holds when ROCm Quark served the narrow b_proj dequantized to BF16."""
        mods = self._restored(_BF16_B)
        self.assertIsNone(mods["b_proj"].weight_scale)

        sizes, _ = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [192, 64, 32, 2, 30])

    def test_processed_one_head_b_proj_restores(self):
        """A one-head b_proj restores as a [hidden, 1] BF16 view and must still be recognized."""
        mods = self._restored(dict(head_dim=32, heads=1))
        self.assertEqual(mods["b_proj"].weight.shape, (_HIDDEN, 1))

        sizes, _ = k3_merge_kda_inproj_fp8(**mods)

        self.assertEqual(sizes, [96, 32, 32, 1, 31])

    def test_stale_tail_next_to_a_bf16_b_proj_raises(self):
        """With no b scale to compare, stale tail b rows must still be caught,
        by matching their dequantized values against the BF16 b_proj."""
        mods = self._restored(_BF16_B)
        mods["qkvg_proj"].weight.view(torch.uint8)[:, 288:290].bitwise_xor_(1)

        with self.assertRaisesRegex(RuntimeError, "same"):
            k3_merge_kda_inproj_fp8(**mods)

    def test_mixed_processed_and_checkpoint_layouts_raise(self):
        mods = _quark_restore(_kda_inproj_linears(), names=("qkvg_proj",))
        with self.assertRaisesRegex(RuntimeError, _PROCESSED_LAYOUT_ERROR):
            k3_merge_kda_inproj_fp8(**mods)

    def test_processed_restore_rejects_layouts_it_was_not_sized_for(self):
        """Only the widths and layouts ROCm Quark leaves for this layer may be restored."""

        def other_width(mods):
            mods["tail_rows"] += 64

        def other_hidden_size(mods):
            mods["hidden_size"] *= 2

        def wide_input_width(mods):
            rows = mods["qkvg_proj"].weight.shape[1]
            wide = {"qkvg_proj": _quark_fp8_linear(rows, in_features=2 * _HIDDEN)}
            mods["qkvg_proj"] = _quark_restore(wide, names=("qkvg_proj",))["qkvg_proj"]

        def f_a_in_another_fp8_format(mods):
            # e4m3fn and e4m3fnuz read the same bytes as different values.
            mods["f_a_proj"].weight = mods["f_a_proj"].weight.view(
                torch.float8_e4m3fnuz
            )

        def f_b_in_another_fp8_format(mods):
            mods["f_b_proj"].weight = mods["f_b_proj"].weight.view(
                torch.float8_e4m3fnuz
            )

        def other_f_b_width(mods):
            mods["f_b_proj"] = _quark_restore(
                {"f_b_proj": _quark_fp8_linear(64, in_features=32)}, names=("f_b_proj",)
            )["f_b_proj"]

        def scale_less_wide(mods):
            _bf16_dequant(mods["qkvg_proj"])

        def static_activation_f_a(mods):
            mods["f_a_proj"].scheme.is_static_input_scheme = True

        def fp8_f_b_without_scales(mods):
            mods["f_b_proj"].weight_scale = None

        def bf16_f_b_quark_keeps_in_fp8(mods):
            _bf16_dequant(mods["f_b_proj"])

        def bf16_with_scales_everywhere(mods):
            for name in _LINEARS:
                scale = mods[name].weight_scale
                _bf16_dequant(mods[name])
                mods[name].weight_scale = scale

        def channel_scales_in_another_shape(mods):
            f_b = mods["f_b_proj"]
            f_b.weight_scale = f_b.weight_scale.reshape(-1, 2)

        def fp8_b_quark_dequantizes(mods):
            # The same checkpoint b as FP8 with its scales; ROCm Quark serves 2 rows in BF16.
            b_proj = _quark_fp8_linear(2, in_features=_HIDDEN)
            b_proj.weight = b_proj.weight.t()
            mods["b_proj"] = b_proj

        def fp8_b_without_scales(mods):
            fp8_b_quark_dequantizes(mods)
            mods["b_proj"].weight_scale = None

        for corrupt, config in (
            (other_width, _FP8_TAIL),
            (other_hidden_size, _FP8_TAIL),
            (wide_input_width, _FP8_TAIL),
            (f_a_in_another_fp8_format, _FP8_TAIL),
            (f_b_in_another_fp8_format, _FP8_TAIL),
            (other_f_b_width, _FP8_TAIL),
            (scale_less_wide, _FP8_TAIL),
            (static_activation_f_a, _FP8_TAIL),
            (fp8_f_b_without_scales, _FP8_TAIL),
            (bf16_f_b_quark_keeps_in_fp8, _FP8_TAIL),
            (bf16_with_scales_everywhere, _FP8_TAIL),
            (channel_scales_in_another_shape, _FP8_TAIL),
            (fp8_b_quark_dequantizes, _BF16_B),
            (fp8_b_without_scales, _BF16_B),
        ):
            mods = self._restored(config)
            corrupt(mods)
            with (
                self.subTest(corrupt.__name__),
                self.assertRaisesRegex(RuntimeError, _PROCESSED_LAYOUT_ERROR),
            ):
                k3_merge_kda_inproj_fp8(**mods)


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
                tail_rows=mods["tail_rows"],
                head_tp_size=1,
                hidden_size=mods["hidden_size"],
                head_dim=mods["head_dim"],
                local_num_heads=mods["local_num_heads"],
            ),
            _bfa_f_b_w=None,
            _derived_weight_cache_error=None,
            o_norm=SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16)),
        )
        return attn

    def test_merged_layer_rejects_online_weight_updates(self):
        """A reload would not reach the f_a/b rows in fused_qkvg_proj or the cached f_b,
        so the updater must refuse before writing."""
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

    def test_fp16_activations_run_f_b_on_its_projection(self):
        """The cached f_b is BF16 and the BF16-only tiny GEMM rejects FP16 f_a,
        so --dtype float16 must leave no cache and run f_b_proj on the f_a columns."""
        attn = self._kda_attention()
        attn.o_norm.weight = torch.ones(8, dtype=torch.float16)

        KimiK3DeltaAttention._merge_bfa_weights(attn)
        self.assertIsNone(attn._bfa_f_b_w)
        self.assertIsNone(attn._kda_inproj_fp8_hip.f_b_weight)
        fused = torch.randn(4, 128, dtype=torch.float16)
        gate = object()
        received = []
        attn.__dict__.update(
            fused_qkvg_proj=lambda x: (fused, None),
            f_b_proj=lambda f_a: (received.append(f_a) or gate, None),
        )
        _, _, forget_gate, _ = KimiK3DeltaAttention.forward_qkvbfg_fused(
            attn, torch.randn(4, _HIDDEN, dtype=torch.float16)
        )
        self.assertIs(forget_gate, gate)
        torch.testing.assert_close(received[0], fused[:, 96:104], rtol=0, atol=0)

        bf16 = self._kda_attention()
        KimiK3DeltaAttention._merge_bfa_weights(bf16)
        self.assertEqual(bf16._bfa_f_b_w.dtype, torch.bfloat16)

    def test_reserved_tail_missing_after_load_raises(self):
        """A layer built with the tail has no forward split without those rows,
        so a fresh load or a processed restore without them must fail with the hint."""
        for processed in (False, True):
            mods = _kda_inproj_linears(tail=0)
            if processed:
                _quark_restore(mods)
            attn = self._kda_attention(mods)

            with (
                self.subTest(processed=processed),
                self.assertRaisesRegex(RuntimeError, "same"),
            ):
                KimiK3DeltaAttention._merge_bfa_weights(attn)

    def test_restore_after_rocm_narrow_dequant(self):
        """On ROCm, Quark serves N % 16 != 0 partitions (f_a, b, f_b here) as BF16;
        the restore must still check the tail and cache the f_b of a fresh load."""
        mods = _kda_inproj_linears()
        fresh = self._kda_attention(mods)
        KimiK3DeltaAttention._merge_bfa_weights(fresh)
        _quark_restore(mods)
        self.assertIsNone(mods["f_b_proj"].weight_scale)
        restored = self._kda_attention(mods)

        KimiK3DeltaAttention._merge_bfa_weights(restored)

        self.assertEqual(restored._kda_inproj_fp8_hip.sizes, [72, 24, 8, 3, 21])
        self.assertTrue(torch.equal(restored._bfa_f_b_w, fresh._bfa_f_b_w))

    def test_restored_state_caches_the_f_b_of_a_fresh_load(self):
        """A restore must cache the BF16 f_b a fresh load caches, not run f_b_proj's FP8 GEMM,
        whether processing preshuffled the weights or moved them to e4m3fnuz (2x scales)."""
        for fnuz in (False, True):
            for preshuffle in (False, True):
                # f_b is [64, 32]: N % 64 == 0 and K % 32 == 0 preshuffle it, as K3's [1536, 128].
                mods = _kda_inproj_linears(**_BF16_B)
                fresh = self._kda_attention(mods)
                KimiK3DeltaAttention._merge_bfa_weights(fresh)
                with (
                    self.subTest(fnuz=fnuz, preshuffle=preshuffle),
                    _quark_processing(fnuz=fnuz, preshuffle=preshuffle, hip=True),
                ):
                    for name in _LINEARS:
                        mods[name].scheme.process_weights_after_loading(mods[name])
                    restored = self._kda_attention(mods)

                    KimiK3DeltaAttention._merge_bfa_weights(restored)

                    self.assertEqual(
                        restored._kda_inproj_fp8_hip.sizes, [192, 64, 32, 2, 30]
                    )
                    self.assertTrue(torch.equal(restored._bfa_f_b_w, fresh._bfa_f_b_w))

    def test_rerun_keeps_the_merge(self):
        """A second post_load_weights must keep the FP8 merge,
        not run the BF16 merge over weights that left the checkpoint layout."""
        mods = _kda_inproj_linears()
        attn = self._kda_attention(mods)
        KimiK3DeltaAttention._merge_bfa_weights(attn)
        sizes, f_b = attn._kda_inproj_fp8_hip.sizes, attn._bfa_f_b_w
        _quark_restore(mods, names=("qkvg_proj",))

        KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertIs(attn._kda_inproj_fp8_hip.sizes, sizes)
        self.assertIs(attn._bfa_f_b_w, f_b)


class TestKdaAttentionInprojFp8HeadTp(CustomTestCase):
    """KimiK3DeltaAttention built and loaded at head TP 4, as rank 1."""

    def setUp(self):
        _pin_kda_inproj_fusion_on(self)
        reset_context()
        self.addCleanup(reset_context)
        server = ServerArgs(model_path="dummy", device="cpu", tp_size=4)
        publish(server, role="test", ranks=SpawnRanks(world_rank=1))
        initialize_dp_attention_flags(server)

    def test_loaded_shards_fill_the_reserved_tail(self):
        """Each rank's fused_qkvg_proj must reserve the per-rank tail its merge fills,
        after the q, k, v, g shards its loader writes; f_b is cached from its own shard."""
        config = SimpleNamespace(
            hidden_size=_HIDDEN,
            rms_norm_eps=1e-6,
            dtype=torch.bfloat16,
            linear_attn_config={
                "head_dim": _HEAD_DIM,
                "num_heads": 4 * _HEADS,
                "short_conv_kernel_size": 3,
                "use_full_rank_gate": True,
            },
        )
        # The loader sets the model dtype as default, so o_norm and the f_b cache are BF16.
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.bfloat16)
        # kimi_k3 imports the helper only on ROCm.
        with (
            mock.patch.object(kimi_k3, "_is_hip", True),
            mock.patch.object(
                kimi_k3, "KimiK3KdaInprojFp8Hip", KimiK3KdaInprojFp8Hip, create=True
            ),
        ):
            attn = KimiK3DeltaAttention(
                0, _HIDDEN, config, quant_config=_QuarkFp8Config(), prefix="kda"
            )
            # Global checkpoint tensors: [q, k, v, g] 96 rows each, f_a 8, b 12, f_b 96.
            shapes = {
                "fused_qkvg_proj": [(96, _HIDDEN)] * 4,
                "f_a_proj": [(_HEAD_DIM, _HIDDEN)],
                "b_proj": [(4 * _HEADS, _HIDDEN)],
                "f_b_proj": [(96, _HEAD_DIM)],
            }
            want = []
            for name, tensors in shapes.items():
                linear = getattr(attn, name)
                for shard_id, (rows, cols) in enumerate(tensors):
                    weight, scale, _ = _per_channel_fp8(rows, cols, seed=len(want))
                    scale = scale.squeeze(1)
                    shard = () if name != "fused_qkvg_proj" else (shard_id,)
                    linear.weight.weight_loader(linear.weight, weight, *shard)
                    linear.weight_scale.weight_loader(
                        linear.weight_scale, scale, *shard
                    )
                    if name != "f_a_proj":
                        weight, scale = weight.chunk(4)[1], scale.chunk(4)[1]
                    want.append(weight.float() * scale.view(-1, 1))

            KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertEqual(attn._kda_inproj_fp8_hip.sizes, [72, 24, 8, 3, 21])
        merged = _dequant(attn.fused_qkvg_proj)
        torch.testing.assert_close(merged[:107], torch.cat(want[:6]), rtol=0, atol=0)
        self.assertEqual(merged[107:].abs().max().item(), 0.0)
        # Rank 1's f_b shard, the 24 rows its forget gate needs.
        self.assertTrue(torch.equal(attn._bfa_f_b_w, want[6].to(torch.bfloat16)))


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
