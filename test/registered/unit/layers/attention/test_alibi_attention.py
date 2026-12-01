"""CPU unit tests for ALiBi attention support, backend selection, and fail-fast checks.

Regression suite for sgl-project/sglang#54290: Baichuan2-13B-Base silently dropped
ALiBi slopes on CUDA because ``BaiChuanAttention`` only passed ``slopes`` when
``_is_npu`` was True, default CUDA backend selection chose ALiBi-unaware backends,
and ``TorchNativeAttnBackend`` / ``TritonAttnBackend`` did not apply ``slopes``.
"""

import importlib.util
import math
import sys
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.model_override_base import (
    ResolvedView,
    get_default_attn_backend,
)
from sglang.srt.arg_groups.overrides import _deterministic_attention_backend
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.baichuan import BaiChuanAttention, _get_alibi_slopes

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _reference_alibi_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slopes: torch.Tensor,
    *,
    scaling: float,
    causal: bool = True,
    query_offset: int = 0,
    sliding_window_size: int = -1,
) -> torch.Tensor:
    """Explicit float32 reference matching HuggingFace Baichuan2-13B ALiBi attention.

    Args:
        q: [q_len, num_heads, head_dim]
        k: [kv_len, num_kv_heads, head_dim]
        v: [kv_len, num_kv_heads, head_dim]
        slopes: [num_heads]
    """
    q_len, num_heads, _ = q.shape
    kv_len, num_kv_heads, _ = k.shape
    if num_heads != num_kv_heads:
        repeat = num_heads // num_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    qf = q.permute(1, 0, 2).float()
    kf = k.permute(1, 0, 2).float()
    vf = v.permute(1, 0, 2).float()

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scaling
    q_pos = torch.arange(query_offset, query_offset + q_len).unsqueeze(1)
    k_pos = torch.arange(kv_len).unsqueeze(0)
    bias = -slopes.float().view(-1, 1, 1) * (q_pos - k_pos).abs().float()
    if causal:
        bias = bias.masked_fill(k_pos > q_pos, float("-inf"))
    if sliding_window_size > -1:
        bias = bias.masked_fill(k_pos < q_pos - sliding_window_size, float("-inf"))
    attn = torch.softmax(scores + bias, dim=-1)
    out = torch.matmul(attn, vf).permute(1, 0, 2)
    return out.to(q.dtype)


class _DummyKVLayerView:
    def __init__(self, k_buf: torch.Tensor, v_buf: torch.Tensor):
        self._k = k_buf
        self._v = v_buf

    def store(self, layer, write_loc, k, v):
        loc = write_loc.loc
        self._k[loc] = k
        self._v[loc] = v

    def key(self):
        return self._k

    def value(self):
        return self._v


class _DummyKVRouter:
    def __init__(self, k_buf: torch.Tensor, v_buf: torch.Tensor):
        self._view = _DummyKVLayerView(k_buf, v_buf)

    def routes_to(self, _kind) -> bool:
        return False

    def layer(self, _layer_id: int) -> _DummyKVLayerView:
        return self._view

    def read(self, _layer_id: int) -> _DummyKVLayerView:
        return self._view


def _make_torch_native_backend(
    max_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    req_to_token: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[TorchNativeAttnBackend, torch.Tensor, torch.Tensor]:
    k_buf = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype)
    v_buf = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype)
    token_to_kv_pool = SimpleNamespace(layer_router=_DummyKVRouter(k_buf, v_buf))
    runner = SimpleNamespace(
        device="cpu",
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool=token_to_kv_pool,
        runner_ids=None,
    )
    return TorchNativeAttnBackend(runner), k_buf, v_buf


def _make_layer(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    sliding_window_size: int = -1,
) -> SimpleNamespace:
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_heads,
        tp_k_head_num=num_kv_heads,
        tp_v_head_num=num_kv_heads,
        qk_head_dim=head_dim,
        v_head_dim=head_dim,
        scaling=head_dim**-0.5,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=sliding_window_size,
    )


class _NoAlibiBackend(AttentionBackend):
    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        return q

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        return q


class _AlibiCapableBackend(AttentionBackend):
    supports_alibi: bool = True

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, slopes=None
    ):
        return q

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, slopes=None
    ):
        return q


class TestTorchNativeAlibi(CustomTestCase):
    def test_extend_ragged_prefix_and_fresh_matches_reference(self):
        """TorchNativeAttnBackend.forward_extend applies ALiBi for both fresh and prefix-cached requests."""
        torch.manual_seed(0)
        num_heads = 10  # Non-power-of-2, mirroring Baichuan2-13B's 40 heads
        head_dim = 16
        slopes = _get_alibi_slopes(num_heads)

        for dtype, atol, rtol in (
            (torch.float32, 1e-5, 1e-5),
            (torch.bfloat16, 2e-2, 2e-2),
        ):
            with self.subTest(dtype=dtype):
                # Seq 0: fresh prefill (prefix=0, extend=6, total=6)
                # Seq 1: chunked/prefix-cached extend (prefix=5, extend=4, total=9)
                req_to_token = torch.full((2, 16), -1, dtype=torch.int64)
                seq0_slots = torch.tensor([2, 5, 7, 1, 9, 12], dtype=torch.int64)
                seq1_slots = torch.tensor(
                    [15, 14, 13, 11, 10, 3, 4, 6, 8], dtype=torch.int64
                )
                req_to_token[0, :6] = seq0_slots
                req_to_token[1, :9] = seq1_slots

                backend, k_buf, v_buf = _make_torch_native_backend(
                    max_tokens=20,
                    num_kv_heads=num_heads,
                    head_dim=head_dim,
                    req_to_token=req_to_token,
                    dtype=dtype,
                )
                # Pre-populate seq 1's 5 cached prefix tokens
                k1_prefix = torch.randn(5, num_heads, head_dim, dtype=dtype)
                v1_prefix = torch.randn(5, num_heads, head_dim, dtype=dtype)
                k_buf[seq1_slots[:5]] = k1_prefix
                v_buf[seq1_slots[:5]] = v1_prefix

                q0 = torch.randn(6, num_heads, head_dim, dtype=dtype)
                k0 = torch.randn(6, num_heads, head_dim, dtype=dtype)
                v0 = torch.randn(6, num_heads, head_dim, dtype=dtype)
                q1_ext = torch.randn(4, num_heads, head_dim, dtype=dtype)
                k1_ext = torch.randn(4, num_heads, head_dim, dtype=dtype)
                v1_ext = torch.randn(4, num_heads, head_dim, dtype=dtype)

                q = torch.cat([q0, q1_ext], dim=0).reshape(-1, num_heads * head_dim)
                k = torch.cat([k0, k1_ext], dim=0)
                v = torch.cat([v0, v1_ext], dim=0)
                out_cache_loc = torch.cat([seq0_slots, seq1_slots[5:]], dim=0)

                fb = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    out_cache_loc=out_cache_loc,
                    encoder_out_cache_loc=None,
                    req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
                    seq_lens=torch.tensor([6, 9], dtype=torch.int64),
                    extend_prefix_lens=torch.tensor([0, 5], dtype=torch.int64),
                    extend_seq_lens=torch.tensor([6, 4], dtype=torch.int64),
                    encoder_lens=None,
                )
                layer = _make_layer(num_heads, num_heads, head_dim)

                out_alibi = backend.forward(q, k, v, layer, fb, slopes=slopes).view(
                    10, num_heads, head_dim
                )
                out_no_alibi = backend.forward(
                    q, k, v, layer, fb, save_kv_cache=False
                ).view(10, num_heads, head_dim)

                ref0 = _reference_alibi_attention(
                    q0, k0, v0, slopes, scaling=layer.scaling, causal=True
                )
                ref1 = _reference_alibi_attention(
                    q1_ext,
                    torch.cat([k1_prefix, k1_ext], dim=0),
                    torch.cat([v1_prefix, v1_ext], dim=0),
                    slopes,
                    scaling=layer.scaling,
                    causal=True,
                    query_offset=5,
                )
                ref = torch.cat([ref0, ref1], dim=0)

                torch.testing.assert_close(out_alibi, ref, atol=atol, rtol=rtol)
                # Regression guard: dropping ALiBi must noticeably diverge from ALiBi output.
                max_diff_without_alibi = (
                    (out_alibi.float() - out_no_alibi.float()).abs().max().item()
                )
                self.assertGreater(max_diff_without_alibi, 0.05)

    def test_decode_matches_reference_and_prefill_last_token(self):
        """TorchNativeAttnBackend.forward_decode matches reference and full-prefill last token."""
        torch.manual_seed(42)
        num_heads = 8
        head_dim = 16
        slopes = _get_alibi_slopes(num_heads)
        seq_lens = [1, 5, 11]

        req_to_token = torch.full((3, 16), -1, dtype=torch.int64)
        cursor = 0
        slot_lists = []
        for idx, sl in enumerate(seq_lens):
            slots = torch.arange(cursor, cursor + sl, dtype=torch.int64)
            req_to_token[idx, :sl] = slots
            slot_lists.append(slots)
            cursor += sl

        backend, k_buf, v_buf = _make_torch_native_backend(
            max_tokens=cursor + 4,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            req_to_token=req_to_token,
            dtype=torch.float32,
        )

        qs, ks, vs = [], [], []
        last_slots = []
        for idx, sl in enumerate(seq_lens):
            k_full = torch.randn(sl, num_heads, head_dim)
            v_full = torch.randn(sl, num_heads, head_dim)
            q_last = torch.randn(1, num_heads, head_dim)
            if sl > 1:
                k_buf[slot_lists[idx][:-1]] = k_full[:-1]
                v_buf[slot_lists[idx][:-1]] = v_full[:-1]
            qs.append(q_last)
            ks.append(k_full)
            vs.append(v_full)
            last_slots.append(slot_lists[idx][-1])

        q_dec = torch.cat(qs, dim=0).reshape(len(seq_lens), num_heads * head_dim)
        k_dec = torch.cat([k[-1:] for k in ks], dim=0)
        v_dec = torch.cat([v[-1:] for v in vs], dim=0)
        out_cache_loc = torch.stack(last_slots)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=out_cache_loc,
            encoder_out_cache_loc=None,
            req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
            encoder_lens=None,
        )
        layer = _make_layer(num_heads, num_heads, head_dim)

        out_alibi = backend.forward(q_dec, k_dec, v_dec, layer, fb, slopes=slopes).view(
            len(seq_lens), num_heads, head_dim
        )
        out_no_alibi = backend.forward(
            q_dec, k_dec, v_dec, layer, fb, save_kv_cache=False
        ).view(len(seq_lens), num_heads, head_dim)

        refs = []
        for q_last, k_full, v_full, sl in zip(qs, ks, vs, seq_lens):
            refs.append(
                _reference_alibi_attention(
                    q_last,
                    k_full,
                    v_full,
                    slopes,
                    scaling=layer.scaling,
                    causal=True,
                    query_offset=sl - 1,
                )
            )
        ref = torch.cat(refs, dim=0)

        torch.testing.assert_close(out_alibi, ref, atol=1e-5, rtol=1e-5)
        # Longer sequences (idx 1, 2) must diverge when slopes are omitted.
        self.assertGreater(
            (out_alibi[2] - out_no_alibi[2]).abs().max().item(),
            0.05,
        )

    def test_alibi_combined_with_sliding_window(self):
        """ALiBi mask composes cleanly with sliding_window_size in extend and decode."""
        torch.manual_seed(7)
        num_heads = 4
        head_dim = 8
        slopes = _get_alibi_slopes(num_heads)
        window = 2

        req_to_token = torch.arange(8, dtype=torch.int64).unsqueeze(0)
        backend, _, _ = _make_torch_native_backend(
            max_tokens=8,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            req_to_token=req_to_token,
            dtype=torch.float32,
        )
        q = torch.randn(6, num_heads, head_dim)
        k = torch.randn(6, num_heads, head_dim)
        v = torch.randn(6, num_heads, head_dim)
        layer = _make_layer(num_heads, num_heads, head_dim, sliding_window_size=window)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.arange(6, dtype=torch.int64),
            encoder_out_cache_loc=None,
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            seq_lens=torch.tensor([6], dtype=torch.int64),
            extend_prefix_lens=torch.tensor([0], dtype=torch.int64),
            extend_seq_lens=torch.tensor([6], dtype=torch.int64),
            encoder_lens=None,
        )
        out = backend.forward(q.reshape(6, -1), k, v, layer, fb, slopes=slopes).view(
            6, num_heads, head_dim
        )
        ref = _reference_alibi_attention(
            q,
            k,
            v,
            slopes,
            scaling=layer.scaling,
            causal=True,
            sliding_window_size=window,
        )
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


class TestAlibiBackendValidationAndSelection(CustomTestCase):
    def test_unsupported_backend_raises_not_implemented_on_forward(self):
        """Calling forward() with ALiBi slopes on an ALiBi-unaware backend fails fast."""
        backend = _NoAlibiBackend()
        layer = _make_layer(4, 4, 8)
        q = torch.zeros(2, 32)
        slopes = _get_alibi_slopes(4)

        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.IDLE):
            with self.subTest(mode=mode):
                fb = SimpleNamespace(forward_mode=mode)
                with self.assertRaisesRegex(NotImplementedError, "ALiBi"):
                    backend.forward(q, q, q, layer, fb, slopes=slopes)

    def test_require_alibi_support_validates_leaf_hybrid_and_tbo_backends(self):
        """Startup validation rejects ALiBi models paired with unsupported backends."""
        from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
            _require_alibi_support,
        )

        alibi_runner = SimpleNamespace(model_config=SimpleNamespace(use_alibi=True))
        rope_runner = SimpleNamespace(model_config=SimpleNamespace(use_alibi=False))

        unsupported = _NoAlibiBackend()
        supported = _AlibiCapableBackend()

        # Unsupported leaf backend fails for ALiBi model, passes for RoPE model.
        with self.assertRaisesRegex(NotImplementedError, "ALiBi"):
            _require_alibi_support(alibi_runner, unsupported)
        _require_alibi_support(rope_runner, unsupported)

        # Supported leaf backend passes.
        _require_alibi_support(alibi_runner, supported)

        # Hybrid backend requires BOTH prefill and decode children to support ALiBi.
        hybrid_partial = object.__new__(HybridAttnBackend)
        hybrid_partial.prefill_backend = supported
        hybrid_partial.decode_backend = unsupported
        with self.assertRaisesRegex(NotImplementedError, "ALiBi"):
            _require_alibi_support(alibi_runner, hybrid_partial)

        hybrid_both = object.__new__(HybridAttnBackend)
        hybrid_both.prefill_backend = supported
        hybrid_both.decode_backend = supported
        _require_alibi_support(alibi_runner, hybrid_both)

        # TBO wrapper delegates supports_alibi to its primary backend.
        tbo_bad = object.__new__(TboAttnBackend)
        tbo_bad.primary = unsupported
        with self.assertRaisesRegex(NotImplementedError, "ALiBi"):
            _require_alibi_support(alibi_runner, tbo_bad)

        tbo_good = object.__new__(TboAttnBackend)
        tbo_good.primary = supported
        _require_alibi_support(alibi_runner, tbo_good)

    def test_default_attn_backend_picks_triton_for_alibi_on_cuda_and_hip(self):
        """Default MHA backend selection routes ALiBi models to triton across CUDA SM tiers."""
        server_args = SimpleNamespace(
            speculative_algorithm=None,
            speculative_eagle_topk=None,
            page_size=1,
            _resolved_overrides=[],
        )
        alibi_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["BaichuanForCausalLM"]),
            use_alibi=True,
            has_attention_sinks=False,
            has_asymmetric_kv=False,
            head_dim=128,
            v_head_dim=128,
            swa_head_dim=128,
            swa_v_head_dim=128,
        )
        rope_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["BaichuanForCausalLM"]),
            use_alibi=False,
            has_attention_sinks=False,
            has_asymmetric_kv=False,
            head_dim=128,
            v_head_dim=128,
            swa_head_dim=128,
            swa_v_head_dim=128,
        )

        platform_cases = [
            (
                "ampere_flashinfer",
                dict(
                    is_mlu=False,
                    is_npu=False,
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=True,
                ),
                "triton",
                "flashinfer",
            ),
            (
                "hopper_fa3",
                dict(
                    is_mlu=False,
                    is_npu=False,
                    is_sail=False,
                    is_hopper_with_cuda_12_3=True,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=True,
                ),
                "triton",
                "fa3",
            ),
            (
                "blackwell_sm100",
                dict(
                    is_mlu=False,
                    is_npu=False,
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=True,
                    is_hip=False,
                    has_flashinfer=True,
                ),
                "triton",
                "trtllm_mha",
            ),
            (
                "rocm_hip",
                dict(
                    is_mlu=False,
                    is_npu=False,
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=True,
                    has_flashinfer=False,
                ),
                "triton",
                "aiter",
            ),
            (
                "ascend_npu",
                dict(
                    is_mlu=False,
                    is_npu=True,
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=False,
                ),
                "ascend",
                "triton",
            ),
        ]

        fake_platform_obj = SimpleNamespace(is_out_of_tree=lambda: False)
        for name, flags, expected_alibi, expected_rope in platform_cases:
            with (
                self.subTest(platform=name),
                patch(
                    "sglang.srt.arg_groups.model_override_base.current_platform",
                    fake_platform_obj,
                ),
                patch(
                    "sglang.srt.arg_groups.model_override_base.get_platform",
                    return_value=SimpleNamespace(**flags),
                ),
                patch(
                    "sglang.srt.arg_groups.model_override_base.is_mps",
                    return_value=False,
                ),
            ):
                self.assertEqual(
                    get_default_attn_backend(server_args, False, alibi_cfg),
                    expected_alibi,
                )
                self.assertEqual(
                    get_default_attn_backend(server_args, False, rope_cfg),
                    expected_rope,
                )

    def test_deterministic_backend_picks_triton_for_alibi(self):
        """Deterministic inference default chooses triton for ALiBi models on CUDA."""
        view = ResolvedView(
            SimpleNamespace(
                enable_deterministic_inference=True,
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
        )
        cuda_platform = SimpleNamespace(
            is_xpu=False,
            is_npu=False,
            is_hip=False,
            is_sm100=False,
            is_sm120=False,
        )
        with (
            patch(
                "sglang.srt.arg_groups.overrides.get_platform",
                return_value=cuda_platform,
            ),
            patch(
                "sglang.srt.arg_groups.overrides.model_config_of",
                return_value=SimpleNamespace(use_alibi=True),
            ),
        ):
            self.assertEqual(
                _deterministic_attention_backend(view),
                {"attention_backend": "triton"},
            )


class TestBaichuanAttentionAlibiWiring(CustomTestCase):
    def test_baichuan_attention_passes_fp32_slopes_regardless_of_device_and_slices_tp(
        self,
    ):
        """BaiChuanAttention always wires fp32 TP-sliced slopes into attn_kwargs for ALiBi."""
        total_heads = 40
        hidden_size = 5120
        expected_all = _get_alibi_slopes(total_heads)

        class _FakeLinear(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(1, dtype=torch.bfloat16))

        for tp_rank in (0, 1):
            with (
                self.subTest(tp_rank=tp_rank),
                patch(
                    "sglang.srt.models.baichuan.get_parallel",
                    return_value=SimpleNamespace(tp_size=2, tp_rank=tp_rank),
                ),
                patch("sglang.srt.models.baichuan.QKVParallelLinear", _FakeLinear),
                patch("sglang.srt.models.baichuan.RowParallelLinear", _FakeLinear),
                patch("sglang.srt.models.baichuan.RadixAttention", _FakeLinear),
            ):
                attn = BaiChuanAttention(
                    hidden_size=hidden_size,
                    num_heads=total_heads,
                    position_embedding="ALIBI",
                )
                self.assertIn("slopes", attn.attn_kwargs)
                slopes = attn.attn_kwargs["slopes"]
                self.assertIs(slopes, attn.alibi_slopes)
                self.assertEqual(slopes.dtype, torch.float32)
                self.assertTrue(slopes.is_contiguous())
                self.assertEqual(slopes.device, torch.device("cpu"))
                start = tp_rank * 20
                torch.testing.assert_close(
                    slopes, expected_all[start : start + 20], atol=0.0, rtol=0.0
                )

    def test_baichuan_rope_variant_does_not_pass_slopes(self):
        """Baichuan2-7B (RoPE) leaves attn_kwargs empty and does not attach slopes."""

        class _FakeLinear(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty(1))

        with (
            patch(
                "sglang.srt.models.baichuan.get_parallel",
                return_value=SimpleNamespace(tp_size=1, tp_rank=0),
            ),
            patch("sglang.srt.models.baichuan.QKVParallelLinear", _FakeLinear),
            patch("sglang.srt.models.baichuan.RowParallelLinear", _FakeLinear),
            patch("sglang.srt.models.baichuan.RadixAttention", _FakeLinear),
            patch(
                "sglang.srt.models.baichuan.get_rope", return_value=SimpleNamespace()
            ),
        ):
            attn = BaiChuanAttention(
                hidden_size=4096,
                num_heads=32,
                position_embedding="ROPE",
            )
            self.assertEqual(attn.attn_kwargs, {})
            self.assertFalse(hasattr(attn, "alibi_slopes"))


class TestTritonAlibiScoreModHelper(CustomTestCase):
    def test_alibi_slopes_score_mod_packs_aux_tensor_and_rejects_conflicts(self):
        """alibi_slopes_score_mod produces a 3D contiguous fp32 aux tensor for unpack_aux_tensors."""
        if importlib.util.find_spec("triton") is None:
            triton_stub = types.ModuleType("triton")
            triton_stub.jit = lambda fn=None, **kw: (
                fn if fn is not None else (lambda f: f)
            )
            triton_stub.autotune = lambda *a, **kw: lambda fn: fn
            triton_stub.Config = lambda *a, **kw: None
            triton_stub.cdiv = lambda a, b: (a + b - 1) // b
            triton_stub.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
            triton_lang_stub = types.ModuleType("triton.language")
            triton_lang_stub.__getattr__ = lambda _name: object
            triton_stub.language = triton_lang_stub
            ctx = patch.dict(
                sys.modules,
                {"triton": triton_stub, "triton.language": triton_lang_stub},
                clear=False,
            )
        else:
            ctx = nullcontext()

        with ctx:
            from sglang.kernels.ops.attention.score_mod import (
                alibi_score_mod,
                unpack_aux_tensors,
            )
            from sglang.srt.layers.attention.triton_backend import (
                TritonAttnBackend,
                alibi_slopes_score_mod,
            )

            self.assertTrue(TritonAttnBackend.supports_alibi)

            # slopes=None is a pass-through.
            self.assertEqual(
                alibi_slopes_score_mod(None, "existing_mod", ["aux"]),
                ("existing_mod", ["aux"]),
            )

            # bf16 slopes are promoted to fp32 and reshaped to (1, 1, H).
            slopes_bf16 = _get_alibi_slopes(40).to(torch.bfloat16)
            mod, aux_list = alibi_slopes_score_mod(slopes_bf16, None, None)
            self.assertIs(mod, alibi_score_mod)
            self.assertEqual(len(aux_list), 1)
            aux0, stride_t, stride_h, aux_len = unpack_aux_tensors(mod, aux_list)
            self.assertEqual(aux0.dtype, torch.float32)
            self.assertEqual(tuple(aux0.shape), (1, 1, 40))
            self.assertEqual(aux0.stride(2), 1)
            self.assertEqual(aux_len, 40)
            self.assertEqual(stride_t, 40)
            self.assertEqual(stride_h, 40)
            self.assertTrue(math.isclose(aux0[0, 0, 0].item(), slopes_bf16[0].item()))

            # Combining slopes with an existing score_mod must fail explicitly.
            with self.assertRaises(ValueError):
                alibi_slopes_score_mod(slopes_bf16, "other_mod", None)


if __name__ == "__main__":
    unittest.main()
