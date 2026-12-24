"""Unit tests for M-RoPE handling across FP8 MLA/DSA backends and 3-D MLA layouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.ops.attention.utils import mla_quantize_for_fp8_no_rope
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.hy_v4_flash import HYV4FlashDFlyConfig
from sglang.srt.layers.attention import cutedsl_mla_backend
from sglang.srt.layers.attention.cutedsl_mla_backend import CuteDslMLAPrefillBackend
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import mrope as mrope_mod
from sglang.srt.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    YaRNScalingMRotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.models import hunyuan_v4_flash, hunyuan_v4_flash_dfly
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.hunyuan_v4_flash import (
    HYV4FlashForConditionalGeneration,
    _FlashMRotaryEmbedding,
    _MRopePositionStore,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
_ARGS = (64, 64, 128, 10000, True)


class _StubMLA(DeepseekMLAForwardMixin):
    def __init__(self, rotary_emb, current_attention_backend: str):
        self.rotary_emb = rotary_emb
        self.current_attention_backend = current_attention_backend


def _fb(*, decode: bool = True, verify: bool = False):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode_or_idle=lambda: decode, is_target_verify=lambda: verify
        ),
        out_cache_loc=torch.arange(2, dtype=torch.int64),
        out_cache_loc_is_physical=True,
    )


class TestMLAFusedRopeMRoPE(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Force native TORCH dispatch so tests run on both GPU-less CPU CI and
        # CUDA dev hosts without invoking GPU kernels on CPU tensors.
        prev_backend = get_fused_op_backend()
        set_fused_op_backend(KernelBackend.TORCH)
        self.addCleanup(set_fused_op_backend, prev_backend)
        for target, attr, value in (
            (rope_base, "_is_cpu", True),
            (rope_base, "publish_role", lambda: None),
            (rope_base, "_is_cpu_amx_available", False),
            (mrope_mod, "_is_cpu_amx_available", False),
        ):
            patcher = patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _assert_fused(self, rotary_emb, expected: bool):
        fp8 = torch.float8_e4m3fn
        attn_backend = SimpleNamespace(kv_cache_dtype=fp8, data_type=fp8)
        with patch.object(forward_mla, "get_attn_backend", return_value=attn_backend):
            for dec, pre in (("trtllm", "trtllm"), ("prims_ts", "flashmla_sparse")):
                ctx = SimpleNamespace(
                    kernel=SimpleNamespace(
                        dsa_decode_backend=dec, dsa_prefill_backend=pre
                    )
                )
                with patch.object(forward_mla, "get_exec", return_value=ctx):
                    self.assertIs(
                        _StubMLA(rotary_emb, "dsa")._fuse_rope_for_trtllm_mla(_fb()),
                        expected,
                    )
            for name, fb in (
                ("trtllm_mla", _fb(decode=True)),
                ("cutedsl_mla", _fb(decode=False, verify=True)),
            ):
                self.assertIs(
                    _StubMLA(rotary_emb, name)._fuse_rope_for_trtllm_mla(fb), expected
                )

    def test_fuse_rope_gate_for_mrope_wrappers_and_1d_rope(self):
        plain = RotaryEmbedding(*_ARGS, torch.bfloat16)
        mrope = MRotaryEmbedding(*_ARGS, torch.bfloat16, mrope_section=[8, 12, 12])
        yarn = YaRNScalingMRotaryEmbedding(
            *_ARGS, 2.0, torch.bfloat16, mrope_section=[8, 12, 12]
        )
        bailing = BailingMRotaryEmbedding(
            *_ARGS, torch.bfloat16, mrope_section=[8, 12, 12]
        )
        ds_yarn = DeepseekScalingRotaryEmbedding(
            64, 64, 128, 10000, False, 2.0, torch.bfloat16, device="cpu"
        )
        for rotary_emb, expected in (
            (mrope, False),
            (yarn, False),
            (bailing, False),
            (_FlashMRotaryEmbedding(plain, mrope), False),
            (None, False),
            (plain, True),
            (ds_yarn, True),
        ):
            with self.subTest(rope=type(rotary_emb).__name__, expected=expected):
                self._assert_fused(rotary_emb, expected)

    def test_cutedsl_prepare_prefill_qkv_applies_eager_mrope(self):
        n, h, nope_d, rope_d, v_d, lora_d = 2, 2, 16, 64, 16, 32
        q = torch.randn(n, h, nope_d + rope_d, dtype=torch.bfloat16)
        _, q_pe = q.split([nope_d, rope_d], dim=-1)
        kv_a = torch.randn(n, lora_d, dtype=torch.bfloat16)
        k_pe = torch.randn(n, 1, rope_d, dtype=torch.bfloat16)
        plain = RotaryEmbedding(*_ARGS, torch.bfloat16)
        mrope = MRotaryEmbedding(*_ARGS, torch.bfloat16, mrope_section=[8, 12, 12])
        pos_1d = torch.arange(n, dtype=torch.int64)
        pos_3d = torch.stack([pos_1d, pos_1d + 1, pos_1d + 2], dim=0)
        kv_b_out = (torch.zeros(n, h * (nope_d + v_d), dtype=torch.bfloat16),)

        for label, rotary_emb, positions, expect_fused in (
            ("mrope_3d", mrope, pos_3d, False),
            ("hyv4_flash_1d", _FlashMRotaryEmbedding(plain, mrope), pos_1d, False),
            ("standard_1d", plain, pos_1d, True),
        ):
            captured, stored = {}, []

            def _fused_spy(**kwargs):
                captured.update(kwargs)
                if kwargs["cos_sin_cache"] is None:
                    return CuteDslMLAPrefillBackend._fused_rope_fp8_quantize(**kwargs)
                z = torch.zeros(n, h, nope_d + rope_d, dtype=torch.float8_e4m3fn)
                return z, z

            backend = SimpleNamespace(
                _fused_rope_fp8_quantize=_fused_spy,
                kv_layers=SimpleNamespace(
                    layer=lambda _: SimpleNamespace(
                        store_mla=lambda *a: stored.append(a)
                    )
                ),
            )
            layer = SimpleNamespace(
                kv_b_proj=lambda _: kv_b_out,
                num_local_heads=h,
                qk_nope_head_dim=nope_d,
                qk_rope_head_dim=rope_d,
                v_head_dim=v_d,
                rotary_emb=rotary_emb,
                attn_mha=SimpleNamespace(layer_id=0),
            )
            with (
                patch.object(
                    cutedsl_mla_backend,
                    "fp8_quantize",
                    side_effect=lambda x, **_: x.to(torch.float8_e4m3fn),
                ),
                patch.object(
                    cutedsl_mla_backend, "is_arch_support_pdl", return_value=False
                ),
            ):
                q_fp8, k_fp8, _ = CuteDslMLAPrefillBackend.prepare_prefill_qkv(
                    backend,
                    q=q,
                    q_pe=q_pe.clone(),
                    kv_a=kv_a,
                    k_pe=k_pe.clone(),
                    positions=positions,
                    layer=layer,
                    forward_batch=_fb(decode=False),
                )
            with self.subTest(case=label):
                self.assertEqual(len(stored), 1)
                if expect_fused:
                    self.assertIs(captured["cos_sin_cache"], rotary_emb.cos_sin_cache)
                else:
                    exp_q, exp_k = rotary_emb(positions, q_pe.clone(), k_pe.clone())
                    self.assertIsNone(captured["cos_sin_cache"])
                    torch.testing.assert_close(
                        q_fp8[..., nope_d:].float(),
                        exp_q.to(torch.float8_e4m3fn).float(),
                    )
                    torch.testing.assert_close(
                        k_fp8[:, 0:1, nope_d:].float(),
                        exp_k.to(torch.float8_e4m3fn).float(),
                    )
                    torch.testing.assert_close(
                        stored[0][3].float(), exp_k.to(torch.float8_e4m3fn).float()
                    )

        # Empty batch (seq_len == 0) preserves the no-op contract on M-RoPE layers.
        empty_stored = []
        empty_backend = SimpleNamespace(
            _fused_rope_fp8_quantize=CuteDslMLAPrefillBackend._fused_rope_fp8_quantize,
            kv_layers=SimpleNamespace(
                layer=lambda _: SimpleNamespace(
                    store_mla=lambda *a: empty_stored.append(a)
                )
            ),
        )
        empty_layer = SimpleNamespace(
            kv_b_proj=lambda _: (
                torch.empty(0, h * (nope_d + v_d), dtype=torch.bfloat16),
            ),
            num_local_heads=h,
            qk_nope_head_dim=nope_d,
            qk_rope_head_dim=rope_d,
            v_head_dim=v_d,
            rotary_emb=_FlashMRotaryEmbedding(plain, mrope),
            attn_mha=SimpleNamespace(layer_id=0),
        )
        with (
            patch.object(
                cutedsl_mla_backend,
                "fp8_quantize",
                side_effect=lambda x, **_: x.to(torch.float8_e4m3fn),
            ),
            patch.object(
                cutedsl_mla_backend, "is_arch_support_pdl", return_value=False
            ),
        ):
            q0, k0, v0 = CuteDslMLAPrefillBackend.prepare_prefill_qkv(
                empty_backend,
                q=torch.empty(0, h, nope_d + rope_d, dtype=torch.bfloat16),
                q_pe=torch.empty(0, h, rope_d, dtype=torch.bfloat16),
                kv_a=torch.empty(0, lora_d, dtype=torch.bfloat16),
                k_pe=torch.empty(0, 1, rope_d, dtype=torch.bfloat16),
                positions=torch.empty(0, dtype=torch.int64),
                layer=empty_layer,
                forward_batch=_fb(decode=False),
            )
        self.assertEqual(
            (q0.shape, k0.shape, v0.shape),
            ((0, h, nope_d + rope_d), (0, h, nope_d + rope_d), (0, h, v_d)),
        )
        self.assertEqual(len(empty_stored), 1)

    def test_mrope_forward_triton_handles_3d_strides_and_positions(self):
        mrope = MRotaryEmbedding(*_ARGS, torch.bfloat16, mrope_section=[8, 12, 12])
        n, h, nope_d, rope_d, lora_d = 3, 4, 128, 64, 512
        _, q_pe = torch.randn(n, h, nope_d + rope_d, dtype=torch.bfloat16).split(
            [nope_d, rope_d], dim=-1
        )
        k_pe = torch.randn(n, lora_d + rope_d, dtype=torch.bfloat16)[
            ..., lora_d:
        ].unsqueeze(1)
        q_nonunit = torch.randn(n, rope_d, 2, dtype=torch.bfloat16)[..., 0]
        k_nonunit = torch.randn(n, rope_d, 2, dtype=torch.bfloat16)[..., 0]
        self.assertEqual((q_nonunit.stride(-1), k_nonunit.stride(-1)), (2, 2))
        pos_2d = torch.tensor([[0, 1, 2], [0, 3, 4], [0, 5, 6]], dtype=torch.int64)
        pos_strided = torch.arange(18, dtype=torch.int64).view(3, 6)[:, ::2]
        self.assertEqual(pos_strided.stride(-1), 2)
        pos_1d = torch.tensor([2, 4, 6], dtype=torch.int64)

        for label, q_in, k_in, pos_in, exp_shapes, exp_pos in (
            ("3d_mla", q_pe, k_pe, pos_2d, ((n, h * rope_d), (n, rope_d)), pos_2d),
            (
                "2d_nonunit_stride",
                q_nonunit,
                k_nonunit,
                pos_2d,
                ((n, rope_d), (n, rope_d)),
                pos_2d,
            ),
            (
                "strided_positions",
                q_pe,
                k_pe,
                pos_strided,
                ((n, h * rope_d), (n, rope_d)),
                pos_strided.contiguous(),
            ),
            (
                "1d_positions",
                q_pe,
                k_pe,
                pos_1d,
                ((n, h * rope_d), (n, rope_d)),
                pos_1d.unsqueeze(0).expand(3, -1),
            ),
        ):
            q_orig, k_orig = q_in.clone(), k_in.clone()
            seen = {}

            def _fake_triton(q_arg, k_arg, _cache, pos_arg, *_):
                seen.update(
                    shapes=(q_arg.shape, k_arg.shape),
                    strides=(q_arg.stride(-1), k_arg.stride(-1)),
                    pos_shape=pos_arg.shape,
                    pos_stride=pos_arg.stride(-1),
                    pos_values=pos_arg.clone(),
                )
                q_arg.add_(1.0)
                k_arg.add_(2.0)

            with patch.object(
                mrope_mod, "triton_mrope_fused", side_effect=_fake_triton
            ):
                q_out, k_out = mrope.forward_triton(pos_in, q_in, k_in)

            with self.subTest(case=label):
                self.assertEqual(seen["shapes"], exp_shapes)
                self.assertEqual(seen["strides"], (1, 1))
                self.assertEqual(seen["pos_shape"], (3, n))
                self.assertEqual(seen["pos_stride"], 1)
                torch.testing.assert_close(seen["pos_values"], exp_pos)
                self.assertEqual((q_out.shape, k_out.shape), (q_in.shape, k_in.shape))
                torch.testing.assert_close(q_out, q_orig + 1.0)
                torch.testing.assert_close(k_out, k_orig + 2.0)

        # Empty batch returns early without invoking the kernel; bad axes fail fast.
        with patch.object(
            mrope_mod, "triton_mrope_fused", side_effect=AssertionError("called")
        ):
            q_e = torch.empty(0, h, rope_d, dtype=torch.bfloat16)
            k_e = torch.empty(0, 1, rope_d, dtype=torch.bfloat16)
            q_o, k_o = mrope.forward_triton(torch.empty(0, dtype=torch.int64), q_e, k_e)
            self.assertEqual((q_o.shape, k_o.shape), (q_e.shape, k_e.shape))
        with self.assertRaises(ValueError):
            mrope.forward_triton(torch.zeros(2, n, dtype=torch.int64), q_pe, k_pe)

    def test_mla_quantize_for_fp8_no_rope_in_place_cast(self):
        q_nope = torch.randn(4, 2, 16, dtype=torch.bfloat16)
        q_rope = torch.randn(4, 2, 8, dtype=torch.bfloat16)
        k_nope = torch.randn(4, 1, 16, dtype=torch.bfloat16)
        k_rope = torch.randn(4, 1, 8, dtype=torch.bfloat16)
        q_out, k_nope_out, k_rope_out = mla_quantize_for_fp8_no_rope(
            q_nope, q_rope, k_nope, k_rope, kv_lora_rank=16, qk_rope_head_dim=8
        )
        self.assertEqual(q_out.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(
            q_out[..., :16].float(), q_nope.to(torch.float8_e4m3fn).float()
        )
        torch.testing.assert_close(
            q_out[..., 16:].float(), q_rope.to(torch.float8_e4m3fn).float()
        )
        torch.testing.assert_close(
            k_nope_out.float(), k_nope.to(torch.float8_e4m3fn).float()
        )
        torch.testing.assert_close(
            k_rope_out.float(), k_rope.to(torch.float8_e4m3fn).float()
        )

    def test_hyv4_flash_dfly_forwards_rope_store_and_disables_fused_rope(self):
        store = _MRopePositionStore(section=(8, 12, 12))
        text_cfg = SimpleNamespace(
            vocab_size=32, hidden_size=16, hidden_act="silu", rms_norm_eps=1e-6
        )
        dfly_cfg = HYV4FlashDFlyConfig(
            num_layers=1,
            mask_token_id=0,
            target_kv_layers=(0,),
            target_index_layers=(0,),
            target_index_topk=8,
            draft_index_topk=8,
            block_size=4,
        )
        plain = RotaryEmbedding(*_ARGS, torch.bfloat16)

        class _ModelStub(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.rope_store = store
                self.embed_tokens = torch.nn.Embedding(32, 16)

        class _FlashAttnStub(torch.nn.Module):
            def __init__(self, *args, rope_store=None, **kwargs):
                super().__init__()
                self.rope_store = rope_store
                if rope_store is not None:
                    self.rotary_emb = _FlashMRotaryEmbedding(
                        plain,
                        MRotaryEmbedding(
                            *_ARGS,
                            torch.bfloat16,
                            mrope_section=list(rope_store.section),
                        ),
                    )
                else:
                    self.rotary_emb = plain

        with (
            patch.object(
                hunyuan_v4_flash,
                "get_parallel",
                return_value=SimpleNamespace(pp_group=None, enable_dp_lm_head=False),
            ),
            patch.object(
                hunyuan_v4_flash,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_algorithm="DFLY", speculative_num_draft_tokens=4
                ),
            ),
            patch.object(hunyuan_v4_flash, "HYV4FlashModel", _ModelStub),
            patch.object(
                hunyuan_v4_flash, "ParallelLMHead", lambda *a, **k: torch.nn.Identity()
            ),
            patch.object(
                hunyuan_v4_flash, "LogitsProcessor", lambda *a, **k: torch.nn.Identity()
            ),
            patch.object(hunyuan_v4_flash, "parse_dfly_config", return_value=dfly_cfg),
            patch.object(hunyuan_v4_flash_dfly, "HYV4FlashAttention", _FlashAttnStub),
            patch.object(
                hunyuan_v4_flash_dfly.HYV4FlashDFlyLayer, "_init_norms", lambda *_: None
            ),
            patch.object(
                hunyuan_v4_flash_dfly, "RMSNorm", lambda *a, **k: torch.nn.Identity()
            ),
            patch.object(
                hunyuan_v4_flash_dfly,
                "HYV4FlashDFlyFusion",
                lambda *a, **k: torch.nn.Identity(),
            ),
            patch.object(
                hunyuan_v4_flash_dfly,
                "HYV4FlashDFlyHiddenCorrection",
                lambda *a, **k: torch.nn.Identity(),
            ),
        ):
            model = HYV4FlashForConditionalGeneration(text_cfg)

        draft_attn = model.dfly.layers[0].self_attn
        self.assertIs(draft_attn.rope_store, store)
        self._assert_fused(draft_attn.rotary_emb, False)

        # Verify delta-shifted 1-D verify positions match 3-axis target M-RoPE
        # and differ from unshifted linear positions.
        q_in = torch.randn(2, 2, 64, dtype=torch.bfloat16)
        k_in = torch.randn(2, 1, 64, dtype=torch.bfloat16)
        shifted_1d = torch.tensor([3, 4], dtype=torch.int64)  # linear [5, 6] + delta -2
        unshifted_1d = torch.tensor([5, 6], dtype=torch.int64)
        q_draft, k_draft = draft_attn.rotary_emb(shifted_1d, q_in.clone(), k_in.clone())
        q_target, k_target = draft_attn.rotary_emb.mrope(
            shifted_1d.unsqueeze(0).expand(3, -1), q_in.clone(), k_in.clone()
        )
        q_unshifted, _ = plain(unshifted_1d, q_in.clone(), k_in.clone())
        torch.testing.assert_close(q_draft, q_target)
        torch.testing.assert_close(k_draft, k_target)
        self.assertFalse(torch.allclose(q_draft, q_unshifted))


if __name__ == "__main__":
    unittest.main()
