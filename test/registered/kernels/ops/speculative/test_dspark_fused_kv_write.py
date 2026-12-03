from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
    fused_kv_norm_rope_write,
    supports_fused_kv_write_dtype,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
LAYERS, HEADS, HEAD_DIM, POOL, MAX_POS = 3, 2, 128, 64, 4096
KV = HEADS * HEAD_DIM
EPS = 1e-6


class TestFusedKvNormRopeWrite(CustomTestCase):
    def _run(self, *, rotary_dim, is_neox_style):
        g = torch.Generator(device=DEVICE).manual_seed(rotary_dim)
        bs, width = 3, 7
        rows = bs * width
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=rotary_dim,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=is_neox_style,
        ).to(DEVICE)
        norms = [GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE) for _ in range(LAYERS)]
        for norm in norms:
            norm.weight.data.normal_(0, 0.1, generator=g)
        kv = torch.randn(
            rows, LAYERS * 2 * KV, device=DEVICE, dtype=torch.bfloat16, generator=g
        )
        positions = torch.randint(0, MAX_POS, (rows,), device=DEVICE, generator=g)
        locs = torch.randperm(POOL, device=DEVICE, generator=g)[:rows]
        commit_lens = torch.tensor([width, 3, 0], device=DEVICE, dtype=torch.int32)
        k_bufs = [
            torch.zeros(POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(LAYERS)
        ]
        v_bufs = [torch.zeros_like(k) for k in k_bufs]
        meta = torch.tensor(
            [
                [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
                for k, v in zip(k_bufs, v_bufs)
            ],
            device=DEVICE,
            dtype=torch.int64,
        )
        fused_kv_norm_rope_write(
            kv,
            meta,
            torch.stack([1.0 + n.weight.float() for n in norms]),
            rope.cos_sin_cache,
            positions,
            locs,
            LAYERS,
            KV,
            HEAD_DIM,
            EPS,
            commit_lens=commit_lens,
            locs_row_width=width,
            is_neox_style=is_neox_style,
            rotary_dim=rotary_dim,
        )

        committed = (
            torch.arange(width, device=DEVICE)[None] < commit_lens[:, None]
        ).reshape(-1)
        view = kv.view(rows, LAYERS, 2, HEADS, HEAD_DIM)
        for layer in range(LAYERS):
            k = norms[layer].forward_native(view[:, layer, 0].reshape(-1, HEAD_DIM))
            dummy_q = torch.zeros_like(k.view(rows, KV))
            _, k = rope.forward_native(positions, dummy_q, k.view(rows, KV))
            k = k.view(rows, HEADS, HEAD_DIM)
            got_k, got_v = k_bufs[layer][locs], v_bufs[layer][locs]
            torch.testing.assert_close(
                got_k[committed], k[committed], atol=1.6e-2, rtol=1.6e-2
            )
            self.assertTrue(torch.equal(got_v[committed], view[committed, layer, 1]))
            # rows past a request's commit length leave the pool untouched
            self.assertEqual(got_k[~committed].abs().sum().item(), 0)
            self.assertEqual(got_v[~committed].abs().sum().item(), 0)

    def test_partial_rope_gemma_norm(self):
        self._run(rotary_dim=64, is_neox_style=True)

    def test_full_rope_interleaved(self):
        self._run(rotary_dim=HEAD_DIM, is_neox_style=False)

    def test_fp8_matches_prefix_valid_quantized_store(self):
        from sglang.srt.mem_cache.memory_pool import (
            _set_kv_buffer_prefix_valid_impl_fp8,
        )

        g = torch.Generator(device=DEVICE).manual_seed(1337)
        bs, width = 3, 7
        rows = bs * width
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=True,
        ).to(DEVICE)
        norms = [GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE) for _ in range(LAYERS)]
        for norm in norms:
            norm.weight.data.normal_(0, 0.1, generator=g)
        kv = (
            torch.randn(
                rows, LAYERS * 2 * KV, device=DEVICE, dtype=torch.bfloat16, generator=g
            )
            * 5.0
        )
        positions = torch.randint(0, MAX_POS, (rows,), device=DEVICE, generator=g)
        locs = torch.randperm(POOL, device=DEVICE, generator=g)[:rows]
        commit_lens = torch.tensor([width, 3, 0], device=DEVICE, dtype=torch.int32)
        fp8_dtypes = tuple(
            dtype
            for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            if supports_fused_kv_write_dtype(dtype, DEVICE)
        )
        if not fp8_dtypes:
            self.skipTest("Device does not support Triton FP8 fused KV writes")
        for fp8_dtype in fp8_dtypes:
            fp8_max = float(torch.finfo(fp8_dtype).max)
            kv_case = kv.clone()
            kv_case[0, :HEAD_DIM] = 1000.0
            kv_case[0, KV : KV + HEAD_DIM] = -1000.0
            kv_case[1, :HEAD_DIM] = fp8_max
            kv_case[1, KV : KV + HEAD_DIM] = -fp8_max
            for k_scale_vals, v_scale_vals, scale_is_tensor in (
                ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], False),
                ([0.3, 1.1, 0.7], [0.7, 1.3, 0.3], True),
            ):
                with self.subTest(
                    fp8_dtype=fp8_dtype,
                    scale_is_tensor=scale_is_tensor,
                ):
                    k_bufs = [
                        torch.zeros(
                            POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=fp8_dtype
                        )
                        for _ in range(LAYERS)
                    ]
                    v_bufs = [torch.zeros_like(k) for k in k_bufs]
                    ref_k_bufs = [torch.zeros_like(k) for k in k_bufs]
                    ref_v_bufs = [torch.zeros_like(v) for v in v_bufs]
                    meta = torch.tensor(
                        [
                            [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
                            for k, v in zip(k_bufs, v_bufs)
                        ],
                        device=DEVICE,
                        dtype=torch.int64,
                    )
                    k_scales = torch.tensor(
                        k_scale_vals, dtype=torch.float32, device=DEVICE
                    )
                    v_scales = torch.tensor(
                        v_scale_vals, dtype=torch.float32, device=DEVICE
                    )
                    fused_kv_norm_rope_write(
                        kv_case,
                        meta,
                        torch.stack([1.0 + n.weight.float() for n in norms]),
                        rope.cos_sin_cache,
                        positions,
                        locs,
                        LAYERS,
                        KV,
                        HEAD_DIM,
                        EPS,
                        commit_lens=commit_lens,
                        locs_row_width=width,
                        is_neox_style=True,
                        rotary_dim=HEAD_DIM,
                        kv_cache_dtype=fp8_dtype,
                        k_scales=k_scales,
                        v_scales=v_scales,
                        k_scale_is_tensor=scale_is_tensor,
                        v_scale_is_tensor=scale_is_tensor,
                    )
                    view = kv_case.view(rows, LAYERS, 2, HEADS, HEAD_DIM)
                    loc_2d = locs.view(bs, width)
                    committed = (
                        torch.arange(width, device=DEVICE)[None] < commit_lens[:, None]
                    ).reshape(-1)
                    for layer in range(LAYERS):
                        k = norms[layer].forward_native(
                            view[:, layer, 0].reshape(-1, HEAD_DIM)
                        )
                        dummy_q = torch.zeros_like(k.view(rows, KV))
                        _, k = rope.forward_native(positions, dummy_q, k.view(rows, KV))
                        k = k.view(rows, HEADS, HEAD_DIM)
                        v = view[:, layer, 1]
                        _set_kv_buffer_prefix_valid_impl_fp8(
                            k,
                            v,
                            ref_k_bufs[layer],
                            ref_v_bufs[layer],
                            k_scale_vals[layer],
                            v_scale_vals[layer],
                            loc_2d,
                            commit_lens,
                            row_dim=KV,
                            k_scale_is_tensor=scale_is_tensor,
                            v_scale_is_tensor=scale_is_tensor,
                        )
                        got_k = k_bufs[layer][locs].float()
                        ref_k = ref_k_bufs[layer][locs].float()
                        got_v = v_bufs[layer][locs]
                        ref_v = ref_v_bufs[layer][locs]
                        torch.testing.assert_close(
                            # FP8 E4M3 has 3 mantissa bits (1 ULP = 0.125 relative).
                            got_k[committed],
                            ref_k[committed],
                            atol=0.13,
                            rtol=0.13,
                        )
                        # V is not transformed before quant, so FP8 bytes must match bit-exactly.
                        self.assertTrue(
                            torch.equal(
                                got_v[committed].view(torch.uint8),
                                ref_v[committed].view(torch.uint8),
                            )
                        )
                        self.assertEqual(got_k[~committed].abs().sum().item(), 0)
                        self.assertEqual(
                            got_v[~committed].float().abs().sum().item(), 0
                        )

    def test_layout_handles_non_dflash_attention_and_rejects_mxfp8_pool(self):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.mem_cache.kv.layout.mha import MHAView
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8
        from sglang.srt.models.dflash import DFlashAttention
        from sglang.srt.models.dspark import DSparkDraftMixin

        rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=True,
        ).to(DEVICE)
        norm = GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE)
        # Non-DFlashAttention (e.g. DSparkMiniMaxAttention) has no outer v_scale.
        attn = SimpleNamespace(
            head_dim=HEAD_DIM,
            kv_size=KV,
            rotary_emb=rope,
            k_norm=norm,
            attn=SimpleNamespace(
                layer_id=0,
                k_scale=None,
                v_scale=None,
                k_scale_float=None,
                v_scale_float=None,
            ),
        )
        dummy = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attn)],
            _fused_k_norm_weights=lambda: [1.0 + norm.weight.float()],
        )

        bf16_k = torch.zeros(POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
        bf16_v = torch.zeros_like(bf16_k)
        plain_view = object()
        bf16_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                layer=lambda lid: SimpleNamespace(owner=True, view=plain_view),
                read=lambda lid: SimpleNamespace(
                    key=lambda: bf16_k, value=lambda: bf16_v
                ),
            )
        )
        bf16_bundle = DSparkDraftMixin._fused_kv_write_layout(
            dummy, bf16_pool, project=lambda x: x
        )
        self.assertIsNotNone(bf16_bundle)
        self.assertEqual(bf16_bundle.kv_cache_dtype, torch.bfloat16)

        fp8_k = torch.zeros(
            POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.float8_e4m3fn
        )
        fp8_v = torch.zeros_like(fp8_k)
        mxfp8_view = MHAView.__new__(MHAView)
        mxfp8_view.is_mxfp8 = True
        mxfp8_view.is_quantized_kv_cache = False
        mxfp8_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                layer=lambda lid: SimpleNamespace(owner=True, view=mxfp8_view),
                read=lambda lid: SimpleNamespace(
                    key=lambda: fp8_k, value=lambda: fp8_v
                ),
            )
        )
        self.assertIsNone(
            DSparkDraftMixin._fused_kv_write_layout(
                dummy, mxfp8_pool, project=lambda x: x
            )
        )

        legacy_mxfp8 = MHATokenToKVPoolMXFP8.__new__(MHATokenToKVPoolMXFP8)
        legacy_mxfp8_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                layer=lambda lid: SimpleNamespace(owner=True, view=legacy_mxfp8),
                read=lambda lid: SimpleNamespace(
                    key=lambda: fp8_k, value=lambda: fp8_v
                ),
            )
        )
        self.assertIsNone(
            DSparkDraftMixin._fused_kv_write_layout(
                dummy, legacy_mxfp8_pool, project=lambda x: x
            )
        )

        def _make_dflash_dummy(v_scale):
            dflash_attn = DFlashAttention.__new__(DFlashAttention)
            torch.nn.Module.__init__(dflash_attn)
            dflash_attn.head_dim = HEAD_DIM
            dflash_attn.kv_size = KV
            dflash_attn.q_size = KV
            dflash_attn.v_scale = v_scale
            dflash_attn.rotary_emb = rope
            dflash_attn.k_norm = norm
            dflash_attn.qkv_proj = SimpleNamespace(
                weight=torch.zeros(
                    3 * KV, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16
                ),
                bias=None,
                quant_method=UnquantizedLinearMethod(),
            )
            dflash_attn.attn = SimpleNamespace(
                layer_id=0,
                k_scale=None,
                v_scale=None,
                k_scale_float=None,
                v_scale_float=None,
            )
            return SimpleNamespace(
                layers=[SimpleNamespace(self_attn=dflash_attn)],
                _fused_k_norm_weights=lambda: [1.0 + norm.weight.float()],
                _stacked_ctx_kv_cache=False,
            )

        unscaled_dummy = _make_dflash_dummy(None)
        self.assertIsNotNone(DSparkDraftMixin._stacked_ctx_kv_params(unscaled_dummy))

        v_scaled_dummy = _make_dflash_dummy(2.0)
        self.assertIsNone(
            DSparkDraftMixin._fused_kv_write_layout(
                v_scaled_dummy, bf16_pool, project=lambda x: x
            )
        )
        self.assertIsNone(DSparkDraftMixin._stacked_ctx_kv_params(v_scaled_dummy))


def _radix_attn(*, k_scale=None, v_scale=None, k_scale_float=None, v_scale_float=None):
    return SimpleNamespace(
        layer_id=0,
        k_scale=k_scale,
        v_scale=v_scale,
        k_scale_float=k_scale_float,
        v_scale_float=v_scale_float,
    )


def _pool(*, view, k_buf, v_buf):
    return SimpleNamespace(
        layer_router=SimpleNamespace(
            layer=lambda lid: SimpleNamespace(owner=True, view=view),
            read=lambda lid: SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf),
        )
    )


def _draft(*, attn, norm):
    return SimpleNamespace(
        layers=[SimpleNamespace(self_attn=attn)],
        _fused_k_norm_weights=lambda: [1.0 + norm.weight.float()],
        _stacked_ctx_kv_cache=False,
    )


class TestFusedKvWriteLayout(CustomTestCase):
    def setUp(self):
        self.rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=True,
        ).to(DEVICE)
        self.norm = GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE)
        self.bf16_k = torch.zeros(
            POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16
        )
        self.bf16_v = torch.zeros_like(self.bf16_k)

    def _dflash_draft(self, *, v_scale):
        attn = Mock(spec=DFlashAttention)
        attn.head_dim = HEAD_DIM
        attn.kv_size = KV
        attn.q_size = KV
        attn.v_scale = v_scale
        attn.rotary_emb = self.rope
        attn.k_norm = self.norm
        attn.qkv_proj = SimpleNamespace(
            weight=torch.zeros(3 * KV, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16),
            bias=None,
            quant_method=UnquantizedLinearMethod(),
        )
        attn.attn = _radix_attn()
        return _draft(attn=attn, norm=self.norm)

    def test_v_scaled_dflash_attention_skips_fused_and_stacked_paths(self):
        """Both fast paths store unscaled V, so a pre-scaled V must use kv_proj_only."""
        bf16_pool = _pool(view=object(), k_buf=self.bf16_k, v_buf=self.bf16_v)
        unscaled = self._dflash_draft(v_scale=None)
        self.assertIsNotNone(
            DSparkDraftMixin._fused_kv_write_layout(
                unscaled, bf16_pool, project=lambda x: x
            )
        )
        self.assertIsNotNone(DSparkDraftMixin._stacked_ctx_kv_params(unscaled))

        v_scaled = self._dflash_draft(v_scale=2.0)
        self.assertIsNone(
            DSparkDraftMixin._fused_kv_write_layout(
                v_scaled, bf16_pool, project=lambda x: x
            )
        )
        self.assertIsNone(DSparkDraftMixin._stacked_ctx_kv_params(v_scaled))


if __name__ == "__main__":
    unittest.main()
