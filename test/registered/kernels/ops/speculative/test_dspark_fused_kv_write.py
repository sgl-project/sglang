from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
    fused_kv_norm_rope_write,
    supports_fused_kv_write_dtype,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.models.dspark import DSparkDraftMixin, FusedKvWriteBundle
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
                        got_k = k_bufs[layer][locs]
                        ref_k = ref_k_bufs[layer][locs]
                        got_v = v_bufs[layer][locs]
                        ref_v = ref_v_bufs[layer][locs]
                        got_k, ref_k = (
                            got_k[committed].float(),
                            ref_k[committed].float(),
                        )
                        # Both paths round K to BF16 before quantizing, in a different op
                        # order: allow one BF16 step of the largest K plus one E4M3 step.
                        torch.testing.assert_close(
                            got_k,
                            ref_k,
                            atol=ref_k.abs().max().item() * 2**-8,
                            rtol=2**-3,
                        )
                        # V is not transformed before quant, so FP8 bytes must match bit-exactly.
                        self.assertTrue(
                            torch.equal(
                                got_v[committed].view(torch.uint8),
                                ref_v[committed].view(torch.uint8),
                            )
                        )
                        self.assertEqual(
                            k_bufs[layer][locs][~committed].float().abs().sum().item(),
                            0,
                        )
                        self.assertEqual(
                            got_v[~committed].float().abs().sum().item(), 0
                        )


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

    def _plain_attn(self, radix_attn):
        # DSparkMiniMaxAttention-like: no outer DFlash v_scale attribute.
        return SimpleNamespace(
            head_dim=HEAD_DIM,
            kv_size=KV,
            rotary_emb=self.rope,
            k_norm=self.norm,
            attn=radix_attn,
        )

    def _fp8_bufs(self):
        if not supports_fused_kv_write_dtype(torch.float8_e4m3fn, DEVICE):
            self.skipTest("Triton cannot store float8_e4m3fn on this device")
        k = torch.zeros(POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.float8_e4m3fn)
        return k, torch.zeros_like(k)

    def _layout(self, draft, pool):
        return DSparkDraftMixin._fused_kv_write_layout(draft, pool, project=lambda x: x)

    def test_bf16_pool_ignores_layer_scales(self):
        """A bf16 pool stores K/V unscaled, so even an unresolvable device scale is fine."""
        device_scale = torch.tensor(0.5, device=DEVICE)
        draft = _draft(
            attn=self._plain_attn(_radix_attn(k_scale=device_scale)), norm=self.norm
        )
        pool = _pool(view=object(), k_buf=self.bf16_k, v_buf=self.bf16_v)
        bundle = self._layout(draft, pool)
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.kv_cache_dtype, torch.bfloat16)
        self.assertIsNone(bundle.k_scales)

    def test_plain_fp8_pool_resolves_host_and_device_scales(self):
        fp8_k, fp8_v = self._fp8_bufs()
        radix = _radix_attn(
            k_scale=torch.tensor(0.5, device=DEVICE), k_scale_float=0.5, v_scale=2.0
        )
        draft = _draft(attn=self._plain_attn(radix), norm=self.norm)
        view = Mock(spec=MHAView, is_mxfp8=False, is_quantized_kv_cache=False)
        bundle = self._layout(draft, _pool(view=view, k_buf=fp8_k, v_buf=fp8_v))
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.kv_cache_dtype, torch.float8_e4m3fn)
        self.assertEqual(bundle.k_scales.tolist(), [0.5])
        self.assertEqual(bundle.v_scales.tolist(), [2.0])
        self.assertTrue(bundle.k_scale_is_tensor)
        self.assertFalse(bundle.v_scale_is_tensor)

    def test_fp8_pool_rejects_views_with_scale_sidecars(self):
        fp8_k, fp8_v = self._fp8_bufs()
        draft = _draft(attn=self._plain_attn(_radix_attn()), norm=self.norm)
        for name, view in (
            (
                "mxfp8_view",
                Mock(spec=MHAView, is_mxfp8=True, is_quantized_kv_cache=False),
            ),
            (
                "quantized_view",
                Mock(spec=MHAView, is_mxfp8=False, is_quantized_kv_cache=True),
            ),
            ("legacy_mxfp8_pool", Mock(spec=MHATokenToKVPoolMXFP8)),
            ("unknown_view", object()),
        ):
            with self.subTest(view=name):
                pool = _pool(view=view, k_buf=fp8_k, v_buf=fp8_v)
                self.assertIsNone(self._layout(draft, pool))

    def test_fp8_pool_rejects_device_scale_without_host_value(self):
        fp8_k, fp8_v = self._fp8_bufs()
        radix = _radix_attn(k_scale=torch.tensor(0.5, device=DEVICE))
        draft = _draft(attn=self._plain_attn(radix), norm=self.norm)
        view = Mock(spec=MHAView, is_mxfp8=False, is_quantized_kv_cache=False)
        self.assertIsNone(
            self._layout(draft, _pool(view=view, k_buf=fp8_k, v_buf=fp8_v))
        )


class TestWriteTargetHiddenKvDtypeGate(CustomTestCase):
    """An FP8 fused write only matches the prefix-valid store; plain stores stay native."""

    def _write(self, *, kv_cache_dtype, prefix_write):
        bundle = FusedKvWriteBundle(
            project=lambda x: x,
            meta=torch.zeros(1, 4, dtype=torch.int64),
            k_norm_weights=torch.ones(1, HEAD_DIM),
            cos_sin=torch.zeros(MAX_POS, HEAD_DIM),
            eps=EPS,
            num_layers=1,
            kv_size=KV,
            head_dim=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=True,
            kv_cache_dtype=kv_cache_dtype,
        )
        rows = 4
        route = Mock()
        pool = SimpleNamespace(layer_router=SimpleNamespace(layer=lambda lid: route))
        draft = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=_radix_attn()))],
            _fused_kv_write_bundle=lambda pool: bundle,
            _stacked_ctx_kv_params=lambda: {},
            _project_ctx_kv_stacked=lambda **kw: (
                torch.zeros(1, rows, HEADS, HEAD_DIM),
                torch.zeros(1, rows, HEADS, HEAD_DIM),
            ),
        )
        with patch(
            "sglang.kernels.ops.speculative.dspark.fused_kv_write."
            "fused_kv_norm_rope_write"
        ) as fused:
            DSparkDraftMixin.write_target_hidden_kv(
                draft,
                target_hidden=torch.zeros(rows, 2 * KV),
                pool=pool,
                positions=torch.arange(rows),
                cache_loc=torch.arange(rows),
                cache_loc_2d=torch.arange(rows).view(2, 2) if prefix_write else None,
                commit_lens=torch.tensor([2, 1]) if prefix_write else None,
                target_hidden_is_projected=True,
            )
        native_store = route.store_prefix if prefix_write else route.store
        return fused.called, native_store.called

    def test_write_path_by_cache_dtype_and_commit_mask(self):
        for kv_cache_dtype, prefix_write, expect_fused in (
            (torch.bfloat16, False, True),
            (torch.bfloat16, True, True),
            (torch.float8_e4m3fn, False, False),
            (torch.float8_e4m3fn, True, True),
        ):
            with self.subTest(kv_cache_dtype=kv_cache_dtype, prefix_write=prefix_write):
                fused, native = self._write(
                    kv_cache_dtype=kv_cache_dtype, prefix_write=prefix_write
                )
                self.assertEqual((fused, native), (expect_fused, not expect_fused))


if __name__ == "__main__":
    unittest.main()
