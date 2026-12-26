# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 FlashInfer cuDNN-DSL attention routing and MOSS paired varlen."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.models.dits.moss_image import (
    MOSSImageArchConfig,
    MOSSImageDiTConfig,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    DiffusionBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cudnn_sm120 import (
    FlashInferCudnnSM120Impl,
    is_flashinfer_cudnn_sm120_available,
    prefers_flashinfer_cudnn_sm120,
    prefers_flashinfer_cudnn_sm120_varlen,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.moss_image import MOSSImageTransformer

_IS_SM120 = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 12
    and is_flashinfer_cudnn_sm120_available()
)


class TestFlashInferCudnnSM120Guardrails(unittest.TestCase):
    def test_dense_guardrails_aligned_and_large_unaligned(self):
        # Aligned multiples of 64 at >= 2048 win on SM120.
        for sq in (2048, 4096, 4160, 4608, 8192, 8704, 15360, 16384, 32640):
            for dtype in (torch.bfloat16, torch.float16):
                self.assertTrue(
                    prefers_flashinfer_cudnn_sm120(
                        sq=sq,
                        skv=sq,
                        num_heads=24,
                        num_kv_heads=24,
                        head_dim=128,
                        value_head_dim=128,
                        dtype=dtype,
                        device_type="cuda",
                        causal=False,
                    ),
                    (sq, dtype),
                )
        # Large unaligned self-attention (>= 16384) and GQA also win.
        self.assertTrue(
            prefers_flashinfer_cudnn_sm120(
                sq=32630,
                skv=32630,
                num_heads=32,
                num_kv_heads=8,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            )
        )

    def test_dense_guardrails_reject_regressing_shapes(self):
        # Unaligned short/medium, too short, cross-attention, non-128 head dim,
        # causal, too few heads, fp32, CPU, and uneven GQA must all stay off.
        rejected = [
            dict(
                sq=1024,
                skv=1024,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4120,
                skv=4120,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4128,
                skv=4128,
                num_heads=30,
                num_kv_heads=30,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=8736,
                skv=8736,
                num_heads=32,
                num_kv_heads=32,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=15360,
                skv=256,
                num_heads=32,
                num_kv_heads=32,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=24,
                head_dim=64,
                value_head_dim=64,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=64,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=2,
                num_kv_heads=2,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=5,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.float32,
                device_type="cuda",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cpu",
                causal=False,
            ),
            dict(
                sq=4096,
                skv=4096,
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=True,
            ),
        ]
        for kwargs in rejected:
            self.assertFalse(prefers_flashinfer_cudnn_sm120(**kwargs), kwargs)

    def test_varlen_guardrails(self):
        # Unequal ragged pairs (e.g. MOSS-Image paired CFG) route to SM120 cuDNN DSL.
        self.assertTrue(
            prefers_flashinfer_cudnn_sm120_varlen(
                seg_lens=(4130, 4105),
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            )
        )
        # Equal-length segments return False so SDPAImpl.forward_varlen batches them.
        self.assertFalse(
            prefers_flashinfer_cudnn_sm120_varlen(
                seg_lens=(4120, 4120),
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            )
        )
        # Single segment or tiny segment stays off.
        self.assertFalse(
            prefers_flashinfer_cudnn_sm120_varlen(
                seg_lens=(4130,),
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            )
        )
        self.assertFalse(
            prefers_flashinfer_cudnn_sm120_varlen(
                seg_lens=(4130, 128),
                num_heads=24,
                num_kv_heads=24,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device_type="cuda",
                causal=False,
            )
        )

    def test_dynamic_cudnn_sm120_quality_and_fallback_routing(self):
        fake_sm120_impl = MagicMock()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.set_fa_ver"
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa._build_sm120_flashinfer_cudnn_impl",
                return_value=fake_sm120_impl,
            ),
        ):
            impl = DynamicCudnnSDPAImpl(
                num_heads=24, head_size=128, causal=False, softmax_scale=128**-0.5
            )
        q = SimpleNamespace(
            shape=(1, 4096, 24, 128),
            dtype=torch.bfloat16,
            device=SimpleNamespace(type="cuda"),
        )
        # quality="exact" must stay off FlashInfer SM120 cuDNN.
        with set_forward_context(0, None, quality="exact"):
            self.assertFalse(impl._use_flashinfer_cudnn_sm120(q, q, q))
            self.assertEqual(
                impl.pipeline_routing_decision(
                    batch=1,
                    sq=4096,
                    skv=4096,
                    num_heads=24,
                    num_kv_heads=24,
                    head_dim=128,
                    value_head_dim=128,
                    dtype=torch.bfloat16,
                    device=torch.device("cuda"),
                ),
                "cudnn",
            )
        # quality="lossless" routes eligible shapes to FlashInfer SM120 cuDNN.
        with set_forward_context(0, None, quality="lossless"):
            self.assertTrue(impl._use_flashinfer_cudnn_sm120(q, q, q))
            self.assertEqual(
                impl.pipeline_routing_decision(
                    batch=1,
                    sq=4096,
                    skv=4096,
                    num_heads=24,
                    num_kv_heads=24,
                    head_dim=128,
                    value_head_dim=128,
                    dtype=torch.bfloat16,
                    device=torch.device("cuda"),
                ),
                "flashinfer_cudnn_sm120",
            )
            # Permanent plan failure disables only the failing plan key.
            impl._handle_flashinfer_error(q, q, q, RuntimeError("unsupported plan"))
            self.assertFalse(impl._use_flashinfer_cudnn_sm120(q, q, q))
            q_other = SimpleNamespace(
                shape=(1, 8192, 24, 128),
                dtype=torch.bfloat16,
                device=SimpleNamespace(type="cuda"),
            )
            self.assertTrue(impl._use_flashinfer_cudnn_sm120(q_other, q_other, q_other))


@pytest.mark.skipif(
    not _IS_SM120, reason="Requires Blackwell SM120 GPU with flashinfer cuDNN"
)
class TestFlashInferCudnnSM120Cuda:
    @staticmethod
    def _fp64_sdpa(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).double(),
            k.transpose(1, 2).double(),
            v.transpose(1, 2).double(),
            scale=scale,
            enable_gqa=(q.shape[2] != k.shape[2]),
        )
        return out.transpose(1, 2)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_dense_and_forward_into_match_fp64_oracle(self, dtype):
        dev = torch.device("cuda")
        torch.manual_seed(0)
        sq, h, d = 2048, 8, 128
        scale = d**-0.5
        qkv = torch.randn(1, sq, 3 * h, d, device=dev, dtype=dtype)
        q, k, v = qkv.split(h, dim=2)  # strided views

        impl = FlashInferCudnnSM120Impl(
            num_heads=h, head_size=d, causal=False, softmax_scale=scale
        )
        out_fi = impl.forward(q, k, v)
        big_out = torch.zeros(1, sq + 16, h, d, device=dev, dtype=dtype)
        assert impl.forward_into(q, k, v, big_out[:, :sq])
        assert torch.equal(big_out[:, :sq], out_fi)
        assert torch.all(big_out[:, sq:] == 0)

        with torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.CUDNN_ATTENTION
        ):
            out_torch = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
            ).transpose(1, 2)
        ref64 = self._fp64_sdpa(q, k, v, scale)
        rms_torch = (out_torch.double() - ref64).pow(2).mean().sqrt().item()
        rms_fi = (out_fi.double() - ref64).pow(2).mean().sqrt().item()
        assert rms_fi <= rms_torch * 1.05 + 1e-6

    def test_ragged_varlen_strided_v_and_multi_graph_isolation(self):
        dev = torch.device("cuda")
        torch.manual_seed(1)
        h, d = 8, 128
        scale = d**-0.5
        impl = DynamicCudnnSDPAImpl(
            num_heads=h, head_size=d, causal=False, softmax_scale=scale
        )

        def capture_pair(n_pos: int, n_neg: int):
            total = n_pos + n_neg
            q = torch.randn(total, h, d, device=dev, dtype=torch.bfloat16)
            k = torch.randn(total, h, d, device=dev, dtype=torch.bfloat16)
            qkv = torch.randn(total, 3 * h * d, device=dev, dtype=torch.bfloat16)
            v = qkv.chunk(3, -1)[2].unflatten(-1, (h, d))  # strided V
            cu = torch.tensor([0, n_pos, total], device=dev, dtype=torch.int32)
            with set_forward_context(0, None, quality="lossless"):
                ref_out = impl.forward_varlen(
                    q,
                    k,
                    v,
                    cu_seqlens=cu,
                    max_seqlen=max(n_pos, n_neg),
                    cu_seqlens_host=(0, n_pos, total),
                ).clone()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cg_out = impl.forward_varlen(
                        q,
                        k,
                        v,
                        cu_seqlens=cu,
                        max_seqlen=max(n_pos, n_neg),
                        cu_seqlens_host=(0, n_pos, total),
                    )
                torch.cuda.synchronize()
            return dict(
                graph=graph,
                out=cg_out,
                ref=ref_out,
                q=q,
                k=k,
                qkv=qkv,
                v=v,
                cu=cu,
                n_pos=n_pos,
                total=total,
            )

        g1 = capture_pair(640, 576)
        g2 = capture_pair(704, 576)
        # Interleaved eager call with a different shape must not corrupt captured graphs.
        q_e = torch.randn(1200, h, d, device=dev, dtype=torch.bfloat16)
        cu_e = torch.tensor([0, 620, 1200], device=dev, dtype=torch.int32)
        with set_forward_context(0, None, quality="lossless"):
            _ = impl.forward_varlen(
                q_e,
                q_e,
                q_e,
                cu_seqlens=cu_e,
                max_seqlen=620,
                cu_seqlens_host=(0, 620, 1200),
            )

        g1["out"].zero_()
        g2["out"].zero_()
        g1["graph"].replay()
        g2["graph"].replay()
        torch.cuda.synchronize()
        assert torch.equal(g1["out"], g1["ref"])
        assert torch.equal(g2["out"], g2["ref"])

        # Numerical accuracy vs FP64 oracle for ragged pair.
        n_pos = g1["n_pos"]
        ref64 = torch.cat(
            [
                self._fp64_sdpa(
                    g1["q"][:n_pos].unsqueeze(0),
                    g1["k"][:n_pos].unsqueeze(0),
                    g1["v"][:n_pos].unsqueeze(0),
                    scale,
                )[0],
                self._fp64_sdpa(
                    g1["q"][n_pos:].unsqueeze(0),
                    g1["k"][n_pos:].unsqueeze(0),
                    g1["v"][n_pos:].unsqueeze(0),
                    scale,
                )[0],
            ],
            dim=0,
        )
        rms_fi = (g1["out"].double() - ref64).pow(2).mean().sqrt().item()
        assert rms_fi < 2e-4

    def test_moss_paired_cfg_1_segment_bcg_and_exact_isolation(self):
        dev = torch.device("cuda")
        torch.manual_seed(7)
        cfg = MOSSImageDiTConfig(
            arch_config=MOSSImageArchConfig(
                dim=512,
                ffn_dim=1024,
                num_heads=4,
                num_layers=2,
                text_dim=32,
                latent_channels=16,
            )
        )
        model = MOSSImageTransformer(cfg).to(device=dev, dtype=torch.bfloat16).eval()
        # 24x24 = 576 image tokens + text tokens -> >= 512 varlen threshold on SM120.
        lat = torch.randn(1, 16, 24, 24, device=dev, dtype=torch.bfloat16)
        pos_txt = torch.randn(1, 20, 32, device=dev, dtype=torch.bfloat16)
        neg_txt = torch.randn(1, 8, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([500.0], device=dev)

        with set_forward_context(0, None, quality="lossless"):
            pos_cond = model.prepare_conditioning(pos_txt, None, 24, 24, torch.bfloat16)
            neg_cond = model.prepare_conditioning(neg_txt, None, 24, 24, torch.bfloat16)
            eager_pos, eager_neg = model(
                lat,
                t,
                pos_txt,
                prepared_conditioning=pos_cond,
                fuse_qkv=True,
                uncond_conditioning=neg_cond,
                uncond_skip_layers=(1,),
            )
            runner = DiffusionBreakableCudaGraphRunner(model, dev)
            try:
                kwargs = dict(
                    hidden_states=lat,
                    timestep=t,
                    encoder_hidden_states=pos_txt,
                    prepared_conditioning=pos_cond,
                    fuse_qkv=True,
                    uncond_conditioning=neg_cond,
                    uncond_skip_layers=(1,),
                )
                assert runner.capture(**kwargs)
                assert len(runner.entries) == 1
                captured = next(iter(runner.entries.values()))
                assert captured.num_segments == 1
                bcg_pos, bcg_neg = runner(**kwargs)
                assert torch.equal(bcg_pos, eager_pos)
                assert torch.equal(bcg_neg, eager_neg)
            finally:
                runner.reset()

        # Verify quality="exact" stays strictly identical with FlashInfer SM120 disabled.
        with set_forward_context(0, None, quality="exact"):
            out_exact = model(
                lat, t, pos_txt, prepared_conditioning=pos_cond, fuse_qkv=False
            )
            for layer in model.layers:
                layer.attention.attn_impl.flashinfer_cudnn_sm120_impl = None
            out_ref = model(
                lat, t, pos_txt, prepared_conditioning=pos_cond, fuse_qkv=False
            )
            assert torch.equal(out_exact, out_ref)

    def test_moss_equal_length_paired_and_attention_hook_fallback(self):
        dev = torch.device("cuda")
        torch.manual_seed(11)
        cfg = MOSSImageDiTConfig(
            arch_config=MOSSImageArchConfig(
                dim=512,
                ffn_dim=1024,
                num_heads=4,
                num_layers=2,
                text_dim=32,
                latent_channels=16,
            )
        )
        model = MOSSImageTransformer(cfg).to(device=dev, dtype=torch.bfloat16).eval()
        lat = torch.randn(1, 16, 24, 24, device=dev, dtype=torch.bfloat16)
        pos_txt = torch.randn(1, 12, 32, device=dev, dtype=torch.bfloat16)
        neg_txt = torch.randn(1, 12, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([400.0], device=dev)

        with set_forward_context(0, None, quality="lossless"):
            pos_cond = model.prepare_conditioning(pos_txt, None, 24, 24, torch.bfloat16)
            neg_cond = model.prepare_conditioning(neg_txt, None, 24, 24, torch.bfloat16)
            p_pos, p_neg = model(
                lat,
                t,
                pos_txt,
                prepared_conditioning=pos_cond,
                fuse_qkv=True,
                uncond_conditioning=neg_cond,
            )
            # Registering a forward hook on LocalAttention forces the fallback path.
            hook_calls = []
            h = model.layers[0].attention.register_forward_hook(
                lambda _m, _in, _out: hook_calls.append(1)
            )
            try:
                h_pos, h_neg = model(
                    lat,
                    t,
                    pos_txt,
                    prepared_conditioning=pos_cond,
                    fuse_qkv=True,
                    uncond_conditioning=neg_cond,
                )
            finally:
                h.remove()
            assert len(hook_calls) == 2
            torch.testing.assert_close(p_pos, h_pos, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(p_neg, h_neg, atol=1e-2, rtol=1e-2)

    def test_packed_trailing_padding_routes_through_sm120_cudnn(self):
        dev = torch.device("cuda")
        torch.manual_seed(13)
        used, total, h, d = 2048, 2112, 8, 128
        impl = DynamicCudnnSDPAImpl(
            num_heads=h,
            head_size=d,
            causal=False,
            softmax_scale=d**-0.5,
            packed_trailing_padding=True,
        )
        qkv = torch.randn(total, 3 * h, d, device=dev, dtype=torch.bfloat16)
        q, k, v = qkv.split(h, dim=1)
        cu = torch.tensor([0, used, total], device=dev, dtype=torch.int32)
        with set_forward_context(0, None, quality="lossless"):
            out = impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu,
                max_seqlen=used,
                cu_seqlens_host=(0, used, total),
            )
        assert torch.all(out[used:] == 0)
        ref64 = self._fp64_sdpa(
            q[:used].unsqueeze(0), k[:used].unsqueeze(0), v[:used].unsqueeze(0), d**-0.5
        )[0]
        rms = (out[:used].double() - ref64).pow(2).mean().sqrt().item()
        assert rms < 2e-4
