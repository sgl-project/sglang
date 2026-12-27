# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

_IS_SM120 = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 12
    and is_flashinfer_cudnn_sm120_available()
)


_SM120_SHAPE = dict(
    num_heads=24,
    num_kv_heads=24,
    head_dim=128,
    value_head_dim=128,
    dtype=torch.bfloat16,
    device_type="cuda",
    causal=False,
)


class TestFlashInferCudnnSM120Guardrails(unittest.TestCase):
    def test_dense_guardrails_aligned_and_large_unaligned(self):
        for length in (2048, 4096, 4160, 4608, 8192, 8704, 15360, 16384, 32640):
            for dtype in (torch.bfloat16, torch.float16):
                shape = dict(_SM120_SHAPE, sq=length, skv=length, dtype=dtype)
                self.assertTrue(prefers_flashinfer_cudnn_sm120(**shape), shape)

        for length in (16385, 32630):
            gqa = dict(
                _SM120_SHAPE, sq=length, skv=length, num_heads=32, num_kv_heads=8
            )
            self.assertTrue(prefers_flashinfer_cudnn_sm120(**gqa), gqa)

    def test_dense_guardrails_reject_regressing_shapes(self):
        supported = dict(_SM120_SHAPE, sq=4096, skv=4096)
        for overrides in (
            dict(sq=1024, skv=1024),
            dict(sq=1984, skv=1984),
            dict(sq=4120, skv=4120),
            dict(sq=4128, skv=4128, num_heads=30, num_kv_heads=30),
            dict(sq=8736, skv=8736, num_heads=32, num_kv_heads=32),
            dict(sq=16383, skv=16383),
            dict(sq=15360, skv=256, num_heads=32, num_kv_heads=32),
            dict(head_dim=64, value_head_dim=64),
            dict(value_head_dim=64),
            dict(num_heads=2, num_kv_heads=2),
            dict(num_kv_heads=5),
            dict(dtype=torch.float32),
            dict(device_type="cpu"),
            dict(causal=True),
        ):
            self.assertFalse(
                prefers_flashinfer_cudnn_sm120(**(supported | overrides)), overrides
            )

    def test_varlen_guardrails(self):
        # Equal lengths use batched SDPA even when both segments are long enough.
        for lengths, expected in (
            ((4130, 4105), True),
            ((4130, 512), True),
            ((4130, 511), False),
            ((4120, 4120), False),
            ((4130,), False),
            ((4130, 128), False),
        ):
            route = prefers_flashinfer_cudnn_sm120_varlen(
                seg_lens=lengths, **_SM120_SHAPE
            )
            self.assertEqual(route, expected, lengths)

    def test_dynamic_cudnn_sm120_quality_and_fallback_routing(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.set_fa_ver"
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa._build_sm120_flashinfer_cudnn_impl",
                return_value=object(),
            ),
        ):
            impl = DynamicCudnnSDPAImpl(
                num_heads=24, head_size=128, causal=False, softmax_scale=128**-0.5
            )
        device = torch.device("cuda")
        q = SimpleNamespace(
            shape=(1, 4096, 24, 128), dtype=torch.bfloat16, device=device
        )
        shape = dict(
            batch=1,
            sq=4096,
            skv=4096,
            num_heads=24,
            num_kv_heads=24,
            head_dim=128,
            value_head_dim=128,
            dtype=q.dtype,
            device=device,
        )
        with set_forward_context(0, None, quality="exact"):
            self.assertFalse(impl._use_flashinfer_cudnn_sm120(q, q, q))
            self.assertEqual(impl.pipeline_routing_decision(**shape), "cudnn")

        with set_forward_context(0, None, quality="lossless"):
            self.assertTrue(impl._use_flashinfer_cudnn_sm120(q, q, q))
            self.assertEqual(
                impl.pipeline_routing_decision(**shape), "flashinfer_cudnn_sm120"
            )
            impl._handle_flashinfer_error(q, q, q, RuntimeError("unsupported plan"))
            self.assertFalse(impl._use_flashinfer_cudnn_sm120(q, q, q))
            other = SimpleNamespace(
                shape=(1, 8192, 24, 128), dtype=q.dtype, device=device
            )
            self.assertTrue(impl._use_flashinfer_cudnn_sm120(other, other, other))
            # Rank-local failures must not change the shared pipeline route.
            self.assertEqual(
                impl.pipeline_routing_decision(**shape), "flashinfer_cudnn_sm120"
            )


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
            layout = dict(
                cu_seqlens=cu,
                max_seqlen=max(n_pos, n_neg),
                cu_seqlens_host=(0, n_pos, total),
            )
            with set_forward_context(0, None, quality="lossless"):
                ref_out = impl.forward_varlen(q, k, v, **layout).clone()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cg_out = impl.forward_varlen(q, k, v, **layout)
                torch.cuda.synchronize()
            # Keep the input storage alive until both graphs have replayed.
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

        for pair in (g1, g2):
            pair["out"].zero_()
            pair["graph"].replay()
        torch.cuda.synchronize()
        for pair in (g1, g2):
            assert torch.equal(pair["out"], pair["ref"])
            split = pair["n_pos"]
            refs = []
            for segment in (slice(None, split), slice(split, None)):
                q, k, v = (pair[name][segment].unsqueeze(0) for name in ("q", "k", "v"))
                refs.append(self._fp64_sdpa(q, k, v, scale)[0])
            error = pair["out"].double() - torch.cat(refs)
            assert error.square().mean().sqrt().item() < 2e-4

    @staticmethod
    def _moss_model(dev):
        from sglang.multimodal_gen.runtime.models.dits.moss_image import (
            MOSSImageTransformer,
        )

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
        return MOSSImageTransformer(cfg).to(device=dev, dtype=torch.bfloat16).eval()

    def test_moss_paired_cfg_1_segment_bcg_and_exact_isolation(self):
        dev = torch.device("cuda")
        torch.manual_seed(7)
        model = self._moss_model(dev)
        # 24x24 = 576 image tokens + text tokens -> >= 512 varlen threshold on SM120.
        lat = torch.randn(1, 16, 24, 24, device=dev, dtype=torch.bfloat16)
        pos_txt = torch.randn(1, 20, 32, device=dev, dtype=torch.bfloat16)
        neg_txt = torch.randn(1, 8, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([500.0], device=dev)

        with set_forward_context(0, None, quality="lossless"):
            pos_cond = model.prepare_conditioning(pos_txt, None, 24, 24, torch.bfloat16)
            neg_cond = model.prepare_conditioning(neg_txt, None, 24, 24, torch.bfloat16)
            kwargs = dict(
                hidden_states=lat,
                timestep=t,
                encoder_hidden_states=pos_txt,
                prepared_conditioning=pos_cond,
                fuse_qkv=True,
                uncond_conditioning=neg_cond,
                uncond_skip_layers=(1,),
            )
            eager_pos, eager_neg = model(**kwargs)
            runner = DiffusionBreakableCudaGraphRunner(model, dev)
            try:
                assert runner.capture(**kwargs)
                assert len(runner.entries) == 1
                captured = next(iter(runner.entries.values()))
                assert captured.num_segments == 1
                bcg_pos, bcg_neg = runner(**kwargs)
                assert torch.equal(bcg_pos, eager_pos)
                assert torch.equal(bcg_neg, eager_neg)
            finally:
                runner.reset()

        with set_forward_context(0, None, quality="exact"):
            exact = dict(prepared_conditioning=pos_cond, fuse_qkv=False)
            out_exact = model(lat, t, pos_txt, **exact)
            for layer in model.layers:
                layer.attention.attn_impl.flashinfer_cudnn_sm120_impl = None
            out_ref = model(lat, t, pos_txt, **exact)
            assert torch.equal(out_exact, out_ref)

    def test_moss_equal_length_paired_and_attention_hook_fallback(self):
        dev = torch.device("cuda")
        torch.manual_seed(11)
        model = self._moss_model(dev)
        lat = torch.randn(1, 16, 24, 24, device=dev, dtype=torch.bfloat16)
        pos_txt = torch.randn(1, 12, 32, device=dev, dtype=torch.bfloat16)
        neg_txt = torch.randn(1, 12, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([400.0], device=dev)

        with set_forward_context(0, None, quality="lossless"):
            pos_cond = model.prepare_conditioning(pos_txt, None, 24, 24, torch.bfloat16)
            neg_cond = model.prepare_conditioning(neg_txt, None, 24, 24, torch.bfloat16)
            paired = dict(
                prepared_conditioning=pos_cond,
                fuse_qkv=True,
                uncond_conditioning=neg_cond,
            )
            p_pos, p_neg = model(lat, t, pos_txt, **paired)
            # Hooked attention must fall back to one forward per CFG branch.
            hook_calls = []
            with model.layers[0].attention.register_forward_hook(
                lambda _m, _in, _out: hook_calls.append(1)
            ):
                h_pos, h_neg = model(lat, t, pos_txt, **paired)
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
