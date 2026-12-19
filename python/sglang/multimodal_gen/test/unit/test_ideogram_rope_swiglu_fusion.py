import unittest

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    qwen3_apply_rotary_pos_emb,
)
from sglang.multimodal_gen.runtime.models.dits.ideogram import (
    _ideogram_rope,
    _ideogram_swiglu,
)


def _make_qk_cos_sin(batch, seq, heads, head_dim, device):
    q = torch.randn(batch, seq, heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, seq, heads, head_dim, device=device, dtype=torch.bfloat16)
    # Qwen3-style full-span duplicated-halves cos/sin, row-broadcast over heads.
    half = head_dim // 2
    freqs = torch.randn(batch, seq, 1, half, device=device) * 3.0
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.bfloat16)
    sin = emb.sin().to(torch.bfloat16)
    return q, k, cos, sin


class TestIdeogramRopeFusion(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_rope_matches_eager(self):
        torch.manual_seed(0)
        for batch, seq, heads, head_dim in [(2, 257, 16, 128), (1, 64, 3, 64)]:
            q, k, cos, sin = _make_qk_cos_sin(batch, seq, heads, head_dim, "cuda")
            q_ref, k_ref = qwen3_apply_rotary_pos_emb(q, k, cos, sin)
            q_fused, k_fused = _ideogram_rope(q, k, cos, sin)
            self.assertTrue(torch.equal(q_ref, q_fused))
            self.assertTrue(torch.equal(k_ref, k_fused))

    def test_eager_fallback_cpu(self):
        torch.manual_seed(1)
        q, k, cos, sin = _make_qk_cos_sin(1, 9, 2, 32, torch.device("cpu"))
        q_ref, k_ref = qwen3_apply_rotary_pos_emb(q, k, cos, sin)
        q_out, k_out = _ideogram_rope(q, k, cos, sin)
        self.assertTrue(torch.equal(q_ref, q_out))
        self.assertTrue(torch.equal(k_ref, k_out))


class TestIdeogramSwigluFusion(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_swiglu_matches_eager(self):
        torch.manual_seed(0)
        a = torch.randn(2, 513, 3584, device="cuda", dtype=torch.bfloat16) * 4
        b = torch.randn(2, 513, 3584, device="cuda", dtype=torch.bfloat16)
        self.assertTrue(torch.equal(F.silu(a) * b, _ideogram_swiglu(a, b)))

    def test_eager_fallback_cpu(self):
        torch.manual_seed(1)
        a = torch.randn(3, 8, dtype=torch.float32)
        b = torch.randn(3, 8, dtype=torch.float32)
        self.assertTrue(torch.equal(F.silu(a) * b, _ideogram_swiglu(a, b)))


class TestIdeogramKernelFusions(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_dequant_rowwise_fp8_weight_bit_exact(self):
        from sglang.kernels.ops.quantization.rowwise_fp8_dequant import (
            dequant_rowwise_fp8_weight,
        )

        torch.manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            weight = (torch.randn(128, 384, device="cuda") * 2.0).to(
                torch.float8_e4m3fn
            )
            scale = torch.rand(128, device="cuda", dtype=torch.float32) * 0.25 + 1e-3
            expected = weight.to(dtype) * scale.to(dtype).unsqueeze(1)
            actual = dequant_rowwise_fp8_weight(weight, scale, dtype)
            self.assertTrue(torch.equal(expected, actual), f"mismatch for {dtype}")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_silu_mul_mxfp8_split_and_absmax_match_unfused(self):
        from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import (
            can_use_silu_mul_mxfp8,
            silu_mul_mxfp8,
        )
        from sglang.kernels.ops.diffusion import fused_silu_mul_with_absmax
        from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
            mxfp8_quantize_swizzled,
        )

        torch.manual_seed(0)
        gate = torch.randn(1, 131, 256, device="cuda", dtype=torch.bfloat16) * 2.0
        up = torch.randn(1, 131, 256, device="cuda", dtype=torch.bfloat16) * 2.0
        self.assertTrue(can_use_silu_mul_mxfp8(gate, up))
        ref = _ideogram_swiglu(gate, up)
        ref_q, ref_s = mxfp8_quantize_swizzled(ref.reshape(-1, 256))
        got_q, got_s = silu_mul_mxfp8(gate, up)
        self.assertTrue(torch.equal(ref_q.reshape_as(got_q), got_q))
        self.assertTrue(torch.equal(ref_s, got_s))

        act, amax = fused_silu_mul_with_absmax(gate, up)
        self.assertTrue(torch.equal(ref, act))
        torch.testing.assert_close(
            amax.squeeze(), ref.float().abs().max(), atol=0.0, rtol=0.0
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_rmsnorm_scale_mxfp8_matches_unfused(self):
        from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
        from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
            mxfp8_quantize_swizzled,
        )

        torch.manual_seed(0)
        x = torch.randn(1, 133, 512, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(512, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(1, 1, 512, device="cuda", dtype=torch.bfloat16) * 0.2
        ref_y = F.rms_norm(x, (512,), weight, 1e-5) * (1.0 + scale)
        ref_q, ref_s = mxfp8_quantize_swizzled(ref_y.reshape(-1, 512))
        got_y, got_q, got_s = rmsnorm_mxfp8(
            x, weight, 1e-5, scale=scale, return_bf16=False
        )
        self.assertIsNone(got_y)
        self.assertEqual(tuple(got_q.shape), (1, 133, 512))
        self.assertEqual(tuple(got_s.shape), tuple(ref_s.shape))
        rel_err = (
            got_q.reshape(-1, 512).float() - ref_q.float()
        ).norm() / ref_q.float().norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 1e-2)

    def test_ideogram_output_start_pruning_and_qknorm_rope_toggle(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import sglang.multimodal_gen.runtime.server_args as server_args_module
        from sglang.multimodal_gen.configs.models.dits.ideogram import (
            Ideogram4DiTConfig,
        )
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.dits.ideogram import (
            OUTPUT_IMAGE_INDICATOR,
            Ideogram4Transformer2DModel,
        )

        cfg = Ideogram4DiTConfig()
        cfg.arch_config.num_layers = 2
        cfg.arch_config.num_attention_heads = 2
        cfg.arch_config.attention_head_dim = 64
        cfg.arch_config.intermediate_size = 128
        cfg.arch_config.adaln_dim = 32
        cfg.arch_config.llm_features_dim = 32
        cfg.arch_config.in_channels = 16
        cfg.arch_config.mrope_section = [12, 10, 10]
        cfg.use_weight_only_fp8_linears = False

        prev_args = server_args_module._global_server_args
        fake_args = SimpleNamespace(
            attention_backend=None,
            component_attention_backends={},
            enable_attention_backend_autotune=False,
            sp_size=1,
            sp_degree=1,
            ulysses_degree=1,
            ring_degree=1,
            kv_gather_degree=1,
            sp_split_auto=False,
            tp_size=1,
        )
        try:
            server_args_module.set_global_server_args(fake_args)
            with (
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_sequence_parallel_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_sp_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_sp_parallel_rank",
                    return_value=0,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ulysses_parallel_world_size",
                    return_value=1,
                ),
            ):
                model = Ideogram4Transformer2DModel(cfg, hf_config={}).eval()
                torch.manual_seed(0)
                with torch.no_grad():
                    for p in model.parameters():
                        p.normal_(0.0, 0.02)

                torch.manual_seed(0)
                b, t_len, i_len = 1, 5, 8
                total = t_len + i_len
                x = torch.zeros(b, total, 16)
                x[:, t_len:] = torch.randn(b, i_len, 16)
                llm_features = torch.randn(b, t_len, 32)
                indicator = torch.full((b, total), 3, dtype=torch.long)
                indicator[:, t_len:] = OUTPUT_IMAGE_INDICATOR
                position_ids = torch.arange(total).view(1, total, 1).expand(b, total, 3)
                segment_ids = torch.ones(b, total, dtype=torch.long)
                t = torch.tensor([0.5])

                with (
                    torch.no_grad(),
                    set_forward_context(current_timestep=0, attn_metadata=None),
                ):
                    full = model(
                        x=x,
                        t=t,
                        position_ids=position_ids,
                        segment_ids=segment_ids,
                        indicator=indicator,
                        llm_features=llm_features,
                        enable_fused_qknorm_rope=False,
                    )
                    cache = {}
                    pruned = model(
                        x=x,
                        t=t,
                        position_ids=position_ids,
                        segment_ids=segment_ids,
                        indicator=indicator,
                        llm_features=llm_features,
                        output_start=t_len,
                        step_cache=cache,
                        enable_fused_qknorm_rope=True,
                    )
                    pruned_cached = model(
                        x=x,
                        t=t,
                        position_ids=position_ids,
                        segment_ids=segment_ids,
                        indicator=indicator,
                        llm_features=llm_features,
                        output_start=t_len,
                        step_cache=cache,
                        enable_fused_qknorm_rope=True,
                    )
                self.assertEqual(tuple(pruned.shape), (b, i_len, 16))
                torch.testing.assert_close(
                    full[:, t_len:], pruned, atol=1e-5, rtol=1e-5
                )
                self.assertTrue(torch.equal(pruned, pruned_cached))
        finally:
            server_args_module.set_global_server_args(prev_args)


if __name__ == "__main__":
    unittest.main()
