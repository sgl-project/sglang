import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-a-test-npu")


def _has_npu() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


class TestNpuLfm3(CustomTestCase):
    def test_lfm3_override_defaults_to_ascend_on_npu(self):
        from sglang.srt.arg_groups.model_overrides import lfm3 as lfm3_ov

        for is_npu, is_hip, expected in (
            (True, False, "ascend"),
            (False, True, "aiter"),
            (False, False, "flashinfer"),
        ):
            with self.subTest(is_npu=is_npu, is_hip=is_hip):
                args = SimpleNamespace(
                    speculative_algorithm=None,
                    attn_dp_size=1,
                    attention_backend=None,
                    prefill_attention_backend=None,
                    decode_attention_backend=None,
                )
                plat = SimpleNamespace(is_npu=is_npu, is_hip=is_hip)
                from sglang.srt.environ import envs

                with (
                    patch.object(lfm3_ov, "get_platform", return_value=plat),
                    envs.SGLANG_FLASHINFER_USE_PAGED.override(True),
                ):
                    updates = lfm3_ov._lfm3_overrides(args, None)
                self.assertEqual(updates["attention_backend"], expected)

    def test_npu_cudagraph_decode_update_attr_for_swa(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        def make_stub(has_swa: bool, is_hybrid_swa: bool, use_fia: bool):
            full_backend = SimpleNamespace(
                has_sliding_window=has_swa,
                is_hybrid_swa=is_hybrid_swa,
                use_fia=use_fia,
            )
            hybrid_backend = SimpleNamespace(full_attn_backend=full_backend)
            runner = SimpleNamespace(
                attn_backend=hybrid_backend,
                model_runner=SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(architectures=["Lfm3ForCausalLM"])
                    ),
                    spec_algorithm=SimpleNamespace(is_dspark=lambda: False),
                ),
                capture_forward_mode=SimpleNamespace(is_target_verify=lambda: False),
            )
            return SimpleNamespace(_decode_runner=runner)

        self.assertEqual(
            NPUCudaGraphBackend._decode_update_attr_name(make_stub(True, False, False)),
            "actual_seq_kvlen",
        )
        self.assertEqual(
            NPUCudaGraphBackend._decode_update_attr_name(
                make_stub(False, False, False)
            ),
            "actual_seq_lengths_kv",
        )

    @unittest.skipUnless(_has_npu(), "Requires Ascend NPU")
    def test_short_conv_decode_triton_matches_reference_and_isolates_pad(self):
        import sglang.srt.models.lfm3 as lfm3_mod

        torch.manual_seed(42)
        B, D, K, pool = 5, 2048, 7, 8
        proj = torch.randn(B, 3 * D, dtype=torch.bfloat16, device="npu")
        weight = torch.randn(D, K, dtype=torch.bfloat16, device="npu")
        conv_state_triton = torch.randn(
            pool, K - 1, D, dtype=torch.bfloat16, device="npu"
        )
        conv_state_ref = conv_state_triton.clone()
        slot0_before = conv_state_triton[0].clone()
        mamba_indices = torch.tensor([1, -1, 3, -1, 5], dtype=torch.int64, device="npu")

        with patch.object(lfm3_mod, "_use_triton_npu_conv", True):
            out_triton = lfm3_mod._lfm3_conv_decode_npu(
                proj, conv_state_triton, weight, None, mamba_indices
            )
        with patch.object(lfm3_mod, "_use_triton_npu_conv", False):
            out_ref = lfm3_mod._lfm3_conv_decode_npu(
                proj, conv_state_ref, weight, None, mamba_indices
            )

        self.assertLess((out_triton - out_ref).abs().max().item(), 1e-2)
        self.assertLess((conv_state_triton - conv_state_ref).abs().max().item(), 1e-2)
        self.assertTrue(torch.equal(conv_state_triton[0], slot0_before))

    @unittest.skipUnless(_has_npu(), "Requires Ascend NPU")
    def test_short_conv_track_decode_triton_and_pad_isolation(self):
        import sglang.srt.models.lfm3 as lfm3_mod

        torch.manual_seed(7)
        D, K, pool = 2048, 7, 10
        conv_state = torch.randn(pool, K - 1, D, dtype=torch.bfloat16, device="npu")
        orig = conv_state.clone()
        cache_indices = torch.tensor([2, -1, 4, 6], dtype=torch.int64, device="npu")
        track_mask = torch.tensor([1, 1, 0, 1], dtype=torch.int32, device="npu")
        track_indices = torch.tensor([7, 0, 8, -1], dtype=torch.int64, device="npu")

        conv_state_fb = orig.clone()
        with patch.object(lfm3_mod, "_use_triton_npu_conv", True):
            lfm3_mod._track_conv_state_decode_npu(
                conv_state, cache_indices, track_mask, track_indices, batch_size=4
            )
        with patch.object(lfm3_mod, "_use_triton_npu_conv", False):
            lfm3_mod._track_conv_state_decode_npu(
                conv_state_fb, cache_indices, track_mask, track_indices, batch_size=4
            )
        self.assertTrue(torch.equal(conv_state, conv_state_fb))
        self.assertTrue(torch.equal(conv_state[7], orig[2]))
        self.assertTrue(torch.equal(conv_state[0], orig[0]))
        self.assertTrue(torch.equal(conv_state[8], orig[8]))

    @unittest.skipUnless(_has_npu(), "Requires Ascend NPU")
    def test_short_conv_prefill_npu_varlen_and_pad_slot(self):
        import sglang.srt.models.lfm3 as lfm3_mod
        from sglang.srt.models.lfm3 import Lfm3ShortConv

        torch.manual_seed(13)
        D, K, pool = 256, 7, 8
        lens = [3, 6, 135, 0, 4]
        total_t = sum(lens)
        proj = torch.randn(total_t, 3 * D, dtype=torch.bfloat16, device="npu")
        w = torch.randn(D, K, dtype=torch.bfloat16, device="npu")
        conv_state = torch.randn(pool, K - 1, D, dtype=torch.bfloat16, device="npu")
        conv_state_fb = conv_state.clone()
        orig = conv_state.clone()
        qsl = torch.tensor([0, 3, 9, 144, 144, 148], dtype=torch.int32, device="npu")
        idxs = torch.tensor([1, 2, 3, 4, -1], dtype=torch.int64, device="npu")

        stub = SimpleNamespace(
            conv_kernel=K,
            hidden_size_per_partition=D,
            conv_weight=w,
            conv_bias=None,
        )
        with patch.object(lfm3_mod, "_use_triton_npu_conv", True):
            out = Lfm3ShortConv._conv_prefill_npu(stub, proj, conv_state, idxs, qsl)
        with patch.object(lfm3_mod, "_use_triton_npu_conv", False):
            out_fb = Lfm3ShortConv._conv_prefill_npu(
                stub, proj, conv_state_fb, idxs, qsl
            )

        # Reference check per sequence
        B_g, C_g, x = proj.chunk(3, dim=-1)
        Bx = (B_g * x).float()
        w_f = w.float().unsqueeze(1)
        ref_chunks = []
        starts = qsl.tolist()
        for i, slot in enumerate(idxs.tolist()):
            if starts[i] == starts[i + 1]:
                self.assertTrue(torch.equal(conv_state[slot], orig[slot]))
                continue
            seg = Bx[starts[i] : starts[i + 1]]
            st = torch.zeros(K - 1, D, device="npu") if slot < 0 else orig[slot].float()
            cat = torch.cat([st, seg], dim=0)
            y = F.conv1d(cat.transpose(0, 1).unsqueeze(0), w_f, groups=D)[0].transpose(
                0, 1
            )
            ref_chunks.append(y * C_g[starts[i] : starts[i + 1]].float())
            if slot >= 0:
                self.assertLess(
                    (conv_state[slot].float() - cat[-(K - 1) :]).abs().max().item(),
                    2e-2,
                )
        ref_out = torch.cat(ref_chunks, dim=0)
        torch.testing.assert_close(out.float(), ref_out, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out_fb.float(), ref_out, rtol=3e-2, atol=3e-2)
        self.assertTrue(torch.equal(conv_state[0], orig[0]))
        self.assertTrue(torch.equal(conv_state_fb[0], orig[0]))

    @unittest.skipUnless(_has_npu(), "Requires Ascend NPU")
    def test_fia_v2_swa_decode_tnd_matches_eager_reference(self):
        from sgl_kernel_npu.operators.attention.fused_infer_attention_score import (
            fused_infer_attention_score_v2,
        )

        torch.manual_seed(0)
        B, Hq, Hkv, D, page_size, W = 2, 16, 4, 128, 128, 255
        seq_lens = [593, 410]
        n_blocks = (max(seq_lens) + page_size - 1) // page_size
        q = torch.randn(B, Hq, D, dtype=torch.bfloat16, device="npu")
        k_cache = torch.randn(
            B * n_blocks, page_size, Hkv, D, dtype=torch.bfloat16, device="npu"
        )
        v_cache = torch.randn(
            B * n_blocks, page_size, Hkv, D, dtype=torch.bfloat16, device="npu"
        )
        bt = torch.arange(B * n_blocks, dtype=torch.int32, device="npu").view(
            B, n_blocks
        )
        scale = 1.0 / math.sqrt(D)
        fia_mask_i8 = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device="npu"), diagonal=1
        ).to(torch.int8)

        out, _ = fused_infer_attention_score_v2(
            q.contiguous(),
            k_cache.view(-1, page_size, Hkv * D).contiguous(),
            v_cache.view(-1, page_size, Hkv * D).contiguous(),
            num_query_heads=Hq,
            num_key_value_heads=Hkv,
            input_layout="TND",
            block_size=page_size,
            atten_mask=fia_mask_i8,
            sparse_mode=4,
            softmax_scale=scale,
            block_table=bt,
            actual_seq_qlen=list(range(1, B + 1)),
            actual_seq_kvlen=seq_lens,
            pre_tokens=W,
            next_tokens=0,
        )

        refs = []
        for b, sl in enumerate(seq_lens):
            kf = (
                k_cache[bt[b]]
                .reshape(-1, Hkv, D)[:sl]
                .repeat_interleave(Hq // Hkv, dim=1)
                .transpose(0, 1)
                .float()
            )
            vf = (
                v_cache[bt[b]]
                .reshape(-1, Hkv, D)[:sl]
                .repeat_interleave(Hq // Hkv, dim=1)
                .transpose(0, 1)
                .float()
            )
            scores = (
                torch.matmul(q[b].unsqueeze(1).float(), kf.transpose(-1, -2)) * scale
            )
            scores[:, :, : max(0, sl - 1 - W)] = float("-inf")
            refs.append(
                torch.matmul(torch.softmax(scores, dim=-1), vf)
                .squeeze(1)
                .to(torch.bfloat16)
            )
        ref = torch.stack(refs, dim=0)
        self.assertLess((out - ref).abs().max().item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
