"""Tests for VerifyMLA and WindowedVerifyMLA split-KV attention kernels."""

import unittest

import torch
from sglang.kernels.ops.attention.verify_mla import (
    VerifyMLA,
    verify_shared_kv_fwd,
)
from sglang.kernels.ops.attention.verify_mla_window import WindowedVerifyMLA
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-large-amd")


def _ref_verify_attention(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    is_causal: bool = True,
    sliding_window_size: int = -1,
) -> torch.Tensor:
    bs = qo_indptr.shape[0] - 1
    h_q = q_extend.shape[1]
    h_kv = k_extend.shape[1]
    group = h_q // h_kv
    device = q_extend.device
    out = torch.empty(
        (q_extend.shape[0], h_q, v_extend.shape[2]),
        dtype=torch.float32,
        device=device,
    )
    for b in range(bs):
        q0, q1 = int(qo_indptr[b]), int(qo_indptr[b + 1])
        k0, k1 = int(kv_indptr[b]), int(kv_indptr[b + 1])
        l_ext = q1 - q0
        seqlen = k1 - k0
        q_b = q_extend[q0:q1].float()
        ke_b = k_extend[q0:q1].float().repeat_interleave(group, dim=1)
        ve_b = v_extend[q0:q1].float().repeat_interleave(group, dim=1)
        if seqlen > 0:
            idx = kv_indices[k0:k1].long()
            kp_b = k_buffer[idx].float().repeat_interleave(group, dim=1)
            vp_b = v_buffer[idx].float().repeat_interleave(group, dim=1)
            k_all = torch.cat([kp_b, ke_b], dim=0)
            v_all = torch.cat([vp_b, ve_b], dim=0)
        else:
            k_all = ke_b
            v_all = ve_b
        scores = torch.einsum("lhd,khd->hlk", q_b, k_all) * sm_scale
        q_pos = seqlen + torch.arange(l_ext, device=device)[:, None]
        k_pos = torch.arange(seqlen + l_ext, device=device)[None, :]
        mask = torch.ones((l_ext, seqlen + l_ext), dtype=torch.bool, device=device)
        if is_causal:
            mask &= k_pos <= q_pos
        if sliding_window_size > 0:
            is_prefix = k_pos < seqlen
            mask &= (~is_prefix) | (k_pos >= q_pos - sliding_window_size)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[q0:q1] = torch.einsum("hlk,khd->lhd", probs, v_all)
    return out.to(q_extend.dtype)


class TestVerifyMLAEmptyPrefixAndWindow(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for Triton kernel tests")
        cls.device = "cuda"

    def _make_inputs(
        self, seqlens, l_ext, h_q, h_kv, head_dim, v_head_dim, seed=0
    ):
        torch.manual_seed(seed)
        bs = len(seqlens)
        total_q = bs * l_ext
        total_kv = sum(seqlens)
        buf_size = max(total_kv + 32, 64)
        q = torch.randn(
            total_q, h_q, head_dim, dtype=torch.bfloat16, device=self.device
        )
        ke = torch.randn(
            total_q, h_kv, head_dim, dtype=torch.bfloat16, device=self.device
        )
        ve = torch.randn(
            total_q, h_kv, v_head_dim, dtype=torch.bfloat16, device=self.device
        )
        kb = torch.randn(
            buf_size, h_kv, head_dim, dtype=torch.bfloat16, device=self.device
        )
        vb = torch.randn(
            buf_size, h_kv, v_head_dim, dtype=torch.bfloat16, device=self.device
        )
        qo_indptr = torch.arange(
            0, total_q + 1, l_ext, dtype=torch.int32, device=self.device
        )
        kv_indptr = torch.tensor(
            [0] + list(torch.tensor(seqlens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=self.device,
        )
        kv_indices = torch.randperm(buf_size, dtype=torch.int32, device=self.device)[
            :total_kv
        ]
        return q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices

    def test_verify_mla_mixed_empty_prefix(self):
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[0, 128], l_ext=4, h_q=16, h_kv=1, head_dim=128, v_head_dim=128
        )
        sm_scale = 128**-0.5
        out = torch.empty_like(q)
        ran = verify_shared_kv_fwd(
            q,
            ke,
            ve,
            out,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=sm_scale,
        )
        self.assertTrue(ran)
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices, sm_scale, is_causal=True
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_verify_mla_window_mixed_empty_prefix(self):
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[0, 256], l_ext=4, h_q=16, h_kv=1, head_dim=128, v_head_dim=128
        )
        sm_scale = 128**-0.5
        out = torch.empty_like(q)
        ran = verify_shared_kv_fwd(
            q,
            ke,
            ve,
            out,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            4,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=64,
            allow_sliding_window=True,
        )
        self.assertTrue(ran)
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=False,
            sliding_window_size=64,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_verify_mla_sliding_window_empty_split_with_stale_nan(self):
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[256], l_ext=4, h_q=16, h_kv=1, head_dim=128, v_head_dim=128, seed=1
        )
        sm_scale = 128**-0.5
        vmla = VerifyMLA(
            max_bs=1,
            h_q=16,
            head_dim=128,
            v_head_dim=128,
            l_ext=4,
            device=self.device,
            kv_group_num=16,
        )
        vmla.att_out.fill_(float("nan"))
        vmla.att_lse.fill_(float("nan"))
        out = vmla(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=True,
            sliding_window_size=64,
        )
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=True,
            sliding_window_size=64,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_verify_mla_window_empty_prefix_with_stale_nan(self):
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[0], l_ext=7, h_q=16, h_kv=1, head_dim=128, v_head_dim=128, seed=2
        )
        sm_scale = 128**-0.5
        wvmla = WindowedVerifyMLA(
            max_bs=1,
            h_q=16,
            head_dim=128,
            v_head_dim=128,
            l_ext=7,
            device=self.device,
            kv_group_num=16,
        )
        wvmla.att_out.fill_(float("nan"))
        wvmla.att_lse.fill_(float("nan"))
        out = wvmla(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=False,
            sliding_window_size=64,
        )
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=False,
            sliding_window_size=64,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_verify_mla_absorbed_mla_and_gqa_mixed_empty_prefix(self):
        # Absorbed MLA (D=576, Dv=512)
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[0, 192], l_ext=4, h_q=4, h_kv=1, head_dim=576, v_head_dim=512, seed=3
        )
        sm_scale = 576**-0.5
        out = torch.empty((q.shape[0], 4, 512), dtype=q.dtype, device=self.device)
        ran = verify_shared_kv_fwd(
            q,
            ke,
            ve,
            out,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=sm_scale,
        )
        self.assertTrue(ran)
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices, sm_scale, is_causal=True
        )
        torch.testing.assert_close(out, expected, atol=3e-2, rtol=2e-2)

        # GQA (h_q=16, h_kv=4) with WindowedVerifyMLA
        q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices = self._make_inputs(
            seqlens=[192, 0], l_ext=5, h_q=16, h_kv=4, head_dim=128, v_head_dim=128, seed=4
        )
        sm_scale = 128**-0.5
        out = torch.empty_like(q)
        ran = verify_shared_kv_fwd(
            q,
            ke,
            ve,
            out,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            5,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=64,
            allow_sliding_window=True,
        )
        self.assertTrue(ran)
        self.assertTrue(torch.isfinite(out).all())
        expected = _ref_verify_attention(
            q,
            ke,
            ve,
            kb,
            vb,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            is_causal=False,
            sliding_window_size=64,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_combine_stage2_masks_nan_in_empty_active_split(self):
        # Directly invoke stage-2 combiners with split 0 holding LSE=-inf and
        # Att_Out=NaN while split 1 holds a finite partial, ensuring both
        # combiners mask Att_Out loads by lse > -inf instead of computing NaN * 0.
        q, ke, ve, _, _, qo_indptr, kv_indptr, _ = self._make_inputs(
            seqlens=[128], l_ext=4, h_q=16, h_kv=1, head_dim=128, v_head_dim=128, seed=5
        )
        sm_scale = 128**-0.5
        for cls, is_causal in ((VerifyMLA, True), (WindowedVerifyMLA, False)):
            vk = cls(
                max_bs=1,
                h_q=16,
                head_dim=128,
                v_head_dim=128,
                l_ext=4,
                device=self.device,
                kv_group_num=16,
            )
            num_splits = 2
            vk.att_out.zero_()
            vk.att_lse.fill_(float("-inf"))
            # Split 0: inactive/empty (LSE = -inf) but poisoned with NaN in Att_Out.
            vk.att_out[0, :, 0, :4, :].fill_(float("nan"))
            # Split 1: finite partial matching a single prefix key equal to ve[0].
            vk.att_out[0, :, 1, :4, :] = ve[:4].transpose(0, 1).expand(16, 4, 128)
            vk.att_lse[0, :, 1, :4].fill_(0.0)
            out = torch.empty_like(q)
            vk._run_combine_kernel(
                1,
                num_splits,
                q,
                ke,
                ve,
                out,
                qo_indptr,
                kv_indptr,
                sm_scale,
                is_causal=is_causal,
            )
            self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
