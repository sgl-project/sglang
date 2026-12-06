"""Regression tests for online-softmax running-max handling in
swa_verify_splitkv and gqa_verify_splitkv under sliding-window masking.
"""

import unittest

import torch
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-large-amd")


def _reference_verify_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    scale: float,
    window: int,
    q_descale: torch.Tensor | None = None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 causal + left-window attention reference over paged KV cache."""
    num_seqs = seqused_k.numel()
    qlen = q.shape[0] // num_seqs
    hq = q.shape[1]
    hk = k.shape[2]
    gqa = hq // hk
    out = torch.empty_like(q, dtype=torch.float32)

    q_scale = float(q_descale.item()) if q_descale is not None else 1.0
    k_scale = float(k_descale.item()) if k_descale is not None else 1.0
    v_scale = float(v_descale.item()) if v_descale is not None else 1.0

    for seq in range(num_seqs):
        kvlen = int(seqused_k[seq].item())
        context = kvlen - qlen
        pages = block_table[seq].long()
        k_seq = k[pages].reshape(-1, hk, k.shape[-1])[:kvlen].float()
        v_seq = v[pages].reshape(-1, hk, v.shape[-1])[:kvlen].float()
        k_rep = k_seq.repeat_interleave(gqa, dim=1)
        v_rep = v_seq.repeat_interleave(gqa, dim=1)

        q_seq = q[seq * qlen : (seq + 1) * qlen].float()
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_rep) * (scale * q_scale * k_scale)
        q_pos = context + torch.arange(qlen, device=q.device)
        k_pos = torch.arange(kvlen, device=q.device)
        valid = k_pos[None, :] <= q_pos[:, None]
        if window > 0:
            valid = valid & ((q_pos[:, None] - k_pos[None, :]) < window)
        scores = scores.masked_fill(~valid[None], float("-inf"))
        probs = scores.softmax(dim=-1)
        out[seq * qlen : (seq + 1) * qlen] = (
            torch.einsum("hqk,khd->qhd", probs, v_rep) * v_scale
        )
    return out


class TestVerifySplitKVSlidingWindow(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for Triton kernel tests")
        if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
            raise unittest.SkipTest("FP8 E4M3FN Triton conversion requires SM89+ on CUDA")
        cls.device = "cuda"

    def _build_all_masked_first_tile_inputs(self):
        # qlen=8, kvlen=2117, window=2047 -> context=2109 -> low = 2109 - 2047 + 1 = 63.
        # With BN=64, tile 0 covers only key 63, which is inside qrel=0's window
        # (2109 - 63 = 2046 < 2047) and completely masked out for qrel=1..7.
        # Split 0's remaining keys (64..1087) carry higher logits (-256, V=+3.0)
        # than split 1's keys (1088..2116, logits -512, V=-3.0). Clamping the
        # running max from -inf to 0.0 on tile 0 drops split 0 entirely for later
        # queries, yielding 0.0 (splits=1) or -3.0 (splits=2) instead of +3.0.
        qlen, kvlen, page, hk, hq, d = 8, 2117, 16, 2, 16, 64
        num_pages = (kvlen + page - 1) // page

        q = torch.full((qlen, hq, d), 8.0, dtype=torch.bfloat16, device=self.device)
        k = torch.full(
            (num_pages, page, hk, d),
            -8.0,
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        v = torch.full(
            (num_pages, page, hk, d),
            -3.0,
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        k[4:68] = torch.tensor(-4.0, dtype=torch.float8_e4m3fn, device=self.device)
        v[4:68] = torch.tensor(3.0, dtype=torch.float8_e4m3fn, device=self.device)

        cu_q = torch.tensor([0, qlen], dtype=torch.int32, device=self.device)
        seq_k = torch.tensor([kvlen], dtype=torch.int32, device=self.device)
        bt = torch.arange(num_pages, dtype=torch.int32, device=self.device).view(
            1, num_pages
        )
        return q, k, v, cu_q, seq_k, bt, d**-0.5

    def test_swa_verify_splitkv_all_masked_first_tile_negative_logits(self):
        from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv

        q, k, v, cu_q, seq_k, bt, scale = self._build_all_masked_first_tile_inputs()
        for num_splits in (2, 4, 8):
            with self.subTest(num_splits=num_splits):
                out = torch.empty_like(q)
                swa_verify_splitkv(
                    q,
                    k,
                    v,
                    out,
                    cu_q,
                    8,
                    seq_k,
                    int(seq_k.max().item()),
                    scale,
                    True,
                    (2046, 0),
                    bt,
                    0.0,
                    None,
                    None,
                    None,
                    num_splits=num_splits,
                )
                torch.testing.assert_close(
                    out.float().cpu(),
                    torch.full_like(out.float().cpu(), 3.0),
                    atol=1e-2,
                    rtol=1e-2,
                )

        # Also verify deferred-reduction state on split 0 keeps valid denom and negative max.
        _, maximum, denom = swa_verify_splitkv(
            q,
            k,
            v,
            torch.empty_like(q),
            cu_q,
            8,
            seq_k,
            int(seq_k.max().item()),
            scale,
            True,
            (2046, 0),
            bt,
            0.0,
            None,
            None,
            None,
            num_splits=2,
            defer_reduce=True,
        )
        self.assertTrue((denom[:, :, 0] > 0).all())
        self.assertTrue((maximum[:, :, 0] < -100.0).all())

    def test_gqa_verify_splitkv_all_masked_first_tile_negative_logits(self):
        from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv

        q, k, v, cu_q, seq_k, bt, scale = self._build_all_masked_first_tile_inputs()
        for splits in (1, 2, 4):
            with self.subTest(splits=splits):
                out = torch.empty_like(q)
                gqa_verify_splitkv(
                    q,
                    k,
                    v,
                    out,
                    cu_q,
                    seq_k,
                    bt,
                    scale,
                    2047,
                    None,
                    None,
                    splits=splits,
                )
                torch.testing.assert_close(
                    out.float().cpu(),
                    torch.full_like(out.float().cpu(), 3.0),
                    atol=1e-2,
                    rtol=1e-2,
                )

        # Also verify deferred-reduction state on split 0 keeps valid denom and negative max.
        _, maximum, denom = gqa_verify_splitkv(
            q,
            k,
            v,
            torch.empty_like(q),
            cu_q,
            seq_k,
            bt,
            scale,
            2047,
            None,
            None,
            splits=2,
            defer_reduce=True,
        )
        self.assertTrue((denom[:, :, 0] > 0).all())
        self.assertTrue((maximum[:, :, 0] < -100.0).all())

    def test_swa_and_gqa_verify_splitkv_random_parity(self):
        from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
        from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv

        torch.manual_seed(42)
        qlen, page, hk, hq, d = 8, 16, 2, 16, 64
        scale = d**-0.5

        for kvlen in (2117, 2500):
            num_pages = (kvlen + page - 1) // page
            # Shift Q and K oppositely so scores are strongly negative while varied.
            q = (
                torch.randn(qlen, hq, d, dtype=torch.bfloat16, device=self.device) * 0.5
                + 2.0
            )
            k = (
                torch.randn(
                    num_pages, page, hk, d, dtype=torch.float32, device=self.device
                )
                * 0.5
                - 2.0
            ).to(torch.float8_e4m3fn)
            v = (
                torch.randn(
                    num_pages, page, hk, d, dtype=torch.float32, device=self.device
                )
                * 0.5
            ).to(torch.float8_e4m3fn)
            cu_q = torch.tensor([0, qlen], dtype=torch.int32, device=self.device)
            seq_k = torch.tensor([kvlen], dtype=torch.int32, device=self.device)
            bt = torch.arange(num_pages, dtype=torch.int32, device=self.device).view(
                1, num_pages
            )
            k_descale = torch.tensor(0.5, dtype=torch.float32, device=self.device)
            v_descale = torch.tensor(0.75, dtype=torch.float32, device=self.device)

            ref_swa = _reference_verify_attention(
                q,
                k,
                v,
                bt,
                seq_k,
                scale,
                2047,
                k_descale=k_descale,
                v_descale=v_descale,
            )

            with self.subTest(kernel="swa_verify_splitkv", kvlen=kvlen):
                out_swa = torch.empty_like(q)
                swa_verify_splitkv(
                    q,
                    k,
                    v,
                    out_swa,
                    cu_q,
                    qlen,
                    seq_k,
                    kvlen,
                    scale,
                    True,
                    (2046, 0),
                    bt,
                    0.0,
                    None,
                    k_descale,
                    v_descale,
                    num_splits=2,
                )
                torch.testing.assert_close(
                    out_swa.float().cpu(), ref_swa.cpu(), atol=2e-2, rtol=2e-2
                )

            for window, splits in ((2047, 1), (2047, 2), (0, 2)):
                with self.subTest(
                    kernel="gqa_verify_splitkv",
                    kvlen=kvlen,
                    window=window,
                    splits=splits,
                ):
                    ref_gqa = (
                        ref_swa
                        if window == 2047
                        else _reference_verify_attention(
                            q,
                            k,
                            v,
                            bt,
                            seq_k,
                            scale,
                            0,
                            k_descale=k_descale,
                            v_descale=v_descale,
                        )
                    )
                    out_gqa = torch.empty_like(q)
                    gqa_verify_splitkv(
                        q,
                        k,
                        v,
                        out_gqa,
                        cu_q,
                        seq_k,
                        bt,
                        scale,
                        window,
                        k_descale,
                        v_descale,
                        splits=splits,
                    )
                    torch.testing.assert_close(
                        out_gqa.float().cpu(), ref_gqa.cpu(), atol=2e-2, rtol=2e-2
                    )


if __name__ == "__main__":
    unittest.main()
