"""Reference test for the gfx1250 FP8 extend attention kernels (Gluon CDNA5 and Triton)."""

import unittest

import torch

from sglang.kernels.ops.attention.muse_extend_gfx1250 import (
    muse_extend_attention_gfx1250,
    muse_extend_gfx1250_applies,
)
from sglang.srt.utils import is_hip


def _is_gfx1250() -> bool:
    if not (torch.cuda.is_available() and is_hip()):
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return "gfx1250" in arch


def _ref_extend(
    q, k_cache, v_cache, cu_q, seq_lens, block_table, qd, kd, vd, scale, window=0
):
    hq, d = q.shape[1], q.shape[2]
    hk = k_cache.shape[2]
    gqa = hq // hk
    page = k_cache.shape[1]
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    for s in range(seq_lens.numel()):
        qs, qe = int(cu_q[s]), int(cu_q[s + 1])
        ql = qe - qs
        sl = int(seq_lens[s])
        ctx = sl - ql
        n_pages = (sl + page - 1) // page
        pages = block_table[s, :n_pages].long()
        k = k_cache[pages].reshape(-1, hk, d)[:sl].float() * kd.float()
        v = v_cache[pages].reshape(-1, hk, d)[:sl].float() * vd.float()
        k = k.repeat_interleave(gqa, dim=1)
        v = v.repeat_interleave(gqa, dim=1)
        qf = q[qs:qe].float() * qd.float()
        scores = torch.einsum("qhd,khd->hqk", qf, k) * scale
        q_pos = torch.arange(ctx, sl, device=q.device)[:, None]
        k_pos = torch.arange(sl, device=q.device)[None, :]
        ok = k_pos <= q_pos
        if window > 0:
            ok = ok & (k_pos > q_pos - window)
        scores = scores.masked_fill(~ok[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o = torch.einsum("hqk,khd->qhd", probs, v)
        out[qs:qe] = o.to(torch.bfloat16)
    return out


class TestMuseExtendGfx1250(unittest.TestCase):
    @unittest.skipUnless(_is_gfx1250(), "gfx1250 only")
    def test_full_and_window_and_page128(self):
        torch.manual_seed(0)
        device = "cuda"
        hk, gqa, d = 2, 8, 64
        hq = hk * gqa
        scale = d**-0.5
        qd = torch.tensor([1.0], device=device, dtype=torch.float32)
        kd = torch.tensor([1.0], device=device, dtype=torch.float32)
        vd = torch.tensor([1.0], device=device, dtype=torch.float32)

        for q_len, ctx, page, window in [
            (256, 256, 16, 0),  # Gluon CDNA5 full-attention path
            (256, 256, 16, 127),  # Triton sliding-window path
            (128, 256, 128, 0),  # Triton PAGE > TILE (128 > 64) path
        ]:
            sl = ctx + q_len
            n_pages = (sl + page - 1) // page
            q = (
                torch.randn(q_len, hq, d, device=device, dtype=torch.bfloat16) * 0.5
            ).to(torch.float8_e4m3fn)
            k = (
                torch.randn(n_pages, page, hk, d, device=device, dtype=torch.bfloat16)
                * 0.5
            ).to(torch.float8_e4m3fn)
            v = (
                torch.randn(n_pages, page, hk, d, device=device, dtype=torch.bfloat16)
                * 0.5
            ).to(torch.float8_e4m3fn)
            self.assertTrue(muse_extend_gfx1250_applies(q, k))
            cu = torch.tensor([0, q_len], device=device, dtype=torch.int32)
            seq_lens = torch.tensor([sl], device=device, dtype=torch.int32)
            bt = torch.arange(n_pages, device=device, dtype=torch.int32).unsqueeze(0)
            out = torch.empty(q_len, hq, d, device=device, dtype=torch.bfloat16)
            muse_extend_attention_gfx1250(
                q, k, v, out, cu, seq_lens, bt, qd, kd, vd, scale, window=window
            )
            ref = _ref_extend(
                q, k, v, cu, seq_lens, bt, qd, kd, vd, scale, window=window
            )
            max_err = (out.float() - ref.float()).abs().max().item()
            self.assertLess(
                max_err,
                0.05,
                f"q={q_len} ctx={ctx} page={page} win={window}: max_err={max_err}",
            )


if __name__ == "__main__":
    unittest.main()
