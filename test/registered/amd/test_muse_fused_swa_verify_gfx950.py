"""Single-kernel fused SWA target-verify attention tests on gfx950 (MI35x)."""

import math
import os
import subprocess
import sys
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

_WINDOW = 2047
_SCALE = 1.0 / math.sqrt(64.0)
_EPS = 1e-5


def _pytorch_ref(
    q, k_cache, v_cache, block_table, seqused_k, k_scale, v_scale, gate, apply_ng
):
    device = q.device
    bs = seqused_k.numel()
    qh = q.shape[1]
    page_size = k_cache.shape[1]
    ks = k_scale.item() if k_scale is not None else 1.0
    vs = v_scale.item() if v_scale is not None else 1.0
    out = torch.empty_like(q)
    for b in range(bs):
        kvlen = int(seqused_k[b].item())
        ctx = kvlen - 8
        low = max(0, ctx - _WINDOW + 1)
        pos = torch.arange(low, kvlen, device=device)
        pages = block_table[b, pos // page_size].long()
        slots = (pos % page_size).long()
        kb = k_cache[pages, slots].bfloat16().float()
        vb = v_cache[pages, slots].bfloat16().float()
        qb = q[b * 8 : (b + 1) * 8].float()
        qpos = ctx + torch.arange(8, device=device)[:, None]
        kpos = pos[None, :]
        mask = (kpos <= qpos) & ((qpos - kpos) < _WINDOW)
        for h in range(qh):
            kv = h // 8
            scores = (qb[:, h, :] @ kb[:, kv, :].T) * (_SCALE * ks)
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            o_h = (probs @ vb[:, kv, :]) * vs
            out[b * 8 : (b + 1) * 8, h, :] = o_h.to(torch.bfloat16)
    if not apply_ng:
        return out
    x = out.float()
    rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + _EPS)
    x = x * rstd
    if gate is not None:
        g = gate.reshape(bs * 8, qh, 64).float()
        x = x * torch.sigmoid(g)
    return x.to(torch.bfloat16)


def _run_sglang_ref(
    q, k_cache, v_cache, cu_q, seqused_k, block_table, k_scale, v_scale, gate, apply_ng
):
    from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
    from sglang.kernels.ops.attention.muse_verify_balanced import (
        swa_verify_flydsl,
        use_flydsl_sliding,
    )
    from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
    from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
        verify_reduce_norm_gate,
    )

    device = q.device
    bs = seqused_k.numel()
    kvh = k_cache.shape[2]
    qh = q.shape[1]
    t = bs * 8
    kv_scale = max(1, kvh // 2)
    tmp_o = torch.empty((t, qh, 64), dtype=torch.bfloat16, device=device)
    if use_flydsl_sliding(bs, kvh):
        st = swa_verify_flydsl(
            q,
            k_cache,
            v_cache,
            tmp_o,
            seqused_k,
            block_table,
            _SCALE,
            k_scale,
            v_scale,
            window=_WINDOW,
            defer_reduce=apply_ng,
        )
    elif bs <= 8:
        st = swa_verify_splitkv(
            q,
            k_cache,
            v_cache,
            tmp_o,
            cu_q,
            8,
            seqused_k,
            None,
            _SCALE,
            True,
            (2046, 0),
            block_table,
            0.0,
            None,
            k_scale,
            v_scale,
            num_splits=16 // kv_scale,
            defer_reduce=apply_ng,
        )
    else:
        st = gqa_verify_splitkv(
            q,
            k_cache,
            v_cache,
            tmp_o,
            cu_q,
            seqused_k,
            block_table,
            _SCALE,
            _WINDOW,
            k_scale,
            v_scale,
            splits=(16 if bs <= 16 else 8) // kv_scale,
            bn=64,
            num_warps=4,
            num_stages=2,
            defer_reduce=apply_ng,
        )
    if apply_ng:
        g_view = gate.unsqueeze(1) if gate.ndim == 2 else gate
        return verify_reduce_norm_gate(
            (*st, v_scale), (t, qh * 64), torch.bfloat16, g_view, _EPS, None
        ).view(t, qh, 64)
    return st


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 (MI35x) only")
class TestMuseFusedSwaVerifyGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def _check_case(
        self,
        label,
        kvh,
        ps,
        seqlens,
        *,
        ks_v=0.43,
        vs_v=1.27,
        grouped_gate=False,
        noncontig_q=False,
        i64_seq=False,
        apply_ng=True,
        check_fp32=True,
    ):
        from sglang.kernels.ops.attention.muse_swa_verify_fused import (
            muse_swa_verify_fused,
        )

        dev = self.device
        bs = len(seqlens)
        qh = kvh * 8
        t = bs * 8
        max_seq = max(seqlens)
        max_pages = (max_seq + ps - 1) // ps + 2
        win_pages = (_WINDOW + 16 + ps - 1) // ps + 3
        total_pages = bs * win_pages + 4

        k_cache = torch.empty(
            (total_pages, ps, kvh, 64), dtype=torch.float8_e4m3fn, device=dev
        )
        v_cache = torch.empty(
            (total_pages, ps, kvh, 64), dtype=torch.float8_e4m3fn, device=dev
        )
        # Plant FP8 NaN (0x7F) in every unused slot to catch any out-of-bounds read.
        k_cache.view(torch.uint8).fill_(0x7F)
        v_cache.view(torch.uint8).fill_(0x7F)

        bt = torch.zeros((bs, max_pages), dtype=torch.int32, device=dev)
        nxt = 1
        for b, sl in enumerate(seqlens):
            low = max(0, sl - 8 - _WINDOW + 1)
            p_lo = low // ps
            p_hi = (sl - 1) // ps
            for p in range(p_lo, p_hi + 1):
                bt[b, p] = nxt
                v_s = max(0, low - p * ps)
                v_e = min(ps, sl - p * ps)
                k_cache[nxt, v_s:v_e] = (
                    torch.randn((v_e - v_s, kvh, 64), device=dev) * 0.5
                ).to(torch.float8_e4m3fn)
                v_cache[nxt, v_s:v_e] = (
                    torch.randn((v_e - v_s, kvh, 64), device=dev) * 0.5
                ).to(torch.float8_e4m3fn)
                nxt += 1

        if noncontig_q:
            qkv = (
                torch.randn(
                    (t, qh * 64 * 2 + kvh * 64 * 2), dtype=torch.bfloat16, device=dev
                )
                * 0.5
            )
            q = qkv[:, : qh * 64].view(t, qh, 64)
            gate = qkv[:, -qh * 64 :]
        else:
            q = torch.randn((t, qh, 64), dtype=torch.bfloat16, device=dev) * 0.5
            gate = torch.randn((t, qh * 64), dtype=torch.bfloat16, device=dev)
        if grouped_gate:
            g_raw = torch.randn(
                (t, 2, (qh // 2) * 64 + 64), dtype=torch.bfloat16, device=dev
            )
            gate = g_raw[:, :, : (qh // 2) * 64]

        seq_t = torch.tensor(
            seqlens, dtype=torch.int64 if i64_seq else torch.int32, device=dev
        )
        cu_q = torch.arange(0, (bs + 1) * 8, 8, dtype=torch.int32, device=dev)
        ks = (
            torch.tensor([ks_v], dtype=torch.float32, device=dev)
            if ks_v is not None
            else None
        )
        vs = (
            torch.tensor([vs_v], dtype=torch.float32, device=dev)
            if vs_v is not None
            else None
        )

        out = torch.empty((t, qh, 64), dtype=torch.bfloat16, device=dev)
        # Run twice back-to-back to verify the self-resetting cross-WG atomic workspace.
        for _ in range(2):
            muse_swa_verify_fused(
                q,
                k_cache,
                v_cache,
                out,
                seq_t,
                bt,
                _SCALE,
                ks,
                vs,
                window=_WINDOW,
                gate=gate if apply_ng else None,
                eps=_EPS,
                apply_norm_gate=apply_ng,
            )
        self.assertFalse(torch.isnan(out).any().item(), f"NaN in {label}")
        self.assertFalse(torch.isinf(out).any().item(), f"Inf in {label}")

        ref_sgl = _run_sglang_ref(
            q,
            k_cache,
            v_cache,
            cu_q,
            seq_t,
            bt,
            ks,
            vs,
            gate if apply_ng else None,
            apply_ng,
        )
        self.assertGreater(
            _cos_sim(out, ref_sgl), 0.9999, f"Low cosine vs SGLang ref in {label}"
        )

        if check_fp32:
            ref_f = _pytorch_ref(
                q,
                k_cache,
                v_cache,
                bt,
                seq_t,
                ks,
                vs,
                gate if apply_ng else None,
                apply_ng,
            )
            self.assertGreater(
                _cos_sim(out, ref_f), 0.9999, f"Low cosine vs FP32 ref in {label}"
            )

    def test_edge_seqlens_and_layouts(self):
        torch.manual_seed(42)
        edge_lens = (
            8,
            9,
            15,
            16,
            31,
            32,
            127,
            128,
            129,
            2046,
            2047,
            2048,
            2054,
            2055,
            2056,
            4096,
            65536,
            131072,
        )
        for sl in edge_lens:
            self._check_case(f"TP8 ps=16 sl={sl}", 2, 16, [sl])
            self._check_case(f"TP4 ps=128 sl={sl}", 4, 128, [sl])

        self._check_case("TP8 mixed", 2, 16, [8, 33, 2047, 2055, 50000, 110000])
        self._check_case("TP4 mixed", 4, 128, [8, 33, 2047, 2055, 50000, 110000])
        self._check_case(
            "TP4 grouped gate + noncontig Q",
            4,
            128,
            [2055, 4096, 16384, 32768],
            grouped_gate=True,
            noncontig_q=True,
        )
        self._check_case(
            "TP4 i64 seqused_k + None scales",
            4,
            128,
            [2047, 8192, 16384, 65536],
            ks_v=None,
            vs_v=None,
            i64_seq=True,
        )
        self._check_case(
            "TP8 standalone", 2, 16, [8, 2047, 2055, 16384], apply_ng=False
        )
        self._check_case(
            "TP4 standalone", 4, 128, [8, 2047, 2055, 16384], apply_ng=False
        )

    def test_batch_buckets(self):
        torch.manual_seed(123)
        for bs in (1, 2, 4, 8, 16):
            self._check_case(
                f"TP8 bs={bs}",
                2,
                16,
                [2055 + i * 73 for i in range(bs)],
                check_fp32=(bs <= 8),
            )
        for bs in (1, 4, 6, 8, 12, 16, 32, 48, 64, 80):
            self._check_case(
                f"TP4 bs={bs}",
                4,
                128,
                [2055 + i * 73 for i in range(bs)],
                check_fp32=(bs <= 8),
            )

    def test_dispatch_and_env_fallback(self):
        from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
            DEFERRAL as VERIFY_REDUCE_DEFERRAL,
        )
        from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
            FUSED_NORM_GATE_DONE,
            verify_reduce_norm_gate,
        )
        from sglang.srt.layers.attention.aiter_backend import _muse_verify_attention

        dev = self.device
        torch.manual_seed(7)
        bs, kvh, ps, sl = 8, 4, 128, 4096
        qh, t = kvh * 8, bs * 8
        max_pages = sl // ps + 2
        k_c = (torch.randn((bs * 20 + 4, ps, kvh, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        v_c = (torch.randn((bs * 20 + 4, ps, kvh, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        bt = torch.zeros((bs, max_pages), dtype=torch.int32, device=dev)
        cur = 1
        p_lo, p_hi = (sl - 8 - _WINDOW + 1) // ps, (sl - 1) // ps
        for b in range(bs):
            bt[b, p_lo : p_hi + 1] = torch.arange(
                cur, cur + p_hi - p_lo + 1, dtype=torch.int32, device=dev
            )
            cur += p_hi - p_lo + 1
        q = torch.randn((t, qh, 64), dtype=torch.bfloat16, device=dev) * 0.5
        gate = torch.randn((t, qh * 64), dtype=torch.bfloat16, device=dev)
        seq_t = torch.full((bs,), sl, dtype=torch.int32, device=dev)
        cu_q = torch.arange(0, (bs + 1) * 8, 8, dtype=torch.int32, device=dev)
        ks = torch.tensor([0.5], dtype=torch.float32, device=dev)
        vs = torch.tensor([1.0], dtype=torch.float32, device=dev)

        # Enabled ("swa_fused" in kernels)
        out_on = torch.empty((t, qh, 64), dtype=torch.bfloat16, device=dev)
        VERIFY_REDUCE_DEFERRAL.requested = True
        VERIFY_REDUCE_DEFERRAL.set_norm_gate(gate, _EPS, None, True)
        try:
            handled = _muse_verify_attention(
                q,
                k_c,
                v_c,
                out_on,
                cu_q,
                8,
                seq_t,
                seq_t,
                bt,
                _SCALE,
                (2046, 0),
                0.0,
                ks,
                vs,
                None,
                frozenset(("swa_fused", "swa_fly", "swa_splitkv", "swa_gqa")),
            )
        finally:
            VERIFY_REDUCE_DEFERRAL.clear_request()
        st_on = VERIFY_REDUCE_DEFERRAL.take()
        self.assertTrue(handled)
        self.assertIs(st_on, FUSED_NORM_GATE_DONE)

        # Disabled ("swa_fused" omitted, corresponding to SGLANG_ROCM_MUSE_FUSED_SWA_VERIFY=0)
        out_off = torch.empty((t, qh, 64), dtype=torch.bfloat16, device=dev)
        VERIFY_REDUCE_DEFERRAL.requested = True
        VERIFY_REDUCE_DEFERRAL.set_norm_gate(gate, _EPS, None, True)
        try:
            handled_off = _muse_verify_attention(
                q,
                k_c,
                v_c,
                out_off,
                cu_q,
                8,
                seq_t,
                seq_t,
                bt,
                _SCALE,
                (2046, 0),
                0.0,
                ks,
                vs,
                None,
                frozenset(("swa_fly", "swa_splitkv", "swa_gqa")),
            )
        finally:
            VERIFY_REDUCE_DEFERRAL.clear_request()
        st_off = VERIFY_REDUCE_DEFERRAL.take()
        self.assertTrue(handled_off)
        self.assertIsNotNone(st_off)
        self.assertIsNot(st_off, FUSED_NORM_GATE_DONE)
        out_off_final = verify_reduce_norm_gate(
            st_off, (t, qh * 64), torch.bfloat16, gate.unsqueeze(1), _EPS, None
        ).view(t, qh, 64)
        self.assertGreater(_cos_sim(out_on, out_off_final), 0.9999)

        # Verify sk < 8 (e.g. TP8 bs=2, kvh=2 -> sk=4) skips swa_fused and falls back cleanly.
        k_c2 = (torch.randn((2 * 20 + 4, 16, 2, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        v_c2 = (torch.randn((2 * 20 + 4, 16, 2, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        bt2 = torch.zeros((2, 4096 // 16 + 2), dtype=torch.int32, device=dev)
        q2 = torch.randn((16, 16, 64), dtype=torch.bfloat16, device=dev) * 0.5
        gate2 = torch.randn((16, 16 * 64), dtype=torch.bfloat16, device=dev)
        out2 = torch.empty((16, 16, 64), dtype=torch.bfloat16, device=dev)
        seq2 = torch.full((2,), 256, dtype=torch.int32, device=dev)
        cu_q2 = torch.arange(0, 24, 8, dtype=torch.int32, device=dev)
        VERIFY_REDUCE_DEFERRAL.requested = True
        VERIFY_REDUCE_DEFERRAL.set_norm_gate(gate2, _EPS, None, True)
        try:
            handled_small = _muse_verify_attention(
                q2,
                k_c2,
                v_c2,
                out2,
                cu_q2,
                8,
                seq2,
                seq2,
                bt2,
                _SCALE,
                (2046, 0),
                0.0,
                ks,
                vs,
                None,
                frozenset(("swa_fused", "swa_splitkv")),
            )
        finally:
            VERIFY_REDUCE_DEFERRAL.clear_request()
        st_small = VERIFY_REDUCE_DEFERRAL.take()
        self.assertTrue(handled_small)
        self.assertIsNot(st_small, FUSED_NORM_GATE_DONE)

        # Verify SGLANG_ROCM_MUSE_FUSED_SWA_VERIFY=0 env var reads False in a clean subprocess.
        env0 = os.environ.copy()
        env0["SGLANG_ROCM_MUSE_FUSED_SWA_VERIFY"] = "0"
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from sglang.srt.environ import envs; assert envs.SGLANG_ROCM_MUSE_FUSED_SWA_VERIFY.get() is False",
            ],
            env=env0,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
