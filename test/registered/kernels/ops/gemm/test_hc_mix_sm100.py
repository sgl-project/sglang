"""Unit, parity, CUDA-graph, and live-reload tests for SM100 tcgen05 HC kernels."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import hc_mix_sm100 as hc_sm100
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _fake_arch(is_sm10: bool = True, minor: int = 3, num_sms: int = 148):
    return SimpleNamespace(
        is_sm=lambda major, m=None: is_sm10 and major == 10 and (m is None or m == minor),
        num_sms=num_sms,
    )


def _ref_hc_mix(
    x_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int = 4,
    hidden_size: int = 2560,
):
    down = F.linear(x_normed, w_down)
    lowrank = F.silu(down / hc_count)
    up = F.linear(lowrank, w_up)
    gate = torch.sigmoid(up).unflatten(-1, (hc_count, hidden_size))
    out = (gate * x_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    inject = (
        F.linear(x_normed.float(), w_inject.float()) if w_inject is not None else None
    )
    return out, inject


def _ref_hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float = 1e-6,
    hc_count: int = 4,
    hidden_size: int = 2560,
):
    r = residual.unflatten(-1, (hc_count, hidden_size))
    a = 2.0 * torch.sigmoid(inject_logits.float() / hc_count)
    out_r = (
        (r.float() + block_output.float().unsqueeze(-2) * a.unsqueeze(-1))
        .to(torch.bfloat16)
        .flatten(-2)
    )
    if norm_weight is None:
        return out_r, None
    x_g = out_r.float().unflatten(-1, (hc_count, hidden_size))
    var = x_g.pow(2).mean(dim=-1, keepdim=True)
    x_n = (x_g * torch.rsqrt(var + eps)).flatten(-2)
    out_n = (x_n * (1.0 + norm_weight.float())).to(torch.bfloat16)
    return out_r, out_n


def _make_gated_residual(
    device: torch.device,
    *,
    hc_count: int = 4,
    hidden_size: int = 2560,
    lowrank: int = 320,
    use_combine: bool = True,
    hc_per_branch_norm: bool = True,
    mtp_hc: bool = False,
    role: str | None = None,
) -> GatedResidual:
    cfg = HyperConnectionConfig(
        hc_count=hc_count,
        hidden_size=hidden_size,
        params_dtype=torch.bfloat16,
        mtp_hc=mtp_hc,
        hc_lowrank=lowrank,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=hc_per_branch_norm,
    )
    gr = GatedResidual(cfg, use_mix=True, use_combine=use_combine, role=role).to(
        device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        gr.hc_norm.weight.normal_(0.0, 0.1)
        gr.input_mix_weight_down.weight.normal_(0.0, 0.02)
        gr.input_mix_weight_up.weight.normal_(0.0, 0.05)
        if gr.block_inject_weight is not None:
            gr.block_inject_weight.weight.normal_(0.0, 0.02)
    return gr


class TestHcMixSm100Gating(CustomTestCase):
    """Hardware, shape, dtype, packing, and deterministic-mode gating checks."""

    def test_deterministic_mode_bypasses_sm100_hc_mix(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        x = torch.randn((64, 10240), dtype=torch.bfloat16, device=device)
        w_down = torch.randn((320, 10240), dtype=torch.bfloat16, device=device)
        w_up = torch.randn((10240, 320), dtype=torch.bfloat16, device=device)
        with (
            patch.object(hc_sm100, "current_arch", return_value=_fake_arch(True)),
            patch.object(
                hc_sm100, "is_batch_invariant_mode_enabled", return_value=True
            ),
        ):
            self.assertFalse(hc_sm100.hc_mix_sm100_supported(x, w_down, w_up, 4, 2560))

    def test_gating_validates_arch_shapes_and_smem_cap(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        x = torch.randn((64, 10240), dtype=torch.bfloat16, device=device)
        w_down = torch.randn((320, 10240), dtype=torch.bfloat16, device=device)
        w_up = torch.randn((10240, 320), dtype=torch.bfloat16, device=device)
        w_inj = torch.randn((4, 10240), dtype=torch.bfloat16, device=device)

        with (
            patch.object(hc_sm100, "current_arch", return_value=_fake_arch(True)),
            patch.object(
                hc_sm100, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertTrue(
                hc_sm100.hc_mix_sm100_supported(x, w_down, w_up, 4, 2560, w_inj)
            )
            # MTP hc_count=5 must fall back.
            x_mtp = torch.randn((64, 12800), dtype=torch.bfloat16, device=device)
            w_d_mtp = torch.randn((320, 12800), dtype=torch.bfloat16, device=device)
            w_u_mtp = torch.randn((12800, 320), dtype=torch.bfloat16, device=device)
            self.assertFalse(
                hc_sm100.hc_mix_sm100_supported(x_mtp, w_d_mtp, w_u_mtp, 5, 2560)
            )
            # lowrank > 320 exceeds 227 KiB SMEM cap (k_chunks > 5).
            w_d_big = torch.randn((384, 10240), dtype=torch.bfloat16, device=device)
            w_u_big = torch.randn((10240, 384), dtype=torch.bfloat16, device=device)
            self.assertFalse(
                hc_sm100.hc_mix_sm100_supported(x, w_d_big, w_u_big, 4, 2560)
            )
            # Mismatched w_up / w_inject shapes must be rejected.
            self.assertFalse(
                hc_sm100.hc_mix_sm100_supported(x, w_down, w_up[:5120], 4, 2560)
            )
            self.assertFalse(
                hc_sm100.hc_mix_sm100_supported(x, w_down, w_up, 4, 2560, w_inj[:2])
            )

        # Non-SM100/103 hardware (including SM107) must be rejected.
        for bad_arch in (_fake_arch(False), _fake_arch(True, minor=7)):
            with (
                patch.object(hc_sm100, "current_arch", return_value=bad_arch),
                patch.object(
                    hc_sm100, "is_batch_invariant_mode_enabled", return_value=False
                ),
            ):
                self.assertFalse(
                    hc_sm100.hc_mix_sm100_supported(x, w_down, w_up, 4, 2560)
                )

    def test_pack_weights_in_place_preserves_data_ptr(self):
        torch.manual_seed(0)
        hc, hs, lowrank = 4, 512, 64
        k = hc * hs
        w_down = torch.randn((lowrank, k), dtype=torch.bfloat16)
        w_inj = torch.randn((hc, k), dtype=torch.bfloat16)
        w_up = torch.randn((k, lowrank), dtype=torch.bfloat16)

        p_down = hc_sm100.pack_hc_down_inject_weight(w_down, w_inj)
        p_up = hc_sm100.pack_hc_up_interleaved_weight(w_up, hc)
        ptr_down = p_down.data_ptr()
        ptr_up = p_up.data_ptr()

        w_down2 = torch.randn_like(w_down)
        w_inj2 = torch.randn_like(w_inj)
        w_up2 = torch.randn_like(w_up)

        p_down2 = hc_sm100.pack_hc_down_inject_weight(w_down2, w_inj2, out=p_down)
        p_up2 = hc_sm100.pack_hc_up_interleaved_weight(w_up2, hc, out=p_up)
        self.assertIs(p_down2, p_down)
        self.assertIs(p_up2, p_up)
        self.assertEqual(p_down2.data_ptr(), ptr_down)
        self.assertEqual(p_up2.data_ptr(), ptr_up)
        self.assertTrue(torch.equal(p_down2[:lowrank], w_down2))
        self.assertTrue(torch.equal(p_down2[lowrank : lowrank + hc], w_inj2))
        self.assertEqual(p_down2[lowrank + hc :].abs().sum().item(), 0.0)
        ref_up2 = w_up2.view(hc, hs, lowrank).transpose(0, 1).contiguous().view(k, -1)
        self.assertTrue(torch.equal(p_up2, ref_up2))

        # Refreshing with w_inject=None must zero the former inject rows in place.
        p_down3 = hc_sm100.pack_hc_down_inject_weight(w_down2, None, out=p_down)
        self.assertIs(p_down3, p_down)
        self.assertEqual(p_down3.data_ptr(), ptr_down)
        self.assertEqual(p_down3[lowrank:].abs().sum().item(), 0.0)


class TestHcMixSm100Cuda(CustomTestCase):
    """Numerical parity, CUDA graph replay, and live-weight-reload tests on SM100+."""

    def _require_sm100(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest("Blackwell SM100/SM103 required")

    def test_parity_across_decode_and_prefill_shapes(self):
        self._require_sm100()
        torch.manual_seed(42)
        device = torch.device("cuda")
        hc, hs, lowrank = 4, 2560, 320
        k = hc * hs

        w_down = (
            torch.randn((lowrank, k), dtype=torch.bfloat16, device=device) * 0.02
        ).contiguous()
        w_up = (
            torch.randn((k, lowrank), dtype=torch.bfloat16, device=device) * 0.05
        ).contiguous()
        w_inject = (
            torch.randn((hc, k), dtype=torch.bfloat16, device=device) * 0.02
        ).contiguous()
        w_down_packed = hc_sm100.pack_hc_down_inject_weight(w_down, w_inject)
        w_up_interleaved = hc_sm100.pack_hc_up_interleaved_weight(w_up, hc)

        # Cover M=0, M=1, CTA_M=64 boundaries (63/64/65), up-prefill switch
        # (192/193), split-K switch (4096/4097), down-prefill BM=128 switch
        # (9472/9473), and 16k prefill.
        shapes = (
            0,
            1,
            9,
            16,
            25,
            32,
            48,
            63,
            64,
            65,
            128,
            192,
            193,
            240,
            256,
            512,
            1024,
            4096,
            4097,
            8243,
            9472,
            9473,
            16640,
        )
        for m in shapes:
            with self.subTest(m=m):
                x = (
                    torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
                ).contiguous()
                out, inj = hc_sm100.hc_mix_sm100(
                    x,
                    w_down_packed,
                    w_up_interleaved,
                    lowrank=lowrank,
                    hc_count=hc,
                    hidden_size=hs,
                    compute_inject_logits=True,
                )
                self.assertEqual(out.shape, (m, hs))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertIsNotNone(inj)
                self.assertEqual(inj.shape, (m, hc))
                self.assertEqual(inj.dtype, torch.float32)
                if m == 0:
                    continue

                ref_out, ref_inj = _ref_hc_mix(x, w_down, w_up, w_inject, hc, hs)
                self.assertTrue(torch.isfinite(out).all().item())
                self.assertTrue(torch.isfinite(inj).all().item())
                out_diff = (out.float() - ref_out.float()).abs()
                inj_diff = (inj - ref_inj).abs()
                self.assertLess(out_diff.max().item(), 0.03)
                self.assertLess(out_diff.mean().item(), 0.002)
                self.assertLess(inj_diff.max().item(), 0.08)

    def test_no_inject_logits_and_use_combine_false(self):
        self._require_sm100()
        torch.manual_seed(19)
        device = torch.device("cuda")
        hc, hs, lowrank = 4, 2560, 320
        k = hc * hs

        w_down = (
            torch.randn((lowrank, k), dtype=torch.bfloat16, device=device) * 0.02
        ).contiguous()
        w_up = (
            torch.randn((k, lowrank), dtype=torch.bfloat16, device=device) * 0.05
        ).contiguous()
        w_down_packed = hc_sm100.pack_hc_down_inject_weight(w_down, None)
        w_up_interleaved = hc_sm100.pack_hc_up_interleaved_weight(w_up, hc)

        for m in (0, 1, 63, 65, 192, 193, 4097):
            with self.subTest(m=m):
                x = (
                    torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
                ).contiguous()
                out, inj = hc_sm100.hc_mix_sm100(
                    x,
                    w_down_packed,
                    w_up_interleaved,
                    lowrank=lowrank,
                    hc_count=hc,
                    hidden_size=hs,
                    compute_inject_logits=False,
                )
                self.assertEqual(out.shape, (m, hs))
                self.assertIsNone(inj)
                if m > 0:
                    ref_out, _ = _ref_hc_mix(x, w_down, w_up, None, hc, hs)
                    self.assertLess(
                        (out.float() - ref_out.float()).abs().max().item(), 0.03
                    )

        # GatedResidual with use_combine=False (final hyper_connection_mixer).
        gr = _make_gated_residual(device, use_combine=False)
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        x = torch.randn((193, k), dtype=torch.bfloat16, device=device) * 0.5
        mixed, residuals = gr.mix(x)
        self.assertIsNone(residuals[2])
        ref_mix, _ = _ref_hc_mix(
            gr.hc_norm(x),
            gr.input_mix_weight_down.weight,
            gr.input_mix_weight_up.weight,
            None,
        )
        self.assertLess((mixed.float() - ref_mix.float()).abs().max().item(), 0.03)

    def test_hc_per_branch_norm_false_and_mtp_fallback(self):
        self._require_sm100()
        torch.manual_seed(31)
        device = torch.device("cuda")
        hs = 2560

        # hc_per_branch_norm=False: norm weight has shape [H], group_size=None.
        gr_shared = _make_gated_residual(device, hc_per_branch_norm=False)
        x4 = torch.randn((193, 4 * hs), dtype=torch.bfloat16, device=device) * 0.5
        y = torch.randn((193, hs), dtype=torch.bfloat16, device=device) * 0.5
        mixed, res = gr_shared.mix(x4)
        self.assertIsNotNone(res[2])
        out_r, out_n = gr_shared.combine_and_normalize(y, res, gr_shared.hc_norm)
        # Shared norm weight [H] does not match per-branch [4*H], so fused norm skips.
        self.assertIsNone(out_n)
        x_norm_ref = gr_shared.hc_norm(x4.unflatten(-1, (4, hs))).flatten(-2)
        ref_mix, ref_inj = _ref_hc_mix(
            x_norm_ref,
            gr_shared.input_mix_weight_down.weight,
            gr_shared.input_mix_weight_up.weight,
            gr_shared.block_inject_weight.weight,
        )
        ref_r, _ = _ref_hc_combine_norm(y, x4, ref_inj, None)
        self.assertLess((mixed.float() - ref_mix.float()).abs().max().item(), 0.03)
        self.assertLess((out_r.float() - ref_r.float()).abs().max().item(), 0.03)

        # MTP hc_count=5 must fall back cleanly without touching SM100 kernels.
        gr_mtp = _make_gated_residual(device, mtp_hc=True, role="mtp")
        self.assertEqual(gr_mtp.hc_count, 5)
        self.assertFalse(gr_mtp.prepare_sm100_hc_weights(force=True))
        x5 = torch.randn((64, 5 * hs), dtype=torch.bfloat16, device=device) * 0.5
        y5 = torch.randn((64, hs), dtype=torch.bfloat16, device=device) * 0.5
        mixed5, res5 = gr_mtp.mix(x5)
        self.assertIsNone(res5[2])
        out_r5 = gr_mtp.combine(y5, res5)
        x5_norm = gr_mtp.hc_norm(x5)
        ref_mix5, ref_inj5 = _ref_hc_mix(
            x5_norm,
            gr_mtp.input_mix_weight_down.weight,
            gr_mtp.input_mix_weight_up.weight,
            gr_mtp.block_inject_weight.weight,
            hc_count=5,
            hidden_size=hs,
        )
        ref_r5, _ = _ref_hc_combine_norm(
            y5, x5, ref_inj5, None, hc_count=5, hidden_size=hs
        )
        self.assertLess((mixed5.float() - ref_mix5.float()).abs().max().item(), 0.03)
        self.assertLess((out_r5.float() - ref_r5.float()).abs().max().item(), 0.03)

    def test_inference_mode_and_no_lazy_alloc_in_capture(self):
        self._require_sm100()
        torch.manual_seed(43)
        device = torch.device("cuda")

        gr = _make_gated_residual(device)
        next_norm = GroupedGemmaRMSNorm(4 * 2560, eps=1e-6, group_size=2560).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            next_norm.weight.normal_(0.0, 0.1)

        with torch.inference_mode():
            # Replace weights with true inference tensors (no ._version counter).
            gr.input_mix_weight_down.weight = torch.nn.Parameter(
                torch.randn((320, 10240), dtype=torch.bfloat16, device=device) * 0.02,
                requires_grad=False,
            )
            gr.input_mix_weight_up.weight = torch.nn.Parameter(
                torch.randn((10240, 320), dtype=torch.bfloat16, device=device) * 0.05,
                requires_grad=False,
            )
            gr.block_inject_weight.weight = torch.nn.Parameter(
                torch.randn((4, 10240), dtype=torch.bfloat16, device=device) * 0.02,
                requires_grad=False,
            )
            self.assertTrue(gr.input_mix_weight_down.weight.is_inference())
            x = torch.randn((193, 10240), dtype=torch.bfloat16, device=device) * 0.5
            y = torch.randn((193, 2560), dtype=torch.bfloat16, device=device) * 0.5
            mixed, res = gr.mix(x)
            out_r, out_n = gr.combine_and_normalize(y, res, next_norm)
            ref_mix, ref_inj = _ref_hc_mix(
                gr.hc_norm(x),
                gr.input_mix_weight_down.weight,
                gr.input_mix_weight_up.weight,
                gr.block_inject_weight.weight,
            )
            ref_r, ref_n = _ref_hc_combine_norm(y, x, ref_inj, next_norm.weight)
            self.assertLess((mixed.float() - ref_mix.float()).abs().max().item(), 0.03)
            self.assertLess((out_r.float() - ref_r.float()).abs().max().item(), 0.03)
            self.assertLess((out_n.float() - ref_n.float()).abs().max().item(), 0.04)

        # Packed buffers must not be inference tensors, so post-load refresh works
        # in place outside inference_mode with identical data_ptr().
        self.assertIsNotNone(gr._sm100_w_down_packed)
        self.assertIsNotNone(gr._sm100_w_up_interleaved)
        self.assertFalse(gr._sm100_w_down_packed.is_inference())
        self.assertFalse(gr._sm100_w_up_interleaved.is_inference())
        down_ptr = gr._sm100_w_down_packed.data_ptr()
        up_ptr = gr._sm100_w_up_interleaved.data_ptr()
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)

        # Unprepared GatedResidual must not allocate persistent cache during capture.
        gr_fresh = _make_gated_residual(device)
        x_cap = torch.randn((64, 10240), dtype=torch.bfloat16, device=device) * 0.5
        # Warm up the compiled fallback before simulating graph capture so
        # torch.compile does not attempt JIT tracing during capture.
        _ = gr_fresh._mix_compute(
            gr_fresh.hc_norm(x_cap),
            gr_fresh.input_mix_weight_down.weight,
            gr_fresh.input_mix_weight_up.weight,
            gr_fresh.hc_count,
            gr_fresh.hidden_size,
        )
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertFalse(gr_fresh.prepare_sm100_hc_weights())
            self.assertIsNone(gr_fresh._get_sm100_hc_weights())
            mixed_fb, _ = gr_fresh.mix(x_cap)
            self.assertIsNone(gr_fresh._sm100_w_down_packed)
            self.assertIsNone(gr_fresh._sm100_w_up_interleaved)
            self.assertIsNone(gr_fresh._fused_down_gate_weight)
            self.assertIsNone(gr_fresh._packed_up_weight)
        ref_fb, _ = _ref_hc_mix(
            gr_fresh.hc_norm(x_cap),
            gr_fresh.input_mix_weight_down.weight,
            gr_fresh.input_mix_weight_up.weight,
            None,
        )
        self.assertLess((mixed_fb.float() - ref_fb.float()).abs().max().item(), 0.03)

    def test_gated_residual_e2e_and_live_weight_reload(self):
        self._require_sm100()
        torch.manual_seed(11)
        device = torch.device("cuda")
        gr = _make_gated_residual(device)
        next_norm = GroupedGemmaRMSNorm(4 * 2560, eps=1e-6, group_size=2560).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            next_norm.weight.normal_(0.0, 0.1)

        x = torch.randn((256, 10240), dtype=torch.bfloat16, device=device) * 0.5
        block_out = torch.randn((256, 2560), dtype=torch.bfloat16, device=device) * 0.5

        mixed, residuals = gr.mix(x)
        self.assertIsNotNone(residuals[2])
        self.assertEqual(residuals[2].shape, (256, 4))
        out_r, out_n = gr.combine_and_normalize(block_out, residuals, next_norm)
        self.assertIsNotNone(out_n)

        down_ptr = gr._sm100_w_down_packed.data_ptr()
        up_ptr = gr._sm100_w_up_interleaved.data_ptr()

        x_norm_ref = gr.hc_norm(x)
        ref_mix, ref_inj = _ref_hc_mix(
            x_norm_ref,
            gr.input_mix_weight_down.weight,
            gr.input_mix_weight_up.weight,
            gr.block_inject_weight.weight,
        )
        ref_r, ref_n = _ref_hc_combine_norm(block_out, x, ref_inj, next_norm.weight)
        self.assertLess((mixed.float() - ref_mix.float()).abs().max().item(), 0.03)
        self.assertLess((out_r.float() - ref_r.float()).abs().max().item(), 0.03)
        self.assertLess((out_n.float() - ref_n.float()).abs().max().item(), 0.04)

        # Live reload via version-bumping op refreshes packed weights in place.
        with torch.no_grad():
            gr.input_mix_weight_down.weight.mul_(-1.0)
            gr.input_mix_weight_up.weight.mul_(0.5)
            gr.block_inject_weight.weight.mul_(-1.0)
        mixed2, _ = gr.mix(x)
        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)
        ref_mix2, _ = _ref_hc_mix(
            x_norm_ref,
            gr.input_mix_weight_down.weight,
            gr.input_mix_weight_up.weight,
            gr.block_inject_weight.weight,
        )
        self.assertLess((mixed2.float() - ref_mix2.float()).abs().max().item(), 0.03)
        self.assertGreater((mixed2.float() - mixed.float()).abs().max().item(), 0.01)

        # Live RL reload via param.data.copy_() (no _version bump) + force refresh.
        new_down = torch.randn_like(gr.input_mix_weight_down.weight) * 0.02
        new_up = torch.randn_like(gr.input_mix_weight_up.weight) * 0.05
        new_inj = torch.randn_like(gr.block_inject_weight.weight) * 0.02
        gr.input_mix_weight_down.weight.data.copy_(new_down)
        gr.input_mix_weight_up.weight.data.copy_(new_up)
        gr.block_inject_weight.weight.data.copy_(new_inj)
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)
        mixed3, res3 = gr.mix(x)
        ref_mix3, ref_inj3 = _ref_hc_mix(x_norm_ref, new_down, new_up, new_inj)
        self.assertLess((mixed3.float() - ref_mix3.float()).abs().max().item(), 0.03)
        self.assertLess((res3[2] - ref_inj3).abs().max().item(), 0.08)

    def test_cuda_graph_capture_replay_and_inplace_weight_reload(self):
        self._require_sm100()
        torch.manual_seed(29)
        device = torch.device("cuda")
        hc, hs = 4, 2560
        k = hc * hs
        m = 256  # exercises split-K ephemeral partials + up-prefill + combine-norm

        gr = _make_gated_residual(device)
        next_norm = GroupedGemmaRMSNorm(k, eps=1e-6, group_size=hs).to(
            device=device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            next_norm.weight.normal_(0.0, 0.1)
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        down_ptr = gr._sm100_w_down_packed.data_ptr()
        up_ptr = gr._sm100_w_up_interleaved.data_ptr()

        x = (
            torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        y = (
            torch.randn((m, hs), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()

        # Warmup outside graph capture to compile JIT modules and caches.
        _, warm_res = gr.mix(x)
        gr.combine_and_normalize(y, warm_res, next_norm)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_mix, cg_res = gr.mix(x)
            cg_r, cg_n = gr.combine_and_normalize(y, cg_res, next_norm)
        cg_inj = cg_res[2]

        # Replay twice with mutated inputs to verify split-K and TMA replay cleanly.
        for seed in (101, 202):
            torch.manual_seed(seed)
            x.normal_(0.0, 0.5)
            y.normal_(0.0, 0.5)
            g.replay()
            torch.cuda.synchronize()

            ref_mix, ref_res = gr.mix(x)
            ref_r, ref_n = gr.combine_and_normalize(y, ref_res, next_norm)
            self.assertTrue(torch.equal(cg_mix, ref_mix))
            self.assertTrue(torch.equal(cg_inj, ref_res[2]))
            self.assertTrue(torch.equal(cg_r, ref_r))
            self.assertTrue(torch.equal(cg_n, ref_n))

        prev_mix = cg_mix.clone()
        # Simulate live RL weight reload without recapturing the CUDA graph.
        torch.manual_seed(303)
        gr.input_mix_weight_down.weight.data.copy_(
            torch.randn_like(gr.input_mix_weight_down.weight) * 0.02
        )
        gr.input_mix_weight_up.weight.data.copy_(
            torch.randn_like(gr.input_mix_weight_up.weight) * 0.05
        )
        gr.block_inject_weight.weight.data.copy_(
            torch.randn_like(gr.block_inject_weight.weight) * 0.02
        )
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)

        g.replay()
        torch.cuda.synchronize()

        ref_mix2, ref_res2 = gr.mix(x)
        ref_r2, ref_n2 = gr.combine_and_normalize(y, ref_res2, next_norm)
        self.assertTrue(torch.equal(cg_mix, ref_mix2))
        self.assertTrue(torch.equal(cg_inj, ref_res2[2]))
        self.assertTrue(torch.equal(cg_r, ref_r2))
        self.assertTrue(torch.equal(cg_n, ref_n2))
        self.assertGreater((cg_mix.float() - prev_mix.float()).abs().max().item(), 0.01)

    def test_mtp_draft_weight_reload_replays_existing_cuda_graph(self):
        """Regression: reloading Qwen4ExpForCausalLMMTP weights refreshes packed
        HC buffers in place (SM100 tcgen05 and M<=24 split-K) so replaying an
        already-captured CUDA graph reflects the new draft weights."""
        self._require_sm100()
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        torch.manual_seed(41)
        device = torch.device("cuda")
        hc, hs = 4, 2560
        k = hc * hs

        class _DummyMTP(Qwen4ExpForCausalLMMTP):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.hc = _make_gated_residual(device)
                self.next_norm = GroupedGemmaRMSNorm(k, eps=1e-6, group_size=hs).to(
                    device=device, dtype=torch.bfloat16
                )
                with torch.no_grad():
                    self.next_norm.weight.normal_(0.0, 0.1)

        mtp = _DummyMTP()
        mtp.post_load_weights()
        gr = mtp.hc
        next_norm = mtp.next_norm

        self.assertIsNotNone(gr._sm100_w_down_packed)
        self.assertIsNotNone(gr._sm100_w_up_interleaved)
        self.assertIsNotNone(gr._mix_up_weight_padded)
        self.assertFalse(gr._sm100_w_down_packed.is_inference())
        self.assertFalse(gr._sm100_w_up_interleaved.is_inference())
        self.assertFalse(gr._mix_up_weight_padded.is_inference())
        self.assertIsNotNone(_direct_weight_update_error(mtp))

        down_ptr = gr._sm100_w_down_packed.data_ptr()
        up_ptr = gr._sm100_w_up_interleaved.data_ptr()
        splitk_up_ptr = gr._mix_up_weight_padded.data_ptr()

        x64 = (
            torch.randn((64, k), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        y64 = (
            torch.randn((64, hs), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        x8 = (
            torch.randn((8, k), dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()

        # Warm up both M > 24 (hc_mix_sm100) and M <= 24 (hc_mix_splitk) before capture.
        with torch.no_grad():
            _, warm_res = gr.mix(x64)
            gr.combine_and_normalize(y64, warm_res, next_norm)
            gr.mix(x8)
        torch.cuda.synchronize()

        g_sm100 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sm100), torch.no_grad():
            cg_mix64, cg_res64 = gr.mix(x64)
            cg_r64, cg_n64 = gr.combine_and_normalize(y64, cg_res64, next_norm)
        cg_inj64 = cg_res64[2]

        g_splitk = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_splitk), torch.no_grad():
            cg_mix8, _ = gr.mix(x8)
        torch.cuda.synchronize()

        g_sm100.replay()
        g_splitk.replay()
        torch.cuda.synchronize()
        before_mix64 = cg_mix64.clone()
        before_inj64 = cg_inj64.clone()
        before_r64 = cg_r64.clone()
        before_n64 = cg_n64.clone()
        before_mix8 = cg_mix8.clone()

        def _fake_parent_load(self, weights, is_mtp=False):
            with torch.inference_mode():
                for name, tensor in weights:
                    if name == "down":
                        self.hc.input_mix_weight_down.weight.data.copy_(tensor)
                    elif name == "up":
                        self.hc.input_mix_weight_up.weight.data.copy_(tensor)
                    elif name == "inject":
                        self.hc.block_inject_weight.weight.data.copy_(tensor)
            return {name for name, _ in weights}

        # 1) Draft reload through Qwen4ExpForCausalLMMTP.load_weights() inside
        # inference_mode (mirrors live weight update with param.data.copy_()).
        torch.manual_seed(142)
        new_down = torch.randn_like(gr.input_mix_weight_down.weight) * 0.02
        new_up = torch.randn_like(gr.input_mix_weight_up.weight) * 0.05
        new_inj = torch.randn_like(gr.block_inject_weight.weight) * 0.02
        with patch.object(Qwen3_5ForCausalLMMTP, "load_weights", _fake_parent_load):
            with torch.inference_mode():
                loaded = mtp.load_weights(
                    [("down", new_down), ("up", new_up), ("inject", new_inj)]
                )
        self.assertEqual(loaded, {"down", "up", "inject"})
        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)
        self.assertEqual(gr._mix_up_weight_padded.data_ptr(), splitk_up_ptr)

        # Replay existing CUDA graphs without recapturing.
        g_sm100.replay()
        g_splitk.replay()
        torch.cuda.synchronize()

        with torch.no_grad():
            eager_mix64, eager_res64 = gr.mix(x64)
            eager_r64, eager_n64 = gr.combine_and_normalize(y64, eager_res64, next_norm)
            eager_mix8, _ = gr.mix(x8)
            ref_mix64, ref_inj64 = _ref_hc_mix(
                gr.hc_norm(x64), new_down, new_up, new_inj
            )
            ref_r64, ref_n64 = _ref_hc_combine_norm(
                y64, x64, ref_inj64, next_norm.weight
            )
            ref_mix8, _ = _ref_hc_mix(gr.hc_norm(x8), new_down, new_up, None)

        self.assertTrue(torch.equal(cg_mix64, eager_mix64))
        self.assertTrue(torch.equal(cg_inj64, eager_res64[2]))
        self.assertTrue(torch.equal(cg_r64, eager_r64))
        self.assertTrue(torch.equal(cg_n64, eager_n64))
        self.assertTrue(torch.equal(cg_mix8, eager_mix8))
        self.assertLess((cg_mix64.float() - ref_mix64.float()).abs().max().item(), 0.03)
        self.assertLess((cg_inj64.float() - ref_inj64.float()).abs().max().item(), 0.08)
        self.assertLess((cg_r64.float() - ref_r64.float()).abs().max().item(), 0.03)
        self.assertLess((cg_n64.float() - ref_n64.float()).abs().max().item(), 0.04)
        self.assertLess((cg_mix8.float() - ref_mix8.float()).abs().max().item(), 0.03)
        self.assertGreater(
            (cg_mix64.float() - before_mix64.float()).abs().max().item(), 0.01
        )
        self.assertGreater(
            (cg_inj64.float() - before_inj64.float()).abs().max().item(), 0.05
        )
        self.assertGreater(
            (cg_r64.float() - before_r64.float()).abs().max().item(), 0.01
        )
        self.assertGreater(
            (cg_n64.float() - before_n64.float()).abs().max().item(), 0.01
        )
        self.assertGreater(
            (cg_mix8.float() - before_mix8.float()).abs().max().item(), 0.01
        )

        # 2) Post-load-only refresh path (e.g. peer/RDMA direct copy + post_load_weights).
        mid_mix64 = cg_mix64.clone()
        mid_mix8 = cg_mix8.clone()
        torch.manual_seed(243)
        third_down = torch.randn_like(gr.input_mix_weight_down.weight) * 0.02
        third_up = torch.randn_like(gr.input_mix_weight_up.weight) * 0.05
        third_inj = torch.randn_like(gr.block_inject_weight.weight) * 0.02
        with torch.inference_mode():
            gr.input_mix_weight_down.weight.data.copy_(third_down)
            gr.input_mix_weight_up.weight.data.copy_(third_up)
            gr.block_inject_weight.weight.data.copy_(third_inj)
            mtp.post_load_weights()

        self.assertEqual(gr._sm100_w_down_packed.data_ptr(), down_ptr)
        self.assertEqual(gr._sm100_w_up_interleaved.data_ptr(), up_ptr)
        self.assertEqual(gr._mix_up_weight_padded.data_ptr(), splitk_up_ptr)

        g_sm100.replay()
        g_splitk.replay()
        torch.cuda.synchronize()

        with torch.no_grad():
            ref3_mix64, ref3_inj64 = _ref_hc_mix(
                gr.hc_norm(x64), third_down, third_up, third_inj
            )
            ref3_mix8, _ = _ref_hc_mix(gr.hc_norm(x8), third_down, third_up, None)

        self.assertLess(
            (cg_mix64.float() - ref3_mix64.float()).abs().max().item(), 0.03
        )
        self.assertLess(
            (cg_inj64.float() - ref3_inj64.float()).abs().max().item(), 0.08
        )
        self.assertLess((cg_mix8.float() - ref3_mix8.float()).abs().max().item(), 0.03)
        self.assertGreater(
            (cg_mix64.float() - mid_mix64.float()).abs().max().item(), 0.01
        )
        self.assertGreater(
            (cg_mix8.float() - mid_mix8.float()).abs().max().item(), 0.01
        )


if __name__ == "__main__":
    unittest.main()
