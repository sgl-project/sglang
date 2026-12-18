"""Unit tests for EP-aware Marlin MXFP4 MoE optimizations."""

from __future__ import annotations

import unittest
import unittest.mock

import torch

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    _select_marlin_block_size_m,
    _should_skip_inactive_ep,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")


def _dequant_mxfp4_reference(
    packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    fp4 = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float64,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return fp4[codes.long()] * scales.double().repeat_interleave(32, -1)


def _make_mxfp4_marlin_weights(local_e: int, k: int, n: int, device: torch.device):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        _permute_moe_fp4_scales_for_marlin,
        _repack_moe_fp4_weight_for_marlin,
        mxfp4_marlin_process_scales,
    )

    perm = torch.empty(0, device=device, dtype=torch.int32)

    def repack(out_features: int, in_features: int):
        raw = torch.randint(
            0,
            256,
            (local_e, out_features, in_features // 2),
            device=device,
            dtype=torch.uint8,
        )
        scales = torch.randint(
            120,
            125,
            (local_e, out_features, in_features // 32),
            device=device,
            dtype=torch.uint8,
        ).view(torch.float8_e8m0fnu)
        qweight = _repack_moe_fp4_weight_for_marlin(
            raw,
            num_experts=local_e,
            size_n=out_features,
            size_k=in_features,
            perm=perm,
        ).contiguous()
        qscale = _permute_moe_fp4_scales_for_marlin(
            scales.bfloat16(),
            num_experts=local_e,
            size_n=out_features,
            size_k=in_features,
            group_size=32,
            process_scales=lambda s: mxfp4_marlin_process_scales(
                s, input_dtype=torch.bfloat16
            ),
        )
        return qweight, qscale, raw, scales

    w1_q, w1_s, raw_w1, scale_w1 = repack(2 * n, k)
    w2_q, w2_s, raw_w2, scale_w2 = repack(k, n)
    return w1_q, w1_s, w2_q, w2_s, raw_w1, scale_w1, raw_w2, scale_w2


def _call_mxfp4_ep_marlin(
    a: torch.Tensor,
    w1_q: torch.Tensor,
    w2_q: torch.Tensor,
    w1_s: torch.Tensor,
    w2_s: torch.Tensor,
    score: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_e: int,
    e_map: torch.Tensor,
    activation: str = "situ",
    **extra_kwargs,
) -> torch.Tensor:
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
        fused_marlin_moe,
    )

    is_situ = activation == "situ"
    return fused_marlin_moe(
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        w1_scale=w1_s,
        w2_scale=w2_s,
        gating_output=score,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=global_e,
        expert_map=e_map,
        num_bits=4,
        is_k_full=True,
        routed_scaling_factor=1.0,
        activation=activation,
        is_gated=True,
        gemm1_alpha=4.0 if is_situ else None,
        clamp_limit=25.0 if is_situ else None,
        **extra_kwargs,
    )


class TestMarlinMoeEpOpt(unittest.TestCase):
    def test_block_size_m_selection(self):
        # Kimi K3.1 Pro TP16/EP16: 896 global experts, 56 local experts, topk=16.
        local_e, global_e, topk = 56, 896, 16
        for m in (1, 8, 16, 32, 64, 128, 256):
            self.assertEqual(_select_marlin_block_size_m(m, topk, local_e, global_e), 8)
        for m, expected in (
            (512, 16),
            (1024, 32),
            (2048, 48),
            (4096, 64),
            (8192, 64),
        ):
            self.assertEqual(
                _select_marlin_block_size_m(m, topk, local_e, global_e), expected
            )
        for m in (1, 8, 32, 64, 512, 4096):
            self.assertEqual(
                _select_marlin_block_size_m(m, 8, 64, -1),
                _select_marlin_block_size_m(m, 8, 64, 64),
            )

    def test_skip_inactive_ep_eligibility_guards(self):
        emap = torch.full((896,), -1, dtype=torch.int32)
        base = dict(
            is_cuda_device=True,
            is_sm90=True,
            is_mxfp4_marlin=True,
            expert_map=emap,
            no_combine=False,
            hidden_dtype=torch.bfloat16,
            hidden_size=3584,
            topk_ids_dtype=torch.int32,
            local_num_experts=56,
            has_act_order=False,
        )
        self.assertTrue(_should_skip_inactive_ep(**base))
        self.assertTrue(
            _should_skip_inactive_ep(**{**base, "topk_ids_dtype": torch.int64})
        )
        for override in (
            {"is_cuda_device": False},
            {"is_sm90": False},
            {"is_mxfp4_marlin": False},
            {"expert_map": None},
            {"no_combine": True},
            {"hidden_dtype": torch.float16},
            {"hidden_size": 3580},
            {"topk_ids_dtype": torch.int16},
            {"local_num_experts": 1024},
            {"has_act_order": True},
        ):
            self.assertFalse(_should_skip_inactive_ep(**{**base, **override}))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_masked_topk_sum_and_active_situ_cuda(self):
        from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum_masked
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            situ_and_mul,
            situ_and_mul_active,
        )
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        torch.manual_seed(42)
        device = torch.device("cuda")
        for m, topk, local_e, k, n in (
            (1, 16, 56, 3584, 1024),
            (64, 16, 56, 3584, 1024),
            (128, 16, 56, 3584, 1536),
        ):
            for all_inactive in (False, True):
                if all_inactive:
                    topk_ids = torch.full(
                        (m, topk), -1, dtype=torch.int32, device=device
                    )
                else:
                    topk_ids = torch.randint(
                        -15 * local_e,
                        local_e,
                        (m, topk),
                        dtype=torch.int32,
                        device=device,
                    )
                    topk_ids = torch.where(topk_ids < 0, -1, topk_ids)
                    topk_ids[0, :] = -1

                block_m = _select_marlin_block_size_m(m, topk, local_e, local_e * 16)
                sorted_ids, _, num_post = moe_align_block_size(
                    topk_ids, block_m, local_e, ignore_invalid_expert=True
                )

                x = torch.randn((m * topk, 2 * n), dtype=torch.bfloat16, device=device)
                out_ref = torch.empty(
                    (m * topk, n), dtype=torch.bfloat16, device=device
                )
                out_act = torch.full(
                    (m * topk, n), float("nan"), dtype=torch.bfloat16, device=device
                )
                situ_and_mul(out_ref, x, situ_beta=4.0, linear_beta=25.0)
                situ_and_mul_active(
                    out_act, x, sorted_ids, num_post, situ_beta=4.0, linear_beta=25.0
                )
                active_mask = topk_ids.reshape(-1) >= 0
                if active_mask.any():
                    torch.testing.assert_close(
                        out_act[active_mask], out_ref[active_mask], atol=0, rtol=0
                    )

                c3 = torch.randn((m, topk, k), dtype=torch.bfloat16, device=device)
                c3_dirty = c3.clone()
                c3_dirty[topk_ids < 0] = float("nan")
                out_masked = torch.empty((m, k), dtype=torch.bfloat16, device=device)
                moe_topk_sum_masked(c3_dirty, topk_ids, out_masked, scale=1.0)
                c3_zeroed = torch.where((topk_ids >= 0).unsqueeze(-1), c3, 0)
                ref_sum = c3_zeroed.float().sum(dim=1).to(torch.bfloat16)
                torch.testing.assert_close(out_masked, ref_sum, atol=0, rtol=0)

    def test_situ_and_mul_rows_past_int32(self):
        """(M - 1) * 2N = 131087 * 16384 passes INT32_MAX: the last rows of x
        are read at int64 offsets."""
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        free, _ = torch.cuda.mem_get_info()
        if free < 10e9:
            self.skipTest(f"needs 10 GB of free GPU memory, {free / 1e9:.1f} GB free")
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            situ_and_mul,
        )

        m, n = 131088, 8192
        torch.manual_seed(0)
        x = torch.randn(m, 2 * n, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        situ_and_mul(out, x, situ_beta=4.0, linear_beta=25.0)
        gate, up = x[-4:, :n].float(), x[-4:, n:].float()
        expected = (
            4.0
            * torch.tanh(gate / 4.0)
            * torch.sigmoid(gate)
            * (25.0 * torch.tanh(up / 25.0))
        )
        torch.testing.assert_close(
            out[-4:].float(),
            expected.to(torch.bfloat16).float(),
            rtol=1.6e-2,
            atol=1e-4,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "Hopper SM90 CUDA required",
    )
    def test_fused_marlin_moe_mxfp4_ep_empty_batch(self):
        torch.manual_seed(7)
        device = torch.device("cuda")
        m, local_e, global_e, topk, k, n = 0, 64, 128, 8, 256, 256
        e_map = torch.full((global_e,), -1, device=device, dtype=torch.int32)
        e_map[:local_e] = torch.arange(local_e, device=device, dtype=torch.int32)
        w1_q, w1_s, w2_q, w2_s, *_ = _make_mxfp4_marlin_weights(local_e, k, n, device)

        a = torch.empty((m, k), device=device, dtype=torch.bfloat16)
        score = torch.empty((m, global_e), device=device, dtype=torch.bfloat16)
        topk_w = torch.empty((m, topk), device=device, dtype=torch.float32)
        topk_ids = torch.empty((m, topk), device=device, dtype=torch.int32)

        for no_combine, inplace, expected_shape in (
            (False, False, (0, k)),
            (False, True, (0, k)),
            (True, False, (0, topk, k)),
        ):
            with self.subTest(no_combine=no_combine, inplace=inplace):
                out = _call_mxfp4_ep_marlin(
                    a,
                    w1_q,
                    w2_q,
                    w1_s,
                    w2_s,
                    score,
                    topk_w,
                    topk_ids,
                    global_e,
                    e_map,
                    no_combine=no_combine,
                    inplace=inplace,
                )
                torch.cuda.synchronize()
                self.assertEqual(out.shape, expected_shape)
                self.assertEqual(out.dtype, torch.bfloat16)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "Hopper SM90 CUDA required",
    )
    def test_fused_marlin_moe_mxfp4_ep_remote_routes(self):
        torch.manual_seed(123)
        device = torch.device("cuda")
        m, local_e, global_e, topk, k, n = 16, 4, 8, 4, 256, 256
        e_map = torch.tensor(
            [0, 1, 2, 3, -1, -1, -1, -1], device=device, dtype=torch.int32
        )
        w1_q, w1_s, w2_q, w2_s, raw_w1, scale_w1, raw_w2, scale_w2 = (
            _make_mxfp4_marlin_weights(local_e, k, n, device)
        )
        w1_ref = _dequant_mxfp4_reference(raw_w1, scale_w1)
        w2_ref = _dequant_mxfp4_reference(raw_w2, scale_w2)

        a = torch.randn((m, k), device=device, dtype=torch.bfloat16) / 10
        score = torch.randn((m, global_e), device=device, dtype=torch.bfloat16)
        topk_w, global_ids = torch.topk(
            torch.softmax(score.float(), dim=-1), topk, dim=-1
        )
        skip_patch = (
            "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe"
            "._should_skip_inactive_ep"
        )

        for activation in ("situ", "silu"):
            for all_remote in (False, True):
                with self.subTest(activation=activation, all_remote=all_remote):
                    if all_remote:
                        local_ids = torch.full(
                            (m, topk), -1, device=device, dtype=torch.int32
                        )
                    else:
                        local_ids = e_map[global_ids].to(torch.int32)
                        local_ids[0, :] = -1
                        self.assertTrue((local_ids == -1).any())
                        self.assertTrue((local_ids >= 0).any())

                    actual = _call_mxfp4_ep_marlin(
                        a,
                        w1_q,
                        w2_q,
                        w1_s,
                        w2_s,
                        score,
                        topk_w,
                        local_ids,
                        global_e,
                        e_map,
                        activation=activation,
                    )
                    with unittest.mock.patch(skip_patch, return_value=False):
                        baseline = _call_mxfp4_ep_marlin(
                            a,
                            w1_q,
                            w2_q,
                            w1_s,
                            w2_s,
                            score,
                            topk_w,
                            local_ids,
                            global_e,
                            e_map,
                            activation=activation,
                        )

                    torch.testing.assert_close(actual, baseline, atol=1e-3, rtol=1e-3)
                    torch.testing.assert_close(
                        actual[0], torch.zeros_like(actual[0]), atol=0, rtol=0
                    )
                    if all_remote:
                        torch.testing.assert_close(
                            actual, torch.zeros_like(actual), atol=0, rtol=0
                        )

                    ref_out = torch.zeros((m, k), device=device, dtype=torch.float64)
                    for t in range(m):
                        for r in range(topk):
                            eid = int(local_ids[t, r].item())
                            if eid < 0:
                                continue
                            inter = a[t].double() @ w1_ref[eid].T
                            if activation == "situ":
                                g = (
                                    4.0
                                    * torch.tanh(inter[:n] / 4.0)
                                    * torch.sigmoid(inter[:n])
                                )
                                u = 25.0 * torch.tanh(inter[n:] / 25.0)
                            else:
                                g, u = torch.nn.functional.silu(inter[:n]), inter[n:]
                            ref_out[t] += ((g * u) @ w2_ref[eid].T) * float(
                                topk_w[t, r].item()
                            )
                    torch.testing.assert_close(
                        actual.double(), ref_out, rtol=5e-2, atol=5e-2
                    )


if __name__ == "__main__":
    unittest.main()
