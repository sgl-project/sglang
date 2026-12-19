"""Unit and CUDA tests for WGMMA Split-K FP8 block-128 MoE GEMM1 + fused SwiGLU/quant."""

import math
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe import fused_moe_triton_kernels
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    _is_sm90,
    invoke_fused_moe_splitk_fp8_gemm1_swiglu_quant,
    select_triton_moe_splitk_fp8,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    _maybe_select_splitk_fp8,
    fused_experts_impl,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x_f = x.double()
    y_f = y.double()
    denom = (x_f * x_f + y_f * y_f).sum()
    if denom == 0:
        return 0.0
    return float((1.0 - 2.0 * (x_f * y_f).sum() / denom).item())


def _make_fp8_moe_inputs(
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    top_k: int,
    num_tokens: int,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.bfloat16,
):
    torch.manual_seed(seed)
    device = "cuda"
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) * 0.25
    )

    w1_f = torch.randn(
        num_experts, 2 * inter_size, hidden_size, device=device, dtype=torch.float32
    ) * (1.0 / math.sqrt(hidden_size))
    w1_blocks = w1_f.view(
        num_experts, (2 * inter_size) // 128, 128, hidden_size // 128, 128
    )
    w1_scale = (w1_blocks.abs().amax(dim=(2, 4)).clamp(min=1e-10) / 448.0).contiguous()
    w1 = (
        (w1_blocks / w1_scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(num_experts, 2 * inter_size, hidden_size)
        .contiguous()
    )

    w2_f = torch.randn(
        num_experts, hidden_size, inter_size, device=device, dtype=torch.float32
    ) * (1.0 / math.sqrt(inter_size))
    w2_blocks = w2_f.view(num_experts, hidden_size // 128, 128, inter_size // 128, 128)
    w2_scale = (w2_blocks.abs().amax(dim=(2, 4)).clamp(min=1e-10) / 448.0).contiguous()
    w2 = (
        (w2_blocks / w2_scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(num_experts, hidden_size, inter_size)
        .contiguous()
    )

    logits = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = F.softmax(topk_vals, dim=-1).to(torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    return hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids


class TestTritonMoeSplitKFp8Gating(CustomTestCase):
    def test_select_splitk_frontier_shapes_h20(self):
        # DSV3-TP4 (E=256, K=7168, I=512, topk=8) on H20 (78 SMs)
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 512, 7168, num_sms=78), 4
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(2, 8, 256, 512, 7168, num_sms=78), 2
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(4, 8, 256, 512, 7168, num_sms=78), 2
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(8, 8, 256, 512, 7168, num_sms=78), 1
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(16, 8, 256, 512, 7168, num_sms=78), 1
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(128, 8, 256, 512, 7168, num_sms=78), 1
        )

        # Qwen3-235B-TP4 (E=128, K=4096, I=384, topk=8) on H20 (78 SMs)
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 128, 384, 4096, num_sms=78), 4
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(4, 8, 128, 384, 4096, num_sms=78), 4
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(8, 8, 128, 384, 4096, num_sms=78), 4
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(16, 8, 128, 384, 4096, num_sms=78), 1
        )

        # DSV3-EP4 (E=64, K=7168, I=2048, topk=8): wide N already saturates SMs -> SK=1
        for m in (1, 2, 4, 8, 16):
            self.assertEqual(
                select_triton_moe_splitk_fp8(m, 8, 64, 2048, 7168, num_sms=78), 1
            )

    def test_select_splitk_invalid_or_small_k_returns_1(self):
        self.assertEqual(
            select_triton_moe_splitk_fp8(0, 8, 256, 512, 7168, num_sms=78), 1
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 192, 4096, num_sms=78), 1
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 256, 512, num_sms=78), 1
        )
        # Non-multiple of 128 K must stay SK=1; 1152 = 9*128 is valid with SK=2.
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 256, 1200, num_sms=78), 1
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 256, 1152, num_sms=78), 2
        )
        self.assertEqual(
            select_triton_moe_splitk_fp8(1, 8, 256, 512, 7168, num_sms=0), 1
        )

    def test_is_sm90_accepts_hopper_and_rejects_blackwell(self):
        cases = [
            ((8, 9), False),
            ((9, 0), True),
            ((10, 0), False),
            ((12, 0), False),
        ]
        try:
            for cap, expected in cases:
                with self.subTest(capability=cap):
                    _is_sm90.cache_clear()
                    with (
                        mock.patch.object(fused_moe_triton_kernels, "_is_cuda", True),
                        mock.patch.object(
                            torch.cuda, "is_available", return_value=True
                        ),
                        mock.patch.object(
                            torch.cuda, "get_device_capability", return_value=cap
                        ),
                    ):
                        self.assertEqual(_is_sm90(0), expected)
        finally:
            _is_sm90.cache_clear()

    def test_maybe_select_splitk_fp8_scale_and_arch_guards_cpu(self):
        hidden = torch.empty((1, 4096), device="cpu", dtype=torch.bfloat16)
        w1 = torch.empty((16, 768, 4096), device="cpu", dtype=torch.float8_e4m3fn)
        w1_scale = torch.empty((16, 6, 32), device="cpu", dtype=torch.float32)

        base_kwargs = dict(
            num_tokens=1,
            topk=8,
            num_experts=16,
            n_full=768,
            k=4096,
            block_size_m=16,
            hidden_states=hidden,
            w1=w1,
            w1_scale=w1_scale,
            b1=None,
            a1_scale=None,
            a2_scale=None,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=[128, 128],
            w2_block_shape=None,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            gemm1_alpha=None,
            gemm1_limit=None,
            hooks=None,
            fuse_swiglu_interleaved=False,
        )

        try:
            with (
                mock.patch.object(fused_moe, "_is_cuda", True),
                mock.patch.object(fused_moe_triton_kernels, "_is_cuda", True),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    fused_moe_triton_kernels, "_get_cuda_sm_count", return_value=78
                ),
                get_context().override_server_args(
                    enable_deterministic_inference=False
                ),
                envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(True),
            ):
                _is_sm90.cache_clear()
                with mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ):
                    self.assertGreater(_maybe_select_splitk_fp8(**base_kwargs), 1)
                    self.assertGreater(
                        _maybe_select_splitk_fp8(
                            **{
                                **base_kwargs,
                                "a1_scale": torch.empty(
                                    (1, 32), device="cpu", dtype=torch.float32
                                ),
                            }
                        ),
                        1,
                    )
                    # Reject non-3D w1_scale (e.g., per-channel / per-tensor)
                    self.assertEqual(
                        _maybe_select_splitk_fp8(
                            **{
                                **base_kwargs,
                                "w1_scale": torch.empty(
                                    (16, 6), device="cpu", dtype=torch.float32
                                ),
                            }
                        ),
                        1,
                    )
                    # Reject UE8M0 uint8 w1_scale and format_ue8m0-tagged scales
                    self.assertEqual(
                        _maybe_select_splitk_fp8(
                            **{
                                **base_kwargs,
                                "w1_scale": torch.empty(
                                    (16, 6, 32), device="cpu", dtype=torch.uint8
                                ),
                            }
                        ),
                        1,
                    )
                    ue8m0_tagged = torch.empty(
                        (16, 6, 32), device="cpu", dtype=torch.float32
                    )
                    ue8m0_tagged.format_ue8m0 = True
                    self.assertEqual(
                        _maybe_select_splitk_fp8(
                            **{**base_kwargs, "w1_scale": ue8m0_tagged}
                        ),
                        1,
                    )
                    self.assertEqual(
                        _maybe_select_splitk_fp8(
                            **{**base_kwargs, "scale_ue8m0": True}
                        ),
                        1,
                    )
                    # Reject non-float32 (e.g., UE8M0 uint8) a1_scale
                    self.assertEqual(
                        _maybe_select_splitk_fp8(
                            **{
                                **base_kwargs,
                                "a1_scale": torch.empty(
                                    (1, 32), device="cpu", dtype=torch.uint8
                                ),
                            }
                        ),
                        1,
                    )

                # Reject SM100 (Blackwell) default auto-enable
                _is_sm90.cache_clear()
                with mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(10, 0)
                ):
                    self.assertEqual(_maybe_select_splitk_fp8(**base_kwargs), 1)
        finally:
            _is_sm90.cache_clear()

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "requires SM90 CUDA device",
    )
    def test_maybe_select_splitk_fp8_guards(self):
        hidden = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
        w1 = torch.empty((128, 768, 4096), device="cuda", dtype=torch.float8_e4m3fn)
        w1_scale = torch.empty((128, 6, 32), device="cuda", dtype=torch.float32)

        base_kwargs = dict(
            num_tokens=1,
            topk=8,
            num_experts=128,
            n_full=768,
            k=4096,
            block_size_m=16,
            hidden_states=hidden,
            w1=w1,
            w1_scale=w1_scale,
            b1=None,
            a1_scale=None,
            a2_scale=None,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=[128, 128],
            w2_block_shape=None,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            gemm1_alpha=None,
            gemm1_limit=None,
            hooks=None,
            fuse_swiglu_interleaved=False,
        )

        with get_context().override_server_args(enable_deterministic_inference=False):
            with envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(True):
                self.assertGreater(_maybe_select_splitk_fp8(**base_kwargs), 1)
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{
                            **base_kwargs,
                            "w1_scale": torch.empty(
                                (128, 6), device="cuda", dtype=torch.float32
                            ),
                        }
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{
                            **base_kwargs,
                            "w1_scale": torch.empty(
                                (128, 6, 32), device="cuda", dtype=torch.uint8
                            ),
                        }
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{
                            **base_kwargs,
                            "a1_scale": torch.empty(
                                (1, 32), device="cuda", dtype=torch.uint8
                            ),
                        }
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "scale_ue8m0": True}),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "hooks": object()}), 1
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "activation": "gelu"}), 1
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "is_gated": False}), 1
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "block_shape": None}), 1
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{**base_kwargs, "block_shape": [64, 128]}
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{**base_kwargs, "w2_block_shape": [128, 64]}
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{**base_kwargs, "apply_router_weight_on_input": True}
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{
                            **base_kwargs,
                            "b1": torch.empty(
                                (128, 768), device="cuda", dtype=torch.bfloat16
                            ),
                        }
                    ),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "gemm1_limit": 7.0}),
                    1,
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(**{**base_kwargs, "num_tokens": 16}), 1
                )
                self.assertEqual(
                    _maybe_select_splitk_fp8(
                        **{**base_kwargs, "paged_expert_info": object()}
                    ),
                    1,
                )

            with envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(False):
                self.assertEqual(_maybe_select_splitk_fp8(**base_kwargs), 1)

        with get_context().override_server_args(enable_deterministic_inference=True):
            with envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(True):
                self.assertEqual(_maybe_select_splitk_fp8(**base_kwargs), 1)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "requires SM90 CUDA device for WGMMA Split-K FP8 MoE",
)
class TestTritonMoeSplitKFp8Accuracy(CustomTestCase):
    def _run_compare(self, hidden, w1, w2, w1_s, w2_s, tw, tids, **extra_kwargs):
        with (
            get_context().override_server_args(enable_deterministic_inference=False),
            get_parallel().override(tp_group=None),
        ):
            with envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(False):
                ref = fused_experts_impl(
                    hidden,
                    w1,
                    w2,
                    tw,
                    tids,
                    use_fp8_w8a8=True,
                    w1_scale=w1_s,
                    w2_scale=w2_s,
                    block_shape=[128, 128],
                    **extra_kwargs,
                )
            with envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(True):
                got = fused_experts_impl(
                    hidden,
                    w1,
                    w2,
                    tw,
                    tids,
                    use_fp8_w8a8=True,
                    w1_scale=w1_s,
                    w2_scale=w2_s,
                    block_shape=[128, 128],
                    **extra_kwargs,
                )
        return got, ref

    def test_frontier_shapes_accuracy_and_ep4_passthrough(self):
        # Reduced expert count for Qwen3/DSV3-TP4 keeps memory tiny while
        # preserving exact K, I, topk dimensions; also test true E=256 DSV3-TP4 M=1.
        cases = [
            ("DSV3-TP4-M1", 256, 7168, 512, 8, [1, 4], False),
            ("Qwen3-235B-TP4", 128, 4096, 384, 8, [1, 2, 4, 8, 16], False),
            ("DSV3-EP4", 64, 7168, 2048, 8, [1, 4], True),
        ]
        for name, E, K, I, topk, ms, expect_bitwise_eq in cases:
            _, w1, w2, w1_s, w2_s, _, _ = _make_fp8_moe_inputs(
                E, K, I, topk, 1, seed=17
            )
            for m in ms:
                with self.subTest(shape=name, m=m):
                    torch.manual_seed(100 + m)
                    hidden = (
                        torch.randn(m, K, device="cuda", dtype=torch.bfloat16) * 0.25
                    )
                    logits = torch.randn(m, E, device="cuda", dtype=torch.float32)
                    tv, tids = torch.topk(logits, topk, dim=-1)
                    tw = F.softmax(tv, dim=-1).to(torch.float32).contiguous()
                    tids = tids.to(torch.int32).contiguous()

                    got, ref = self._run_compare(
                        hidden, w1, w2, w1_s, w2_s, tw, tids, filter_expert=False
                    )
                    self.assertFalse(got.isnan().any())
                    self.assertFalse(got.isinf().any())
                    if expect_bitwise_eq or m > 8:
                        self.assertTrue(
                            torch.equal(got, ref),
                            f"{name} M={m} should stay SK=1 and match bitwise",
                        )
                    else:
                        diff = _calc_diff(got, ref)
                        self.assertLess(diff, 5e-4)
                        torch.testing.assert_close(got, ref, rtol=5e-2, atol=5e-2)

    def test_routed_scaling_a1q_swiglu_limit_and_no_combine(self):
        E, K, I, topk, M = 32, 2048, 256, 4, 4
        hidden, w1, w2, w1_s, w2_s, tw, tids = _make_fp8_moe_inputs(
            E, K, I, topk, M, seed=23
        )

        # 1. Non-unit routed_scaling_factor
        for rsf in (1.0, 2.5):
            with self.subTest(routed_scaling_factor=rsf):
                got, ref = self._run_compare(
                    hidden,
                    w1,
                    w2,
                    w1_s,
                    w2_s,
                    tw,
                    tids,
                    filter_expert=False,
                    routed_scaling_factor=rsf,
                )
                self.assertLess(_calc_diff(got, ref), 5e-4)

        # 2. Pre-quantized a1_q (SGLANG_OPT_MOE_QUANT_ONCE)
        a1_q, a1_s = sglang_per_token_group_quant_fp8(hidden, 128)
        got, ref = self._run_compare(
            hidden,
            w1,
            w2,
            w1_s,
            w2_s,
            tw,
            tids,
            filter_expert=False,
            a1_q=a1_q,
            a1_scale=a1_s,
        )
        self.assertLess(_calc_diff(got, ref), 5e-4)

        # 3. swiglu_limit=10 through fused_experts_impl (DeepSeek-V4 limit)
        got_lim, ref_lim = self._run_compare(
            hidden * 4.0,
            w1,
            w2,
            w1_s,
            w2_s,
            tw,
            tids,
            filter_expert=True,
            swiglu_limit=10,
        )
        self.assertLess(_calc_diff(got_lim, ref_lim), 5e-4)

        # 4. no_combine=True
        got_nc, ref_nc = self._run_compare(
            hidden,
            w1,
            w2,
            w1_s,
            w2_s,
            tw,
            tids,
            filter_expert=False,
            no_combine=True,
        )
        self.assertEqual(got_nc.shape, (M, topk, K))
        self.assertLess(_calc_diff(got_nc, ref_nc), 5e-4)

        # 5. Dropped / inactive expert routes (-1) with filter_expert=True
        tids_dropped = tids.clone()
        tids_dropped[0, 1] = -1
        tids_dropped[2, 3] = -1
        got_drop, ref_drop = self._run_compare(
            hidden, w1, w2, w1_s, w2_s, tw, tids_dropped, filter_expert=True
        )
        self.assertFalse(got_drop.isnan().any())
        self.assertLess(_calc_diff(got_drop, ref_drop), 5e-4)

    def test_direct_kernel_swiglu_limit_7_and_ue8m0(self):
        E, K, I, topk, M = 16, 2048, 256, 4, 2
        hidden, w1, _, w1_s, _, _, tids = _make_fp8_moe_inputs(
            E, K, I, topk, M, seed=31
        )
        hidden = hidden * 4.0  # push activations past limit=7.0
        sorted_ids, expert_ids, ntpp = moe_align_block_size(tids, 16, E)
        cfg = {"BLOCK_SIZE_M": 16}

        # Exact FP32 reference for GEMM1 + clamp(7.0) + SiLU*mul
        a1_q, a1_s = sglang_per_token_group_quant_fp8(hidden, 128)
        a_deq = a1_q.float() * a1_s.repeat_interleave(128, dim=1)
        w1_deq = w1.float() * w1_s.repeat_interleave(128, dim=1).repeat_interleave(
            128, dim=2
        )
        ref_rows = []
        for m_idx in range(M):
            for k_idx in range(topk):
                e = int(tids[m_idx, k_idx].item())
                out_row = a_deq[m_idx] @ w1_deq[e].T
                g, u = out_row[:I], out_row[I:]
                g = g.clamp(max=7.0)
                u = u.clamp(min=-7.0, max=7.0)
                ref_rows.append(F.silu(g) * u)
        ref_act = torch.stack(ref_rows, dim=0)  # [M * topk, I]

        for scale_ue8m0 in (False, True):
            with self.subTest(scale_ue8m0=scale_ue8m0):
                out_q, out_s = invoke_fused_moe_splitk_fp8_gemm1_swiglu_quant(
                    a1_q,
                    w1,
                    a1_s,
                    w1_s,
                    tids,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    topk,
                    cfg,
                    M * topk,
                    split_k=4,
                    c_sorted=False,
                    filter_expert=False,
                    swiglu_limit=7.0,
                    scale_ue8m0=scale_ue8m0,
                )
                if scale_ue8m0:
                    # Every scale must be an exact power of two.
                    log2_s = torch.log2(out_s)
                    torch.testing.assert_close(
                        log2_s, log2_s.round(), rtol=0.0, atol=1e-6
                    )
                deq = out_q.float() * out_s.repeat_interleave(128, dim=1)
                self.assertLess(_calc_diff(deq, ref_act), 2e-3)

    def test_cuda_graph_capture_and_replay(self):
        E, K, I, topk = 64, 4096, 384, 8
        for M in (1, 4):
            with self.subTest(m=M):
                hidden, w1, w2, w1_s, w2_s, tw, tids = _make_fp8_moe_inputs(
                    E, K, I, topk, M, seed=50 + M
                )
                with (
                    get_context().override_server_args(
                        enable_deterministic_inference=False
                    ),
                    get_parallel().override(tp_group=None),
                    envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.override(True),
                ):

                    def _run():
                        return fused_experts_impl(
                            hidden,
                            w1,
                            w2,
                            tw,
                            tids,
                            use_fp8_w8a8=True,
                            w1_scale=w1_s,
                            w2_scale=w2_s,
                            block_shape=[128, 128],
                            filter_expert=False,
                        )

                    # Warmup + capture
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            _ = _run()
                    torch.cuda.current_stream().wait_stream(s)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s):
                        graph_out = _run()
                    torch.cuda.synchronize()

                    # Replay 1 (original input)
                    g.replay()
                    torch.cuda.synchronize()
                    out1 = graph_out.clone()
                    eager1 = _run()
                    self.assertTrue(torch.equal(out1, eager1))

                    # Replay 2 (mutated input in place — proves no stale capture buffers)
                    hidden.copy_(torch.randn_like(hidden) * 0.25)
                    g.replay()
                    torch.cuda.synchronize()
                    out2 = graph_out.clone()
                    eager2 = _run()
                    self.assertTrue(torch.equal(out2, eager2))
                    self.assertFalse(torch.equal(out1, out2))


if __name__ == "__main__":
    unittest.main()
