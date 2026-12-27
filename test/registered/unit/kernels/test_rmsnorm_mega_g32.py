# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for MegaMoE-fused RMSNorm pre-quantization and BF16-store skip."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.layernorm.norm import (
    can_use_rmsnorm_mega_g32,
    fused_add_rmsnorm,
    fused_add_rmsnorm_mega_g32,
    fused_add_rmsnorm_mxfp8_g32,
    fused_dual_rmsnorm_mxfp8_g32,
    rmsnorm_mxfp8_g32,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _is_sm100_cuda() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


class TestRmsnormMegaG32Cpu(unittest.TestCase):
    def test_can_use_rmsnorm_mega_g32_gates(self):
        self.assertTrue(can_use_rmsnorm_mega_g32(6144, torch.bfloat16))
        self.assertTrue(can_use_rmsnorm_mega_g32(2048, torch.bfloat16))
        self.assertTrue(can_use_rmsnorm_mega_g32(512, torch.bfloat16))
        # Sub-warp row widths (threads_per_row < 32) must be rejected.
        self.assertFalse(can_use_rmsnorm_mega_g32(128, torch.bfloat16))
        self.assertFalse(can_use_rmsnorm_mega_g32(256, torch.bfloat16))
        self.assertFalse(can_use_rmsnorm_mega_g32(6144, torch.float16))
        self.assertFalse(can_use_rmsnorm_mega_g32(6144, torch.float32))
        self.assertFalse(can_use_rmsnorm_mega_g32(6100, torch.bfloat16))

    def test_attn_boundary_direct_skip_gate_rejects_input_move(self):
        from functools import partial

        from sglang.srt.layers.layer_boundary.contracts import (
            BatchVariant,
            EntryPath,
        )
        from sglang.srt.layers.layer_boundary.ops import (
            attn_tp_gather_input,
        )
        from sglang.srt.layers.layer_boundary.prepare import (
            _reduce_update_read,
            _update_read,
        )
        from sglang.srt.models.glm_loop import _attn_boundary_passes_norm_directly

        def _make_layer(entry):
            plan = SimpleNamespace(
                paths={BatchVariant.ORDINARY: SimpleNamespace(entry=entry)},
                qkv_latent_func=lambda x, b: x,
            )
            boundary = SimpleNamespace(
                plan=plan, declaration=SimpleNamespace(row_transport=None)
            )
            return SimpleNamespace(attn_boundary=boundary)

        direct_entry = EntryPath(
            prepare=partial(
                lambda *a, **kw: None,
                step=partial(_reduce_update_read),
                completed_step=partial(_update_read),
            ),
            input_rows=None,
            input_move=None,
        )
        self.assertTrue(_attn_boundary_passes_norm_directly(_make_layer(direct_entry)))

        # Intervening attn_tp_gather_input copies BF16 values and drops MXFP8 metadata.
        gather_entry = EntryPath(
            prepare=partial(
                lambda *a, **kw: None,
                step=partial(_update_read),
            ),
            input_rows=None,
            input_move=attn_tp_gather_input,
        )
        self.assertFalse(_attn_boundary_passes_norm_directly(_make_layer(gather_entry)))

        # Non-quantized step wrapper (e.g., CP gather) must also be rejected.
        wrapped_entry = EntryPath(
            prepare=partial(
                lambda *a, **kw: None,
                step=partial(lambda *a, **kw: None),
            ),
            input_rows=None,
            input_move=None,
        )
        self.assertFalse(
            _attn_boundary_passes_norm_directly(_make_layer(wrapped_entry))
        )

    def test_can_skip_q_bf16_out_fail_closed(self):
        base = SimpleNamespace(
            _skip_q_bf16_out=True,
            skip_topk=True,
            is_nextn=False,
            dcp_size=1,
            q_b_proj_qrep=None,
            q_b_proj_qrep_weight=None,
            _use_min_latency_q_b_gemm=False,
        )
        self.assertTrue(DeepseekMLAForwardMixin._can_skip_q_bf16_out(base))

        for field, bad_val in (
            ("_skip_q_bf16_out", False),
            ("skip_topk", False),
            ("is_nextn", True),
            ("dcp_size", 2),
            ("q_b_proj_qrep", object()),
            ("q_b_proj_qrep_weight", object()),
            ("_use_min_latency_q_b_gemm", True),
        ):
            case = SimpleNamespace(**vars(base))
            setattr(case, field, bad_val)
            self.assertFalse(
                DeepseekMLAForwardMixin._can_skip_q_bf16_out(case),
                f"expected fail-closed when {field}={bad_val!r}",
            )

    def test_fused_route_pre_dispatch_skip_quant_handshake(self):
        from sglang.srt.layers.moe import mega_moe

        captured = []

        def _fake_fused(*args, **kwargs):
            captured.append(kwargs["skip_quant"])

        buf = SimpleNamespace(
            x=torch.empty((4, 128), dtype=torch.float8_e4m3fn),
            x_sf=torch.empty((4, 1), dtype=torch.int32),
            topk_idx=torch.empty((4, 8), dtype=torch.int32),
            topk_weights=torch.empty((4, 8), dtype=torch.float32),
            shared_l1_acts_sf=None,
        )
        other_buf = SimpleNamespace()
        bias = torch.zeros(16, dtype=torch.float32)
        topk_cfg = SimpleNamespace(
            top_k=8,
            renormalize=True,
            routed_scaling_factor=1.0,
            apply_routed_scaling_factor_on_output=False,
            allow_routed_experts_capture=False,
        )
        moe = SimpleNamespace(
            topk=SimpleNamespace(
                topk_config=topk_cfg,
                routing_inputs=lambda: (None, None),
            ),
            mega_shared_l1_weights=None,
            routed_scaling_factor_fused_in_topk=True,
            routed_scaling_factor=1.0,
        )
        logits = torch.zeros((4, 16), dtype=torch.float32)
        exec_stub = SimpleNamespace(
            moe=SimpleNamespace(expert_distribution_recorder_mode=None)
        )

        with (
            patch.object(mega_moe, "_fused_route_bias", return_value=bias),
            patch(
                "sglang.srt.layers.moe.topk.routing_simulation_enabled",
                return_value=False,
            ),
            patch("sglang.srt.runtime_context.get_exec", return_value=exec_stub),
            patch(
                "sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch.covered",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch.available",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch.sigmoid_topk_mega_pre_dispatch",
                side_effect=_fake_fused,
            ),
        ):
            # Exact match sets skip_quant=True and pops metadata.
            h = torch.zeros((4, 128), dtype=torch.bfloat16)
            h._mega_prequant_meta = (buf, 4, 0)
            self.assertTrue(mega_moe._fused_route_pre_dispatch(moe, h, logits, buf))
            self.assertEqual(captured[-1], True)
            self.assertNotIn("_mega_prequant_meta", h.__dict__)

            # Reusing the same tensor without fresh metadata fails closed.
            self.assertTrue(mega_moe._fused_route_pre_dispatch(moe, h, logits, buf))
            self.assertEqual(captured[-1], False)

            # Mismatched buf, token count, or shared_block_m fails closed.
            for bad_meta in (
                (other_buf, 4, 0),
                (buf, 8, 0),
                (buf, 4, 128),
            ):
                h = torch.zeros((4, 128), dtype=torch.bfloat16)
                h._mega_prequant_meta = bad_meta
                self.assertTrue(mega_moe._fused_route_pre_dispatch(moe, h, logits, buf))
                self.assertEqual(captured[-1], False)


@unittest.skipUnless(_is_sm100_cuda(), "Requires SM100/SM103 CUDA GPU")
class TestRmsnormMegaG32Cuda(unittest.TestCase):
    def test_fused_add_rmsnorm_mega_g32_bit_exact(self):
        from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
            sigmoid_topk_mega_pre_dispatch,
        )

        device = torch.device("cuda")
        hidden = 6144
        num_experts = 256
        top_k = 8
        eps = 1e-6
        torch.manual_seed(0)
        w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
        bias = torch.randn(num_experts, dtype=torch.float32, device=device)

        for m in (0, 7, 9, 16, 128, 256, 511, 512, 513, 4096, 8192):
            for shared_block_m in (0, 64, 128):
                with self.subTest(m=m, shared_block_m=shared_block_m):
                    x0 = torch.randn((m, hidden), dtype=torch.bfloat16, device=device)
                    r0 = torch.randn((m, hidden), dtype=torch.bfloat16, device=device)
                    logits = torch.randn(
                        (m, num_experts), dtype=torch.float32, device=device
                    )
                    max_m = max(m, 128)
                    sf_cols = hidden // 128

                    # Reference unfused path
                    x_ref = x0.clone()
                    r_ref = r0.clone()
                    bx_ref = torch.empty(
                        (max_m, hidden), dtype=torch.float8_e4m3fn, device=device
                    )
                    bsf_ref = torch.empty(
                        (max_m, sf_cols), dtype=torch.int32, device=device
                    )
                    idx_ref = torch.empty(
                        (max_m, top_k), dtype=torch.int64, device=device
                    )
                    tw_ref = torch.empty(
                        (max_m, top_k), dtype=torch.float32, device=device
                    )
                    if shared_block_m > 0:
                        sf_rows = (
                            (max_m + shared_block_m - 1)
                            // shared_block_m
                            * ((shared_block_m + 127) // 128 * 128)
                        )
                        sh_ref = torch.full(
                            (sf_cols, sf_rows), -1, dtype=torch.int32, device=device
                        ).t()
                        sh_cand = torch.full(
                            (sf_cols, sf_rows), -1, dtype=torch.int32, device=device
                        ).t()
                    else:
                        sh_ref = sh_cand = None

                    fused_add_rmsnorm(x_ref, r_ref, w, eps)
                    sigmoid_topk_mega_pre_dispatch(
                        logits,
                        bias,
                        x_ref,
                        bx_ref,
                        bsf_ref,
                        idx_ref,
                        tw_ref,
                        renormalize=True,
                        routed_scaling_factor=2.5,
                        apply_scale=True,
                        topk_weight_scale=1.0,
                        shared_x_sf=sh_ref,
                        shared_block_m=shared_block_m,
                        skip_quant=False,
                    )

                    # Candidate fused path
                    x_cand = x0.clone()
                    r_cand = r0.clone()
                    bx_cand = torch.empty_like(bx_ref)
                    bsf_cand = torch.empty_like(bsf_ref)
                    idx_cand = torch.empty_like(idx_ref)
                    tw_cand = torch.empty_like(tw_ref)

                    fused_add_rmsnorm_mega_g32(
                        x_cand,
                        r_cand,
                        w,
                        bx_cand,
                        bsf_cand,
                        eps,
                        shared_x_sf=sh_cand,
                        shared_block_m=shared_block_m,
                    )
                    sigmoid_topk_mega_pre_dispatch(
                        logits,
                        bias,
                        x_cand,
                        bx_cand,
                        bsf_cand,
                        idx_cand,
                        tw_cand,
                        renormalize=True,
                        routed_scaling_factor=2.5,
                        apply_scale=True,
                        topk_weight_scale=1.0,
                        shared_x_sf=sh_cand,
                        shared_block_m=shared_block_m,
                        skip_quant=True,
                    )

                    self.assertTrue(torch.equal(x_cand, x_ref))
                    self.assertTrue(torch.equal(r_cand, r_ref))
                    if m > 0:
                        self.assertTrue(
                            torch.equal(
                                bx_cand[:m].view(torch.uint8),
                                bx_ref[:m].view(torch.uint8),
                            )
                        )
                        self.assertTrue(torch.equal(bsf_cand[:m], bsf_ref[:m]))
                    self.assertTrue(torch.equal(idx_cand, idx_ref))
                    self.assertTrue(torch.equal(tw_cand, tw_ref))
                    if shared_block_m > 0 and m > 0:
                        padded_used = (
                            (m + shared_block_m - 1)
                            // shared_block_m
                            * ((shared_block_m + 127) // 128 * 128)
                        )
                        self.assertTrue(
                            torch.equal(sh_cand[:padded_used], sh_ref[:padded_used])
                        )

    def test_skip_bf16_out_bit_exact(self):
        device = torch.device("cuda")
        torch.manual_seed(1)
        w_h = torch.randn(6144, dtype=torch.bfloat16, device=device)
        w_q = torch.randn(2048, dtype=torch.bfloat16, device=device)
        w_k = torch.randn(512, dtype=torch.bfloat16, device=device)
        eps = 1e-6

        for m in (1, 16, 128, 4096):
            with self.subTest(m=m):
                x0 = torch.randn((m, 6144), dtype=torch.bfloat16, device=device)
                r0 = torch.randn((m, 6144), dtype=torch.bfloat16, device=device)

                # Plain rmsnorm_mxfp8_g32
                out_ref = torch.empty_like(x0)
                q_ref, sf_ref = rmsnorm_mxfp8_g32(x0, w_h, out_ref, eps)
                q_skip, sf_skip = rmsnorm_mxfp8_g32(
                    x0, w_h, None, eps, skip_bf16_out=True
                )
                self.assertTrue(
                    torch.equal(q_skip.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(sf_skip, sf_ref))

                # Fused-add rmsnorm_mxfp8_g32
                x_ref, r_ref = x0.clone(), r0.clone()
                q_ref, sf_ref = fused_add_rmsnorm_mxfp8_g32(x_ref, r_ref, w_h, eps)
                x_skip, r_skip = x0.clone(), r0.clone()
                q_skip, sf_skip = fused_add_rmsnorm_mxfp8_g32(
                    x_skip, r_skip, w_h, eps, skip_bf16_out=True
                )
                self.assertTrue(torch.equal(x_skip, x0))
                self.assertTrue(torch.equal(r_skip, r_ref))
                self.assertTrue(
                    torch.equal(q_skip.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(sf_skip, sf_ref))

                # Dual q/k rmsnorm_mxfp8_g32
                q0 = torch.randn((m, 2048), dtype=torch.bfloat16, device=device)
                k0 = torch.randn((m, 512), dtype=torch.bfloat16, device=device)
                qo_ref = torch.empty_like(q0)
                ko_ref = torch.empty_like(k0)
                qf_ref, qsf_ref = fused_dual_rmsnorm_mxfp8_g32(
                    q0, w_q, qo_ref, eps, k0, w_k, ko_ref, eps
                )
                ko_skip = torch.empty_like(k0)
                qf_skip, qsf_skip = fused_dual_rmsnorm_mxfp8_g32(
                    q0, w_q, None, eps, k0, w_k, ko_skip, eps, skip_q_out=True
                )
                self.assertTrue(torch.equal(ko_skip, ko_ref))
                self.assertTrue(
                    torch.equal(qf_skip.view(torch.uint8), qf_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qsf_skip, qsf_ref))

    def test_cuda_graph_capture_and_replay(self):
        from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
            sigmoid_topk_mega_pre_dispatch,
        )

        device = torch.device("cuda")
        m, hidden, num_experts, top_k = 128, 6144, 256, 8
        eps = 1e-6
        torch.manual_seed(2)
        w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
        bias = torch.randn(num_experts, dtype=torch.float32, device=device)
        x_in = torch.randn((m, hidden), dtype=torch.bfloat16, device=device)
        r_in = torch.randn((m, hidden), dtype=torch.bfloat16, device=device)
        logits = torch.randn((m, num_experts), dtype=torch.float32, device=device)

        x_buf = x_in.clone()
        r_buf = r_in.clone()
        bx = torch.empty((m, hidden), dtype=torch.float8_e4m3fn, device=device)
        bsf = torch.empty((m, hidden // 128), dtype=torch.int32, device=device)
        sh = torch.empty((hidden // 128, m), dtype=torch.int32, device=device).t()
        idx = torch.empty((m, top_k), dtype=torch.int64, device=device)
        tw = torch.empty((m, top_k), dtype=torch.float32, device=device)

        # Warmup outside capture
        fused_add_rmsnorm_mega_g32(
            x_buf, r_buf, w, bx, bsf, eps, shared_x_sf=sh, shared_block_m=128
        )
        sigmoid_topk_mega_pre_dispatch(
            logits,
            bias,
            x_buf,
            bx,
            bsf,
            idx,
            tw,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_scale=True,
            topk_weight_scale=1.0,
            shared_x_sf=sh,
            shared_block_m=128,
            skip_quant=True,
        )

        # Reference eager run
        x_ref, r_ref = x_in.clone(), r_in.clone()
        bx_ref, bsf_ref = torch.empty_like(bx), torch.empty_like(bsf)
        sh_ref = torch.empty((hidden // 128, m), dtype=torch.int32, device=device).t()
        idx_ref, tw_ref = torch.empty_like(idx), torch.empty_like(tw)
        fused_add_rmsnorm_mega_g32(
            x_ref,
            r_ref,
            w,
            bx_ref,
            bsf_ref,
            eps,
            shared_x_sf=sh_ref,
            shared_block_m=128,
        )
        sigmoid_topk_mega_pre_dispatch(
            logits,
            bias,
            x_ref,
            bx_ref,
            bsf_ref,
            idx_ref,
            tw_ref,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_scale=True,
            topk_weight_scale=1.0,
            shared_x_sf=sh_ref,
            shared_block_m=128,
            skip_quant=True,
        )

        g = torch.cuda.CUDAGraph()
        x_buf.copy_(x_in)
        r_buf.copy_(r_in)
        with torch.cuda.graph(g):
            fused_add_rmsnorm_mega_g32(
                x_buf, r_buf, w, bx, bsf, eps, shared_x_sf=sh, shared_block_m=128
            )
            sigmoid_topk_mega_pre_dispatch(
                logits,
                bias,
                x_buf,
                bx,
                bsf,
                idx,
                tw,
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_scale=True,
                topk_weight_scale=1.0,
                shared_x_sf=sh,
                shared_block_m=128,
                skip_quant=True,
            )

        for _ in range(5):
            x_buf.copy_(x_in)
            r_buf.copy_(r_in)
            bx.zero_()
            bsf.zero_()
            sh.zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(x_buf, x_ref))
            self.assertTrue(torch.equal(r_buf, r_ref))
            self.assertTrue(torch.equal(bx.view(torch.uint8), bx_ref.view(torch.uint8)))
            self.assertTrue(torch.equal(bsf, bsf_ref))
            self.assertTrue(torch.equal(sh, sh_ref))
            self.assertTrue(torch.equal(idx, idx_ref))
            self.assertTrue(torch.equal(tw, tw_ref))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
