"""Regression tests for scatter prefix offsets and padded expert indices."""

import unittest

import torch
import triton

from sglang.kernels.ops.moe.ep_moe_kernels import (
    _fwd_kernel_ep_scatter_1,
    _fwd_kernel_ep_scatter_1_sail,
    deepep_permute_triton_kernel,
    deepep_post_reorder_triton_kernel,
    ep_gather,
    ep_scatter,
    ep_scatter_from_psum,
    moe_permute,
    moe_unpermute,
    silu_and_mul_masked_post_quant_fwd,
    tma_align_input_scale,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "ep_scatter needs CUDA")
class TestEpScatter(CustomTestCase):
    def _check_prefix(self, counts, padded, block_e, num_warps, use_graph=False):
        starts = padded.cumsum(0) - padded
        total = padded.sum().item()
        # Build an independent reference for live rows and alignment/slack rows.
        expected = torch.full((total,), -1, dtype=torch.int32)
        for expert, (start, valid) in enumerate(zip(starts.tolist(), counts.tolist())):
            expected[start : start + valid] = expert

        counts_gpu, padded_gpu = counts.cuda(), padded.cuda()
        guard, poison = 128, 0x3F3F3F3F
        prefix_storage = torch.empty(
            counts.numel() + 2 * guard, device="cuda", dtype=torch.int32
        )
        index_storage = torch.empty(total + 2 * guard, device="cuda", dtype=torch.int32)

        def launch():
            # Poison the offsets every iteration, including inside graph replay.
            prefix_storage.fill_(poison)
            index_storage.fill_(poison)
            _fwd_kernel_ep_scatter_1[(counts.numel(),)](
                padded_gpu,
                counts_gpu,
                prefix_storage[guard:-guard],
                index_storage[guard:-guard],
                num_experts=counts.numel(),
                BLOCK_E=block_e,
                BLOCK_EXPERT_NUM=triton.next_power_of_2(counts.numel()),
                num_warps=num_warps,
            )

        launch()
        if use_graph:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
            run = graph.replay
        else:
            run = launch

        expected_prefix = torch.cat(
            [torch.full((guard,), poison), starts, torch.full((guard,), poison)]
        ).to(torch.int32)
        expected_indices = torch.cat(
            [torch.full((guard,), poison), expected, torch.full((guard,), poison)]
        ).to(torch.int32)
        for _ in range(10):
            run()
            torch.testing.assert_close(prefix_storage.cpu(), expected_prefix)
            torch.testing.assert_close(index_storage.cpu(), expected_indices)

    def test_prefix_and_padding(self):
        for experts in (1, 4, 64, 256, 288, 289):
            generator = torch.Generator().manual_seed(experts)
            cases = (
                torch.zeros(experts, dtype=torch.int32),
                torch.ones(experts, dtype=torch.int32),
                torch.randint(
                    0, 258, (experts,), generator=generator, dtype=torch.int32
                ),
            )
            for block_e in (64, 128):
                for num_warps in (4, 8):
                    for counts in cases:
                        with self.subTest(
                            experts=experts,
                            block_e=block_e,
                            num_warps=num_warps,
                            all_zero=not counts.any().item(),
                        ):
                            padded = triton.cdiv(counts, block_e) * block_e
                            self._check_prefix(counts, padded, block_e, num_warps)
                            # The compact layout puts graph-static slack in the
                            # last expert, even if that expert has no live rows.
                            padded = padded.clone()
                            padded[-1] += 2 * block_e
                            self._check_prefix(counts, padded, block_e, num_warps)

    def test_prefix_tile_boundaries(self):
        for block_e in (64, 128):
            counts = torch.tensor(
                [0, 1, block_e - 1, block_e, block_e + 1], dtype=torch.int32
            )
            padded = triton.cdiv(counts, block_e) * block_e
            with self.subTest(block_e=block_e):
                self._check_prefix(counts, padded, block_e, num_warps=8)

    def test_prefix_cuda_graph(self):
        block_e = 128
        counts = torch.arange(289, dtype=torch.int32) % 17
        padded = triton.cdiv(counts, block_e) * block_e
        padded[-1] += block_e
        self._check_prefix(counts, padded, block_e, num_warps=8, use_graph=True)

    def test_scatter_consumes_prefix(self):
        # Exercise experts across warp boundaries and non-power-of-two counts.
        experts, hidden, block_e = 289, 128, 128
        routes = torch.tensor(
            [[0, 32, 288], [31, 64, -1], [63, 256, 288], [255, 289, -1]],
            dtype=torch.int64,
        )
        valid_routes = routes[(routes >= 0) & (routes < experts)]
        counts = torch.bincount(valid_routes, minlength=experts).to(torch.int32)
        padded = triton.cdiv(counts, block_e) * block_e
        padded[-1] += block_e
        starts = padded.cumsum(0) - padded
        total = padded.sum().item()
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                x = torch.arange(routes.shape[0] * hidden).reshape(-1, hidden) % 16
                x = x.to(device="cuda", dtype=dtype)
                scales = torch.arange(1, routes.shape[0] + 1, device="cuda").float()
                scales = scales[:, None]
                output = torch.empty((total, hidden), device="cuda", dtype=dtype)
                output_scales = torch.empty((total, 1), device="cuda")
                indices = torch.empty(total, device="cuda", dtype=torch.int32)
                output_index = torch.empty_like(
                    routes, device="cuda", dtype=torch.int32
                )
                prefix = torch.full(
                    (experts,), 0x3F3F3F3F, device="cuda", dtype=torch.int32
                )
                ep_scatter(
                    x,
                    scales if dtype == torch.float8_e4m3fn else None,
                    routes.cuda(),
                    padded.cuda(),
                    counts.cuda(),
                    prefix,
                    output,
                    output_scales,
                    indices,
                    output_index,
                    expert_alignment=block_e,
                )
                destinations = output_index.cpu()
                # The second kernel advances the prefix entries as row cursors.
                torch.testing.assert_close(
                    prefix.cpu(), (starts + counts).to(torch.int32)
                )
                seen = set()
                for token, row in enumerate(routes.tolist()):
                    for slot, expert in enumerate(row):
                        dest = destinations[token, slot].item()
                        if not 0 <= expert < experts:
                            self.assertEqual(dest, -1)
                            continue
                        start = starts[expert].item()
                        self.assertTrue(start <= dest < start + counts[expert].item())
                        self.assertNotIn(dest, seen)
                        seen.add(dest)
                        self.assertEqual(indices[dest].item(), expert)
                        torch.testing.assert_close(
                            output[dest].float(), x[token].float()
                        )
                        if dtype == torch.float8_e4m3fn:
                            torch.testing.assert_close(
                                output_scales[dest], scales[token]
                            )

    def test_ep_gather_skips_negative_input_index(self):
        # Non-local expert routes keep non-negative global expert IDs while
        # ep_scatter writes output_index == -1; ep_gather must skip them.
        hidden, num_tokens, num_local, expert_start, block_e = 128, 4, 4, 4, 128
        routes = torch.tensor(
            [[4, 0], [1, 5], [8, -1], [0, 1]], dtype=torch.int64, device="cuda"
        )
        weights = torch.full((num_tokens, 2), 0.5, dtype=torch.float32, device="cuda")
        local_mask = (routes >= expert_start) & (routes < expert_start + num_local)
        counts = torch.bincount(
            routes[local_mask] - expert_start, minlength=num_local
        ).to(torch.int32)
        padded = triton.cdiv(counts, block_e) * block_e
        total = int(padded.sum().item())

        x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        start_loc = torch.empty(num_local, dtype=torch.int32, device="cuda")
        packed_in = torch.zeros((total, hidden), dtype=torch.bfloat16, device="cuda")
        m_indices = torch.empty(total, dtype=torch.int32, device="cuda")
        output_index = torch.empty_like(routes, dtype=torch.int32)

        ep_scatter(
            x,
            None,
            routes,
            padded,
            counts,
            start_loc,
            packed_in,
            None,
            m_indices,
            output_index,
            expert_alignment=block_e,
            expert_start=expert_start,
        )
        self.assertTrue((output_index[~local_mask] == -1).all())

        # Canary row immediately before packed_out catches negative-index reads.
        slab = torch.empty((total + 1, hidden), dtype=torch.bfloat16, device="cuda")
        slab[0].fill_(100.0)
        packed_out = slab[1:]
        packed_out.fill_(2.0)

        for scale in (1.0, 1.5):
            with self.subTest(routed_scaling_factor=scale):
                out = torch.empty(
                    (num_tokens, hidden), dtype=torch.bfloat16, device="cuda"
                )
                ep_gather(
                    packed_out,
                    routes,
                    weights,
                    output_index,
                    out,
                    routed_scaling_factor=scale,
                )
                expected = (
                    (local_mask.sum(dim=1, keepdim=True).float() * scale)
                    .to(torch.bfloat16)
                    .expand(num_tokens, hidden)
                )
                torch.testing.assert_close(out, expected)

    def test_scatter_1_masks_non_aligned_padded_counts(self):
        counts = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
        padded = torch.tensor([5, 7], dtype=torch.int32, device="cuda")
        total, guard, poison = int(padded.sum().item()), 256, 0x3F3F3F3F
        expected = torch.tensor(
            [0, 0, 0, -1, -1, 1, 1, 1, 1, -1, -1, -1], dtype=torch.int32, device="cuda"
        )
        for kernel in (_fwd_kernel_ep_scatter_1, _fwd_kernel_ep_scatter_1_sail):
            with self.subTest(kernel=kernel.__name__):
                prefix = torch.empty(2, dtype=torch.int32, device="cuda")
                buf = torch.full(
                    (total + 2 * guard,), poison, dtype=torch.int32, device="cuda"
                )
                kernel[(2,)](
                    padded,
                    counts,
                    prefix,
                    buf[guard:-guard],
                    num_experts=2,
                    BLOCK_E=128,
                    BLOCK_EXPERT_NUM=2,
                    num_warps=4,
                )
                self.assertTrue((buf[:guard] == poison).all())
                self.assertTrue((buf[-guard:] == poison).all())
                torch.testing.assert_close(buf[guard:-guard], expected)

    def test_scatter_and_gather_honor_stride1(self):
        hidden, num_tokens, experts, topk, block_e = 128, 4, 4, 2, 128
        x_buf = torch.randn(
            (num_tokens, hidden * 2), dtype=torch.bfloat16, device="cuda"
        )
        x_view = x_buf[:, ::2]
        topk_buf = torch.full(
            (num_tokens, topk * 2), 99, dtype=torch.int64, device="cuda"
        )
        topk_vals = torch.tensor(
            [[0, 2], [1, 3], [2, 0], [3, -1]], dtype=torch.int64, device="cuda"
        )
        topk_buf[:, ::2] = topk_vals
        topk_view = topk_buf[:, ::2]
        w_buf = torch.full(
            (num_tokens, topk * 2), 77.0, dtype=torch.float32, device="cuda"
        )
        w_vals = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.2, 0.8], [0.5, 0.5]],
            dtype=torch.float32,
            device="cuda",
        )
        w_buf[:, ::2] = w_vals
        w_view = w_buf[:, ::2]

        counts = torch.bincount(topk_vals[topk_vals >= 0], minlength=experts).to(
            torch.int32
        )
        padded = triton.cdiv(counts, block_e) * block_e
        total = int(padded.sum().item())

        out_buf = torch.full(
            (total, hidden * 2), -5.0, dtype=torch.bfloat16, device="cuda"
        )
        out_view = out_buf[:, ::2]
        idx_buf = torch.full(
            (num_tokens, topk * 2), -7, dtype=torch.int32, device="cuda"
        )
        idx_view = idx_buf[:, ::2]
        start_loc = torch.empty(experts, dtype=torch.int32, device="cuda")
        m_indices = torch.empty(total, dtype=torch.int32, device="cuda")

        ep_scatter(
            x_view,
            None,
            topk_view,
            padded,
            counts,
            start_loc,
            out_view,
            None,
            m_indices,
            idx_view,
            expert_alignment=block_e,
        )
        self.assertTrue((out_buf[:, 1::2] == -5.0).all())
        self.assertTrue((idx_buf[:, 1::2] == -7).all())

        for scale in (1.0, 1.5):
            with self.subTest(routed_scaling_factor=scale):
                g_buf = torch.full(
                    (num_tokens, hidden * 2), -9.0, dtype=torch.bfloat16, device="cuda"
                )
                g_view = g_buf[:, ::2]
                ep_gather(
                    out_view,
                    topk_view,
                    w_view,
                    idx_view,
                    g_view,
                    routed_scaling_factor=scale,
                )
                self.assertTrue((g_buf[:, 1::2] == -9.0).all())
                expected = torch.zeros(
                    (num_tokens, hidden), dtype=torch.float32, device="cuda"
                )
                for t in range(num_tokens):
                    for k in range(topk):
                        if topk_vals[t, k] >= 0:
                            expected[t] += x_view[t].float() * w_vals[t, k]
                torch.testing.assert_close(
                    g_view, (expected * scale).to(torch.bfloat16), atol=1e-2, rtol=1e-2
                )

    def test_empty_batch_ep_moe_kernels(self):
        hidden, experts, topk = 512, 4, 2
        x0 = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
        topk0 = torch.empty((0, topk), dtype=torch.int64, device="cuda")
        counts0 = torch.zeros(experts, dtype=torch.int32, device="cuda")
        padded0 = torch.zeros(experts, dtype=torch.int32, device="cuda")
        start_loc = torch.full((experts,), -99, dtype=torch.int32, device="cuda")
        out_t = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
        m_ind = torch.empty((0,), dtype=torch.int32, device="cuda")
        out_idx = torch.empty((0, topk), dtype=torch.int32, device="cuda")

        ep_scatter(
            x0, None, topk0, padded0, counts0, start_loc, out_t, None, m_ind, out_idx
        )
        torch.testing.assert_close(start_loc, torch.zeros_like(start_loc))
        ep_scatter_from_psum(
            x0, None, topk0, counts0, start_loc, out_t, None, m_ind, out_idx
        )
        w0 = torch.empty((0, topk), dtype=torch.float32, device="cuda")
        gout0 = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
        ep_gather(out_t, topk0, w0, out_idx, gout0, routed_scaling_factor=1.0)
        ep_gather(out_t, topk0, w0, out_idx, gout0, routed_scaling_factor=1.5)
        self.assertEqual(
            tma_align_input_scale(
                torch.empty((0, 4), dtype=torch.float32, device="cuda")
            ).shape,
            (0, 4),
        )
        silu_and_mul_masked_post_quant_fwd(
            torch.empty((experts, 4, 1024), dtype=torch.bfloat16, device="cuda"),
            torch.empty((experts, 4, 512), dtype=torch.float8_e4m3fn, device="cuda"),
            torch.empty((experts, 1, 4), dtype=torch.int32, device="cuda"),
            128,
            counts0,
            scale_ue8m0=True,
            num_real_tokens=0,
            topk=topk,
        )
        p_out, s2d, _ = moe_permute(x0, topk0.to(torch.int32), num_experts=experts)
        self.assertEqual(p_out.shape, (0, hidden))
        u_out = moe_unpermute(p_out, s2d, topk0.to(torch.int32), w0)
        self.assertEqual(u_out.shape, (0, hidden))

    def test_deep_gemm_no_combine_masks_non_local_and_empty_rows(self):
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            DeepGemmMoeQuantInfo,
            DeepGemmRunnerOutput,
            post_permute_deep_gemm_to_standard,
        )

        hidden = 16
        cfg = MoeRunnerConfig(
            num_experts=8, num_local_experts=4, top_k=2, no_combine=True
        )
        qinfo = DeepGemmMoeQuantInfo(
            w13_weight=torch.empty(0, device="cuda"),
            w2_weight=torch.empty(0, device="cuda"),
        )
        topk_ids = torch.tensor([[0, 4], [5, 1]], dtype=torch.int32, device="cuda")
        topk_weights = torch.full((2, 2), 0.5, dtype=torch.float32, device="cuda")
        src2dst = torch.tensor([[-1, 0], [1, -1]], dtype=torch.int32, device="cuda")
        rows = torch.tensor(
            [[7.0] * hidden, [3.0] * hidden], dtype=torch.bfloat16, device="cuda"
        )
        res = post_permute_deep_gemm_to_standard(
            DeepGemmRunnerOutput(hidden_states=rows),
            qinfo,
            cfg,
            {
                "hidden_states_shape": (2, hidden),
                "hidden_states_dtype": torch.bfloat16,
                "hidden_states_device": "cuda",
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
                "src2dst": src2dst,
            },
        )
        expected = torch.zeros((2, 2, hidden), dtype=torch.bfloat16, device="cuda")
        expected[0, 1] = 7.0
        expected[1, 0] = 3.0
        torch.testing.assert_close(res.hidden_states, expected)

        res_empty = post_permute_deep_gemm_to_standard(
            DeepGemmRunnerOutput(
                hidden_states=torch.empty(
                    (0, hidden), dtype=torch.bfloat16, device="cuda"
                )
            ),
            qinfo,
            cfg,
            {
                "hidden_states_shape": (2, hidden),
                "hidden_states_dtype": torch.bfloat16,
                "hidden_states_device": "cuda",
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
                "src2dst": torch.full((2, 2), -1, dtype=torch.int32, device="cuda"),
            },
        )
        torch.testing.assert_close(
            res_empty.hidden_states,
            torch.zeros((2, 2, hidden), dtype=torch.bfloat16, device="cuda"),
        )

    def test_int64_offsets_beyond_int32_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 12 * 1024**3:
            self.skipTest("Need >= 12 GiB free VRAM for >2^31-element int64 test")

        num_tokens, hidden = 262145, 8192
        x = torch.zeros((num_tokens, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        x[-1].fill_(2.0)
        src2dst = torch.full((num_tokens, 1), -1, dtype=torch.int32, device="cuda")
        src2dst[-1, 0] = 0
        topk_ids = torch.zeros((num_tokens, 1), dtype=torch.int32, device="cuda")
        topk_weights = torch.ones((num_tokens, 1), dtype=torch.float32, device="cuda")
        out_perm = torch.zeros((1, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        deepep_permute_triton_kernel[(num_tokens,)](
            x, out_perm, src2dst, topk_ids, None, 1, hidden, BLOCK_SIZE=512
        )
        self.assertTrue((out_perm[0].float() == 2.0).all())
        del x

        down = torch.full((1, hidden), 3.0, dtype=torch.bfloat16, device="cuda")
        out_re = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
        deepep_post_reorder_triton_kernel[(num_tokens,)](
            down,
            out_re,
            src2dst,
            topk_ids,
            topk_weights,
            1,
            hidden,
            1.0,
            BLOCK_SIZE=512,
        )
        self.assertTrue((out_re[-1] == 3.0).all())
        del down, out_re, src2dst, topk_ids, topk_weights, out_perm

        m, k = 16777217, 128
        sc = torch.zeros((m, k), dtype=torch.uint8, device="cuda")
        sc[-1].fill_(7)
        aligned = tma_align_input_scale(sc)
        self.assertTrue((aligned[-1] == 7).all())
        del sc, aligned


if __name__ == "__main__":
    unittest.main()
