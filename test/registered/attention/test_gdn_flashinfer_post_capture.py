import unittest

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    FlashInferGDNKernel,
)
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import arena_of

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "Checks the FlashInfer GDN decode on SM90",
)
class TestFlashInferPostCaptureState(CustomTestCase):
    def test_padded_graph_reads_only_finalized_backing(self):
        """Padded SM90 replay must not index the unbacked tail of captured state views."""
        state_spec = MambaSubPoolSpec(
            name="mamba",
            layer_num=1,
            grow_direction="up",
            conv_state_shapes=((1, 16),),
            conv_dtype=torch.float32,
            temporal_state_shape=(1, 128, 128),
            temporal_dtype=torch.float32,
        )
        full_spec = MHASubPoolSpec(
            name="full",
            layer_num=1,
            head_num=1,
            head_dim=128,
            store_dtype=torch.bfloat16,
            grow_direction="down",
        )
        arena = arena_of(
            [state_spec, full_spec],
            total_bytes=64 << 20,
            device="cuda",
            post_capture_active=True,
        )
        states = state_spec.views(arena)[1][0]
        identity = (states.data_ptr(), tuple(states.shape), tuple(states.stride()))
        self.assertNotEqual(states.stride(0), states[0].numel())
        kernel = FlashInferGDNKernel()
        self.assertFalse(kernel.use_state_pool)
        torch.manual_seed(42)
        q = torch.randn((1, 3, 1, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        a = torch.zeros((1, 3, 1), dtype=torch.bfloat16, device="cuda")
        b = torch.zeros_like(a)
        A_log = torch.zeros(1, dtype=torch.float32, device="cuda")
        dt_bias = torch.zeros(1, dtype=torch.bfloat16, device="cuda")
        indices = torch.zeros(3, dtype=torch.int32, device="cuda")
        starts = torch.arange(4, dtype=torch.int32, device="cuda")

        def forward():
            return kernel.decode(
                q,
                k,
                v,
                a,
                b,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=states,
                cache_indices=indices,
                query_start_loc=starts,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = forward()
        arena.finalize_backing(4 << 20)
        self.assertEqual(
            identity, (states.data_ptr(), tuple(states.shape), tuple(states.stride()))
        )
        tail_offset = (
            states.data_ptr()
            - arena.raw.data_ptr()
            + (states.shape[0] - 1) * states.stride(0) * states.element_size()
        )
        self.assertGreaterEqual(tail_offset, arena.backed_bytes)
        states[1:3].copy_(torch.randn_like(states[1:3]) * 0.01)
        reference = states[:3].clone()
        for slot in (1, 2, 1):
            indices.copy_(
                torch.tensor([slot, -1, -1], dtype=torch.int32, device="cuda")
            )
            expected = kernel.decode(
                q[:, :1],
                k[:, :1],
                v[:, :1],
                a[:, :1],
                b[:, :1],
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=reference,
                cache_indices=indices[:1],
                query_start_loc=starts[:2],
            )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output[:, :1], expected, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(
                states[1:3], reference[1:3], rtol=1e-4, atol=1e-4
            )
            self.assertEqual(torch.count_nonzero(output[:, 1:]).item(), 0)
            self.assertEqual(torch.count_nonzero(states[0]).item(), 0)
        before_idle = states[:3].clone()
        indices.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(states[:3], before_idle)
        self.assertEqual(torch.count_nonzero(output).item(), 0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "Checks the FlashInfer GDN decode on SM90",
)
class TestFlashInferSm90InPlaceDecode(CustomTestCase):
    def test_in_place_decode_matches_triton(self):
        """In-place pool decode matches the Triton decode on live lanes and touches no
        slot but theirs and the slot-0 sink of the -1 padded lanes."""
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        heads, v_heads, dim = 16, 32, 128
        kernel = FlashInferGDNKernel()
        reference_kernel = TritonGDNKernel()
        for state_dtype in (torch.bfloat16, torch.float32):
            for batch in (1, 5, 64):
                with self.subTest(state_dtype=state_dtype, batch=batch):
                    torch.manual_seed(batch)
                    pool = 2 * batch + 4
                    states = (
                        torch.randn(pool, v_heads, dim, dim, device="cuda") * 0.1
                    ).to(state_dtype)
                    states[0].zero_()
                    indices = (torch.randperm(pool - 1, device="cuda")[:batch] + 1).to(
                        torch.int32
                    )
                    # CUDA graph padding: the tail lanes carry -1.
                    live = batch - batch // 4
                    indices[live:] = -1
                    rows = indices[:live].long()
                    q = torch.randn(
                        (1, batch, heads, dim), dtype=torch.bfloat16, device="cuda"
                    )
                    k = torch.randn_like(q)
                    v = torch.randn(
                        (1, batch, v_heads, dim), dtype=torch.bfloat16, device="cuda"
                    )
                    a = torch.randn(
                        (batch, v_heads), dtype=torch.bfloat16, device="cuda"
                    )
                    b = torch.randn_like(a)
                    A_log = torch.randn(v_heads, device="cuda") * 0.5
                    dt_bias = torch.randn(v_heads, device="cuda") * 0.5
                    starts = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
                    reference = states.clone()

                    def run(decoder, pool_states):
                        return decoder.decode(
                            q,
                            k,
                            v,
                            a,
                            b,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            ssm_states=pool_states,
                            cache_indices=indices,
                            query_start_loc=starts,
                        )

                    expected = run(reference_kernel, reference)
                    out = run(kernel, states)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        out[:, :live], expected[:, :live], rtol=0, atol=2e-4
                    )
                    torch.testing.assert_close(
                        states[rows].float(),
                        reference[rows].float(),
                        rtol=0,
                        atol=4e-3 if state_dtype == torch.bfloat16 else 1e-5,
                    )
                    untouched = torch.ones(pool, dtype=torch.bool, device="cuda")
                    untouched[rows] = False
                    untouched[0] = False
                    torch.testing.assert_close(
                        states[untouched], reference[untouched], rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
