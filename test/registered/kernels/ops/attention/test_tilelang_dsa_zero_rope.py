"""DSA packed-cache and TileLang kernels must accept GLM's 256+0 geometry without changing 512+64,
and the TileLang decode kernel must fit the per-block shared memory limit of the arch."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    _infer_dsa_dims,
    dequantize_k_cache,
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")


class TestPackedRowInference(CustomTestCase):
    def test_packed_width_maps_to_one_layout(self):
        """A 64-wide RoPE tail adds 128 bytes and a NoPE tile adds 132, so no width is ambiguous."""
        for packed_width, layout in {
            264: (256, 0),
            392: (256, 64),
            528: (512, 0),
            656: (512, 64),
        }.items():
            self.assertEqual(_infer_dsa_dims(packed_width), layout)
        with self.assertRaises(ValueError):
            _infer_dsa_dims(265)


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestScaledCacheLayouts(CustomTestCase):
    def test_quant_dequant_round_trip_and_paged_gather(self):
        """A 264-byte row must dequantize to 256 columns and gather by page like the 656-byte row."""
        torch.manual_seed(7)
        for dim_nope, dim_rope in ((256, 0), (512, 64)):
            with self.subTest(dim_nope=dim_nope, dim_rope=dim_rope):
                source = torch.randn(
                    8, 1, 1, dim_nope + dim_rope, device="cuda", dtype=torch.bfloat16
                )
                packed = quantize_k_cache(source, dv=dim_nope)
                restored = dequantize_k_cache(packed, dv=dim_nope)
                torch.testing.assert_close(restored, source, atol=0.08, rtol=0.08)

                pages = torch.tensor([7, 1, 1, 4], device="cuda", dtype=torch.int32)
                gathered = dequantize_k_cache_paged_dsa(packed, pages)
                expected = restored.view(8, 1, -1)[pages]
                torch.testing.assert_close(gathered, expected, atol=0, rtol=0)


def _torch_sparse_attention(q, kv, indices, scale, d_v):
    rows = indices[:, 0]
    valid = rows >= 0
    selected = kv[rows.clamp_min(0), 0]
    scores = torch.einsum("thd,tkd->thk", q.float(), selected.float()) * scale
    scores.masked_fill_(~valid[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(valid[:, None, :], probs, 0)
    return torch.einsum("thk,tkd->thd", probs, selected[..., :d_v].float()).to(
        torch.bfloat16
    )


@unittest.skipUnless(
    torch.cuda.is_available()
    and (
        (is_hip() and is_gfx95_supported())
        or (not is_hip() and torch.cuda.get_device_capability() >= (8, 9))
    ),
    "TileLang DSA requires gfx950 or SM89+ for these tests",
)
class TestTileLangDSAZeroRope(CustomTestCase):
    def _assert_matches_torch(self, use_fp8, d_v, d_tail):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        torch.manual_seed(7)
        tokens, heads, topk = 17, 64, 2112
        if not is_hip() and not use_fp8 and d_tail:
            # The existing CUDA BF16 tail kernel processes pairs of 128 rows.
            topk = 2304
        dim = d_v + d_tail
        q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(topk, 1, dim, device="cuda", dtype=torch.bfloat16)
        indices = torch.arange(topk, device="cuda", dtype=torch.int32)
        indices = indices.view(1, 1, topk).expand(tokens, -1, -1).clone()
        indices[..., 2051:] = -1  # padded rows must be masked, not gathered from slot 0
        if use_fp8:
            kv = kv.to(FP8_DTYPE)
        reference_q = q.to(FP8_DTYPE) if use_fp8 else q

        scale = 1.0 / math.sqrt(dim)
        expected = _torch_sparse_attention(reference_q, kv, indices, scale, d_v)
        # the partial/combine path returns [batch=1, tokens, heads, d_v]
        actual = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v).squeeze(0)
        torch.testing.assert_close(
            actual,
            expected,
            atol=0.20 if use_fp8 else 0.04,
            rtol=0.12 if use_fp8 else 0.04,
        )
        if use_fp8:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured.squeeze(0), actual, atol=0, rtol=0)

    def test_bf16_zero_rope_matches_torch(self):
        """Before the fix the BF16 partial kernel emitted zero-extent tail copies and failed to compile."""
        self._assert_matches_torch(use_fp8=False, d_v=256, d_tail=0)

    def test_fp8_zero_rope_matches_torch(self):
        """Before the fix the FP8 partial kernel asserted d_v == 512 and read four NoPE tiles."""
        self._assert_matches_torch(use_fp8=True, d_v=256, d_tail=0)

    def test_tail64_layout_unchanged_by_zero_tail_specialization(self):
        """The 512+64 path was rewritten into has_tail/num_main_tiles branches and must still match."""
        for use_fp8 in (False, True):
            with self.subTest(use_fp8=use_fp8):
                self._assert_matches_torch(use_fp8=use_fp8, d_v=512, d_tail=64)


@unittest.skipUnless(torch.cuda.is_available() and is_hip(), "HIP TileLang build")
class TestTileLangDSADecodeSharedMemoryBudget(CustomTestCase):
    def test_bf16_decode_partial_fits_a_64k_budget(self):
        """A 64-head block at one KV tile requested more shared memory than a 64 KiB arch has."""
        import tilelang
        import tvm
        from tvm.target import Target

        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            sparse_mla_fwd_decode_partial,
        )

        budget = 65536
        target = Target("hip -mcpu=gfx942")
        for heads in (16, 32, 64, 128):
            with self.subTest(heads=heads):
                tir = sparse_mla_fwd_decode_partial.get_tir(
                    heads,
                    512,
                    64,
                    2048,
                    block_I=32,
                    inner_iter=1,
                    threads=128,
                    smem_budget=budget,
                )
                with (
                    tvm.transform.PassContext(
                        opt_level=3, config=sparse_mla_fwd_decode_partial.pass_configs
                    ),
                    target,
                ):
                    lowered = tilelang.lower(tir, target=target)
                for kernel in lowered.device_mod.functions.values():
                    self.assertLessEqual(
                        int(kernel.attrs["dyn_shared_memory_buf"]), budget
                    )

    def test_bf16_q_in_registers_at_one_kv_tile_matches_torch(self):
        """64 heads that read one KV tile per block must launch within 64 KiB and match torch."""
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        torch.manual_seed(7)
        # Few enough tokens that every HIP arch reads one KV tile per block (inner_iter == 1).
        tokens, heads, topk, d_v, d_tail = 4, 64, 2048, 512, 64
        dim = d_v + d_tail
        q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(topk, 1, dim, device="cuda", dtype=torch.bfloat16)
        indices = torch.arange(topk, device="cuda", dtype=torch.int32)
        indices = indices.view(1, 1, topk).expand(tokens, -1, -1).clone()
        indices[..., 2011:] = -1
        scale = 1.0 / math.sqrt(dim)
        expected = _torch_sparse_attention(q, kv, indices, scale, d_v)

        arch = SimpleNamespace(smem_per_block_optin=65536)
        with mock.patch.object(tilelang_kernel, "current_arch", return_value=arch):
            actual = tilelang_kernel.tilelang_sparse_fwd(
                q, kv, indices, scale, d_v=d_v
            ).squeeze(0)
        torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)


if __name__ == "__main__":
    unittest.main()
