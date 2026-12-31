"""DSA packed-cache and TileLang kernels must accept GLM's 256+0 geometry without changing 512+64."""

import itertools
import math
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    _infer_dsa_dims,
    dequantize_k_cache,
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.utils import is_gfx95_supported, is_hip, is_sm90_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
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

                # Five rows: the gather's last program holds one row and three pad lanes.
                pages = torch.tensor([7, 1, 1, 4, 2], device="cuda", dtype=torch.int32)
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

        if not is_hip() and not use_fp8:
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
                _use_cuda_bf16_split,
            )

            # These cases cover the single-pass v1/v2 kernels; the split path has its own test.
            self.assertFalse(_use_cuda_bf16_split(num_tokens=tokens, num_heads=heads))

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

    def test_fp8_masked_rows_ignore_nonfinite_padding_slot(self):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        for d_v, d_tail in ((256, 0), (512, 64)):
            with self.subTest(d_v=d_v, d_tail=d_tail):
                dim = d_v + d_tail
                q = torch.zeros((2, 64, dim), device="cuda", dtype=torch.bfloat16)
                kv = torch.ones((33, 1, dim), device="cuda", dtype=FP8_DTYPE)
                indices = torch.full((2, 1, 2112), -1, device="cuda", dtype=torch.int32)
                indices[0, 0, :32] = torch.arange(
                    1, 33, device="cuda", dtype=torch.int32
                )
                scale = 1 / math.sqrt(dim)

                expected = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                kv[0].fill_(float("nan"))
                actual = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(torch.count_nonzero(actual[:, 1]).item(), 0)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                graph.replay()
                torch.testing.assert_close(captured, expected, atol=0, rtol=0)

    def test_tail64_layout_unchanged_by_zero_tail_specialization(self):
        """The 512+64 path was rewritten into has_tail/num_main_tiles branches and must still match."""
        for use_fp8 in (False, True):
            with self.subTest(use_fp8=use_fp8):
                self._assert_matches_torch(use_fp8=use_fp8, d_v=512, d_tail=64)

    @unittest.skipUnless(is_sm90_supported(), "SM90 prefill tile")
    def test_cuda_bf16_eight_head_prefill_tile_matches_stock_bits(self):
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        torch.manual_seed(7)
        tokens, heads, d_v, topk = 1024, 8, 512, 2112
        q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4096, 1, d_v, device="cuda", dtype=torch.bfloat16)
        indices = torch.randint(
            4096, (tokens, 1, topk), device="cuda", dtype=torch.int32
        )
        indices[..., 2051:] = -1
        indices[0, :, 1:] = -1
        indices[1] = -1
        indices[2, :, :2048] = -1
        scale = 256**-0.5
        factory = tilelang_kernel.sparse_attention_fwd_kernel_v1
        # With two KV tiles, TileLang can alias the reduction workspace and scores.
        for rows, width, expected_threads in (
            (1024, 128, 128),
            (1023, topk, 256),
            (1024, topk, 128),
        ):
            with self.subTest(rows=rows, topk=width):
                indices_slice = indices[:rows, :, :width].contiguous()
                stock = factory(heads, d_v, 0, width, sm_scale=scale)
                with mock.patch.object(
                    tilelang_kernel, "sparse_attention_fwd_kernel_v1", wraps=factory
                ) as dispatch:
                    result = tilelang_kernel.tilelang_sparse_fwd(
                        q[:rows], kv, indices_slice, scale
                    )
                self.assertEqual(
                    dispatch.call_args.kwargs.get("threads", 256), expected_threads
                )
                expected = stock(q[None, :rows], kv[None], indices_slice[None])
                # Compare BF16 bits, including masked-row NaNs and signed zeros.
                torch.testing.assert_close(
                    result.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
                )
                if rows == tokens and width == topk:
                    reference = _torch_sparse_attention(
                        q[::128], kv, indices[::128], scale, d_v
                    )
                    torch.testing.assert_close(
                        result[0, ::128], reference, atol=0.04, rtol=0.04
                    )

    @unittest.skipUnless(is_sm90_supported(), "CUDA BF16 split dispatch is SM90-only")
    def test_cuda_bf16_split_gate_scales_with_heads(self):
        """Split cost grows with tokens * padded heads, so 64/128-head ranks must stop splitting at 16/8 tokens, not 64."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            _use_cuda_bf16_split,
        )

        for heads, last_split_tokens in ((64, 16), (128, 8)):
            with self.subTest(heads=heads):
                for tokens, expected in (
                    (last_split_tokens, True),
                    (last_split_tokens + 1, False),
                ):
                    self.assertEqual(
                        _use_cuda_bf16_split(num_tokens=tokens, num_heads=heads),
                        expected,
                        f"{tokens=}",
                    )
        # The combine kernel reduces 4 heads per block.
        self.assertFalse(_use_cuda_bf16_split(num_tokens=1, num_heads=6))

    @unittest.skipUnless(is_sm90_supported(), "CUDA BF16 split dispatch is SM90-only")
    def test_cuda_bf16_small_batch_split_matches_torch_and_graph(self):
        """Both sides of the 8-head cutoff must take the expected kernel and match torch, eager and under graph replay."""
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        # GLM-5.3-Flash at TP8: 8 heads (padded to 16 in-kernel), 512+0 latent,
        # k-pool topk 2048 + tail padded to 2112 with masked columns.
        heads, d_v, topk, kv_len = 8, 512, 2112, 4096
        torch.manual_seed(7)
        kv = torch.randn(kv_len, 1, d_v, device="cuda", dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(d_v)
        for tokens, expect_split in ((64, True), (65, False)):
            with self.subTest(tokens=tokens):
                q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
                indices = torch.randint(
                    0, kv_len, (tokens, 1, topk), device="cuda", dtype=torch.int32
                )
                indices[..., 2051:] = -1
                indices[0, :, 1:] = -1  # a row with one live column
                expected = _torch_sparse_attention(q, kv, indices, scale, d_v)
                with mock.patch.object(
                    tilelang_kernel,
                    "sparse_mla_fwd_decode_partial",
                    wraps=tilelang_kernel.sparse_mla_fwd_decode_partial,
                ) as partial_factory:
                    actual = tilelang_kernel.tilelang_sparse_fwd(
                        q, kv, indices, scale, d_v=d_v
                    )
                self.assertEqual(partial_factory.called, expect_split)
                torch.testing.assert_close(
                    actual.squeeze(0), expected, atol=0.04, rtol=0.04
                )

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = tilelang_kernel.tilelang_sparse_fwd(
                        q, kv, indices, scale, d_v=d_v
                    )
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured, actual, atol=0, rtol=0)

    @unittest.skipUnless(is_sm90_supported(), "TileLang bounded top-k path uses SM90")
    def test_cuda_bf16_bounded_split_matches_fixed_on_graph_replay(self):
        for tokens, group_first in ((32, True), (40, False), (48, True), (64, True)):
            with self.subTest(tokens=tokens):
                self._assert_cuda_bf16_bounded_split_matches_fixed(tokens, group_first)

    def _assert_cuda_bf16_bounded_split_matches_fixed(self, tokens, group_first):
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        heads, d_v, topk, kv_len = 8, 512, 2112, 4096
        torch.manual_seed(42)
        q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(kv_len, 1, d_v, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(kv_len, (tokens, 1, topk), device="cuda", dtype=torch.int32)
        cols = torch.arange(topk, device="cuda")
        indices = torch.empty_like(ids)
        lengths = torch.empty(tokens, device="cuda", dtype=torch.int32)
        scale = 0.0625
        partial_inputs = (q.unsqueeze(0), kv.unsqueeze(0), indices.unsqueeze(0))
        fixed_partial = tilelang_kernel.sparse_mla_fwd_decode_partial(
            heads, d_v, 0, topk, sm_scale=scale
        )
        bounded_partial = tilelang_kernel.sparse_mla_fwd_decode_partial(
            heads,
            d_v,
            0,
            topk,
            sm_scale=scale,
            use_topk_lengths=True,
            use_group_first=group_first,
        )

        def write_indices(values):
            values = torch.tensor(values, dtype=lengths.dtype, device=lengths.device)
            lengths.copy_(values.repeat(tokens // values.numel()))
            indices.copy_(ids.masked_fill(cols >= lengths[:, None, None], -1))

        def bounded():
            return tilelang_kernel.tilelang_sparse_fwd(
                q, kv, indices, scale, d_v, lengths, use_split_topk_lengths=True
            )

        write_indices([0, 1, 63, 64, 65, 2048, 2049, 2051])
        with mock.patch.object(
            tilelang_kernel,
            "sparse_mla_fwd_decode_partial",
            wraps=tilelang_kernel.sparse_mla_fwd_decode_partial,
        ) as partial_factory:
            bounded()
            self.assertTrue(partial_factory.call_args.kwargs["use_topk_lengths"])
            self.assertEqual(
                partial_factory.call_args.kwargs["use_group_first"], group_first
            )
            tilelang_kernel.tilelang_sparse_fwd(
                q[-1:],
                kv,
                indices[-1:],
                scale,
                d_v,
                lengths[-1:],
                use_split_topk_lengths=True,
            )
            self.assertFalse(partial_factory.call_args.kwargs["use_topk_lengths"])
        bounded_partial(*partial_inputs, lengths)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            partial, lse = bounded_partial(*partial_inputs, lengths)
            captured = bounded()

        for values in (
            [0, 1, 63, 64, 65, 2048, 2049, 2051],
            [257, 256, 127, 131, 2048, 2051, 1, 0],
        ):
            write_indices(values)
            expected_partial, expected_lse = fixed_partial(*partial_inputs)
            expected = tilelang_kernel.tilelang_sparse_fwd(q, kv, indices, scale, d_v)
            graph.replay()
            self.assertTrue(
                torch.equal(
                    partial.view(torch.int16), expected_partial.view(torch.int16)
                )
            )
            self.assertTrue(
                torch.equal(lse.view(torch.int32), expected_lse.view(torch.int32))
            )
            self.assertTrue(
                torch.equal(captured.view(torch.int16), expected.view(torch.int16))
            )

    @unittest.skipUnless(is_sm90_supported(), "TileLang bounded top-k path uses SM90")
    def test_cuda_bf16_topk_lengths_change_on_graph_replay(self):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

        tokens, heads, d_v, topk = 128, 8, 512, 2112
        torch.manual_seed(42)
        q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4096, 1, d_v, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(4096, (tokens, 1, topk), device="cuda", dtype=torch.int32)
        cols = torch.arange(topk, device="cuda")
        indices = torch.empty_like(ids)
        lengths = torch.empty(tokens, device="cuda", dtype=torch.int32)
        scale = 0.0625

        def write_indices(values):
            values = torch.tensor(values, dtype=lengths.dtype, device=lengths.device)
            lengths.copy_(values.repeat(tokens // values.numel()))
            indices.copy_(ids.masked_fill(cols >= lengths[:, None, None], -1))

        def bounded():
            return tilelang_sparse_fwd(q, kv, indices, scale, d_v, lengths)

        # Includes all-masked padding, partial KV tiles, and 2048+KPool tails.
        write_indices([0, 1, 63, 64, 65, 2048, 2049, 2051])
        bounded()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = bounded()

        for values in (
            [0, 1, 63, 64, 65, 2048, 2049, 2051],
            [257, 256, 127, 131, 2048, 2051, 1, 0],
        ):
            write_indices(values)
            expected = tilelang_sparse_fwd(q, kv, indices, scale, d_v)
            graph.replay()
            self.assertTrue(
                torch.equal(captured.view(torch.int16), expected.view(torch.int16))
            )


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "the partial/combine TileLang DSA path runs on gfx950",
)
class TestTileLangDSABatchInvariant(CustomTestCase):
    def test_rows_do_not_depend_on_the_batch_token_count(self):
        """In batch-invariant mode a row's output must not change with the number of tokens in the call:
        the kernel used to group a row's selected key blocks by the call's token count."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        torch.manual_seed(11)
        heads, d_v = 64, 256
        # 2,112 = GLM-5.3-Flash's 2,048 selected keys plus its padded tail columns: 33 blocks.
        for topk, use_fp8 in itertools.product((2048, 2112), (False, True)):
            with (
                self.subTest(topk=topk, use_fp8=use_fp8),
                set_batch_invariant_mode(True),
            ):
                tokens = 4096
                q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
                kv = torch.randn(topk, 1, d_v, device="cuda", dtype=torch.bfloat16)
                if use_fp8:
                    kv = kv.to(FP8_DTYPE)
                indices = torch.randperm(topk, device="cuda").to(torch.int32)
                indices = indices.view(1, 1, topk).expand(tokens, -1, -1).clone()
                indices[..., topk - 148 :] = -1
                scale = 1.0 / math.sqrt(d_v)
                full = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v).squeeze(0)
                for rows in (1, 3, 300):
                    part = tilelang_sparse_fwd(
                        q[:rows].contiguous(),
                        kv,
                        indices[:rows].contiguous(),
                        scale,
                        d_v=d_v,
                    ).squeeze(0)
                    self.assertTrue(torch.equal(part, full[:rows]), f"rows={rows}")


if __name__ == "__main__":
    unittest.main()
