"""KDA prefill convolution layout and graph capture with variable token counts.

Graph capture cannot read host token counts (``extend_seq_lens_cpu``,
``logical_num_tokens``) without specializing on them, and cannot trace host
syncs with a data-dependent length. Each graph test compiles one helper with
``fullgraph=True`` and checks it against the eager result.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.kda import (
    _compiled_chunk_index_capacity,
    _prepare_kda_chunk_indices,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import CAUSAL_CONV1D_FWD_BLOCK_M
from sglang.srt.layers.attention.linear import kda_backend
from sglang.srt.layers.attention.linear.kda_backend import (
    _compiled_conv_block_table,
    _mask_kda_padding_rows,
    _restore_kda_token_padding,
    _trim_kda_token_padding,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _output_nodes(gm: torch.fx.GraphModule) -> list:
    (output,) = [node for node in gm.graph.nodes if node.op == "output"]
    return list(output.args[0])


class TestKDAChunkIndicesUnderCompile(CustomTestCase):
    def setUp(self):
        torch._dynamo.reset()

    def test_chunk_indices_accept_data_dependent_sequence_lengths(self):
        """The table was built with a loop over ``.tolist()`` of the chunk
        counts, a host sync with a data-dependent length. Under capture it is
        padded to a fixed capacity; padded rows point past the last sequence."""

        def prepare_bounded(
            cu_seqlens: torch.Tensor, token_storage: torch.Tensor
        ) -> torch.Tensor:
            return prepare_chunk_indices.__wrapped__(
                cu_seqlens,
                64,
                _compiled_chunk_index_capacity(token_storage.shape[0], cu_seqlens, 64),
            )

        compiled_prepare = torch.compile(
            prepare_bounded, backend="eager", dynamic=True, fullgraph=True
        )
        for dtype in (torch.int32, torch.int64):
            for cu_seqlens, expected in (
                ([0, 130, 194], [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]),
                (
                    [0, 64, 65, 193],
                    [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4]],
                ),
            ):
                with self.subTest(dtype=dtype, cu_seqlens=cu_seqlens):
                    with torch._dynamo.config.patch(capture_scalar_outputs=True):
                        actual = compiled_prepare(
                            torch.tensor(cu_seqlens, dtype=dtype),
                            torch.empty(cu_seqlens[-1]),
                        )
                    torch.testing.assert_close(
                        actual, torch.tensor(expected, dtype=dtype)
                    )

    def test_chunk_indices_reject_a_capacity_below_the_chunk_count(self):
        with self.assertRaises(RuntimeError):
            prepare_chunk_indices.__wrapped__(
                torch.tensor([0, 130], dtype=torch.int32), 64, 2
            )

    def test_eager_chunk_indices_are_unchanged(self):
        torch.testing.assert_close(
            prepare_chunk_indices.__wrapped__(
                torch.tensor([0, 130, 194, 195], dtype=torch.int64), 64
            ),
            torch.tensor([[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]], dtype=torch.int64),
        )

    def test_eager_kda_callers_share_the_cached_table(self):
        """Passing an explicit capacity of None made the KDA calls miss the cache
        entry of the other FLA callers, so eager prefill built the table twice."""
        cu_seqlens = torch.tensor([0, 130, 194], dtype=torch.int32)
        shared = prepare_chunk_indices(cu_seqlens, 64)
        self.assertIs(_prepare_kda_chunk_indices(cu_seqlens, 64, 194), shared)

    def test_tensor_cache_adds_no_graph_outputs(self):
        """``tensor_cache`` appends its arguments to a Python list. Traced, the
        symbolic capacity became an extra graph output."""
        graphs = []

        def record_graph(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        def prepare_cached(
            cu_seqlens: torch.Tensor, token_storage: torch.Tensor
        ) -> torch.Tensor:
            return prepare_chunk_indices(
                cu_seqlens,
                64,
                _compiled_chunk_index_capacity(token_storage.shape[0], cu_seqlens, 64),
            )

        compiled = torch.compile(
            prepare_cached, backend=record_graph, dynamic=True, fullgraph=True
        )
        torch.testing.assert_close(
            compiled(torch.tensor([0, 130, 194], dtype=torch.int32), torch.empty(194)),
            torch.tensor(
                [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]], dtype=torch.int32
            ),
        )
        self.assertTrue(graphs)
        for gm in graphs:
            self.assertEqual(len(_output_nodes(gm)), 1)


class TestKDAPrefillConvLayout(CustomTestCase):
    def test_flashkda_strided_projection(self):
        """FlashKDA needs contiguous equal-width planes from strided projection rows.
        CPU and unequal-width projections must retain the packed layout."""

        def identity_conv(x, weight, bias, *, output_split_size, **kwargs):
            if output_split_size:
                return torch.stack(x.T.split(output_split_size, dim=-1))
            return x.T.contiguous().T

        # The fused projection leaves extra columns between QKV rows.
        qkv = torch.arange(48, dtype=torch.float32).view(3, 16)[:, :12]
        for cpu, widths, row_stride in (
            (False, (4, 4, 4), 4),
            (False, (6, 3, 3), 12),
            (False, (3, 6, 3), 12),
            (False, (3, 3, 6), 12),
            (True, (4, 4, 4), 12),
        ):
            with (
                self.subTest(cpu=cpu, widths=widths),
                patch.object(kda_backend, "causal_conv1d_fn", identity_conv),
                patch.object(kda_backend, "is_cpu", return_value=cpu),
            ):
                layer = RadixLinearAttention(
                    layer_id=0,
                    num_q_heads=1,
                    num_k_heads=1,
                    num_v_heads=1,
                    head_q_dim=widths[0],
                    head_k_dim=widths[1],
                    head_v_dim=widths[2],
                )
                planes = kda_backend.KDAAttnBackend._convolve_prefill(
                    prefill_backend=LinearAttnKernelBackend.FLASHKDA,
                    layer=layer,
                    mixed_qkv=qkv.contiguous() if cpu else qkv,
                    conv_states=torch.zeros(1, 12, 3),
                    cache_indices=torch.tensor([0], dtype=torch.int32),
                    query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
                    has_initial_state=torch.tensor([False]),
                    seq_lens_cpu=[3],
                )
                torch.testing.assert_close(planes, qkv.split(widths, dim=-1))
                for plane in planes:
                    self.assertEqual(plane.stride(), (row_stride, 1))


class TestKDABackendPrefillUnderCompile(CustomTestCase):
    def setUp(self):
        torch._dynamo.reset()

    def test_conv_block_table_is_a_tensor_built_on_device(self):
        """The conv launch grid was sized from ``extend_seq_lens_cpu``, so a
        graph warmed up on a one-token batch guarded on that length."""
        self.assertIsNone(
            _compiled_conv_block_table(torch.tensor([0, 1], dtype=torch.int32), 1)
        )
        graphs = []

        def record_graph(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        def build_table(
            cu_seqlens: torch.Tensor, token_storage: torch.Tensor
        ) -> torch.Tensor:
            return _compiled_conv_block_table(cu_seqlens, token_storage.shape[0])

        compiled = torch.compile(
            build_table, backend=record_graph, dynamic=True, fullgraph=True
        )
        block = CAUSAL_CONV1D_FWD_BLOCK_M
        for cu_seqlens, expected in (
            ([0, 1], [[0, 0], [0, 1]]),
            # Two chunks per sequence; the last two rows pad the table to its capacity.
            (
                [0, block + 2, 3 * block + 2],
                [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [1, 3]],
            ),
        ):
            with self.subTest(cu_seqlens=cu_seqlens):
                torch.testing.assert_close(
                    compiled(
                        torch.tensor(cu_seqlens, dtype=torch.int32),
                        torch.empty(cu_seqlens[-1]),
                    ),
                    torch.tensor(expected, dtype=torch.int32),
                )
        for gm in graphs:
            for value in _output_nodes(gm):
                self.assertIsInstance(value.meta["example_value"], torch.Tensor)

    def test_verify_trims_strided_gate_on_token_axis(self):
        # Two requests with six verify tokens each, plus four MoE padding rows.
        padded, heads, dim = 16, 16, 128
        d = heads * dim
        projection = torch.randn(padded, 5 * d, dtype=torch.bfloat16)
        qkv, gate, _ = projection.split((3 * d, d, d), dim=-1)
        beta = torch.randn(1, padded, heads, dtype=torch.bfloat16)
        for tokens in (0, 12, padded):
            for raw in (gate, gate.unsqueeze(0), gate.view(1, padded, heads, dim)):
                with self.subTest(tokens=tokens, shape=raw.shape):
                    q, a, b = _trim_kda_token_padding(qkv, raw, beta, tokens)
                    torch.testing.assert_close(q, qkv[:tokens])
                    torch.testing.assert_close(b, beta[:, :tokens])
                    actual = a.view(1, tokens, heads, dim)
                    expected = gate[:tokens].view(1, tokens, heads, dim)
                    torch.testing.assert_close(actual, expected)
                    if tokens:
                        self.assertEqual(actual.data_ptr(), gate.data_ptr())
                        self.assertEqual(actual.stride(1), projection.stride(0))

    def test_token_padding_accepts_a_data_dependent_logical_size(self):
        def round_trip_padding(
            mixed_qkv: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            logical_size: torch.Tensor,
        ) -> torch.Tensor:
            logical_num_tokens = int(logical_size[0])
            physical_num_tokens = mixed_qkv.shape[0]
            mixed_qkv, a, b = _trim_kda_token_padding(
                mixed_qkv, a, b, logical_num_tokens
            )
            core_attn_out = mixed_qkv.unsqueeze(0) + a + b
            return _restore_kda_token_padding(
                core_attn_out, logical_num_tokens, physical_num_tokens
            )

        mixed_qkv = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        a = torch.ones(1, 5, 4)
        b = torch.full((1, 5, 4), 2.0)
        with torch._dynamo.config.patch(capture_scalar_outputs=True):
            compiled = torch.compile(
                round_trip_padding, backend="eager", dynamic=True, fullgraph=True
            )
            for logical_num_tokens in (3, 5):
                with self.subTest(logical_num_tokens=logical_num_tokens):
                    actual = compiled(
                        mixed_qkv, a, b, torch.tensor([logical_num_tokens])
                    )
                    expected = torch.zeros(1, 5, 4)
                    expected[:, :logical_num_tokens] = (
                        mixed_qkv[:logical_num_tokens].unsqueeze(0)
                        + a[:, :logical_num_tokens]
                        + b[:, :logical_num_tokens]
                    )
                    torch.testing.assert_close(actual, expected)

    def test_padding_rows_are_zeroed_without_a_host_token_count(self):
        compiled = torch.compile(
            _mask_kda_padding_rows, backend="eager", dynamic=True, fullgraph=True
        )
        core_attn_out = torch.arange(30, dtype=torch.float32).reshape(1, 5, 2, 3)
        core_attn_out[:, 3:] = float("nan")
        expected = core_attn_out.clone()
        expected[:, 3:] = 0
        torch.testing.assert_close(
            compiled(core_attn_out, torch.tensor([0, 1, 3], dtype=torch.int32)),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
