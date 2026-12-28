import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.linear.gdn_backend import build_gdn_mis_metadata
from sglang.srt.layers.pooler import pool_at_delimiter_positions
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGDNMISMetadata(CustomTestCase):
    @staticmethod
    def _batch():
        return SimpleNamespace(
            is_prefill_only=True,
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[12, 8],
            multi_item_delimiter_indices=[
                torch.tensor([3, 5, 11]),
                torch.tensor([0, 1, 7]),
            ],
            input_ids=torch.zeros(23, dtype=torch.int64),
            forward_mode=ForwardMode.EXTEND,
            tbo_parent_token_range=None,
        )

    def test_batch_tensors_follow_slot_assignment(self):
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                slots = torch.tensor([1, 3], dtype=dtype)
                first = build_gdn_mis_metadata(
                    self._batch(), cache_indices=slots
                ).batch_tensors
                slots[:] = torch.tensor([3, 1], dtype=dtype)
                second = build_gdn_mis_metadata(
                    self._batch(), cache_indices=slots
                ).batch_tensors
                for tensors, query, items in (
                    (first, [1], [1, 1, 3, 3]),
                    (second, [3], [3, 3, 1, 1]),
                ):
                    self.assertEqual(tensors.query_cache_indices.tolist(), query)
                    self.assertEqual(tensors.item_ssm_indices.tolist(), items)
                    self.assertEqual(tensors.query_has_initial_states.tolist(), [False])
                    self.assertEqual(
                        tensors.item_has_initial_states.tolist(), [True] * 4
                    )
                    self.assertEqual(tensors.item_ssm_indices.dtype, dtype)
                self.assertNotEqual(
                    first.item_ssm_indices.data_ptr(),
                    second.item_ssm_indices.data_ptr(),
                )

    def test_only_candidate_tokens_are_processed(self):
        for query_len, item_lens in (
            (3, [2]),
            (0, [2, 1]),
            (2, [1, 2, 1]),
        ):
            with self.subTest(query_len=query_len, item_lens=item_lens):
                delimiters = []
                expected_segments = []
                offset = query_len
                for item_len in item_lens:
                    delimiters.append(offset)
                    expected_segments.append(
                        list(range(offset + 1, offset + 1 + item_len))
                    )
                    offset += item_len + 1
                delimiters.append(offset)
                forward_batch = SimpleNamespace(
                    input_ids=torch.empty(offset + 1, dtype=torch.int64),
                    extend_seq_lens_cpu=[offset + 1],
                    extend_prefix_lens_cpu=[0],
                    multi_item_delimiter_indices=[
                        torch.tensor(delimiters, dtype=torch.int64)
                    ],
                    is_prefill_only=True,
                )

                metadata = build_gdn_mis_metadata(forward_batch)
                boundaries = metadata.item_cu_seqlens.tolist()
                actual_segments = [
                    metadata.item_token_indices[start:end].tolist()
                    for start, end in zip(boundaries, boundaries[1:])
                ]
                self.assertEqual(actual_segments, expected_segments)

    def test_allows_trailing_attention_padding(self):
        forward_batch = SimpleNamespace(
            input_ids=torch.empty(8, dtype=torch.int64),
            extend_seq_lens_cpu=[5],
            extend_prefix_lens_cpu=[0],
            multi_item_delimiter_indices=[torch.tensor([1, 4], dtype=torch.int64)],
            is_prefill_only=True,
        )

        metadata = build_gdn_mis_metadata(forward_batch)

        torch.testing.assert_close(
            torch.cat([metadata.query_token_indices, metadata.item_token_indices])
            .sort()
            .values,
            torch.tensor([0, 2, 3], dtype=torch.int64),
        )

    def test_mixed_batch_with_empty_query(self):
        forward_batch = SimpleNamespace(
            input_ids=torch.empty(16, dtype=torch.int64),
            extend_seq_lens_cpu=[9, 7],
            extend_prefix_lens_cpu=[0, 0],
            multi_item_delimiter_indices=[
                torch.tensor([0, 3, 8], dtype=torch.int64),
                torch.tensor([4, 6], dtype=torch.int64),
            ],
            is_prefill_only=True,
        )

        metadata = build_gdn_mis_metadata(forward_batch)

        self.assertEqual(metadata.query_seq_lens_cpu, [4])
        self.assertEqual(metadata.item_seq_lens_cpu, [2, 4, 1])
        torch.testing.assert_close(
            metadata.query_token_indices,
            torch.tensor([9, 10, 11, 12], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.query_cu_seqlens,
            torch.tensor([0, 4], dtype=torch.int32),
        )
        torch.testing.assert_close(
            metadata.query_request_indices,
            torch.tensor([1], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.item_token_indices,
            torch.tensor([1, 2, 4, 5, 6, 7, 14], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.item_cu_seqlens,
            torch.tensor([0, 2, 6, 7], dtype=torch.int32),
        )
        torch.testing.assert_close(
            metadata.item_request_indices,
            torch.tensor([0, 0, 1], dtype=torch.int64),
        )

        packed_output = torch.zeros(16, 1)
        indices = metadata.item_token_indices
        packed_output[indices, 0] = indices.float() + 1
        pooled = pool_at_delimiter_positions(
            data=packed_output, forward_batch=forward_batch, device=torch.device("cpu")
        )
        torch.testing.assert_close(pooled[0][1:], torch.tensor([[3.0], [8.0]]))
        torch.testing.assert_close(pooled[1][1:], torch.tensor([[15.0]]))


    def test_mis_subgraph_replay_rejects_bad_rank_truncated_and_mixed_dtype(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from sglang.srt.layers.attention.linear.gdn_mis_subgraph import (
            GDNMISSubgraphCache,
        )

        with patch("torch.cuda.graph_pool_handle", return_value=object()):
            cache = GDNMISSubgraphCache(
                buckets=((128, 2, 128, 4),), max_staging_tokens=256, max_graphs=8
            )
        cache.static_mixed_qkv = torch.zeros((256, 8), dtype=torch.bfloat16)
        cache.static_a = torch.zeros((256, 2), dtype=torch.bfloat16)
        cache.static_b = torch.zeros((256, 2), dtype=torch.bfloat16)
        cache.static_output = torch.zeros((1, 256, 2, 4), dtype=torch.bfloat16)
        cache.is_precaptured = True
        bucket = (128, 2, 128, 4)
        cache.active_tables = SimpleNamespace(
            bucket=bucket,
            q_tok_cap=128,
            q_seq_cap=2,
            item_tok_cap=128,
            item_seq_cap=4,
        )
        cache.active_min_tokens = 20

        layer = SimpleNamespace(
            layer_id=0,
            conv_weights=torch.zeros((8, 4)),
            bias=None,
            A_log=torch.zeros((2,)),
            dt_bias=torch.zeros((2,)),
        )
        conv_states = torch.zeros((2, 8, 3))
        ssm_states = torch.zeros((2, 2, 4, 4))
        good_qkv = torch.zeros((20, 8), dtype=torch.bfloat16)
        good_a = torch.zeros((20, 2), dtype=torch.bfloat16)
        good_b = torch.zeros((20, 2), dtype=torch.bfloat16)
        good_out = torch.zeros((1, 20, 2, 4), dtype=torch.bfloat16)

        dummy_graph = MagicMock()
        key = cache._make_graph_key(
            layer_id=layer.layer_id,
            bucket=bucket,
            conv_states=conv_states,
            ssm_states=ssm_states,
            conv_weights=layer.conv_weights,
            bias=layer.bias,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
        )
        cache.graphs[key] = dummy_graph

        # Valid inputs must return True and invoke replay().
        self.assertTrue(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=good_qkv,
                a=good_a,
                b=good_b,
                output=good_out,
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        dummy_graph.replay.assert_called_once()
        dummy_graph.replay.reset_mock()

        # Scalar / 1D tensors must return False (never IndexError) and skip replay().
        self.assertFalse(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=torch.tensor(0.0, dtype=torch.bfloat16),
                a=good_a,
                b=good_b,
                output=good_out,
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        # Truncated input (< active_min_tokens=20) must fall back to eager.
        self.assertFalse(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=torch.zeros((10, 8), dtype=torch.bfloat16),
                a=torch.zeros((10, 2), dtype=torch.bfloat16),
                b=torch.zeros((10, 2), dtype=torch.bfloat16),
                output=torch.zeros((1, 10, 2, 4), dtype=torch.bfloat16),
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        # Mixed-dtype gate tensors must fall back to eager (no silent cast).
        self.assertFalse(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=good_qkv,
                a=torch.zeros((20, 2), dtype=torch.float32),
                b=good_b,
                output=good_out,
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        self.assertFalse(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=good_qkv,
                a=good_a,
                b=torch.zeros((20, 2), dtype=torch.float32),
                output=good_out,
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        dummy_graph.replay.assert_not_called()

    def test_mis_subgraph_atomic_bucket_cap_64_layers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.layers.attention.linear.gdn_mis_subgraph import (
            GDNMISSubgraphCache,
        )

        # 64 layers with non-divisible max_graphs=130 allows exactly 2 full buckets (128),
        # never a partial 3rd bucket.
        buckets = ((1024, 4, 4544, 208), (512, 4, 2048, 128), (512, 4, 1024, 64))
        with patch("torch.cuda.graph_pool_handle", return_value=object()):
            cache = GDNMISSubgraphCache(
                buckets=buckets, max_staging_tokens=5120, max_graphs=130
            )
        layers = [
            SimpleNamespace(
                layer_id=i,
                q_dim=4,
                k_dim=4,
                v_dim=4,
                num_v_heads=2,
                head_v_dim=2,
                conv_weights=torch.zeros((12, 4)),
                bias=None,
                A_log=torch.zeros((2,)),
                dt_bias=torch.zeros((2,)),
            )
            for i in range(64)
        ]
        dummy_cache = SimpleNamespace(
            conv=[torch.zeros((1, 12, 3))], temporal=torch.zeros((1, 2, 2, 2))
        )

        class _DummyGraph:
            pass

        class _DummyGraphCtx:
            def __init__(self, g, pool=None):
                self.g = g

            def __enter__(self):
                return self.g

            def __exit__(self, *args):
                return False

        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(10**10, 10**10)),
            patch("torch.cuda.CUDAGraph", _DummyGraph),
            patch("torch.cuda.graph", _DummyGraphCtx),
        ):
            cache.precapture(
                layers=layers,
                state_layer_cache_fn=lambda _: dummy_cache,
                run_segments_fn=lambda **kw: None,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
            )

        self.assertTrue(cache.is_precaptured)
        self.assertEqual(len(cache.tables), 2)
        self.assertEqual(len(cache.graphs), 128)
        self.assertIn(buckets[0], cache.tables)
        self.assertIn(buckets[1], cache.tables)
        self.assertNotIn(buckets[2], cache.tables)

        # Default max_graphs=None scales with num_layers (e.g., 48 layers x 3 = 144).
        with patch("torch.cuda.graph_pool_handle", return_value=object()):
            default_cache = GDNMISSubgraphCache(
                buckets=buckets, max_staging_tokens=5120
            )
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(10**10, 10**10)),
            patch("torch.cuda.CUDAGraph", _DummyGraph),
            patch("torch.cuda.graph", _DummyGraphCtx),
        ):
            default_cache.precapture(
                layers=layers[:48],
                state_layer_cache_fn=lambda _: dummy_cache,
                run_segments_fn=lambda **kw: None,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
            )
        self.assertEqual(len(default_cache.tables), 3)
        self.assertEqual(len(default_cache.graphs), 144)

    def test_mis_precapture_gated_off_for_debug_and_memory_saver(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from sglang.srt.model_executor.model_runner import ModelRunner

        for debug_flag, backend_debug_eager, mem_saver_flag, expect_called in (
            (True, False, False, False),
            (False, True, False, False),
            (False, False, True, False),
            (False, False, False, True),
        ):
            with self.subTest(
                debug=debug_flag,
                backend_debug_eager=backend_debug_eager,
                mem_saver=mem_saver_flag,
            ):
                BreakableCudaGraphBackend = type("BreakableCudaGraphBackend", (), {})
                backend_inst = BreakableCudaGraphBackend()
                backend_inst._debug_eager = backend_debug_eager
                runner = object.__new__(ModelRunner)
                runner.is_draft_worker = False
                runner.model = MagicMock()
                runner.model_context = nullcontext
                runner.dtype = torch.bfloat16
                runner.device = "cuda"
                runner.memory_saver_adapter = SimpleNamespace(enabled=mem_saver_flag)
                runner._joiner_ready_is_deferred = lambda: False
                linear_backend = MagicMock()
                linear_backend.precapture_mis_subgraphs.return_value = (0.38, 0.11)
                runner.attn_backend = SimpleNamespace(
                    linear_attn_backend=linear_backend
                )
                prefill_runner = SimpleNamespace(
                    backend=backend_inst,
                    max_num_tokens=30720,
                )
                fake_capture = SimpleNamespace(
                    eager_runner=MagicMock(),
                    prefill_runner=prefill_runner,
                    decode_runner=None,
                )
                fake_exec = SimpleNamespace(
                    moe=SimpleNamespace(is_ep_offset_joiner=False),
                    graph=SimpleNamespace(debug_cuda_graph=debug_flag),
                    features=SimpleNamespace(enable_memory_saver=mem_saver_flag),
                )
                with (
                    patch(
                        "sglang.srt.model_executor.model_runner.get_exec",
                        return_value=fake_exec,
                    ),
                    patch(
                        "sglang.srt.model_executor.model_runner.capture_cuda_graphs",
                        return_value=fake_capture,
                    ),
                    patch(
                        "sglang.srt.model_executor.model_runner.prebuild_deepep_v2_buffer"
                    ),
                ):
                    runner.init_cuda_graphs(capture_decode_cuda_graph=False)
                if expect_called:
                    linear_backend.precapture_mis_subgraphs.assert_called_once()
                else:
                    linear_backend.precapture_mis_subgraphs.assert_not_called()

    def test_mis_subgraph_replay_zeroes_padding_tail_and_teardown(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from sglang.srt.layers.attention.linear.gdn_mis_subgraph import (
            GDNMISSubgraphCache,
        )

        # Smallest bucket clears 512 + 1024 + 64 + 4 = 1604 rows; outer PCG can pad
        # t_len to 1664. Simulate a prior larger batch leaving nonzero data in rows
        # 1604..1663 and verify replay zeroes the padding tail instead of copying it.
        bucket = (512, 4, 1024, 64)
        zero_len = sum(bucket)
        t_len = 1664
        with patch("torch.cuda.graph_pool_handle", return_value=object()):
            cache = GDNMISSubgraphCache(
                buckets=(bucket,), max_staging_tokens=2048, max_graphs=8
            )
        cache.static_mixed_qkv = torch.zeros((2048, 8), dtype=torch.bfloat16)
        cache.static_a = torch.zeros((2048, 2), dtype=torch.bfloat16)
        cache.static_b = torch.zeros((2048, 2), dtype=torch.bfloat16)
        cache.static_output = torch.full((1, 2048, 2, 4), 99.0, dtype=torch.bfloat16)
        cache.is_precaptured = True

        tbl = SimpleNamespace(
            bucket=bucket,
            q_tok_cap=512,
            q_seq_cap=4,
            item_tok_cap=1024,
            item_seq_cap=64,
        )
        cache.tables[bucket] = tbl
        cache.active_tables = tbl
        cache.active_min_tokens = 100

        layer = SimpleNamespace(
            layer_id=0,
            conv_weights=torch.zeros((8, 4)),
            bias=None,
            A_log=torch.zeros((2,)),
            dt_bias=torch.zeros((2,)),
        )
        conv_states = torch.zeros((2, 8, 3))
        ssm_states = torch.zeros((2, 2, 4, 4))
        key = cache._make_graph_key(
            layer_id=0,
            bucket=bucket,
            conv_states=conv_states,
            ssm_states=ssm_states,
            conv_weights=layer.conv_weights,
            bias=None,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
        )

        def _fake_replay():
            cache.static_output[:, :zero_len].fill_(1.0)

        dummy_graph = MagicMock()
        dummy_graph.replay.side_effect = _fake_replay
        cache.graphs[key] = dummy_graph

        output = torch.full((1, t_len, 2, 4), -5.0, dtype=torch.bfloat16)
        self.assertTrue(
            cache.replay_batch(
                layer=layer,
                mixed_qkv=torch.zeros((t_len, 8), dtype=torch.bfloat16),
                a=torch.zeros((t_len, 2), dtype=torch.bfloat16),
                b=torch.zeros((t_len, 2), dtype=torch.bfloat16),
                output=output,
                conv_states=conv_states,
                ssm_states=ssm_states,
            )
        )
        torch.testing.assert_close(
            output[:, :zero_len], torch.ones((1, zero_len, 2, 4), dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            output[:, zero_len:],
            torch.zeros((1, t_len - zero_len, 2, 4), dtype=torch.bfloat16),
        )

        # Verify teardown clears graphs, tables, and static staging buffers.
        cache.clear()
        self.assertFalse(cache.is_precaptured)
        self.assertEqual(len(cache.graphs), 0)
        self.assertEqual(len(cache.tables), 0)
        self.assertIsNone(cache.static_output)

if __name__ == "__main__":
    unittest.main()
