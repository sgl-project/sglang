"""Unit tests for DeepSeek-V4.1 CP low-ratio local compressor projection and SWA KV gather packing."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as dsv4_be
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4Metadata,
    LateLayerTail,
)
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
    interleave_global_order,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSV41CpLowRatioPack(CustomTestCase):
    def test_cp_low_ratio_local_compressor_matches_global_projection(self):
        torch.manual_seed(0)
        cp_size = 4
        total_tokens = 13
        bucket_local_rows = 8  # Simulates partial CP BCG bucket (32 > 13)
        hidden_size = 32
        head_dim = 8
        x_global = torch.randn((total_tokens, hidden_size), dtype=torch.bfloat16)

        base, rem = divmod(total_tokens, cp_size)
        logical_lens = [base + int(r < rem) for r in range(cp_size)]
        rank_x = []
        for rank in range(cp_size):
            with get_parallel().override(attn_cp_rank=rank, attn_cp_size=cp_size):
                shard = InterleaveCPStrategy(cp_size=cp_size)._interleave_shard(
                    x_global
                )
            padded = torch.zeros((bucket_local_rows, hidden_size), dtype=torch.bfloat16)
            padded[: logical_lens[rank]] = shard
            rank_x.append(padded)

        cp_meta = InterleaveContextParallelMetadata(
            per_rank_actual_token=[bucket_local_rows] * cp_size,
            max_rank_len=[bucket_local_rows] * cp_size,
            per_rank_logical_token=[bucket_local_rows] * cp_size,
            total_seq_lens=cp_size * bucket_local_rows,
            bs=2,
        )

        for compress_ratio, fused_compress in ((1, False), (2, False), (2, True)):
            with self.subTest(
                compress_ratio=compress_ratio, fused_compress=fused_compress
            ):
                compressor = DeepseekV41Compressor(
                    hidden_size=hidden_size,
                    head_dim=head_dim,
                    compress_ratio=compress_ratio,
                    eps=1e-6,
                    fused_compress=fused_compress,
                )
                ref_kv, ref_score = compressor.project(x_global)

                # Precompute each rank's projection shard so the mocked gather
                # assembles the real multi-rank collective payload.
                if compressor.use_fused_gate:
                    rank_fused = [compressor.project_fused(rx) for rx in rank_x]
                else:
                    rank_projs = [compressor.project(rx) for rx in rank_x]

                def gather_single(part, fb, _stream=None):
                    # Ensure full [N_local, 32] hidden states are NEVER gathered.
                    self.assertLess(part.shape[-1], hidden_size)
                    stacked = torch.cat(rank_fused, dim=0)
                    return interleave_global_order(
                        stacked,
                        fb.attn_cp_metadata,
                        cp_size=cp_size,
                        physical_rank_len=bucket_local_rows,
                    )

                def gather_many(parts, fb, _stream=None):
                    for part in parts:
                        self.assertLess(part.shape[-1], hidden_size)
                    outs = []
                    for idx in range(len(parts)):
                        stacked = torch.cat([rp[idx] for rp in rank_projs], dim=0)
                        outs.append(
                            interleave_global_order(
                                stacked,
                                fb.attn_cp_metadata,
                                cp_size=cp_size,
                                physical_rank_len=bucket_local_rows,
                            )
                        )
                    return tuple(outs)

                captured = []
                backend = object.__new__(DeepseekV4AttnBackend)
                backend.forward_metadata = SimpleNamespace(
                    late_layer_tail=None,
                    cp_low_ratio_cache=None,
                    seq_lens_sum_cache=None,
                )
                backend._low_ratio_compress_torch = (
                    lambda layer, x_arg, req, pos, projected=None: captured.append(
                        (x_arg, req, pos, projected)
                    )
                )
                fb = SimpleNamespace(
                    attn_cp_metadata=cp_meta,
                    extend_seq_lens_cpu=[7, 6],
                    extend_seq_lens=torch.tensor([7, 6], dtype=torch.int32),
                    req_pool_indices=torch.tensor([3, 5], dtype=torch.int32),
                    positions=torch.arange(
                        cp_size * bucket_local_rows, dtype=torch.int32
                    ),
                    forward_mode=ForwardMode.EXTEND,
                )
                layer = SimpleNamespace(
                    layer_id=2,
                    compress_ratio=compress_ratio,
                    compressor=compressor,
                    indexer=None,
                )

                with (
                    get_parallel().override(attn_cp_rank=0, attn_cp_size=cp_size),
                    mock.patch.object(
                        dsv4_be, "cp_materialize_global_token_order", gather_single
                    ),
                    mock.patch.object(
                        dsv4_be, "cp_materialize_global_token_order_many", gather_many
                    ),
                    mock.patch.object(torch.cuda, "current_stream", return_value=None),
                ):
                    backend._forward_low_ratio_sources_cp(
                        layer=layer,
                        x=rank_x[0],
                        q_lora=torch.zeros((bucket_local_rows, 4)),
                        positions=torch.arange(bucket_local_rows, dtype=torch.int32),
                        forward_batch=fb,
                        run_compressor=True,
                        run_indexer=False,
                    )

                self.assertEqual(len(captured), 1)
                x_arg, _req_g, _pos_g, (got_kv, got_score) = captured[0]
                self.assertIsNone(x_arg)
                torch.testing.assert_close(got_kv, ref_kv)
                if ref_score is None:
                    self.assertIsNone(got_score)
                else:
                    torch.testing.assert_close(got_score, ref_score)

    def test_cp_low_ratio_step_cache_reuses_h2d_and_resets_on_metadata_refresh(self):
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.token_to_kv_pool = SimpleNamespace(
            get_extra_key_bytes_per_token=lambda _lid: 288
        )
        recorded = []
        backend._low_ratio_index_topk = lambda layer, x, ql, req, pos, fb, **kw: (
            recorded.append(
                (
                    req,
                    pos,
                    list(kw["rows_per_request"]),
                    kw["rows_per_request_device"],
                    list(kw["seq_lens_cpu"]),
                )
            )
        )

        cp_meta = InterleaveContextParallelMetadata(
            total_seq_lens=12,
            bs=2,
            per_rank_actual_token=[4] * 4,
            per_rank_logical_token=[3] * 4,
        )
        tail = LateLayerTail(
            token_indices=torch.tensor([10, 11, 20]),
            positions=torch.tensor([100, 101, 102, 0], dtype=torch.int32),
            extend_seq_lens=torch.tensor([8, 4]),
            extend_seq_lens_cpu=[8, 4],
            swa_out_cache_loc=torch.arange(12),
            cp_metadata=cp_meta,
            global_token_indices=torch.arange(12),
            local_lens_cpu=[2, 1],
            pad_rows=1,
            req_global=torch.tensor([7] * 8 + [9] * 4, dtype=torch.int64),
            pos_global=torch.arange(12, dtype=torch.int64),
        )
        meta = SimpleNamespace(
            late_layer_tail=tail,
            cp_low_ratio_cache=None,
            seq_lens_sum_cache=None,
        )
        backend.forward_metadata = meta
        fb = SimpleNamespace(
            attn_cp_metadata=cp_meta,
            req_pool_indices=torch.tensor([7, 9], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
            seq_lens_cpu=torch.tensor([40000, 30000], dtype=torch.int32),
        )
        h2d_calls = []

        def tracked_h2d(vals, dtype, device):
            h2d_calls.append(list(vals))
            return torch.tensor(vals, dtype=dtype, device=device)

        layer = SimpleNamespace(
            layer_id=21, compress_ratio=1, compressor=None, indexer=object()
        )
        with mock.patch.object(dsv4_be, "async_h2d", side_effect=tracked_h2d):
            for _ in range(4):
                backend._forward_low_ratio_sources_cp(
                    layer=layer,
                    x=torch.zeros((4, 8)),
                    q_lora=torch.zeros((4, 4)),
                    positions=tail.positions,
                    forward_batch=fb,
                    run_compressor=False,
                    run_indexer=True,
                )

        self.assertEqual(h2d_calls, [[2, 1]])
        self.assertEqual(len(recorded), 4)
        first_pos = recorded[0][1]
        first_dev = recorded[0][3]
        for req_arg, pos_arg, rows_cpu, rows_dev, seq_cpu in recorded:
            self.assertIsNone(req_arg)
            self.assertIs(pos_arg, first_pos)
            self.assertIs(rows_dev, first_dev)
            self.assertEqual(rows_cpu, [2, 1])
            self.assertEqual(seq_cpu, [40000, 30000])

        mega_backend = object.__new__(DeepseekV4MegaAttnBackend)
        mega_backend.token_to_kv_pool = backend.token_to_kv_pool
        mega_backend.forward_metadata = meta
        self.assertTrue(
            mega_backend._mega_paged_prefill(
                fb, num_qo_tokens=16, layer_id=21, compress_ratio=1, num_heads=64
            )
        )
        self.assertEqual(meta.seq_lens_sum_cache, 70000)

        noop_core = SimpleNamespace(
            copy_=lambda _other: None,
            refresh_for_breakable_cuda_graph_replay_=lambda _other: None,
        )
        dst_meta = DSV4Metadata(core_attn_metadata=noop_core, indexer_metadata=None)
        src_meta = DSV4Metadata(core_attn_metadata=noop_core, indexer_metadata=None)
        dst_meta.cp_low_ratio_cache = meta.cp_low_ratio_cache
        dst_meta.seq_lens_sum_cache = 70000
        dst_meta.copy_(src_meta)
        self.assertIsNone(dst_meta.cp_low_ratio_cache)
        self.assertIsNone(dst_meta.seq_lens_sum_cache)
        dst_meta.cp_low_ratio_cache = meta.cp_low_ratio_cache
        dst_meta.seq_lens_sum_cache = 70000
        dst_meta.refresh_for_breakable_cuda_graph_replay_(src_meta)
        self.assertIsNone(dst_meta.cp_low_ratio_cache)
        self.assertIsNone(dst_meta.seq_lens_sum_cache)

    def test_mqa_layer_packs_cp_swa_kv_and_low_ratio_compressor_in_one_gather(self):
        for ratio, use_fused_gate in ((1, False), (2, False), (2, True)):
            for in_bcg in (False, True):
                with self.subTest(
                    compress_ratio=ratio,
                    use_fused_gate=use_fused_gate,
                    in_bcg=in_bcg,
                ):
                    local_kv = torch.ones((2, 6), dtype=torch.bfloat16)
                    proj_kv = torch.full((2, 4), 2.0, dtype=torch.float32)
                    proj_score = (
                        torch.full((2, 4), 3.0, dtype=torch.float32)
                        if ratio == 2
                        else None
                    )
                    global_kv = torch.ones((8, 6), dtype=torch.bfloat16)
                    global_proj_kv = torch.full((8, 4), 2.0, dtype=torch.float32)
                    global_proj_score = (
                        torch.full((8, 4), 3.0, dtype=torch.float32)
                        if ratio == 2
                        else None
                    )
                    if use_fused_gate:
                        compressor = SimpleNamespace(
                            use_fused_gate=True,
                            compress_ratio=2,
                            project_fused=mock.Mock(
                                return_value=torch.cat([proj_kv, proj_score], dim=-1)
                            ),
                        )
                        gathered_tuple = (
                            global_kv,
                            torch.cat([global_proj_kv, global_proj_score], dim=-1),
                        )
                    else:
                        compressor = SimpleNamespace(
                            use_fused_gate=False,
                            compress_ratio=ratio,
                            project=mock.Mock(return_value=(proj_kv, proj_score)),
                        )
                        gathered_tuple = (
                            (global_kv, global_proj_kv, global_proj_score)
                            if ratio == 2
                            else (global_kv, global_proj_kv)
                        )

                    q = torch.ones(2, 1, 4)
                    layer = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
                    layer.__dict__.update(
                        is_dsv41=True,
                        fuse_wqa_wkv=False,
                        use_fused_qk_norm_rope=False,
                        use_mega_attention=True,
                        q_head_norm=False,
                        layer_id=2,
                        eps=1e-6,
                        freqs_cis=torch.ones(8, 2),
                        kv_norm=SimpleNamespace(
                            weight=SimpleNamespace(data=torch.ones(6))
                        ),
                        wq_a=mock.Mock(return_value=(torch.ones(2, 4), None)),
                        wkv=mock.Mock(return_value=(local_kv, None)),
                        _normalize_q_lora=lambda v: (v, v),
                        _compute_q_b=mock.Mock(return_value=q),
                        compressor=compressor,
                        indexer=object(),
                        compress_ratio=ratio,
                    )
                    kv_pool = SimpleNamespace(
                        set_swa_key_buffer_radix_fused_norm_rope=mock.Mock()
                    )
                    attn_backend = SimpleNamespace(
                        cp_low_ratio_compressor_runs=mock.Mock(return_value=True),
                        low_ratio_prefill_graph=False,
                        forward_metadata=SimpleNamespace(late_layer_tail=None),
                        get_swa_out_cache_loc=mock.Mock(return_value=torch.arange(8)),
                        forward_low_ratio_sources=mock.Mock(),
                    )
                    fb = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        positions=torch.arange(8),
                        global_num_token_non_padded_cpu=8,
                    )
                    with (
                        mock.patch.object(deepseek_v4, "_is_hip", False),
                        mock.patch.object(deepseek_v4, "_is_npu", False),
                        mock.patch.object(
                            deepseek_v4, "is_cp_active", return_value=True
                        ),
                        mock.patch.object(
                            deepseek_v4,
                            "is_in_breakable_cuda_graph",
                            return_value=in_bcg,
                        ),
                        mock.patch.object(
                            deepseek_v4, "in_replay_tail_graph", return_value=False
                        ),
                        mock.patch.object(
                            deepseek_v4, "get_token_to_kv_pool", return_value=kv_pool
                        ),
                        mock.patch.object(
                            deepseek_v4, "get_attn_backend", return_value=attn_backend
                        ),
                        mock.patch.object(
                            deepseek_v4,
                            "get_tc_piecewise_forward_context",
                            return_value=SimpleNamespace(forward_batch=fb),
                        ),
                        mock.patch(
                            "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                            return_value=False,
                        ),
                        mock.patch(
                            "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_fp8",
                            return_value=False,
                        ),
                        mock.patch.object(
                            deepseek_v4.torch.cuda, "current_stream", return_value=None
                        ),
                        mock.patch.object(
                            deepseek_v4,
                            "cp_materialize_global_token_order",
                            side_effect=AssertionError("single gather should not run"),
                        ) as single_gather,
                        mock.patch.object(
                            deepseek_v4,
                            "cp_materialize_global_token_order_many",
                            return_value=gathered_tuple,
                        ) as many_gather,
                        mock.patch.object(
                            deepseek_v4,
                            "bcg_deepseek_v4_low_ratio_sources",
                            side_effect=deepseek_v4.deepseek_v4_low_ratio_sources,
                        ),
                    ):
                        returned_q, returned_kv = layer._forward_prepare(
                            torch.zeros(2, 4), torch.arange(2), fb, attn_backend
                        )

                    self.assertIs(returned_q, q)
                    self.assertIsNone(returned_kv)
                    single_gather.assert_not_called()
                    many_gather.assert_called_once()
                    expected_parts = 2 if (ratio == 1 or use_fused_gate) else 3
                    self.assertEqual(len(many_gather.call_args.args[0]), expected_parts)
                    kv_pool.set_swa_key_buffer_radix_fused_norm_rope.assert_called_once()
                    attn_backend.forward_low_ratio_sources.assert_called_once()
                    got_proj = attn_backend.forward_low_ratio_sources.call_args.kwargs[
                        "cp_projected"
                    ]
                    torch.testing.assert_close(got_proj[0], global_proj_kv)
                    if ratio == 1:
                        self.assertIsNone(got_proj[1])
                    else:
                        torch.testing.assert_close(got_proj[1], global_proj_score)


if __name__ == "__main__":
    unittest.main()
