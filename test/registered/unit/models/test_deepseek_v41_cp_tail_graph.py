"""Unit tests for DeepSeek-V4.1 decoder-replay tail CUDA graphs under prefill CP."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    interleave_global_order,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4, deepseek_v4_replay_tail
from sglang.srt.models.deepseek_v4_mhc import HcState
from sglang.srt.models.deepseek_v4_replay_tail import DecoderReplayTail
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDeepseekV41CpTailGraph(CustomTestCase):
    def _build_tail_mega_layer(self, *, call_order):
        layer = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
        torch.nn.Module.__init__(layer)
        layer.__dict__.update(
            layer_id=41,
            is_dsv41=True,
            use_mega_attention=True,
            mega_wq_b_permuted=True,
            fuse_wqa_wkv=True,
            q_lora_rank=2,
            n_local_heads=64,
            n_local_groups=2,
            o_lora_rank=4,
            head_dim=8,
            compress_ratio=1,
            compressor=None,
            indexer=object(),
            alt_streams=None,
            use_fused_qk_norm_rope=False,
            q_head_norm=False,
            attn_tp_size=1,
            eps=1e-6,
            freqs_cis=torch.ones(16, 4),
            kv_norm=SimpleNamespace(weight=SimpleNamespace(data=torch.ones(4))),
            wo_b=mock.Mock(
                deepgemm_mxfp8_input=False,
                side_effect=lambda t, skip_all_reduce=False: (t, None),
            ),
            wqkv_a=lambda x_in: (x_in, None),
            _normalize_q_lora=lambda ql: (ql, ql),
            _compute_q_b=lambda ql, pos, q_out: torch.ones(ql.shape[0], 64, 8),
            _local_attn_sink=lambda heads: torch.zeros(heads),
        )

        def mega_core(q_in, sink, fb, be, allow_mxfp8_output=False, out=None):
            call_order.append(("mega_core", int(q_in.shape[0])))
            res = torch.full((q_in.shape[0], 2, 4), 3.5)
            if out is not None and not isinstance(out, tuple):
                out.copy_(res)
                return out
            return res

        layer._mega_core = mega_core
        return layer

    def test_cp_tail_graph_sinks_kv_gather_and_fuses_low_ratio_break(self):
        call_order = []
        layer = self._build_tail_mega_layer(call_order=call_order)

        cp_size = 4
        bucket_rows = 4
        num_rows = 3
        gather_index = torch.tensor([0, 3, 6, 9, 1, 4, 7, 2, 5, 8], dtype=torch.int64)
        cp_meta = InterleaveContextParallelMetadata(
            per_rank_actual_token=[num_rows] * cp_size,
            max_rank_len=[num_rows] * cp_size,
            per_rank_logical_token=[3, 3, 2, 2],
            total_seq_lens=10,
            bs=2,
            gather_index=gather_index,
        )
        tail = SimpleNamespace(
            pos_global=torch.arange(100, 110, dtype=torch.int64),
            swa_out_cache_loc=torch.arange(200, 210, dtype=torch.int64),
        )

        rank_buckets = []
        for rank in range(cp_size):
            live_kv = torch.arange(num_rows * 4, dtype=torch.float32).view(
                num_rows, 4
            ) + (rank * 100.0)
            pad_kv = torch.full((bucket_rows - num_rows, 4), 999.0)
            rank_buckets.append(torch.cat([live_kv, pad_kv], dim=0))
        all_gathered_bucket = torch.cat(rank_buckets, dim=0)

        stored_swa = []
        kv_pool = SimpleNamespace(
            set_swa_key_buffer_radix_fused_norm_rope=lambda **kw: (
                call_order.append(("swa_store", int(kw["kv"].shape[0]))),
                stored_swa.append((kw["kv"].clone(), kw["positions"].clone())),
            ),
        )
        attn_backend = SimpleNamespace(
            low_ratio_prefill_graph=True,
            forward_metadata=SimpleNamespace(late_layer_tail=tail),
            get_swa_out_cache_loc=lambda _fb: tail.swa_out_cache_loc,
            forward_low_ratio_sources=lambda **kw: call_order.append(
                ("low_ratio_sources", int(kw["x"].shape[0]))
            ),
        )
        capture_fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=cp_meta,
            global_num_token_non_padded_cpu=bucket_rows,
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[6, 4],
        )
        step_fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=cp_meta,
            global_num_token_non_padded_cpu=num_rows,
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[6, 4],
        )

        x_in = torch.cat([torch.ones((bucket_rows, 2)), rank_buckets[0]], dim=-1)
        positions = torch.arange(bucket_rows, dtype=torch.int64)

        def fake_in_graph_gather(local_kv):
            call_order.append(("in_graph_gather", tuple(local_kv.shape)))
            return all_gathered_bucket

        with (
            envs.SGLANG_OPT_DSV41_CP_TAIL_GRAPH_KV_GATHER.override(True),
            get_parallel().override(
                attn_cp_size=cp_size, attn_cp_rank=0, tp_size=cp_size
            ),
            mock.patch.object(deepseek_v4, "_is_cuda", False),
            mock.patch.object(deepseek_v4, "_is_hip", False),
            mock.patch.object(deepseek_v4, "_is_npu", False),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=True
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
            mock.patch.object(
                deepseek_v4, "get_token_to_kv_pool", return_value=kv_pool
            ),
            mock.patch.object(
                deepseek_v4, "get_attn_backend", return_value=attn_backend
            ),
            mock.patch.object(
                deepseek_v4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=step_fb),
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
                deepseek_v4,
                "attn_cp_interleave_gather",
                side_effect=fake_in_graph_gather,
            ) as mock_gather,
            mock.patch.object(deepseek_v4, "bcg_tail_kv_store") as mock_tail_store,
            mock.patch.object(
                deepseek_v4, "bcg_deepseek_v4_low_ratio_sources"
            ) as mock_low_ratio_break,
            mock.patch.object(
                deepseek_v4,
                "bcg_deepseek_v4_mega_attention_with_output",
                side_effect=deepseek_v4.deepseek_v4_mega_attention_with_output,
            ),
        ):
            out = layer.forward(x_in, positions, capture_fb)

        mock_gather.assert_called_once()
        mock_tail_store.assert_not_called()
        mock_low_ratio_break.assert_not_called()
        self.assertEqual(
            call_order,
            [
                ("in_graph_gather", (4, 4)),
                ("swa_store", 10),
                ("low_ratio_sources", 4),
                ("mega_core", 3),
            ],
        )
        self.assertEqual(len(stored_swa), 1)
        stored_kv, stored_pos = stored_swa[0]
        live_packed = torch.cat([rb[:num_rows] for rb in rank_buckets], dim=0)
        expected_kv = live_packed.index_select(0, gather_index)
        self.assertFalse(torch.any(stored_kv == 999.0))
        torch.testing.assert_close(stored_kv, expected_kv)
        torch.testing.assert_close(stored_pos, tail.pos_global)
        self.assertEqual(tuple(out.shape), (4, 8))
        torch.testing.assert_close(out[:num_rows], torch.full((num_rows, 8), 3.5))
        torch.testing.assert_close(
            out[num_rows:], torch.zeros((bucket_rows - num_rows, 8))
        )

    def test_cp_tail_graph_kill_switch_restores_separate_breaks(self):
        call_order = []
        layer = self._build_tail_mega_layer(call_order=call_order)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=object(),
            global_num_token_non_padded_cpu=2,
        )
        attn_backend = SimpleNamespace(
            low_ratio_prefill_graph=True, forward_metadata=None
        )

        with (
            envs.SGLANG_OPT_DSV41_CP_TAIL_GRAPH_KV_GATHER.override(False),
            mock.patch.object(deepseek_v4, "_is_cuda", False),
            mock.patch.object(deepseek_v4, "_is_hip", False),
            mock.patch.object(deepseek_v4, "_is_npu", False),
            mock.patch.object(deepseek_v4, "is_cp_active", return_value=True),
            mock.patch.object(
                deepseek_v4, "is_in_breakable_cuda_graph", return_value=True
            ),
            mock.patch.object(deepseek_v4, "in_replay_tail_graph", return_value=True),
            mock.patch.object(
                deepseek_v4, "get_token_to_kv_pool", return_value=SimpleNamespace()
            ),
            mock.patch.object(
                deepseek_v4, "get_attn_backend", return_value=attn_backend
            ),
            mock.patch.object(
                deepseek_v4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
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
            mock.patch.object(deepseek_v4, "attn_cp_interleave_gather") as mock_gather,
            mock.patch.object(deepseek_v4, "bcg_tail_kv_store") as mock_tail_store,
            mock.patch.object(
                deepseek_v4, "bcg_deepseek_v4_low_ratio_sources"
            ) as mock_low_ratio_break,
            mock.patch.object(
                deepseek_v4,
                "bcg_deepseek_v4_mega_attention_with_output",
                side_effect=deepseek_v4.deepseek_v4_mega_attention_with_output,
            ),
        ):
            layer.forward(torch.ones((2, 6)), torch.arange(2), fb)

        mock_gather.assert_not_called()
        mock_tail_store.assert_called_once()
        mock_low_ratio_break.assert_called_once()
        self.assertEqual(call_order, [("mega_core", 2)])

    def test_decoder_replay_tail_cp_sharding_plan_and_moe_count_binding(self):
        model = SimpleNamespace(
            tail_writes_source_kv=True,
            late_layer_start=20,
            end_layer=40,
            late_layer_vl_routing=False,
        )
        with (
            envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.override(2048),
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
            get_parallel().override(attn_cp_size=4, attn_cp_rank=1, attn_dp_size=1),
            mock.patch.object(deepseek_v4_replay_tail, "_is_cuda", True),
            mock.patch.object(
                deepseek_v4_replay_tail,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: False),
            ),
        ):
            tail_runner = DecoderReplayTail.maybe_create(model)
            self.assertIsNotNone(tail_runner)
            assert tail_runner is not None
            self.assertEqual(tail_runner.runner.row_step, 32)
            self.assertEqual(tail_runner.runner.max_rows, 512)

            cp_meta = InterleaveContextParallelMetadata(
                per_rank_actual_token=[28] * 4,
                max_rank_len=[28] * 4,
                per_rank_logical_token=[28, 27, 27, 26],
                total_seq_lens=108,
                bs=1,
            )
            tail = SimpleNamespace(
                cp_metadata=cp_meta,
                positions=torch.arange(28, dtype=torch.int64),
            )
            fb = SimpleNamespace(
                attn_cp_metadata=cp_meta,
                dp_spec_prefill_coordination_applied=False,
                global_num_tokens_cpu=None,
                is_extend_in_batch=True,
                forward_mode=ForwardMode.EXTEND,
                num_token_non_padded=None,
                attn_tp_sequence_sharded=False,
                global_num_token_non_padded=None,
                moe_num_token_non_padded=lambda: cp_meta.moe_local_token_count,
            )
            tail_runner.runner._warm = True

            with (
                mock.patch.object(
                    deepseek_v4_replay_tail, "is_cp_active", return_value=True
                ),
                mock.patch.object(
                    deepseek_v4_replay_tail, "get_is_capture_mode", return_value=False
                ),
                mock.patch(
                    "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                    return_value=False,
                ),
                mock.patch(
                    "sglang.srt.layers.moe.utils.is_moe_input_scattered_across_dp_ranks",
                    return_value=True,
                ),
                mock.patch(
                    "sglang.srt.layers.cp.base.get_cp_strategy",
                    return_value=deepseek_v4_replay_tail.InterleaveCPStrategy(
                        cp_size=4
                    ),
                ),
            ):
                ok, dp_rows = tail_runner.plan(
                    tail, forward_batch=fb, num_tokens=28, tail_in_graph=False
                )
                self.assertTrue(ok)
                self.assertIsNone(dp_rows)

                observed_moe_counts = []

                def fake_runner_run(**kwargs):
                    batch = kwargs["forward_batch"]
                    with kwargs["batch_scope"](batch, kwargs["live"]):
                        observed_moe_counts.append(
                            int(batch.attn_cp_metadata.moe_local_token_count.item())
                        )
                    return [torch.ones((28, 8)), None]

                tail_runner.runner.run = fake_runner_run
                out = tail_runner.run(
                    state=HcState(torch.zeros((28, 8)), None),
                    positions=tail.positions,
                    input_ids=torch.ones(28, dtype=torch.int64),
                    input_ids_global=torch.ones(28, dtype=torch.int64),
                    forward_batch=fb,
                    capture_dspark=False,
                )
                self.assertIsNotNone(out)
                self.assertEqual(observed_moe_counts, [27])
                # Outer metadata must remain clean after batch_scope exits.
                self.assertIsNone(cp_meta.moe_local_token_count)

    def test_interleave_global_order_bucket_stride_and_scratch_reuse(self):
        cp_size = 4
        bucket_rows = 8
        phys_rows = 5
        total_tokens = 18
        src = torch.arange(total_tokens * 6, dtype=torch.float32).view(total_tokens, 6)

        rank_buckets = []
        for rank in range(cp_size):
            shard = src[rank::cp_size]
            buf = torch.full((bucket_rows, 6), -777.0)
            buf[: shard.shape[0]] = shard
            rank_buckets.append(buf)
        gathered_bucket = torch.cat(rank_buckets, dim=0)

        meta_uniform = InterleaveContextParallelMetadata(
            per_rank_actual_token=[phys_rows] * cp_size,
            max_rank_len=[phys_rows] * cp_size,
            per_rank_logical_token=[5, 5, 4, 4],
            total_seq_lens=total_tokens,
            bs=1,
        )
        out1 = interleave_global_order(
            gathered_bucket,
            meta_uniform,
            cp_size=cp_size,
            physical_rank_len=phys_rows,
            bucket_rows=bucket_rows,
            reuse_scratch=True,
        )
        out2 = interleave_global_order(
            gathered_bucket,
            meta_uniform,
            cp_size=cp_size,
            physical_rank_len=phys_rows,
            bucket_rows=bucket_rows,
            reuse_scratch=True,
        )
        torch.testing.assert_close(out1, src)
        self.assertEqual(out1.data_ptr(), out2.data_ptr())


if __name__ == "__main__":
    unittest.main()
