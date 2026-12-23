"""CPU coverage for decode attention under DeepSeek-V4.1 prefill CP."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4Metadata,
    DSV4PrefillCPDecodeDPMetadata,
)
from sglang.srt.layers.cp.cp_decode_attn_dp import (
    CPDecodeQueryLayout,
    cp_decode_query_layout,
)
from sglang.srt.layers.cp.cp_decode_attn_tp import CpDecodeAttnTpContext
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4 as model
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

GATHER = "sglang.srt.layers.cp.interleave.attn_cp_interleave_gather"


class _IndexerBackend(DeepseekV4AttnBackend):
    """Run the real indexer dispatch with a CPU scorer."""

    def __init__(self, metadata, score):
        self.enable_decode_dp_for_prefill_cp = True
        self.low_ratios = (1,)
        self.prefill_candidates = None
        self.tail_source_kv_layer_id = None
        self.forward_metadata = metadata
        self.full_topk_indexer = SimpleNamespace(topk_decode=score)


class _Attention(model.MQALayer):
    """Keep the forward path and replace the projections with CPU reshapes."""

    def __init__(self, dp):
        torch.nn.Module.__init__(self)
        self.enable_decode_dp_for_prefill_cp = dp
        self.is_dsv41 = self.q_head_norm = True
        self.alt_streams = self.compressor = self.indexer = None
        self.fuse_wqa_wkv = False
        self.compress_ratio = 4
        self.attn_tp_size = self.n_local_heads = 1
        self.attn_sink = torch.nn.Parameter(torch.zeros(1))
        self.attn_mqa = SimpleNamespace(layer_id=0, v_head_dim=3)

    def _forward_prepare(self, x, *args, **kwargs):
        return x.unsqueeze(1), None

    def _compute_q_a(self, x, **kwargs):
        return x, x

    def _compute_kv_to_cache(self, *args, **kwargs):
        pass

    def _compute_q_b(self, x, positions, q_out):
        return x.unsqueeze(1)

    def _project_wo_a(self, o, **kwargs):
        return o.flatten(start_dim=1)

    def _project_wo_b(self, o, defer_all_reduce):
        return o


class TestCPDecodeDP(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(
                device="cuda",
                tp_size=4,
                attn_cp_size=4,
                enable_prefill_cp=True,
                cp_strategy="interleave",
                _model_config=SimpleNamespace(
                    attention_arch=AttentionArch.MLA,
                    hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
                ),
            )
        )

    def test_decode_modes_and_draft_tp(self):
        for mode in (None, "tp", "dp"):
            with (
                self.subTest(mode=mode),
                get_parallel().override(cp_decode_attn_mode=mode, attn_cp_rank=1),
            ):
                self.assertEqual(CpDecodeAttnTpContext().is_enabled, mode is not None)
                for phase in (
                    ForwardMode.DECODE,
                    ForwardMode.TARGET_VERIFY,
                    ForwardMode.EXTEND,
                    ForwardMode.DRAFT_EXTEND_V2,
                ):
                    sharded = mode == "dp" and phase in (
                        ForwardMode.DECODE,
                        ForwardMode.TARGET_VERIFY,
                    )
                    self.assertEqual(
                        cp_decode_query_layout(SimpleNamespace(forward_mode=phase), 7),
                        CPDecodeQueryLayout(7, 1, 4) if sharded else None,
                    )

    def test_cached_weight_slices_are_restored_for_prefill(self):
        # DSpark draft attention still slices weights in DP mode.
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, attn_cp_metadata=None)
        weight = torch.arange(64.0).reshape(8, 8)
        for cls, dim in ((ColumnParallelLinear, 0), (RowParallelLinear, 1)):
            layer = cls(8, 8, bias=False, parallel_group="replicated")
            layer._block_fp8_bf16_weight = weight.clone()
            with (
                get_parallel().override(cp_decode_attn_mode="dp", attn_cp_rank=1),
                CpDecodeAttnTpContext().maybe_use_decode_attn_tp(batch, [layer]),
            ):
                torch.testing.assert_close(
                    layer._block_fp8_bf16_weight, weight.chunk(4, dim)[1]
                )
            torch.testing.assert_close(layer._block_fp8_bf16_weight, weight)

    def test_projected_index_queries_follow_page_and_output_row_ownership(self):
        # Rank 3 owns only the last of seven rows, and none for a single token.
        pos = torch.arange(7)
        output = torch.full((7, 1), -1)
        pages = SimpleNamespace(
            page_table=(pos + 20)[:, None], compressed_seq_lens=pos + 30
        )
        metadata = DSV4Metadata(
            SimpleNamespace(sparse_page_indices=lambda _: output),
            None,
            c1_indexer_metadata=pages,
            low_ratio_req_indices=pos + 10,
            low_ratio_pos_i64=pos,
        )
        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            compressor=None,
            freqs_cis=torch.empty(0),
            indexer=SimpleNamespace(is_candidate_source=False, uses_candidates=False),
        )

        def score(inputs):
            self.assertEqual(inputs.positions.tolist(), [6])
            self.assertEqual(inputs.req_rows.tolist(), [16])
            self.assertEqual(inputs.paged_metadata.page_table.tolist(), [[26]])
            self.assertEqual(inputs.paged_metadata.compressed_seq_lens.tolist(), [36])
            q, scale, weights = inputs.index_q
            inputs.out_page_indices.copy_(q[:, 0] + scale + weights)

        backend = _IndexerBackend(metadata, score)
        with get_parallel().override(cp_decode_attn_mode="dp", attn_cp_rank=3):
            for phase, rows in (
                (ForwardMode.DECODE, 1),
                (ForwardMode.DECODE, 7),
                (ForwardMode.TARGET_VERIFY, 7),
            ):
                output.fill_(-1)
                x = pos[:rows, None]
                backend.forward_low_ratio_sources(
                    layer=layer,
                    x=x,
                    q_lora=x,
                    positions=pos[:rows],
                    forward_batch=SimpleNamespace(
                        forward_mode=phase,
                        encoder_swa_replay=False,
                        attn_cp_metadata=None,
                    ),
                    index_q=(x[:, None], x + 1, x + 2),
                )
                expected = [-1] * 6 + [21] if rows == 7 else [-1] * 7
                self.assertEqual(output[:, 0].tolist(), expected)
        self.assertEqual(pages.page_table.shape[0], 7)
        self.assertEqual(pages.compressed_seq_lens.shape[0], 7)

    def _forward(self, x, forward, phase, dp=False):
        backend = SimpleNamespace(forward_metadata=None, forward=forward)
        with (
            get_parallel().override(
                cp_decode_attn_mode="dp" if dp else "tp", attn_cp_rank=1
            ),
            patch.object(model, "get_attn_backend", return_value=backend),
            patch.object(
                model,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch.object(model, "_is_hip", False),
            patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
        ):
            return _Attention(dp)(
                x, torch.arange(len(x)), SimpleNamespace(forward_mode=phase)
            )

    def test_non_dp_forward_accepts_strict_backend_signature(self):
        # Ascend rejects even query_layout=None. TP must also skip layout setup.
        def forward(
            q, k, v, layer, forward_batch, *, compress_ratio, attn_sink, save_kv_cache
        ):
            return q * 2

        x = torch.arange(12.0).view(4, 3)
        with patch.object(
            model,
            "cp_decode_query_layout",
            side_effect=AssertionError("Unexpected DP layout"),
        ):
            for phase in (
                ForwardMode.EXTEND,
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
            ):
                torch.testing.assert_close(self._forward(x, forward, phase), x * 2)

    def test_dp_forward_passes_layout_and_gathers_query_rows(self):
        def forward(q, query_layout, **kwargs):
            self.assertEqual(query_layout, CPDecodeQueryLayout(7, 1, 4))
            torch.testing.assert_close(q[:, 0], x[2:4])
            return q * 2

        x = torch.arange(21.0).view(7, 3)

        def gather(local):
            return torch.cat((x[:2] * 2, local, x[4:] * 2, torch.zeros(1, 3)))

        with patch(GATHER, side_effect=gather):
            for phase in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                torch.testing.assert_close(
                    self._forward(x, forward, phase, dp=True), x * 2
                )

    def test_only_dp_metadata_tracks_query_schedules(self):
        plain = DSV4Metadata(Mock(), None)
        self.assertFalse(hasattr(plain, "decode_dp_flashmla_metadata"))
        dp = DSV4PrefillCPDecodeDPMetadata(Mock(), None)
        for update in (dp.copy_, dp.refresh_for_breakable_cuda_graph_replay_):
            dp.decode_dp_flashmla_metadata[1] = object()
            update(plain)
            self.assertEqual(dp.decode_dp_flashmla_metadata, {})

    def test_uneven_verify_and_ghost_shards_round_trip_without_reordering(self):
        for rows in (1, 17, 144):
            source = torch.arange(rows * 3).view(rows, 3)
            layouts = [CPDecodeQueryLayout(rows, rank, 4) for rank in range(4)]
            shards = [layout.select(source, value=-1) for layout in layouts]
            with patch(GATHER, return_value=torch.cat(shards)):
                torch.testing.assert_close(layouts[0].gather(shards[0]), source)


if __name__ == "__main__":
    unittest.main()
