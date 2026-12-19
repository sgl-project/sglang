"""Decode query shards must reconstruct the batch, including empty ranks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4 import MQALayer
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DecodeIndexerHarness:
    """Exercise row selection and page writeback without a GPU model runner."""

    forward_low_ratio_sources = DeepseekV4AttnBackend.forward_low_ratio_sources
    _low_ratio_in_prefill_graph = DeepseekV4AttnBackend._low_ratio_in_prefill_graph
    low_ratio_prefill_graph = False
    _low_ratio_index_topk = DeepseekV4AttnBackend._low_ratio_index_topk
    _make_low_ratio_decode_indexer_inputs = (
        DeepseekV4AttnBackend._make_low_ratio_decode_indexer_inputs
    )
    tail_source_kv_layer_id = None


class _AttentionForwardHarness(MQALayer):
    """Exercise real forward dispatch with CPU stand-ins for GPU projections."""

    def __init__(self, *, is_dsv41, decode_dp):
        torch.nn.Module.__init__(self)
        self.is_dsv41 = is_dsv41
        self.enable_decode_dp_for_prefill_cp = decode_dp
        self.alt_streams = None
        self.compress_ratio = 4
        self.q_head_norm = True
        self.attn_tp_size = 1
        self.n_local_heads = 1
        self.head_dim = 3
        self.attn_sink = torch.nn.Parameter(torch.zeros(1))
        self.attn_mqa = SimpleNamespace(layer_id=0, v_head_dim=3)

    def _forward_prepare(self, x, *args, **kwargs):
        return x.unsqueeze(1), None

    def _forward_prepare_decode_dp_for_prefill_cp(
        self, x, positions, forward_batch, attn_backend, layout, q_out, x_quant
    ):
        return layout.select(x).unsqueeze(1), None

    def _project_wo_a(self, o, **kwargs):
        return o.flatten(start_dim=1)

    def _project_wo_b(self, o, defer_all_reduce):
        return o


class TestCPDecodeDP(CustomTestCase):
    def test_decode_modes_and_draft_tp(self):
        with get_context().override_server_args(
            device="cuda",
            tp_size=4,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy="interleave",
        ):
            for mode in (None, "tp", "dp"):
                with (
                    self.subTest(mode=mode),
                    get_parallel().override(cp_decode_attn_mode=mode, attn_cp_rank=1),
                ):
                    # DSpark uses TP views even when target queries use DP.
                    self.assertEqual(
                        CpDecodeAttnTpContext().is_enabled, mode is not None
                    )
                    for phase in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                        fb = SimpleNamespace(forward_mode=phase)
                        layout = cp_decode_query_layout(fb, 7)
                        expected = (
                            CPDecodeQueryLayout(7, 1, 4) if mode == "dp" else None
                        )
                        self.assertEqual(layout, expected)
                    for phase in (ForwardMode.EXTEND, ForwardMode.DRAFT_EXTEND_V2):
                        fb = SimpleNamespace(forward_mode=phase)
                        self.assertIsNone(cp_decode_query_layout(fb, 7))

    def test_projected_index_queries_follow_page_and_output_row_ownership(self):
        """Hoisted queries must not score another rank's pages or overwrite its IDs."""
        with get_context().override_server_args(
            device="cuda",
            tp_size=4,
            attn_cp_size=4,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            _model_config=SimpleNamespace(
                attention_arch=AttentionArch.MLA,
                hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
            ),
        ):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                for rows, shards in (
                    (1, ([0], [], [], [])),
                    (
                        17,
                        (
                            list(range(5)),
                            list(range(5, 10)),
                            list(range(10, 15)),
                            [15, 16],
                        ),
                    ),
                ):
                    for rank, owned in enumerate(shards):
                        for dp in (False, True):
                            with self.subTest(mode=mode, rows=rows, rank=rank, dp=dp):
                                pos = torch.arange(rows)
                                output = torch.full((rows, 1), -1, dtype=torch.int32)
                                pages = SimpleNamespace(
                                    page_table=(pos + 200)[:, None],
                                    compressed_seq_lens=pos + 300,
                                )
                                backend = _DecodeIndexerHarness()
                                backend.enable_decode_dp_for_prefill_cp = dp
                                backend.forward_metadata = SimpleNamespace(
                                    low_ratio_req_indices=pos + 1000,
                                    low_ratio_pos_i64=pos,
                                    c1_indexer_metadata=pages,
                                    core_metadata=SimpleNamespace(
                                        sparse_page_indices=lambda _: output
                                    ),
                                    candidate_metadata=None,
                                )

                                def score(inputs):
                                    self.assertGreater(inputs.x.shape[0], 0)
                                    q, sf, weights = inputs.index_q
                                    p = inputs.positions
                                    torch.testing.assert_close(
                                        q[:, 0, 0].long(), p + 10
                                    )
                                    torch.testing.assert_close(sf[:, 0], p + 20)
                                    torch.testing.assert_close(
                                        weights[:, 0], (p + 30).float()
                                    )
                                    torch.testing.assert_close(
                                        inputs.req_rows, p + 1000
                                    )
                                    torch.testing.assert_close(
                                        inputs.paged_metadata.page_table[:, 0], p + 200
                                    )
                                    torch.testing.assert_close(
                                        inputs.paged_metadata.compressed_seq_lens,
                                        p + 300,
                                    )
                                    inputs.out_page_indices.copy_(
                                        q[:, 0, :1].int() + sf.int() + weights.int()
                                    )

                                # Substitute the GPU scoring boundary; the backend's
                                # dispatch, metadata slicing and writeback views are real.
                                backend.full_topk_indexer = SimpleNamespace(
                                    topk_decode=score
                                )
                                layer = SimpleNamespace(
                                    layer_id=0,
                                    compress_ratio=1,
                                    compressor=None,
                                    indexer=SimpleNamespace(
                                        is_candidate_source=False, uses_candidates=False
                                    ),
                                    freqs_cis=torch.empty(0),
                                )
                                index_q = (
                                    (pos + 10)[:, None, None]
                                    .expand(-1, 1, 64)
                                    .to(torch.int8),
                                    (pos + 20)[:, None],
                                    (pos + 30)[:, None].float(),
                                )
                                with get_parallel().override(
                                    attn_cp_size=4,
                                    attn_cp_rank=rank,
                                    cp_decode_attn_mode="dp",
                                ):
                                    backend.forward_low_ratio_sources(
                                        layer=layer,
                                        x=pos[:, None].float(),
                                        q_lora=pos[:, None].float(),
                                        positions=pos,
                                        forward_batch=SimpleNamespace(
                                            forward_mode=mode,
                                            encoder_swa_replay=False,
                                            attn_cp_metadata=None,
                                        ),
                                        index_q=index_q,
                                    )
                                expected = torch.full_like(output, -1)
                                selected = owned if dp else list(range(rows))
                                expected[selected, 0] = (pos[selected] * 3 + 60).int()
                                torch.testing.assert_close(output, expected)
                                self.assertEqual(pages.page_table.shape[0], rows)
                                self.assertEqual(
                                    pages.compressed_seq_lens.shape[0], rows
                                )

    def _forward_with_backend(self, x, backend, mode, *, is_dsv41=True, layout=None):
        layer = _AttentionForwardHarness(
            is_dsv41=is_dsv41, decode_dp=layout is not None
        )
        module = "sglang.srt.models.deepseek_v4"
        with (
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
            envs.SGLANG_NPU_USE_MULTI_STREAM.override(False),
            patch(f"{module}.get_attn_backend", return_value=backend),
            patch(
                f"{module}.get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch(f"{module}.cp_decode_query_layout", return_value=layout),
            patch(f"{module}.is_in_breakable_cuda_graph", return_value=False),
            patch(f"{module}._is_npu", layout is None),
            patch(f"{module}._is_cuda", False),
            patch(f"{module}._is_hip", False),
            patch(f"{module}._is_gfx95_supported", False),
            patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
        ):
            return layer.forward(
                x, torch.arange(x.shape[0]), SimpleNamespace(forward_mode=mode)
            )

    def test_non_dp_forward_accepts_strict_backend_signature(self):
        """Ascend-style backends reject even query_layout=None."""

        def forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            *,
            compress_ratio=0,
            attn_sink=None,
            save_kv_cache=True,
        ):
            return q * 2

        x = torch.arange(12, dtype=torch.float32).view(4, 3)
        backend = SimpleNamespace(forward_metadata=None, forward=forward)
        for is_dsv41 in (False, True):
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
            ):
                with self.subTest(is_dsv41=is_dsv41, mode=mode):
                    output = self._forward_with_backend(
                        x, backend, mode, is_dsv41=is_dsv41
                    )
                    torch.testing.assert_close(output, x * 2)

    def test_dp_forward_passes_layout_and_gathers_query_rows(self):
        def forward(
            q,
            k,
            v,
            layer,
            forward_batch,
            *,
            compress_ratio,
            attn_sink,
            save_kv_cache,
            query_layout,
        ):
            return q * query_layout.size

        x = torch.arange(12, dtype=torch.float32).view(4, 3)
        backend = SimpleNamespace(forward_metadata=None, forward=forward)
        layout = CPDecodeQueryLayout(rows=4, rank=1, size=2)
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with (
                self.subTest(mode=mode),
                patch(
                    "sglang.srt.layers.cp.interleave.attn_cp_interleave_gather",
                    side_effect=lambda local: torch.cat((x[:2] * 2, local)),
                ),
            ):
                output = self._forward_with_backend(x, backend, mode, layout=layout)
                torch.testing.assert_close(output, x * 2)

    def test_tp_attention_skips_query_dp_layout_and_configuration(self):
        layer = _AttentionForwardHarness(is_dsv41=True, decode_dp=False)
        x = torch.arange(6).view(2, 3)
        metadata = DSV4Metadata(None, None, real_num_tokens=1)
        layer._forward_real_rows = lambda x, *args, **kwargs: x[:1]
        module = "sglang.srt.models.deepseek_v4"
        with (
            patch(
                f"{module}.get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch(
                f"{module}.get_attn_backend",
                return_value=SimpleNamespace(forward_metadata=metadata),
            ),
            patch(
                "sglang.srt.layers.cp.cp_decode_attn_dp.get_parallel",
                side_effect=AssertionError("TP queried the DP configuration"),
            ),
            patch(
                f"{module}.cp_decode_query_layout",
                side_effect=AssertionError("TP constructed a query-DP layout"),
            ),
        ):
            output = layer.forward(x, torch.arange(2), SimpleNamespace())
        torch.testing.assert_close(output, x[:1])

    def test_only_dp_metadata_tracks_query_schedules(self):
        state = []
        core = SimpleNamespace(
            copy_=lambda other: state.append(("copy", other)),
            refresh_for_breakable_cuda_graph_replay_=lambda other: state.append(
                ("refresh", other)
            ),
        )
        plain = DSV4Metadata(core, None)
        self.assertFalse(hasattr(plain, "decode_dp_flashmla_metadata"))
        dp = DSV4PrefillCPDecodeDPMetadata(core, None)
        dp.decode_dp_flashmla_metadata[1] = object()
        dp.copy_(plain)
        self.assertEqual(dp.decode_dp_flashmla_metadata, {})
        dp.decode_dp_flashmla_metadata[2] = object()
        dp.refresh_for_breakable_cuda_graph_replay_(plain)
        self.assertEqual(dp.decode_dp_flashmla_metadata, {})
        self.assertEqual(state, [("copy", core), ("refresh", core)])

    def test_uneven_verify_and_ghost_shards_round_trip_without_reordering(self):
        size = 4
        for rows in (1, 17, 144):
            source = torch.arange(rows * 3).view(rows, 3)
            shards = []
            for rank in range(size):
                layout = CPDecodeQueryLayout(rows, rank, size)
                shard = layout.select(source, value=-1)
                shards.append(shard)
            with patch(
                "sglang.srt.layers.cp.interleave.attn_cp_interleave_gather",
                return_value=torch.cat(shards),
            ):
                for rank, shard in enumerate(shards):
                    layout = CPDecodeQueryLayout(rows, rank, size)
                    torch.testing.assert_close(layout.gather(shard), source)


if __name__ == "__main__":
    unittest.main()
