import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.layers.attention.dsv4.v41_indexer import sparse_table
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.models import deepseek_v4
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDeepseekV41PP(CustomTestCase):
    def test_tail_activations_keep_full_pp_layout(self):
        """A downstream stage must be able to select the same tail rows again."""
        indices = torch.tensor([2, 3, 7])
        tail = LateLayerTail(
            token_indices=indices,
            positions=indices,
            extend_seq_lens=torch.tensor([2, 1]),
            extend_seq_lens_cpu=[2, 1],
            swa_out_cache_loc=indices,
        )
        compact = torch.arange(6.0).reshape(3, 2)
        model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
        torch.nn.Module.__init__(model)
        model.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
        model.config = SimpleNamespace(model_type="deepseek_v41")
        model.hc_mult, model.hidden_size = 1, 2
        model.hc_pre_from_prev_sublayer = True
        model.dspark_layers_to_capture = None
        model._can_run_tbo = lambda batch: False
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            extend_seq_lens_cpu=[4, 4],
        )
        ids = torch.arange(8)
        with (
            get_parallel().override(attn_dp_size=1),
            patch.object(deepseek_v4, "get_attn_backend"),
            patch.object(model, "_install_pp_state"),
            patch.object(model, "_export_pp_state"),
            patch.object(
                model,
                "_forward_layers_hc_pre_from_prev",
                return_value=(compact[:, None, :], compact + 100, tail),
            ),
        ):
            output = model._forward_impl(
                ids,
                ids,
                batch,
                None,
                PPProxyTensors({"hidden_states": torch.zeros(8, 2), "prev_pre": None}),
            )

        for name, values in (("hidden_states", compact), ("prev_pre", compact + 100)):
            expected = torch.zeros(8, 2)
            expected[indices] = values
            torch.testing.assert_close(output[name], expected)

    def test_tail_handoff_remaps_slots_in_tail_metadata(self):
        """Only tail rows are transferred, and their pages are local to each rank."""
        raw = torch.tensor([[0, 4], [1, -1]], dtype=torch.int32)
        blocks = torch.tensor([[0], [1]], dtype=torch.int32)
        tail = SimpleNamespace(extend_seq_lens_cpu=[1, 1])
        config = SimpleNamespace(
            num_hidden_layers=3,
            compress_ratios=[1, 0, 1],
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
        )
        stage = SimpleNamespace(end_layer=2, config=config)
        pool = SimpleNamespace(
            sources_by_ratio={1: []},
            page_size=4,
        )
        source_tail = SimpleNamespace(
            core_metadata=SimpleNamespace(sparse_raw_indices=lambda ratio: raw),
            candidate_metadata=BlockIds(blocks, [1, 1]),
        )
        received_raw = torch.empty_like(raw)
        received_slots = torch.empty_like(raw)
        destination_tail = SimpleNamespace(
            late_layer_tail=tail,
            core_metadata=SimpleNamespace(
                page_table=torch.tensor([[6, 4], [7, 0]], dtype=torch.int32),
                sparse_raw_indices=lambda ratio: received_raw,
                sparse_page_indices=lambda ratio: received_slots,
            ),
            candidate_metadata=None,
        )
        full = SimpleNamespace(candidate_metadata=None)
        batch = SimpleNamespace(extend_seq_lens_cpu=[3, 4])
        outgoing = {}
        with (
            patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                side_effect=[
                    SimpleNamespace(
                        forward_metadata=full, tail_forward_metadata=source_tail
                    ),
                    SimpleNamespace(
                        forward_metadata=full, tail_forward_metadata=destination_tail
                    ),
                ],
            ),
        ):
            deepseek_v4.DeepseekV4Model._export_pp_state(
                stage, outgoing, batch, tail=tail
            )
            deepseek_v4.DeepseekV4Model._install_pp_state(
                stage, PPProxyTensors(outgoing), batch
            )

        torch.testing.assert_close(received_raw, raw)
        torch.testing.assert_close(
            received_slots, torch.tensor([[24, 16], [29, -1]], dtype=torch.int32)
        )
        self.assertIsNone(full.candidate_metadata)
        self.assertEqual(destination_tail.candidate_metadata.rows_per_request, [1, 1])
        torch.testing.assert_close(destination_tail.candidate_metadata.blocks, blocks)

    def test_source_pages_only_include_the_current_chunk(self):
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([2, 0, 1]),
            extend_prefix_lens_cpu=[5, 4, 8],
            seq_lens_cpu=[9, 5, 8],
        )
        with (
            patch.object(
                deepseek_v4,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(req_to_token=torch.arange(48).view(3, 16)),
            ),
            patch.object(
                deepseek_v4,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(page_size=4),
            ),
        ):
            pages = deepseek_v4.DeepseekV4Model._pp_source_page_ids(None, batch)
        torch.testing.assert_close(pages, torch.tensor([9, 10, 1]))

    def test_handoff_readdresses_source_pages_and_sparse_slots(self):
        source = torch.arange(16, dtype=torch.uint8).reshape(8, 2)
        destination = torch.zeros_like(source)
        source_raw = torch.tensor([[0, 4, -1], [2, 3, -1]], dtype=torch.int32)
        received_raw = torch.empty_like(source_raw)
        received_slots = torch.empty_like(source_raw)
        blocks = torch.tensor([[0], [0]], dtype=torch.int32)
        source_metadata = SimpleNamespace(
            core_metadata=SimpleNamespace(sparse_raw_indices=lambda ratio: source_raw),
            candidate_metadata=BlockIds(blocks, [1, 1]),
        )
        destination_metadata = SimpleNamespace(
            core_metadata=SimpleNamespace(
                sparse_raw_indices=lambda ratio: received_raw,
                sparse_page_indices=lambda ratio: received_slots,
                page_table=torch.tensor([[6, 4], [7, 0]], dtype=torch.int32),
            ),
            candidate_metadata=None,
        )
        stage = SimpleNamespace(
            end_layer=2,
            config=SimpleNamespace(
                num_hidden_layers=4,
                compress_ratios=[0, 1, 0, 1],
                kv_source_layer_ids=[1],
                index_source_layer_ids=[1],
            ),
            _pp_source_page_ids=lambda batch: torch.tensor([1, 2]),
        )
        source_pool = SimpleNamespace(
            sources_by_ratio={1: [1]},
            pp_source_page_views=lambda layer, pages: {"kv": (source, pages)},
        )
        destination_pool = SimpleNamespace(
            page_size=4,
            sources_by_ratio={1: [1]},
            pp_source_page_views=lambda layer, pages: {"kv": (destination, pages)},
        )
        batch = SimpleNamespace(extend_seq_lens_cpu=[1, 1])
        tensors = {}
        with (
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                side_effect=[
                    SimpleNamespace(forward_metadata=source_metadata),
                    SimpleNamespace(forward_metadata=destination_metadata),
                ],
            ),
            patch.object(
                deepseek_v4,
                "get_token_to_kv_pool",
                side_effect=[source_pool, destination_pool],
            ),
        ):
            deepseek_v4.DeepseekV4Model._export_pp_state(stage, tensors, batch)
            stage._pp_source_page_ids = lambda batch: torch.tensor([6, 4])
            deepseek_v4.DeepseekV4Model._install_pp_state(
                stage, PPProxyTensors(tensors), batch
            )

        torch.testing.assert_close(destination[[6, 4]], source[[1, 2]])
        self.assertEqual(destination[[1, 2]].count_nonzero().item(), 0)
        torch.testing.assert_close(received_raw, source_raw)
        torch.testing.assert_close(
            received_slots,
            torch.tensor([[24, 16, -1], [30, 31, -1]], dtype=torch.int32),
        )
        torch.testing.assert_close(
            destination_metadata.candidate_metadata.blocks, blocks
        )

    def test_intermediate_stage_relays_state_without_a_local_mirror(self):
        stage = SimpleNamespace(
            end_layer=3,
            config=SimpleNamespace(
                num_hidden_layers=4,
                compress_ratios=[0, 1, 0, 1],
                kv_source_layer_ids=[1],
                index_source_layer_ids=[1],
            ),
        )
        payload = {
            "pp_source_1_kv": torch.tensor([[5]]),
            "pp_source_1_index": torch.tensor([[3]]),
            "pp_raw_indices_1": torch.tensor([[1]]),
            "pp_candidate_blocks": torch.tensor([[0]]),
            "pp_candidate_dtype": torch.uint8,
        }
        incoming = PPProxyTensors({**payload, "hidden_states": torch.ones(1, 2)})
        batch = SimpleNamespace(extend_seq_lens_cpu=[1])
        outgoing = {}
        with (
            patch.object(
                deepseek_v4,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(sources_by_ratio={}, index_pools={}),
            ),
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                return_value=SimpleNamespace(
                    forward_metadata=SimpleNamespace(
                        core_metadata=object(), candidate_metadata=None
                    )
                ),
            ),
        ):
            deepseek_v4.DeepseekV4Model._install_pp_state(stage, incoming, batch)
            deepseek_v4.DeepseekV4Model._export_pp_state(
                stage, outgoing, batch, incoming
            )

        self.assertEqual(outgoing.keys(), payload.keys())
        for name, value in payload.items():
            self.assertIs(outgoing[name], value)

    def test_sparse_candidate_table_is_rebuilt_from_receiver_pages(self):
        pool = SimpleNamespace(
            page_size=8,
            sources_by_ratio={},
            index_pools={1: SimpleNamespace(page_size=2)},
        )
        metadata = SimpleNamespace(
            core_metadata=SimpleNamespace(
                page_table=torch.tensor([[5, 3]], dtype=torch.int32)
            ),
            candidate_metadata=None,
        )
        tensors = {
            "pp_candidate_blocks": torch.tensor([[0]], dtype=torch.int32),
            "pp_candidate_dtype": torch.uint8,
            "pp_candidate_compress_lens": torch.tensor([9], dtype=torch.int32),
            "pp_candidate_request_ids": torch.tensor([0], dtype=torch.int32),
            "pp_candidate_valid_lens": torch.tensor([1], dtype=torch.int32),
        }
        with (
            patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                return_value=SimpleNamespace(forward_metadata=metadata),
            ),
            patch.object(sparse_table, "_build_prefill_table") as rebuild,
        ):
            deepseek_v4.DeepseekV4Model._install_pp_state(
                None,
                PPProxyTensors(tensors),
                SimpleNamespace(extend_seq_lens_cpu=[1]),
            )
        torch.testing.assert_close(
            rebuild.call_args.kwargs["page_table"],
            torch.tensor([[20, 21, 22, 23, 12, 13, 14, 15]], dtype=torch.int32),
        )
        self.assertIs(metadata.candidate_metadata, rebuild.return_value)


if __name__ == "__main__":
    unittest.main()
