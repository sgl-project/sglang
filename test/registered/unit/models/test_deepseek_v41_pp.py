import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.layers.attention.dsv4.v41_indexer import sparse_table
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDeepseekV41PP(unittest.TestCase):
    def test_dspark_pp_validation_keeps_mooncake_and_replay_limits(self):
        config = dict(
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            language_model_only=True,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
            attn_dp_size=1,
            ep_join_mode=None,
            enable_kv_cache_sharding=False,
            speculative_algorithm="DSPARK",
            enable_encoder_swa_bounded_replay=False,
            enable_decoder_swa_bounded_replay=False,
            disable_radix_cache=True,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=deepseek_v4_hook.Backend.DISABLED)
            ),
        )
        with patch.object(
            deepseek_v4_hook, "get_platform", return_value=SimpleNamespace(is_cuda=True)
        ):
            deepseek_v4_hook._validate_deepseek_v41_pp_prefill(
                SimpleNamespace(**config)
            )
            for key, value, error in (
                ("disaggregation_transfer_backend", "nixl", "other than Mooncake"),
                ("speculative_algorithm", "EAGLE", "other than DSpark"),
                ("enable_decoder_swa_bounded_replay", True, "bounded SWA replay"),
            ):
                with self.subTest(key), self.assertRaisesRegex(ValueError, error):
                    deepseek_v4_hook._validate_deepseek_v41_pp_prefill(
                        SimpleNamespace(**{**config, key: value})
                    )

    def test_dspark_capture_relays_through_a_stage_without_taps(self):
        stages = [
            SimpleNamespace(
                config=SimpleNamespace(model_type="deepseek_v41", num_hidden_layers=40),
                pp_group=SimpleNamespace(world_size=3, is_last_rank=rank == 2),
                model=SimpleNamespace(start_layer=start, end_layer=end),
            )
            for rank, (start, end) in enumerate(((0, 15), (15, 30), (30, 40)))
        ]
        for stage in stages:
            deepseek_v4.DeepseekV4ForCausalLM.set_dspark_layers_to_capture(
                stage, [3, 9, 36]
            )
        self.assertEqual(
            [stage.model.dspark_layers_to_capture for stage in stages],
            [[3, 9], [], [36]],
        )
        self.assertEqual(
            [stage.capture_aux_hidden_states for stage in stages], [False, False, True]
        )

        key = deepseek_v4._PP_DSPARK_AUX_KEY
        early = torch.tensor([[3, 9], [30, 90]])
        late = torch.tensor([[36], [360]])
        relayed = deepseek_v4._collect_dspark_pp_aux(None, PPProxyTensors({key: early}))
        self.assertIs(relayed, early)
        result = deepseek_v4._collect_dspark_pp_aux(
            late, PPProxyTensors({key: relayed})
        )
        torch.testing.assert_close(result, torch.tensor([[3, 9, 36], [30, 90, 360]]))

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
