import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDeepSeekV4PP(CustomTestCase):
    def test_tail_activations_keep_full_pp_layout(self):
        """The receiving rank must select tail rows from the normal IPC layout."""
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
        model.pp_group = NS(is_first_rank=False, is_last_rank=False)
        model.config = NS(model_type="deepseek_v41")
        model.hc_mult, model.hidden_size = 1, 2
        model.hc_pre_from_prev_sublayer = True
        model.dspark_layers_to_capture = None
        model._can_run_tbo = lambda batch: False
        model._install_pp_state = lambda *args: None
        model._forward_layers_hc_pre_from_prev = lambda *args: (
            compact[:, None, :],
            compact + 100,
            tail,
        )
        exported = []
        model._export_pp_state = lambda tensors, batch, tail=None: exported.append(tail)
        ids, batch = torch.arange(8), NS()
        with (
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(deepseek_v4, "get_parallel", return_value=NS(attn_dp_size=1)),
            patch.object(deepseek_v4, "get_attn_backend"),
        ):
            output = model._forward_impl(
                ids,
                ids,
                batch,
                None,
                PPProxyTensors({"hidden_states": torch.zeros(8, 2)}),
            )
        for name, values in (
            ("hidden_states", compact),
            ("prev_pre", compact + 100),
        ):
            expected = torch.zeros(8, 2)
            expected[indices] = values
            torch.testing.assert_close(output[name], expected)
            torch.testing.assert_close(tail.rows(output[name]), values)
        self.assertEqual(exported, [tail])

    def test_decoder_replay_preserves_other_pp_gates(self):
        """Decoder replay must be selectable without weakening the PP gates."""
        cfg = NS(
            disaggregation_mode="prefill",
            language_model_only=True,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
            attn_dp_size=1,
            ep_join_mode="none",
            speculative_algorithm=None,
            enable_encoder_swa_bounded_replay=False,
            enable_decoder_swa_bounded_replay=True,
            disable_radix_cache=True,
            cuda_graph_config=NS(prefill=NS(backend=Backend.DISABLED)),
            pp_size=2,
            tp_size=4,
            dsv4_attn_backend="flashmla",
            enable_hisparse=False,
            enable_two_batch_overlap=False,
            enable_return_hidden_states=False,
            moe_a2a_backend="none",
        )
        with patch.object(
            deepseek_v4_hook,
            "get_platform",
            return_value=NS(is_cuda=True, is_hip=False),
        ):
            deepseek_v4_hook.validate_deepseek_v41_pp(cfg)
            record = object()
            with (
                patch.object(deepseek_v4_hook, "resolving_view", return_value=cfg),
                patch.object(
                    deepseek_v4_hook,
                    "model_config_of",
                    return_value=NS(hf_config=NS(model_type="deepseek_v41")),
                ),
                patch(
                    "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                    return_value=False,
                ),
                patch.object(deepseek_v4_hook, "declare_resolution") as declare,
            ):
                for replay in (True, False, None):
                    with self.subTest(replay=replay):
                        cfg.enable_decoder_swa_bounded_replay = replay
                        declare.reset_mock()
                        deepseek_v4_hook.validate_deepseek_v41_features(record)
                        if replay is None:
                            declare.assert_called_once_with(
                                record,
                                "validate_deepseek_v41_features",
                                enable_decoder_swa_bounded_replay=True,
                            )
                        else:
                            declare.assert_not_called()
                cfg.enable_decoder_swa_bounded_replay = True
            cfg.enable_encoder_swa_bounded_replay = True
            with self.assertRaisesRegex(ValueError, "encoder bounded SWA replay"):
                deepseek_v4_hook.validate_deepseek_v41_pp(cfg)
            cfg.enable_encoder_swa_bounded_replay = False
            cfg.cuda_graph_config.prefill.backend = Backend.BREAKABLE
            with self.assertRaisesRegex(ValueError, "prefill CUDA graph"):
                deepseek_v4_hook.validate_deepseek_v41_pp(cfg)

    def test_replay_initialization_respects_local_source_ownership(self):
        """Ranks before or after source layer 20 must not inspect its sentinel."""
        config = NS(
            hidden_size=4,
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_mult=2,
            hc_pre_from_prev_sublayer=True,
            num_hidden_layers=40,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            candidate_source_layer_id=20,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            model_type="deepseek_v41",
            vision_n_layers=0,
        )
        for start, end, expected_start, writes_source in (
            (0, 20, None, False),
            (20, 40, 20, True),
            (0, 21, 20, True),
            (21, 40, 21, False),
        ):
            with self.subTest(start=start, end=end):
                # Remote layers remain real PPMissingLayer sentinels: reading
                # .engram on the absent source must fail, as it did before.
                layers = torch.nn.ModuleList(
                    torch.nn.Identity()
                    if start <= i < end
                    else deepseek_v4.PPMissingLayer()
                    for i in range(40)
                )
                if writes_source:
                    layers[20].engram = None
                with (
                    patch.object(deepseek_v4, "_is_cuda", False),
                    patch.object(deepseek_v4, "_is_hip", False),
                    patch.object(deepseek_v4, "_is_npu", False),
                    patch.object(
                        deepseek_v4,
                        "get_parallel",
                        return_value=NS(
                            pp_group=NS(is_first_rank=False, is_last_rank=False)
                        ),
                    ),
                    patch.object(
                        deepseek_v4,
                        "get_exec",
                        return_value=NS(
                            features=NS(enable_decoder_swa_bounded_replay=True)
                        ),
                    ),
                    patch.object(
                        deepseek_v4, "make_pp_layers", return_value=(layers, start, end)
                    ),
                    patch.object(
                        deepseek_v4.EngramLayout, "from_config", return_value=None
                    ),
                    patch.object(
                        deepseek_v4,
                        "is_cross_layer_mhc_fusion_enabled",
                        return_value=False,
                    ),
                    patch.object(
                        deepseek_v4,
                        "_is_fused_mhc_post_pre_enabled_xpu",
                        return_value=False,
                    ),
                    patch.object(
                        deepseek_v4.DecoderReplayTail, "maybe_create", return_value=None
                    ),
                ):
                    model = deepseek_v4.DeepseekV4Model(config)
                self.assertEqual(model.late_layer_start, expected_start)
                self.assertEqual(model.tail_writes_source_kv, writes_source)

    def test_tail_handoff_uses_tail_rows_and_destination_pages(self):
        """Tail picks use receiver KV pages and mixed-request tail row counts."""
        raw = torch.tensor([[0, 3, -1], [1, 2, -1], [0, 1, -1]], dtype=torch.int32)

        def make_metadata(pages):
            core = NS(
                page_table=torch.tensor(pages, dtype=torch.int32),
                raw=torch.zeros_like(raw),
                physical=torch.zeros_like(raw),
            )
            core.sparse_raw_indices = lambda ratio: core.raw if ratio == 1 else None
            core.sparse_page_indices = lambda ratio: core.physical
            return NS(
                core_metadata=core,
                candidate_metadata=None,
                late_layer_tail=NS(extend_seq_lens_cpu=[2, 1]),
            )

        sender = make_metadata([[3], [3], [4]])
        sender.core_metadata.raw.copy_(raw)
        blocks = torch.tensor([[0], [0], [0]], dtype=torch.int32)
        sender.candidate_metadata = BlockIds(blocks, [2, 1])
        receiver = make_metadata([[7], [7], [9]])
        full = make_metadata([[11], [11], [13]])
        backend = NS(forward_metadata=full, tail_forward_metadata=sender)
        pool = NS(
            page_size=4,
            export_source_pages=lambda source, pages: {},
            install_source_pages=lambda *args: None,
        )
        model = NS(
            end_layer=21,
            config=NS(
                compress_ratios=[0] * 20 + [1] * 20,
                kv_source_layer_ids=[20],
                index_source_layer_ids=[20, 24, 28],
            ),
            _pp_source_page_ids=lambda batch: torch.tensor([1]),
        )
        batch = NS(extend_seq_lens_cpu=[4096, 1])
        tensors = {}
        with (
            patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
        ):
            deepseek_v4.DeepseekV4Model._export_pp_state(
                model, tensors, batch, sender.late_layer_tail
            )
            backend.tail_forward_metadata = receiver
            deepseek_v4.DeepseekV4Model._install_pp_state(
                model, PPProxyTensors(tensors), batch
            )
        self.assertTrue(tensors["pp_late_layer_tail"])
        torch.testing.assert_close(receiver.core_metadata.raw, raw)
        torch.testing.assert_close(
            receiver.core_metadata.physical,
            torch.tensor([[28, 31, -1], [29, 30, -1], [36, 37, -1]], dtype=torch.int32),
        )
        torch.testing.assert_close(full.core_metadata.raw, torch.zeros_like(raw))
        self.assertEqual(receiver.candidate_metadata.rows_per_request, [2, 1])
        torch.testing.assert_close(receiver.candidate_metadata.blocks, blocks)

    def test_incremental_source_pages(self):
        source_pages = deepseek_v4.DeepseekV4Model._pp_source_page_ids
        mapping = torch.arange(4, 36).reshape(2, 16)
        with (
            patch.object(
                deepseek_v4,
                "get_req_to_token_pool",
                return_value=NS(req_to_token=mapping),
            ),
            patch.object(
                deepseek_v4, "get_token_to_kv_pool", return_value=NS(page_size=4)
            ),
        ):
            for prefix, length, expected in (
                (0, 5, [5, 6]),
                (4, 9, [6, 7]),
                (5, 9, [6, 7]),
                (9, 9, []),
                (0, 1, [5]),
            ):
                with self.subTest(prefix=prefix, length=length):
                    batch = NS(
                        req_pool_indices=torch.tensor([1, 0]),
                        seq_lens_cpu=[length, length],
                        extend_prefix_lens_cpu=[prefix, prefix],
                    )
                    for offset in (0, 40):
                        mapping[1] = torch.arange(20, 36) + offset
                        pages = source_pages(None, batch)
                        torch.testing.assert_close(
                            pages,
                            torch.tensor(
                                [page + offset // 4 for page in expected]
                                + [page - 4 for page in expected],
                                dtype=torch.int64,
                            ),
                        )
            mapping.resize_(1, 131072).copy_(torch.arange(131072).reshape(1, -1))
            batch.req_pool_indices = torch.tensor([0])
            total = 0
            for prefix in range(0, 131072, 512):
                batch.extend_prefix_lens_cpu, batch.seq_lens_cpu = (
                    [prefix],
                    [prefix + 512],
                )
                total += source_pages(None, batch).numel()
            self.assertEqual(total, 131072 // 4)

    def test_handoff_remaps_logical_picks(self):
        raw = torch.tensor([[0, 3, -1], [1, 2, -1]], dtype=torch.int32)
        core = NS(
            c1_sparse_raw_indices=raw,
            c2_sparse_raw_indices=None,
            page_table=torch.tensor([[7], [9]], dtype=torch.int32),
            c1_sparse_page_indices=torch.zeros_like(raw),
        )
        core.sparse_raw_indices = lambda ratio: getattr(
            core, f"c{ratio}_sparse_raw_indices"
        )
        core.sparse_page_indices = lambda ratio: getattr(
            core, f"c{ratio}_sparse_page_indices"
        )
        blocks = torch.tensor([[0], [0]], dtype=torch.int32)
        metadata = NS(core_metadata=core, candidate_metadata=BlockIds(blocks, [1, 1]))
        installed = []
        pool = NS(
            page_size=4,
            export_source_pages=lambda source, pages: {"kv": pages.clone()},
            install_source_pages=lambda *args: installed.append(args),
        )
        model = NS(
            end_layer=25,
            config=NS(
                compress_ratios=[0] * 20 + [1] * 20,
                kv_source_layer_ids=[20],
                index_source_layer_ids=[20, 24, 28],
            ),
            _pp_source_page_ids=lambda batch: torch.tensor([1, 2]),
        )
        tensors, batch = {}, NS(extend_seq_lens_cpu=[1, 1])
        with (
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                return_value=NS(forward_metadata=metadata),
            ),
            patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=pool),
        ):
            deepseek_v4.DeepseekV4Model._export_pp_state(model, tensors, batch)
            model._pp_source_page_ids = lambda batch: torch.tensor([11, 12])
            core.c1_sparse_raw_indices, metadata.candidate_metadata = (
                torch.zeros_like(raw),
                None,
            )
            deepseek_v4.DeepseekV4Model._install_pp_state(
                model, PPProxyTensors(tensors), batch
            )
        torch.testing.assert_close(core.c1_sparse_raw_indices, raw)
        torch.testing.assert_close(
            core.c1_sparse_page_indices,
            torch.tensor([[28, 31, -1], [37, 38, -1]], dtype=torch.int32),
        )
        torch.testing.assert_close(metadata.candidate_metadata.blocks, blocks)
        self.assertEqual(installed[0][0], 20)
        torch.testing.assert_close(installed[0][1], torch.tensor([11, 12]))
        torch.testing.assert_close(installed[0][2]["kv"], torch.tensor([1, 2]))


if __name__ == "__main__":
    unittest.main()
