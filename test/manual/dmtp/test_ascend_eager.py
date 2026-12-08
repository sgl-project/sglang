import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.mtp_anchor_ascend import (
    AnchorAscendForward,
    AscendDMTPAttention,
)
from sglang.srt.speculative.mtp_append_pack import pack_commit, scatter_commit_mapping


def run_gathered_attention(*, draft_block, batch, mapping, values, num_queries):
    values = values.reshape(-1, 1, 1)
    pool = SimpleNamespace(
        get_key_buffer=lambda _: torch.zeros_like(values),
        get_value_buffer=lambda _: values,
    )
    backend = SimpleNamespace(
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=mapping),
        forward_metadata=SimpleNamespace(swa_out_cache_loc=None),
        runner_ids=None,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        tp_k_head_num=1,
        tp_v_head_num=1,
        qk_head_dim=1,
        v_head_dim=1,
        scaling=1.0,
    )
    attention = AscendDMTPAttention(backend, draft_block=draft_block)
    return attention(
        torch.zeros(num_queries, 2), None, None, layer, batch, save_kv_cache=False
    )


class AscendAnchorTests(unittest.TestCase):
    def test_visible_slots_keep_unaligned_window_and_all_block_addresses(self):
        mapping = torch.arange(24000).reshape(4, 6000) + 10000
        backend = SimpleNamespace(
            page_size=16,
            speculative_num_draft_tokens=8,
            forward_mtp=None,
            req_to_token_pool=SimpleNamespace(req_to_token=mapping),
        )
        adapter = AnchorAscendForward(backend)
        prefixes = [4097, 4105, 5000, 3]
        blocks = torch.tensor(
            [
                [8000, 8001, 8002, 8003, 8004, 8005, 8006, 8007],
                [9000, 9001, 9002, 9003, 9004, 9005, 9006, 9007],
                [10000, 10001, 10002, 10003, 10004, 10005, 10006, 10007],
                [11000, 11001, 11002, 11003, 11004, 11005, 11006, 11007],
            ]
        )
        batch = SimpleNamespace(
            batch_size=4,
            seq_lens=torch.tensor(prefixes),
            req_pool_indices=torch.tensor([0, 1, 2, 3]),
            out_cache_loc=blocks,
        )
        visible = adapter._visible_slots(batch)
        for req, prefix in enumerate(prefixes):
            expected = torch.cat(
                (mapping[req, max(0, prefix - 4096) : prefix], blocks[req])
            )
            torch.testing.assert_close(visible[req], expected)
            torch.testing.assert_close(visible[req][-8:], blocks[req])

    def test_draft_gather_reads_all_current_block_rows(self):
        prefix = 4105
        mapping = torch.arange(4113).reshape(1, -1)
        blocks = torch.arange(prefix, prefix + 8)
        batch = SimpleNamespace(
            batch_size=1,
            seq_lens=torch.tensor([prefix]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=blocks,
        )
        values = torch.full((4113,), 50000.0)
        values[torch.cat((mapping[0, prefix - 4096 : prefix], blocks))] = 1.0
        out = run_gathered_attention(
            draft_block=True,
            batch=batch,
            mapping=mapping,
            values=values,
            num_queries=8,
        )
        torch.testing.assert_close(out, torch.ones(8, 2))

    def test_native_mtp_reads_shifted_mapping_with_causal_mask(self):
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([1, 0]),
            extend_prefix_lens_cpu=[2, 1],
            extend_seq_lens_cpu=[2, 1],
        )
        out = run_gathered_attention(
            draft_block=False,
            batch=batch,
            mapping=torch.tensor([[8, 2, 0, 0], [6, 0, 3, 7]]),
            values=torch.arange(10, dtype=torch.float32),
            num_queries=3,
        )
        torch.testing.assert_close(
            out, torch.tensor([3.0, 4.0, 5.0])[:, None].expand(-1, 2)
        )

    def test_ascend_rejects_non_greedy_requests(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.worker = SimpleNamespace(
            server_args=SimpleNamespace(speculative_draft_attention_backend="ascend")
        )
        with self.assertRaisesRegex(ValueError, "temperature=0"):
            controller.validate_sampling(
                SimpleNamespace(sampling_info=SimpleNamespace(is_all_greedy=False))
            )

    def test_controller_does_not_materialize_dense_mask(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        backend = SimpleNamespace(mtp_anchor_ascend=object())
        controller = MTPFirstController.__new__(MTPFirstController)
        controller.worker = SimpleNamespace(
            draft_model_runner=SimpleNamespace(attn_backend=backend)
        )
        self.assertIsNone(controller.mask(object()))


class PrefixReuseTests(unittest.TestCase):
    def test_prefix_reuse_rebuilds_native_private_state(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        mapping = torch.tensor(
            [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27]]
        )
        captured = {}

        class Native:
            target_mapping = SimpleNamespace(req_to_token=mapping)
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(req_to_token=mapping)
                )
            )
            bridge = SimpleNamespace(seed=lambda *args: None, wait_commit=lambda: None)

            def append(self, tokens, hidden, reqs, slots, prefixes, lengths):
                captured.update(
                    tokens=tokens.tolist(),
                    hidden=hidden.flatten().tolist(),
                    slots=slots.tolist(),
                    prefixes=prefixes,
                    lengths=lengths,
                )
                return torch.arange(500, 500 + tokens.numel()).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.final_buffer = torch.tensor([[100], [101], [102], [103], [104]])
        controller.target_hidden_cache = (1000 + torch.arange(32)).reshape(-1, 1)
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False

        def request(origin_input_ids, output_ids):
            return SimpleNamespace(
                origin_input_ids=origin_input_ids,
                get_fill_ids=lambda: origin_input_ids + output_ids,
            )

        batch = SimpleNamespace(
            extend_lens=[2, 3],
            prefix_lens=[4, 2],
            input_ids=torch.tensor([101, 102, 201, 202, 203]),
            out_cache_loc=torch.tensor([14, 15, 22, 23, 24]),
            req_pool_indices=torch.tensor([0, 1]),
            reqs=[
                request([10, 11], [12, 13, 101, 102]),
                request([20, 21, 201, 202, 203], []),
            ],
        )
        controller.prefill(batch, torch.tensor([999, 888]), torch.zeros(5, 1))

        self.assertEqual(
            captured["tokens"], [11, 12, 13, 101, 102, 999, 21, 201, 202, 203, 888]
        )
        self.assertEqual(
            captured["hidden"],
            [1010, 1011, 1012, 1013, 100, 101, 1020, 1021, 102, 103, 104],
        )
        self.assertEqual(
            captured["slots"], [10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24]
        )
        self.assertEqual(captured["prefixes"], [0, 0])
        self.assertEqual(captured["lengths"], [6, 5])
        self.assertEqual(controller.states[0].anchor, 6)
        self.assertEqual(controller.states[0].token, 999)
        self.assertEqual(controller.states[1].anchor, 5)
        self.assertEqual(controller.states[1].token, 888)

    def test_sequential_prefix_replay_uses_bounded_continuation_chunks(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        mapping = torch.arange(16).reshape(1, -1)
        calls = []

        class Native:
            target_mapping = SimpleNamespace(req_to_token=mapping)
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(req_to_token=mapping)
                )
            )
            bridge = None

            def append(
                self,
                tokens,
                hidden,
                reqs,
                slots,
                prefixes,
                lengths,
                *,
                continuation=False,
            ):
                calls.append(
                    {
                        "tokens": tokens.tolist(),
                        "hidden": hidden.flatten().tolist(),
                        "reqs": reqs.tolist(),
                        "slots": slots.tolist(),
                        "prefixes": prefixes,
                        "lengths": lengths,
                        "continuation": continuation,
                    }
                )
                return (tokens + 1000).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.ascend_sequential = True
        controller.native_replay_chunk_size = 4
        controller.final_buffer = torch.tensor([[100], [101]])
        controller.target_hidden_cache = (1000 + torch.arange(16)).reshape(-1, 1)
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        request = SimpleNamespace(
            extend_is_final=True, get_fill_ids=lambda: [*range(8), 100, 101]
        )
        batch = SimpleNamespace(
            extend_lens=[2],
            prefix_lens=[8],
            input_ids=torch.tensor([100, 101]),
            out_cache_loc=torch.tensor([8, 9]),
            req_pool_indices=torch.tensor([0]),
            reqs=[request],
        )

        controller.prefill(batch, torch.tensor([999]), torch.zeros(2, 1))

        self.assertEqual([call["prefixes"] for call in calls], [[0], [4], [8]])
        self.assertEqual([call["lengths"] for call in calls], [[4], [4], [2]])
        self.assertEqual(
            [call["continuation"] for call in calls], [False, True, True]
        )
        self.assertEqual(
            [token for call in calls for token in call["tokens"]],
            [1, 2, 3, 4, 5, 6, 7, 100, 101, 999],
        )
        self.assertEqual(
            [token for call in calls for token in call["hidden"]],
            [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 100, 101],
        )
        self.assertEqual(controller.states[0].hidden.item(), 1999)
        self.assertEqual(controller.states[0].anchor, 10)


class EagerCommitPackTests(unittest.TestCase):
    def test_ragged_acceptance_and_private_mapping(self):
        candidates = torch.arange(16).reshape(2, 8)
        bonus = torch.tensor([90, 91])
        hidden = torch.arange(64).reshape(2, 8, 4)
        locations = torch.tensor(
            [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27]]
        )
        reqs = torch.tensor([1, 0])
        packed = pack_commit(
            candidates, bonus, hidden, locations, reqs, [1, 3], [2, 5], 100
        )
        self.assertEqual(packed.tokens.tolist(), [90, 9, 10, 91])
        self.assertEqual(packed.cache_locations.tolist(), [10, 20, 21, 22])
        self.assertEqual(packed.native_locations.tolist(), [101, 21, 22, 100])
        self.assertEqual(packed.positions.tolist(), [3, 6, 7, 8])
        self.assertEqual(packed.last_rows.tolist(), [0, 3])
        self.assertEqual(packed.anchor_locations.tolist(), [10, 20])
        self.assertEqual(packed.pending_locations.tolist(), [101, 100])
        torch.testing.assert_close(
            packed.hidden, torch.cat((hidden[0, :1], hidden[1, :3]))
        )
        mapping = torch.full((2, 16), -1)
        scatter_commit_mapping(reqs, packed, mapping)
        self.assertEqual(mapping[1, 1].item(), 10)
        self.assertEqual(mapping[1, 2].item(), 101)
        self.assertEqual(mapping[0, 4].item(), 20)
        self.assertEqual(mapping[0, 5:8].tolist(), [21, 22, 100])


class EagerRunnerTests(unittest.TestCase):
    def test_worker_accepts_eager_runner(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
        from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2

        calls = []
        controller = SimpleNamespace(
            two_graphs=False,
            draft_slots=8,
            native=SimpleNamespace(
                init_cuda_graphs=lambda: calls.append("native")
            ),
            init_graphs=lambda: calls.append("selectors"),
        )
        worker = DMTPWorkerV2.__new__(DMTPWorkerV2)
        worker._mtp_first = controller
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=object(), attn_backend=SimpleNamespace()
        )
        worker._draft_block_spec_info = SimpleNamespace(
            draft_token_num=8,
            num_tokens_per_req=8,
            num_tokens_for_logprob_per_req=8,
        )
        graph_config = SimpleNamespace(decode=SimpleNamespace(bs=[]))
        with (
            patch(
                "sglang.srt.speculative.dmtp_worker.get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(cuda_graph_config=graph_config)
                ),
            ),
            patch(
                "sglang.srt.speculative.dmtp_worker.get_schedule",
                return_value=SimpleNamespace(max_running_requests=1),
            ),
            patch(
                "sglang.srt.speculative.dmtp_worker.scoped_config",
                return_value=nullcontext(),
            ),
            patch.object(DFlashWorkerV2, "init_cuda_graphs", return_value=None),
        ):
            worker.init_cuda_graphs()
        self.assertEqual(calls, ["native", "selectors"])

    def test_eager_runner_does_not_capture_selectors(self):
        from unittest.mock import patch

        from sglang.srt.speculative import dmtp_selector_graph
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        enabled = []

        class Selector:
            def __init__(self, controller, *, t1, enable_graph):
                enabled.append(enable_graph)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = SimpleNamespace(bridge=object())
        controller.two_graphs = False
        controller.worker = SimpleNamespace(
            draft_model_runner=SimpleNamespace(decode_cuda_graph_runner=object())
        )
        with patch.object(dmtp_selector_graph, "DMTPSelectorGraphs", Selector):
            controller.init_graphs()
        self.assertEqual(enabled, [False, False])


class NativeKVLayoutTests(unittest.TestCase):
    def test_page16_token_rows_and_hidden_cache_capacity(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController
        from sglang.srt.speculative.native_sglang_mtp import _kv_token_rows

        keys = torch.arange(65568).reshape(4098, 16, 1)
        values = keys + 100000
        pool = SimpleNamespace(
            start_layer=0,
            get_kv_buffer=lambda layer: (keys, values),
            get_key_buffer=lambda layer: keys,
        )
        flat_keys, flat_values = _kv_token_rows(pool, 16)
        self.assertEqual(flat_keys.shape, (65568, 1))
        self.assertEqual(flat_values.shape, (65568, 1))
        pending = torch.tensor([65553])
        anchors = torch.tensor([20])
        flat_keys.index_copy_(0, anchors, flat_keys[pending])
        self.assertEqual(keys.view(-1)[20].item(), 65553)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.final_buffer = torch.empty(4, 1)
        controller.native = SimpleNamespace(
            worker=SimpleNamespace(
                model_runner=SimpleNamespace(token_to_kv_pool=pool)
            )
        )
        controller.worker = SimpleNamespace(
            server_args=SimpleNamespace(page_size=16)
        )
        controller.alloc_hidden_cache()
        self.assertEqual(controller.target_hidden_cache.shape, (65568, 1))

    def test_fia_token_rows_do_not_multiply_hidden_cache_capacity(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        keys = torch.empty(64, 1, 1, 1)
        pool = SimpleNamespace(
            start_layer=0,
            get_kv_buffer=lambda layer: (keys, torch.empty_like(keys)),
        )
        controller = MTPFirstController.__new__(MTPFirstController)
        controller.final_buffer = torch.empty(4, 1)
        controller.native = SimpleNamespace(
            worker=SimpleNamespace(
                model_runner=SimpleNamespace(token_to_kv_pool=pool)
            )
        )
        controller.worker = SimpleNamespace(
            server_args=SimpleNamespace(page_size=16)
        )
        controller.alloc_hidden_cache()
        self.assertEqual(controller.target_hidden_cache.shape, (64, 1))

    def test_token_aligned_prefix_chunks_commit_pending_anchor(self):
        from sglang.srt.speculative.native_sglang_mtp import NativeSGLangMTP

        keys = torch.arange(64).reshape(-1, 1)
        values = keys + 1000
        pool = SimpleNamespace(
            start_layer=0, get_kv_buffer=lambda layer: (keys, values)
        )
        target_mapping = torch.arange(32).reshape(1, -1)
        own_mapping = torch.full((1, 32), -1)
        native = NativeSGLangMTP.__new__(NativeSGLangMTP)
        native.worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                req_to_token_pool=SimpleNamespace(req_to_token=own_mapping),
                token_to_kv_pool=pool,
            )
        )
        native.owner = SimpleNamespace(server_args=SimpleNamespace(page_size=1))
        native.target_mapping = SimpleNamespace(req_to_token=target_mapping)
        native.pending_base = 32
        native.pending_positions = {}
        requests = torch.tensor([0])
        locations = []
        for prefix, width in ((0, 4), (4, 4), (8, 2)):
            old_locations = target_mapping[0, prefix : prefix + width]
            locations.append(
                native._token_aligned_locations(
                    requests,
                    old_locations,
                    [prefix],
                    [width],
                    continuation=prefix > 0,
                )
            )

        self.assertEqual(
            [location.tolist() for location in locations],
            [[1, 2, 3, 32], [5, 6, 7, 32], [9, 32]],
        )
        self.assertEqual(own_mapping[0, :10].tolist(), [*range(1, 10), 32])
        self.assertEqual(native.pending_positions, {0: 10})
        self.assertEqual(keys[[4, 8], 0].tolist(), [32, 32])
        self.assertEqual(values[[4, 8], 0].tolist(), [1032, 1032])

    def test_gathered_write_preserves_physical_window_locations(self):
        values = torch.zeros(16, 1, 1)
        writes = []
        pool = SimpleNamespace(
            get_key_buffer=lambda _: torch.zeros_like(values),
            get_value_buffer=lambda _: values,
            set_kv_buffer=lambda *args: writes.append(args),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[3]])),
            forward_metadata=SimpleNamespace(
                swa_out_cache_loc=torch.tensor([3])
            ),
            runner_ids=SimpleNamespace(window_storage="window"),
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=1,
            v_head_dim=1,
            scaling=1.0,
        )
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([0]),
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[1],
            out_cache_loc=torch.tensor([3]),
            out_cache_loc_is_physical=True,
        )
        attention = AscendDMTPAttention(backend, draft_block=False)
        attention(
            torch.zeros(1, 2),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            layer,
            batch,
        )
        _, write, _, _ = writes[0]
        self.assertTrue(write.physical)
        self.assertEqual(write.loc.tolist(), [3])
        self.assertEqual(write.window_locs["window"].tolist(), [3])


class PrivateStateBudgetTests(unittest.TestCase):
    @staticmethod
    def make_kvc():
        return SimpleNamespace(
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_dflash_family=lambda: True),
            model_config=SimpleNamespace(hidden_size=5120),
            model_dtype=torch.bfloat16,
        )

    def test_private_cell_charges_native_kv_and_hidden_only_for_dmtp_target(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.pool_configurator import (
            _dmtp_private_cell_size,
        )

        kvc = self.make_kvc()
        with patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "1"}):
            self.assertEqual(_dmtp_private_cell_size(kvc, 2048), 12288)
            kvc.is_draft_worker = True
            self.assertEqual(_dmtp_private_cell_size(kvc, 2048), 0)
            kvc.is_draft_worker = False
            kvc.spec_algorithm.is_dflash_family = lambda: False
            self.assertEqual(_dmtp_private_cell_size(kvc, 2048), 0)
        with patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "0"}):
            self.assertEqual(_dmtp_private_cell_size(self.make_kvc(), 2048), 0)

    def test_default_configurator_prices_one_native_attention_layer(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.pool_configurator import (
            DefaultPoolConfigurator,
        )

        configurator = DefaultPoolConfigurator.__new__(DefaultPoolConfigurator)
        kvc = self.make_kvc()
        with (
            patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "1"}),
            patch.object(
                configurator, "_compute_cell_size", return_value=2048
            ) as compute,
        ):
            self.assertEqual(configurator._dmtp_private_cell_size(kvc), 12288)
        compute.assert_called_once_with(kvc, 1)

    def test_hybrid_configurator_includes_private_state_in_total_cell(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.pool_configurator import (
            HybridSWAPoolConfigurator,
            _dmtp_private_cell_size,
        )

        configurator = HybridSWAPoolConfigurator.__new__(HybridSWAPoolConfigurator)
        configurator._full_layers_num = 1
        configurator._swa_layers_num = 0
        configurator._draft_full_layers_num = 0
        configurator._draft_swa_layers_num = 0
        configurator._draft_swa_full_layers_num = 0
        configurator._full_per_token = 2048
        configurator._full_dequant_per_token = 0
        configurator._swa_per_token = 0
        configurator._swa_dequant_per_token = 0
        configurator._draft_cell_size = 0
        configurator._draft_swa_cell_size = 0
        configurator._fused_full_entry = None
        configurator._fused_swa_entry = None
        configurator._swa_full_tokens_ratio = 0.8
        with patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "1"}):
            configurator._dmtp_private_cell_size = _dmtp_private_cell_size(
                self.make_kvc(), configurator._full_per_token
            )
        configurator._recompute_cell_size()
        self.assertEqual(configurator._cell_size, 14336)

    def test_request_cap_path_subtracts_private_state_from_full_capacity(self):
        from sglang.srt.model_executor.pool_configurator import (
            SWARequestCapPoolConfigurator,
        )

        configurator = SWARequestCapPoolConfigurator.__new__(
            SWARequestCapPoolConfigurator
        )
        configurator._swa_cap = 16
        configurator._swa_cell_bytes = lambda: 100
        configurator._enable_unified_memory = False
        configurator._full_cell_bytes = lambda: 2048
        configurator._swa_per_token = 0
        configurator._draft_swa_full_layers_num = 0
        configurator._draft_cell_size = 0
        configurator._dmtp_private_cell_size = 12288
        configurator._make_pool_config = lambda full, swa: (full, swa)
        available_bytes = 256 * 14336 + 16 * 100
        self.assertEqual(
            configurator.calculate_pool_sizes(available_bytes, page_size=16),
            (256, 16),
        )


class RequestAdmissionTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        patcher = patch(
            "sglang.srt.speculative.dflash_utils.get_schedule",
            return_value=SimpleNamespace(launches_before_result=False),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def make_request():
        return SimpleNamespace(
            return_hidden_states=False,
            return_logprob=False,
            grammar=None,
            custom_logit_processor=None,
            sampling_params=SimpleNamespace(
                top_k=1,
                min_p=0.0,
                logit_bias=None,
                json_schema=None,
                regex=None,
                ebnf=None,
                structural_tag=None,
                min_new_tokens=0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                repetition_penalty=1.0,
            ),
        )

    def test_non_greedy_is_rejected_before_worker_and_greedy_is_allowed(self):
        from unittest.mock import patch

        from sglang.srt.speculative.dflash_utils import validate_dflash_request

        request = self.make_request()
        request.sampling_params.top_k = 1 << 30
        spec = SimpleNamespace(speculative_draft_attention_backend="ascend")
        with (
            patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "1"}),
            patch("sglang.srt.speculative.dflash_utils.get_spec", return_value=spec),
        ):
            error = validate_dflash_request(request, bound_runtime=False)
            self.assertIn("top_k=1", error)
            request.sampling_params.top_k = 1
            self.assertIsNone(validate_dflash_request(request, bound_runtime=False))
            with patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "0"}):
                request.sampling_params.top_k = 1 << 30
                self.assertIsNone(
                    validate_dflash_request(request, bound_runtime=False)
                )
            spec.speculative_draft_attention_backend = "fa3"
            self.assertIsNone(validate_dflash_request(request, bound_runtime=False))

    def test_dmtp_rejects_unsupported_sampling_options_before_worker(self):
        from unittest.mock import patch

        from sglang.srt.speculative.dflash_utils import validate_dflash_request

        cases = (
            ("logprobs", "return_logprob", True),
            ("grammar", "grammar", object()),
            ("grammar", "json_schema", "{}"),
            ("grammar", "regex", ".*"),
            ("grammar", "ebnf", "root ::= 'x'"),
            ("grammar", "structural_tag", "{}"),
            ("logit_bias", "logit_bias", {"1": 1.0}),
            ("min_p", "min_p", 0.1),
            ("custom_logit_processor", "custom_logit_processor", "processor"),
            ("min_new_tokens", "min_new_tokens", 1),
            ("frequency_penalty", "frequency_penalty", 0.1),
            ("presence_penalty", "presence_penalty", 0.1),
            ("repetition_penalty", "repetition_penalty", 1.1),
        )
        spec = SimpleNamespace(speculative_draft_attention_backend="ascend")
        with (
            patch.dict("os.environ", {"SGLANG_DMTP_T1_RESIDUAL": "1"}),
            patch("sglang.srt.speculative.dflash_utils.get_spec", return_value=spec),
        ):
            for expected, field, value in cases:
                with self.subTest(field=field):
                    request = self.make_request()
                    target = (
                        request
                        if field
                        in ("return_logprob", "grammar", "custom_logit_processor")
                        else request.sampling_params
                    )
                    setattr(target, field, value)
                    error = validate_dflash_request(request, bound_runtime=False)
                    self.assertIn(expected, error)
            self.assertIsNone(
                validate_dflash_request(self.make_request(), bound_runtime=False)
            )

    def test_rejected_request_is_retired_without_entering_scheduler_queue(self):
        from http import HTTPStatus
        from unittest.mock import Mock, patch

        from sglang.srt.managers.scheduler import Scheduler

        scheduler = SimpleNamespace(
            request_retirer=Mock(),
            _add_request_to_queue=Mock(),
            _flush_linker_ingress_batch=Mock(),
        )
        request = SimpleNamespace(rid="non-greedy")
        with patch("sglang.srt.managers.scheduler.prepare_abort") as prepare:
            Scheduler._reject_bad_request(scheduler, request, "greedy only")
        scheduler._flush_linker_ingress_batch.assert_called_once_with()
        prepare.assert_called_once_with(
            request, "greedy only", status_code=HTTPStatus.BAD_REQUEST
        )
        scheduler.request_retirer.retire_unadmitted.assert_called_once_with(request)
        scheduler._add_request_to_queue.assert_not_called()


class PageRecipeTests(unittest.TestCase):
    def test_ascend_uses_page16_and_fa3_keeps_page1(self):
        from unittest.mock import patch

        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import scoped_config, validate_recipe

        fields = dict(
            page_size=16,
            quantization=None,
            speculative_num_draft_tokens=8,
            speculative_draft_attention_backend="ascend",
            max_running_requests=1,
            enable_lora=False,
            enable_two_batch_overlap=False,
            enable_unified_memory=False,
            speculative_dflash_draft_kv_ring=False,
            disable_overlap_schedule=True,
            enable_hierarchical_cache=False,
            enable_strict_thinking=False,
        )
        with patch(
            "sglang.srt.speculative.dmtp_runtime.cuda_graph_fully_disabled",
            return_value=True,
        ):
            with get_context().override_server_args(**fields):
                validate_recipe()
                with scoped_config(enable_strict_thinking=True):
                    with self.assertRaisesRegex(ValueError, "strict_thinking"):
                        validate_recipe()
                with scoped_config(enable_hierarchical_cache=True):
                    with self.assertRaisesRegex(ValueError, "HiCache"):
                        validate_recipe()
                with scoped_config(page_size=1):
                    with self.assertRaises(ValueError):
                        validate_recipe()
                with scoped_config(
                    speculative_draft_attention_backend="fa3", page_size=1
                ):
                    validate_recipe()
                with scoped_config(
                    speculative_draft_attention_backend="fa3", page_size=16
                ):
                    with self.assertRaises(ValueError):
                        validate_recipe()

    def test_ascend_rejects_graphs_overlap_and_graph_flags(self):
        from unittest.mock import patch

        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import validate_recipe

        fields = dict(
            page_size=16,
            quantization=None,
            speculative_num_draft_tokens=8,
            speculative_draft_attention_backend="ascend",
            max_running_requests=1,
            enable_lora=False,
            enable_two_batch_overlap=False,
            enable_unified_memory=False,
            speculative_dflash_draft_kv_ring=False,
            disable_overlap_schedule=True,
            enable_hierarchical_cache=False,
        )
        with get_context().override_server_args(**fields):
            with patch(
                "sglang.srt.speculative.dmtp_runtime.cuda_graph_fully_disabled",
                return_value=False,
            ):
                with self.assertRaisesRegex(ValueError, "graphs"):
                    validate_recipe()
            with (
                patch(
                    "sglang.srt.speculative.dmtp_runtime.cuda_graph_fully_disabled",
                    return_value=True,
                ),
                patch.dict("os.environ", {"SGLANG_MTP_PREFIX_MTP_GRAPH": "1"}),
            ):
                with self.assertRaisesRegex(ValueError, "eager"):
                    validate_recipe()


class SequentialRecipeTests(unittest.TestCase):
    def test_sequential_verify_is_scoped_to_ascend_b1_b2(self):
        from unittest.mock import patch

        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import scoped_config, validate_recipe

        fields = dict(
            page_size=16,
            quantization=None,
            speculative_num_draft_tokens=8,
            speculative_draft_attention_backend="ascend",
            max_running_requests=2,
            enable_lora=False,
            enable_two_batch_overlap=False,
            enable_unified_memory=False,
            speculative_dflash_draft_kv_ring=False,
            disable_overlap_schedule=True,
            enable_hierarchical_cache=False,
            enable_strict_thinking=False,
        )
        with (
            patch(
                "sglang.srt.speculative.dmtp_runtime.cuda_graph_fully_disabled",
                return_value=True,
            ),
            patch.dict("os.environ", {"SGLANG_DFLASH_SEQUENTIAL_VERIFY": "1"}),
            get_context().override_server_args(**fields),
        ):
            validate_recipe()
            with scoped_config(max_running_requests=3):
                with self.assertRaisesRegex(ValueError, "1..2"):
                    validate_recipe()
            with scoped_config(
                speculative_draft_attention_backend="fa3", page_size=1
            ):
                with self.assertRaisesRegex(ValueError, "Ascend"):
                    validate_recipe()


class TritonVerifyDispatchTests(unittest.TestCase):
    def test_npu_target_verify_uses_generic_multistep_kernel(self):
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        expected = object()
        ssm_states = object()
        with (
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton.is_npu",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton."
                "fused_sigmoid_gating_delta_rule_update_generic",
                return_value=expected,
            ) as generic,
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton."
                "fused_sigmoid_gating_delta_rule_update"
            ) as decode,
        ):
            actual = TritonGDNKernel().target_verify(
                A_log=object(),
                dt_bias=object(),
                q=object(),
                k=object(),
                v=object(),
                a=object(),
                b=object(),
                ssm_states=ssm_states,
                cache_indices=object(),
                query_start_loc=object(),
                intermediate_states_buffer=object(),
                intermediate_state_indices=object(),
                cache_steps=8,
                retrieve_parent_token=None,
            )
        self.assertIs(actual, expected)
        decode.assert_not_called()
        self.assertIs(generic.call_args.kwargs["initial_state_source"], ssm_states)
        self.assertTrue(generic.call_args.kwargs["disable_state_update"])
        self.assertEqual(generic.call_args.kwargs["cache_steps"], 8)

    def test_non_npu_target_verify_keeps_existing_kernel(self):
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        expected = object()
        with (
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton.is_npu",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton."
                "fused_sigmoid_gating_delta_rule_update_generic"
            ) as generic,
            patch(
                "sglang.srt.layers.attention.linear.kernels.gdn_triton."
                "fused_sigmoid_gating_delta_rule_update",
                return_value=expected,
            ) as existing,
        ):
            actual = TritonGDNKernel().target_verify(
                A_log=object(),
                dt_bias=object(),
                q=object(),
                k=object(),
                v=object(),
                a=object(),
                b=object(),
                ssm_states=object(),
                cache_indices=object(),
                query_start_loc=object(),
                intermediate_states_buffer=object(),
                intermediate_state_indices=object(),
                cache_steps=8,
                retrieve_parent_token=None,
            )
        self.assertIs(actual, expected)
        generic.assert_not_called()
        existing.assert_called_once()


class SequentialVerifyTests(unittest.TestCase):
    def test_commit_uses_normalized_hidden_not_aux_features(self):
        from sglang.srt.speculative.native_mtp_bridge import NativeMTPBridge

        captured = {}
        normalized = torch.arange(100, 116).reshape(16, 1)

        def target_hidden(count):
            captured["count"] = count
            return normalized[:count]

        def fallback(candidates, bonus, hidden, locations, counts):
            captured["hidden"] = hidden
            captured["locations"] = locations
            return torch.tensor([[900], [901]])

        bridge = NativeMTPBridge.__new__(NativeMTPBridge)
        bridge.controller = SimpleNamespace(
            two_graphs=False,
            req_indices=torch.tensor([2, 4]),
            graph_used={},
            target_hidden=target_hidden,
            final_hidden=object(),
        )
        bridge.owner = SimpleNamespace(
            _draft_seq_lens_cpu_buf=torch.tensor([11, 21])
        )
        bridge.prefix = torch.tensor([10, 20])
        bridge.can_graph = lambda bs, hint: False
        bridge._fallback = fallback
        bridge.seed = lambda *args: None
        aux_features = torch.arange(160).reshape(2, 8, 10)
        locations = torch.arange(16).reshape(2, 8)

        bridge.commit(
            torch.arange(16).reshape(2, 8),
            torch.tensor([0, 2]),
            torch.tensor([100, 101]),
            aux_features,
            torch.tensor([11, 23]),
            locations,
        )

        self.assertEqual(captured["count"], 16)
        torch.testing.assert_close(captured["hidden"], normalized.view(2, 8, 1))
        self.assertIs(captured["locations"], locations)

    def test_sequential_verify_preserves_normalized_dmtp_hidden(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        cache = SimpleNamespace(
            temporal=torch.zeros(1, 1, 2, 2),
            intermediate_ssm=torch.zeros(1, 1, 8, 2, 2),
            conv=[torch.arange(30, dtype=torch.float32).reshape(1, 1, 10, 3)],
        )
        backend = SimpleNamespace(
            init_forward_metadata=lambda forward_batch: None,
            forward_state_slots=lambda count, track: SimpleNamespace(
                working=torch.tensor([0])
            ),
            linear_attn_backend=SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                )
            ),
        )
        calls = []
        controller = MTPFirstController.__new__(MTPFirstController)
        controller.final_buffer = torch.full((16, 1), -1.0)

        def forward(batch, forward_batch, is_verify):
            calls.append(forward_batch)
            slot = len(calls) - 1
            cache.temporal.add_(1)
            cache.conv[0][:, :, :2] = cache.conv[0][:, :, 1:3].clone()
            cache.conv[0][:, :, 2] = slot + 1
            controller._capture_final(None, None, torch.tensor([[float(slot)]]))
            self.assertEqual(controller.target_hidden(1).item(), slot)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.tensor([[float(slot)]]),
                    hidden_states=torch.tensor([[float(slot + 10)]]),
                ),
                next_token_ids=torch.tensor([slot]),
                can_run_cuda_graph=False,
            )

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker.block_size = 8
        worker._dmtp_controller = controller
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend),
            forward_batch_generation=forward,
        )
        verify_batch = SimpleNamespace(
            input_ids=torch.arange(100, 108),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([50]),
            out_cache_loc=torch.arange(1000, 1008),
            positions=torch.arange(50, 58),
            mrope_positions=torch.arange(24).reshape(3, 8),
            seq_lens_cpu=torch.tensor([58]),
            spec_info=object(),
            global_num_token_non_padded_cpu=8,
            original_global_num_tokens_cpu=8,
        )
        worker._forward_sequential_verify(
            verify_batch, SimpleNamespace(mamba_track_indices=None)
        )
        expected = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1)
        torch.testing.assert_close(
            controller.final_buffer.view(2, 8, 1)[:1], expected
        )
        torch.testing.assert_close(controller.target_hidden(8).view(1, 8, 1), expected)

    def test_b1_slots_decode_with_correct_metadata_and_ssm_snapshots(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        cache = SimpleNamespace(
            temporal=torch.zeros(1, 1, 2, 2),
            intermediate_ssm=torch.zeros(1, 1, 8, 2, 2),
            conv=[torch.arange(30, dtype=torch.float32).reshape(1, 1, 10, 3)],
        )
        backend = SimpleNamespace(
            init_forward_metadata=lambda forward_batch: None,
            forward_state_slots=lambda count, track: SimpleNamespace(
                working=torch.tensor([0])
            ),
            linear_attn_backend=SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                )
            ),
        )
        calls = []

        def forward(batch, forward_batch, is_verify):
            calls.append(forward_batch)
            slot = len(calls) - 1
            cache.temporal.add_(1)
            cache.conv[0][:, :, :2] = cache.conv[0][:, :, 1:3].clone()
            cache.conv[0][:, :, 2] = slot + 1
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.tensor([[float(slot)]]),
                    hidden_states=torch.tensor([[float(slot + 10)]]),
                ),
                next_token_ids=torch.tensor([slot]),
                can_run_cuda_graph=False,
            )

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker.block_size = 8
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend),
            forward_batch_generation=forward,
        )
        verify_batch = SimpleNamespace(
            input_ids=torch.arange(100, 108),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([50]),
            out_cache_loc=torch.arange(1000, 1008),
            positions=torch.arange(50, 58),
            mrope_positions=torch.arange(24).reshape(3, 8),
            seq_lens_cpu=torch.tensor([58]),
            spec_info=object(),
            global_num_token_non_padded_cpu=8,
            original_global_num_tokens_cpu=8,
        )
        target_out, (_, _, initial_ssm) = worker._forward_sequential_verify(
            verify_batch, SimpleNamespace(mamba_track_indices=None)
        )
        self.assertEqual(target_out.logits_output.next_token_logits.shape, (8, 1))
        self.assertEqual(target_out.logits_output.hidden_states.shape, (8, 1))
        self.assertEqual(target_out.next_token_ids.tolist(), list(range(8)))
        self.assertEqual(initial_ssm.sum().item(), 0)
        for slot, call in enumerate(calls):
            self.assertEqual(call.input_ids.item(), 100 + slot)
            self.assertEqual(call.seq_lens.item(), 51 + slot)
            self.assertEqual(call.seq_lens_cpu.item(), 51 + slot)
            self.assertEqual(call.out_cache_loc.item(), 1000 + slot)
            self.assertEqual(call.positions.item(), 50 + slot)
            self.assertEqual(call.mrope_positions.shape, (3, 1))
            self.assertEqual(call.mrope_positions[0, 0].item(), slot)
            self.assertIsNone(call.spec_info)
            self.assertEqual(call.global_num_token_non_padded_cpu, 1)
            self.assertIsNone(call.original_global_num_tokens_cpu)
            self.assertEqual(
                cache.intermediate_ssm[0, 0, slot, 0, 0].item(), slot + 1
            )
            self.assertEqual(cache.conv[0][0, 0, 2 + slot, 0].item(), slot + 1)
        self.assertEqual(
            cache.conv[0][0, 0, :, 0].tolist(), [24, 27, 1, 2, 3, 4, 5, 6, 7, 8]
        )

    def test_b2_slots_decode_with_request_major_metadata_and_state_snapshots(self):
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        cache = SimpleNamespace(
            temporal=torch.zeros(1, 2, 2, 2),
            intermediate_ssm=torch.zeros(1, 2, 8, 2, 2),
            conv=[torch.arange(60, dtype=torch.float32).reshape(1, 2, 10, 3)],
        )
        backend = SimpleNamespace(
            init_forward_metadata=lambda forward_batch: None,
            forward_state_slots=lambda count, track: SimpleNamespace(
                working=torch.tensor([0, 1])
            ),
            linear_attn_backend=SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                )
            ),
        )
        calls = []
        controller = MTPFirstController.__new__(MTPFirstController)
        controller.final_buffer = torch.full((16, 1), -1.0)

        def forward(batch, forward_batch, is_verify):
            calls.append(forward_batch)
            slot = len(calls) - 1
            cache.temporal.add_(1)
            cache.conv[0][:, :, :2] = cache.conv[0][:, :, 1:3].clone()
            cache.conv[0][0, :, 2] = torch.tensor(
                [slot + 1, slot + 11], dtype=torch.float32
            ).unsqueeze(1)
            KVWriteLoc.for_batch(forward_batch)
            normalized = torch.tensor([[float(slot)], [float(slot + 10)]])
            controller._capture_final(None, None, normalized)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.tensor(
                        [[float(slot)], [float(slot + 10)]]
                    ),
                    hidden_states=torch.tensor(
                        [[float(slot + 10)], [float(slot + 20)]]
                    ),
                ),
                next_token_ids=torch.tensor([slot, slot + 10]),
                can_run_cuda_graph=False,
            )

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker.block_size = 8
        worker._dmtp_controller = controller
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend),
            forward_batch_generation=forward,
        )
        verify_batch = SimpleNamespace(
            input_ids=torch.arange(100, 116),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([50, 70]),
            out_cache_loc=torch.arange(1000, 1016),
            out_cache_loc_is_physical=True,
            positions=torch.cat((torch.arange(50, 58), torch.arange(70, 78))),
            mrope_positions=torch.arange(48).reshape(3, 16),
            seq_lens_cpu=torch.tensor([58, 78]),
            spec_info=object(),
            global_num_token_non_padded_cpu=16,
            original_global_num_tokens_cpu=16,
        )
        target_out, (_, _, initial_ssm) = worker._forward_sequential_verify(
            verify_batch, SimpleNamespace(mamba_track_indices=None)
        )
        self.assertEqual(target_out.logits_output.next_token_logits.shape, (16, 1))
        self.assertEqual(target_out.logits_output.hidden_states.shape, (16, 1))
        self.assertEqual(
            target_out.logits_output.next_token_logits[:, 0].tolist(),
            [float(value) for value in (*range(8), *range(10, 18))],
        )
        self.assertEqual(
            target_out.next_token_ids.tolist(),
            [*range(8), *range(10, 18)],
        )
        self.assertEqual(initial_ssm.sum().item(), 0)
        for slot, call in enumerate(calls):
            self.assertEqual(call.batch_size, 2)
            self.assertEqual(call.input_ids.tolist(), [100 + slot, 108 + slot])
            self.assertTrue(call.input_ids.is_contiguous())
            self.assertEqual(call.seq_lens.tolist(), [51 + slot, 71 + slot])
            self.assertEqual(call.seq_lens_cpu.tolist(), [51 + slot, 71 + slot])
            self.assertEqual(
                call.out_cache_loc.tolist(), [1000 + slot, 1008 + slot]
            )
            self.assertTrue(call.out_cache_loc.is_contiguous())
            self.assertEqual(call.positions.tolist(), [50 + slot, 70 + slot])
            self.assertTrue(call.positions.is_contiguous())
            self.assertEqual(call.mrope_positions.shape, (3, 2))
            self.assertEqual(call.mrope_positions[0].tolist(), [slot, slot + 8])
            self.assertTrue(call.mrope_positions.is_contiguous())
            self.assertIsNone(call.spec_info)
            self.assertEqual(call.global_num_token_non_padded_cpu, 2)
            self.assertIsNone(call.original_global_num_tokens_cpu)
            for request in range(2):
                self.assertEqual(
                    cache.intermediate_ssm[0, request, slot, 0, 0].item(),
                    slot + 1,
                )
                self.assertEqual(
                    cache.conv[0][0, request, 2 + slot, 0].item(),
                    slot + 1 + request * 10,
                )
        expected = torch.tensor(
            [[*range(8)], [*range(10, 18)]], dtype=torch.float32
        ).unsqueeze(-1)
        torch.testing.assert_close(controller.target_hidden(16).view(2, 8, 1), expected)
        self.assertEqual(
            cache.conv[0][0, :, :, 0].tolist(),
            [
                [24, 27, 1, 2, 3, 4, 5, 6, 7, 8],
                [54, 57, 11, 12, 13, 14, 15, 16, 17, 18],
            ],
        )

    def test_b2_to_b1_refreshes_slots_before_taking_state_snapshots(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        cache = SimpleNamespace(
            temporal=torch.tensor([10.0, 20.0, 40.0]).reshape(1, 3, 1, 1),
            intermediate_ssm=torch.zeros(1, 1, 8, 1, 1),
            conv=[torch.arange(30, dtype=torch.float32).reshape(1, 3, 10, 1)],
        )
        backend = SimpleNamespace(current_working=torch.tensor([0, 1]))
        backend.linear_attn_backend = SimpleNamespace(
            state_pool=SimpleNamespace(
                get_speculative_mamba2_params_all_layers=lambda: cache
            )
        )

        def init_forward_metadata(forward_batch):
            self.assertEqual(forward_batch.req_pool_indices.tolist(), [4])
            backend.current_working = torch.tensor([2])

        backend.init_forward_metadata = init_forward_metadata
        backend.forward_state_slots = lambda count, track: SimpleNamespace(
            working=backend.current_working
        )
        calls = []

        def forward(batch, forward_batch, is_verify):
            backend.init_forward_metadata(forward_batch)
            calls.append(forward_batch)
            slot = len(calls) - 1
            working = backend.current_working
            cache.temporal[:, working] += 1
            cache.conv[0][:, working, :2] = cache.conv[0][
                :, working, 1:3
            ].clone()
            cache.conv[0][:, working, 2] = slot + 1
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.tensor([[float(slot)]]),
                    hidden_states=torch.tensor([[float(slot + 10)]]),
                ),
                next_token_ids=torch.tensor([slot]),
                can_run_cuda_graph=False,
            )

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker.block_size = 8
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend),
            forward_batch_generation=forward,
        )
        verify_batch = SimpleNamespace(
            input_ids=torch.arange(100, 108),
            req_pool_indices=torch.tensor([4]),
            seq_lens=torch.tensor([50]),
            out_cache_loc=torch.arange(1000, 1008),
            positions=torch.arange(50, 58),
            mrope_positions=torch.arange(24).reshape(3, 8),
            seq_lens_cpu=torch.tensor([58]),
            spec_info=object(),
            global_num_token_non_padded_cpu=8,
            original_global_num_tokens_cpu=8,
        )
        _, (_, _, initial_ssm) = worker._forward_sequential_verify(
            verify_batch, SimpleNamespace(mamba_track_indices=None)
        )
        self.assertEqual(initial_ssm.item(), 40.0)
        self.assertEqual(
            cache.intermediate_ssm[0, 0, :, 0, 0].tolist(),
            [float(value) for value in range(41, 49)],
        )
        self.assertEqual(
            cache.conv[0][0, 2, :, 0].tolist(),
            [28, 29, 1, 2, 3, 4, 5, 6, 7, 8],
        )


if __name__ == "__main__":
    unittest.main()
