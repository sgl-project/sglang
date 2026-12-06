"""Unit tests for DeepseekV4AscendAttnBackend graph capture and replay metadata."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    DeepseekV4AscendAttnBackend,
)


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


def _backend(**attrs):
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.device = torch.device("cpu")
    backend.page_size = 4
    backend.speculative_num_draft_tokens = 2
    backend.speculative_step_id = 0
    backend.is_hybrid_swa = False
    backend.is_draft_worker = False
    backend._dsv4_has_c4 = True
    backend._dsv4_has_c128 = False
    backend._dsv4_has_low_ratio = False
    backend._dsv4_index_topk = 2
    backend._dsv4_kv_head_num = 1
    backend._dsv4_sliding_window_size = 8
    backend._is_dspark_draft_worker = False
    backend._is_eagle_algorithm = False
    backend._dsv4_compress_ratios = (4, 128)
    backend._dsv4_unique_compress_ratios = (4, 128)
    backend._dsv4_state_pools_by_ratio = {}
    backend.graph_metadata = {}
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _mode(*, target_verify=False, decode=True, idle=False):
    return type(
        "_Mode",
        (),
        {
            "is_target_verify": lambda self: target_verify,
            "is_decode": lambda self: decode,
            "is_decode_or_idle": lambda self: decode,
            "is_idle": lambda self: idle,
            "is_extend": lambda self: False,
            "is_draft_extend_v2": lambda self: False,
        },
    )()


class TestRefreshGraphSeqMetadata(CustomTestCase):
    def _fm(self, live_mask=None):
        return SimpleNamespace(
            actual_seq_lengths_q_pa=_i32([0, 1, 2]),
            seq_lens_cpu_int=None,
            dsv41_live_mask_buf=live_mask,
            actual_seq_lengths_kv=_i32([0, 0]),
        )

    def test_decode_writes_seq_lens_and_live_mask(self):
        backend = _backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        live_mask = torch.zeros(2, dtype=torch.bool)
        fm = self._fm(live_mask)
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=None,
            live_seq_lens=_i32([3, 0]),
            graph_mode=_mode(),
            final_seq_lens_cpu=torch.tensor([4, 1]),
            live_seq_lens_cpu=torch.tensor([3, 0]),
            bs=2,
            tokens_per_bs=1,
        )

        backend._refresh_graph_seq_metadata(ctx)

        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [4, 1])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [3, 1])
        self.assertEqual(live_mask.tolist(), [True, False])

    def test_verify_uses_final_lengths_and_ragged_indptr(self):
        backend = _backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        live_mask = torch.zeros(2, dtype=torch.bool)
        fm = self._fm(live_mask)
        ctx = SimpleNamespace(
            fm=fm,
            ragged_layout=SimpleNamespace(qo_indptr_device=_i32([0, 2, 4])),
            live_seq_lens=_i32([3, 0]),
            graph_mode=_mode(target_verify=True),
            final_seq_lens_cpu=torch.tensor([5, 2]),
            live_seq_lens_cpu=torch.tensor([3, 0]),
            bs=2,
            tokens_per_bs=1,
            device=torch.device("cpu"),
        )

        backend._refresh_graph_seq_metadata(ctx)

        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 2, 4])
        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [5, 0])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [5, 1])
        self.assertEqual(live_mask.tolist(), [True, True])


class TestRefreshCompressPageTables(CustomTestCase):
    def test_copies_computed_tables_into_the_graph(self):
        backend = _backend()
        backend.token_to_kv_pool = "pool"
        backend.req_to_token = "req_to_token"
        backend.req_to_token_pool = "req_to_token_pool"
        backend._compute_compress_locs = MagicMock(
            return_value={"c4_page_table": "t4", "c128_page_table": "t128"}
        )
        backend._copy_page_table_into_graph = MagicMock()
        ctx = SimpleNamespace(
            has_compress=True,
            forward_batch=SimpleNamespace(
                req_pool_indices=_i32([0]), out_cache_loc=_i32([1])
            ),
            bs=1,
            compress_seq_lens=_i32([4]),
            compress_seq_lens_max=8,
            device=torch.device("cpu"),
        )

        backend._refresh_v4_compress_page_tables(ctx)

        keys = [
            call.args[0] for call in backend._copy_page_table_into_graph.call_args_list
        ]
        self.assertEqual(keys, ["c4_page_table", "c128_page_table"])
        self.assertTrue(backend._compute_compress_locs.call_args.kwargs["is_graph"])

    def test_skips_when_there_is_no_compression(self):
        backend = _backend()
        backend._compute_compress_locs = MagicMock()
        backend._copy_page_table_into_graph = MagicMock()

        backend._refresh_v4_compress_page_tables(SimpleNamespace(has_compress=False))

        backend._compute_compress_locs.assert_not_called()


class TestRefreshDecodeCompress1d(CustomTestCase):
    def test_writes_slots_and_compression_paddings(self):
        backend = _backend()
        backend._copy_1d_with_zero_tail = MagicMock()
        backend._stable_compact_1d = MagicMock()
        fm = SimpleNamespace(
            c4_loc=torch.zeros(2, dtype=torch.int32),
            c128_loc=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c4=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c128=torch.zeros(2, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            forward_batch=SimpleNamespace(
                out_cache_loc_dsv4=SimpleNamespace(
                    out_c4_loc="c4-loc", out_c128_loc="c128-loc"
                )
            ),
            live_seq_lens=_i32([4, 5]),
        )

        backend._refresh_v4_decode_compress_1d(
            ctx,
            torch.tensor([True, True]),
            torch.tensor([3, 4], dtype=torch.int32),
        )

        copied = [
            call.args[1] for call in backend._copy_1d_with_zero_tail.call_args_list
        ]
        self.assertEqual(copied, ["c4-loc", "c128-loc"])
        c4_call = backend._stable_compact_1d.call_args_list[0]
        self.assertIs(c4_call.args[0], fm.positions_cmp_padding_c4)
        self.assertEqual(c4_call.args[1].tolist(), [0, 1])
        self.assertEqual(c4_call.args[2].tolist(), [True, False])


class TestRefreshVerifyCompress1d(CustomTestCase):
    def test_mirrorless_path_fills_device_paddings(self):
        backend = _backend()
        backend._fill_verify_positions_cmp_padding_one_device = MagicMock()
        backend._copy_1d_with_zero_tail = MagicMock()
        fm = SimpleNamespace(
            positions_cmp_padding_c4=torch.zeros(2, dtype=torch.int32),
            positions_cmp_padding_c128=torch.zeros(2, dtype=torch.int32),
            c4_loc=torch.zeros(2, dtype=torch.int32),
            c128_loc=torch.zeros(2, dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            forward_batch=SimpleNamespace(
                positions=_i32([0, 1]), out_cache_loc_dsv4=None
            ),
            live_seq_lens=_i32([2, 2]),
            tokens_per_bs=1,
            mirrorless=True,
            ragged_layout=None,
        )

        backend._refresh_v4_verify_compress_1d(ctx)

        ratios = [
            call.args[2]
            for call in backend._fill_verify_positions_cmp_padding_one_device.call_args_list
        ]
        self.assertEqual(ratios, [4, 128])
        # A missing allocator bundle must clear the previous replay's slots.
        copied = [
            call.args[1] for call in backend._copy_1d_with_zero_tail.call_args_list
        ]
        self.assertEqual(copied, [None, None])


class TestRefreshGraphKernelMetadata(CustomTestCase):
    def _fm(self):
        return SimpleNamespace(
            actual_seq_lengths_q_pa=_i32([0, 1, 2]),
            actual_seq_lengths_kv=_i32([2, 2]),
            kernel_metadata={
                "c1a_metadata": torch.zeros(3, dtype=torch.int32),
                "c4a_metadata": torch.zeros(3, dtype=torch.int32),
                "c128a_metadata": torch.zeros(3, dtype=torch.int32),
                "li_quant_metadata": torch.zeros(3, dtype=torch.int32),
            },
            c4_topk_indices=torch.zeros(2, 2, dtype=torch.int32),
        )

    def test_v4_refreshes_v4_kernel_metadata(self):
        backend = _backend()
        fm = self._fm()
        backend._kernel_metadata_from_parts = MagicMock(
            return_value={
                "c1a_metadata": torch.ones(3, dtype=torch.int32),
                "c4a_metadata": torch.ones(3, dtype=torch.int32),
            }
        )

        backend._refresh_graph_kernel_metadata(SimpleNamespace(fm=fm, bs=2))

        self.assertTrue(fm.kernel_metadata["c1a_metadata"].eq(1).all().item())
        self.assertTrue(fm.kernel_metadata["c4a_metadata"].eq(1).all().item())
        # Keys the new metadata does not carry keep their previous contents.
        self.assertTrue(fm.kernel_metadata["c128a_metadata"].eq(0).all().item())
        self.assertTrue(fm.c4_topk_indices.eq(-1).all().item())

    def test_v41_refreshes_in_place_through_ds41_ops(self):
        backend = _backend(_dsv4_has_low_ratio=True)
        fm = self._fm()
        backend.forward_metadata = "previous"
        backend._dsv41_attention_kernel_metadata = MagicMock()
        backend._dsv41_index_kernel_metadata = MagicMock()
        forward_batch = SimpleNamespace()

        backend._refresh_graph_kernel_metadata(
            SimpleNamespace(fm=fm, bs=2, forward_batch=forward_batch)
        )

        backend._dsv41_attention_kernel_metadata.assert_called_once_with(forward_batch)
        backend._dsv41_index_kernel_metadata.assert_called_once_with(forward_batch)
        self.assertEqual(backend.forward_metadata, "previous")


class TestApplyDsv4GraphMetadata(CustomTestCase):
    def test_capture_fills_page_tables(self):
        block_tables = torch.zeros(4, 3, dtype=torch.int32)
        block_tables_swa = torch.zeros(4, 3, dtype=torch.int32)
        metadata = SimpleNamespace(
            block_tables=block_tables, block_tables_swa=block_tables_swa
        )
        backend = _backend(
            is_hybrid_swa=True,
            graph_metadata={"2": metadata},
            req_to_token=torch.arange(32, dtype=torch.int32).view(4, 8),
            full_to_swa_index_mapping=torch.arange(32, dtype=torch.int64),
        )
        forward_batch: Any = SimpleNamespace(
            batch_size=2,
            req_pool_indices=_i32([0, 1]),
            seq_lens=torch.tensor([3, 5], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([3, 5], dtype=torch.int32),
            spec_info=None,
            forward_mode=_mode(target_verify=False, decode=True),
        )

        backend._apply_dsv4_graph_metadata(
            metadata_key="2", forward_batch=forward_batch, in_capture=True
        )

        # max_len = 5 -> ceil(5 / 4) = 2 pages, read at stride page_size.
        self.assertEqual(block_tables[:2, :2].tolist(), [[0, 1], [2, 3]])
        self.assertTrue(block_tables[:2, 2:].eq(0).all().item())
        self.assertEqual(block_tables_swa[:2, :2].tolist(), [[0, 1], [2, 3]])
        self.assertTrue(block_tables_swa[:2, 2:].eq(0).all().item())
        self.assertIs(backend.forward_metadata, metadata)
        self.assertTrue(backend.graph_mode)


class TestInitDsv4GraphBuffers(CustomTestCase):
    def test_allocates_page_tables_and_kernel_metadata(self):
        backend = _backend(
            graph_metadata={"block_tables": torch.zeros(4, 3, dtype=torch.int32)}
        )

        with patch.object(
            mod.npu_attention_ops, "get_sparse_flash_mla_metadata_size", return_value=3
        ):
            backend._init_dsv4_graph_buffers(max_bs=4, max_num_tokens=8)

        gm = backend.graph_metadata
        self.assertEqual(tuple(gm["swa_page_table"].shape), (4, 3))
        self.assertTrue(gm["swa_page_table"].eq(-1).all().item())
        self.assertEqual(tuple(gm["c4_page_table"].shape), (4, 3))
        self.assertEqual(tuple(gm["c128_page_table"].shape), (4, 3))
        self.assertEqual(tuple(gm["c4_topk_indices"].shape), (8, 2))
        self.assertTrue(gm["c4_topk_indices"].eq(-1).all().item())
        for key in (
            "kernel_metadata_c1a",
            "kernel_metadata_c4a",
            "kernel_metadata_c128a",
            "kernel_metadata_li_quant",
        ):
            self.assertIn(key, gm)
        self.assertEqual(gm["kernel_metadata_c1a"].dtype, torch.int32)


class TestInitForwardMetadataOutGraph(CustomTestCase):
    def test_capture_initialises_then_applies(self):
        backend = _backend()
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dsv4_graph_metadata = MagicMock()
        backend._apply_dsv4_graph_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(batch_size=2)

        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

        backend._init_dsv4_graph_metadata.assert_called_once_with(
            metadata_key=2, forward_batch=forward_batch, ragged_layout=None
        )
        backend._apply_dsv4_graph_metadata.assert_called_once_with(
            metadata_key=2, forward_batch=forward_batch, in_capture=True
        )

    def test_replay_skips_initialisation(self):
        backend = _backend()
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dsv4_graph_metadata = MagicMock()
        backend._apply_dsv4_graph_metadata = MagicMock()

        backend.init_forward_metadata_out_graph(
            SimpleNamespace(batch_size=3), in_capture=False
        )

        backend._init_dsv4_graph_metadata.assert_not_called()
        backend._apply_dsv4_graph_metadata.assert_called_once()


class TestInitForwardMetadata(CustomTestCase):
    def _backend(self, base_metadata):
        backend = _backend()
        backend._seq_lens_cpu_int_view = lambda rows: torch.zeros(
            rows, dtype=torch.int32
        )
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend._init_dspark_sparse_metadata = MagicMock()
        backend._compute_kernel_metadata = MagicMock(return_value={})
        backend._dsv4_compress_ratios = []
        setattr(backend, "_base_metadata", base_metadata)
        return backend

    def _run_base(self, backend):
        def _base_init(this, forward_batch):
            this.forward_metadata = backend._base_metadata

        return patch.object(mod.AscendAttnBackend, "init_forward_metadata", _base_init)

    def test_decode_fills_query_lengths(self):
        base_metadata = SimpleNamespace(
            block_tables="block-tables",
            block_tables_swa=None,
            seq_lens_cpu_int=torch.tensor([3, 4], dtype=torch.int32),
            actual_seq_lengths_kv=None,
        )
        backend = self._backend(base_metadata)
        forward_batch: Any = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([3, 4], dtype=torch.int32),
            forward_mode=_mode(decode=True),
        )

        with self._run_base(backend):
            backend.init_forward_metadata(forward_batch)

        fm = backend.forward_metadata
        self.assertEqual(fm.seq_lens_cpu_int.tolist(), [3, 4])
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa_cpu.tolist(), [0, 1, 2])
        self.assertEqual(fm.swa_page_table, "block-tables")
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [3, 4])
        self.assertEqual(fm.kernel_metadata, {})
        backend._compute_kernel_metadata.assert_called_once_with(forward_batch)

    def test_idle_clears_metadata_and_returns(self):
        base_metadata = SimpleNamespace(
            block_tables=None,
            block_tables_swa=None,
            seq_lens_cpu_int=None,
            actual_seq_lengths_kv=None,
        )
        backend = self._backend(base_metadata)
        forward_batch: Any = SimpleNamespace(
            batch_size=0,
            seq_lens=torch.zeros(0, dtype=torch.int32),
            forward_mode=_mode(decode=False, idle=True),
        )

        with self._run_base(backend):
            backend.init_forward_metadata(forward_batch)

        fm = backend.forward_metadata
        self.assertIsNone(fm.actual_seq_lengths_q)
        self.assertIsNone(fm.actual_seq_lengths_q_pa)
        self.assertEqual(fm.kernel_metadata, {})
        backend._compute_kernel_metadata.assert_not_called()


class TestBreakablePrefillGraphHooks(CustomTestCase):
    def test_capture_allocates_capacity_metadata(self):
        backend = _backend()
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(
            batch_size=mod.MAX_PREFILL_GRAPH_REQS,
            can_run_tbo=False,
            positions=torch.zeros(4, 1, dtype=torch.int32),
        )

        with patch.object(
            mod.Dsv4PrefillGraphMetadata,
            "allocate",
            return_value=SimpleNamespace(metadata="captured"),
        ) as allocate:
            out = backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

        self.assertEqual(out, "captured")
        backend.init_forward_metadata.assert_called_once_with(forward_batch)
        self.assertEqual(allocate.call_args.kwargs["num_tokens"], 4)

    def test_capture_rejects_oversized_batch(self):
        backend = _backend()
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(
            batch_size=mod.MAX_PREFILL_GRAPH_REQS + 1, can_run_tbo=False
        )

        with self.assertRaisesRegex(RuntimeError, "capacity is"):
            backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

    def test_capture_rejects_tbo(self):
        backend = _backend()
        backend.init_forward_metadata = MagicMock()
        forward_batch: Any = SimpleNamespace(batch_size=1, can_run_tbo=True)

        with self.assertRaisesRegex(RuntimeError, "does not support TBO"):
            backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                forward_batch
            )

    def test_replay_refreshes_state_and_swaps_metadata(self):
        backend = _backend()
        backend.init_forward_metadata = MagicMock()
        state = SimpleNamespace(refresh=MagicMock())
        capture_metadata: Any = SimpleNamespace(dsv4_prefill_graph_state=state)
        forward_batch: Any = SimpleNamespace(can_run_tbo=False)

        backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata, forward_batch
        )

        backend.init_forward_metadata.assert_called_once_with(forward_batch)
        state.refresh.assert_called_once()
        self.assertIs(backend.forward_metadata, capture_metadata)

    def test_replay_requires_captured_metadata(self):
        backend = _backend()
        with self.assertRaisesRegex(RuntimeError, "missing its captured metadata"):
            backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                SimpleNamespace(),
                SimpleNamespace(can_run_tbo=False),
            )

    def test_replay_rejects_tbo(self):
        backend = _backend()
        capture_metadata: Any = SimpleNamespace(
            dsv4_prefill_graph_state=SimpleNamespace(refresh=MagicMock())
        )
        with self.assertRaisesRegex(RuntimeError, "does not support TBO"):
            backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                capture_metadata, SimpleNamespace(can_run_tbo=True)
            )


class TestInitDsv4GraphMetadata(CustomTestCase):
    def _graph_metadata(self):
        def _zeros(*shape):
            return torch.zeros(*shape, dtype=torch.int32)

        return {
            "block_tables": _zeros(4, 3),
            "swa_page_table": _zeros(4, 3),
            "c4_page_table": _zeros(4, 3),
            "c128_page_table": _zeros(4, 3),
            "kernel_metadata_c1a": _zeros(3),
            "kernel_metadata_c4a": _zeros(3),
            "kernel_metadata_c128a": _zeros(3),
            "kernel_metadata_li_quant": _zeros(3),
            "c4_topk_indices": _zeros(8, 2),
        }

    def test_builds_capture_sized_metadata(self):
        backend = _backend(graph_metadata=self._graph_metadata())
        backend._dsv4_graph_tokens_per_req = 1
        forward_batch: Any = SimpleNamespace(
            batch_size=2, forward_mode=_mode(decode=True)
        )

        backend._init_dsv4_graph_metadata(
            metadata_key="2", forward_batch=forward_batch, ragged_layout=None
        )

        metadata = backend.graph_metadata["2"]
        self.assertEqual(metadata.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(metadata.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(metadata.actual_seq_lengths_kv.tolist(), [1, 1])
        self.assertEqual(metadata.dsv4_max_input_capacity, 1)
        self.assertEqual(tuple(metadata.swa_loc.shape), (2,))
        self.assertIsNone(metadata.dsv4_cycle_state_block_table)
        self.assertEqual(metadata.dsv4_explicit_state_block_tables, {})
        self.assertEqual(metadata.ori_mask_mode, 4)
        self.assertEqual(metadata.ori_win_left, 7)
        self.assertIn("c1a_metadata", metadata.kernel_metadata)
        self.assertEqual(tuple(metadata.c4_topk_indices.shape), (2, 2))


class TestBackendInit(CustomTestCase):
    def test_reads_model_config(self):
        cfg = SimpleNamespace(
            num_attention_heads=8,
            head_dim=64,
            sliding_window_size=128,
            hf_config=SimpleNamespace(
                index_topk=4,
                index_n_heads=2,
                index_head_dim=32,
                compress_ratios=[4, 128],
            ),
        )
        runner: Any = SimpleNamespace(
            model_config=cfg,
            spec_algorithm=None,
            is_draft_worker=False,
            decode_num_tokens_per_req=lambda: 1,
        )

        def _base_init(self, model_runner, speculative_step_id=0):
            self.token_to_kv_pool = SimpleNamespace(compress_state_pools=[])

        with (
            patch.object(mod.AscendAttnBackend, "__init__", _base_init),
            patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_tp_size=2, attn_cp_size=1, attn_dcp_size=1
                ),
            ),
            patch.object(mod, "check_cuda_graph_backend", return_value=False),
        ):
            backend = mod.DeepseekV4AscendAttnBackend(runner)

        self.assertFalse(backend.use_graph_swa_mask)
        self.assertEqual(backend._dsv4_q_head_num, 4)
        self.assertEqual(backend._dsv4_kv_head_num, 1)
        self.assertEqual(backend._dsv4_index_topk, 4)
        self.assertEqual(backend._dsv4_compress_ratios, [4, 128])
        self.assertTrue(backend._dsv4_has_c4)
        self.assertTrue(backend._dsv4_has_c128)
        self.assertFalse(backend._dsv4_has_low_ratio)
        self.assertEqual(backend._dsv4_sliding_window_size, 128)
        self.assertEqual(backend._dsv4_unique_compress_ratios, [4, 128])
        self.assertEqual(backend._dsv4_graph_tokens_per_req, 1)
        self.assertFalse(backend.use_captured_forward_metadata_for_breakable_cuda_graph)


class TestMultiStepDraftBackendInit(CustomTestCase):
    def test_builds_one_backend_per_step(self):
        with patch.object(mod, "DeepseekV4AscendAttnBackend") as backend_cls:
            backend = mod.DeepseekV4AscendMultiStepDraftBackend(
                model_runner="runner", topk=2, speculative_num_steps=3
            )

        self.assertEqual(backend.topk, 2)
        self.assertEqual(backend.speculative_num_steps, 3)
        self.assertEqual(backend_cls.call_count, 3)
        self.assertEqual(
            [call.kwargs["speculative_step_id"] for call in backend_cls.call_args_list],
            [0, 1, 2],
        )
        self.assertEqual(
            [call.args[0] for call in backend_cls.call_args_list],
            ["runner", "runner", "runner"],
        )


class TestRefreshGraphDsparkSparseMetadata(CustomTestCase):
    def _ctx(self, *, idle=False, live_seq_lens=(2, 2)):
        fm = SimpleNamespace(
            ori_sparse_indices=torch.full((4, 1, 3), -1, dtype=torch.int32),
            ori_topk_length=torch.zeros(4, 1, dtype=torch.int32),
        )
        return SimpleNamespace(
            fm=fm,
            graph_mode=_mode(target_verify=True, decode=False),
            is_idle_replay=idle,
            live_seq_lens=_i32(list(live_seq_lens)),
            raw_bs=2,
            tokens_per_bs=2,
        ), fm

    def test_skips_non_dspark_workers(self):
        backend = _backend()
        backend._build_dspark_sparse_metadata = MagicMock()
        ctx, _ = self._ctx()

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        backend._build_dspark_sparse_metadata.assert_not_called()

    def test_idle_replay_neutralises_buffers(self):
        backend = _backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx(idle=True)

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        self.assertTrue(fm.ori_sparse_indices[..., 0].eq(0).all().item())
        self.assertTrue(fm.ori_topk_length.eq(0).all().item())

    def test_live_replay_writes_live_prefix(self):
        backend = _backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx()
        src = torch.zeros(4, 3, dtype=torch.int32)
        src_len = torch.full((4,), 2, dtype=torch.int32)
        backend._build_dspark_sparse_metadata = MagicMock(return_value=(src, src_len))

        backend._refresh_graph_dspark_sparse_metadata(ctx)

        self.assertTrue(fm.ori_sparse_indices[:4, 0, :].eq(0).all().item())
        self.assertEqual(fm.ori_topk_length[:4, 0].tolist(), [2, 2, 2, 2])
        self.assertEqual(
            backend._build_dspark_sparse_metadata.call_args.kwargs["block_size"], 2
        )

    def test_missing_buffers_raise(self):
        backend = _backend(_is_dspark_draft_worker=True)
        ctx, fm = self._ctx()
        fm.ori_sparse_indices = None

        with self.assertRaisesRegex(RuntimeError, "missing its captured"):
            backend._refresh_graph_dspark_sparse_metadata(ctx)

    def test_shape_mismatch_raises(self):
        backend = _backend(_is_dspark_draft_worker=True)
        ctx, _ = self._ctx()
        src = torch.zeros(8, 3, dtype=torch.int32)
        src_len = torch.zeros(8, dtype=torch.int32)
        backend._build_dspark_sparse_metadata = MagicMock(return_value=(src, src_len))

        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            backend._refresh_graph_dspark_sparse_metadata(ctx)


if __name__ == "__main__":
    unittest.main()
