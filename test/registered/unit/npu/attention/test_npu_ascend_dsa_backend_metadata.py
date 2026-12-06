"""Unit tests for Ascend DSA attention backend metadata management."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsa_backend as dsa_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (  # noqa: E402
    AscendDSAAttnBackend,
    AscendDSAAttnMultiStepDraftBackend,
    AscendDSAForwardMetadata,
    AscendDSAIndexerMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _make_backend(*, kpool=1, page_size=128, drafts=3, step=0, table_rows=8):
    backend = object.__new__(AscendDSAAttnBackend)
    backend.page_size = page_size
    backend.dsa_index_kpool = kpool
    backend.speculative_num_draft_tokens = drafts
    backend.speculative_step_id = step
    backend.forward_metadata = None
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(table_rows * 64, dtype=torch.int32).view(
            table_rows, 64
        )
    )
    backend.token_to_kv_pool = SimpleNamespace(index_page_size=64)
    # The base __init__ sizes this from the request table width.
    backend.max_kv_len = backend.req_to_token_pool.req_to_token.shape[1]
    return backend


def _make_forward_batch(mode, **overrides) -> Any:
    forward_batch = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        forward_mode=mode,
        seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4, 5]),
        extend_seq_lens=torch.tensor([4, 1]),
        spec_info=None,
        out_cache_loc=torch.tensor([0, 1]),
        actual_forward_mode=mode,
        num_padding=0,
        attn_cp_metadata=None,
    )
    for key, value in overrides.items():
        setattr(forward_batch, key, value)
    return forward_batch


class TestInit(CustomTestCase):
    def _build(self, page_size, kpool):
        model_runner: Any = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(index_kpool=kpool))
        )

        def _base_init(self, model_runner, speculative_step_id=0):
            self.page_size = page_size

        with patch.object(AscendAttnBackend, "__init__", _base_init):
            return AscendDSAAttnBackend(model_runner)

    def test_kpool_one_keeps_page_size(self):
        backend = self._build(page_size=128, kpool=1)
        self.assertEqual(backend.page_size, 128)
        self.assertEqual(backend.dsa_index_kpool, 1)
        self.assertTrue(backend.needs_cpu_seq_lens)

    def test_kpool_divides_page_size(self):
        backend = self._build(page_size=128, kpool=4)
        self.assertEqual(backend.page_size, 32)
        self.assertEqual(backend.dsa_index_kpool, 4)

    def test_kpool_must_divide_page_size(self):
        with self.assertRaises(AssertionError):
            self._build(page_size=100, kpool=3)


class TestMetadataDataclasses(CustomTestCase):
    def test_forward_metadata_defaults(self):
        metadata = AscendDSAForwardMetadata()
        self.assertEqual(metadata.page_size, 0)
        self.assertIsNone(metadata.cache_lens_int32)
        self.assertIsNone(metadata.real_page_table)
        self.assertIsNone(metadata.kpool_extend_plan)
        self.assertIsNone(metadata.kpool_write_plan)

    def test_create_forward_metadata_uses_page_size(self):
        backend = _make_backend(page_size=32)
        metadata = backend._create_forward_metadata()
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertEqual(metadata.page_size, 32)

    def test_indexer_metadata_getters(self):
        attn = AscendDSAForwardMetadata(
            page_size=1,
            cache_lens_int32=torch.tensor([4, 5], dtype=torch.int32),
            real_page_table=torch.tensor([[0], [1]], dtype=torch.int32),
        )
        indexer = AscendDSAIndexerMetadata(attn_metadata=attn)
        self.assertIs(indexer.get_seqlens_int32(), attn.cache_lens_int32)
        self.assertIs(indexer.get_page_table_64(), attn.real_page_table)

    def test_indexer_metadata_rejects_unsupported_api(self):
        indexer = AscendDSAIndexerMetadata(attn_metadata=AscendDSAForwardMetadata())
        with self.assertRaises(NotImplementedError):
            indexer.get_seqlens_expanded()
        with self.assertRaises(NotImplementedError):
            indexer.get_page_table_1()
        with self.assertRaises(NotImplementedError):
            indexer.get_token_to_batch_idx()
        with self.assertRaises(NotImplementedError):
            indexer.topk_transform(torch.zeros(1), 2)

    def test_indexer_metadata_getters_require_core_fields(self):
        indexer = AscendDSAIndexerMetadata(attn_metadata=AscendDSAForwardMetadata())
        with self.assertRaises(AssertionError):
            indexer.get_seqlens_int32()
        with self.assertRaises(AssertionError):
            indexer.get_page_table_64()

    def test_multi_step_draft_backend_uses_dsa_backend(self):
        self.assertIs(
            AscendDSAAttnMultiStepDraftBackend.backend_cls, AscendDSAAttnBackend
        )


class TestQueryLensDevice(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend(drafts=3)

    def test_target_verify(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.TARGET_VERIFY)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([3, 3], dtype=torch.int32)))

    def test_draft_extend_v2(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.DRAFT_EXTEND_V2)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([3, 3], dtype=torch.int32)))

    def test_extend_uses_extend_seq_lens(self):
        lens = self.backend._query_lens_device(_make_forward_batch(ForwardMode.EXTEND))
        self.assertTrue(torch.equal(lens, torch.tensor([4, 1], dtype=torch.int32)))

    def test_decode_is_one_per_request(self):
        lens = self.backend._query_lens_device(_make_forward_batch(ForwardMode.DECODE))
        self.assertTrue(torch.equal(lens, torch.tensor([1, 1], dtype=torch.int32)))

    def test_decode_with_padding_zeroes_tail(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.DECODE, num_padding=1)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([1, 0], dtype=torch.int32)))

    def test_idle_zeroes_all_rows(self):
        lens = self.backend._query_lens_device(
            _make_forward_batch(ForwardMode.IDLE, actual_forward_mode=ForwardMode.IDLE)
        )
        self.assertTrue(torch.equal(lens, torch.tensor([0, 0], dtype=torch.int32)))


class TestCacheLensAndMaxKvLen(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend(drafts=3, step=1)

    def test_target_verify_adds_draft_tokens(self):
        forward_batch = _make_forward_batch(ForwardMode.TARGET_VERIFY)
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([7, 8], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 8)

    def test_decode_with_spec_info_adds_step(self):
        forward_batch = _make_forward_batch(
            ForwardMode.DECODE, spec_info=SimpleNamespace()
        )
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([6, 7], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 7)

    def test_plain_decode_passes_through(self):
        forward_batch = _make_forward_batch(ForwardMode.DECODE)
        self.assertTrue(
            torch.equal(
                self.backend._cache_lens_device(forward_batch),
                torch.tensor([4, 5], dtype=torch.int32),
            )
        )
        self.assertEqual(self.backend._batch_max_kv_len(forward_batch), 5)


class TestInitializeDsaMetadata(CustomTestCase):
    def test_kpool_one_decode_sets_page_table_only(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))

        metadata = backend.forward_metadata
        self.assertIsNotNone(metadata.cache_lens_int32)
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32, torch.tensor([4, 5], dtype=torch.int32)
            )
        )
        # page_size=1, max_kv_len=5 -> one column per token.
        self.assertIsNotNone(metadata.real_page_table)
        self.assertEqual(metadata.real_page_table.shape, (2, 5))
        self.assertIsNone(metadata.kpool_extend_plan)
        self.assertIsNone(metadata.pool_query_ends)

    def test_capture_allocates_padded_page_table(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        backend._initialize_dsa_metadata(
            _make_forward_batch(ForwardMode.DECODE), capture=True
        )
        # max_num_pages grows to the full request table width.
        metadata = backend.forward_metadata
        self.assertIsNotNone(metadata.real_page_table)
        self.assertEqual(metadata.real_page_table.shape, (2, 64))

    def test_extend_builds_kpool_extend_plan(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        plan = SimpleNamespace(kpool_extend_plan="extend_plan")
        with patch.object(
            dsa_mod, "init_kpool_extend_metadata", MagicMock(return_value=plan)
        ) as build:
            backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.EXTEND))

        metadata = backend.forward_metadata
        self.assertEqual(metadata.kpool_extend_plan, "extend_plan")
        self.assertIsNone(metadata.kpool_write_plan)
        # Pooled-key metadata is derived from cache lengths.
        self.assertIsNotNone(metadata.pool_query_ends)
        self.assertIsNotNone(metadata.pool_key_lens)
        self.assertIsNotNone(metadata.pool_tail_lens)
        self.assertTrue(
            torch.equal(
                metadata.pool_query_ends, torch.tensor([4, 5], dtype=torch.int64)
            )
        )
        self.assertTrue(
            torch.equal(metadata.pool_key_lens, torch.tensor([1, 1], dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                metadata.pool_tail_lens, torch.tensor([0, 1], dtype=torch.int64)
            )
        )
        self.assertEqual(build.call_args.kwargs["kpool"], 4)

    def test_target_verify_builds_write_plan_and_updates_mtp(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        plan = SimpleNamespace(kpool_write_plan="write_plan")
        backend._mtp_update_metadata = MagicMock()
        with patch.object(
            dsa_mod, "init_kpool_write_plan_capture", MagicMock(return_value=plan)
        ) as build:
            backend._initialize_dsa_metadata(
                _make_forward_batch(ForwardMode.TARGET_VERIFY)
            )
        self.assertEqual(backend.forward_metadata.kpool_write_plan, "write_plan")
        self.assertFalse(build.call_args.kwargs["is_v2"])
        backend._mtp_update_metadata.assert_called_once()

    def test_draft_extend_v2_marks_v2(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        backend._mtp_update_metadata = MagicMock()
        with patch.object(
            dsa_mod,
            "init_kpool_write_plan_capture",
            MagicMock(return_value=SimpleNamespace(kpool_write_plan="p")),
        ) as build:
            backend._initialize_dsa_metadata(
                _make_forward_batch(ForwardMode.DRAFT_EXTEND_V2)
            )
        self.assertTrue(build.call_args.kwargs["is_v2"])

    def test_decode_with_kpool_skips_write_plans(self):
        backend = _make_backend(kpool=4, page_size=4)
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=4)
        backend._mtp_update_metadata = MagicMock()
        with (
            patch.object(dsa_mod, "init_kpool_extend_metadata") as extend_build,
            patch.object(dsa_mod, "init_kpool_write_plan_capture") as write_build,
        ):
            backend._initialize_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))
        extend_build.assert_not_called()
        write_build.assert_not_called()
        backend._mtp_update_metadata.assert_not_called()


class TestReplayDsaMetadata(CustomTestCase):
    def _captured_metadata(self, kpool):
        return AscendDSAForwardMetadata(
            page_size=1,
            cache_lens_int32=torch.zeros(2, dtype=torch.int32),
            real_page_table=torch.zeros(2, 8, dtype=torch.int32),
            pool_query_ends=torch.zeros(2, dtype=torch.int64),
            pool_key_lens=torch.zeros(2, dtype=torch.int64),
            pool_tail_lens=torch.zeros(2, dtype=torch.int64),
            pool_page_table=torch.zeros(2, 2, dtype=torch.int32),
        )

    def test_replay_refreshes_core_metadata(self):
        backend = _make_backend(kpool=1, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=1)
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.DECODE))
        metadata = backend.forward_metadata
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertIsNotNone(metadata.cache_lens_int32)
        self.assertTrue(
            torch.equal(
                metadata.cache_lens_int32,
                torch.tensor([4, 5], dtype=torch.int32),
            )
        )

    def test_replay_refreshes_pool_metadata_for_target_verify(self):
        backend = _make_backend(kpool=4, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=4)
        backend._mtp_update_metadata = MagicMock()
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.TARGET_VERIFY))
        # cache_lens [4, 5] + 3 draft tokens -> [7, 8] // 4 -> [1, 2].
        metadata = backend.forward_metadata
        self.assertIsInstance(metadata, AscendDSAForwardMetadata)
        self.assertIsNotNone(metadata.pool_key_lens)
        self.assertTrue(
            torch.equal(
                metadata.pool_key_lens,
                torch.tensor([1, 2], dtype=torch.int64),
            )
        )
        backend._mtp_update_metadata.assert_called_once()

    def test_replay_extend_skips_mtp_update(self):
        backend = _make_backend(kpool=4, page_size=1)
        backend.forward_metadata = self._captured_metadata(kpool=4)
        backend._mtp_update_metadata = MagicMock()
        backend._replay_dsa_metadata(_make_forward_batch(ForwardMode.EXTEND))
        backend._mtp_update_metadata.assert_not_called()


class TestMtpUpdateMetadata(CustomTestCase):
    def test_target_verify_write_start_is_seq_len(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        backend.forward_metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        with patch.object(dsa_mod, "update_kpool_write_plan") as update:
            backend._mtp_update_metadata(_make_forward_batch(ForwardMode.TARGET_VERIFY))
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([4, 5], dtype=torch.int32))
        )
        self.assertIsNone(kwargs["effective_n_per_batch"])

    def test_draft_extend_v2_shifts_write_start_and_passes_accepts(self):
        backend = _make_backend(kpool=4, page_size=4, drafts=3)
        backend.forward_metadata = AscendDSAForwardMetadata(
            page_size=4, real_page_table=torch.zeros(2, 2, dtype=torch.int32)
        )
        accepts = torch.tensor([3, 2], dtype=torch.int32)
        forward_batch = _make_forward_batch(
            ForwardMode.DRAFT_EXTEND_V2,
            spec_info=SimpleNamespace(num_accept_tokens=accepts),
        )
        with patch.object(dsa_mod, "update_kpool_write_plan") as update:
            backend._mtp_update_metadata(forward_batch)
        kwargs = update.call_args.kwargs
        self.assertTrue(
            torch.equal(kwargs["write_start"], torch.tensor([1, 2], dtype=torch.int32))
        )
        self.assertIs(kwargs["effective_n_per_batch"], accepts)


class TestInitAndGetIndexer(CustomTestCase):
    def test_eager_init_delegates_to_base_then_initializes(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata") as base:
            backend.init_forward_metadata(_make_forward_batch(ForwardMode.DECODE))
        base.assert_called_once()
        backend._initialize_dsa_metadata.assert_called_once()

    def test_out_graph_capture_initializes(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        backend._replay_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata_out_graph") as base:
            backend.init_forward_metadata_out_graph(
                _make_forward_batch(ForwardMode.DECODE), in_capture=True
            )
        base.assert_called_once()
        self.assertTrue(backend._initialize_dsa_metadata.call_args.kwargs["capture"])
        backend._replay_dsa_metadata.assert_not_called()

    def test_out_graph_replay_calls_replay(self):
        backend = _make_backend()
        backend._initialize_dsa_metadata = MagicMock()
        backend._replay_dsa_metadata = MagicMock()
        with patch.object(AscendAttnBackend, "init_forward_metadata_out_graph"):
            backend.init_forward_metadata_out_graph(
                _make_forward_batch(ForwardMode.DECODE), in_capture=False
            )
        backend._replay_dsa_metadata.assert_called_once()
        backend._initialize_dsa_metadata.assert_not_called()

    def test_cuda_graph_metadata_clones_seq_lens(self):
        backend = _make_backend()
        base_metadata = AscendDSAForwardMetadata(page_size=1)
        seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        with patch.object(
            AscendAttnBackend,
            "_init_cuda_graph_metadata",
            MagicMock(return_value=base_metadata),
        ):
            metadata = backend._init_cuda_graph_metadata(
                2, ForwardMode.DECODE, seq_lens
            )
        self.assertIs(metadata, base_metadata)
        self.assertIsNotNone(metadata.seq_lens)
        self.assertTrue(torch.equal(metadata.seq_lens, seq_lens))
        self.assertIsNot(metadata.seq_lens, seq_lens)

    def test_get_indexer_metadata_returns_adapter(self):
        backend = _make_backend()
        backend.forward_metadata = AscendDSAForwardMetadata(page_size=1)
        indexer = backend.get_indexer_metadata(
            0, _make_forward_batch(ForwardMode.DECODE)
        )
        self.assertIsInstance(indexer, AscendDSAIndexerMetadata)
        self.assertIs(indexer.attn_metadata, backend.forward_metadata)

    def test_get_indexer_metadata_requires_initialized_metadata(self):
        backend = _make_backend()
        backend.forward_metadata = None
        with self.assertRaises(RuntimeError):
            backend.get_indexer_metadata(0, _make_forward_batch(ForwardMode.DECODE))


if __name__ == "__main__":
    unittest.main()
