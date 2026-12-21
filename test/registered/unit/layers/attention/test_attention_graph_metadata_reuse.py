"""CUDA graph variants must retain the metadata storage replay refreshes."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_backend as flashinfer
from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.layers.attention import trtllm_mla_backend as trtllm_mla
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _init_mla_graph_state(backend):
    backend.init_cuda_graph_state(
        2, 2, kv_indices_buf=torch.zeros(32, dtype=torch.int32)
    )


class TestFlashInferCudaGraphMetadataReuse(CustomTestCase):
    def _make_full_prefill_swa_fixture(self):
        backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
        backend.use_sliding_window_kv_pool = True
        backend.full_cg_prefill_wrappers = None
        backend.num_wrappers = 1
        backend.max_kv_len = 8
        backend.workspace_buffer = torch.empty(1, dtype=torch.uint8)
        backend._full_cg_prefill_workspace_bytes = Mock(return_value=1)
        backend.prefill_backend = "fa2"
        backend.kv_last_page_len = torch.ones(1, dtype=torch.int32)
        backend.indices_updater_prefill = SimpleNamespace(
            num_qo_heads=1, num_kv_heads=1, head_dim=64, update=Mock()
        )

        def write_ids(batch, kind):
            self.assertIs(kind, IdSpaceKind.SLIDING_WINDOW)
            return batch.out_cache_loc + 100

        backend.runner_ids = SimpleNamespace(write_ids=write_ids)
        lengths = torch.tensor([8])
        batch = SimpleNamespace(
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            seq_lens_sum=8,
            encoder_lens=None,
            forward_mode=ForwardMode.EXTEND,
            spec_info=None,
            ragged_verify_layout=None,
            iteration_ids=None,
            positions=torch.arange(8),
            extend_prefix_lens=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        return backend, batch

    def test_swa_full_prefill_capture_does_not_require_decode_state(self):
        backend, batch = self._make_full_prefill_swa_fixture()
        with patch.object(
            flashinfer, "BatchPrefillWithPagedKVCacheWrapper", create=True
        ):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)

        captured = backend.forward_metadata.swa_out_cache_loc
        torch.testing.assert_close(captured, torch.zeros(8, dtype=torch.int64))
        self.assertFalse(hasattr(backend, "cuda_graph_swa_out_cache_loc"))

    def test_swa_full_prefill_replay_updates_captured_view_not_decode_buffer(self):
        backend, batch = self._make_full_prefill_swa_fixture()
        # Seed decode state so the old capture path reaches the replay check.
        backend.cuda_graph_swa_out_cache_loc = torch.full((8,), 88)
        with patch.object(
            flashinfer, "BatchPrefillWithPagedKVCacheWrapper", create=True
        ):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        captured = backend.forward_metadata.swa_out_cache_loc

        # Model decode state reinitialization without allocating CUDA tensors.
        decode_buffer = torch.full((2,), 99)
        backend.cuda_graph_swa_out_cache_loc = decode_buffer
        for ids in ([7, 8], [1, 2, 3, 4, 5], [6, 7, 8]):
            with self.subTest(ids=ids):
                batch.out_cache_loc = torch.tensor(ids)
                batch.seq_lens = batch.seq_lens_cpu = torch.tensor([len(ids)])
                batch.seq_lens_sum = len(ids)
                backend.init_forward_metadata_out_graph(batch)

                expected = torch.zeros_like(captured)
                expected[: len(ids)] = batch.out_cache_loc + 100
                torch.testing.assert_close(captured, expected)
                torch.testing.assert_close(decode_buffer, torch.full((2,), 99))

    def test_variants_share_wrappers_until_the_graph_state_is_reinitialized(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DLLM_EXTEND,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
                backend.decode_cuda_graph_metadata = {}
                backend.prefill_cuda_graph_metadata = {}
                backend.dllm_graph_ragged_wrappers = []
                backend.draft_extend_cuda_graph_metadata = {}
                backend.num_wrappers = 1
                backend.max_kv_len = 4
                backend.skip_prefill = True
                backend.use_sliding_window_kv_pool = False
                backend.use_paged = False
                backend.init_cuda_graph_state(
                    4, 4, kv_indices_buf=torch.zeros(16, dtype=torch.int32)
                )
                backend._create_decode_wrappers = lambda bs, num_tokens: [object()]
                backend._create_prefill_wrappers = lambda bs, use_custom_mask=False: [
                    object()
                ]
                field = "decode_wrappers" if mode.is_decode() else "prefill_wrappers"
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                first = getattr(backend.forward_metadata, field)
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIs(getattr(backend.forward_metadata, field), first)
                backend._prepare_cuda_graph_metadata(4, 4, mode, None)
                self.assertIsNot(getattr(backend.forward_metadata, field), first)
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIs(getattr(backend.forward_metadata, field), first)

                # A re-initialized state (recapture) binds new buffers.
                backend.init_cuda_graph_state(
                    4, 4, kv_indices_buf=torch.zeros(16, dtype=torch.int32)
                )
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIsNot(getattr(backend.forward_metadata, field), first)

    def test_dllm_graph_metadata_matches_paged_prefill_mode(self):
        for use_paged in (False, True):
            with self.subTest(use_paged=use_paged):
                backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
                backend.prefill_cuda_graph_metadata = {}
                backend.dllm_graph_ragged_wrappers = []
                backend.use_paged = use_paged
                backend._create_prefill_wrappers = lambda bs, use_custom_mask=False: [
                    object()
                ]
                backend._prepare_cuda_graph_metadata(
                    2, 8, ForwardMode.DLLM_EXTEND, None
                )
                self.assertEqual(backend.forward_metadata.use_ragged, not use_paged)

    def test_mla_replay_refreshes_shared_wrappers_until_the_state_is_reinitialized(
        self,
    ):
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                backend = mla.FlashInferMLAAttnBackend.__new__(
                    mla.FlashInferMLAAttnBackend
                )
                backend.decode_cuda_graph_metadata = {}
                backend.prefill_cuda_graph_metadata = {}
                backend.workspace_buffer = object()
                backend.device = "cpu"
                backend.q_indptr_decode = torch.arange(3, dtype=torch.int32)
                backend.kv_indptr = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_qo_indptr_cpu = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_kv_indptr_cpu = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_kv_len_arr_cpu = torch.zeros(2, dtype=torch.int32)
                _init_mla_graph_state(backend)

                def update_decode(lengths, *args, decode_wrapper, **kwargs):
                    if not kwargs["init_metadata_replay"]:
                        self.assertNotIsInstance(decode_wrapper.plan, partial)
                    decode_wrapper.lengths.copy_(lengths)

                def update_prefill(
                    indices, lengths, *args, prefill_wrapper_paged, **kwargs
                ):
                    prefill_wrapper_paged.lengths.copy_(lengths)

                backend.indices_updater_decode = SimpleNamespace(update=update_decode)
                backend.indices_updater_prefill = SimpleNamespace(update=update_prefill)
                lengths = torch.tensor([1, 1], dtype=torch.int64)
                batch = SimpleNamespace(
                    batch_size=2,
                    req_pool_indices=torch.arange(2),
                    seq_lens=lengths,
                    seq_lens_cpu=lengths,
                    seq_lens_sum=2,
                    positions=torch.arange(2),
                    forward_mode=mode,
                    spec_info=SimpleNamespace(
                        draft_token_num=1,
                        spec_input_type=mla.SpecInputType.EAGLE_VERIFY,
                    ),
                    ragged_verify_layout=None,
                    iteration_ids=None,
                )
                with (
                    patch.object(
                        mla,
                        "BatchMLAPagedAttentionWrapper",
                        side_effect=lambda *a, **k: SimpleNamespace(
                            lengths=torch.zeros(2, dtype=torch.int64), plan=Mock()
                        ),
                        create=True,
                    ) as wrapper_cls,
                    patch.object(mla, "update_local_kv_lens_for_dcp"),
                ):
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    field = "decode_wrapper" if mode.is_decode() else "prefill_wrapper"
                    first = getattr(backend.forward_metadata, field)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    lengths.copy_(torch.tensor([7, 11]))
                    batch.seq_lens_sum = 18
                    backend.init_forward_metadata_out_graph(batch)

                    torch.testing.assert_close(first.lengths, lengths)

                    # A re-initialized state plans a new wrapper on its buffers.
                    _init_mla_graph_state(backend)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    self.assertIsNot(getattr(backend.forward_metadata, field), first)
                    self.assertEqual(wrapper_cls.call_count, 2)
                    self.assertIs(
                        wrapper_cls.call_args.kwargs["kv_indices"],
                        backend.cuda_graph_kv_indices,
                    )


class TestTRTLLMMLAGraphMetadata(unittest.TestCase):
    @patch.object(
        trtllm_mla, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
    )
    def test_replay_updates_captured_storage_and_isolates_keys(self, _parallel):
        backend = trtllm_mla.TRTLLMMLABackend.__new__(trtllm_mla.TRTLLMMLABackend)
        backend.decode_cuda_graph_metadata = {}
        backend.decode_cuda_graph_kv_indices = torch.zeros((4, 4), dtype=torch.int32)
        backend.max_kv_len = 32
        backend.num_draft_tokens = 3
        backend._calc_padded_blocks = lambda _: 4
        backend.runner_ids = SimpleNamespace(
            is_translating=True,
            copy_page_table=lambda plan, out: out.copy_(plan[: out.shape[0]]),
        )
        captured = []
        for index, mode in enumerate(
            (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            )
        ):
            with self.subTest(mode=mode):
                lengths = torch.ones(2, dtype=torch.int64)
                backend._init_cuda_graph_metadata(2, mode, lengths.device)
                first = backend.forward_decode_metadata
                captured.append(first.seq_lens_k)
                backend._init_cuda_graph_metadata(2, mode, lengths.device)
                page_table = (
                    torch.arange(8, dtype=torch.int32).reshape(2, 4) + 8 * index
                )
                lengths.copy_(torch.tensor([7 + index, 11 + index]))
                batch = SimpleNamespace(
                    forward_mode=mode,
                    batch_size=2,
                    iteration_ids=page_table,
                    req_pool_indices=torch.tensor([0, 1]),
                    seq_lens=lengths,
                )
                backend.init_forward_metadata_out_graph(batch)
                backend.init_forward_metadata_in_graph(batch)

                expected = lengths.to(torch.int32)
                if mode.is_target_verify():
                    expected += backend.num_draft_tokens
                torch.testing.assert_close(first.seq_lens_k, expected)
                torch.testing.assert_close(first.block_kv_indices, page_table)

        lengths = torch.ones(4, dtype=torch.int64)
        backend._init_cuda_graph_metadata(4, ForwardMode.DECODE, lengths.device)
        captured.append(backend.forward_decode_metadata.seq_lens_k)
        self.assertEqual(len({buffer.data_ptr() for buffer in captured}), 4)
        backend._init_cuda_graph_metadata(2, ForwardMode.IDLE, lengths.device)
        self.assertEqual(
            backend.forward_decode_metadata.seq_lens_k.data_ptr(),
            captured[0].data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
