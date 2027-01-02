"""CUDA graph variants must retain the metadata storage replay refreshes."""

import unittest
from functools import partial
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_backend as fi
from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.layers.attention import trtllm_mla_backend as trtllm_mla
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _init_mla_graph_state(backend):
    backend.init_cuda_graph_state(
        2, 2, kv_indices_buf=torch.zeros(32, dtype=torch.int32)
    )


class TestFlashInferCudaGraphMetadataReuse(CustomTestCase):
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
        """Deterministic replay must not introduce a KV merge as the prefix grows."""
        runner = Mock(device="cpu", sliding_window_size=None, is_draft_worker=False)
        # Short contexts disable split-KV for decode even without determinism.
        runner.req_to_token_pool = SimpleNamespace(size=1, row_width=128)
        runner.token_to_kv_pool.layer_router.sub_pool.return_value = None
        runner.token_to_kv_pool_allocator.get_kvcache.return_value = (
            runner.token_to_kv_pool
        )
        runner.model_config.hf_config.architectures = []
        runner.model_config.is_encoder_decoder = False
        runner.model_config.num_attention_heads = 8
        runner.model_config.get_max_num_attention_heads.return_value = 8
        runner.model_config.get_num_kv_heads.return_value = 2

        def plan(
            qo, kv, *args, fixed_split_size=None, disable_split_kv=False, **kwargs
        ):
            plans.append((qo.tolist(), kv.tolist(), fixed_split_size, disable_split_kv))

        wrapper = SimpleNamespace(begin_forward=plan)
        for deterministic, use_paged in product((False, True), repeat=2):
            with (
                self.subTest(deterministic=deterministic, use_paged=use_paged),
                published_topology(enable_deterministic_inference=deterministic),
                envs.SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE.override(64),
                envs.SGLANG_FLASHINFER_USE_PAGED.override(use_paged),
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.override(1),
                patch.object(
                    fi.DllmConfig,
                    "from_server_args",
                    return_value=SimpleNamespace(block_size=4),
                ),
                patch.multiple(
                    fi,
                    create=True,
                    get_buffer=Mock(),
                    should_use_tensor_core=Mock(return_value=True),
                    BatchDecodeWithPagedKVCacheWrapper=Mock(),
                    BatchPrefillWithPagedKVCacheWrapper=Mock(),
                    BatchPrefillWithRaggedKVCacheWrapper=Mock(return_value=wrapper),
                ),
            ):
                plans = []
                backend = FlashInferAttnBackend(runner)
                backend.prefill_cuda_graph_metadata[1] = [wrapper]
                for capture, length in ((True, 4), (False, 100)):
                    batch = ForwardBatch(
                        forward_mode=ForwardMode.DLLM_EXTEND,
                        batch_size=1,
                        input_ids=torch.arange(4),
                        req_pool_indices=torch.tensor([0]),
                        seq_lens=torch.tensor([length]),
                        seq_lens_sum=length,
                        positions=torch.arange(4),
                        out_cache_loc=None,
                    )
                    backend.init_forward_metadata_out_graph(batch, in_capture=capture)
                # Ragged mode plans the current block and the paged prefix separately.
                kv_lens = (4, 100) if use_paged else (4, 0, 4, 96)
                self.assertEqual(
                    plans, [([0, 4], [0, n], None, deterministic) for n in kv_lens]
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
