"""CUDA graph variants must retain the metadata storage replay refreshes."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.layers.attention import trtllm_mla_backend as trtllm_mla
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterPrefill,
    WrapperDispatch,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    _SPLIT_PREFIX_VARIANT,
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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

    def test_full_cg_prefill_uses_ragged_gate_conditions(self):
        def make_backend(**overrides):
            b = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
            defaults = dict(
                skip_prefill=False,
                flashinfer_kv_cache_dtype=torch.float8_e4m3fn,
                prefill_ragged_backend="fa2",
                dispatch_reason=None,
                is_multimodal=False,
                enable_mis=False,
                enable_deterministic=False,
                use_paged=False,
                prefill_uses_dequant_workspace=False,
            )
            defaults.update(overrides)
            for k, v in defaults.items():
                setattr(b, k, v)
            return b

        self.assertTrue(make_backend()._full_cg_prefill_uses_ragged())
        self.assertTrue(make_backend().supports_full_cuda_graph_split_prefix)
        self.assertTrue(
            make_backend(
                flashinfer_kv_cache_dtype=torch.float8_e5m2
            )._full_cg_prefill_uses_ragged()
        )
        for bad_kwargs in (
            dict(skip_prefill=True),
            dict(flashinfer_kv_cache_dtype=torch.bfloat16),
            dict(flashinfer_kv_cache_dtype=torch.float16),
            dict(prefill_ragged_backend="cutlass"),
            dict(prefill_ragged_backend="auto"),
            dict(dispatch_reason=WrapperDispatch.SLIDING_WINDOW),
            dict(dispatch_reason=WrapperDispatch.CROSS_ATTENTION),
            dict(is_multimodal=True),
            dict(enable_mis=True),
            dict(enable_deterministic=True),
            dict(use_paged=True),
            dict(prefill_uses_dequant_workspace=True),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                b = make_backend(**bad_kwargs)
                self.assertFalse(b._full_cg_prefill_uses_ragged())
                self.assertFalse(b.supports_full_cuda_graph_split_prefix)

    def test_full_cg_prefill_skip_paged_skips_paged_planning_and_rejects_swa(self):
        updater = FlashInferIndicesUpdaterPrefill.__new__(
            FlashInferIndicesUpdaterPrefill
        )
        updater.num_qo_heads = 4
        updater.num_kv_heads = 2
        updater.head_dim = 256
        updater.q_data_type = torch.bfloat16
        updater.data_type = torch.float8_e4m3fn
        updater.kv_indptr = [torch.zeros(5, dtype=torch.int32)]
        updater.qo_indptr = [torch.zeros(5, dtype=torch.int32)]
        updater.kv_last_page_len = torch.ones(4, dtype=torch.int32)
        updater._swa_kv_pool = None
        updater._swa_space = None
        updater.prefill_wrappers_ragged = [Mock()]
        updater.attn_backend = SimpleNamespace(
            runner_ids=SimpleNamespace(
                reads_are_translated=False, pack_read_stream=Mock()
            ),
            dq_paged_kernel_lens=None,
        )

        custom_ragged = Mock()
        paged = Mock()
        updater.update_single_wrapper(
            req_pool_indices=torch.arange(4, dtype=torch.int64),
            seq_lens=torch.tensor([16, 8, 0, 0], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([16, 8, 0, 0], dtype=torch.int64),
            seq_lens_sum=24,
            prefix_lens=torch.zeros(4, dtype=torch.int64),
            prefill_wrappers=[paged],
            use_ragged=True,
            encoder_lens=None,
            spec_info=None,
            ragged_wrappers=[custom_ragged],
            skip_paged=True,
            plan=None,
        )
        custom_ragged.begin_forward.assert_called_once()
        updater.prefill_wrappers_ragged[0].begin_forward.assert_not_called()
        paged.begin_forward.assert_not_called()
        updater.attn_backend.runner_ids.pack_read_stream.assert_not_called()
        torch.testing.assert_close(
            custom_ragged.begin_forward.call_args.args[0],
            torch.tensor([0, 16, 24, 24, 24], dtype=torch.int32),
        )

        # Sliding-window and cross-attention planners must reject split-prefix args.
        for fn in (updater.update_sliding_window, updater.update_cross_attention):
            for extra in (dict(ragged_wrappers=[custom_ragged]), dict(skip_paged=True)):
                with self.subTest(fn=fn.__name__, extra=extra):
                    with self.assertRaises(ValueError):
                        fn(
                            req_pool_indices=torch.arange(2),
                            seq_lens=torch.tensor([4, 4]),
                            seq_lens_cpu=torch.tensor([4, 4]),
                            seq_lens_sum=8,
                            prefix_lens=torch.zeros(2, dtype=torch.int64),
                            prefill_wrappers=[paged, paged],
                            use_ragged=True,
                            encoder_lens=None,
                            spec_info=None,
                            plan=None,
                            **extra,
                        )

    def test_split_prefix_variant_shape_key_respects_local_and_dp_prefix(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_chunked_prefix = False
        runner._capture_split_prefix_variant = True

        fresh = SimpleNamespace(
            extend_prefix_lens_cpu=[0, 0],
            dp_prefill_cuda_graph_max_prefix_len=0,
        )
        self.assertEqual(
            runner._shape_key(64, fresh), ShapeKey(size=64, variant_label=None)
        )

        local_prefixed = SimpleNamespace(
            extend_prefix_lens_cpu=[0, 32],
            dp_prefill_cuda_graph_max_prefix_len=0,
        )
        self.assertEqual(
            runner._shape_key(64, local_prefixed),
            ShapeKey(size=64, variant_label=_SPLIT_PREFIX_VARIANT),
        )

        # Even if this DP rank is fresh, a peer DP rank with a prefix forces
        # the prefixed variant so all ranks stay in collective lockstep.
        dp_prefixed = SimpleNamespace(
            extend_prefix_lens_cpu=[0, 0],
            dp_prefill_cuda_graph_max_prefix_len=128,
        )
        self.assertEqual(
            runner._shape_key(64, dp_prefixed),
            ShapeKey(size=64, variant_label=_SPLIT_PREFIX_VARIANT),
        )

    def test_init_cuda_graph_state_preserves_full_cg_prefill_wrappers(self):
        backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
        backend.decode_cuda_graph_metadata = {}
        backend.prefill_cuda_graph_metadata = {}
        backend.draft_extend_cuda_graph_metadata = {}
        paged = [object()]
        ragged = [object()]
        backend.full_cg_prefill_wrappers = paged
        backend.full_cg_prefill_ragged_wrappers = ragged
        backend.num_wrappers = 1
        backend.max_kv_len = 4
        backend.skip_prefill = True
        backend.use_sliding_window_kv_pool = False
        backend.init_cuda_graph_state(
            4, 4, kv_indices_buf=torch.zeros(16, dtype=torch.int32)
        )
        self.assertIs(backend.full_cg_prefill_wrappers, paged)
        self.assertIs(backend.full_cg_prefill_ragged_wrappers, ragged)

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
