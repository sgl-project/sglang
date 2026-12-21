"""CUDA graph variants must retain the metadata storage replay refreshes."""

import contextlib
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_backend as fi
from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.layers.attention import trtllm_mla_backend as trtllm_mla
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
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


class TestFlashInferCascadeWarmup(CustomTestCase):
    def _construct_backend(
        self,
        *,
        skip_prefill=False,
        use_paged=False,
        enable_mis=False,
        deterministic=False,
        flashinfer_available=True,
        dtype=torch.bfloat16,
        num_heads=8,
        head_dim=128,
        attn_tp_size=1,
        backend_cls=FlashInferAttnBackend,
    ):
        model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(row_width=8, size=4),
            token_to_kv_pool=SimpleNamespace(
                get_kv_cache_quant_method=lambda: SimpleNamespace(
                    resolve_attention_access=lambda *_: None
                )
            ),
            runner_ids=object(),
            server_args=object(),
            prefill_attention_backend_str="fa2",
            decode_attention_backend_str="fa2",
            kv_cache_dtype=torch.float16,
            model_config=SimpleNamespace(
                num_attention_heads=num_heads,
                head_dim=head_dim,
                v_head_dim=head_dim,
                is_multimodal=False,
                is_encoder_decoder=False,
                hf_config=SimpleNamespace(architectures=[]),
                get_num_kv_heads=lambda *_: 8,
            ),
            page_size=16,
            sliding_window_size=None,
            device="cpu",
            dtype=dtype,
        )

        with contextlib.ExitStack() as stack:
            stack.enter_context(fi.envs.SGLANG_FLASHINFER_USE_PAGED.override(use_paged))
            stack.enter_context(
                patch.object(fi, "resolve_window_kv_pool", return_value=None)
            )
            stack.enter_context(
                patch.object(fi, "resolve_window_id_space", return_value=None)
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_mis=enable_mis),
                        deterministic=SimpleNamespace(
                            enable_deterministic_inference=deterministic
                        ),
                    ),
                )
            )
            stack.enter_context(
                patch.object(fi.DllmConfig, "from_server_args", return_value=None)
            )
            stack.enter_context(
                patch.object(fi, "should_use_tensor_core", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        attn_tp_size=attn_tp_size, attn_dcp_size=1
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_buffer",
                    return_value=torch.empty(1, dtype=torch.uint8),
                )
            )
            stack.enter_context(
                patch.object(fi, "get_cuda_graph_max_batch_size", return_value=1)
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_platform",
                    return_value=SimpleNamespace(is_sm100=False),
                )
            )
            for name in (
                "BatchDecodeWithPagedKVCacheWrapper",
                "BatchPrefillWithPagedKVCacheWrapper",
                "BatchPrefillWithRaggedKVCacheWrapper",
                "FlashInferIndicesUpdaterPrefill",
                "FlashInferIndicesUpdaterDecode",
            ):
                stack.enter_context(
                    patch.object(fi, name, create=True, return_value=object())
                )
            stack.enter_context(
                patch.object(
                    fi, "is_flashinfer_available", return_value=flashinfer_available
                )
            )
            merge_state = stack.enter_context(
                patch.object(fi, "_safe_merge_state", create=True, return_value=None)
            )
            backend = backend_cls(model_runner, skip_prefill=skip_prefill)
        return backend, merge_state

    def test_init_warms_cascade_with_the_model_shape_and_dtype(self):
        """Startup loads cascade before the first prefixed extend can need it."""
        _, merge_state = self._construct_backend(
            dtype=torch.bfloat16,
            num_heads=16,
            head_dim=128,
            attn_tp_size=2,
        )

        merge_state.assert_called_once()
        v_a, s_a, v_b, s_b = merge_state.call_args.args
        self.assertEqual(tuple(v_a.shape), (1, 8, 128))
        self.assertEqual(v_a.dtype, torch.bfloat16)
        self.assertEqual(tuple(s_a.shape), (1, 8))
        self.assertEqual(s_a.dtype, torch.float32)
        self.assertIs(v_a, v_b)
        self.assertIs(s_a, s_b)

    def test_init_skips_cascade_when_merge_state_is_unreachable(self):
        """Unsupported paths must not pay to compile a module they never call."""

        class _NoCascadeBackend(FlashInferAttnBackend):
            uses_cascade_merge_state = False

        cases = {
            "skip_prefill": {"skip_prefill": True},
            "paged": {"use_paged": True},
            "multi_item_scoring": {"enable_mis": True},
            "deterministic": {"deterministic": True},
            "flashinfer_unavailable": {"flashinfer_available": False},
            "unsupported_dtype": {"dtype": torch.float32},
            "no_heads": {"num_heads": 0},
            # At head_dim=128 and 16-bit values, FlashInfer allows 64 heads.
            "triton_fallback": {"num_heads": 65},
            "subclass_without_cascade": {"backend_cls": _NoCascadeBackend},
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                _, merge_state = self._construct_backend(**overrides)
                merge_state.assert_not_called()

    def test_trtllm_mha_opts_out_of_cascade_warmup(self):
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

        self.assertFalse(TRTLLMHAAttnBackend.uses_cascade_merge_state)


if __name__ == "__main__":
    unittest.main()
