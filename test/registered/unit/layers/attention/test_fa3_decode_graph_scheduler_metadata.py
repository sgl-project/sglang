"""FA3 decode CUDA graphs must size scheduler_metadata for the static page-table
width the kernel sees, including when live max_seq_len_k is 1.
"""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as flashattention_module
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import spec_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# row_width is not divisible by page_size, so max_kv_len (500) differs from the
# kernel-facing capacity page_table.shape[1] * page_size (512).
_ROW_WIDTH = 500
_PAGE_SIZE = 16
_STATIC_MAX_SEQLEN_K = 512
_SPLITKV_THRESHOLD = 512


def _fake_attention_module(name, get_scheduler_metadata=None):
    module = ModuleType(name)
    module.flash_attn_varlen_func = lambda: None
    module.flash_attn_with_kvcache = lambda: None
    if get_scheduler_metadata is not None:
        module.get_scheduler_metadata = get_scheduler_metadata
    return module


def _cpu_normal_decode_set_metadata(
    cache_seqlens_int32,
    cu_seqlens_k,
    page_table,
    req_to_token,
    req_pool_indices,
    max_seq_pages,
    seq_lens,
    seq_len_delta,
    page_size,
    swa_page_table=None,
    full_to_swa_index_mapping=None,
    skip_page_table=False,
    **_kwargs,
):
    cache_seqlens_int32.copy_((seq_lens + seq_len_delta).to(torch.int32))
    cu_seqlens_k[0] = 0
    cu_seqlens_k[1:].copy_(torch.cumsum(cache_seqlens_int32, dim=0))
    if skip_page_table:
        return
    pages = min(max_seq_pages, page_table.shape[1])
    page_table[:, :pages].zero_()


class _SchedulerMetadataRecorder:
    """Stand-in for FA3 get_scheduler_metadata.

    Encodes the max_seqlen_k it received in element 0 and uses the SplitKV
    layout (semaphore + 4 vectors) only when that width is at least the
    static page-table capacity.
    """

    def __init__(self):
        self.max_seqlen_k_values = []

    def __call__(self, *, batch_size, max_seqlen_k, **_kwargs):
        self.max_seqlen_k_values.append(int(max_seqlen_k))
        rounded = ((batch_size + 3) // 4) * 4
        size = 1 + 4 * rounded if max_seqlen_k >= _SPLITKV_THRESHOLD else 4 * rounded
        metadata = torch.zeros(size, dtype=torch.int32)
        metadata[0] = int(max_seqlen_k)
        return metadata


def _model_runner(*, page_size, row_width):
    return SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_frozen_kv_mtp=lambda: False),
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            is_local_attention_model=False,
            context_len=row_width,
            attention_arch=AttentionArch.MHA,
            head_dim=64,
            hf_config=SimpleNamespace(sample_from_anchor=False),
            hf_text_config=SimpleNamespace(
                num_attention_heads=32, attn_logit_softcapping=None
            ),
            get_num_kv_heads=lambda _tp_size: 8,
        ),
        device="cpu",
        req_to_token_pool=SimpleNamespace(
            row_width=row_width,
            size=4,
            req_to_token=torch.arange(4 * row_width, dtype=torch.int32).view(
                4, row_width
            ),
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(routes_to=lambda _kind: False)
        ),
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=page_size,
        sliding_window_size=None,
        runner_ids=SimpleNamespace(is_translating=False, reads_are_translated=False),
        attention_chunk_size=None,
        prefill_aware_swa=False,
        server_args=SimpleNamespace(),
    )


def _decode_batch(*, seq_len, publish_cpu_lens):
    seq_lens = torch.tensor([seq_len], dtype=torch.int64)
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=1,
        input_ids=torch.zeros(1, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=seq_lens,
        out_cache_loc=torch.zeros(1, dtype=torch.int64),
        seq_lens_sum=seq_len,
        seq_lens_cpu=seq_lens.clone() if publish_cpu_lens else None,
        positions=torch.zeros(1, dtype=torch.int64),
        encoder_lens=None,
        spec_info=None,
        ragged_verify_layout=None,
    )


def _extend_batch(*, seq_len):
    seq_lens = torch.tensor([seq_len], dtype=torch.int64)
    extend_lens = torch.tensor([seq_len], dtype=torch.int64)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(seq_len, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=seq_lens,
        out_cache_loc=torch.arange(seq_len, dtype=torch.int64),
        seq_lens_sum=seq_len,
        seq_lens_cpu=seq_lens.clone(),
        positions=torch.arange(seq_len, dtype=torch.int64),
        encoder_lens=None,
        spec_info=None,
        extend_seq_lens=extend_lens,
        extend_seq_lens_cpu=extend_lens.tolist(),
        extend_prefix_lens_cpu=[0],
        ragged_verify_layout=None,
    )


class TestFa3DecodeGraphSchedulerMetadata(CustomTestCase):
    def _backend_patches(self, recorder):
        spec = SimpleNamespace(
            speculative_algorithm=None,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
        parallel = SimpleNamespace(
            attn_cp_size=1,
            attn_tp_size=1,
            enable_prefill_cp=False,
            attn_dp_enabled=False,
        )
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        modules = {
            "sgl_fa3": _fake_attention_module(
                "sgl_fa3", get_scheduler_metadata=recorder
            ),
            "sglang.kernels.ops.attention.flash_attention_v4": _fake_attention_module(
                "sglang.kernels.ops.attention.flash_attention_v4"
            ),
        }
        return (
            patch.dict(sys.modules, modules),
            patch.object(flashattention_module, "get_spec", return_value=spec),
            patch.object(spec_utils, "get_spec", return_value=spec),
            patch.object(flashattention_module, "get_parallel", return_value=parallel),
            patch.object(flashattention_module, "get_exec", return_value=execution),
            patch.object(
                flashattention_module,
                "get_model",
                return_value=SimpleNamespace(is_embedding=False),
            ),
            patch.object(
                flashattention_module,
                "get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=-1, prefill_only_disable_kv_cache=False
                ),
            ),
            patch.object(
                flashattention_module,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
            patch.object(flashattention_module, "get_kv_shard_pool", return_value=None),
            patch.object(
                flashattention_module, "get_device_capability", return_value=(8, 9)
            ),
            patch.object(
                flashattention_module,
                "normal_decode_set_metadata",
                side_effect=_cpu_normal_decode_set_metadata,
            ),
        )

    def _make_backend(self, recorder, *, fa_impl_ver, page_size, row_width):
        patches = self._backend_patches(recorder)
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return FlashAttentionBackend(
            _model_runner(page_size=page_size, row_width=row_width),
            fa_impl_ver=fa_impl_ver,
        )

    def _static_page_table_capacity(self, metadata, page_size):
        return metadata.page_table.shape[1] * page_size

    def test_fa3_decode_graph_capture_uses_static_page_table_width(self):
        recorder = _SchedulerMetadataRecorder()
        backend = self._make_backend(
            recorder, fa_impl_ver=3, page_size=_PAGE_SIZE, row_width=_ROW_WIDTH
        )
        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
        forward_batch = _decode_batch(seq_len=1, publish_cpu_lens=True)

        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

        metadata = backend.forward_metadata
        capacity = self._static_page_table_capacity(metadata, backend.page_size)
        self.assertEqual(metadata.max_seq_len_k, 1)
        self.assertEqual(capacity, _STATIC_MAX_SEQLEN_K)
        self.assertNotEqual(capacity, backend.max_kv_len)
        self.assertIsNotNone(metadata.scheduler_metadata)
        self.assertEqual(int(metadata.scheduler_metadata[0].item()), capacity)
        self.assertEqual(metadata.scheduler_metadata.numel(), 1 + 4 * 4)
        self.assertEqual(recorder.max_seqlen_k_values[-1], capacity)

    def test_fa3_decode_graph_replay_uses_static_page_table_width(self):
        recorder = _SchedulerMetadataRecorder()
        backend = self._make_backend(
            recorder, fa_impl_ver=3, page_size=_PAGE_SIZE, row_width=_ROW_WIDTH
        )
        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
        capture_batch = _decode_batch(seq_len=1, publish_cpu_lens=True)
        backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
        captured = backend.forward_metadata.scheduler_metadata.clone()

        backend.needs_cpu_seq_lens = True
        replay_batch = _decode_batch(seq_len=1, publish_cpu_lens=True)
        backend.init_forward_metadata_out_graph(replay_batch, in_capture=False)

        metadata = backend.forward_metadata
        capacity = self._static_page_table_capacity(metadata, backend.page_size)
        self.assertEqual(metadata.max_seq_len_k, 1)
        self.assertEqual(int(metadata.scheduler_metadata[0].item()), capacity)
        self.assertEqual(metadata.scheduler_metadata.numel(), captured.numel())
        self.assertEqual(recorder.max_seqlen_k_values[-1], capacity)

        backend.needs_cpu_seq_lens = False
        sync_free_batch = _decode_batch(seq_len=8, publish_cpu_lens=True)
        backend.init_forward_metadata_out_graph(sync_free_batch, in_capture=False)
        metadata = backend.forward_metadata
        self.assertEqual(int(metadata.scheduler_metadata[0].item()), capacity)
        self.assertEqual(recorder.max_seqlen_k_values[-1], capacity)

    def test_fa4_decode_graph_does_not_precompute_scheduler_metadata(self):
        recorder = _SchedulerMetadataRecorder()
        backend = self._make_backend(
            recorder, fa_impl_ver=4, page_size=_PAGE_SIZE, row_width=_ROW_WIDTH
        )
        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
        forward_batch = _decode_batch(seq_len=1, publish_cpu_lens=True)

        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
        self.assertIsNone(backend.forward_metadata.scheduler_metadata)
        backend.init_forward_metadata_out_graph(forward_batch, in_capture=False)
        self.assertIsNone(backend.forward_metadata.scheduler_metadata)
        self.assertEqual(recorder.max_seqlen_k_values, [])

    def test_fa3_eager_decode_keeps_live_page_table_width(self):
        recorder = _SchedulerMetadataRecorder()
        backend = self._make_backend(recorder, fa_impl_ver=3, page_size=1, row_width=16)
        live_seq_len = 3
        backend.init_forward_metadata(
            _decode_batch(seq_len=live_seq_len, publish_cpu_lens=True)
        )

        metadata = backend.forward_metadata
        self.assertEqual(metadata.max_seq_len_k, live_seq_len)
        self.assertEqual(metadata.page_table.shape[1], live_seq_len)
        self.assertEqual(
            int(metadata.scheduler_metadata[0].item()),
            metadata.page_table.shape[1] * backend.page_size,
        )

    def test_fa3_prefill_does_not_precompute_scheduler_metadata(self):
        recorder = _SchedulerMetadataRecorder()
        backend = self._make_backend(recorder, fa_impl_ver=3, page_size=1, row_width=16)
        backend.init_forward_metadata(_extend_batch(seq_len=4))

        self.assertIsNone(backend.forward_metadata.scheduler_metadata)
        self.assertEqual(recorder.max_seqlen_k_values, [])

        backend.init_cuda_graph_state(max_bs=1, max_num_tokens=4)
        backend.init_forward_metadata_out_graph(
            _extend_batch(seq_len=4), in_capture=True
        )
        self.assertIsNone(
            getattr(backend.full_cg_prefill_metadata, "scheduler_metadata", None)
        )
        self.assertEqual(recorder.max_seqlen_k_values, [])


if __name__ == "__main__":
    unittest.main()
