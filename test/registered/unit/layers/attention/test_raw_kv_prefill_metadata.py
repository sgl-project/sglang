import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.model_executor.cuda_graph_buffer_registry import (  # noqa: E402
    build_prefill_registry,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.prefill_only import sdpa_causal_attention  # noqa: E402
from sglang.srt.model_executor.runner_utils.buffers import (  # noqa: E402
    PrefillInputBuffers,
)
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _batch(lengths, *, padded_tokens=None):
    tokens = sum(lengths)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(lengths),
        input_ids=torch.zeros(tokens, dtype=torch.int64),
        req_pool_indices=torch.arange(1, 1 + len(lengths)),
        seq_lens=torch.tensor(lengths),
        out_cache_loc=None,
        seq_lens_sum=tokens,
        seq_lens_cpu=torch.tensor(lengths),
        extend_num_tokens=tokens,
        extend_seq_lens=torch.tensor(lengths),
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=[0] * len(lengths),
        positions=torch.zeros(padded_tokens or tokens, dtype=torch.int64),
    )


class TestRawKVPrefillMetadata(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
        self.backend.fa_skip_kv_cache = True
        self.backend.req_to_token = None
        self.backend.full_cg_prefill_metadata = None
        self.backend.page_size = 4
        self.backend.max_kv_len = 32

    def test_eager_requires_uncached_prefill(self):
        batch = _batch([3, 5])
        self.backend.init_forward_metadata(batch)
        metadata = self.backend.forward_metadata
        self.assertIsNone(metadata.page_table)
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 3, 8])
        self.assertEqual(metadata.max_seq_len_q, 5)

        batch.extend_prefix_lens_cpu = [0, 1]
        with self.assertRaisesRegex(RuntimeError, "cached or encoder"):
            self.backend.init_forward_metadata(batch)

    def test_full_graph_refills_boundaries_without_a_page_table(self):
        capture = _batch([5, 3])
        self.backend.init_forward_metadata_out_graph(capture, in_capture=True)
        metadata = self.backend.forward_metadata
        boundaries = metadata.cu_seqlens_q.data_ptr()
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 5, 8])

        self.backend.init_forward_metadata_out_graph(_batch([2, 6]))
        self.assertIs(metadata, self.backend.forward_metadata)
        self.assertEqual(metadata.cu_seqlens_q.data_ptr(), boundaries)
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 2, 8])
        self.assertIsNone(metadata.page_table)

        capture.forward_mode = ForwardMode.DECODE
        with self.assertRaisesRegex(RuntimeError, "requires a prefill"):
            self.backend.init_forward_metadata_out_graph(capture)

    def test_mlp_sync_padding_keeps_cache_locations_absent(self):
        batch = _batch([2, 3])
        batch._pad_inputs_to_size(
            SimpleNamespace(attn_backend=self.backend), num_tokens=8, bs=2
        )
        self.assertIsNone(batch.out_cache_loc)
        self.assertEqual(batch.input_ids.tolist(), [0] * 8)
        self.assertEqual(batch.extend_seq_lens.tolist(), [2, 3])

    def test_graph_buffers_without_slots_still_copy_token_inputs(self):
        buffers = PrefillInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=2,
            max_num_tokens=8,
            cache_loc_dtype=None,
            is_multimodal=False,
            hidden_size=8,
            dtype=torch.float32,
            enable_mamba_track=False,
        )
        registry = build_prefill_registry(
            device=torch.device("cpu"),
            max_bs=2,
            max_num_token=8,
            cache_loc_dtype=None,
            share_pool=False,
            source=buffers,
        )
        self.assertIsNone(buffers.out_cache_loc)
        self.assertFalse(registry.has_slot("out_cache_loc"))
        self.assertIs(registry.get_slot("input_ids").buffer, buffers.input_ids)

    def test_piecewise_padding_stays_out_of_real_sequence_attention(self):
        batch = _batch([2, 3], padded_tokens=8)
        self.backend.init_forward_metadata(batch)
        self.backend.use_mla = False
        self.backend.fa_impl_ver = 3
        self.backend.num_splits = 1
        self.backend.local_attn_builder = None
        self.backend.topk = 0
        self.backend.kv_cache_dtype_str = "auto"
        self.backend.kv_cache_is_mxfp8 = False
        self.backend.use_sliding_window_kv_pool = False
        self.backend.is_prefill_aware_swa = False

        def varlen_attention(
            *, q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, **kw
        ):
            self.assertEqual(cu_seqlens_q.tolist(), [0, 2, 5, 8])
            self.assertEqual(cu_seqlens_q.tolist(), cu_seqlens_k.tolist())
            lengths = cu_seqlens_q.diff().tolist()
            return sdpa_causal_attention(q, k, v, lengths, softmax_scale)

        rng = torch.Generator().manual_seed(314)
        q, k, v = [torch.randn(8, 1, 8, generator=rng) for _ in range(3)]
        with (
            get_context().override_server_args(),
            patch.object(
                self.backend, "flash_attn_varlen_func", side_effect=varlen_attention
            ),
        ):
            layer = RadixAttention(1, 8, 8**-0.5, num_kv_heads=1, layer_id=0)
            output = self.backend.forward_extend(q, k, v, layer, batch)
        expected = sdpa_causal_attention(q[:5], k[:5], v[:5], [2, 3], layer.scaling)
        torch.testing.assert_close(output[:5], expected.view(5, 8))


if __name__ == "__main__":
    unittest.main()
