"""Unit tests for TritonAttnBackend bidirectional custom_mask causal routing."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RecordingTritonExtendBackend(TritonAttnBackend):
    def _forward_extend_kernel(self, layer, *args, **kwargs):
        # args layout in TritonAttnBackend.forward_extend:
        # (q, k, v, o, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices,
        #  custom_mask, causal, mask_indptr, ...)
        self.recorded_custom_mask = args[9]
        self.recorded_causal = args[10]


def _make_backend(*, custom_mask, bidirectional: bool, sliding_only: bool):
    backend = _RecordingTritonExtendBackend.__new__(_RecordingTritonExtendBackend)
    backend.device = torch.device("cpu")
    backend.dcp_size = 1
    backend.enable_deterministic = False
    backend.use_dense_fp8_chunked_prefill = False
    backend.allow_bidirectional_attention_in_extend = False
    backend.page_size = 1
    backend.use_sliding_window_kv_pool = False
    backend.window_write_sub_pools = ()
    backend.dllm_attention = None
    backend.draft_bf16_dot = False
    backend.use_verify_gfx115 = False
    backend.verify_mla_draft_fwd = None
    backend.use_verify_shared_kv = False
    backend.use_verify_splitkv = False

    layer_kv = SimpleNamespace(
        key=lambda: torch.zeros((1, 1, 4)),
        value=lambda: torch.zeros((1, 1, 4)),
    )
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _layer_id: layer_kv,
            route=lambda _layer_id: SimpleNamespace(sub_pool="full"),
        )
    )
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=4,
        num_kv_splits=None,
        kv_indptr=torch.zeros(2, dtype=torch.int32),
        kv_indices=torch.zeros(1, dtype=torch.int64),
        qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
        custom_mask=custom_mask,
        mask_indptr=(
            torch.tensor([0, 16], dtype=torch.int64)
            if custom_mask is not None
            else None
        ),
        custom_mask_sliding_layers_only=sliding_only,
        custom_mask_bidirectional=bidirectional,
    )
    return backend


def _make_layer(sliding_window_size: int = -1):
    return SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=1,
        k_scale=None,
        v_scale=None,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=sliding_window_size,
        scaling=0.5,
        xai_temperature_len=None,
    )


def _make_forward_batch(mode: ForwardMode = ForwardMode.EXTEND):
    return SimpleNamespace(
        batch_size=1,
        forward_mode=mode,
        mha_one_shot=False,
        extend_seq_lens_cpu=[4],
    )


class TestTritonBackendBidirectionalMask(CustomTestCase):
    def test_bidirectional_custom_mask_sets_non_causal(self):
        mask = torch.ones(16, dtype=torch.bool)
        backend = _make_backend(
            custom_mask=mask, bidirectional=True, sliding_only=False
        )
        q = torch.zeros((4, 4))
        backend.forward_extend(
            q, q, q, _make_layer(-1), _make_forward_batch(), save_kv_cache=False
        )
        self.assertIs(backend.recorded_custom_mask, mask)
        self.assertFalse(backend.recorded_causal)

    def test_sliding_only_mask_keeps_full_layers_causal(self):
        mask = torch.ones(16, dtype=torch.bool)
        backend = _make_backend(custom_mask=mask, bidirectional=True, sliding_only=True)
        q = torch.zeros((4, 4))

        # Full-attention layer skips sliding-only mask and remains causal
        backend.forward_extend(
            q, q, q, _make_layer(-1), _make_forward_batch(), save_kv_cache=False
        )
        self.assertIsNone(backend.recorded_custom_mask)
        self.assertTrue(backend.recorded_causal)

        # Sliding-window layer receives bidirectional mask and disables causal clipping
        backend.forward_metadata.windows["full"] = SimpleNamespace(
            kv_indptr=torch.zeros(2, dtype=torch.int32),
            kv_indices=torch.zeros(4, dtype=torch.int64),
            kv_offsets=torch.zeros(1, dtype=torch.int32),
        )
        backend.forward_extend(
            q, q, q, _make_layer(8), _make_forward_batch(), save_kv_cache=False
        )
        self.assertIs(backend.recorded_custom_mask, mask)
        self.assertFalse(backend.recorded_causal)

    def test_speculative_tree_mask_keeps_causal_loop_bound(self):
        mask = torch.ones(16, dtype=torch.bool)
        backend = _make_backend(
            custom_mask=mask, bidirectional=False, sliding_only=False
        )
        q = torch.zeros((4, 4))
        backend.forward_extend(
            q, q, q, _make_layer(-1), _make_forward_batch(), save_kv_cache=False
        )
        self.assertIs(backend.recorded_custom_mask, mask)
        self.assertTrue(backend.recorded_causal)

    def test_no_custom_mask_keeps_causal(self):
        backend = _make_backend(
            custom_mask=None, bidirectional=True, sliding_only=False
        )
        q = torch.zeros((4, 4))
        backend.forward_extend(
            q, q, q, _make_layer(-1), _make_forward_batch(), save_kv_cache=False
        )
        self.assertIsNone(backend.recorded_custom_mask)
        self.assertTrue(backend.recorded_causal)


if __name__ == "__main__":
    unittest.main()
