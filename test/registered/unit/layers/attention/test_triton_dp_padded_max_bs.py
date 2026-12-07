"""Triton backend buffers cover the DP-attention padded batch size when the
request pool size is not a multiple of attn_tp_size (#55875)."""

import unittest
from types import SimpleNamespace

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    TritonMultiStepDraftBackend,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_POOL_SIZE = 481
_PADDED_BS = 482


def _runner(sliding_window_size=8):
    model_config = SimpleNamespace(
        attention_arch=None,
        is_encoder_decoder=False,
        head_dim=16,
        v_head_dim=16,
        swa_v_head_dim=16,
        hf_config=PretrainedConfig(architectures=["LlamaForCausalLM"]),
        linear_attn_registry_result=None,
        get_max_num_attention_heads=lambda: 4,
        get_num_kv_heads=lambda *_: 2,
    )
    req_to_token_pool = SimpleNamespace(
        size=_POOL_SIZE,
        row_width=16,
        req_to_token=torch.zeros((_POOL_SIZE + 1, 16), dtype=torch.int32),
    )
    token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(sub_pool=lambda _name: None),
        start_layer=0,
        get_value_buffer=lambda _layer_id: torch.zeros((1, 2, 16)),
    )
    return SimpleNamespace(
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool=token_to_kv_pool,
        token_to_kv_pool_allocator=None,
        model_config=model_config,
        sliding_window_size=sliding_window_size,
        page_size=1,
        runner_ids=SimpleNamespace(
            is_translating=False, window_sub_pools=(), window_storage="swa"
        ),
        decode_num_tokens_per_req=lambda: 1,
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        device="cpu",
        gpu_id=0,
        kv_cache_dtype=torch.float16,
        server_args=SimpleNamespace(speculative_draft_window_size=None),
    )


class TestTritonDpPaddedMaxBs(unittest.TestCase):
    def setUp(self):
        context = get_context().override_server_args()
        context.install()
        self.addCleanup(context.restore)
        # DP attention with attn_tp_size=2 pads the batch to a multiple of 2.
        parallel = get_parallel().override(
            tp_size=4,
            attn_tp_size=2,
            attn_dp_size=2,
            moe_tp_size=4,
            attn_dp_enabled=True,
            num_dp_ranks=2,
        )
        parallel.__enter__()
        self.addCleanup(parallel.__exit__, None, None, None)

    def test_indptr_buffers_cover_padded_batch(self):
        backend = TritonAttnBackend(_runner())

        self.assertEqual(backend.max_bs, _PADDED_BS)
        for buf in (
            backend.kv_indptr,
            backend.window_kv_indptr["swa"],
            backend.qo_indptr,
            backend.mask_indptr,
        ):
            self.assertEqual(buf.shape[0], _PADDED_BS + 1)

    def test_update_decode_kv_buffers_at_padded_batch(self):
        backend = TritonAttnBackend(_runner(sliding_window_size=None))
        backend.cuda_graph_kv_indices = torch.zeros(3 * _PADDED_BS, dtype=torch.int64)
        backend.runner_ids = SimpleNamespace(pack_read_stream=lambda *_, **__: None)

        seq_lens = torch.full((_PADDED_BS,), 3, dtype=torch.int32)
        req_pool_indices = torch.zeros(_PADDED_BS, dtype=torch.int64)
        kv_indptr, _ = backend._update_decode_kv_buffers(
            None, _PADDED_BS, seq_lens, req_pool_indices
        )
        self.assertEqual(kv_indptr.shape[0], _PADDED_BS + 1)
        self.assertEqual(int(kv_indptr[-1]), 3 * _PADDED_BS)

    def test_multi_step_draft_buffers_cover_padded_batch_times_topk(self):
        topk = 2
        backend = TritonMultiStepDraftBackend(_runner(), topk, 2)

        self.assertEqual(backend.kv_indptr.shape, (2, _PADDED_BS * topk + 1))
        self.assertEqual(backend.window_kv_indptr.shape, (2, _PADDED_BS * topk + 1))


if __name__ == "__main__":
    unittest.main()
