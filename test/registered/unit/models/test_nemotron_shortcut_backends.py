"""Nemotron Shortcut logit-space routing and SDSA index-key sidecar invariants."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import sdsa_backend  # noqa: E402
from sglang.srt.layers.attention.trtllm_mha_backend import (  # noqa: E402
    TRTLLMHAAttnBackend,
)
from sglang.srt.mem_cache.sdsa_kv_pool import (  # noqa: E402
    SdsaTokenToKVPool,
    index_key_pool_info,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models.nemotron_shortcut import route_logit_space  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLogitSpaceRouting(CustomTestCase):
    def test_selects_on_biased_logits_and_weights_unbiased_scores(self):
        # topk(logits + bias) picks experts {0, 2}; topk(sigmoid(logits) + bias)
        # would pick {0, 1}, so this case tells the two bias spaces apart.
        logits = torch.tensor([[4.0, 0.0, 3.5]])
        bias = torch.tensor([0.0, 0.6, 0.0])
        weights, ids = route_logit_space(
            hidden_states=torch.zeros(1, 8),
            gating_output=logits,
            topk=2,
            renormalize=True,
            bias=bias,
        )
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])
        expected = logits[0, ids[0].long()].sigmoid()
        torch.testing.assert_close(weights[0], expected / expected.sum())


class TestSdsaIndexKeySidecar(CustomTestCase):
    def test_index_keys_are_an_indexer_sidecar_of_the_kv_pool(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        index_k_buffer_pool = list(torch.zeros(3, 128, 16).unbind(0))
        info = index_key_pool_info(64, (0, 3, 7), index_k_buffer_pool)
        self.assertIs(info.pool_name, PoolName.INDEXER)
        self.assertIs(info.indices_from_pool, PoolName.KV)
        self.assertEqual(info.layer_ids, (0, 3, 7))
        # A dense MTP draft has no index keys of its own.
        self.assertTrue(info.draft_may_omit)
        buffer_info = info.buffer_info
        self.assertIsInstance(buffer_info, IndexKeyBufferInfo)
        self.assertIs(buffer_info.key_layout, IndexKeyLayout.KEY_ROWS)
        self.assertEqual(buffer_info.compress_ratio, 1)
        # One key per KV slot, viewed as [slots, 1, dim] rows without a copy.
        for buffer, source in zip(buffer_info.buffers, index_k_buffer_pool):
            self.assertEqual(tuple(buffer.shape), (128, 1, 16))
            self.assertEqual(buffer.data_ptr(), source.data_ptr())


_MODULE = "sglang.srt.layers.attention.sdsa_backend"


def _runner():
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(index_topk=2048),
        get_num_kv_heads=lambda tp: 1,
    )
    return SimpleNamespace(
        model_config=model_config,
        kv_cache_dtype=torch.bfloat16,
        token_to_kv_pool=Mock(spec=SdsaTokenToKVPool),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(1, 4096)),
    )


def _sdsa_backend(runner):
    def base_init(backend, model_runner):
        backend.data_type = model_runner.kv_cache_dtype

    with (
        patch.object(TRTLLMHAAttnBackend, "__init__", base_init),
        patch(
            f"{_MODULE}.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=1),
        ),
    ):
        return sdsa_backend.SdsaAttnBackend(runner)


class TestSdsaVerifyView(CustomTestCase):
    def test_target_verify_has_no_dense_verify_view(self):
        """SDSA target verify runs top-k sparse attention, so it must not expose
        the dense verify decode inputs its TRT-LLM base class describes."""
        backend = _sdsa_backend(_runner())
        dense_view = object()
        with patch.object(TRTLLMHAAttnBackend, "verify_view", return_value=dense_view):
            for mode, expected in (
                (ForwardMode.TARGET_VERIFY, None),
                (ForwardMode.DRAFT_EXTEND_V2, dense_view),
            ):
                with self.subTest(mode=mode):
                    view = backend.verify_view(
                        SimpleNamespace(), SimpleNamespace(forward_mode=mode)
                    )
                    self.assertIs(view, expected)


if __name__ == "__main__":
    unittest.main()
