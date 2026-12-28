import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer, _record_stream
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.rotary_embedding import base as rotary_base
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


class TestDSAIndexerIdle(CustomTestCase):
    def test_padded_verify_refreshes_indexer_metadata_before_zero_output(self):
        """KPool reads the verify plan before the hybrid backend skips idle rows."""

        class Metadata:
            token_to_kv_pool = req_to_token_pool = runner_ids = None
            needs_cpu_seq_lens = False

            def supports_prefill_graph_extend(self):
                return False

            def init_forward_metadata(self, batch):
                self.mode = batch.forward_mode

        full, linear = Metadata(), Metadata()
        backend = HybridLinearAttnBackend(full, linear, [0])
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(3),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            out_cache_loc=torch.arange(3),
            seq_lens_sum=3,
        )
        backend.init_forward_metadata(batch)

        batch._original_forward_mode = ForwardMode.IDLE
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        backend.init_forward_metadata(batch)
        self.assertEqual(full.mode, ForwardMode.TARGET_VERIFY)
        self.assertEqual(linear.mode, ForwardMode.TARGET_VERIFY)
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=2, v_head_dim=4)
        q = torch.full((3, 2, 4), float("nan"))
        output = backend.forward(q=q, layer=layer, forward_batch=batch)
        torch.testing.assert_close(output, torch.zeros(3, 8))

    def test_eager_idle_short_circuits_before_paged_mqa(self):
        indexer = SimpleNamespace(index_topk=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)

        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(f"{_INDEXER}._is_hip", False),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda result: result,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _layer_id, result: result,
            ),
        ):
            result = Indexer.forward_cuda(
                indexer,
                x=torch.empty((8, 16)),
                q_lora=torch.empty((8, 16)),
                positions=torch.empty((8,), dtype=torch.int64),
                forward_batch=batch,
                layer_id=3,
            )

        self.assertEqual(result.shape, (8, 4))
        self.assertTrue(torch.all(result == -1))

    def test_supports_fused_rope_and_record_stream(self):
        self.addCleanup(reset_context)
        self.addCleanup(setattr, rotary_base, "_is_cpu", rotary_base._is_cpu)
        rotary_base._is_cpu = True
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        plain = RotaryEmbedding(64, 64, 128, 10000, True, torch.bfloat16)
        mrope = MRotaryEmbedding(
            64, 64, 128, 10000, True, torch.bfloat16, [8, 12, 12], True, True
        )

        class _Idx:
            def __init__(self, skip_rope, rotary_emb):
                self.skip_rope, self.rotary_emb = skip_rope, rotary_emb
                self._indexer_cos_sin_cache = getattr(rotary_emb, "cos_sin_cache", None)

        p1 = torch.tensor([0, 3, 7, 11], dtype=torch.int64)
        p2 = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        self.assertTrue(Indexer._supports_fused_rope(_Idx(True, None), p2))
        self.assertEqual(Indexer._fused_rope_args(_Idx(True, None), p2), (None, p2))
        self.assertTrue(Indexer._supports_fused_rope(_Idx(False, plain), p1))
        self.assertFalse(Indexer._supports_fused_rope(_Idx(False, plain), p2))
        self.assertFalse(
            Indexer._supports_fused_rope(_Idx(False, torch.nn.Module()), p2)
        )
        m_idx = _Idx(False, mrope)
        self.assertTrue(Indexer._supports_fused_rope(m_idx, p2))
        rows, r_idx = Indexer._fused_rope_args(m_idx, p2)
        self.assertIs(Indexer._fused_rope_args(m_idx, p2)[0], rows)
        self.assertTrue(torch.equal(r_idx, torch.arange(4)))
        cos, sin = mrope.cos_sin_cache[p2].chunk(2, dim=-1)
        ax = mrope.axis_map.view(1, 1, -1).expand(1, 4, -1)
        want = torch.cat((cos.gather(0, ax)[0], sin.gather(0, ax)[0]), dim=-1).float()
        torch.testing.assert_close(rows, want, atol=0, rtol=0)
        p2.add_(1)
        self.assertIsNot(Indexer._fused_rope_args(m_idx, p2)[0], rows)

        seen = []

        class _CudaBuf:
            is_cuda = True
            record_stream = staticmethod(seen.append)

        stream = object()
        _record_stream(stream, None, torch.zeros(2), _CudaBuf())
        self.assertEqual(seen, [stream])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
