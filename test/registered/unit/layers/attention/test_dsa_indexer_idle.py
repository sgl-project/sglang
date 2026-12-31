import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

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

    def test_dual_stream_and_cp_record_stream_lifetimes(self):
        events = []

        class _Tracked(torch.Tensor):
            is_cuda = property(lambda _self: True)
            record_stream = lambda self, s: events.append((self._tag, s))

            @staticmethod
            def make(shape, tag):
                t = torch.Tensor._make_subclass(_Tracked, torch.zeros(shape), False)
                t._tag = tag
                return t

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                out = super().__torch_function__(func, types, args, kwargs or {})
                src = next((a for a in args if isinstance(a, cls)), None)

                def _wrap(x):
                    if src is None or not isinstance(x, torch.Tensor):
                        return x
                    y = torch.Tensor._make_subclass(cls, x, False)
                    y._tag = src._tag
                    return y

                return tuple(map(_wrap, out)) if isinstance(out, tuple) else _wrap(out)

        class _Stream:
            wait_stream = lambda self, _other: None

        mk, cur_s, alt_s = _Tracked.make, _Stream(), _Stream()

        class _StubIndexer:
            alt_stream, half_device_sm_count, head_dim = alt_s, 8, 8
            rope_head_dim, n_heads, ssmax_scaling_s = 4, 2, None
            use_dsa_indexer_fusion, skip_rope, fp4_index_k = True, True, False
            out_cache_loc = torch.arange(4)
            k_norm = lambda _s, _k: mk((4, 8), "k_norm")
            _apply_ssmax_to_head_gates = lambda _s, w, *_a, **_kw: w
            _fused_q_quant = lambda _s, q, w, *_a: (q, w)
            _fused_k_prepare_and_store = lambda _s, *_a, **_kw: None
            _project_q = lambda _s, _q, num_tokens=None: mk((num_tokens or 4, 16), "q")
            _fused_k_weights = lambda _s, _x: (mk((4, 8), "k_raw"), mk((4, 2), "w_raw"))
            _maybe_rotate = lambda _s, t: mk(t.shape, f"{t._tag}_rot")
            materialize_full_indexer_k_cache = lambda _s, _k, _b: mk((8, 8), "k_cp")

        idx, z, pos = _StubIndexer(), torch.zeros(4, 8), torch.arange(4)
        null_ctx = lambda *_a: contextlib.nullcontext()
        cap, cp = iter([False, True]), iter([False, True])
        with (
            patch.multiple(torch.cuda, current_stream=lambda: cur_s, stream=null_ctx),
            patch(
                f"{_INDEXER}.deep_gemm_wrapper.configure_deep_gemm_num_sms", null_ctx
            ),
            patch.multiple(
                _INDEXER,
                get_is_capture_mode=cap.__next__,
                is_cp_active=lambda _b: next(cp),
                get_cp_strategy=lambda: idx,
            ),
        ):
            fused = lambda: Indexer._fused_q_prepare_and_store(
                idx, z, z, pos, idx, 0, None, num_tokens=2, enable_dual_stream=True
            )
            fused()
            self.assertEqual(events, [])
            Indexer._get_q_k_bf16(idx, z, z, pos, True, idx)
            fused()
            Indexer._get_q_k_bf16(idx, z, z, pos, False, idx)

        self.assertEqual(
            events,
            [
                ("k_norm", cur_s),
                ("w_raw", cur_s),
                ("k_norm_rot", cur_s),
                ("q", cur_s),
                ("k_norm_rot", alt_s),
                ("k_cp", cur_s),
            ],
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
