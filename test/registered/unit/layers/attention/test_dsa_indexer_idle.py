import contextlib
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
    forward_dsa_indexer_for_mha,
)
from sglang.srt.state_capturer.base import BaseDeviceCache
from sglang.srt.state_capturer.indexer_topk import maybe_capture_shared_indexer_topk
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"
_CAPTURER = "sglang.srt.state_capturer.indexer_topk"
_MHA = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha"
_TOPK_BACKEND = "sglang.srt.layers.attention.dsa.dsa_topk_backend"

# Positions [0, 1] of a request whose KV rows start at slot 64.
_POSITIONS = torch.tensor([[0, 1, -1]], dtype=torch.int32)
_ATTENTION_INDICES = torch.tensor([[64, 65, -1]], dtype=torch.int32)


class _FakeCapturer:
    def __init__(self, num_rows: int, num_layers: int, topk: int):
        self.device_cache = BaseDeviceCache(
            max_batch_size=num_rows,
            num_layers=num_layers,
            topk_size=topk,
            device="cpu",
            name="test",
        )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        self.device_cache.capture(layer_id, topk_indices)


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


class TestDSAIndexerTopkCapture(CustomTestCase):
    """A replay consumer reads the captured top-k as positions in the request's own
    sequence; the capturer used to receive the KV-cache indices attention reads."""

    def test_k_only_forward_captures_positions(self):
        metadata = create_autospec(DSAIndexerMetadata, instance=True)
        metadata.topk_backend = DSATopKBackend.FLASHINFER
        metadata.get_seqlens_expanded.return_value = torch.tensor([2])
        metadata.topk_transform_with_positions.return_value = (
            _ATTENTION_INDICES,
            _POSITIONS,
        )
        indexer = MagicMock(spec=Indexer)
        indexer.index_topk = 3
        indexer.dsa_enable_prefill_cp = False
        indexer.use_dsa_indexer_fusion = False
        indexer._captures_topk_positions = partial(
            Indexer._captures_topk_positions, indexer
        )
        indexer._topk_transform = partial(Indexer._topk_transform, indexer)
        capturer = _FakeCapturer(num_rows=1, num_layers=2, topk=3)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, out_cache_loc=torch.zeros(1)
        )

        with (
            patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=capturer),
            patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer),
        ):
            result = Indexer._forward_cuda_k_only(
                indexer,
                torch.zeros(1, 4),
                torch.zeros(1, dtype=torch.int64),
                batch,
                1,
                None,
                metadata,
            )

        self.assertTrue(torch.equal(result, _ATTENTION_INDICES))
        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 1], _POSITIONS))

    def test_chunked_prefill_allocates_rows_for_fp4_queries(self):
        """FP4 queries wrap payload and scale tensors, even without capture."""
        from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery

        q = Fp4IndexQuery(
            torch.zeros(4, 16, 64, dtype=torch.uint8),
            torch.zeros(4, 1, 4, 16, 4, dtype=torch.uint8),
        )
        out = Indexer._allocate_topk_rows(SimpleNamespace(index_topk=3), q, 1, 3)
        out[1:3] = _ATTENTION_INDICES
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [[-1] * 3, [64, 65, -1], [64, 65, -1], [-1] * 3])

    def test_sampled_prefill_captures_before_page_lookup_and_pads_other_rows(self):
        from sglang.srt.layers.attention.dsa.dsa_indexer import SampledPrefillTopk

        capturer = _FakeCapturer(num_rows=3, num_layers=1, topk=3)
        metadata = create_autospec(DSAIndexerMetadata, instance=True)
        metadata.attn_metadata = SimpleNamespace(topk_indices_offset=None, page_size=64)
        metadata.topk_transform_method = TopkTransformMethod.PAGED
        metadata.get_token_to_batch_idx.return_value = torch.tensor([0, 1, 2])
        indexer = SimpleNamespace(
            sampled_prefill_topk=SampledPrefillTopk.LITE_TOPK,
            index_topk=3,
            _lite_topk_rows_per_chunk=lambda **kwargs: 1,
        )
        output = torch.full((3, 3), 99, dtype=torch.int32)
        q = torch.zeros(1, 1, 1)
        with (
            patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer),
            patch(
                f"{_INDEXER}.fp8_indexer_topk",
                side_effect=lambda *a, out, **kw: out.copy_(_POSITIONS),
            ),
            patch(
                f"{_INDEXER}.topk_page_table_transform_",
                side_effect=lambda out, *a: out.copy_(_ATTENTION_INDICES),
            ),
        ):
            Indexer._run_sampled_prefill_topk(
                indexer,
                q,
                q,
                (q, q),
                q,
                q,
                metadata,
                output,
                row_lo=1,
                layer_id=0,
                capturing=True,
            )
        self.assertTrue(torch.equal(output[1:2], _ATTENTION_INDICES))
        self.assertEqual(
            capturer.device_cache.buffer[:, 0].tolist(),
            [[-1, -1, -1], [0, 1, -1], [-1, -1, -1]],
        )

    def test_shared_layer_captures_the_previous_layers_positions(self):
        capturer = _FakeCapturer(num_rows=1, num_layers=3, topk=3)
        capturer.capture(layer_id=1, topk_indices=_POSITIONS)

        with patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer):
            result = maybe_capture_shared_indexer_topk(2, _ATTENTION_INDICES)

        self.assertIs(result, _ATTENTION_INDICES)
        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 2], _POSITIONS))

    def test_mha_forward_asks_for_indices_while_capturing(self):
        # Without indices an MHA prefill captures nothing, and its tokens return
        # the rows an earlier batch left in the capture buffer.
        capturer = _FakeCapturer(num_rows=1, num_layers=1, topk=3)
        batch = SimpleNamespace(spec_info=None)

        def run_indexer(*, return_indices, **kwargs):
            if return_indices:
                capturer.capture(layer_id=0, topk_indices=_POSITIONS)
                return _ATTENTION_INDICES

        with patch(f"{_MHA}.get_global_indexer_capturer", return_value=capturer):
            forward_dsa_indexer_for_mha(
                run_indexer,
                hidden_states=torch.zeros(1, 4),
                q_lora=torch.zeros(1, 4),
                positions=torch.zeros(1, dtype=torch.int64),
                forward_batch=batch,
            )

        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 0], _POSITIONS))


class TestDSATopkPositions(CustomTestCase):
    """The captured positions and the indices attention reads come from one top-k
    selection, so a tie at the k-th score cannot split them."""

    def _transform(self, **kwargs):
        return DSATopKBackend.SGL_KERNEL.topk_transform_with_positions(
            logits=torch.zeros(1, 128), lengths=torch.tensor([66]), topk=3, **kwargs
        )

    def test_ragged_positions_are_the_output_minus_its_offset(self):
        with patch(
            f"{_TOPK_BACKEND}._topk_transform_v2_ragged",
            return_value=_ATTENTION_INDICES.clone(),
        ) as select:
            result, positions = self._transform(
                topk_transform_method=TopkTransformMethod.RAGGED,
                attn_metadata=None,
                topk_indices_offset=torch.tensor([64], dtype=torch.int32),
            )

        select.assert_called_once()
        self.assertTrue(torch.equal(result, _ATTENTION_INDICES))
        self.assertTrue(torch.equal(positions, _POSITIONS))

    def test_packed_pages_are_mapped_from_the_selected_positions(self):
        # Request 1 owns pages 7 and 9 of 64 slots; position 65 is slot 1 of page 9.
        selected = torch.tensor([[0, 65, -1]], dtype=torch.int32)
        attn_metadata = SimpleNamespace(
            real_page_table=torch.tensor([[3, 4], [7, 9]], dtype=torch.int32),
            page_size=64,
            prefill_cp_sharded=False,
            token_to_batch_idx=torch.tensor([1], dtype=torch.int32),
        )
        with patch(
            f"{_TOPK_BACKEND}._topk_transform_v2_ragged", return_value=selected
        ) as select:
            result, positions = self._transform(
                topk_transform_method=TopkTransformMethod.PAGED,
                attn_metadata=attn_metadata,
                row_starts=torch.tensor([0], dtype=torch.int32),
            )

        select.assert_called_once()
        self.assertEqual(result.tolist(), [[7 * 64, 9 * 64 + 1, -1]])
        self.assertIs(positions, selected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
