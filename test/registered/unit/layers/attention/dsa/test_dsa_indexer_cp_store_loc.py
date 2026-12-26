import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


class _FakePool:
    def __init__(self):
        self.invalidated_layers = []

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        self.invalidated_layers.append(layer_id)


class _RecordingIndexer:
    """Minimal harness binding Indexer._store_index_k_cache and _forward_cuda_k_only."""

    _store_index_k_cache = Indexer._store_index_k_cache
    _forward_cuda_k_only = Indexer._forward_cuda_k_only

    def __init__(self, *, dsa_enable_prefill_cp: bool = True):
        self.dsa_enable_prefill_cp = dsa_enable_prefill_cp
        self.use_dsa_indexer_fusion = False
        self.index_topk = 2048
        self.writes = []

    def _get_k_bf16(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        del positions
        return x

    def _write_index_k_cache(
        self,
        forward_batch,
        pool,
        layer_id: int,
        key: torch.Tensor,
        act_quant,
        out_cache_loc: torch.Tensor,
    ) -> None:
        del forward_batch, pool, act_quant
        self.writes.append((layer_id, key.clone(), out_cache_loc.clone()))


def _make_interleave_cp_bcg_batch(
    *, live_tokens: int = 100, bucket_tokens: int = 128, cp_size: int = 2
):
    local_bucket = bucket_tokens // cp_size
    base, extra = divmod(live_tokens, cp_size)
    logical = [base + (rank < extra) for rank in range(cp_size)]
    metadata = InterleaveContextParallelMetadata(
        total_seq_lens=live_tokens,
        per_rank_actual_token=[local_bucket] * cp_size,
        per_rank_logical_token=logical,
        max_rank_len=[local_bucket] * cp_size,
        graph_num_tokens=bucket_tokens,
    )
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.arange(bucket_tokens, dtype=torch.int64),
        extend_seq_lens_cpu=[live_tokens],
        attn_cp_metadata=metadata,
        out_cache_loc=torch.arange(1000, 1000 + bucket_tokens, dtype=torch.int64),
    )


class TestDSAIndexerCPStoreLoc(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._saved_cp_strategy = cp_base._STRATEGY

    def tearDown(self):
        cp_base._STRATEGY = self._saved_cp_strategy
        super().tearDown()

    def test_cp_bcg_padded_out_cache_loc_sliced_to_live_rows(self):
        """Default out_cache_loc under active CP must slice bucket-sized locations to live CP rows."""
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        batch = _make_interleave_cp_bcg_batch(live_tokens=100, bucket_tokens=128)
        key = torch.randn((100, 128), dtype=torch.bfloat16)
        indexer = _RecordingIndexer()
        pool = _FakePool()

        with (
            get_parallel().override(attn_cp_rank=0, attn_cp_size=2),
            patch(f"{_INDEXER}.get_token_to_kv_pool", return_value=pool),
        ):
            indexer._store_index_k_cache(forward_batch=batch, layer_id=3, key=key)

        self.assertEqual(pool.invalidated_layers, [3])
        self.assertEqual(len(indexer.writes), 1)
        layer_id, written_key, written_loc = indexer.writes[0]
        self.assertEqual(layer_id, 3)
        self.assertEqual(written_key.shape, (100, 128))
        self.assertEqual(written_loc.shape, (100,))
        self.assertTrue(torch.equal(written_key, key))
        self.assertTrue(torch.equal(written_loc, batch.out_cache_loc[:100]))
        # The batch's static bucket-sized buffer must stay unmutated for replay.
        self.assertEqual(batch.out_cache_loc.shape, (128,))

    def test_cp_bcg_padded_key_and_out_cache_loc_both_sliced_to_live_rows(self):
        """If gathered key also carries padded tail rows under CP, both key and loc slice to live rows."""
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        batch = _make_interleave_cp_bcg_batch(live_tokens=100, bucket_tokens=128)
        key = torch.randn((128, 128), dtype=torch.bfloat16)
        indexer = _RecordingIndexer()
        pool = _FakePool()

        with (
            get_parallel().override(attn_cp_rank=0, attn_cp_size=2),
            patch(f"{_INDEXER}.get_token_to_kv_pool", return_value=pool),
        ):
            indexer._store_index_k_cache(forward_batch=batch, layer_id=5, key=key)

        self.assertEqual(len(indexer.writes), 1)
        _, written_key, written_loc = indexer.writes[0]
        self.assertEqual(written_key.shape, (100, 128))
        self.assertEqual(written_loc.shape, (100,))
        self.assertTrue(torch.equal(written_key, key[:100]))
        self.assertTrue(torch.equal(written_loc, batch.out_cache_loc[:100]))

    def test_forward_cuda_k_only_cp_bcg_slices_out_cache_loc(self):
        """Short-prefill k-only path under interleave CP BCG passes sliced live rows to the cache writer."""
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        batch = _make_interleave_cp_bcg_batch(live_tokens=100, bucket_tokens=128)
        local_x = torch.randn((64, 128), dtype=torch.bfloat16)
        positions = torch.arange(64, dtype=torch.int64)
        gathered_key = torch.randn((100, 128), dtype=torch.bfloat16)
        indexer = _RecordingIndexer(dsa_enable_prefill_cp=True)
        pool = _FakePool()
        fake_strategy = SimpleNamespace(
            materialize_full_indexer_k_cache=lambda key, fb: gathered_key
        )

        with (
            get_parallel().override(attn_cp_rank=0, attn_cp_size=2),
            patch(f"{_INDEXER}.get_token_to_kv_pool", return_value=pool),
            patch(f"{_INDEXER}.get_cp_strategy", return_value=fake_strategy),
        ):
            result = indexer._forward_cuda_k_only(
                x=local_x,
                positions=positions,
                forward_batch=batch,
                layer_id=1,
                act_quant=None,
                metadata=SimpleNamespace(),
                return_indices=False,
            )

        self.assertIsNone(result)
        self.assertEqual(len(indexer.writes), 1)
        layer_id, written_key, written_loc = indexer.writes[0]
        self.assertEqual(layer_id, 1)
        self.assertEqual(written_key.shape, (100, 128))
        self.assertEqual(written_loc.shape, (100,))
        self.assertTrue(torch.equal(written_key, gathered_key))
        self.assertTrue(torch.equal(written_loc, batch.out_cache_loc[:100]))

    def test_non_cp_keeps_full_out_cache_loc(self):
        """Without active CP, _store_index_k_cache passes forward_batch.out_cache_loc unchanged."""
        init_cp_strategy(enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag")
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.arange(128, dtype=torch.int64),
            extend_seq_lens_cpu=[128],
            attn_cp_metadata=None,
            out_cache_loc=torch.arange(2000, 2128, dtype=torch.int64),
        )
        key = torch.randn((128, 128), dtype=torch.bfloat16)
        indexer = _RecordingIndexer()
        pool = _FakePool()

        with patch(f"{_INDEXER}.get_token_to_kv_pool", return_value=pool):
            indexer._store_index_k_cache(forward_batch=batch, layer_id=0, key=key)

        self.assertEqual(len(indexer.writes), 1)
        _, written_key, written_loc = indexer.writes[0]
        self.assertEqual(written_key.shape, (128, 128))
        self.assertEqual(written_loc.shape, (128,))
        self.assertTrue(torch.equal(written_key, key))
        self.assertTrue(torch.equal(written_loc, batch.out_cache_loc))

    def test_explicit_out_cache_loc_preserved_under_cp(self):
        """Explicit out_cache_loc passed by caller must not be overwritten or re-sliced."""
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        batch = _make_interleave_cp_bcg_batch(live_tokens=100, bucket_tokens=128)
        explicit_loc = torch.arange(3000, 3064, dtype=torch.int64)
        key = torch.randn((64, 128), dtype=torch.bfloat16)
        indexer = _RecordingIndexer()
        pool = _FakePool()

        with (
            get_parallel().override(attn_cp_rank=0, attn_cp_size=2),
            patch(f"{_INDEXER}.get_token_to_kv_pool", return_value=pool),
        ):
            indexer._store_index_k_cache(
                forward_batch=batch,
                layer_id=2,
                key=key,
                out_cache_loc=explicit_loc,
            )

        self.assertEqual(len(indexer.writes), 1)
        _, written_key, written_loc = indexer.writes[0]
        self.assertEqual(written_key.shape, (64, 128))
        self.assertEqual(written_loc.shape, (64,))
        self.assertTrue(torch.equal(written_key, key))
        self.assertTrue(torch.equal(written_loc, explicit_loc))


if __name__ == "__main__":
    unittest.main()
