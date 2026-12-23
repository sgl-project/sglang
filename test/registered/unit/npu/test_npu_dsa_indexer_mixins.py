"""Unit tests for DSANPUIndexerMixin forward paths."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention.dsa import dsa_npu_indexer as dsa
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

_HIDDEN = 8
_N_HEADS = 1
_HEAD_DIM = 16
_ROPE_DIM = 8
_TOPK = 2
_BS = 2


class _Proj:
    """Callable linear stand-in: ``layer(x)[0]`` plus a ``weight.dtype``."""

    def __init__(self, out_fn, dtype=torch.bfloat16):
        self.weight = torch.empty(1, dtype=dtype)
        self._out_fn = out_fn

    def __call__(self, x, *args, **kwargs):
        return (self._out_fn(x),)


class _Indexer(dsa.DSANPUIndexerMixin):
    """Mixin instance with the projections forward_npu expects."""

    def __init__(self):
        self.hidden_size = _HIDDEN
        self.n_heads = _N_HEADS
        self.head_dim = _HEAD_DIM
        self.rope_head_dim = _ROPE_DIM
        self.index_topk = _TOPK
        self.num_init_tokens = 0
        self.num_local_tokens = 0
        self.alt_stream = None
        self.dsa_enable_prefill_cp = False
        self.rotary_emb = None
        self.weights_proj = _Proj(
            lambda x: torch.zeros(x.shape[0], 1, dtype=torch.bfloat16)
        )
        self.wq_b = _Proj(
            lambda x: torch.zeros(x.shape[0], _HEAD_DIM, dtype=torch.bfloat16)
        )
        self.wk = _Proj(
            lambda x: torch.zeros(x.shape[0], _HEAD_DIM, dtype=torch.bfloat16)
        )
        self.k_norm = lambda x: x


def _mode(*, extend=False, draft_extend_v2=False, target_verify=False):
    return type(
        "_Mode",
        (),
        {
            "is_extend": lambda self: extend,
            "is_context_parallel_extend": lambda self: False,
            "is_draft_extend_v2": lambda self: draft_extend_v2,
            "is_target_verify": lambda self: target_verify,
        },
    )()


class _Pool:
    def __init__(self, index_k):
        self.index_k_scale_buffer = None
        self.layer_shard_enabled = False
        self.set_calls = []
        self._index_k = index_k

    def set_index_k_buffer(self, layer_id, loc, k, **kwargs):
        self.set_calls.append((layer_id, loc, k, kwargs))

    def get_index_k_buffer(self, layer_id):
        return self._index_k


def _forward_batch(*, num_tokens=_BS, extend=False, cp_metadata=None) -> Any:
    """A ForwardBatch-shaped stand-in for the fields the indexer reads."""
    batch = SimpleNamespace(
        out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
        positions=torch.arange(num_tokens, dtype=torch.int64),
        attn_cp_metadata=cp_metadata,
        seq_lens=torch.full((_BS,), num_tokens // _BS, dtype=torch.int64),
        extend_seq_lens=torch.full((_BS,), num_tokens // _BS, dtype=torch.int64),
        npu_indexer_query_shard=None,
        forward_mode=_mode(extend=extend, draft_extend_v2=False, target_verify=False),
    )
    return batch


def _backend(
    *,
    seq_lens,
    actual_seq_lengths_q=None,
    actual_seq_lengths_kv=None,
    block_tables=None,
):
    if block_tables is None:
        block_tables = torch.zeros(_BS, 1, dtype=torch.int32)
    return SimpleNamespace(
        forward_metadata=SimpleNamespace(
            seq_lens_cpu_int=seq_lens,
            seq_lens=seq_lens,
            actual_seq_lengths_q=actual_seq_lengths_q,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            block_tables=block_tables,
        ),
        is_draft_worker=False,
        use_decode_indexer_request_shard=False,
    )


class TestForwardNpuDecode(CustomTestCase):
    def _run(self, indexer, batch, backend, pool, dcp_group=None, indexer_k=None):
        index_k = torch.zeros(_BS, 1, _TOPK, dtype=torch.int32)
        lightning = MagicMock(return_value=(index_k,))
        parallel = SimpleNamespace(
            dcp_enabled=dcp_group is not None,
            attn_dcp_size=2 if dcp_group is not None else 1,
            dcp_group=dcp_group,
        )
        with (
            patch.object(dsa, "get_attn_backend", return_value=backend),
            patch.object(dsa, "get_token_to_kv_pool", return_value=pool),
            patch.object(dsa, "get_parallel", return_value=parallel),
            patch.object(dsa, "lightning_indexer", lightning, create=True),
        ):
            result = indexer.forward_npu(
                x=torch.zeros(_BS, _HIDDEN, dtype=torch.bfloat16),
                q_lora=torch.zeros(_BS, _HEAD_DIM, dtype=torch.bfloat16),
                positions=torch.arange(_BS, dtype=torch.int64),
                forward_batch=batch,
                layer_id=0,
                indexer_k=indexer_k,
            )
        return result, lightning

    def test_joined_projection_skips_wk_and_keeps_k_norm(self):
        indexer = _Indexer()
        indexer.wk = MagicMock(side_effect=AssertionError("WK already projected"))
        indexer.k_norm = lambda x: x + 1
        indexer.rotary_emb = MagicMock(
            is_neox_style=False,
            cos_sin_cache=torch.zeros(_BS, _ROPE_DIM),
            side_effect=lambda positions, q, k: (q, k),
        )
        pool = _Pool(torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16))
        pool.start_layer = 0
        backend = _backend(seq_lens=torch.tensor([3, 3], dtype=torch.int32))
        joined = torch.randn(_BS, _HEAD_DIM + 4, dtype=torch.bfloat16)
        indexer_k = joined[:, :_HEAD_DIM]
        self._run(indexer, _forward_batch(), backend, pool, indexer_k=indexer_k)
        indexer.wk.assert_not_called()
        indexer.rotary_emb.assert_called_once()
        written = pool.set_calls[0][2].reshape_as(indexer_k)
        self.assertTrue(torch.equal(written, indexer_k + 1))

    def test_decode_writes_index_k_and_runs_indexer(self):
        indexer = _Indexer()
        pool = _Pool(torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16))
        batch = _forward_batch()
        backend = _backend(seq_lens=torch.tensor([3, 3], dtype=torch.int32))

        result, lightning = self._run(indexer, batch, backend, pool)

        self.assertEqual(tuple(result.shape), (_BS, _TOPK))
        self.assertIs(batch.npu_indexer_topk_is_local, False)
        self.assertEqual(len(pool.set_calls), 1)
        layer_id, loc, k, kwargs = pool.set_calls[0]
        self.assertEqual(layer_id, 0)
        self.assertTrue(torch.equal(loc, batch.out_cache_loc))
        self.assertEqual(tuple(k.shape), (_BS, 1, _HEAD_DIM))
        self.assertEqual(kwargs, {})

        lightning.assert_called_once()
        call = lightning.call_args.kwargs
        self.assertEqual(tuple(call["query"].shape), (_BS, _N_HEADS, _HEAD_DIM))
        self.assertEqual(call["layout_query"], "TND")
        self.assertEqual(call["sparse_count"], _TOPK)
        # Decode query lengths are one token per request.
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [1, 2])

    def test_prefill_uses_extend_lengths(self):
        indexer = _Indexer()
        pool = _Pool(torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16))
        batch = _forward_batch(extend=True)
        batch.extend_seq_lens = torch.tensor([2, 3], dtype=torch.int64)
        block_tables = torch.zeros(4, 1, dtype=torch.int32)
        backend = _backend(
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([2, 4], dtype=torch.int32),
            block_tables=block_tables,
        )

        _, lightning = self._run(indexer, batch, backend, pool)

        call = lightning.call_args.kwargs
        # Prefill trims the block table to the number of query groups.
        self.assertEqual(tuple(call["block_table"].shape), (2, 1))
        # Prefill derives the query lengths from the cumulative extend lens.
        self.assertEqual(call["actual_seq_lengths_query"].tolist(), [2, 5])

    def test_prefill_interleaves_sharded_index_k(self):
        pool = _Pool(
            torch.tensor([[0] * 4, [8, 10, 12, 14], [0, 2, 4, 6]]).view(3, 4, 1, 1)
        )
        pool.shard_index_k = True
        batch = _forward_batch(extend=True)
        batch.seq_lens = torch.tensor([7, 8])
        batch.out_cache_loc = torch.tensor([11, -1])
        backend = _backend(seq_lens=batch.seq_lens)
        block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        backend.forward_metadata.index_k_prefill_gather_plan = (
            torch.tensor([2, 1]),
            block_table,
        )
        peer_keys = torch.arange(1, 16, 2).reshape(2, 4, 1, 1)
        group = SimpleNamespace(
            all_gather=lambda rows, dim: torch.cat((rows, peer_keys), dim=dim)
        )

        _, lightning = self._run(_Indexer(), batch, backend, pool, group)

        torch.testing.assert_close(pool.set_calls[0][1], batch.out_cache_loc)
        call = lightning.call_args.kwargs
        torch.testing.assert_close(call["key"], torch.arange(16).reshape(4, 4, 1, 1))
        torch.testing.assert_close(call["block_table"], block_table)

    def test_sharded_verify_uses_per_query_metadata(self):
        pool = _Pool(torch.zeros(3, 4, 1, _HEAD_DIM, dtype=torch.bfloat16))
        pool.shard_index_k = True
        batch = _forward_batch()
        batch.forward_mode = _mode(extend=True, target_verify=True)
        batch.seq_lens = torch.tensor([10])
        backend = _backend(
            seq_lens=batch.seq_lens, actual_seq_lengths_q=torch.tensor([2])
        )
        metadata = backend.forward_metadata
        metadata.dcp_seq_lens = torch.tensor([5], dtype=torch.int32)
        metadata.dcp_block_tables = torch.tensor([[1, 2]], dtype=torch.int32)
        metadata.dcp_spec_seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        metadata.dcp_spec_block_tables = metadata.dcp_block_tables.repeat(2, 1)
        with patch.object(dsa, "score_sharded_index_k", create=True) as score:
            result, _ = self._run(_Indexer(), batch, backend, pool, object())
        self.assertIs(result, score.return_value)
        torch.testing.assert_close(score.call_args.args[4], metadata.dcp_spec_seq_lens)
        torch.testing.assert_close(
            score.call_args.args[5], metadata.dcp_spec_block_tables
        )


class TestForwardNpuDispatch(CustomTestCase):
    def _indexer(self):
        indexer = _Indexer()
        pool = _Pool(torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16))
        return indexer, pool

    def test_lsa_kernels_take_the_prefill_block_table_prefix(self):
        indexer, pool = self._indexer()
        indexer.num_init_tokens = 4
        batch = _forward_batch(extend=True)
        block_tables = torch.zeros(4, 1, dtype=torch.int32)
        backend = _backend(
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([2, 4], dtype=torch.int32),
            block_tables=block_tables,
        )
        sentinel = torch.full((_BS, _TOPK), -1, dtype=torch.int32)

        with (
            patch.object(dsa, "get_attn_backend", return_value=backend),
            patch.object(dsa, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                dsa, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(
                dsa.DSANPUIndexerMixin,
                "_forward_npu_lsa_indexer",
                return_value=sentinel,
            ) as lsa,
        ):
            result = indexer.forward_npu(
                x=torch.zeros(_BS, _HIDDEN, dtype=torch.bfloat16),
                q_lora=torch.zeros(_BS, _HEAD_DIM, dtype=torch.bfloat16),
                positions=torch.arange(_BS, dtype=torch.int64),
                forward_batch=batch,
                layer_id=0,
            )

        self.assertIs(result, sentinel)
        self.assertEqual(tuple(lsa.call_args.args[5].shape), (2, 1))

    def test_prefill_cp_dispatches_to_cp_balance_indexer(self):
        indexer, pool = self._indexer()
        indexer.dsa_enable_prefill_cp = True
        batch = _forward_batch(extend=True, cp_metadata=SimpleNamespace())
        backend = _backend(
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([2, 4], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([4, 4], dtype=torch.int32),
        )
        sentinel = torch.zeros(_BS, _TOPK, dtype=torch.int32)

        with (
            patch.object(dsa, "get_attn_backend", return_value=backend),
            patch.object(dsa, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                dsa, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=lambda: None),
                create=True,
            ),
            patch.object(
                dsa,
                "cp_gather_full_sequence_states",
                side_effect=lambda states, batch, stream=None: states,
            ),
            patch.object(
                dsa.DSANPUIndexerMixin,
                "do_npu_cp_balance_indexer",
                return_value=sentinel,
            ) as cp_balance,
        ):
            result = indexer.forward_npu(
                x=torch.zeros(_BS, _HIDDEN, dtype=torch.bfloat16),
                q_lora=torch.zeros(_BS, _HEAD_DIM, dtype=torch.bfloat16),
                positions=torch.arange(_BS, dtype=torch.int64),
                forward_batch=batch,
                layer_id=0,
            )

        self.assertIs(result, sentinel)
        cp_balance.assert_called_once()


class TestLsaIndexer(CustomTestCase):
    def test_empty_batch_returns_masked_topk(self):
        indexer = _Indexer()
        result = indexer._forward_npu_lsa_indexer(
            query=torch.zeros(0, _N_HEADS, _HEAD_DIM, dtype=torch.bfloat16),
            key=torch.zeros(1, 1, _HEAD_DIM, dtype=torch.bfloat16),
            weights=torch.zeros(0, 1, dtype=torch.bfloat16),
            actual_seq_lengths_q=torch.zeros(0, dtype=torch.int32),
            actual_seq_lengths_kv=torch.zeros(0, dtype=torch.int32),
            block_table=torch.zeros(1, 1, dtype=torch.int32),
        )

        self.assertEqual(tuple(result.shape), (0, _TOPK))
        self.assertEqual(result.dtype, torch.int32)
        self.assertTrue(bool((result == -1).all().item()))

    def test_calls_lsa_kernel_with_zero_prefixed_lengths(self):
        indexer = _Indexer()
        indexer.num_init_tokens = 1
        indexer.num_local_tokens = 1
        query = torch.zeros(3, _N_HEADS, _HEAD_DIM, dtype=torch.bfloat16)
        key = torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16)
        weights = torch.zeros(3, 1, dtype=torch.bfloat16)
        indices = torch.zeros(3, 1, _TOPK, dtype=torch.int32)

        with patch.object(
            dsa,
            "mlp_lightning_indexer",
            MagicMock(return_value=(indices, None)),
            create=True,
        ) as kernel:
            result = indexer._forward_npu_lsa_indexer(
                query=query,
                key=key,
                weights=weights,
                actual_seq_lengths_q=torch.tensor([2, 3], dtype=torch.int32),
                actual_seq_lengths_kv=torch.tensor([2, 2], dtype=torch.int32),
                block_table=torch.zeros(2, 1, dtype=torch.int32),
            )

        self.assertEqual(tuple(result.shape), (3, _TOPK))
        call = kernel.call_args.kwargs
        # LSA takes leading-zero cumulative lengths for Q and KV.
        self.assertEqual(call["cur_seq_lengths_query"].tolist(), [0, 2, 3])
        self.assertEqual(call["cur_seq_lengths_key"].tolist(), [0, 2, 4])
        self.assertEqual(call["sparse_count"], _TOPK)
        self.assertEqual(call["init_num"], 1)
        self.assertEqual(call["local_num"], 1)
        self.assertEqual(call["layout_key"], "PA_BSND")


class TestCpBalanceIndexer(CustomTestCase):
    def test_flattens_weights_and_returns_topk(self):
        indexer = _Indexer()
        indices = torch.zeros(3, 1, _TOPK, dtype=torch.int32)
        weights = torch.zeros(3, 1, 4, dtype=torch.bfloat16)

        with patch.object(
            dsa,
            "lightning_indexer",
            MagicMock(return_value=(indices,)),
            create=True,
        ) as kernel:
            result = indexer.do_npu_cp_balance_indexer(
                q=torch.zeros(3, _N_HEADS, _HEAD_DIM, dtype=torch.bfloat16),
                past_key_states=torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16),
                indexer_weights=weights,
                actual_seq_lengths_q=torch.tensor([2, 3], dtype=torch.int32),
                actual_seq_lengths_kv=torch.tensor([2, 2], dtype=torch.int32),
                block_table=torch.zeros(2, 1, dtype=torch.int32),
            )

        self.assertEqual(tuple(result.shape), (3, _TOPK))
        call = kernel.call_args.kwargs
        self.assertEqual(tuple(call["weights"].shape), (3, 4))
        self.assertEqual(call["actual_seq_lengths_query"].dtype, torch.int32)

    def test_missing_weights_are_passed_through(self):
        indexer = _Indexer()
        indices = torch.zeros(2, 1, _TOPK, dtype=torch.int32)

        with patch.object(
            dsa,
            "lightning_indexer",
            MagicMock(return_value=(indices,)),
            create=True,
        ) as kernel:
            indexer.do_npu_cp_balance_indexer(
                q=torch.zeros(2, _N_HEADS, _HEAD_DIM, dtype=torch.bfloat16),
                past_key_states=torch.zeros(4, 1, _HEAD_DIM, dtype=torch.bfloat16),
                indexer_weights=None,
                actual_seq_lengths_q=torch.tensor([2], dtype=torch.int32),
                actual_seq_lengths_kv=torch.tensor([2], dtype=torch.int32),
                block_table=torch.zeros(2, 1, dtype=torch.int32),
            )

        self.assertIsNone(kernel.call_args.kwargs["weights"])


if __name__ == "__main__":
    unittest.main()
