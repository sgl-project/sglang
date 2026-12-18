"""Unit tests for in-place paged QSA prefill dispatch in QwenSparseAttnBackend."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting ``is_cuda=True`` to test CUDA dispatch on CPU."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _make_backend_and_batch(
    *,
    prefix_lens=(64, 32),
    extend_lens=(16, 12),
    num_padded_rows=0,
    with_metadata=True,
    sharded=False,
):
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    max_seqlen = max(seq_lens)
    total_q = sum(extend_lens)
    req_indices = [3, 1][: len(seq_lens)]

    k_cache = torch.zeros((256, 2, 16), dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache)
    req_to_token = torch.arange(8 * (max_seqlen + 8), dtype=torch.int32).reshape(
        8, max_seqlen + 8
    )

    class _Pool:
        def __init__(self):
            self.store_calls = 0

        def set_kv_buffer(self, layer, loc, k, v):
            self.store_calls += 1

        def get_key_buffer(self, layer_id):
            return k_cache

        def get_value_buffer(self, layer_id):
            return v_cache

    pool = _Pool()
    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(pool)
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)

    rows = torch.tensor(req_indices, dtype=torch.int64)
    token_slot_table = req_to_token[rows, :max_seqlen].contiguous()
    kv_shard_slot_table = (
        torch.arange(len(seq_lens) * max_seqlen, dtype=torch.int32).reshape(
            len(seq_lens), max_seqlen
        )
        + 100
    )
    if with_metadata:
        backend.forward_metadata = SimpleNamespace(
            token_slot_table=token_slot_table,
            kv_shard_slot_table=kv_shard_slot_table if sharded else None,
            sequence_lengths=torch.tensor(seq_lens, dtype=torch.int32),
        )
    else:
        backend.forward_metadata = None
    if sharded:
        backend._kv_shard_pool = object()
        backend._resolve_metadata = lambda _batch: SimpleNamespace(
            token_slot_table=token_slot_table,
            kv_shard_slot_table=kv_shard_slot_table,
        )

    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=4,
        head_dim=16,
        scaling=16**-0.5,
    )
    q_raw = torch.randn(total_q + num_padded_rows, 4 * 16, dtype=torch.bfloat16)
    q = _FakeCudaTensor(q_raw)
    k = torch.randn(total_q + num_padded_rows, 2 * 16, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    topk = torch.zeros((total_q, 8), dtype=torch.int32)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        token_to_kv_pool=backend.token_to_kv_pool,
        out_cache_loc=torch.arange(total_q + num_padded_rows, dtype=torch.int32),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        extend_seq_lens_cpu=list(extend_lens),
        seq_lens_cpu=seq_lens,
        req_pool_indices=torch.tensor(req_indices, dtype=torch.int32),
    )
    return SimpleNamespace(
        backend=backend,
        pool=pool,
        layer=layer,
        batch=batch,
        q=q,
        k=k,
        v=v,
        topk=topk,
        k_cache=k_cache,
        v_cache=v_cache,
        token_slot_table=token_slot_table,
        kv_shard_slot_table=kv_shard_slot_table,
        req_to_token=req_to_token,
        req_indices=req_indices,
        extend_lens=list(extend_lens),
        seq_lens=seq_lens,
    )


class TestQSAPagedPrefillDispatch(CustomTestCase):
    def test_idle_padded_forward_returns_zeros(self):
        backend = QwenSparseAttnBackend()
        q = torch.randn(3, 64, dtype=torch.bfloat16)
        layer = SimpleNamespace(tp_q_head_num=4, v_head_dim=16)
        with patch.object(
            qsa_backend_module.AttentionBackend,
            "forward",
            side_effect=AssertionError("IDLE rows must not dispatch attention"),
        ):
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                with self.subTest(mode=mode):
                    batch = SimpleNamespace(
                        forward_mode=mode, _original_forward_mode=ForwardMode.IDLE
                    )
                    out = backend.forward(q, q, q, layer, batch, output_gate=q)
                    torch.testing.assert_close(out, torch.zeros_like(q))

    def test_non_idle_forward_preserves_gate_and_sparse_indices(self):
        backend = QwenSparseAttnBackend()
        q = torch.randn(3, 64, dtype=torch.bfloat16)
        layer = SimpleNamespace(tp_q_head_num=4, v_head_dim=16)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, _original_forward_mode=None
        )
        indices = torch.zeros(3, 8, dtype=torch.int32)
        expected = torch.ones_like(q)
        with patch.object(
            QwenSparseAttnBackend,
            "forward_extend",
            autospec=True,
            return_value=expected,
        ) as dispatch:
            out = backend.forward(
                q,
                q,
                q,
                layer,
                batch,
                False,
                topk_indices=indices,
                output_gate=q,
            )
        self.assertIs(out, expected)
        dispatch.assert_called_once_with(
            backend,
            q,
            q,
            q,
            layer,
            batch,
            save_kv_cache=False,
            topk_indices=indices,
            output_gate=q,
        )

    def test_output_gate_finishing_preserves_upstream_contract(self):
        output = torch.randn(3, 64, dtype=torch.float32)
        torch.testing.assert_close(
            QwenSparseAttnBackend._finish_output(output, torch.bfloat16, None),
            output.to(torch.bfloat16),
        )
        gate = torch.zeros(3, 64, dtype=torch.bfloat16)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                with patch.object(
                    qsa_backend_module, "fused_sigmoid_mul", return_value=gate
                ) as fused:
                    out = QwenSparseAttnBackend._finish_output(output, dtype, gate)
                self.assertIs(out, gate)
                fused.assert_called_once_with(
                    output, gate, inplace=output.dtype == dtype
                )

    def test_cached_prefix_uses_paged_prefill_and_reuses_metadata_slot_table(self):
        case = _make_backend_and_batch(with_metadata=True, sharded=False)
        captured = {}

        def fake_paged(
            q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
        ):
            captured["q_shape"] = tuple(q.shape)
            captured["k_cache"] = k_cache
            captured["v_cache"] = v_cache
            captured["slot_table"] = slot_table
            captured["max_q"] = max_q
            captured["cu_q"] = cu_q.tolist()
            captured["kv_lens"] = kv_lens.tolist()
            return torch.ones_like(q)

        pack_mock = Mock(side_effect=AssertionError("pack_qsa_prefill_kv must not run"))
        with (
            patch.object(
                qsa_backend_module, "sparse_gqa_paged_prefill_triton", fake_paged
            ),
            patch.object(qsa_backend_module, "pack_qsa_prefill_kv", pack_mock),
        ):
            out = case.backend.forward_extend(
                case.q,
                case.k,
                case.v,
                case.layer,
                case.batch,
                save_kv_cache=True,
                topk_indices=case.topk,
            )

        pack_mock.assert_not_called()
        self.assertEqual(case.pool.store_calls, 1)
        self.assertEqual(captured["q_shape"], (sum(case.extend_lens), 4, 16))
        self.assertIs(captured["k_cache"], case.k_cache)
        self.assertIs(captured["v_cache"], case.v_cache)
        self.assertEqual(captured["max_q"], max(case.extend_lens))
        self.assertEqual(captured["cu_q"], [0, 16, 28])
        self.assertEqual(captured["kv_lens"], case.seq_lens)
        torch.testing.assert_close(captured["slot_table"], case.token_slot_table)
        self.assertEqual(tuple(out.shape), (sum(case.extend_lens), 4 * 16))

    def test_cached_prefix_falls_back_to_req_to_token_when_metadata_absent(self):
        case = _make_backend_and_batch(with_metadata=False, sharded=False)
        captured = {}

        def fake_paged(
            q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
        ):
            captured["slot_table"] = slot_table
            return torch.zeros_like(q)

        with patch.object(
            qsa_backend_module, "sparse_gqa_paged_prefill_triton", fake_paged
        ):
            case.backend.forward_extend(
                case.q,
                case.k,
                case.v,
                case.layer,
                case.batch,
                save_kv_cache=True,
                topk_indices=case.topk,
            )

        expected_slots = case.req_to_token[
            torch.tensor(case.req_indices), : max(case.seq_lens)
        ]
        torch.testing.assert_close(captured["slot_table"], expected_slots)
        self.assertEqual(captured["slot_table"].stride(-1), 1)

    def test_cached_prefix_uses_kv_shard_slot_table_when_sharded(self):
        case = _make_backend_and_batch(with_metadata=True, sharded=True)
        captured = {}

        def fake_paged(
            q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
        ):
            captured["slot_table"] = slot_table
            return torch.zeros_like(q)

        with patch.object(
            qsa_backend_module, "sparse_gqa_paged_prefill_triton", fake_paged
        ):
            case.backend.forward_extend(
                case.q,
                case.k,
                case.v,
                case.layer,
                case.batch,
                save_kv_cache=True,
                topk_indices=case.topk,
            )

        torch.testing.assert_close(captured["slot_table"], case.kv_shard_slot_table)

    def test_cached_prefix_trims_and_restores_dp_padding_rows(self):
        case = _make_backend_and_batch(num_padded_rows=4, with_metadata=True)
        total_valid = sum(case.extend_lens)

        def fake_paged(
            q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
        ):
            self.assertEqual(q.shape[0], total_valid)
            return torch.full_like(q, 2.0)

        with patch.object(
            qsa_backend_module, "sparse_gqa_paged_prefill_triton", fake_paged
        ):
            out = case.backend.forward_extend(
                case.q,
                case.k,
                case.v,
                case.layer,
                case.batch,
                save_kv_cache=True,
                topk_indices=case.topk,
            )

        self.assertEqual(tuple(out.shape), (total_valid + 4, 4 * 16))
        torch.testing.assert_close(
            out[:total_valid], torch.full((total_valid, 4 * 16), 2.0, dtype=out.dtype)
        )
        torch.testing.assert_close(
            out[total_valid:], torch.zeros((4, 4 * 16), dtype=out.dtype)
        )

    def test_save_kv_cache_false_keeps_packed_fallback(self):
        case = _make_backend_and_batch(with_metadata=True)
        paged_mock = Mock(
            side_effect=AssertionError("paged prefill requires committed KV cache")
        )
        pack_mock = Mock(return_value=(torch.zeros(1), torch.zeros(1)))
        ck_mock = Mock(side_effect=lambda q, *args, **kwargs: torch.ones_like(q))

        with (
            patch.object(
                qsa_backend_module, "sparse_gqa_paged_prefill_triton", paged_mock
            ),
            patch.object(qsa_backend_module, "pack_qsa_prefill_kv", pack_mock),
            patch.object(
                qsa_backend_module, "sparse_gqa_fwd_interface_triton_ck", ck_mock
            ),
        ):
            out = case.backend.forward_extend(
                case.q,
                case.k,
                case.v,
                case.layer,
                case.batch,
                save_kv_cache=False,
                topk_indices=case.topk,
            )

        paged_mock.assert_not_called()
        pack_mock.assert_called_once()
        ck_mock.assert_called_once()
        self.assertEqual(case.pool.store_calls, 0)
        self.assertEqual(tuple(out.shape), (sum(case.extend_lens), 4 * 16))


if __name__ == "__main__":
    unittest.main()
