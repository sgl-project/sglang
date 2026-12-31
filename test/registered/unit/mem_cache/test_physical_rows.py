"""Borrowed attention layouts for one launch."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPhysicalRows(CustomTestCase):
    def test_interior_and_cropped_origin(self):
        ids = torch.tensor([[20, 0, 0], [11, 0, 0]], dtype=torch.int32)
        rows = PhysicalRows(ids[:, :1], page_size=4, origin=torch.tensor([4, 0]))
        self.assertEqual(rows.flat().data_ptr(), ids.data_ptr())
        self.assertEqual(rows.flat().tolist(), [20, 0, 0, 11])

    def test_packed_entries_must_address_individual_tokens(self):
        with self.assertRaisesRegex(ValueError, "packed token IDs"):
            PhysicalRows(
                torch.tensor([10, 23]), indptr=torch.tensor([0, 2]), page_size=4
            )

    def test_only_packed_rows_can_have_a_gap(self):
        ids = torch.arange(10)
        ptr = torch.tensor([0, 4])
        row = PhysicalRows.packed(ids, ptr, sink_tokens=1, suffix_tokens=3)
        self.assertIs(row.ids, ids)
        self.assertIs(row.indptr, ptr)
        with self.assertRaises(ValueError):
            PhysicalRows(ids[None, :], sink_tokens=1, suffix_tokens=3)
        with self.assertRaises(ValueError):
            PhysicalRows.packed(ids, ptr, sink_tokens=1)

    def test_invalid_row_origins(self):
        ids = torch.arange(8)
        with self.assertRaisesRegex(ValueError, "origin"):
            PhysicalRows.packed(ids, torch.tensor([0, 8]), origin="unknown")
        with self.assertRaisesRegex(ValueError, "origin"):
            PhysicalRows(ids.view(1, 8), origin="prefix_end")
        with self.assertRaisesRegex(ValueError, "clipped"):
            PhysicalRows.packed(
                ids, torch.tensor([0, 8]), origin="query_end", suffix_tokens=3
            )

    def test_target_and_draft_share_iteration_but_borrow_each_launch(self):
        table = torch.tensor([[4, 5, 6, 7]])
        runner = SimpleNamespace(
            req_to_token=table, space=lambda kind: IdSpace(key=kind)
        )
        plan = IterationIds(
            source=runner,
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            seq_lens_cpu=None,
            write_virtual=torch.tensor([7]),
        )
        batch = SimpleNamespace(iteration_ids=plan)
        current = PhysicalRows.table(table[:, ::4].contiguous().clone() // 4, 4)
        backend = SimpleNamespace(physical_rows=lambda batch, sub_pool: current)
        target = plan.prepared_rows(batch, backend)
        self.assertIs(target.ids, current.ids)
        current = PhysicalRows.packed(table.flatten().clone(), torch.tensor([0, 4]))
        draft = plan.prepared_rows(batch, backend)
        self.assertIs(draft.ids, current.ids)
        # Neither the shared table nor a view of it is stable after read_done.
        for current in (
            PhysicalRows.table(table, 1),
            PhysicalRows.table(
                torch.frombuffer(table.numpy(), dtype=table.dtype, offset=8).view(1, 3),
                1,
            ),
            PhysicalRows.packed(table[0, 1:], torch.tensor([0, 3])),
            PhysicalRows.packed(draft.ids, table[0, :2]),
            PhysicalRows.packed(draft.ids, draft.indptr, origin=table[0, 1:2]),
            PhysicalRows.packed(draft.ids, draft.indptr, stores=table[0, 1:2]),
        ):
            with self.assertRaisesRegex(ValueError, "req_to_token"):
                plan.prepared_rows(batch, backend)
        table.zero_()
        self.assertEqual(target.flat().tolist(), [1])
        self.assertEqual(draft.flat().tolist(), [4, 5, 6, 7])
        current = None
        with self.assertRaisesRegex(ValueError, "No stable"):
            plan.prepared_rows(batch, backend)
        batch.iteration_ids = None
        with self.assertRaisesRegex(ValueError, "different KV iteration"):
            plan.prepared_rows(batch, backend)

    def test_stores_validation(self):
        ids = torch.arange(8, dtype=torch.int32)
        ptr = torch.tensor([0, 8], dtype=torch.int32)
        valid = PhysicalRows.packed(
            ids, ptr, stores=torch.tensor([1, 2], dtype=torch.int32)
        )
        self.assertEqual(valid.stores.tolist(), [1, 2])
        for bad in (
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.arange(4, dtype=torch.int32)[::2],
            torch.tensor([1.0, 2.0], dtype=torch.float32),
        ):
            with self.assertRaisesRegex(ValueError, "metadata"):
                PhysicalRows.packed(ids, ptr, stores=bad)

    def test_refill_uses_live_storage(self):
        ids = torch.tensor([4, 5, 6])
        rows = PhysicalRows.packed(ids, torch.tensor([0, 3]))
        ids.copy_(ids.flip(0))
        self.assertEqual(rows.flat().tolist(), [6, 5, 4])

    def test_none_forward_metadata_returns_none(self):
        maybe_stub_sgl_kernel()
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.attention.flashinfer_mla_backend import (
            FlashInferMLAAttnBackend,
        )
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

        batch = SimpleNamespace()
        empty = SimpleNamespace(forward_metadata=None)
        for cls in (
            TritonAttnBackend,
            FlashAttentionBackend,
            TRTLLMHAAttnBackend,
            FlashInferMLAAttnBackend,
        ):
            with self.subTest(backend=cls.__name__):
                self.assertIsNone(cls.physical_rows(empty, batch))

    def test_fast_mla_decode_plan_refreshes_kv_indptr_buf(self):
        from sglang.srt.layers.attention.flashinfer_mla_backend import (
            DecodeMetadata,
            FlashInferMLAAttnBackend,
            fast_mla_decode_plan,
        )
        from sglang.srt.runtime_context import get_context

        wrapper = SimpleNamespace(
            _kv_indices_buf=torch.arange(16, dtype=torch.int32),
            _kv_indptr_buf=torch.tensor([0, 1], dtype=torch.int32),
            _float_workspace_buffer=None,
            _int_workspace_buffer=None,
            _pin_memory_int_workspace_buffer=None,
            _cached_module=SimpleNamespace(plan=lambda *args: None),
        )
        plan_kwargs = dict(
            qo_indptr_cpu=torch.tensor([0, 1], dtype=torch.int32),
            kv_indptr_cpu=torch.tensor([0, 7], dtype=torch.int32),
            kv_indices=wrapper._kv_indices_buf,
            kv_len_arr_cpu=torch.tensor([7], dtype=torch.int32),
            num_heads=16,
            head_dim_ckv=512,
            head_dim_kpe=64,
            page_size=1,
            causal=False,
            sm_scale=1.0,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        with get_context().override_server_args(kv_canary="none"):
            fast_mla_decode_plan(wrapper, **plan_kwargs)
        self.assertEqual(wrapper._kv_indptr_buf.tolist(), [0, 1])

        with get_context().override_server_args(kv_canary="log"):
            fast_mla_decode_plan(wrapper, **plan_kwargs)
        rows = FlashInferMLAAttnBackend.physical_rows(
            SimpleNamespace(forward_metadata=DecodeMetadata(wrapper)), SimpleNamespace()
        )
        self.assertEqual(rows.indptr.tolist(), [0, 7])


if __name__ == "__main__":
    unittest.main()
