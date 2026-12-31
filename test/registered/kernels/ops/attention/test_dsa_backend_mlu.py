"""Check MLU sparse attention reads only the selected physical KV slots.

Noncontiguous slots and -1 padding must give the expected attention output,
regardless of unrelated cache contents, in both prefill and decode.
Padded idle batches preserve metadata until the next real decode refreshes it.
IndexShare reuses selected lengths without carrying them across new selections
or graph metadata refresh; captured reductions read current inputs on replay.
No model weights or server are needed.

Run on one MLU:
    python test/registered/kernels/ops/attention/test_dsa_backend_mlu.py
"""

import unittest
from types import SimpleNamespace as NS

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.kernels.ops.attention.topk_page_table_mlu import topk_page_table_transform_
from sglang.srt.hardware_backend.mlu.attention.dsa_backend import (
    MLUDSAForwardMetadata,
)
from sglang.srt.hardware_backend.mlu.memory_pool import MLUMLATokenToKVPool
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kernels.dsa_indexer_mlu import create_mlu_dsa_backend
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


class _SlotReductions(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.ge.Scalar, torch.ops.aten.sum.dim_IntList):
            self.operations.append(func)
        return func(*args, **(kwargs or {}))


class TestMLUDSABackend(CustomTestCase):
    def _create_context_lengths_fixture(self, mode):
        backend = create_mlu_dsa_backend(
            req_to_token=torch.empty(0, 0, dtype=torch.int32),
            token_to_kv_pool=NS(get_key_buffer=lambda layer_id: torch.zeros(1, 1, 4)),
        )
        backend.forward_metadata = MLUDSAForwardMetadata(
            block_tables=torch.empty(0), seq_lens=torch.empty(0), query_len_sum=2
        )
        # Expose the lengths passed to the external attention kernel.
        backend._forward_mla_cached_kv_attention = lambda q, layer, k_cache, **kwargs: (
            kwargs["context_lens"][:, None].expand(-1, 4)
        )
        layer = NS(
            layer_id=0,
            tp_q_head_num=1,
            tp_k_head_num=1,
            qk_head_dim=4,
            v_head_dim=4,
            logit_cap=0,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
        )
        batch = NS(forward_mode=mode, batch_size=2)
        q = torch.zeros(2, 1, 4)

        def forward(layer_id, slots):
            layer.layer_id = layer_id
            return backend.forward(
                q=q,
                k=q,
                v=None,
                layer=layer,
                forward_batch=batch,
                save_kv_cache=False,
                topk_indices=slots,
            )[:, 0]

        return backend, batch, forward

    def test_context_lengths_reused_until_new_selections(self):
        """IndexShare reuses lengths, while a new producer or layout recomputes."""
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                backend, batch, forward = self._create_context_lengths_fixture(mode)
                slots = torch.tensor([[0, 5, -1], [-1, -1, -1]], dtype=torch.int32)
                with _SlotReductions() as reductions:
                    for layer_id in range(3):
                        torch.testing.assert_close(
                            forward(layer_id, slots.view_as(slots)),
                            torch.tensor([2, 0], dtype=torch.int32),
                        )
                    self.assertEqual(len(reductions.operations), 2)
                    backend.get_indexer_metadata(layer_id=3, forward_batch=batch)
                    slots.copy_(torch.tensor([[0, -1, -1], [7, 8, 9]]))
                    for layer_id in (3, 4):
                        torch.testing.assert_close(
                            forward(layer_id, slots),
                            torch.tensor([1, 3], dtype=torch.int32),
                        )
                    self.assertEqual(len(reductions.operations), 4)
                    torch.testing.assert_close(
                        forward(5, slots[:, :2]),
                        torch.tensor([1, 2], dtype=torch.int32),
                    )
                    forward(7, slots[:, :2])
                    self.assertEqual(len(reductions.operations), 8)

    def test_context_lengths_captured_after_graph_metadata_refresh(self):
        """A warmed bucket must capture a reduction, not retain warmup lengths."""
        backend, batch, forward = self._create_context_lengths_fixture(
            ForwardMode.DECODE
        )
        metadata = backend.forward_metadata
        metadata.graph_chunk_size = 2
        backend.decode_cuda_graph_metadata = {(ForwardMode.DECODE, 2): metadata}
        slots = torch.tensor([[0, 5, -1], [-1, -1, -1]], dtype=torch.int32)
        forward(0, slots)

        def adjacent_layers(selections):
            backend.init_forward_metadata_out_graph(batch)
            return torch.stack(
                [forward(layer_id, selections) for layer_id in (1, 2, 3)]
            )

        graph = make_fx(adjacent_layers)(slots)
        targets = [node.target for node in graph.graph.nodes]
        self.assertEqual(targets.count(torch.ops.aten.ge.Scalar), 1)
        self.assertEqual(targets.count(torch.ops.aten.sum.dim_IntList), 1)
        for values, lengths in (
            ([[0, -1, -1], [7, 8, 9]], [1, 3]),
            ([[-1, -1, -1], [0, -1, -1]], [0, 1]),
        ):
            slots.copy_(torch.tensor(values))
            torch.testing.assert_close(
                graph(slots), torch.tensor([lengths] * 3, dtype=torch.int32)
            )

    def test_decode_metadata_survives_padded_idle(self):
        """Dummy idle tokens must not replace the last active batch's metadata."""
        backend = create_mlu_dsa_backend(
            req_to_token=torch.arange(64, 448, dtype=torch.int32).reshape(2, 192),
            token_to_kv_pool=None,
        )
        batch = NS(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=torch.zeros(2, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens_cpu=torch.tensor([63, 65], dtype=torch.int32),
        )
        batch.seq_lens = batch.seq_lens_cpu
        backend.init_forward_metadata(batch)
        previous = backend.forward_metadata

        batch.forward_mode = ForwardMode.IDLE
        batch.req_pool_indices = torch.zeros(2, dtype=torch.int64)
        batch.seq_lens_cpu = batch.seq_lens = torch.ones(2, dtype=torch.int32)
        backend.init_forward_metadata(batch)
        self.assertIs(backend.forward_metadata, previous)

        batch.forward_mode = ForwardMode.DECODE
        batch.req_pool_indices = torch.tensor([1, 0])
        batch.seq_lens_cpu = batch.seq_lens = torch.tensor([129, 65], dtype=torch.int32)
        backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        torch.testing.assert_close(
            metadata.block_tables,
            torch.tensor([[4, 5, 6], [1, 2, 3]], dtype=torch.int32),
        )
        torch.testing.assert_close(metadata.seq_lens, batch.seq_lens)

    def test_prefill_slot_mapping_tile_tails(self):
        """Both tile tails must preserve request IDs and padding in place."""
        table = torch.tensor([[7, 2, 0], [4, 9, 0]], dtype=torch.int32)
        rows = torch.arange(1025) % 2
        positions = torch.arange(2051, dtype=torch.int32) % 128
        positions[::3] = -1
        indices = positions.repeat(rows.numel(), 1).to("mlu")

        slots = topk_page_table_transform_(
            indices=indices,
            page_table=table.to("mlu")[:, :2],
            row_batch=rows.to("mlu"),
            page_size=64,
        )
        token_table = (table[:, :2, None] * 64 + torch.arange(64)).flatten(1)
        expected = token_table[rows[:, None], positions.clamp_min(0).long()]
        expected[:, positions < 0] = -1
        self.assertIs(slots, indices)
        torch.testing.assert_close(slots.cpu(), expected.int(), rtol=0, atol=0)

    def test_reads_only_selected_physical_slots(self):
        """Sparse slots address individual tokens; padding and other KV are ignored."""
        with get_parallel().override(attn_dcp_size=1, dcp_enabled=False):
            pool = MLUMLATokenToKVPool(
                size=192,
                page_size=64,
                dtype=torch.bfloat16,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=1,
                device="mlu",
                enable_memory_saver=False,
            )
        backend = create_mlu_dsa_backend(
            req_to_token=torch.empty(0, 0, dtype=torch.int32, device="mlu"),
            token_to_kv_pool=pool,
        )
        backend.forward_metadata = MLUDSAForwardMetadata(
            block_tables=torch.empty(0), seq_lens=torch.empty(0), query_len_sum=2
        )
        layer = NS(
            layer_id=0,
            tp_q_head_num=8,
            tp_k_head_num=1,
            qk_head_dim=576,
            v_head_dim=512,
            scaling=576**-0.5,
            logit_cap=0,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
        )
        q = torch.zeros(2, 8, 576, device="mlu", dtype=torch.bfloat16)
        k = torch.zeros(2, 1, 576, device="mlu", dtype=torch.bfloat16)
        selected = torch.tensor(
            [[129, 63, -1], [63, -1, -1]], device="mlu", dtype=torch.int32
        )
        # Q=0 gives equal weights: (6+2)/2=4 for row 0, and 2 for row 1.
        expected = torch.tensor([4, 2], dtype=torch.bfloat16)[:, None].expand(
            2, 8 * 512
        )
        cache = pool.get_key_buffer(0)
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            for background in (100, 1000):
                with self.subTest(mode=mode, background=background):
                    cache.fill_(background)
                    cache[63] = 2
                    cache[129] = 6
                    actual = backend.forward(
                        q=q,
                        k=k,
                        v=None,
                        layer=layer,
                        forward_batch=NS(forward_mode=mode),
                        save_kv_cache=False,
                        topk_indices=selected,
                    )
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
