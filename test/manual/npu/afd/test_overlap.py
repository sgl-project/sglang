"""V4 slot partition tests. Run in the SGLang environment without loading weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.afd.attention import (
    RemoteExperts,
    static_idle_probe,
)
from sglang.srt.hardware_backend.npu.afd.overlap import _split_cache, bind_decode_slots
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc
from sglang.srt.model_executor.forward_mode import ForwardMode


def child(lens, span, prefixes=None):
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor(lens),
        forward_mode=ForwardMode.DECODE if prefixes is None else ForwardMode.EXTEND,
        extend_prefix_lens_cpu=prefixes,
        tbo_parent_token_range=span,
    )


class TestDispatchOrder(unittest.TestCase):
    def test_static_idle_probe(self):
        from sglang.srt.hardware_backend.npu.afd import attention, cam

        remote = Mock(spec=RemoteExperts, rank=0)
        remote.modules.return_value = [remote]
        remote.cfg = SimpleNamespace(
            transport="async", elastic_dir="", executor="layered"
        )
        remote.link = Mock(cfg=SimpleNamespace(ffn=8))
        with (
            patch.object(attention, "time") as clock,
            patch.object(cam, "IDLE_CHECK_SECONDS", 10),
            patch.object(torch, "npu", create=True) as npu,
        ):
            clock.monotonic.side_effect = [0, 10, 19, 20, 30]
            idle = static_idle_probe(remote)
            idle(1)  # real traffic
            idle(1)  # too early
            remote.link.send_probe.assert_not_called()
            idle(1)
            idle(2)  # traffic resumed
            remote.link.send_probe.assert_called_once_with(0)
            npu.current_stream.return_value.synchronize.assert_called_once()
        remote.rank = 1
        self.assertIsNone(static_idle_probe(remote))

    def test_tp_rows_with_padding(self):
        from sglang.srt.models.deepseek_common import moe_transport

        for n in (1, 3, 4, 5, 6, 7, 8):
            x = torch.arange(n * 2).reshape(n, 2)
            chunks = x.tensor_split(4)
            rows = [len(t) for t in chunks]
            padded = x.new_full((4, max(rows), 2), -1)
            for i, t in enumerate(chunks):
                padded[i, : len(t)] = t

            def gather(out, local):
                out.copy_(padded.flatten(0, 1))

            with patch.object(moe_transport, "attn_tp_all_gather_into_tensor", gather):
                result = moe_transport._attn_tp_all_gather_chunks(
                    chunks[-1], rows, afd=True
                )
            torch.testing.assert_close(result, x)

    def test_sync_before_header(self):
        events = []

        def dispatch(layer, x, ids, weights):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            events.append((layer, len(x)))
            return x

        remote = SimpleNamespace(
            link=SimpleNamespace(dispatch=dispatch, combine=lambda x: x),
            shape=SimpleNamespace(route_on_ffn=True, hash_layers=0),
            cfg=SimpleNamespace(max_tokens=2),
            layer=2,
        )
        moe = SimpleNamespace(_forward_shared_experts=lambda x: x)
        x = torch.ones(3, 4)
        with patch.object(torch, "npu", create=True) as npu:
            npu.current_stream.return_value.synchronize.side_effect = lambda: (
                events.append("ready")
            )
            for wait in (True, False):
                events.clear()
                remote.sync_before_dispatch = wait
                work = RemoteExperts.start(remote, moe, x, None, None)
                out, shared = RemoteExperts.finish(remote, work)
                self.assertEqual(events, (["ready"] if wait else []) + [(2, 2), (2, 1)])
                torch.testing.assert_close(out, x)
                self.assertIs(shared, x)

    def test_hash_ids_follow_activation_chunks(self):
        chunks = []

        def dispatch(layer, x, ids, weights, *, input_ids):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            chunks.append(input_ids.tolist())
            return x

        remote = SimpleNamespace(
            link=SimpleNamespace(dispatch=dispatch, combine=lambda x: x),
            shape=SimpleNamespace(route_on_ffn=True, hash_layers=3),
            cfg=SimpleNamespace(max_tokens=2),
            layer=1,
            sync_before_dispatch=False,
        )
        moe = SimpleNamespace(_forward_shared_experts=lambda x: x)
        x = torch.ones(5, 4)
        ids = torch.tensor([17, 3, 21, 6, 7])
        with self.assertRaisesRegex(ValueError, "one input ID"):
            RemoteExperts.start(remote, moe, x, None, ids[:-1])
        work = RemoteExperts.start(remote, moe, x, None, ids)
        out, shared = RemoteExperts.finish(remote, work)
        self.assertEqual(chunks, [[17, 3], [21, 6], [7]])
        torch.testing.assert_close(out, x)
        self.assertIs(shared, x)


class TestSlotPartition(unittest.TestCase):
    def test_local_split_minimum(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.afd.overlap import prepare_local_batch

        with (
            envs.SGLANG_NPU_AFD_DBO_PREFILL_MIN_TOKENS.override(256),
            envs.SGLANG_NPU_AFD_DBO_DECODE_MIN_TOKENS.override(16),
        ):
            for mode, n in ((ForwardMode.EXTEND, 255), (ForwardMode.DECODE, 15)):
                batch = SimpleNamespace(
                    forward_mode=mode, input_ids=range(n), tbo_children=None
                )
                prepare_local_batch(batch)
                self.assertIsNone(batch.tbo_children)

    def test_graph_decode_padding(self):
        parent = SimpleNamespace(
            batch_size=8,
            num_padding=2,
            positions=torch.arange(8),
            seq_lens_cpu=torch.tensor([128, 9, 12, 13, 256, 16, 4, 128]),
            out_cache_loc_dsv4=DSV4OutCacheLoc(
                torch.arange(6),
                torch.arange(6) + 10,
                torch.tensor([20, 21, 22, 23, 0, 0]),
                torch.tensor([30, 31]),
            ),
        )
        a, b = (SimpleNamespace(batch_size=4) for _ in range(2))
        bind_decode_slots(parent, a, slice(None, 4))
        bind_decode_slots(parent, b, slice(4, None))
        left, right = a.out_cache_loc_dsv4, b.out_cache_loc_dsv4
        self.assertEqual((a.num_padding, b.num_padding), (0, 2))
        self.assertEqual(left.out_c4_loc.tolist(), [20, 21])
        self.assertEqual(right.out_c4_loc.tolist(), [22, 23])
        self.assertEqual(left.out_c128_loc.tolist(), [30])
        self.assertEqual(right.out_c128_loc.tolist(), [31])
        self.assertEqual(right.out_swa_loc.tolist(), [14, 15])
        self.assertEqual(b.positions.tolist(), [4, 5, 6, 7])
        parent.num_padding = 5
        bind_decode_slots(parent, b, slice(4, None))
        self.assertEqual(b.num_padding, 4)
        self.assertEqual(b.out_cache_loc_dsv4.out_c4_loc.numel(), 0)

    def test_decode_padding(self):
        bundle = DSV4OutCacheLoc(
            torch.arange(4),
            torch.arange(4) + 10,
            torch.tensor([20, 21, 0, 0]),
            torch.tensor([30]),
        )
        a, b = _split_cache(bundle, [child([11, 9], (0, 2)), child([12, 128], (2, 4))])
        self.assertEqual(a.out_c4_loc.numel(), 0)
        self.assertEqual(b.out_c4_loc.tolist(), [20, 21])
        self.assertEqual(a.out_c128_loc.numel(), 0)
        self.assertEqual(b.out_c128_loc.tolist(), [30])
        self.assertEqual(b.out_swa_loc.tolist(), [12, 13])

    def test_graph_sparse_compression(self):
        # A zero length and padding must not consume compacted slots.
        parent = SimpleNamespace(
            batch_size=6,
            num_padding=1,
            positions=torch.arange(6),
            seq_lens_cpu=torch.tensor([0, 128, 4, 256, 127, 128]),
            out_cache_loc_dsv4=DSV4OutCacheLoc(
                torch.arange(5), torch.arange(5), None, torch.tensor([7, 8])
            ),
        )
        right = SimpleNamespace(batch_size=3)
        bind_decode_slots(parent, right, slice(3, None))
        self.assertIsNone(right.out_cache_loc_dsv4.out_c4_loc)
        self.assertEqual(right.out_cache_loc_dsv4.out_c128_loc.tolist(), [8])

    def test_compact_positions_with_prefix(self):
        # Prefix 123, then two chunks of 4 and 6. C128 closes in the second.
        bundle = DSV4OutCacheLoc(
            torch.arange(10),
            torch.arange(10) + 10,
            torch.tensor([1, 2, 3]),
            torch.tensor([41]),
        )
        a, b = _split_cache(
            bundle, [child([127], (0, 4), [123]), child([133], (4, 10), [127])]
        )
        self.assertEqual(a.out_full_loc.tolist(), [0, 1, 2, 3])
        self.assertEqual(a.out_c4_loc.tolist(), [1])
        self.assertEqual(b.out_c4_loc.tolist(), [2, 3])
        self.assertEqual(a.out_c128_loc.numel(), 0)
        self.assertEqual(b.out_c128_loc.tolist(), [41])


if __name__ == "__main__":
    unittest.main()
