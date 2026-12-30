import struct
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from mori.io import StatusCode

from sglang.srt.disaggregation.common.utils import pack_int_lists
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori import conn as mori_conn
from sglang.srt.disaggregation.mori.buffers import (
    BufferKeys,
    MoriBufferDesc,
    copy_ranges,
)
from sglang.srt.disaggregation.mori.transport import MoriRemoteBuffers, MoriTransport
from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.mori_utils import mori_peer, mori_peer_layout
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, suite="base-a-test-1-gpu-small-amd")


class _EngineDesc:
    key = "peer"

    @classmethod
    def unpack(cls, value):
        return cls()


class TestMoriDCP(unittest.TestCase):
    def test_registration_parses_dcp_metadata(self):
        payload = [
            b"None",
            b"127.0.0.1",
            b"1234",
            b"peer",
            b"",
            b"",
            b"",
            b"0",
            b"8",
            b"3",
            b"4096",
            b"",
            b"",
            b"8",
            b"3",
            pack_int_lists([[17, 23]], "I"),
            struct.pack("<3I", 11, 17, 23),
        ]

        with patch.object(mori_legacy, "EngineDesc", _EngineDesc):
            info = mori_legacy.parse_register(payload)

        self.assertEqual((info.layout.dcp_size, info.layout.dcp_rank), (8, 3))
        self.assertEqual(info.layout.state_layer_ids, [[17, 23]])
        self.assertEqual(info.layout.kv_layer_ids, [11, 17, 23])

    def test_dispatch_uses_full_destination_indices(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.request_status = {7: mori_conn.KVPoll.WaitingForInput}
        manager.transfer_lock = threading.Lock()
        dst_indices = np.array([100, 200, 300], dtype=np.int32)
        peer = mori_peer("peer", dcp_token_item_lens=[64])
        manager.transfer_infos = {
            7: {
                peer: mori_conn.TransferInfo(
                    room=7,
                    endpoint="127.0.0.1",
                    dst_port=1,
                    engine_key="peer",
                    dst_kv_indices=dst_indices,
                    dst_aux_index=-1,
                    dst_state_indices=[],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            }
        }
        manager.update_status = Mock()
        manager.send_kvcache_dcp = Mock()

        manager._submit_kv_transfer(
            7,
            np.array([9], dtype=np.int32),
            slice(2, 3),
            False,
            num_kv_tokens=13,
        )

        args, kwargs = manager.send_kvcache_dcp.call_args
        self.assertIs(args[2], dst_indices)
        self.assertEqual(kwargs["src_page_offset"], 2)
        self.assertEqual(kwargs["num_kv_tokens"], 13)

    def test_pp_local_descriptors_map_by_layer(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager._local_keys = SimpleNamespace(kv=["src-17", "src-23"])
        manager.kv_args = SimpleNamespace(kv_layer_ids=[17, 23])

        src, dst, count = manager._get_mla_kv_key_slices(
            ["dst-11", "dst-17", "dst-23"], [11, 17, 23]
        )

        self.assertEqual(src, ["src-17", "src-23"])
        self.assertEqual(dst, ["dst-17", "dst-23"])
        self.assertEqual(count, 2)

    def test_tp_mismatch_requires_matching_token_geometry(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.exchange_aux_item_lens = False
        manager.kv_args = SimpleNamespace(
            page_size=64, kv_item_lens=[4096], num_draft_entries=0, aux_data_ptrs=[]
        )
        manager.transport = Mock()
        manager._peers = {}
        manager._peer_engines = {}

        def register(kv_item_len):
            return mori_conn.KVArgsRegisterInfo(
                endpoint="127.0.0.1",
                dst_port=1,
                keys=BufferKeys.for_buffers([], [], []),
                desc=MoriBufferDesc(engine_key="peer", engine_desc=b"", mem_descs=[]),
                layout=mori_peer_layout(
                    attn_tp_size=8, kv_item_len=kv_item_len, dcp_size=8
                ),
                gpu_id=0,
            )

        with self.assertRaisesRegex(RuntimeError, "KV geometry differs"):
            manager._on_register(register(2048))
        self.assertEqual(manager._peers, {})

        manager._on_register(register(4096))
        peer = manager._peers["peer"]
        self.assertTrue(peer.requires_dcp_relayout)
        self.assertEqual(peer.dcp_token_item_lens, [64])


class TestMoriLocalRegistration(CustomTestCase):
    @staticmethod
    def _register(*, kv_len=64, aux_len=8, state_len=32):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.kv_args = SimpleNamespace(
            gpu_id=0,
            kv_data_ptrs=[0x1000],
            kv_data_lens=[kv_len],
            aux_data_ptrs=[0x2000],
            aux_data_lens=[aux_len],
            state_data_ptrs=[[0x3000]],
            state_data_lens=[[state_len]],
        )
        manager._local_keys = BufferKeys.for_buffers([0x1000], [0x2000], [[0x3000]])
        manager.transport = Mock()
        manager._register_local_buffers()
        return manager.transport.register

    def test_only_a_state_buffer_may_be_zero_length(self):
        """Peers accept a None slot only in the state list of the registration
        message, so a zero-length KV or aux buffer must fail at startup instead
        of reaching a peer as None."""
        for field in ("kv_len", "aux_len"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "zero-length"):
                    self._register(**{field: 0})

        register = self._register(state_len=0)
        self.assertEqual(register.call_count, 3)
        self.assertEqual(register.call_args.kwargs["length"], 0)


class TestMoriSynchronousWrite(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.engine = Mock()
        self.transport = MoriTransport(engine=self.engine)
        keys = BufferKeys.for_buffers([1, 2], [], []).kv
        self.engine.register_memory.side_effect = [
            bytearray(b"abcd"),
            bytearray(b"efgh"),
        ]
        self.remote = MoriRemoteBuffers("peer", {k: bytearray(b"----") for k in keys})
        self.copies = []
        for i, key in enumerate(keys):
            self.transport.register(key, ptr=i + 1, length=4, device=0)
            self.copies.append(
                Copy(src=key, dst=key, ranges=copy_ranges([(i, 2 - i, 2)]))
            )

    def test_entire_batch_is_visible_on_return(self):
        """The caller can reuse both sources as soon as write_all succeeds."""

        def post(src, starts, dst, ends, sizes, uids):
            return list(zip(src, starts, dst, ends, sizes, strict=True))

        def wait(batch, *, timeout_ms):
            src, (begin,), dst, (end,), (n,) = batch.pop(0)
            dst[end : end + n] = src[begin : begin + n]
            return StatusCode.IN_PROGRESS if batch else StatusCode.SUCCESS

        self.engine.batch_write.side_effect = post
        self.engine.wait_all.side_effect = wait
        handles = self.transport.write_all(self.remote, self.copies)
        self.assertEqual(list(self.remote.descs.values()), [b"--ab", b"-fg-"])
        self.assertIs(self.transport.status_all(handles).status, Status.DONE)

    def test_failure_does_not_discard_pending_sibling(self):
        """A bounded wait can report a failed copy while another still writes."""
        failed, pending = Mock(), Mock()
        failed.Failed.return_value = True
        failed.Message.return_value = "CQ error"
        failed.InProgress.return_value = failed.Succeeded.return_value = False
        pending.InProgress.return_value = True
        finished = threading.Event()
        pending.Wait.side_effect = finished.set
        self.engine.batch_write.return_value = [failed, pending]
        self.engine.wait_all.return_value = StatusCode.ERR_RDMA_OP
        handles = self.transport.write_all(self.remote, self.copies)
        result = self.transport.status_all(handles)
        self.assertIs(result.status, Status.FAILED)
        self.assertIn("CQ error", result.reason)
        self.assertFalse(result.drain.wait())
        self.assertTrue(finished.is_set())

    def test_timeout_can_drain_without_changing_the_write_result(self):
        """A late successful drain permits release but cannot revive the chunk."""
        pending = Mock()
        pending.InProgress.return_value = True
        finished = threading.Event()
        pending.Wait.side_effect = finished.set
        pending.Succeeded.side_effect = finished.is_set
        self.engine.batch_write.return_value = [pending]
        with patch("sglang.srt.disaggregation.mori.transport.time") as clock:
            clock.monotonic.return_value = 1.0

            def expire(batch, *, timeout_ms):
                clock.monotonic.return_value = 2.0
                return StatusCode.IN_PROGRESS

            self.engine.wait_all.side_effect = expire
            handles = self.transport.write_all(
                self.remote, self.copies[:1], deadline=1.5
            )
        result = self.transport.status_all(handles)
        self.assertTrue(result.timed_out)
        self.assertTrue(result.drain.wait())
        self.assertIs(self.transport.status_all(handles).status, Status.FAILED)


class TestMoriDsaStateElision(unittest.TestCase):
    """State planning must read the dst length of the paired dst entry.

    A prefill PP stage holds a slice of the layers while decode holds all of
    them, so src entry i pairs with dst entry j != i.
    """

    def _send(self, src_layers, dst_layers, src_lens, dst_lens):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.pp_size = 2
        manager.is_mla_backend = True
        manager.attn_tp_size = 1
        indices = np.array([1, 2], dtype=np.int32)

        return manager._swa_dsa_state_copies(
            mori_peer("peer", remote="remote"),
            indices,
            indices,
            [f"s{layer}" for layer in src_layers],
            src_lens,
            [
                None if length == 0 else f"d{layer}"
                for layer, length in zip(dst_layers, dst_lens)
            ],
            dst_lens,
            "dsa",
            src_layers,
            dst_layers,
        )

    def test_dst_elision_is_read_at_the_paired_entry(self):
        copies = self._send([3, 4], [2, 3, 4], [132, 132], [0, 132, 132])
        self.assertEqual([(c.src, c.dst) for c in copies], [("s3", "d3"), ("s4", "d4")])
        for copy in copies:
            self.assertEqual(copy.ranges.tolist(), [[132, 132, 264]])

    def test_elided_dst_entry_is_never_written(self):
        copies = self._send([4, 5], [3, 4, 5], [132, 132], [132, 0, 132])
        self.assertEqual([(c.src, c.dst) for c in copies], [("s5", "d5")])


# GLM-5.2 under PP4: get_pp_indices splits its 78 layers 19/19/20/20;
# the last stage also holds the MTP draft entry.
_DECODE_DSA_ENTRIES = 79
_PP4_STAGES = ((0, 19), (19, 19), (38, 20), (58, 21))


class TestMoriPpDsaStatePairing(CustomTestCase):
    def _manager(self, start_layer, *, hybrid=False):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.pp_size = 4
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = hybrid
        manager.attn_tp_size = 1
        manager.kv_args = SimpleNamespace(prefill_start_layer=start_layer)
        return manager

    def _send_unlabeled_state(
        self, manager, *, state_type, num_src, num_dst=_DECODE_DSA_ENTRIES
    ):
        return manager._swa_dsa_state_copies(
            peer=mori_peer(
                "peer", remote="remote", layout=mori_peer_layout(attn_tp_size=4)
            ),
            src_state_indices=np.array([3, 4, 9], dtype=np.int32),
            dst_state_indices=np.array([7, 8, 12], dtype=np.int32),
            src_keys=[f"P{i}" for i in range(num_src)],
            src_state_item_lens=[64] * num_src,
            dst_keys=[f"D{j}" for j in range(num_dst)],
            dst_state_item_lens=[64] * num_dst,
            state_type=state_type,
            src_layer_ids=[],
            dst_layer_ids=[],
        )

    def test_unpairable_layouts_still_fail_before_any_write(self):
        """Only plain DSA state pairs by stage offset; SWA, a hybrid linear+DSA pool,
        and a stage overrunning the decode entries all raise before any write."""
        for state_type, hybrid, start_layer, num_src, num_dst, error in (
            ("swa", False, 40, 20, _DECODE_DSA_ENTRIES, "requires layer ids"),
            ("dsa", False, 70, 19, _DECODE_DSA_ENTRIES, "do not match prefill pp"),
            # Hybrid, half the layers full attention: decode lists 40 entries,
            # the stage at layer 20 has 10.
            ("dsa", True, 20, 10, 40, "requires layer ids"),
        ):
            with self.subTest(
                state_type=state_type, hybrid=hybrid, start_layer=start_layer
            ):
                manager = self._manager(start_layer, hybrid=hybrid)

                with self.assertRaisesRegex(RuntimeError, error):
                    self._send_unlabeled_state(
                        manager,
                        state_type=state_type,
                        num_src=num_src,
                        num_dst=num_dst,
                    )


if __name__ == "__main__":
    unittest.main()
