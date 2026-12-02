import struct
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from mori.io import StatusCode

from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori import conn as mori_conn
from sglang.srt.disaggregation.mori.buffers import BufferKeys
from sglang.srt.disaggregation.mori.transport import MoriTransport
from sglang.test.ci.ci_register import register_amd_ci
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
            mori_conn.pack_int_lists([[17, 23]], "I"),
            struct.pack("<3I", 11, 17, 23),
        ]

        with patch.object(mori_conn, "EngineDesc", _EngineDesc):
            info = mori_conn.KVArgsRegisterInfo.from_zmq(payload)

        self.assertEqual((info.dst_dcp_size, info.dst_dcp_rank), (8, 3))
        self.assertEqual(info.dst_state_layer_ids, [[17, 23]])
        self.assertEqual(info.dst_kv_layer_ids, [11, 17, 23])

    def test_dispatch_uses_full_destination_indices(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.request_status = {7: mori_conn.KVPoll.WaitingForInput}
        manager.transfer_lock = threading.Lock()
        dst_indices = np.array([100, 200, 300], dtype=np.int32)
        manager.transfer_infos = {
            7: {
                "peer": mori_conn.TransferInfo(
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
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(requires_dcp_relayout=True)
        }
        manager.update_status = Mock()
        manager.send_kvcache_dcp = Mock(return_value=[])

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
        manager.kv_args = SimpleNamespace(
            page_size=64, kv_item_lens=[4096], num_draft_entries=0, aux_data_ptrs=[]
        )
        manager.decode_kv_args_table = {}
        manager.transport = Mock()
        manager._peers = {}
        info = mori_conn.KVArgsRegisterInfo(
            endpoint="127.0.0.1",
            dst_port=1,
            engine_desc=SimpleNamespace(key="peer"),
            dst_kv_mem_descs=[],
            dst_aux_mem_descs=[],
            dst_state_mem_descs=[],
            gpu_id=0,
            decode_tp_size=8,
            decode_tp_rank=0,
            dst_kv_item_len=2048,
            dst_state_item_lens=[],
            dst_state_dim_per_tensor=[],
            dst_dcp_size=8,
        )

        with self.assertRaisesRegex(RuntimeError, "KV geometry differs"):
            manager._add_remote_peer(info)

        info.dst_kv_item_len = 4096
        manager._add_remote_peer(info)
        self.assertTrue(info.requires_dcp_relayout)
        self.assertEqual(info.dcp_token_item_lens, [64])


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


class TestMoriDsaStateElision(unittest.TestCase):
    """_send_swa_dsa_state must read the dst length of the paired dst entry.

    A prefill PP stage holds a slice of the layers while decode holds all of
    them, so src entry i pairs with dst entry j != i.
    """

    def _send(self, src_layers, dst_layers, src_lens, dst_lens):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.pp_size = 2
        manager.is_mla_backend = True
        manager.attn_tp_size = 1
        manager._build_contiguous_transfer_plan = Mock(return_value="plan")
        manager._submit_batch_transfer_plan = Mock(return_value=[])
        manager._peers = {"peer": SimpleNamespace(remote="remote")}
        indices = np.array([1, 2], dtype=np.int32)

        manager._send_swa_dsa_state(
            SimpleNamespace(decode_tp_size=1, engine_key="peer"),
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
        return manager._submit_batch_transfer_plan.call_args_list

    def test_dst_elision_is_read_at_the_paired_entry(self):
        # Decode elided layer 2 only. Both prefill layers must still be sent;
        # reading dst_lens[i] instead of dst_lens[j] drops layer 3.
        calls = self._send([3, 4], [2, 3, 4], [132, 132], [0, 132, 132])
        self.assertEqual(
            calls,
            [
                call(remote="remote", src="s3", dst="d3", plan="plan"),
                call(remote="remote", src="s4", dst="d4", plan="plan"),
            ],
        )

    def test_elided_dst_entry_is_never_written(self):
        # Decode elided layer 4. Writing to it would use a None descriptor.
        calls = self._send([4, 5], [3, 4, 5], [132, 132], [132, 0, 132])
        self.assertEqual(
            calls, [call(remote="remote", src="s5", dst="d5", plan="plan")]
        )


class TestMoriCoalescedTransfers(CustomTestCase):
    @staticmethod
    def _manager(coalesce):
        """A prefill manager with one peer and a two-layer MLA pool."""
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.enable_deferred_decode_kv_release = True
        manager._coalesce_transfers = coalesce
        manager._submission_local = mori_conn._SubmissionLocal()
        manager.request_status = {7: mori_conn.KVPoll.WaitingForInput}
        manager.transfer_lock = threading.Lock()
        manager.is_mla_backend = True
        manager.kv_args = SimpleNamespace(kv_item_lens=[64, 16])
        manager._local_keys = SimpleNamespace(kv=["s0", "s1"], state=())
        manager._peers = {
            "peer": SimpleNamespace(
                remote="remote", keys=SimpleNamespace(kv=["d0", "d1"])
            )
        }
        manager.transfer_infos = {
            7: {
                "peer": SimpleNamespace(
                    engine_key="peer",
                    is_dummy=False,
                    dst_kv_indices=np.array([5, 6, 9], dtype=np.int32),
                    dst_aux_index=-1,
                )
            }
        }
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(
                engine_key="peer", requires_dcp_relayout=False, dst_kv_layer_ids=None
            )
        }
        manager.update_status = Mock()
        manager.transport = Mock()
        manager.transport.write_all.side_effect = lambda remote, copies: [
            object() for _ in copies
        ]
        return manager

    _CHUNK = TransferKVChunk(
        room=7,
        prefill_kv_indices=np.array([1, 2, 4], dtype=np.int32),
        index_slice=slice(0, 3),
        is_last_chunk=True,
        prefill_aux_index=None,
        state_indices=None,
    )

    def _posts(self, coalesce):
        """Handles returned, posts made, and the copies posted in order."""
        manager = self._manager(coalesce)
        handles = manager._submit_transfer_chunk(self._CHUNK)
        posts = [c.kwargs["copies"] for c in manager.transport.write_all.call_args_list]
        copies = [(c.src, c.dst, c.ranges.tolist()) for post in posts for c in post]
        return len(handles), len(posts), copies

    def test_one_post_carries_the_per_layer_copies_in_order(self):
        num_handles, num_posts, copies = self._posts(coalesce=False)
        self.assertEqual((num_handles, num_posts), (2, 2))
        self.assertEqual(self._posts(coalesce=True), (2, 1, copies))

    def test_rejected_post_hands_its_posted_copies_to_the_drainer(self):
        """The engine keeps a pointer to the status of every copy it posted, so
        when a later copy makes the post raise, the handles of that post must
        reach the drainer instead of being dropped in flight."""

        def reject_second_copy(*args):
            args[5][0].SetCode(StatusCode.IN_PROGRESS)
            raise RuntimeError("rejected")

        engine = Mock()
        engine._engine.BatchWrite.side_effect = reject_second_copy
        transport = MoriTransport(engine=engine)
        transport._registrations = {"s0": "src0", "s1": "src1"}
        manager = self._manager(coalesce=True)
        manager.transport = transport
        manager._peers["peer"].remote = SimpleNamespace(
            descs={"d0": "dst0", "d1": "dst1"}
        )

        with self.assertRaisesRegex(
            mori_conn._MoriTransferSubmissionError, "rejected"
        ) as raised:
            manager._submit_transfer_chunk(self._CHUNK)

        posted = engine._engine.BatchWrite.call_args.args[5][:1]
        self.assertEqual([h.transfer_status for h in raised.exception.statuses], posted)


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
        manager._build_contiguous_transfer_plan = Mock(return_value="plan")
        manager._submit_batch_transfer_plan = Mock(return_value=[])
        manager._peers = {"peer": SimpleNamespace(remote="remote")}
        return manager

    def _send_unlabeled_state(
        self, manager, *, state_type, num_src, num_dst=_DECODE_DSA_ENTRIES
    ):
        manager._send_swa_dsa_state(
            peer_info=SimpleNamespace(decode_tp_size=4, engine_key="peer"),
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

    def test_each_stage_writes_decode_entries_at_its_layer_offset(self):
        """DSA state has no layer ids, so a PP>1 prefill used to fail every state send;
        each stage must write its entries from its first layer, draft included."""
        for start_layer, num_src in _PP4_STAGES:
            with self.subTest(start_layer=start_layer):
                manager = self._manager(start_layer)

                self._send_unlabeled_state(manager, state_type="dsa", num_src=num_src)

                self.assertEqual(
                    manager._submit_batch_transfer_plan.call_args_list,
                    [
                        call(
                            remote="remote",
                            src=f"P{i}",
                            dst=f"D{start_layer + i}",
                            plan="plan",
                        )
                        for i in range(num_src)
                    ],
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

                manager._submit_batch_transfer_plan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
