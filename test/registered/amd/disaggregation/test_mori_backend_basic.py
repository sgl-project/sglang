import struct
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from sglang.srt.disaggregation.common.messages import AbortNotificationV2
from sglang.srt.disaggregation.common.utils import pack_int_lists
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mori import conn as mori_conn
from sglang.srt.disaggregation.mori.buffers import BufferKeys
from sglang.srt.disaggregation.mori.wire import legacy as mori_legacy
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
            pack_int_lists([[17, 23]], "I"),
            struct.pack("<3I", 11, 17, 23),
        ]

        with patch.object(mori_legacy, "EngineDesc", _EngineDesc):
            info = mori_legacy.parse_register(payload)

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
            "peer": SimpleNamespace(
                requires_dcp_relayout=True,
                aux_layout_error=None,
            )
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
        manager.exchange_aux_item_lens = False
        manager.kv_args = SimpleNamespace(
            page_size=64, kv_item_lens=[4096], num_draft_entries=0, aux_data_ptrs=[]
        )
        manager.decode_kv_args_table = {}
        manager.transport = Mock()
        manager._peers = {}
        info = mori_conn.KVArgsRegisterInfo(
            endpoint="127.0.0.1",
            dst_port=1,
            engine_key="peer",
            engine_desc=b"",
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


class TestMoriRetarget(unittest.TestCase):
    """A decode engine gives a room up with the request kept (ABORT with
    ``keep``, a hand-over between decode engines): the room is the next
    receiver's, and what was queued for the first one is dropped."""

    ROOM = 7
    PAGES = np.array([4, 5], dtype=np.int32)

    def _manager(self):
        manager = object.__new__(mori_conn.MoriKVManager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.is_mla_backend = False
        manager.enable_deferred_decode_kv_release = True
        manager.deferred_bootstrap = None
        manager.request_status, manager.transfer_infos = {}, {}
        manager.req_to_decode_prefix_len, manager.failure_records = {}, {}
        manager.decode_kv_args_table = {
            key: SimpleNamespace(requires_dcp_relayout=False, aux_layout_error=None)
            for key in "AB"
        }
        manager._peer_engines = {("a", 1): "A", ("b", 1): "B"}
        for lock in (
            "transfer_lock",
            "_status_lock",
            "failure_lock",
            "_abort_ack_lock",
        ):
            setattr(manager, lock, threading.Lock())
        manager._retarget_epoch, manager._parked_infos = {}, {}
        manager._retarget_unarmed = set()
        manager._staging_outstanding, manager._deferred_ack_targets = {}, {}
        manager._deferred_ack_poisoned_rooms = set()
        manager._num_shards, manager._transfer_queues = 1, [Mock()]
        manager._submission_local = mori_conn._SubmissionLocal()
        manager.transport = SimpleNamespace(
            status_all=lambda statuses: SimpleNamespace(status=None)
        )
        manager._send_abort_ack = Mock()
        manager.send_kv_status_message = Mock()
        manager.send_kvcache = Mock(return_value=[])
        # the scheduler opens the room, then engine A's rows come
        manager.update_status(self.ROOM, mori_conn.KVPoll.Bootstrapping)
        manager._on_transfer(self._rows("A", prefix=256))
        return manager

    def _rows(self, engine, prefix=None):
        return mori_conn.TransferInfo(
            room=self.ROOM,
            endpoint=engine.lower(),
            dst_port=1,
            engine_key=engine,
            dst_kv_indices=np.array([0, 1], dtype=np.int32),
            dst_aux_index=-1,
            dst_state_indices=[],
            required_dst_info_num=1,
            is_dummy=False,
            decode_prefix_len=prefix,
        )

    def _abort(self, engine, keep=True):
        return AbortNotificationV2(
            room=self.ROOM,
            decode_ip=engine.lower(),
            decode_port=1,
            generation=1,
            keep=keep or None,
        )

    def _queued(self, manager, last=True):
        """The chunk a send queues, as the transfer worker takes it."""
        manager._transfer_queues[0].put.reset_mock()
        manager.add_transfer_request(
            self.ROOM, self.PAGES, slice(0, 2), last, aux_index=0 if last else None
        )
        calls = manager._transfer_queues[0].put.call_args_list
        return calls[0].args[0] if calls else None

    def test_keep_returns_the_room_to_bootstrapping_and_the_request_stays(self):
        KVPoll = mori_conn.KVPoll
        manager = self._manager()
        self.assertEqual(manager.request_status[self.ROOM], KVPoll.WaitingForInput)
        manager.update_status(self.ROOM, KVPoll.Transferring)  # a chunk went out
        manager._on_abort_notification(self._abort("A"))
        self.assertEqual(
            (
                manager.request_status[self.ROOM],
                manager.transfer_infos,
                manager.req_to_decode_prefix_len,
                manager.failure_records,
            ),
            (KVPoll.Bootstrapping, {}, {}, {}),
        )
        self.assertEqual(
            (manager._retarget_epoch, manager._retarget_unarmed),
            ({self.ROOM: 1}, {self.ROOM}),
        )
        # engine A's rows are written no more: the ACK it frees them on
        manager._send_abort_ack.assert_called_once()
        # and no chunk goes out until the scheduler has reset the request
        self.assertIsNone(self._queued(manager, last=False))
        # the same message without ``keep`` ends the request, as before
        manager._on_abort_notification(self._abort("A", keep=False))
        self.assertEqual(manager.request_status[self.ROOM], KVPoll.Failed)

    def test_the_next_receivers_rows_wait_for_the_room_and_take_it_at_rearm(self):
        KVPoll = mori_conn.KVPoll
        for first in ("rows", "keep"):
            with self.subTest(first=first):
                manager = self._manager()
                if first == "rows":  # engine B's rows overtake engine A's keep
                    manager._on_transfer(self._rows("B", prefix=512))
                    self.assertEqual(list(manager.transfer_infos[self.ROOM]), ["A"])
                    manager._on_abort_notification(self._abort("A"))
                else:  # or come before the scheduler has reset the request
                    manager._on_abort_notification(self._abort("A"))
                    manager._on_transfer(self._rows("B", prefix=512))
                self.assertEqual(
                    (
                        manager.request_status[self.ROOM],
                        manager.transfer_infos,
                        list(manager._parked_infos[self.ROOM]),
                    ),
                    (KVPoll.Bootstrapping, {}, ["B"]),
                )
                self.assertTrue(manager.rearm_room(self.ROOM))
                self.assertFalse(manager.rearm_room(self.ROOM))
                self.assertEqual(
                    (
                        list(manager.transfer_infos[self.ROOM]),
                        manager.request_status[self.ROOM],
                        manager.req_to_decode_prefix_len[self.ROOM],
                        manager._parked_infos,
                    ),
                    (["B"], KVPoll.WaitingForInput, 512, {}),
                )
                self.assertEqual(self._queued(manager).retarget_epoch, 1)
                # engine A, late: neither its rows nor its keep touch engine B's room
                manager._on_transfer(self._rows("A"))
                manager._on_abort_notification(self._abort("A"))
                self.assertEqual(
                    (
                        list(manager.transfer_infos[self.ROOM]),
                        manager.request_status[self.ROOM],
                        manager._parked_infos[self.ROOM],
                    ),
                    (["B"], KVPoll.WaitingForInput, {}),
                )

    def test_a_chunk_queued_for_the_first_receiver_is_dropped_and_fails_nothing(self):
        KVPoll = mori_conn.KVPoll
        manager = self._manager()
        stale = self._queued(manager)  # the last chunk, cut for engine A's rows
        manager._on_abort_notification(self._abort("A"))
        manager.rearm_room(self.ROOM)
        manager._on_transfer(self._rows("B"))
        self.assertEqual(
            manager._submit_kv_transfer(
                self.ROOM,
                self.PAGES,
                slice(0, 2),
                True,
                aux_index=0,
                retarget_epoch=stale.retarget_epoch,
            ),
            [],
        )
        self.assertTrue(manager._process_transfer_chunk(stale))
        manager._conclude_last_chunk(stale)
        manager._handle_submission_failure(
            stale, mori_conn._MoriTransferSubmissionError("boom", [])
        )
        manager.send_kvcache.assert_not_called()
        manager.send_kv_status_message.assert_not_called()
        self.assertEqual(
            (manager.request_status[self.ROOM], manager.failure_records),
            (KVPoll.WaitingForInput, {}),
        )
        # the chunk cut again for engine B goes out and concludes the room for it
        self.assertTrue(manager._process_transfer_chunk(self._queued(manager)))
        manager.send_kvcache.assert_called_once()
        self.assertEqual(manager.request_status[self.ROOM], KVPoll.Success)
        self.assertEqual(
            manager.send_kv_status_message.call_args.kwargs,
            dict(
                targets=[("b", 1)],
                bootstrap_room=self.ROOM,
                status=KVPoll.Success,
                failure_reason=None,
            ),
        )

    def test_a_concluded_room_and_another_engines_room_are_left_alone(self):
        KVPoll = mori_conn.KVPoll
        for status in (KVPoll.Success, KVPoll.Failed):
            with self.subTest(status=status):
                manager = self._manager()
                manager.request_status[self.ROOM] = status
                manager._on_abort_notification(self._abort("A"))
                self.assertEqual(
                    (
                        manager.request_status[self.ROOM],
                        list(manager.transfer_infos[self.ROOM]),
                        manager._retarget_unarmed,
                    ),
                    (status, ["A"], set()),
                )
                # acknowledged all the same: engine A reads the room's status then
                manager._send_abort_ack.assert_called_once()
        manager = self._manager()
        manager._on_transfer(self._rows("B"))
        manager._on_abort_notification(self._abort("B"))  # B drops its copy
        self.assertEqual(
            (
                manager.request_status[self.ROOM],
                list(manager.transfer_infos[self.ROOM]),
                manager._parked_infos[self.ROOM],
                manager._retarget_unarmed,
            ),
            (KVPoll.WaitingForInput, ["A"], {}, set()),
        )

    def _sender(self, manager):
        manager.defer_decode_allocation, manager.bootstrap_timeout = False, 1
        sender = object.__new__(mori_conn.MoriKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, self.ROOM
        sender.curr_idx, sender._owns_bootstrap_room = 2, True
        sender.init_time = 0.0  # the request came long before the bootstrap timeout
        sender.conclude_state, sender.trace_ctx = None, Mock()
        return sender

    def test_a_plain_abort_ends_the_request_of_a_room_that_was_given_up(self):
        """The engine that handed the request over sends it (no ACK asked) when
        no engine comes for the room any more; the next receiver's own abort
        keeps the request. In whichever order the two come, the room fails, and
        the request with it at the scheduler's next poll."""
        KVPoll = mori_conn.KVPoll
        end = AbortNotificationV2(room=self.ROOM, decode_ip="a", decode_port=1)
        for aborts in (
            (end,),  # before the scheduler has reset the request
            ("B", end),  # once engine B has the room
            ("B", self._abort("B"), end),
            ("B", end, self._abort("B")),
        ):
            with self.subTest(aborts=aborts):
                manager = self._manager()
                sender = self._sender(manager)
                manager._on_abort_notification(self._abort("A"))
                manager._send_abort_ack.reset_mock()
                self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
                for abort in aborts:
                    if abort == "B":
                        sender.rearm()
                        manager._on_transfer(self._rows("B"))
                        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
                    else:
                        manager._on_abort_notification(abort)
                self.assertEqual(
                    (manager.request_status[self.ROOM], sender.poll()),
                    (KVPoll.Failed, KVPoll.Failed),
                )
                # only engine B's abort waits for an ACK
                self.assertEqual(
                    manager._send_abort_ack.call_count, int(len(aborts) == 3)
                )
                self.assertIsNone(self._queued(manager))  # and nothing more is sent

    def test_the_ack_of_a_keep_that_comes_as_the_room_succeeds_follows_the_success(
        self,
    ):
        """The last chunk counts as in flight until its Success has gone out, so
        the ACK of a keep that came too late waits behind it: the engine that
        gave the room up reads Success first, and keeps the request."""
        KVPoll = mori_conn.KVPoll
        manager = self._manager()
        chunk, order = self._queued(manager), []

        def status_goes_out(*, targets, status, **_):
            if targets:  # the keep comes in right here
                order.append(status)
                manager._on_abort_notification(self._abort("A"))

        manager.send_kv_status_message.side_effect = status_goes_out
        manager._send_abort_ack.side_effect = lambda *_: order.append("ACK")
        manager._mark_transfer_started(chunk)
        self.assertTrue(manager._process_transfer_chunk(chunk))
        self.assertEqual(order, [KVPoll.Success])
        manager._mark_transfer_quiescent(chunk)
        self.assertEqual(order, [KVPoll.Success, "ACK"])
        self.assertEqual(
            (manager.request_status[self.ROOM], manager._retarget_unarmed),
            (KVPoll.Success, set()),
        )

    def test_the_sender_starts_over_for_the_next_receiver(self):
        manager = self._manager()
        sender = self._sender(manager)
        self.assertFalse(sender.rearm())
        self.assertEqual(sender.curr_idx, 2)
        manager._on_abort_notification(self._abort("A"))
        self.assertIsNone(sender._check_bootstrap_timeout())
        self.assertTrue(sender.rearm())
        self.assertEqual(sender.curr_idx, 0)
        self.assertIsNone(sender._check_bootstrap_timeout())  # the clock began again
        manager._on_transfer(self._rows("A"))  # parked: the room takes rows again
        with patch.object(mori_conn.CommonKVSender, "clear"):
            sender.clear()
        self.assertEqual(
            (manager._retarget_epoch, manager._retarget_unarmed, manager._parked_infos),
            ({}, set(), {}),
        )


if __name__ == "__main__":
    unittest.main()
