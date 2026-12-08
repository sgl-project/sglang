"""Unit tests for raw ZMQ frame TP broadcast and zero-copy object broadcast decoding."""

from __future__ import annotations

import pickle
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch
import zmq

from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.scheduler_components import request_receiver as rr
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
    _assign_filler_seeds_from_salt,
    _broadcast_via_exchange,
    _decode_raw_frames,
    _pack_raw_frames,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.process_group import broadcast_pyobj, point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _make_tokenized_req(
    rid: str,
    ids: list[int],
    input_text: str | None = "prompt text",
    time_stats=None,
) -> io_struct.TokenizedGenerateReqInput:
    return io_struct.TokenizedGenerateReqInput(
        rid=rid,
        input_text=input_text,
        input_ids=array("q", ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        time_stats=time_stats,
    )


def _make_receiver(
    *,
    recv_from_tokenizer=None,
    input_blocker=None,
    mm_receiver=None,
    max_recv_per_poll: int = -1,
    rust_server_mode: bool = False,
    scripted_scheduler_hook=None,
) -> SchedulerRequestReceiver:
    return SchedulerRequestReceiver(
        recv_from_tokenizer=recv_from_tokenizer,
        recv_skipper=None,
        input_blocker=input_blocker,
        mm_receiver=mm_receiver,
        model_config=SimpleNamespace(is_multimodal=False),
        max_recv_per_poll=max_recv_per_poll,
        request_retirer=None,
        get_last_batch=lambda: None,
        rust_server_mode=rust_server_mode,
        scripted_scheduler_hook=scripted_scheduler_hook,
    )


def _make_parallel(
    *,
    tp_rank: int = 0,
    tp_size: int = 2,
    pp_size: int = 1,
    pp_rank: int = 0,
    attn_dp_enabled: bool = False,
    num_dp_ranks: int = 1,
    rank_offset: int = 0,
):
    ranks = [rank_offset + i for i in range(tp_size)]
    return SimpleNamespace(
        tp_size=tp_size,
        pp_size=pp_size,
        pp_rank=pp_rank,
        attn_dp_enabled=attn_dp_enabled,
        attn_tp_rank=0 if tp_rank == 0 else tp_rank,
        attn_cp_rank=0,
        num_dp_ranks=num_dp_ranks,
        tp_group=SimpleNamespace(
            rank=ranks[tp_rank],
            ranks=ranks,
            cpu_group=object(),
        ),
    )


class TestRawRequestBroadcast(CustomTestCase):
    def test_pack_and_decode_both_codecs_preserve_order_and_binary_payloads(self):
        objects = [
            io_struct.AbortReq(rid="abort-first"),
            b"\0\xffopaque",
            io_struct.AbortReq(rid="abort-last"),
        ]
        salt = b"0123456789abcdef"
        for use_pickle in (False, True):
            with (
                self.subTest(use_pickle=use_pickle),
                mock.patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
            ):
                encode = rr._raw_frame_encoder()
                payload = _pack_raw_frames([encode(obj) for obj in objects], salt)
                decoded_salt, decoded_objs = _decode_raw_frames(payload, len(objects))
                self.assertEqual(decoded_salt, salt)
                self.assertEqual(decoded_objs, objects)

    def test_pickle_array_preserves_typecode_and_extreme_token_ids(self):
        ids = array("q", [0, 1, 2**31, 2**63 - 1])
        objects = [{"input_ids": ids}, {"input_ids": array("q")}]
        salt = b"fedcba9876543210"
        with mock.patch.object(io_struct, "_USE_PICKLE_IPC", True):
            payload = _pack_raw_frames(
                [
                    pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
                    for obj in objects
                ],
                salt,
            )
            _, decoded = _decode_raw_frames(payload, len(objects))
        self.assertEqual(decoded, objects)
        self.assertEqual(decoded[0]["input_ids"].typecode, "q")

    def test_tokenized_batch_preserves_opaque_fields_and_array_ids(self):
        salt = b"a" * rr._RAW_FRAME_SALT_BYTES
        for use_pickle in (False, True):
            with (
                self.subTest(use_pickle=use_pickle),
                mock.patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
            ):
                request = _make_tokenized_req(
                    rid="wire-stats",
                    ids=[1, 2**31, 42],
                    input_text="",
                    time_stats=io_struct.wrap_as_pickle(
                        SimpleNamespace(created_time=1.5)
                    ),
                )
                batch = io_struct.BatchTokenizedGenerateReqInput(batch=[request])
                payload = _pack_raw_frames([rr._raw_frame_encoder()(batch)], salt)
                _, decoded_list = _decode_raw_frames(payload, 1)
                decoded = decoded_list[0].batch[0]
                decoded.unwrap_pickle_fields()
                self.assertEqual(decoded.input_ids, request.input_ids)
                self.assertEqual(decoded.time_stats.created_time, 1.5)
                self.assertEqual(decoded.sampling_params.max_new_tokens, 1)

    def test_empty_frame_is_distinct_from_empty_batch(self):
        salt = b"s" * rr._RAW_FRAME_SALT_BYTES
        payload = _pack_raw_frames([b"", b"abc"], salt)
        self.assertEqual(payload.numel(), rr._RAW_FRAME_SALT_BYTES + 16 + 3)
        self.assertEqual(
            payload[rr._RAW_FRAME_SALT_BYTES : rr._RAW_FRAME_SALT_BYTES + 16]
            .view(torch.int64)
            .tolist(),
            [0, 3],
        )

    def test_pull_raw_frames_respects_max_recv_per_poll(self):
        context = zmq.Context()
        sender = context.socket(zmq.PAIR)
        recv_sock = context.socket(zmq.PAIR)
        try:
            sender.bind("inproc://raw-pull-limit")
            recv_sock.connect("inproc://raw-pull-limit")
            for msg in (b"frame-1", b"frame-2", b"frame-3"):
                sender.send(msg)
            receiver = _make_receiver(
                recv_from_tokenizer=recv_sock, max_recv_per_poll=2
            )
            first = receiver._pull_raw_frames()
            second = receiver._pull_raw_frames()
            self.assertEqual([bytes(f.buffer) for f in first], [b"frame-1", b"frame-2"])
            self.assertEqual([bytes(f.buffer) for f in second], [b"frame-3"])
        finally:
            sender.close(linger=0)
            recv_sock.close(linger=0)
            context.term()

    def test_can_forward_raw_requests_default_on_and_respects_guards(self):
        receiver = _make_receiver()
        self.assertTrue(envs.SGLANG_SCHEDULER_FORWARD_RAW_REQUESTS.get())

        with (
            mock.patch.object(rr, "get_parallel", return_value=_make_parallel()),
            envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
        ):
            self.assertTrue(receiver._can_forward_raw_requests())
            with envs.SGLANG_SCHEDULER_FORWARD_RAW_REQUESTS.override(False):
                self.assertFalse(receiver._can_forward_raw_requests())

        # Unsupported topologies and receiver modes fall back cleanly.
        for parallel_kwargs in (
            {"tp_size": 1},
            {"pp_size": 2},
            {"attn_dp_enabled": True},
        ):
            with (
                mock.patch.object(
                    rr, "get_parallel", return_value=_make_parallel(**parallel_kwargs)
                ),
                envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
            ):
                self.assertFalse(receiver._can_forward_raw_requests())

        with (
            mock.patch.object(rr, "get_parallel", return_value=_make_parallel()),
            envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
        ):
            for receiver_kwargs in (
                {"rust_server_mode": True},
                {"input_blocker": object()},
                {"scripted_scheduler_hook": object()},
            ):
                self.assertFalse(
                    _make_receiver(**receiver_kwargs)._can_forward_raw_requests()
                )

        with (
            mock.patch.object(rr, "get_parallel", return_value=_make_parallel()),
            envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(True),
        ):
            self.assertFalse(receiver._can_forward_raw_requests())

    def test_recv_and_broadcast_raw_frames_across_ranks_codecs_and_exchanges(self):
        context = zmq.Context()
        sender = context.socket(zmq.PAIR)
        recv_sock = context.socket(zmq.PAIR)
        try:
            sender.bind("inproc://raw-bcast-e2e")
            recv_sock.connect("inproc://raw-bcast-e2e")

            for use_pickle in (True, False):
                for use_exchange in (False, True):
                    for has_mm_receiver in (False, True):
                        with (
                            self.subTest(
                                use_pickle=use_pickle,
                                use_exchange=use_exchange,
                                has_mm_receiver=has_mm_receiver,
                            ),
                            mock.patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
                            envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
                            mock.patch.object(
                                rr,
                                "get_disagg",
                                return_value=SimpleNamespace(
                                    language_only=False, encoder_transfer_backend=""
                                ),
                            ),
                        ):
                            req_single = _make_tokenized_req(
                                "req-1", [10, 20, 30], input_text="single prompt"
                            )
                            req_batch = io_struct.BatchTokenizedGenerateReqInput(
                                batch=[
                                    _make_tokenized_req(
                                        "req-2a", [40, 50], input_text="p2a"
                                    ),
                                    _make_tokenized_req(
                                        "req-2b", [60], input_text="p2b"
                                    ),
                                ]
                            )
                            local_abort = io_struct.AbortReq(rid="local-abort")

                            encode = rr._raw_frame_encoder()
                            sender.send(encode(req_single))
                            sender.send(encode(req_batch))

                            sent_tensors: list[torch.Tensor] = []
                            exchange_rows: list[list[int]] = []

                            class _FakeExchange:
                                def __init__(self, is_src: bool):
                                    self._is_src = is_src
                                    self._cursor = 0

                                def allgather(self, values):
                                    if self._is_src:
                                        exchange_rows.append(list(values))
                                        return [list(values), [0] * len(values)]
                                    row = exchange_rows[self._cursor]
                                    self._cursor += 1
                                    return [row, list(values)]

                            def fake_src_broadcast(tensor, src, group):
                                sent_tensors.append(tensor.clone())

                            # Non-zero rank_offset verifies multi-DP TP group leadership.
                            src_parallel = _make_parallel(
                                tp_rank=0, tp_size=2, rank_offset=4
                            )
                            peer_parallel = _make_parallel(
                                tp_rank=1, tp_size=2, rank_offset=4
                            )

                            src_receiver = _make_receiver(
                                recv_from_tokenizer=recv_sock,
                                mm_receiver=object() if has_mm_receiver else None,
                            )
                            peer_receiver = _make_receiver(
                                recv_from_tokenizer=None,
                                mm_receiver=object() if has_mm_receiver else None,
                            )

                            src_exchange = _FakeExchange(True) if use_exchange else None
                            with (
                                mock.patch.object(
                                    rr, "get_parallel", return_value=src_parallel
                                ),
                                mock.patch.object(
                                    rr, "get_shm_exchange", return_value=src_exchange
                                ),
                                mock.patch.object(
                                    rr.dist, "broadcast", side_effect=fake_src_broadcast
                                ),
                            ):
                                src_out = src_receiver._recv_and_broadcast(
                                    [local_abort]
                                )
                                src_empty = src_receiver._recv_and_broadcast(None)

                            self.assertEqual(src_empty, [])
                            # Without exchange: header+payload for non-empty + header for empty = 3.
                            # With exchange: only payload for non-empty = 1.
                            self.assertEqual(
                                len(sent_tensors), 1 if use_exchange else 3
                            )

                            recv_iter = iter(sent_tensors)

                            def fake_peer_broadcast(tensor, src, group):
                                tensor.copy_(next(recv_iter))

                            peer_exchange = (
                                _FakeExchange(False) if use_exchange else None
                            )
                            with (
                                mock.patch.object(
                                    rr, "get_parallel", return_value=peer_parallel
                                ),
                                mock.patch.object(
                                    rr, "get_shm_exchange", return_value=peer_exchange
                                ),
                                mock.patch.object(
                                    rr.dist,
                                    "broadcast",
                                    side_effect=fake_peer_broadcast,
                                ),
                            ):
                                peer_out = peer_receiver._recv_and_broadcast(None)
                                peer_empty = peer_receiver._recv_and_broadcast(None)

                            self.assertEqual(peer_empty, [])
                            self.assertEqual(len(src_out), 3)
                            self.assertEqual(len(peer_out), 3)

                            # Order and payloads match across TP ranks.
                            self.assertEqual(src_out[0].rid, "req-1")
                            self.assertEqual(peer_out[0].rid, "req-1")
                            self.assertEqual(
                                src_out[0].input_ids, peer_out[0].input_ids
                            )
                            self.assertEqual(
                                [r.rid for r in src_out[1].batch], ["req-2a", "req-2b"]
                            )
                            self.assertEqual(
                                [r.rid for r in peer_out[1].batch], ["req-2a", "req-2b"]
                            )
                            self.assertEqual(src_out[2], local_abort)
                            self.assertEqual(peer_out[2], local_abort)

                            # Filler seeds are populated, 63-bit, identical across ranks,
                            # and distinct per request.
                            src_seeds = [
                                src_out[0].filler_seed,
                                src_out[1].batch[0].filler_seed,
                                src_out[1].batch[1].filler_seed,
                            ]
                            peer_seeds = [
                                peer_out[0].filler_seed,
                                peer_out[1].batch[0].filler_seed,
                                peer_out[1].batch[1].filler_seed,
                            ]
                            self.assertEqual(src_seeds, peer_seeds)
                            self.assertEqual(len(set(src_seeds)), 3)
                            for seed in src_seeds:
                                self.assertIsInstance(seed, int)
                                self.assertGreaterEqual(seed, 0)
                                self.assertLess(seed, 1 << 63)

                            # Source IntakeCounter counts only pulled generation reqs (3 reqs, 6 tokens).
                            self.assertEqual(src_receiver.received.reqs, 3)
                            self.assertEqual(src_receiver.received.tokens, 6)
                            self.assertEqual(peer_receiver.received.reqs, 0)
                            self.assertEqual(peer_receiver.received.tokens, 0)

                            # input_text is dropped when mm_receiver is None, preserved otherwise.
                            if has_mm_receiver:
                                self.assertEqual(src_out[0].input_text, "single prompt")
                                self.assertEqual(
                                    peer_out[0].input_text, "single prompt"
                                )
                            else:
                                self.assertIsNone(src_out[0].input_text)
                                self.assertIsNone(peer_out[0].input_text)
        finally:
            sender.close(linger=0)
            recv_sock.close(linger=0)
            context.term()

    def test_raw_frame_path_skips_pickle_dumps_for_pulled_requests(self):
        context = zmq.Context()
        sender = context.socket(zmq.PAIR)
        recv_sock = context.socket(zmq.PAIR)
        try:
            sender.bind("inproc://raw-no-redump")
            recv_sock.connect("inproc://raw-no-redump")
            req = _make_tokenized_req("no-redump", [1, 2, 3, 4], input_text=None)
            sender.send(pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL))

            receiver = _make_receiver(recv_from_tokenizer=recv_sock)
            with (
                mock.patch.object(io_struct, "_USE_PICKLE_IPC", True),
                mock.patch.object(
                    rr,
                    "get_parallel",
                    return_value=_make_parallel(tp_rank=0, tp_size=2),
                ),
                mock.patch.object(rr, "get_shm_exchange", return_value=None),
                mock.patch.object(
                    rr.dist, "broadcast", side_effect=lambda *a, **kw: None
                ),
                mock.patch.object(
                    rr,
                    "get_disagg",
                    return_value=SimpleNamespace(
                        language_only=False, encoder_transfer_backend=""
                    ),
                ),
                mock.patch.object(
                    pickle,
                    "dumps",
                    side_effect=AssertionError("unexpected pickle.dumps on TP leader"),
                ),
            ):
                out = receiver._recv_and_broadcast(None)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].rid, "no-redump")
            self.assertEqual(out[0].input_ids, array("q", [1, 2, 3, 4]))
        finally:
            sender.close(linger=0)
            recv_sock.close(linger=0)
            context.term()

    def test_filler_seeds_vary_with_salt(self):
        r1 = _make_tokenized_req("r1", [1])
        r2 = _make_tokenized_req("r1", [1])
        _assign_filler_seeds_from_salt([r1], b"\x01" * rr._RAW_FRAME_SALT_BYTES)
        _assign_filler_seeds_from_salt([r2], b"\x02" * rr._RAW_FRAME_SALT_BYTES)
        self.assertNotEqual(r1.filler_seed, r2.filler_seed)

    def test_broadcast_and_p2p_pyobj_and_exchange_decode_via_memoryview(self):
        payload_obj = [
            io_struct.AbortReq(rid="bcast-memview"),
            {"ids": array("q", [1, 2, 2**31])},
        ]

        # 1. broadcast_pyobj
        sent = []
        with mock.patch(
            "torch.distributed.broadcast",
            side_effect=lambda tensor, src, group: sent.append(tensor.clone()),
        ):
            src_out = broadcast_pyobj(payload_obj, rank=0, dist_group=None, src=0)
        self.assertEqual(src_out, payload_obj)

        recv_iter = iter(sent)
        with mock.patch(
            "torch.distributed.broadcast",
            side_effect=lambda tensor, src, group: tensor.copy_(next(recv_iter)),
        ):
            peer_out = broadcast_pyobj(None, rank=1, dist_group=None, src=0)
        self.assertEqual(peer_out, payload_obj)

        # 2. point_to_point_pyobj
        p2p_sent = []
        with mock.patch(
            "torch.distributed.send",
            side_effect=lambda tensor, dst, group=None, tag=0: p2p_sent.append(
                tensor.clone()
            ),
        ):
            point_to_point_pyobj(payload_obj, rank=0, group=None, src=0, dst=1)

        p2p_iter = iter(p2p_sent)

        class _DoneWork:
            def wait(self):
                return None

        def fake_irecv(tensor, src=0, group=None, tag=0):
            tensor.copy_(next(p2p_iter))
            return _DoneWork()

        with mock.patch("torch.distributed.irecv", side_effect=fake_irecv):
            p2p_out = point_to_point_pyobj([], rank=1, group=None, src=0, dst=1)
        self.assertEqual(p2p_out, payload_obj)

        # 3. _broadcast_via_exchange
        ex_sent = []
        ex_size = [0]

        class _Ex:
            def allgather(self, vals):
                if vals[0]:
                    ex_size[0] = vals[0]
                return [[ex_size[0]], [0]]

        tp0 = SimpleNamespace(rank=0, ranks=[0, 1], cpu_group=None)
        tp1 = SimpleNamespace(rank=1, ranks=[0, 1], cpu_group=None)
        with mock.patch(
            "torch.distributed.broadcast",
            side_effect=lambda tensor, src, group: ex_sent.append(tensor.clone()),
        ):
            self.assertEqual(
                _broadcast_via_exchange(payload_obj, exchange=_Ex(), tp_group=tp0),
                payload_obj,
            )
        with mock.patch(
            "torch.distributed.broadcast",
            side_effect=lambda tensor, src, group: tensor.copy_(ex_sent[0]),
        ):
            self.assertEqual(
                _broadcast_via_exchange(None, exchange=_Ex(), tp_group=tp1),
                payload_obj,
            )


if __name__ == "__main__":
    unittest.main()
