"""Unit tests for raw ZMQ frame TP broadcast and zero-copy object broadcast decoding."""

from __future__ import annotations

import json
import pickle
import sys
import unittest
from array import array
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import zmq

from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.scheduler_components import request_receiver as rr
from sglang.srt.managers.scheduler_components import shm_tag_exchange
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
    _assign_filler_seeds_from_salt,
    _broadcast_via_exchange,
    _decode_raw_frames,
    _pack_raw_frames,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import stale_shm_cleanup
from sglang.srt.utils.process_group import broadcast_pyobj, point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _make_tokenized_req(
    rid: str,
    ids: list[int],
    input_text: str | None = "prompt text",
    time_stats=None,
    routed_dp_rank: int | None = None,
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
        routed_dp_rank=routed_dp_rank,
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
    attn_tp_size: int | None = None,
    attn_cp_size: int = 1,
    num_dp_ranks: int = 1,
    rank_offset: int = 0,
):
    ranks = [rank_offset + i for i in range(tp_size)]
    if attn_tp_size is None:
        attn_tp_size = tp_size if not attn_dp_enabled else 1
    return SimpleNamespace(
        tp_size=tp_size,
        pp_size=pp_size,
        pp_rank=pp_rank,
        attn_dp_enabled=attn_dp_enabled,
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        attn_tp_rank=0 if tp_rank == 0 else tp_rank % attn_tp_size,
        attn_cp_rank=(tp_rank // attn_tp_size) % attn_cp_size,
        num_dp_ranks=num_dp_ranks,
        tp_group=SimpleNamespace(
            rank=ranks[tp_rank],
            ranks=ranks,
            cpu_group=object(),
        ),
    )


def _shm_names_ctx():
    if sys.platform == "darwin":
        return mock.patch.object(stale_shm_cleanup, "_SGL_SHM_PREFIX", "s")
    return nullcontext()


def _dp_attn_gloo_worker(
    rank: int,
    world_size: int,
    attn_dp_size: int,
    attn_cp_size: int,
    attn_tp_size: int,
    use_shm_exchange: bool,
    init_file: str,
    out_dir: str,
) -> None:
    """Real multi-process Gloo worker verifying DP-attention raw-frame broadcast
    across attn-CP, attn-TP, and global/local control channels."""
    dist.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=world_size,
    )
    try:
        world = dist.group.WORLD
        # Build orthogonal (dp, cp, tp) sub-groups matching runtime_context.py.
        shard_size = attn_cp_size * attn_tp_size
        attn_dp_rank = rank // shard_size
        attn_cp_rank = (rank % shard_size) // attn_tp_size
        attn_tp_rank = rank % attn_tp_size

        attn_tp_groups = {}
        attn_cp_groups = {}
        for d in range(attn_dp_size):
            base = d * shard_size
            for c in range(attn_cp_size):
                tp_ranks = [base + c * attn_tp_size + t for t in range(attn_tp_size)]
                pg = dist.new_group(tp_ranks, backend="gloo")
                for r in tp_ranks:
                    attn_tp_groups[r] = (pg, tp_ranks)
            for t in range(attn_tp_size):
                cp_ranks = [base + c * attn_tp_size + t for c in range(attn_cp_size)]
                pg = dist.new_group(cp_ranks, backend="gloo")
                for r in cp_ranks:
                    attn_cp_groups[r] = (pg, cp_ranks)

        tp_pg, tp_ranks = attn_tp_groups[rank]
        cp_pg, cp_ranks = attn_cp_groups[rank]
        parallel = SimpleNamespace(
            tp_size=world_size,
            pp_size=1,
            pp_rank=0,
            attn_dp_enabled=True,
            attn_dp_size=attn_dp_size,
            attn_dp_rank=attn_dp_rank,
            attn_cp_size=attn_cp_size,
            attn_cp_rank=attn_cp_rank,
            attn_tp_size=attn_tp_size,
            attn_tp_rank=attn_tp_rank,
            num_dp_ranks=attn_dp_size,
            tp_group=SimpleNamespace(
                rank=rank, ranks=list(range(world_size)), cpu_group=world
            ),
            attn_tp_group=SimpleNamespace(rank=rank, ranks=tp_ranks, cpu_group=tp_pg),
            attn_cp_group=SimpleNamespace(rank=rank, ranks=cp_ranks, cpu_group=cp_pg),
        )

        is_shard_leader = attn_tp_rank == 0 and attn_cp_rank == 0
        ctx = zmq.Context() if is_shard_leader else None
        sender = recv_sock = None
        if is_shard_leader:
            sender = ctx.socket(zmq.PAIR)
            recv_sock = ctx.socket(zmq.PAIR)
            ep = f"inproc://dp-attn-raw-{rank}"
            sender.bind(ep)
            recv_sock.connect(ep)

        try:
            records = {}
            with (
                mock.patch.object(rr, "get_parallel", return_value=parallel),
                mock.patch.object(
                    rr,
                    "get_disagg",
                    return_value=SimpleNamespace(
                        language_only=False, encoder_transfer_backend=""
                    ),
                ),
                mock.patch.object(
                    shm_tag_exchange,
                    "get_device",
                    return_value=SimpleNamespace(sleep_on_idle=False),
                ),
                envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
                envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(use_shm_exchange),
                envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.override(False),
                _shm_names_ctx(),
            ):
                for use_pickle in (False, True):
                    for local_control in (False, True):
                        key = f"pickle={use_pickle}_local={local_control}"
                        receiver = _make_receiver(recv_from_tokenizer=recv_sock)
                        with (
                            mock.patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
                            mock.patch.object(
                                rr,
                                "is_control_broadcast_local",
                                return_value=local_control,
                            ),
                        ):
                            encode = rr._raw_frame_encoder()
                            # Round 1: Each shard gets distinct work + control + local abort.
                            if is_shard_leader:
                                gen = _make_tokenized_req(
                                    f"gen-dp{attn_dp_rank}",
                                    [attn_dp_rank + 1, attn_dp_rank + 10],
                                    input_text=f"text-{attn_dp_rank}",
                                    routed_dp_rank=attn_dp_rank,
                                )
                                ctrl = io_struct.FlushCacheReqInput()
                                sender.send(encode(gen))
                                sender.send(encode(ctrl))
                            local_aborts = (
                                [io_struct.AbortReq(rid=f"abort-dp{attn_dp_rank}")]
                                if is_shard_leader
                                else None
                            )
                            r1 = receiver._recv_and_broadcast(local_aborts)

                            # Round 2: Only DP shard 0 pulls a control req; other shards are empty.
                            # Ensures non-zero-shard empty ranks still participate in global control bcast.
                            if is_shard_leader and attn_dp_rank == 0:
                                sender.send(encode(io_struct.PauseGenerationReqInput()))
                            r2 = receiver._recv_and_broadcast(None)

                            # Round 3: All shards empty.
                            r3 = receiver._recv_and_broadcast(None)

                            records[key] = {
                                "r1_types": [type(x).__name__ for x in r1],
                                "r1_rids": [getattr(x, "rid", None) for x in r1],
                                "r1_input_text": r1[0].input_text,
                                "r1_input_ids": list(r1[0].input_ids),
                                "r1_seed": r1[0].filler_seed,
                                "r2_types": [type(x).__name__ for x in r2],
                                "r3_len": len(r3),
                                "received_reqs": receiver.received.reqs,
                                "received_tokens": receiver.received.tokens,
                            }
            Path(out_dir, f"rank_{rank}.json").write_text(
                json.dumps(records), encoding="utf-8"
            )
        finally:
            for ex in list(shm_tag_exchange._EXCHANGES.values()):
                if ex is not None:
                    ex.close()
            shm_tag_exchange._EXCHANGES.clear()
            if sender is not None:
                sender.close(linger=0)
            if recv_sock is not None:
                recv_sock.close(linger=0)
            if ctx is not None:
                ctx.term()
    finally:
        dist.destroy_process_group()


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

    def test_can_forward_raw_requests_always_on_and_respects_guards(self):
        receiver = _make_receiver()
        self.assertFalse(hasattr(envs, "SGLANG_SCHEDULER_FORWARD_RAW_REQUESTS"))

        # Supported non-DP and DP-attention topologies are enabled unconditionally.
        for parallel_kwargs in (
            {"tp_size": 2, "attn_dp_enabled": False},
            {
                "tp_size": 4,
                "attn_dp_enabled": True,
                "attn_tp_size": 2,
                "attn_cp_size": 1,
            },
            {
                "tp_size": 4,
                "attn_dp_enabled": True,
                "attn_tp_size": 1,
                "attn_cp_size": 2,
            },
            {
                "tp_size": 4,
                "attn_dp_enabled": True,
                "attn_tp_size": 2,
                "attn_cp_size": 2,
            },
        ):
            with (
                self.subTest(supported=parallel_kwargs),
                mock.patch.object(
                    rr, "get_parallel", return_value=_make_parallel(**parallel_kwargs)
                ),
                envs.SGLANG_TEST_SCRIPTED_RUNTIME.override(False),
            ):
                self.assertTrue(receiver._can_forward_raw_requests())

        # Unsupported topologies (no intra-shard broadcast or PP > 1) fall back cleanly.
        for parallel_kwargs in (
            {"tp_size": 1, "attn_dp_enabled": False},
            {"tp_size": 2, "pp_size": 2, "attn_dp_enabled": False},
            {
                "tp_size": 4,
                "pp_size": 2,
                "attn_dp_enabled": True,
                "attn_tp_size": 2,
                "attn_cp_size": 1,
            },
            # Pure DP attention (attn_tp=1, attn_cp=1) has no intra-shard broadcast.
            {
                "tp_size": 4,
                "attn_dp_enabled": True,
                "attn_tp_size": 1,
                "attn_cp_size": 1,
            },
        ):
            with (
                self.subTest(unsupported=parallel_kwargs),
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

    def test_dp_attention_raw_frame_path_skips_pickle_dumps_for_work_requests(self):
        context = zmq.Context()
        sender = context.socket(zmq.PAIR)
        recv_sock = context.socket(zmq.PAIR)
        try:
            sender.bind("inproc://raw-dp-no-redump")
            recv_sock.connect("inproc://raw-dp-no-redump")
            for local_control in (False, True):
                with self.subTest(local_control=local_control):
                    req = _make_tokenized_req(
                        f"dp-no-redump-{local_control}",
                        [10, 20, 30],
                        input_text=None,
                        routed_dp_rank=0,
                    )
                    sender.send(pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL))
                    receiver = _make_receiver(recv_from_tokenizer=recv_sock)
                    parallel = _make_parallel(
                        tp_rank=0,
                        tp_size=4,
                        attn_dp_enabled=True,
                        attn_tp_size=2,
                        attn_cp_size=1,
                        num_dp_ranks=2,
                    )
                    parallel.attn_tp_group = SimpleNamespace(
                        rank=0, ranks=[0, 1], cpu_group=object()
                    )
                    parallel.attn_cp_group = SimpleNamespace(
                        rank=0, ranks=[0], cpu_group=object()
                    )
                    with (
                        mock.patch.object(io_struct, "_USE_PICKLE_IPC", True),
                        mock.patch.object(rr, "get_parallel", return_value=parallel),
                        mock.patch.object(
                            rr,
                            "is_control_broadcast_local",
                            return_value=local_control,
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
                            side_effect=AssertionError(
                                "unexpected pickle.dumps on DP-attention shard leader"
                            ),
                        ),
                    ):
                        out = receiver._recv_and_broadcast(None)
                    self.assertEqual(len(out), 1)
                    self.assertEqual(out[0].rid, f"dp-no-redump-{local_control}")
                    self.assertEqual(out[0].input_ids, array("q", [10, 20, 30]))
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
        with (
            mock.patch.object(
                rr.dist,
                "broadcast",
                side_effect=lambda tensor, src, group: tensor.copy_(ex_sent[0]),
            ),
        ):
            self.assertEqual(
                _broadcast_via_exchange(None, exchange=_Ex(), tp_group=tp1),
                payload_obj,
            )

    def test_dp_attention_raw_frame_broadcast_topologies_gloo(self):
        """Real 4-rank Gloo end-to-end verification across DP-attention topologies:
        - (dp=2, cp=1, tp=2): intra-shard attn-TP raw broadcast
        - (dp=2, cp=2, tp=1): intra-shard attn-CP raw broadcast
        - (dp=1, cp=2, tp=2): two-hop attn-CP -> attn-TP raw broadcast
        and with ShmTagExchange enabled."""
        configs = [
            (2, 1, 2, False),
            (2, 1, 2, True),
            (2, 2, 1, False),
            (1, 2, 2, False),
        ]
        for attn_dp_size, attn_cp_size, attn_tp_size, use_shm in configs:
            world_size = attn_dp_size * attn_cp_size * attn_tp_size
            shard_size = attn_cp_size * attn_tp_size
            with (
                self.subTest(
                    dp=attn_dp_size,
                    cp=attn_cp_size,
                    tp=attn_tp_size,
                    shm=use_shm,
                ),
                TemporaryDirectory() as tmpdir,
            ):
                init_file = str(Path(tmpdir) / "gloo-init")
                fork_ranks(
                    _dp_attn_gloo_worker,
                    args=(
                        world_size,
                        attn_dp_size,
                        attn_cp_size,
                        attn_tp_size,
                        use_shm,
                        init_file,
                        tmpdir,
                    ),
                    nprocs=world_size,
                )
                per_rank = [
                    json.loads(
                        Path(tmpdir, f"rank_{r}.json").read_text(encoding="utf-8")
                    )
                    for r in range(world_size)
                ]
                for use_pickle in (False, True):
                    for local_control in (False, True):
                        key = f"pickle={use_pickle}_local={local_control}"
                        shard_seeds = []
                        for d in range(attn_dp_size):
                            shard_ranks = range(d * shard_size, (d + 1) * shard_size)
                            leader_rec = per_rank[d * shard_size][key]
                            shard_seeds.append(leader_rec["r1_seed"])
                            for idx, r in enumerate(shard_ranks):
                                rec = per_rank[r][key]
                                # Order: [work_req, local_abort, control_req]
                                self.assertEqual(
                                    rec["r1_types"],
                                    [
                                        "TokenizedGenerateReqInput",
                                        "AbortReq",
                                        "FlushCacheReqInput",
                                    ],
                                )
                                self.assertEqual(
                                    rec["r1_rids"],
                                    [f"gen-dp{d}", f"abort-dp{d}", None],
                                )
                                self.assertIsNone(rec["r1_input_text"])
                                self.assertEqual(rec["r1_input_ids"], [d + 1, d + 10])
                                self.assertEqual(rec["r1_seed"], leader_rec["r1_seed"])
                                self.assertGreaterEqual(rec["r1_seed"], 0)
                                self.assertLess(rec["r1_seed"], 1 << 63)

                                # Round 2: PauseGenerationReqInput sent only to DP shard 0.
                                if local_control:
                                    expected_r2 = (
                                        ["PauseGenerationReqInput"] if d == 0 else []
                                    )
                                else:
                                    expected_r2 = ["PauseGenerationReqInput"]
                                self.assertEqual(rec["r2_types"], expected_r2)

                                # Round 3: Empty poll across all shards.
                                self.assertEqual(rec["r3_len"], 0)

                                # Only shard leaders count received generation requests.
                                if idx == 0:
                                    self.assertEqual(rec["received_reqs"], 1)
                                    self.assertEqual(rec["received_tokens"], 2)
                                else:
                                    self.assertEqual(rec["received_reqs"], 0)
                                    self.assertEqual(rec["received_tokens"], 0)

                        # Independent DP shards draw independent salts -> distinct seeds.
                        if attn_dp_size > 1:
                            self.assertEqual(len(set(shard_seeds)), attn_dp_size)


if __name__ == "__main__":
    unittest.main()
