import ctypes
import os
import tempfile
import unittest
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from sglang.srt.distributed import pp_copy_engine as ce
from sglang.srt.managers import scheduler_pp_mixin as pp_mod
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stream:
    """A stream that queues its operations; `_run` executes them in stream order."""

    def __init__(self, name):
        self.name = name
        self.cuda_stream = id(self)
        self.ops = deque()

    def wait_event(self, event):
        self.ops.append(("wait_event", event))


class _Event:
    def __init__(self, done=False):
        self.recorded_on = None
        self.done = done

    def record(self, stream):
        self.recorded_on = stream
        stream.ops.append(("record", self))


class _DeviceModule:
    Event = _Event

    @staticmethod
    @contextmanager
    def stream(stream):
        yield


class _Driver:
    """Queues the transport's driver calls on their stream, as the GPU front end would."""

    def copy(self, stream, dst, src, nbytes):
        stream.ops.append(("copy", dst, src, nbytes))

    def write(self, stream, address, value):
        stream.ops.append(("write", address, value))

    def wait(self, stream, address, value):
        stream.ops.append(("wait", address, value))


def _flag(address):
    return ctypes.c_int32.from_address(address)


def _run(streams):
    """Execute queued operations until none can advance; returns the blocked heads."""
    progress = True
    while progress:
        progress = False
        for stream in streams:
            while stream.ops:
                op = stream.ops[0]
                if (
                    op[0] == "wait"
                    and (_flag(op[1]).value - op[2]) % (1 << 32) >= 1 << 31
                ):
                    break
                if op[0] == "wait_event" and not op[1].done:
                    break
                if op[0] == "copy":
                    ctypes.memmove(op[1], op[2], op[3])
                elif op[0] == "write":
                    _flag(op[1]).value = op[2]
                elif op[0] == "record":
                    op[1].done = True
                stream.ops.popleft()
                progress = True
    return [(s.name, s.ops[0]) for s in streams if s.ops]


def _ring(world_size, staging_bytes=4096):
    staging = [torch.zeros(staging_bytes, dtype=torch.uint8) for _ in range(world_size)]
    flags = [torch.zeros(ce._NUM_WORDS, dtype=torch.int32) for _ in range(world_size)]
    return [
        ce.PPCopyEngineTransport(
            staging=staging[rank],
            flags=flags[rank],
            peer_staging_ptrs=tuple(t.data_ptr() for t in staging),
            peer_flag_ptrs=tuple(t.data_ptr() for t in flags),
            rank=rank,
            world_size=world_size,
            staging_bytes=staging_bytes,
            send_stream=_Stream(f"send{rank}"),
            recv_stream=_Stream(f"recv{rank}"),
            device_module=_DeviceModule,
            driver=_Driver(),
        )
        for rank in range(world_size)
    ]


def _message(i):
    return [
        (
            "hidden_states",
            torch.arange(6 * (i + 1), dtype=torch.bfloat16).reshape(-1, 6) + i,
        ),
        ("next_token_ids", torch.full((i + 2,), 100 + i, dtype=torch.int64)),
    ]


class TestCopyEngineProtocol(CustomTestCase):
    def test_ring_delivers_messages_in_order_without_overwriting_unpulled_ones(self):
        """A sender many messages ahead must wait until the receiver pulled the last
        one before staging the next; otherwise the receiver reads a later message's
        bytes for an earlier one."""
        sender, receiver = _ring(2)
        sent = []
        for i in range(5):
            tensors = _message(i)
            descriptor, _ = sender.send(tensors, ready_event=_Event(done=True))
            sent.append((descriptor, tensors))
        # The sender's stream runs ahead first, as far as its flags allow.
        blocked = _run([sender._send_stream])
        self.assertEqual(
            [op[0] for _, op in blocked],
            ["wait"],
            "message 2 must wait until message 1 was pulled",
        )
        for descriptor, tensors in sent:
            out, pulled = receiver.recv(descriptor, device="cpu")
            _run([receiver._recv_stream, sender._send_stream])
            self.assertTrue(pulled.done)
            for key, tensor in tensors:
                torch.testing.assert_close(out[key], tensor, rtol=0, atol=0)
        self.assertEqual(_run([sender._send_stream, receiver._recv_stream]), [])

    def test_zero_row_message_skips_its_copies_and_keeps_the_sequence(self):
        """An idle attention-DP rank sends a 0-row proxy: neither side may copy its
        empty tensors, yet the flags must advance or the next message never lands."""
        sender, receiver = _ring(2)
        empty = [
            ("hidden_states", torch.zeros(0, 6, dtype=torch.bfloat16)),
            ("residual", torch.zeros(0, 6, dtype=torch.bfloat16)),
        ]
        first, _ = sender.send(empty, ready_event=_Event(done=True))
        out, _ = receiver.recv(first, device="cpu")
        for stream in (sender._send_stream, receiver._recv_stream):
            copies = [op for op in stream.ops if op[0] == "copy"]
            self.assertEqual([nbytes for *_, nbytes in copies], [4], "only the flag")
        self.assertEqual(out["hidden_states"].shape, (0, 6))
        tensors = _message(1)
        second, _ = sender.send(tensors, ready_event=_Event(done=True))
        out, pulled = receiver.recv(second, device="cpu")
        self.assertEqual(_run([sender._send_stream, receiver._recv_stream]), [])
        self.assertTrue(pulled.done)
        for key, tensor in tensors:
            torch.testing.assert_close(out[key], tensor, rtol=0, atol=0)

    def test_messages_must_be_received_in_send_order(self):
        sender, receiver = _ring(2)
        first, _ = sender.send(_message(0), ready_event=_Event(done=True))
        second, _ = sender.send(_message(1), ready_event=_Event(done=True))
        with self.assertRaises(RuntimeError):
            receiver.recv(second, device="cpu")
        receiver.recv(first, device="cpu")

    def test_publish_follows_the_copies_and_the_receive_never_waits_for_a_forward(self):
        """A flag goes out on the stream of its copies, behind all of them, and through
        the fenced write of an own word: stream order alone does not make the data
        visible to another GPU. The pull waits only on its own flag, never on an
        event (a forward), so it can be posted early."""
        sender, receiver = _ring(2)
        forward_done = _Event()
        descriptor, staged = sender.send(_message(0), ready_event=forward_done)
        kinds = [op[0] for op in sender._send_stream.ops]
        self.assertEqual(
            kinds, ["wait_event", "copy", "copy", "write", "copy", "record"]
        )
        self.assertIs(staged.recorded_on, sender._send_stream)
        receiver.recv(descriptor, device="cpu")
        kinds = [op[0] for op in receiver._recv_stream.ops]
        self.assertEqual(kinds, ["wait", "copy", "copy", "write", "copy", "record"])
        for stream, own, peer in (
            (sender._send_stream, sender._own_sent, receiver._own_full),
            (receiver._recv_stream, receiver._own_pulled, sender._own_empty),
        ):
            write, flag = list(stream.ops)[-3:-1]
            self.assertEqual(write, ("write", own, 1))
            self.assertEqual(flag, ("copy", peer, own, 4))
        for rank in (sender, receiver):
            words = (rank._own_full, rank._own_empty, rank._own_sent, rank._own_pulled)
            self.assertEqual(len(set(words)), 4)

    def test_message_larger_than_the_staging_is_refused_before_anything_is_queued(self):
        """The caller then sends it over NCCL: a flag wait or a used sequence number
        left behind would stall the next copy-engine message."""
        sender, _ = _ring(2, staging_bytes=256 + 40)
        tensors = [(key, torch.zeros(10, dtype=torch.float32)) for key in "abc"]
        self.assertIsNone(sender.send(tensors, ready_event=_Event(done=True)))
        self.assertFalse(sender._send_stream.ops)
        descriptor, _ = sender.send(tensors[:2], ready_event=_Event(done=True))
        self.assertEqual(descriptor.seq, 1)
        self.assertEqual([entry.offset for entry in descriptor.entries], [0, 256])


class _Transport:
    def __init__(self, staged=True):
        self.staged = staged
        self.sent, self.pulled = [], []

    def send(self, tensors, ready_event):
        self.sent.append([k for k, _ in tensors])
        if not self.staged:
            return None
        return ce.CopyEngineDescriptor(
            seq=len(self.sent), entries=()
        ), f"staged{len(self.sent)}"

    def recv(self, descriptor, device):
        self.pulled.append(descriptor.seq)
        return {"hidden_states": torch.zeros(1)}, f"pulled{descriptor.seq}"


def _scheduler(transport, inbound=()):
    sent = []
    inbound = deque(inbound)
    scheduler = SchedulerPPMixin()
    scheduler.__dict__.update(
        pp_copy_engine=transport,
        pp_comm_stream=None,
        pp_comm_stream_ctx=nullcontext(),
        pp_send_done_event=None,
        send_proxy_work=[],
        launch_event="forward-done",
        attn_tp_group=None,
        _pp_tensor_dict_inbox=defaultdict(deque),
        pp_group=SimpleNamespace(
            send_tensor_dict=lambda tensor_dict, all_gather_group, async_send: (
                sent.append(dict(tensor_dict)) or []
            ),
            recv_tensor_dict=lambda all_gather_group: inbound.popleft(),
        ),
        device_module=SimpleNamespace(
            Event=_Event, current_stream=lambda: _Stream("cur")
        ),
        device="cpu",
    )
    return scheduler, sent


class TestCopyEngineScheduling(CustomTestCase):
    def test_graph_outputs_wait_only_for_the_local_staging_copy(self):
        """A replayed graph overwrites its output buffers; the next forward must wait
        until they are staged, not until the next stage pulled this message."""
        transport = _Transport()
        scheduler, sent = _scheduler(transport)
        # Device tensors (meta: no data is touched); CPU tensors stay in the metadata.
        proxy = {
            "hidden_states": torch.ones(2, device="meta"),
            "residual": torch.ones(2, device="meta"),
        }
        result = SimpleNamespace(
            pp_hidden_states_proxy_tensors=SimpleNamespace(tensors=proxy),
            can_run_cuda_graph=True,
        )
        scheduler._pp_send_proxy_to_next_stage(result)
        scheduler._pp_commit_proxy_send_work()
        self.assertEqual(scheduler.pp_send_done_event, "staged1")
        self.assertEqual(transport.sent, [["hidden_states", "residual"]])
        # Only the descriptor and plain values go on the CPU channel.
        self.assertFalse(any(isinstance(v, torch.Tensor) for v in sent[0].values()))
        self.assertIn(pp_mod._COPY_ENGINE_KEY, sent[0])

    def test_message_larger_than_the_staging_goes_over_nccl_with_its_tensors(self):
        """A proxy that falls back to NCCL keeps its tensors and leaves no staging event,
        or the next forward would be fenced on it instead of on the NCCL send."""
        transport = _Transport(staged=False)
        scheduler, sent = _scheduler(transport)
        scheduler._pp_send_dict_to_next_stage(
            {"hidden_states": torch.ones(2, device="meta")}, msg_type="proxy"
        )
        self.assertEqual(transport.sent, [["hidden_states"]])
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, sent[0])
        self.assertIsInstance(sent[0]["hidden_states"], torch.Tensor)
        self.assertIsNone(scheduler._pp_copy_engine_proxy_staged)

    def test_proxies_are_pulled_when_received_while_outputs_stay_on_nccl(self):
        """Pulls must follow send order even when a proxy waits in the inbox for its
        consumer; the stashed proxy carries its own pull event."""
        transport = _Transport()
        inbound = [
            {
                "__msg_type__": "proxy",
                pp_mod._COPY_ENGINE_KEY: ce.CopyEngineDescriptor(1, ()),
            },
            {"__msg_type__": "output", "next_token_ids": torch.zeros(1)},
        ]
        scheduler, sent = _scheduler(transport, inbound=inbound)
        got, _ = scheduler._pp_recv_typed_dict("output")
        self.assertEqual(transport.pulled, [1])
        self.assertIn("next_token_ids", got)
        stashed, stashed_event = scheduler._pp_tensor_dict_inbox["proxy"][0]
        self.assertEqual(stashed_event, "pulled1")
        self.assertIn("hidden_states", stashed)
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, stashed)

        scheduler._pp_send_dict_to_next_stage(
            {"next_token_ids": torch.ones(2, device="meta")}, msg_type="output"
        )
        self.assertEqual(transport.sent, [])
        self.assertIsInstance(sent[0]["next_token_ids"], torch.Tensor)


class TestCopyEngineSelection(CustomTestCase):
    def test_auto_picks_the_copy_engine_only_on_a_pd_prefill_server(self):
        cases = (
            ({}, True),
            (dict(disaggregation_mode="null"), False),
            (dict(disaggregation_mode="decode"), False),
            (dict(backend="copy_engine"), True),
            (dict(backend="nccl"), False),
            (dict(on_cuda=False), False),
            (dict(attn_tp_size=2), False),
            (dict(attn_cp_size=2), False),
            (dict(attn_cp_size=2, backend="copy_engine"), True),
            (dict(enable_memory_saver=True), False),
            (dict(enable_pd_role_switch=True), False),
        )
        for overrides, allowed in cases:
            args = dict(
                backend="auto",
                disaggregation_mode="prefill",
                on_cuda=True,
                attn_tp_size=1,
                attn_cp_size=1,
                enable_memory_saver=False,
                enable_pd_role_switch=False,
            )
            args.update(overrides)
            with self.subTest(**args):
                refusal = ce.copy_engine_refusal(**args)
                self.assertEqual(refusal is None, allowed, refusal)

    def test_one_rank_without_the_copy_engine_keeps_every_rank_on_nccl(self):
        """A rank alone on NCCL would leave its peers waiting on staging flags that
        are never written; every rank also sizes its staging for the largest peer."""
        with tempfile.TemporaryDirectory() as tmp:
            fork_ranks(_vote_worker, args=(os.path.join(tmp, "store"),), nprocs=2)

    def test_staging_holds_the_largest_prefill_proxy_exactly(self):
        """Every tensor a prefill proxy can carry must fit, or every chunk goes over
        NCCL, DSA top-k indices included. One more token must not fit."""
        hidden, topk = 7, 5
        for name, topk_size in (("plain", None), ("dsa", topk)):
            with self.subTest(name):
                with torch.device("meta"):
                    largest = allocate_pp_proxy_tensors(
                        max_num_tokens=33,
                        max_hidden_tokens=33,
                        hidden_size=hidden,
                        dtype=torch.bfloat16,
                        hc_hidden_size=None,
                        pp_proxy_topk_size=topk_size,
                        pp_proxy_residual_num_blocks=None,
                        pp_proxy_dspark_hidden_size=0,
                    )
                staging = ce.plan_layout(list(largest.items()))[1]

                def message(tokens):
                    tensors = [
                        (key, torch.zeros(tokens, hidden, dtype=torch.bfloat16))
                        for key in ("hidden_states", "residual")
                    ]
                    if topk_size:
                        indices = torch.zeros(tokens, topk_size, dtype=torch.int32)
                        tensors.append(("topk_indices", indices))
                    return tensors

                self.assertEqual(ce.plan_layout(message(33))[1], staging)
                self.assertGreater(ce.plan_layout(message(34))[1], staging)

    def test_one_rank_failing_setup_keeps_every_rank_out_of_the_next_step(self):
        """A rank that cannot allocate its staging (no IMEX channel, out of memory)
        must not leave its peers inside the rendezvous: every rank falls back."""
        with tempfile.TemporaryDirectory() as tmp:
            fork_ranks(_setup_worker, args=(os.path.join(tmp, "store"),), nprocs=2)


def _vote_worker(rank, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    with (
        mock.patch(
            "sglang.srt.distributed.device_communicators.custom_all_reduce_utils."
            "in_one_nvlink_domain",
            return_value=True,
        ),
        mock.patch.object(ce, "_drv", object() if rank == 0 else None),
    ):
        refusal, staging_bytes = ce.agree_on_copy_engine(
            cpu_group=dist.group.WORLD,
            device=torch.device("cpu"),
            staging_bytes=100 * (rank + 1),
        )
    assert refusal is not None, rank
    assert staging_bytes == 200, staging_bytes
    dist.destroy_process_group()


def _setup_worker(rank, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    staging = (torch.zeros(512, dtype=torch.uint8), torch.zeros(2, dtype=torch.int32))
    allocated = (None, "out of memory") if rank == 1 else (staging, None)

    def rendezvous(**kwargs):
        raise AssertionError("a rank entered the rendezvous")

    with (
        mock.patch.object(ce, "_allocate_staging", return_value=allocated),
        mock.patch.object(ce, "_rendezvous", rendezvous),
    ):
        transport, refusal = ce.set_up_pp_copy_engine(
            cpu_group=dist.group.WORLD,
            device_group=dist.group.WORLD,
            rank=rank,
            world_size=2,
            staging_bytes=256,
            device=torch.device("cpu"),
        )
    assert transport is None and refusal == "out of memory", (rank, refusal)
    dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
