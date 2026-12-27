import ctypes
import os
import pickle
import sys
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
    def __init__(self):
        self.recorded_on = None
        self.done = False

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


def _ring_buffers(world_size, slot_bytes=4096, num_slots=2):
    staging = [
        torch.zeros(num_slots * slot_bytes, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    flags = [torch.zeros(2, dtype=torch.int32) for _ in range(world_size)]
    return [
        ce.PPCopyEngineBuffers(
            staging=staging[rank],
            flags=flags[rank],
            peer_staging_ptrs=tuple(t.data_ptr() for t in staging),
            peer_flag_ptrs=tuple(t.data_ptr() for t in flags),
            rank=rank,
            world_size=world_size,
            slot_bytes=slot_bytes,
            num_slots=num_slots,
        )
        for rank in range(world_size)
    ]


def _ring(world_size):
    return [
        ce.PPCopyEngineTransport(
            buffers=buffers,
            send_stream=_Stream(f"send{buffers.rank}"),
            recv_stream=_Stream(f"recv{buffers.rank}"),
            device_module=_DeviceModule,
            driver=_Driver(),
        )
        for buffers in _ring_buffers(world_size)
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
    def test_ring_delivers_messages_in_order_without_overwriting_unpulled_slots(self):
        """With two slots, a sender many messages ahead must wait until the receiver
        pulled a slot before restaging it; otherwise the receiver reads a later
        message's bytes for an earlier one."""
        sender, receiver = _ring(2)
        sent = []
        for i in range(5):
            tensors = _message(i)
            descriptor, _ = sender.send(tensors, ready_event=None)
            sent.append((descriptor, tensors))
        # The sender's stream runs ahead first, as far as its flags allow.
        blocked = _run([sender.send_stream])
        self.assertEqual(
            [op[0] for _, op in blocked],
            ["wait"],
            "message 3 must wait for a free slot",
        )
        for descriptor, tensors in sent:
            out, pulled = receiver.recv(descriptor, device="cpu")
            _run([receiver._recv_stream, sender.send_stream])
            self.assertTrue(pulled.done)
            for key, tensor in tensors:
                torch.testing.assert_close(out[key], tensor, rtol=0, atol=0)
        self.assertEqual(_run([sender.send_stream, receiver._recv_stream]), [])

    def test_zero_row_message_skips_its_copies_and_keeps_the_sequence(self):
        """An idle attention-DP rank sends a 0-row proxy: neither side may copy its
        empty tensors, yet the flags must advance or the next message never lands."""
        sender, receiver = _ring(2)
        empty = [
            ("hidden_states", torch.zeros(0, 6, dtype=torch.bfloat16)),
            ("residual", torch.zeros(0, 6, dtype=torch.bfloat16)),
        ]
        first, _ = sender.send(empty, ready_event=None)
        out, _ = receiver.recv(first, device="cpu")
        for stream in (sender.send_stream, receiver._recv_stream):
            self.assertNotIn("copy", [op[0] for op in stream.ops])
        self.assertEqual(out["hidden_states"].shape, (0, 6))
        tensors = _message(1)
        second, _ = sender.send(tensors, ready_event=None)
        out, pulled = receiver.recv(second, device="cpu")
        self.assertEqual(_run([sender.send_stream, receiver._recv_stream]), [])
        self.assertTrue(pulled.done)
        for key, tensor in tensors:
            torch.testing.assert_close(out[key], tensor, rtol=0, atol=0)

    def test_messages_must_be_received_in_send_order(self):
        sender, receiver = _ring(2)
        first, _ = sender.send(_message(0), ready_event=None)
        second, _ = sender.send(_message(1), ready_event=None)
        with self.assertRaises(RuntimeError):
            receiver.recv(second, device="cpu")
        receiver.recv(first, device="cpu")

    def test_publish_follows_the_copies_and_the_receive_never_waits_for_a_forward(self):
        """The full flag is written on the staging stream after every copy, so stream
        order puts it behind the data; the pull waits only on its own flag, never on
        an event (a forward), so it can be posted early."""
        sender, receiver = _ring(2)
        forward_done = _Event()
        descriptor, staged = sender.send(_message(0), ready_event=forward_done)
        kinds = [op[0] for op in sender.send_stream.ops]
        self.assertEqual(kinds, ["wait_event", "copy", "copy", "write", "record"])
        self.assertIs(staged.recorded_on, sender.send_stream)
        receiver.recv(descriptor, device="cpu")
        kinds = [op[0] for op in receiver._recv_stream.ops]
        self.assertEqual(kinds, ["wait", "copy", "copy", "write", "record"])

    def test_driver_writes_flags_a_peer_node_can_receive_and_waits_geq(self):
        """Bug regression: cuStreamWriteValue32 rejects memory mapped from another
        node (CUDA_ERROR_INVALID_VALUE), so a pipeline over two nodes died on its
        first message; a one-word memset on the same stream reaches both."""
        calls = []
        fake = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=0),
            CUstream=lambda s: s,
            CUdeviceptr=lambda p: p,
            CUstreamWaitValue_flags=SimpleNamespace(CU_STREAM_WAIT_VALUE_GEQ=0x0),
            cuMemsetD32Async=lambda *a: calls.append(("write", a)) or (0,),
            cuStreamWaitValue32=lambda *a: calls.append(("wait", a)) or (0,),
        )
        bindings = SimpleNamespace(driver=fake)
        modules = {
            "cuda": SimpleNamespace(bindings=bindings),
            "cuda.bindings": bindings,
            "cuda.bindings.driver": fake,
        }
        with mock.patch.dict(sys.modules, modules):
            driver = ce._Driver()
        stream = SimpleNamespace(cuda_stream=7)
        driver.write(stream, 0x1000, 3)
        driver.wait(stream, 0x1004, 2)
        self.assertEqual(calls[0], ("write", (0x1000, 3, 1, 7)))
        self.assertEqual(calls[1], ("wait", (7, 0x1004, 2, 0x0)))

    def test_layout_refuses_messages_larger_than_a_slot(self):
        small = [("a", torch.zeros(10, dtype=torch.float32))]
        self.assertIsNotNone(ce.plan_layout(small, 40))
        self.assertIsNone(ce.plan_layout(small + small, 40 + 255))
        layout = ce.plan_layout(small + small, 1024)
        self.assertEqual([e.offset % 256 for e in layout], [0, 0])

    def test_descriptor_round_trips_through_pickle(self):
        # The PP group's CPU channel pickles the descriptor.
        tensors = [
            ("hidden_states", torch.zeros(3, 4, dtype=torch.bfloat16)),
            ("next_token_ids", torch.zeros(3, dtype=torch.int64)),
        ]
        descriptor = ce.CopyEngineDescriptor(
            seq=5, slot=1, entries=ce.plan_layout(tensors, 1024)
        )
        restored = pickle.loads(pickle.dumps(descriptor))
        self.assertEqual(restored, descriptor)
        self.assertEqual(
            [entry.dtype for entry in restored.entries], [torch.bfloat16, torch.int64]
        )


class _Transport:
    def __init__(self, staged=True):
        self.staged = staged
        self.sent, self.pulled = [], []
        self.send_stream = SimpleNamespace(name="ce-send")

    def send(self, tensors, ready_event):
        self.sent.append([k for k, _ in tensors])
        if not self.staged:
            return None
        return ce.CopyEngineDescriptor(
            seq=len(self.sent), slot=0, entries=()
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
        until they are staged, and only that, not until the next stage pulled them."""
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

    def test_message_larger_than_a_slot_goes_over_nccl_with_its_tensors(self):
        """A proxy that falls back to NCCL leaves no staging event behind, or the
        next forward would be fenced on it instead of on the NCCL send."""
        transport = _Transport(staged=False)
        scheduler, sent = _scheduler(transport)
        scheduler._pp_copy_engine_proxy_staged = "staged-earlier"
        scheduler._pp_send_dict_to_next_stage(
            {"hidden_states": torch.ones(2, device="meta")}, msg_type="proxy"
        )
        self.assertEqual(transport.sent, [["hidden_states"]])
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, sent[0])
        self.assertIsInstance(sent[0]["hidden_states"], torch.Tensor)
        self.assertIsNone(scheduler._pp_copy_engine_proxy_staged)

    def test_message_of_the_other_kind_is_pulled_when_received_and_stashed(self):
        """Pulls must follow send order even when a message waits in the inbox for
        its consumer; the stashed entry carries its own pull event."""
        transport = _Transport()
        output = {
            "__msg_type__": "output",
            pp_mod._COPY_ENGINE_KEY: ce.CopyEngineDescriptor(1, 1, ()),
        }
        proxy = {
            "__msg_type__": "proxy",
            pp_mod._COPY_ENGINE_KEY: ce.CopyEngineDescriptor(2, 0, ()),
        }
        scheduler, _ = _scheduler(transport, inbound=[output, proxy])
        got, event = scheduler._pp_recv_typed_dict("proxy")
        self.assertEqual(transport.pulled, [1, 2])
        self.assertEqual(event, "pulled2")
        stashed, stashed_event = scheduler._pp_tensor_dict_inbox["output"][0]
        self.assertEqual(stashed_event, "pulled1")
        self.assertNotIn(pp_mod._COPY_ENGINE_KEY, got)
        self.assertIn("hidden_states", stashed)


class TestCopyEngineSelection(CustomTestCase):
    def test_auto_picks_the_copy_engine_only_on_a_pd_prefill_server(self):
        cases = (
            (dict(backend="auto", disaggregation_mode="prefill"), True),
            (dict(backend="auto", disaggregation_mode="null"), False),
            (dict(backend="auto", disaggregation_mode="decode"), False),
            (dict(backend="auto", disaggregation_mode="prefill", on_cuda=False), False),
            (
                dict(backend="auto", disaggregation_mode="prefill", attn_tp_size=2),
                False,
            ),
            (dict(backend="copy_engine", disaggregation_mode="null"), True),
            (
                dict(backend="copy_engine", disaggregation_mode="null", attn_tp_size=2),
                False,
            ),
            (dict(backend="nccl", disaggregation_mode="prefill"), False),
            (
                dict(
                    backend="auto",
                    disaggregation_mode="prefill",
                    enable_memory_saver=True,
                ),
                False,
            ),
            (
                dict(
                    backend="auto",
                    disaggregation_mode="prefill",
                    enable_pd_role_switch=True,
                ),
                False,
            ),
            (
                dict(
                    backend="copy_engine",
                    disaggregation_mode="prefill",
                    enable_memory_saver=True,
                ),
                True,
            ),
        )
        for overrides, allowed in cases:
            args = dict(
                on_cuda=True,
                attn_tp_size=1,
                enable_memory_saver=False,
                enable_pd_role_switch=False,
            )
            args.update(overrides)
            with self.subTest(**args):
                refusal = ce.copy_engine_refusal(**args)
                self.assertEqual(refusal is None, allowed, refusal)

    def test_one_rank_without_the_copy_engine_keeps_every_rank_on_nccl(self):
        """A rank alone on NCCL would leave its peers waiting on staging flags that
        are never written; every rank also sizes its slot for the largest peer."""
        with tempfile.TemporaryDirectory() as tmp:
            fork_ranks(_vote_worker, args=(os.path.join(tmp, "store"),), nprocs=2)

    def test_slot_holds_the_largest_prefill_proxy_exactly(self):
        """Every tensor a prefill proxy can carry must fit, or every chunk goes over
        NCCL: DSA top-k indices, EAGLE's multimodal input embeddings and the routed
        experts of the earlier stages. One more token must not fit."""
        hidden, topk, layers, experts_topk = 7, 5, 3, 4
        cases = {
            "plain": ({}, []),
            "dsa": (dict(pp_proxy_topk_size=topk), [("topk_indices", (topk,))]),
            "eagle_mm_routed_experts": (
                dict(
                    mm_input_embeds=True,
                    routed_experts_layers=layers,
                    routed_experts_topk=experts_topk,
                ),
                [
                    ("mm_input_embeds", (hidden,)),
                    ("routed_experts", (layers, experts_topk)),
                ],
            ),
        }
        for name, (overrides, extras) in cases.items():
            with self.subTest(name):
                args = dict(
                    num_tokens=33,
                    hidden_size=hidden,
                    dtype=torch.bfloat16,
                    hc_hidden_size=None,
                    pp_proxy_topk_size=None,
                    pp_proxy_residual_num_blocks=None,
                    pp_proxy_dspark_hidden_size=0,
                    mm_input_embeds=False,
                    routed_experts_layers=0,
                    routed_experts_topk=0,
                )
                args.update(overrides)
                slot = ce.proxy_message_bytes(**args)

                def message(tokens):
                    tensors = [
                        (key, torch.zeros(tokens, hidden, dtype=torch.bfloat16))
                        for key in ("hidden_states", "residual")
                    ]
                    for key, shape in extras:
                        dtype = (
                            torch.bfloat16 if key == "mm_input_embeds" else torch.int32
                        )
                        tensors.append((key, torch.zeros(tokens, *shape, dtype=dtype)))
                    return tensors

                self.assertIsNotNone(ce.plan_layout(message(33), slot))
                self.assertIsNone(ce.plan_layout(message(34), slot))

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
        mock.patch.object(ce, "_has_driver_bindings", return_value=rank == 0),
    ):
        refusal, slot_bytes = ce.agree_on_copy_engine(
            cpu_group=dist.group.WORLD,
            device=torch.device("cpu"),
            slot_bytes=100 * (rank + 1),
        )
    assert refusal is not None, rank
    assert slot_bytes == 200, slot_bytes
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
            slot_bytes=256,
            device=torch.device("cpu"),
        )
    assert transport is None and refusal == "out of memory", (rank, refusal)
    dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
