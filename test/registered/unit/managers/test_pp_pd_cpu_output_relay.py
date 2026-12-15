"""SGLANG_ENABLE_PP_PD_CPU_OUTPUT_RELAY: PD prefill PP stages exchange micro-batch
outputs as host copies on the PP CPU group. The last stage sends to stage 0 and
keeps its own copy, each earlier stage relays what its result left to the next,
the last stage receives nothing, and no NCCL output send/recv runs. Every stage
gets the message the NCCL ring would deliver, with device tensors back on its
device.
"""

import pickle
import unittest
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.distributed.communication_tags import P2PTag  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mod  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import (  # noqa: E402
    PPProxyTensors,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Popped by stage 0's result, as routed experts are: later stages never see it.
_FIRST_STAGE_ONLY_KEY = "first_stage_only"


class _Transport:
    """Gloo stand-in: pickled objects per (src, dst, tag), in send order."""

    def __init__(self):
        self.channels = {}
        self.hops = []

    def channel(self, src, dst, tag):
        return self.channels.setdefault((src, dst, tag), deque())


class _FakeEvent:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class _FakeStream:
    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass


def _make_stage(rank, pp_size, device, transport, received):
    stage = SchedulerPPMixin()
    stage._pp_cpu_output_relay = True
    stage._pp_local_host_outputs = [None] * pp_size
    stage.device = device
    if device.type == "cuda":
        stage.device_module = torch.cuda
        stage.copy_stream = torch.cuda.Stream()
        stage.copy_stream_ctx = torch.cuda.stream(stage.copy_stream)
        stage.schedule_stream = torch.cuda.current_stream()
    else:
        stage.device_module = SimpleNamespace(Event=_FakeEvent)
        stage.copy_stream = _FakeStream()
        stage.copy_stream_ctx = nullcontext()
        stage.schedule_stream = None

    def send_object(obj, dst, async_send=False, tag=0):
        assert tag == P2PTag.PP_OUTPUT_RELAY
        transport.hops.append((rank, dst))
        transport.channel(rank, dst, tag).append(pickle.dumps(obj))
        return []

    def recv_object(src, tag=0):
        return pickle.loads(transport.channel(src, rank, tag).popleft())

    stage.pp_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=pp_size,
        is_first_rank=rank == 0,
        is_last_rank=rank == pp_size - 1,
        send_object=send_object,
        recv_object=recv_object,
    )

    def prep(batch, mb_metadata, pp_outputs):
        received.append((rank, dict(pp_outputs.tensors)))
        if rank == 0:
            pp_outputs.tensors.pop(_FIRST_STAGE_ONLY_KEY)
        return SimpleNamespace(logits_output=None)

    def no_nccl(*args, **kwargs):
        raise AssertionError("output went over NCCL")

    stage._pp_prep_batch_result = prep
    stage._pp_result_done_event = lambda mb_metadata, side_stream=False: "done"
    stage._pp_send_dict_to_next_stage = no_nccl
    stage._pp_recv_dict_from_prev_stage = no_nccl
    return stage


def _batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[object()],
        pp_linker_load=False,
        contains_last_prefill_chunk=True,
        return_logprob=True,
    )


def _exchange(stage, *, send_mb=None, recv_mb=None, mbs, queue=None, relay=None):
    """One output exchange: ``send_mb`` is the micro-batch the last stage sends,
    ``recv_mb`` the one this stage processes; a None index names an empty slot."""
    slots = len(mbs)
    return stage._pp_send_recv_and_preprocess_output_tensors(
        slots - 1 if send_mb is None else send_mb,
        slots - 1 if recv_mb is None else recv_mb,
        mbs,
        [None] * slots,
        queue if queue is not None else deque(),
        relay,
    )


def _devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


class TestPPPDCpuOutputRelay(CustomTestCase):
    def test_outputs_reach_every_stage_over_the_cpu_ring(self):
        for device in _devices():
            with self.subTest(device=device.type):
                transport, received = _Transport(), []
                stages = [
                    _make_stage(r, 3, device, transport, received) for r in range(3)
                ]
                # Slot 0 holds the micro-batch; slot 2 stays empty.
                mbs = [_batch(), None, None]
                outputs = {
                    "next_token_ids": torch.tensor([42], device=device),
                    _FIRST_STAGE_ONLY_KEY: torch.tensor([7], device=device),
                    "host_rows": torch.tensor([1, 2]),
                    "input_top_logprobs_val": [torch.tensor([0.5])],
                    pp_mod._PP_FAILED_LOAD_KEY: ("rid-a",),
                }
                forward_done = _FakeEvent()
                if device.type == "cuda":
                    forward_done = torch.cuda.Event()
                    forward_done.record()
                queue = deque([(forward_done, PPProxyTensors(dict(outputs)))])

                _exchange(stages[2], send_mb=0, mbs=mbs, queue=queue)
                relay_0, *_ = _exchange(stages[0], recv_mb=0, mbs=mbs)
                _exchange(stages[0], mbs=mbs, relay=relay_0)
                relay_1, *_ = _exchange(stages[1], recv_mb=0, mbs=mbs)
                relay_2, *_ = _exchange(stages[2], recv_mb=0, mbs=mbs)

                self.assertEqual(transport.hops, [(2, 0), (0, 1)])
                self.assertIsNone(relay_1)
                self.assertIsNone(relay_2)
                self.assertEqual([rank for rank, _ in received], [0, 1, 2])
                for rank, tensors in received:
                    self.assertEqual(tensors["next_token_ids"].device.type, device.type)
                    self.assertEqual(tensors["next_token_ids"].tolist(), [42])
                    self.assertEqual(tensors["host_rows"].device.type, "cpu")
                    # Logprob rows travel as lists, as on the NCCL ring.
                    self.assertEqual(tensors["input_top_logprobs_val"], [[0.5]])
                    self.assertEqual(tensors[pp_mod._PP_FAILED_LOAD_KEY], ("rid-a",))
                    self.assertNotIn(pp_mod._PP_HOST_DEVICE_KEYS, tensors)
                    self.assertEqual(
                        _FIRST_STAGE_ONLY_KEY in tensors, rank != 1, f"rank {rank}"
                    )
                for message in (
                    pickle.loads(m) for ch in transport.channels.values() for m in ch
                ):
                    self.fail(f"undelivered message {message}")

    def test_skipped_and_prebuilt_microbatches_send_nothing(self):
        chunk = _batch()
        chunk.contains_last_prefill_chunk = False
        chunk.return_logprob = False
        prebuilt = SimpleNamespace(forward_mode=ForwardMode.PREBUILT)
        features = SimpleNamespace(enable_return_routed_experts=False)
        with (
            envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True),
            mock.patch.object(
                pp_mod, "get_exec", return_value=SimpleNamespace(features=features)
            ),
        ):
            for target in (chunk, prebuilt):
                with self.subTest(mode=target.forward_mode):
                    transport, received = _Transport(), []
                    device = torch.device("cpu")
                    last = _make_stage(1, 2, device, transport, received)
                    first = _make_stage(0, 2, device, transport, received)
                    first._pp_make_skip_output_result = lambda batch, meta: (
                        None,
                        "placeholder",
                        "done",
                    )
                    mbs = [target, None]
                    queue = deque([(_FakeEvent(), PPProxyTensors({}))])
                    _exchange(last, send_mb=0, mbs=mbs, queue=queue)
                    _, result, _, _ = _exchange(first, recv_mb=0, mbs=mbs)
                    self.assertEqual(transport.hops, [])
                    self.assertEqual(len(queue), 0)
                    self.assertEqual(received, [])
                    expected = None if target is prebuilt else "placeholder"
                    self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
