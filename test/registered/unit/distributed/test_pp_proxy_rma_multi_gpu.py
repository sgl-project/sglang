"""Multi-GPU test for the NCCL RMA pipeline-parallel proxy transport.

Two PP stages stream more proxies than there are slots. The receiving stage
reads each proxy slowly on its own forward stream, and the sending stage
overwrites its source tensors as soon as the transport says they were read, so
a missing credit, a stale slot or an early source release corrupts a payload.
An oversized proxy must fall back to NCCL send/recv on both sides without
consuming a slot.

Three stages then cover a middle stage, which updates the proxy it received in
place and sends that same tensor on, with the copy out of the received slot
held back on its tx stream: a credit posted when the forward ends, rather than
when the proxy leaves the slot, lets the first stage overwrite the slot and the
last stage sees a payload mixed from two micro-batches.

Run directly with:
    CUDA_VISIBLE_DEVICES=0,1,2 python3 \
        test/registered/unit/distributed/test_pp_proxy_rma_multi_gpu.py
"""

import os
import unittest
from multiprocessing.queues import SimpleQueue
from typing import Callable

import torch
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_pp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.distributed.pp_proxy_rma import PPProxyRmaTransport
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=70, stage="base-b", runner_config="4-gpu-b200")

_WORLD = 2
_RELAY_WORLD = 3
_NUM_SLOTS = 2
_HIDDEN = 512
_SLOT_BYTES = 1 << 20
_TOKENS = (7, 300, 1, 64, 255, 128)
# Long enough that a sender ignoring the credit would overwrite a slot mid-read.
_READ_DELAY_CYCLES = 20_000_000


def _proxy(index: int, num_tokens: int, device: torch.device) -> dict:
    base = torch.arange(num_tokens * _HIDDEN, device=device, dtype=torch.float32)
    hidden = (base + index).to(torch.bfloat16).view(num_tokens, _HIDDEN)
    return {
        "hidden_states": hidden,
        "residual": (hidden.float() * -1).to(torch.bfloat16),
        "positions": torch.arange(num_tokens, device=device) + index,
        "empty": torch.empty(0, 3, device=device, dtype=torch.int32),
        "layout": ("seq", index),
    }


def _assert_proxy_equal(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
        else:
            assert actual[key] == value, (key, actual[key], value)


def _send_all(
    transport: PPProxyRmaTransport, device: torch.device, oversized_tail: bool = True
) -> None:
    for index, num_tokens in enumerate(_TOKENS):
        source = _proxy(index, num_tokens, device)
        ready = torch.cuda.Event()
        ready.record()
        sent = transport.send(source, ready_event=ready)
        assert not sent.fell_back
        for work in sent.works:
            work.wait()
        torch.cuda.current_stream().wait_event(sent.sources_read)
        for value in source.values():
            if isinstance(value, torch.Tensor):
                value.fill_(-7)
    if oversized_tail:
        oversized = {"hidden_states": torch.zeros(_SLOT_BYTES, device=device)}
        sent = transport.send(oversized, ready_event=None)
        assert sent.fell_back and sent.sources_read is None
        for work in sent.works:
            work.wait()
    torch.cuda.synchronize()


def _recv_all(transport: PPProxyRmaTransport, device: torch.device) -> None:
    forward_stream = torch.cuda.Stream(device=device)
    copies = []
    for _ in _TOKENS:
        received = transport.recv()
        assert received is not None
        tensors, ready = received
        forward_stream.wait_event(ready)
        with torch.cuda.stream(forward_stream):
            torch.cuda._sleep(_READ_DELAY_CYCLES)
            copies.append(
                {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in tensors.items()
                }
            )
            consumed = torch.cuda.Event()
            consumed.record(forward_stream)
        transport.release_recv_slot(consumed_event=consumed)
    assert transport.recv() is None
    # A fallback holds no slot, so releasing it must not post a credit.
    transport.release_recv_slot(consumed_event=torch.cuda.Event())
    forward_stream.synchronize()
    for index, (num_tokens, copy) in enumerate(zip(_TOKENS, copies)):
        _assert_proxy_equal(copy, _proxy(index, num_tokens, device))


def _relay_all(
    transport: PPProxyRmaTransport, device: torch.device, tx_stream: torch.cuda.Stream
) -> None:
    """Middle stage: update each received proxy in place, as a forward's fused
    residual update does, and send that same tensor on."""
    forward_stream = torch.cuda.Stream(device=device)
    for _ in _TOKENS:
        received = transport.recv()
        assert received is not None
        tensors, ready = received
        forward_stream.wait_event(ready)
        with torch.cuda.stream(forward_stream):
            _relay_update(tensors)
            consumed = torch.cuda.Event()
            consumed.record(forward_stream)
        transport.release_recv_slot(consumed_event=consumed)
        # Keep the copy out of the received slot behind a long wait: a credit
        # posted for the forward alone lets the first stage overwrite the slot
        # while this proxy is still in it.
        with torch.cuda.stream(tx_stream):
            torch.cuda._sleep(_READ_DELAY_CYCLES)
        sent = transport.send(tensors, ready_event=consumed)
        assert not sent.fell_back
        for work in sent.works:
            work.wait()
    torch.cuda.synchronize()


def _recv_relayed(transport: PPProxyRmaTransport, device: torch.device) -> None:
    forward_stream = torch.cuda.Stream(device=device)
    copies = []
    for _ in _TOKENS:
        received = transport.recv()
        assert received is not None
        tensors, ready = received
        forward_stream.wait_event(ready)
        with torch.cuda.stream(forward_stream):
            copies.append(
                {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in tensors.items()
                }
            )
            consumed = torch.cuda.Event()
            consumed.record(forward_stream)
        transport.release_recv_slot(consumed_event=consumed)
    forward_stream.synchronize()
    for index, (num_tokens, copy) in enumerate(zip(_TOKENS, copies)):
        expected = _proxy(index, num_tokens, device)
        _relay_update(expected)
        _assert_proxy_equal(copy, expected)


def _relay_update(tensors: dict) -> None:
    for key in ("hidden_states", "residual"):
        tensors[key].add_(1)


def _run_stages(rank: int, port: int, unsupported: SimpleQueue) -> None:
    # Symmetric windows need cuMem-backed ncclMemAlloc.
    os.environ["NCCL_CUMEM_ENABLE"] = "1"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    init_distributed_environment(
        world_size=_WORLD,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    try:
        publish_build_topology(pp_size=_WORLD, world_rank=rank)
        initialize_model_parallel()
        pp_group = get_pp_group()
        stream = torch.cuda.Stream(device=device)
        transport = PPProxyRmaTransport.create(
            pp_group=pp_group,
            slot_bytes=_SLOT_BYTES,
            num_slots=_NUM_SLOTS,
            tx_stream=stream if pp_group.is_first_rank else None,
            rx_stream=None if pp_group.is_first_rank else stream,
        )
        if transport is None:
            unsupported.put(rank)
            return
        if pp_group.is_first_rank:
            _send_all(transport, device)
        else:
            _recv_all(transport, device)
        pp_group.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _run_relay_stages(rank: int, port: int, unsupported: SimpleQueue) -> None:
    # Symmetric windows need cuMem-backed ncclMemAlloc.
    os.environ["NCCL_CUMEM_ENABLE"] = "1"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    init_distributed_environment(
        world_size=_RELAY_WORLD,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    try:
        publish_build_topology(pp_size=_RELAY_WORLD, world_rank=rank)
        initialize_model_parallel()
        pp_group = get_pp_group()
        tx_stream = None if pp_group.is_last_rank else torch.cuda.Stream(device=device)
        rx_stream = None if pp_group.is_first_rank else torch.cuda.Stream(device=device)
        transport = PPProxyRmaTransport.create(
            pp_group=pp_group,
            slot_bytes=_SLOT_BYTES,
            num_slots=_NUM_SLOTS,
            tx_stream=tx_stream,
            rx_stream=rx_stream,
        )
        if transport is None:
            unsupported.put(rank)
            return
        if pp_group.is_first_rank:
            _send_all(transport, device, oversized_tail=False)
        elif pp_group.is_last_rank:
            _recv_relayed(transport, device)
        else:
            _relay_all(transport, device, tx_stream)
        pp_group.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _spawn_stages(entry: Callable[..., None], nprocs: int) -> None:
    # A runner whose NCCL lacks one-sided RMA has to report a skip: the workers
    # return before any transfer, so a pass would be empty.
    unsupported = mp.get_context("spawn").SimpleQueue()
    mp.spawn(entry, args=(get_open_port(), unsupported), nprocs=nprocs, join=True)
    if not unsupported.empty():
        raise unittest.SkipTest("NCCL without one-sided RMA")


@unittest.skipIf(torch.cuda.device_count() < _WORLD, "needs 2 CUDA devices")
class TestPPProxyRmaTransport(CustomTestCase):
    def test_proxies_stream_through_fewer_slots(self):
        _spawn_stages(_run_stages, _WORLD)

    @unittest.skipIf(torch.cuda.device_count() < _RELAY_WORLD, "needs 3 CUDA devices")
    def test_middle_stage_sends_the_proxy_it_received(self):
        _spawn_stages(_run_relay_stages, _RELAY_WORLD)


if __name__ == "__main__":
    unittest.main()
