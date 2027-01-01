"""A PD decode row's DeepSeek-V4 request-state reset lands after the row's
previous owner and before the peer's transfer. Sleep kernels force the
unordered interleaving, then the row's bytes are checked."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.disaggregation import decode
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.mem_cache import deepseek_v4_memory_pool
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")
register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

# The side streams and the device-side sleep below exist on CUDA and XPU.
_ACCEL = torch.accelerator.current_accelerator(check_available=True)
DEVICE = _ACCEL.type if _ACCEL is not None and _ACCEL.type in ("cuda", "xpu") else None
DEVICE_MODULE = torch.get_device_module(DEVICE) if DEVICE else None

ROW = 3
HEAD_DIM = 128
# ~0.1 s: far longer than any host-side launch.
SLEEP_CYCLES = 200_000_000
STALE, PEER = 7.0, 5.0
PEER_SLICE = slice(HEAD_DIM, HEAD_DIM + 16)  # what the peer writes


def _pool():
    """One online C128 row per request."""
    pool = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
    kv_score = torch.full((8, 3 * HEAD_DIM), STALE, device=DEVICE)
    pool.compress_state_pools = [
        SimpleNamespace(
            request_scoped=True,
            ratio=128,
            kv_score_buffer=SimpleNamespace(kv_score=kv_score),
        )
    ]
    return pool, kv_score


def _queue(pool, *, defer_publish, forward_stream):
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.scheduler = SimpleNamespace(
        forward_stream=forward_stream,
        device_module=DEVICE_MODULE,
    )
    queue._defer_publish = defer_publish
    queue.token_to_kv_pool = pool
    queue.transfer_queue = SimpleNamespace(
        enable_staging=False,
        dispatch_send_metadata=lambda entry, args, kwargs: (
            entry.kv_receiver.send_metadata(*args, **kwargs)
        ),
    )
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(alloc=lambda: 0)
    queue._record_receive = mock.Mock()
    queue._num_published_destinations = 0
    return queue


def _entry(on_send=None):
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=ROW), time_stats=mock.Mock())
    receiver = mock.Mock()
    if on_send is not None:
        receiver.send_metadata.side_effect = lambda *args, **kwargs: on_send()
    return DecodeRequest(req=req, kv_receiver=receiver)


def _peer_writes(kv_score):
    """The peer's RDMA: ordered after nothing on this side."""
    with DEVICE_MODULE.stream(DEVICE_MODULE.Stream()):
        kv_score[ROW, PEER_SLICE].fill_(PEER)


def _publish(queue, pool, entry, kv_indices, *, overlap, slow_reset=False):
    """Send as `_publish_destination` does, under a schedule that launches the
    next forward before the last result (``overlap``) or not; ``slow_reset``
    keeps the reset running on the device after the host moves on."""

    def reset_state():
        if slow_reset:
            DEVICE_MODULE._sleep(SLEEP_CYCLES)
        pool.clear_request_scoped_state(ROW)

    schedule = SimpleNamespace(launches_before_result=overlap)
    with mock.patch.object(decode, "get_schedule", return_value=schedule):
        queue._send_kv_metadata(
            entry, kv_indices, 1, state_indices=[[0]], reset_state=reset_state
        )


@unittest.skipUnless(DEVICE is not None, "needs a CUDA or XPU device")
@mock.patch.object(deepseek_v4_memory_pool, "ONLINE_C128", True)
class TestRequestStateClearOrder(CustomTestCase):
    def assert_reset_then_peer(self, kv_score):
        DEVICE_MODULE.synchronize()
        expected = torch.zeros(3 * HEAD_DIM)
        expected[:HEAD_DIM] = float("-inf")
        expected[PEER_SLICE] = PEER
        self.assertTrue(torch.equal(kv_score[ROW].cpu(), expected))

    def test_a_held_send_lands_after_the_old_owners_forward_and_the_reset(self):
        """Overlap: the previous owner's forward still writes the row."""
        pool, kv_score = _pool()
        forward, schedule = DEVICE_MODULE.Stream(), DEVICE_MODULE.Stream()
        queue = _queue(pool, defer_publish=False, forward_stream=forward)
        with DEVICE_MODULE.stream(schedule):
            # Warm the allocator: a first device allocation waits for the whole device.
            kv_indices = torch.arange(4, device=DEVICE)
            torch.empty(1 << 20, device=DEVICE)
        DEVICE_MODULE.synchronize()
        with DEVICE_MODULE.stream(forward):
            DEVICE_MODULE._sleep(SLEEP_CYCLES)
            kv_score[ROW].fill_(STALE)
        entry = _entry()

        # Unlike the default stream, it does not wait for other streams.
        with DEVICE_MODULE.stream(schedule):
            _publish(queue, pool, entry, kv_indices, overlap=True)

        # The held send goes out once its event is done.
        entry.pending_metadata[0].synchronize()
        entry.kv_receiver.send_metadata.assert_not_called()
        _peer_writes(kv_score)
        self.assert_reset_then_peer(kv_score)

    def test_an_unheld_send_goes_out_after_the_reset_ran(self):
        """No overlap or a deferred publish: the send goes out at once, while
        the reset still runs. A device readback waits for it; empty indices (a
        short HiSparse request) and host indices must wait explicitly."""
        indices = {
            "empty device indices": lambda: torch.empty(
                0, dtype=torch.int64, device=DEVICE
            ),
            "device indices": lambda: torch.arange(4, device=DEVICE),
            "host indices": lambda: torch.arange(4),
        }
        for overlap, defer_publish in ((False, False), (True, True)):
            for kind, make_indices in indices.items():
                with self.subTest(
                    overlap=overlap, deferred=defer_publish, indices=kind
                ):
                    pool, kv_score = _pool()
                    queue = _queue(
                        pool,
                        defer_publish=defer_publish,
                        forward_stream=DEVICE_MODULE.Stream(),
                    )
                    entry = _entry(on_send=lambda: _peer_writes(kv_score))
                    publishing = DEVICE_MODULE.Stream()
                    with DEVICE_MODULE.stream(publishing):
                        kv_indices = make_indices()
                        torch.empty(1 << 20, device=DEVICE)
                    DEVICE_MODULE.synchronize()
                    with DEVICE_MODULE.stream(publishing):
                        _publish(
                            queue,
                            pool,
                            entry,
                            kv_indices,
                            overlap=overlap,
                            slow_reset=True,
                        )

                    self.assertIsNone(entry.pending_metadata)
                    entry.kv_receiver.send_metadata.assert_called_once()
                    self.assert_reset_then_peer(kv_score)


if __name__ == "__main__":
    unittest.main()
