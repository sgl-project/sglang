"""Real-device tests for the npu_ipc multimodal feature transport."""

import gc
import multiprocessing as mp
import queue
import time
import unittest

import torch

from sglang.srt.multimodal.transport.cuda_ipc import MmItemMemoryPool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=45, suite="extra-b-test-2-npu-a3")

POOL_BYTES = 1 << 20


def _produce_pooled_tensors(
    proxy_queues,
    consumer_done,
    result_queue,
    *,
    consumer_count=1,
    num_tensors=1,
):
    """Create a tokenizer-worker-like NPU IPC pool in a spawned producer."""
    pool = sources = proxies = transport = None
    try:
        from sglang.srt.environ import envs
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        torch.npu.set_device(0)
        pool = MmItemMemoryPool(
            memory_size=POOL_BYTES,
            recycle_interval=0.01,
            base_gpu_id=0,
            consumer_count=consumer_count,
        )
        sources = [
            torch.arange(
                35 * index, 35 * (index + 1), dtype=torch.float32, device="npu"
            ).reshape(5, 7)
            for index in range(num_tensors)
        ]
        expected = [source.cpu().tolist() for source in sources]
        # Wrap through the production transport path with caching disabled in
        # the environment: NPU IPC must still force the cached mapping.
        with envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.override(False):
            transport = MultimodalFeatureTransport(
                "npu_ipc", base_gpu_id=0, skip_mm_pool=True
            )
            if not transport.use_ipc_pool_handle_cache:
                raise AssertionError(
                    "NPU IPC must force pool-handle caching even when "
                    "SGLANG_USE_IPC_POOL_HANDLE_CACHE=0"
                )
            transport.cudaipc_mmfeature_pool = pool
            proxies = [
                transport._wrap_tensor_for_cuda_ipc(source) for source in sources
            ]
        for proxy in proxies:
            if not isinstance(proxy, CudaIpcTensorTransportProxy):
                raise RuntimeError("test tensor did not fit in the NPU IPC pool")
            if proxy.proxy_state["ipc_extra"]["use_pool_handle_cache"] is not True:
                raise AssertionError(
                    "NPU IPC proxy must request the cached consumer mapping"
                )
        # Handing the proxies to other processes is the dispatch point,
        # mirroring prepare_mm_items_for_transport: consumers read with no wait.
        pool.fence_for_dispatch()
        for proxy_queue in proxy_queues:
            proxy_queue.put((proxies, expected))
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if pool.active_lease_count == 0:
                break
            time.sleep(0.05)
        else:
            raise TimeoutError("pool did not observe every consumer acknowledgement")
        if not consumer_done.wait(timeout=180):
            raise TimeoutError("consumers did not exit before pool shutdown")
        if pool.active_lease_count != 0:
            raise AssertionError(
                "pool leases were still active after every consumer exited"
            )
    except Exception as exc:  # pragma: no cover - returned to the parent
        detail = repr(exc)
        result_queue.put(("error", detail))
        for proxy_queue in proxy_queues:
            proxy_queue.put(("error", detail))
        return
    finally:
        del proxies, sources, transport
        if pool is not None:
            pool.shutdown()
            del pool
        gc.collect()
    result_queue.put(("ok", None))


def _consume_pooled_tensors(
    proxy_queue,
    result_queue,
    rebuild_device,
    consumer_rank,
):
    """Open the pool and read every slice in a spawned scheduler-like consumer."""
    try:
        torch.npu.set_device(rebuild_device)
        try:
            # Generous: the producer is a freshly spawned process whose cold
            # torch/torch_npu/CANN initialization can outlast short timeouts.
            payload = proxy_queue.get(timeout=300)
        except queue.Empty:
            raise TimeoutError("consumer never received the NPU IPC proxy")
        if isinstance(payload[0], str):
            raise RuntimeError(f"producer failed: {payload[1]}")
        proxies, expected = payload
        from sglang.srt.multimodal.transport import cuda_ipc as cuda_ipc_module

        for proxy, expected_tensor in zip(proxies, expected):
            reconstructed = proxy.reconstruct_on_target_device(
                rebuild_device,
                consumer_count=1,
                consumer_rank=consumer_rank,
            )
            torch.npu.synchronize()
            if reconstructed.cpu().tolist() != expected_tensor:
                raise AssertionError("the consumer read back the wrong feature")
        # One cached mapping per consumer pool, independent of tensor count.
        cached_mappings = len(cuda_ipc_module._pool_storage_cache)
        if cached_mappings != 1:
            raise AssertionError(
                f"expected 1 cached pool mapping, got {cached_mappings}"
            )
    except Exception as exc:  # pragma: no cover - returned to the parent
        result_queue.put(("error", repr(exc)))
        return
    result_queue.put(("ok", None))


def _describe_producer_outcome(producer, producer_results) -> str:
    """A consumer timeout usually just mirrors a producer-side failure."""
    try:
        outcome = producer_results.get(timeout=5)
    except queue.Empty:
        outcome = None
    if outcome is None:
        state = (
            "still running" if producer.is_alive() else f"exitcode {producer.exitcode}"
        )
        return f"producer status: {state}, no result reported"
    status, detail = outcome
    return f"producer status: {status}" + (f" ({detail})" if detail else "")


def _run_producer_consumer_test(test, *, consumer_devices, num_tensors=1):
    consumer_count = len(consumer_devices)
    ctx = mp.get_context("spawn")
    proxy_queues = [ctx.Queue() for _ in range(consumer_count)]
    producer_results = ctx.Queue()
    consumer_results = [ctx.Queue() for _ in range(consumer_count)]
    consumer_done = ctx.Event()
    producer = ctx.Process(
        target=_produce_pooled_tensors,
        args=(proxy_queues, consumer_done, producer_results),
        kwargs={"consumer_count": consumer_count, "num_tensors": num_tensors},
    )
    consumers = [
        ctx.Process(
            target=_consume_pooled_tensors,
            args=(
                proxy_queues[rank],
                consumer_results[rank],
                consumer_devices[rank],
                rank,
            ),
        )
        for rank in range(consumer_count)
    ]
    producer.start()
    for consumer in consumers:
        consumer.start()
    try:
        for rank, consumer in enumerate(consumers):
            try:
                consumer_result = consumer_results[rank].get(timeout=360)
            except queue.Empty:
                test.fail(
                    f"NPU IPC consumer rank {rank} did not report in time. "
                    + _describe_producer_outcome(producer, producer_results)
                )
            consumer.join(timeout=10)
            if consumer_result[0] != "ok":
                test.fail(
                    f"NPU IPC consumer rank {rank} failed: {consumer_result[1]}. "
                    + _describe_producer_outcome(producer, producer_results)
                )
            test.assertEqual(consumer.exitcode, 0)

        # Only now may the producer destroy the pool: every consumer process has
        # exited, so no imported mapping can dangle.
        consumer_done.set()
        try:
            producer_result = producer_results.get(timeout=240)
        except queue.Empty:
            test.fail("NPU IPC producer did not finish after consumers exited")
        test.assertEqual(producer_result[0], "ok", producer_result[1])
        producer.join(timeout=10)
        test.assertEqual(producer.exitcode, 0)
    finally:
        consumer_done.set()
        for process in consumers + [producer]:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires an NPU device"
)
class TestNpuIpcTransportOnDevice(CustomTestCase):
    def test_pooled_tensor_reconstructs_in_a_spawned_process(self):
        """The consumer process exits before the producer destroys the pool."""
        _run_producer_consumer_test(self, consumer_devices=[0])

    def test_multi_consumer_shared_single_handle_lifecycle(self):
        """TP>1 consumers share one pool handle, cache their own mapping, ack
        their own slot, and the producer destroys the pool only after they exit."""
        _run_producer_consumer_test(self, consumer_devices=[0, 0], num_tensors=2)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.device_count() >= 2,
        "requires two NPUs",
    )
    def test_multi_consumer_shared_handle_across_devices(self):
        """TP>1 consumers share one handle across devices; each caches its
        mapping and acknowledges its own slot."""
        _run_producer_consumer_test(self, consumer_devices=[0, 1], num_tensors=2)


if __name__ == "__main__":
    unittest.main()
