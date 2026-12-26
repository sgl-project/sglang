"""Per-processor image flights and bounded write-behind over a get/set store."""

import asyncio
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy

import torch

from sglang.srt.multimodal.cache import MultimodalPreprocessCache
from sglang.srt.multimodal.multimodal_processor_mixin import (
    attach_task_to_active_gpu_mm_slot,
)
from sglang.srt.multimodal.transport.host_copy import clone_host_tensor, copy_to_host

logger = logging.getLogger(__name__)


def _observe(task):
    if not task.cancelled():
        task.exception()


class _Flight(Future):
    # Trainers can run concurrent requests on separate event loops.
    def __init__(self, key, generation):
        super().__init__()
        self.key = key
        self.generation = generation
        self.joined = False
        self.retain = True
        self.devices = {}

    async def wait(self):
        wrapped = asyncio.wrap_future(self)
        try:
            return await asyncio.shield(wrapped)
        except asyncio.CancelledError:
            # The detached wrapper can fail after this waiter is gone.
            wrapped.add_done_callback(_observe)
            raise


class _ImageCache:
    def __init__(self, store):
        self.store = store
        self._lock = threading.Lock()
        self._generation = 0
        self._inflight = {}
        self._tasks = set()
        self._copy_slots = threading.BoundedSemaphore(4)
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="mm-cache-wb")
        self._io = None
        if not isinstance(store, MultimodalPreprocessCache):
            self._io = ThreadPoolExecutor(4, thread_name_prefix="mm-cache-io")
            self._io_slots = threading.BoundedSemaphore(4)

    def shutdown(self):
        self._writer.shutdown()
        if self._io is not None:
            self._io.shutdown()

    def clear_serving_cache(self, ram):
        # The serving owner alone may flush RAM. Old waiters still get their result.
        with self._lock:
            self._generation += 1
            self._inflight.clear()
            ram.clear()

    def background(self, coro):
        def done(task):
            with self._lock:
                self._tasks.discard(task)
            _observe(task)

        task = asyncio.create_task(coro)
        with self._lock:
            self._tasks.add(task)
        attach_task_to_active_gpu_mm_slot(task)
        task.add_done_callback(done)
        return asyncio.shield(task)

    def lookup(self, key):
        """Return (flight, owner, hit). Only the owner reads an external store."""
        with self._lock:
            flight = self._inflight.get(key)
            if flight is not None:
                flight.joined = True
                return flight, False, None
            if self._io is None:
                stored = self.store.get(key)
                if stored is not None:
                    return None, False, stored
            flight = self._inflight[key] = _Flight(key, self._generation)
            return flight, True, None

    def _submit_io(self, fn, *args):
        # A saturated disk must not queue unbounded CPU payloads or stall DMA.
        if not self._io_slots.acquire(False):
            return None
        try:
            job = self._io.submit(fn, *args)
        except BaseException:
            self._io_slots.release()
            raise
        job.add_done_callback(lambda _: self._io_slots.release())
        return job

    def read_external(self, flight):
        if self._io is not None:
            return self._submit_io(self.store.get, flight.key)

    def abandon_if_unwaited(self, flight):
        with self._lock:
            if flight.joined or self._inflight.get(flight.key) is not flight:
                return False
            del self._inflight[flight.key]
        flight.cancel()
        return True

    def finish(self, flight, stored=None, *, error=None):
        with self._lock:
            if self._inflight.get(flight.key) is flight:
                del self._inflight[flight.key]
        if error is None:
            flight.set_result(stored)
        else:
            flight.set_exception(error)

    def _write_external(self, flight, stored):
        try:
            self.store[flight.key] = stored
        except Exception:
            logger.warning("Failed to cache image features", exc_info=True)
        finally:
            self.finish(flight, stored)

    def _publish(self, flight, stored):
        if flight.retain:
            if self._io is not None:
                job = self._submit_io(self._write_external, flight, stored)
                if job is not None:
                    return job
            else:
                with self._lock:
                    if flight.generation == self._generation:
                        self.store[flight.key] = stored
        self.finish(flight, stored)

    def publish(self, flight, features, concatenated):
        if not flight.retain and self.abandon_if_unwaited(flight):
            return
        pixels = features.get("pixel_values")
        if (
            flight.retain
            and isinstance(pixels, torch.Tensor)
            and pixels.is_cuda
            and pixels.nbytes <= 32 << 20
            and self._stage_pixels(flight, features, concatenated)
        ):
            return
        stored = self._store_features(flight, features, concatenated)
        return self._publish(flight, stored)

    @staticmethod
    def _store_features(flight, features, concatenated, *, skip_pixels=False):
        stored = {}
        for name, value in features.items():
            if not isinstance(value, torch.Tensor):
                stored[name] = deepcopy(value)
                continue
            flight.devices[name] = value.device
            if skip_pixels and name == "pixel_values":
                continue
            tensor = value.detach()
            if tensor.device.type != "cpu":
                tensor = copy_to_host(tensor)
            elif not concatenated or tensor.untyped_storage().nbytes() != tensor.nbytes:
                tensor = clone_host_tensor(tensor)
            stored[name] = tensor
        return stored

    def _stage_pixels(self, flight, features, concatenated):
        # shortcut: shed unshared fills at 4 x 32 MiB saturation, revisit if repeats suffer.
        if not self._copy_slots.acquire(False):
            return self.abandon_if_unwaited(flight)
        pixels = features["pixel_values"]

        # Capture only host data, never the source CUDA tensors.
        def finish():
            try:
                ready.synchronize()
                stored["pixel_values"] = clone_host_tensor(stage)
                self._publish(flight, stored)
            except BaseException as exc:
                self.finish(flight, error=exc)
            finally:
                self._copy_slots.release()

        try:
            stage = torch.empty_like(pixels, device="cpu", pin_memory=True)
        except RuntimeError:
            self._copy_slots.release()
            return False
        except BaseException:
            self._copy_slots.release()
            raise
        try:
            stored = self._store_features(
                flight, features, concatenated, skip_pixels=True
            )
            # Order the read before downstream writes on the producer stream.
            stage.copy_(pixels.detach(), non_blocking=True)
            ready = torch.cuda.current_stream(pixels.device).record_event()
            self._writer.submit(finish)
        except BaseException:
            self._copy_slots.release()
            raise
        return True
