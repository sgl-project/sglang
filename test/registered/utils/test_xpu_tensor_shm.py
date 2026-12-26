"""XPU tensors must survive MultiprocessingSerializer without GPU tensor IPC.

PyTorch has no XPU tensor IPC, so ForkingPickler fell through to the CPU storage
path and every producer of a device tensor died with "_share_fd_: only available
on CPU" - or, between processes without a shared authkey, with an
AuthenticationError from the fd-passing fallback. RL weight sync
(Engine.update_weights_from_tensor) serializes device tensors, so it could not
run on XPU at all.
"""

import asyncio
import contextlib
import errno
import functools
import gc
import itertools
import multiprocessing as mp
import os
import subprocess
import sys
import time
import unittest
import weakref
from multiprocessing import resource_tracker, shared_memory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import _posixshmem
import requests
import torch

from sglang.multimodal_gen.runtime.post_training.gpu_worker_post_training_mixin import (
    GPUWorkerPostTrainingMixin,
)
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.entrypoints.http_server_engine import HttpServerEngineAdapter
from sglang.srt.managers.io_struct import (
    LoadLoRAAdapterFromTensorsReqInput,
    UpdateWeightsFromTensorReqInput,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
    release_undispatched,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import MultiprocessingSerializer, is_xpu
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.utils.xpu_tensor_shm import (
    _rebuild_xpu_tensor_from_shm,
    _release_staged_tensor,
    release_unread,
    serialize_per_reader,
    staged_xpu_segments,
)
from sglang.srt.weight_sync.utils import (
    _FailedBatch,
    _preprocess_tensor_for_update_weights,
    update_weights,
)
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=90, suite="extra-test-1-gpu-xpu")

_SHM_DIR = "/dev/shm"
_SEGMENT_PREFIX = "sgl_shm_xputensor_"

# Serialize in a fresh interpreter: a process spawned this way shares no
# multiprocessing authkey with the consumer, which is what makes the fd-passing
# fallback unusable under Ray.
_PRODUCER_SOURCE = """
import os, sys
import torch
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

monkey_patch_torch_reductions()
tensor = torch.arange(24, device="xpu", dtype=torch.bfloat16).reshape(4, 6) * 0.25
payload = MultiprocessingSerializer.serialize([("w", tensor)], output_str=True)
with open(sys.argv[1], "w") as f:
    f.write(payload)
print(os.getpid(), flush=True)
"""


# A producer that dies mid-scope after a spawned reader -- which shares its
# resource_tracker, as a scheduler shares its Engine's -- has read the payload.
_KILLED_PRODUCER_SOURCE = """
import multiprocessing as mp, os, signal, torch

def read(payload):
    from sglang.srt.utils import MultiprocessingSerializer
    MultiprocessingSerializer.deserialize(payload)

if __name__ == "__main__":
    mp.set_start_method("spawn")
    from sglang.srt.utils import MultiprocessingSerializer
    from sglang.srt.utils.xpu_tensor_shm import staged_xpu_segments
    with staged_xpu_segments(producer_owned=True):
        payload = MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
        reader = mp.Process(target=read, args=(payload,))
        reader.start()
        reader.join()
        print(os.getpid(), reader.exitcode, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
"""


# Data-parallel replicas turned down under python -O, where asserts are gone:
# prints "<optimize> <outcome> <requests dispatched> <segments left>".
_DATA_PARALLEL_UNDER_O_SOURCE = """
import asyncio, os, sys
from types import SimpleNamespace
import torch
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

monkey_patch_torch_reductions()
print(os.getpid(), flush=True)
dispatched = []

async def dispatch(obj):
    dispatched.append(obj)
    return [SimpleNamespace(success=True, message="Success")]

tokenizer = TokenizerControlMixin()
tokenizer.auto_create_handle_loop = lambda: None
tokenizer.update_weights_from_tensor_communicator = dispatch
tokenizer.is_pause_cond, tokenizer.is_pause = asyncio.Condition(), True
tokenizer.mm_processor = None
request = UpdateWeightsFromTensorReqInput(
    serialized_named_tensors=[
        MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
        for _ in range(2)
    ]
)
try:
    with (
        get_context().override_server_args(dp_size=2),
        get_parallel().override(pp_size=2, tp_size=1),
    ):
        asyncio.run(tokenizer.update_weights_from_tensor(request))
    outcome = "dispatched"
except AssertionError:
    outcome = "refused"
segments = [
    n for n in os.listdir("/dev/shm")
    if n.startswith(f"sgl_shm_xputensor_{os.getpid()}_")
]
print(sys.flags.optimize, outcome, len(dispatched), len(segments), flush=True)
"""


# Two threads installing the XPU reducer in a fresh process, the second while
# the first is still registering it: prints whether the reducer was registered
# when the second returned, and whether the saved original is torch's.
_CONCURRENT_INSTALL_SOURCE = """
import threading, time
from multiprocessing.reduction import ForkingPickler
import torch
from torch.multiprocessing import reductions
from sglang.srt.utils import xpu_tensor_shm

assert not hasattr(reductions, "_reduce_tensor_before_xpu_patch")
real_init, registered, registering = reductions.init_reductions, [], threading.Event()

def slow_init():
    registering.set()
    time.sleep(0.5)
    real_init()
    registered.append(True)

reductions.init_reductions = slow_init
first = threading.Thread(target=xpu_tensor_shm.monkey_patch_xpu_tensor_reductions)
first.start()
registering.wait()
xpu_tensor_shm.monkey_patch_xpu_tensor_reductions()
registered_on_return = bool(registered)
first.join()
ForkingPickler.dumps(torch.ones(2))  # a CPU tensor must not recurse
saved = reductions._reduce_tensor_before_xpu_patch
print(registered_on_return, saved is not xpu_tensor_shm._reduce_tensor_maybe_xpu, flush=True)
"""


def _weight_updater(runners=(), session=None) -> SchedulerWeightUpdaterManager:
    """The scheduler's update_weights_from_tensor handler on one pipeline stage."""
    with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
        manager = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(device="xpu"),
                weight_update_runners=lambda: list(runners),
                # The production reader, so a test payload sits where it indexes.
                deserialize_own_rank=lambda payloads: (
                    TpModelWorker.deserialize_own_rank(None, payloads)
                ),
            ),
            # No draft runner, with the hooks every spec worker exposes.
            draft_worker=SimpleNamespace(
                weight_update_runners=lambda: [],
                refresh_weight_copies=lambda: None,
                draft_weight_update_error=None,
            ),
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                record_weight_version_change=lambda new_version: None,
                wait_for_launched_forward=lambda: None,
            ),
        )
    manager._session = session
    return manager


def _weight_request(payloads: list, selector: str = "all") -> SimpleNamespace:
    """One payload per engine rank, as Engine.serialize_tensors_per_rank builds."""
    return SimpleNamespace(
        serialized_named_tensors=payloads,
        load_format=None,
        selector=selector,
        weight_version=None,
        flush_cache=False,
        torch_empty_cache=False,
    )


def _on_stage(manager, request, pp_rank: int, barrier=None):
    """Handle ``request`` on stage ``pp_rank``, waiting for its TP group through
    ``barrier``."""
    with (
        get_parallel().override(pp_rank=pp_rank, pp_size=2, tp_rank=0, tp_size=1),
        patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier",
            MagicMock() if barrier is None else barrier,
        ),
    ):
        return manager.update_weights_from_tensor(request)


def _tokenizer(pending_unloads=()) -> TokenizerControlMixin:
    """The tokenizer's control handlers; nothing is wired to dispatch to."""
    tokenizer = TokenizerControlMixin()
    tokenizer.auto_create_handle_loop = lambda: None
    tokenizer.lora_update_lock = asyncio.Lock()
    tokenizer.pending_lora_unloads = dict.fromkeys(pending_unloads, "lora-id")
    return tokenizer


def _in_tokenizer(handler, request, enable_lora: bool = True, dp_size: int = 1):
    """Run one tokenizer handler for an engine with two pipeline stages."""
    with (
        get_context().override_server_args(enable_lora=enable_lora, dp_size=dp_size),
        get_parallel().override(pp_size=2, tp_size=1),
    ):
        return asyncio.run(handler(request))


def _engine(**tokenizer_methods) -> SimpleNamespace:
    """Only what Engine's tensor-sending methods reach, around the real ones."""
    engine = SimpleNamespace(
        loop=asyncio.new_event_loop(),
        tokenizer_manager=SimpleNamespace(**tokenizer_methods),
    )
    engine.serialize_tensors_per_rank = functools.partial(
        Engine.serialize_tensors_per_rank, engine
    )
    return engine


def _read_every_rank(payloads: list, pp_size: int, tp_size: int) -> list:
    """Each engine rank's read of its own payload, in engine-rank order."""
    restored = []
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            with get_parallel().override(
                pp_rank=pp_rank, pp_size=pp_size, tp_rank=tp_rank, tp_size=tp_size
            ):
                restored.append(TpModelWorker.deserialize_own_rank(None, payloads))
    return restored


def _failing_on_staging(n: int):
    """os.posix_fallocate, running out of /dev/shm on the n-th segment."""
    real, calls = os.posix_fallocate, []

    def fallocate(fd, offset, length):
        calls.append(length)
        if len(calls) == n:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real(fd, offset, length)

    return patch("os.posix_fallocate", fallocate)


def _segments_of(pid: int) -> list:
    prefix = f"{_SEGMENT_PREFIX}{pid}_"
    return sorted(n for n in os.listdir(_SHM_DIR) if n.startswith(prefix))


def _unlink_segments_of(pid: int) -> None:
    """What the producer's resource_tracker would do for it at exit."""
    for name in _segments_of(pid):
        segment = shared_memory.SharedMemory(name=name)
        segment.close()
        segment.unlink()


_DIFFUSION_MODULE = GPUWorkerPostTrainingMixin.__module__


def _srt_platform_queried(local_rank):
    raise AssertionError("the srt platform, not the diffusion one, named the GPU")


@contextlib.contextmanager
def _diffusion_world(rank: int, gpus: list):
    """World rank ``rank`` of an XPU diffusion server with one worker per GPU.

    The srt platform may name another accelerator on the host, so only the
    selected diffusion platform may be asked for a worker's GPU.
    """
    with (
        patch(
            f"{_DIFFUSION_MODULE}.get_world_group",
            return_value=SimpleNamespace(
                world_size=len(gpus), rank_in_group=rank, cpu_group=None
            ),
        ),
        patch(
            f"{_DIFFUSION_MODULE}.diffusion_platform",
            SimpleNamespace(
                is_device_type=lambda device_type: device_type == "xpu",
                get_device_uuid=lambda local_rank: gpus[local_rank],
            ),
        ),
        patch(
            f"{_DIFFUSION_MODULE}.current_platform",
            SimpleNamespace(get_device_uuid=_srt_platform_queried),
        ),
    ):
        yield


def _diffusion_workers(gpus: list) -> list:
    """One GPU worker per GPU, each having gathered the workers' GPUs at init."""

    def gather(gathered, own_gpu_uuid, group):
        gathered[:] = gpus

    made = []
    for rank in range(len(gpus)):
        worker = GPUWorkerPostTrainingMixin()
        worker.pipeline, worker.local_rank = object(), rank
        worker._restore_server_lora = lambda: None
        with (
            _diffusion_world(rank, gpus),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            worker.gather_worker_gpu_uuids()
        made.append(worker)
    return made


def _diffusion_request(payloads, labels=None) -> SimpleNamespace:
    return SimpleNamespace(
        serialized_named_tensors=payloads,
        payload_gpu_uuids=labels,
        load_format=None,
        target_modules=None,
        weight_update_mode=None,
        lora_alpha=None,
        lora_rank=None,
    )


def _on_diffusion_worker(worker, request, rank: int, gpus: list, load=None, **patches):
    """Hand ``request`` to world rank ``rank``, which loads through ``load``.

    It must not gather over the world: data-parallel replicas receive a request
    one after another, so the first would wait for ranks it has not reached.
    """

    def load_anything(named_tensors, **kwargs):
        return True, "Success"

    with (
        _diffusion_world(rank, gpus),
        patch(
            f"{_DIFFUSION_MODULE}.WeightsUpdater",
            return_value=SimpleNamespace(
                update_weights_from_tensor=load or load_anything
            ),
        ),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=AssertionError("a request handler gathered over the world"),
        ),
        contextlib.ExitStack() as stack,
    ):
        for name, value in patches.items():
            stack.enter_context(patch(f"{_DIFFUSION_MODULE}.{name}", value))
        return worker.update_weights_from_tensor(request)


@unittest.skipUnless(is_xpu(), "requires an Intel XPU device")
class TestXpuTensorShmSerialization(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        monkey_patch_torch_reductions()

    def tearDown(self):
        self.assertEqual(
            _segments_of(os.getpid()),
            [],
            "deserializing must unlink the staged shared-memory segment",
        )

    def test_roundtrip_preserves_values_shape_and_type(self):
        """Staging math (byte count, dtype view, contiguity) must be exact."""
        cases = {
            "bf16_2d": torch.arange(64, device="xpu", dtype=torch.bfloat16).reshape(
                8, 8
            ),
            "fp8": torch.arange(16, device="xpu").to(torch.float8_e4m3fn),
            "int64": torch.arange(10, device="xpu"),
            "zero_dim": torch.tensor(3.5, device="xpu"),
            "empty": torch.empty(0, 5, device="xpu"),
            "transposed": torch.arange(12, device="xpu").reshape(3, 4).t(),
            "parameter": torch.nn.Parameter(torch.ones(4, 4, device="xpu")),
        }
        for name, tensor in cases.items():
            with self.subTest(case=name):
                out = MultiprocessingSerializer.deserialize(
                    MultiprocessingSerializer.serialize(tensor)
                )
                expected = tensor.detach().contiguous()
                self.assertEqual(out.device.type, "xpu")
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                self.assertEqual(type(out), type(tensor))
                # Compare raw bytes so fp8 (which has no torch.equal) is covered.
                self.assertTrue(
                    torch.equal(
                        out.reshape(-1).view(torch.uint8),
                        expected.reshape(-1).view(torch.uint8),
                    )
                )

    def test_payload_outlives_an_unrelated_producer_process(self):
        """The consumer owns the staged segment, so it survives producer exit.

        A trainer actor serializes and an mp.spawn-ed scheduler deserializes, with
        no common authkey and no lifetime overlap guaranteed between the two.
        """
        payload_path = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), f"xpu_shm_payload_{os.getpid()}.b64"
        )
        self.addCleanup(
            lambda: os.path.exists(payload_path) and os.remove(payload_path)
        )

        producer = subprocess.run(
            [sys.executable, "-c", _PRODUCER_SOURCE, payload_path],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(
            producer.returncode,
            0,
            f"producer failed:\n{producer.stdout}\n{producer.stderr}",
        )
        producer_pid = int(producer.stdout.strip().splitlines()[-1])
        self.assertEqual(
            len(_segments_of(producer_pid)),
            1,
            "the staged segment must still exist after the producer exits",
        )

        with open(payload_path) as f:
            named_tensors = MultiprocessingSerializer.deserialize(f.read())

        (name, tensor) = named_tensors[0]
        expected = torch.arange(24, device="xpu", dtype=torch.bfloat16).reshape(4, 6)
        self.assertEqual(name, "w")
        self.assertEqual(tensor.device.type, "xpu")
        self.assertTrue(torch.equal(tensor, expected * 0.25))
        self.assertEqual(
            _segments_of(producer_pid),
            [],
            "deserializing must unlink the producer's segment",
        )

    def test_refuses_a_segment_it_did_not_stage(self):
        """The segment name arrives in a pickle from an unauthenticated request.

        Rebuilding reads the named segment into a model parameter and unlinks it,
        so a name outside the staged shape would be a read-and-unlink primitive
        over any /dev/shm segment the scheduler's uid owns.
        """
        victim = shared_memory.SharedMemory(
            create=True, size=8, name=f"not_staged_{os.getpid()}"
        )
        self.addCleanup(victim.unlink)
        self.addCleanup(victim.close)

        for name in (victim.name, "sgl_shm_xputensor_bogus", "sgl_shm_mq_1_abcdef12"):
            for rebuild in (_rebuild_xpu_tensor_from_shm, _release_staged_tensor):
                with self.subTest(name=name, rebuild=rebuild.__name__):
                    with self.assertRaisesRegex(RuntimeError, "Refusing to map"):
                        rebuild(torch.Tensor, (8,), torch.uint8, False, name, 8, True)
        self.assertTrue(os.path.exists(os.path.join(_SHM_DIR, victim.name)))

    def test_scoped_payload_serves_every_reader_from_one_segment(self):
        """Every TP rank's payload points at one segment, read in any order.

        Serializing once per TP rank must not stage one copy per rank, and no
        reader may unlink what another rank has yet to map. Only the copies
        serialize_per_reader makes share it; any other serialization stages
        afresh, and outside a producer-owned block it is just the loop.
        """
        weight = torch.arange(32, device="xpu", dtype=torch.bfloat16)
        with staged_xpu_segments(producer_owned=True):
            payloads = serialize_per_reader([("w", weight)], 3)
            self.assertEqual(len(_segments_of(os.getpid())), 1)

            for payload in payloads + payloads:
                ((_, out),) = MultiprocessingSerializer.deserialize(payload)
                self.assertTrue(torch.equal(out, weight))

            MultiprocessingSerializer.serialize([("w", weight)])
            self.assertEqual(len(_segments_of(os.getpid())), 2)

        self.assertEqual(_segments_of(os.getpid()), [])

        payloads = serialize_per_reader([("w", weight)], 2)
        self.assertEqual(len(_segments_of(os.getpid())), 2)
        for payload in payloads:
            ((_, out),) = MultiprocessingSerializer.deserialize(payload)
            self.assertTrue(torch.equal(out, weight))

    def test_with_two_stages_each_payload_waits_for_its_own_reader(self):
        """With --pp-size 2, stage 1 reads its own payload after stage 0 replied.

        Unlinking when the call returned left stage 1 a missing segment, and the
        error escaped its scheduler and took the server down; the scope must
        leave each payload to the rank that reads it.
        """
        weight = torch.arange(16, device="xpu", dtype=torch.float32)
        with staged_xpu_segments(producer_owned=False):
            payloads = [MultiprocessingSerializer.serialize(weight) for _ in range(2)]
        self.assertEqual(len(_segments_of(os.getpid())), 2)

        for left, pp_rank in enumerate((1, 0)):
            with get_parallel().override(
                pp_rank=pp_rank, pp_size=2, tp_rank=0, tp_size=1
            ):
                restored = TpModelWorker.deserialize_own_rank(None, payloads)
            self.assertTrue(torch.equal(restored, weight))
            self.assertEqual(len(_segments_of(os.getpid())), 1 - left)

    def test_a_reader_leaves_the_producers_crash_cleanup_intact(self):
        """Only the producer's resource_tracker entry reclaims a killed scope.

        A spawned scheduler shares its Engine's tracker, and a reader that
        attached tracked and then unregistered removed the producer's entry, so a
        producer killed mid-scope leaked its segment -- and concurrent readers
        raced each other for that one entry.
        """
        script = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), f"xpu_shm_killed_{os.getpid()}.py"
        )
        with open(script, "w") as f:
            f.write(_KILLED_PRODUCER_SOURCE)
        self.addCleanup(os.remove, script)

        run = subprocess.run(
            [sys.executable, script], capture_output=True, text=True, timeout=600
        )
        producer_pid, reader_exit = map(int, run.stdout.split())
        self.assertEqual(reader_exit, 0, run.stderr)

        # The tracker reclaims asynchronously, once it sees the producer is gone.
        deadline = time.monotonic() + 30
        while _segments_of(producer_pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertEqual(_segments_of(producer_pid), [])

    def test_rejected_payloads_do_not_accumulate_with_two_stages(self):
        """With --pp-size 2, a request rejected before it is deserialized -- here,
        outside a weight-update session -- was never read, so its segment was never
        unlinked, and every repeated rejection leaked a host copy of the bucket.
        Each stage turns down its own payload, and nothing may accumulate.
        """
        weight = torch.ones(1024, device="xpu")
        manager = _weight_updater()
        for _ in range(3):
            with staged_xpu_segments(producer_owned=False):
                payloads = [
                    MultiprocessingSerializer.serialize([("w", weight)])
                    for _ in range(2)
                ]
            request = _weight_request(payloads)
            for pp_rank in (0, 1):
                self.assertFalse(_on_stage(manager, request, pp_rank).success)
                self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)

    def test_a_rejection_releases_the_nested_per_rank_payloads(self):
        """A per-rank producer (weight_sync.utils.update_weights, as veRL uses)
        wraps each rank's bytes in a LocalSerializedTensor; a stage rejecting the
        outer request still has to release its own rank's inner one, and only it.
        """
        inners = [
            MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
            for _ in range(2)
        ]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        manager = _weight_updater()
        for pp_rank in (0, 1):
            self.assertFalse(
                _on_stage(manager, _weight_request([outer, outer]), pp_rank).success
            )
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)

    def test_a_runner_refusing_the_write_releases_without_reading(self):
        """With --pp-size 2, a selected runner that refuses weight writes (an
        active weight cache, say) turns the request down before its stage reads
        the payload, so each stage still has to release its own.
        """
        weight = torch.ones(1024, device="xpu")
        refusing = SimpleNamespace(
            weight_updater=SimpleNamespace(load_rejection=lambda op: "weight cache")
        )
        session = _WeightUpdateSession(selector="all")
        with staged_xpu_segments(producer_owned=False):
            payloads = [
                MultiprocessingSerializer.serialize([("w", weight)]) for _ in range(2)
            ]
        for pp_rank in (0, 1):
            manager = _weight_updater([("target", refusing)], session)
            result = _on_stage(manager, _weight_request(payloads), pp_rank)
            self.assertFalse(result.success)
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)

    def test_a_draft_only_write_of_a_derived_weight_releases_its_handles(self):
        """A direct, draft-only update naming a weight the draft derives from the
        target is turned down after the stage reads its payload but before it
        opens the per-rank handles nested in it, so each stage still has to
        release its own. It also has to wait for its TP group: a rank replying
        early let a producer-owned payload be unlinked before the others read it.
        """
        inners = [
            MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
            for _ in range(2)
        ]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        draft_model = torch.nn.Module()
        draft_model.w = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        draft_model.w.derived_weight_copy = True
        draft = SimpleNamespace(
            model=draft_model,
            weight_updater=SimpleNamespace(load_rejection=lambda op: None),
        )
        for pp_rank in (0, 1):
            manager = _weight_updater(session=_WeightUpdateSession(selector="draft"))
            manager.draft_worker = SimpleNamespace(
                weight_update_runners=lambda: [("draft", draft)],
                refresh_weight_copies=lambda: None,
                draft_weight_update_error=None,
            )
            request = _weight_request([outer, outer], selector="draft")
            request.load_format = "direct"
            barrier = MagicMock()
            result = _on_stage(manager, request, pp_rank, barrier)
            self.assertFalse(result.success)
            self.assertIn("derived from the target weights", result.message)
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)
            self.assertEqual(barrier.call_count, 1)

    def test_a_tensor_request_failing_validation_releases_its_payloads(self):
        """HTTP body validation -- an unknown selector, an entry that is not
        base64 -- turns a tensor request down before the tokenizer sees it, so
        the valid payloads beside the bad field stayed in /dev/shm.
        """
        from fastapi.testclient import TestClient

        from sglang.srt.entrypoints.http_server import app
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        # The admin key these routes require, which the API-key middleware reads.
        publish(ServerArgs(model_path="dummy", admin_api_key="admin"), role="tokenizer")
        self.addCleanup(reset_context)
        admin = {"Authorization": "Bearer admin"}

        def payloads():
            return [
                MultiprocessingSerializer.serialize(
                    [("w", torch.ones(64, device="xpu"))], output_str=True
                )
                for _ in range(2)
            ]

        client = TestClient(app)
        cases = {
            "update_unknown_selector": (
                "/update_weights_from_tensor",
                lambda: {"serialized_named_tensors": payloads(), "selector": "bogus"},
            ),
            "lora_entry_not_base64": (
                "/load_lora_adapter_from_tensors",
                lambda: {
                    "lora_name": "adapter",
                    "config_dict": {},
                    "serialized_named_tensors": [*payloads(), "not base64!"],
                },
            ),
        }
        for case, (route, body) in cases.items():
            with self.subTest(case=case):
                request = body()
                self.assertEqual(len(_segments_of(os.getpid())), 2)
                response = client.post(route, json=request, headers=admin)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(_segments_of(os.getpid()), [])

        # Without the admin key the request never gets that far, so it can make
        # the server unlink nothing.
        request = cases["update_unknown_selector"][1]()
        response = client.post("/update_weights_from_tensor", json=request)
        self.assertEqual(response.status_code, 401, response.text)
        self.assertEqual(len(_segments_of(os.getpid())), 2)
        release_undispatched(request["serialized_named_tensors"])

    def test_a_stage_without_the_selected_runner_releases_without_reading(self):
        """A stage hosting none of the selected runners must not read its payload
        -- that copied the whole bucket to its device for nothing -- nor open its
        per-rank handle, so it has to release both, without touching the other
        stage's, which that stage still has to load.
        """
        weight = torch.arange(64, device="xpu", dtype=torch.float32)
        inners = [MultiprocessingSerializer.serialize(weight) for _ in range(2)]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        loaded = []

        def load(named_tensors, load_format):
            if load_format != "flattened_bucket":
                loaded.extend(t.clone() for _, t in named_tensors)
            return True, "Success"

        runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                update_weights_from_tensor=load, load_rejection=lambda op: None
            )
        )
        session = _WeightUpdateSession(selector="all")
        read = []
        stages = (
            _weight_updater(session=session),
            _weight_updater([("target", runner)], session),
        )
        stages[0].tp_worker.deserialize_own_rank = read.append
        for pp_rank, manager in enumerate(stages):
            request = _weight_request([outer, outer])
            self.assertTrue(_on_stage(manager, request, pp_rank).success)
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)
        self.assertTrue(torch.equal(loaded[0], weight))

        # A flattened bucket, read by the runner itself, is released alike.
        flattened = [
            MultiprocessingSerializer.serialize({"flattened_tensor": weight})
            for _ in range(2)
        ]
        for pp_rank, manager in enumerate(stages):
            request = _weight_request(flattened)
            request.load_format = "flattened_bucket"
            self.assertTrue(_on_stage(manager, request, pp_rank).success)
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)
        self.assertEqual(read, [], "a stage with no selected runner read its payload")

    def test_a_request_turned_down_before_dispatch_releases_every_payload(self):
        """With --pp-size 2 a request the tokenizer turns down before dispatching
        it reaches no reader at all -- a LoRA load with LoRA disabled, with an
        unload of that name pending, or short of a payload per rank, or a weight
        update short of one, sent to data-parallel replicas or carrying a
        malformed entry -- so its payloads stayed in /dev/shm for good, nested
        per-rank ones included.
        """
        adapter = {"lora_A": torch.ones(64, device="xpu")}

        def lora(count):
            return LoadLoRAAdapterFromTensorsReqInput(
                lora_name="adapter",
                config_dict={},
                serialized_named_tensors=[
                    MultiprocessingSerializer.serialize(adapter) for _ in range(count)
                ],
            )

        cases = {
            "lora_disabled": (_tokenizer(), 2, False),
            "lora_unload_pending": (_tokenizer(pending_unloads=["adapter"]), 2, True),
            "lora_payload_missing": (_tokenizer(), 1, True),
        }
        for case, (tokenizer, count, enable_lora) in cases.items():
            with self.subTest(case=case):
                request = lora(count)
                self.assertEqual(len(_segments_of(os.getpid())), count)
                result = _in_tokenizer(
                    tokenizer.load_lora_adapter_from_tensors, request, enable_lora
                )
                self.assertFalse(result.success)
                self.assertEqual(_segments_of(os.getpid()), [])

        inners = [
            MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
            for _ in range(2)
        ]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[outer])
        self.assertEqual(len(_segments_of(os.getpid())), len(inners))
        success, _ = _in_tokenizer(_tokenizer().update_weights_from_tensor, update)
        self.assertFalse(success)
        self.assertEqual(_segments_of(os.getpid()), [])

        # A weight update on data-parallel replicas fails its assertion instead.
        update = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[
                MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
                for _ in range(2)
            ]
        )
        with self.assertRaises(AssertionError):
            _in_tokenizer(_tokenizer().update_weights_from_tensor, update, dp_size=2)
        self.assertEqual(_segments_of(os.getpid()), [])

        # The release there runs before the payloads are checked, so one sent
        # bare, not in a list, was released a character at a time -- a logged
        # failure per character, and the payload itself never.
        bare = MultiprocessingSerializer.serialize(
            torch.ones(64, device="xpu"), output_str=True
        )
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=bare)
        with (
            patch("sglang.srt.utils.xpu_tensor_shm.logger.warning") as warning,
            self.assertRaises(AssertionError),
        ):
            _in_tokenizer(_tokenizer().update_weights_from_tensor, update, dp_size=2)
        self.assertEqual(warning.call_count, 0)
        self.assertEqual(_segments_of(os.getpid()), [])

        # A malformed entry fails normalization, which runs before the payload
        # check, and the valid payload beside it was left staged.
        update = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=[
                MultiprocessingSerializer.serialize(
                    torch.ones(64, device="xpu"), output_str=True
                ),
                42,
            ]
        )
        with self.assertRaises(TypeError):
            _in_tokenizer(_tokenizer().update_weights_from_tensor, update)
        self.assertEqual(_segments_of(os.getpid()), [])

    def test_an_engine_request_repeating_one_payload_is_refused(self):
        """``[payload] * n`` holds one payload per engine rank, but the first rank
        to read it unlinks its segments and the others find them gone. The
        tokenizer turns it down before dispatch and releases it; the copies a
        producer-owned block shares, which no reader unlinks, still go through.
        """
        weight = torch.ones(64, device="xpu")
        payload = MultiprocessingSerializer.serialize([("w", weight)])
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[payload] * 2)
        success, message = _in_tokenizer(
            _tokenizer().update_weights_from_tensor, update
        )
        self.assertFalse(success)
        self.assertIn("share staged XPU tensor segments", message)
        self.assertEqual(_segments_of(os.getpid()), [])

        # The same through per-rank payloads nested in one repeated outer
        # payload, as weight_sync.utils.update_weights sends: the scan stopped at
        # the outer one, which holds only their bytes.
        inner = MultiprocessingSerializer.serialize(weight)
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=[inner, inner]))]
        )
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[outer] * 2)
        success, message = _in_tokenizer(
            _tokenizer().update_weights_from_tensor, update
        )
        self.assertFalse(success)
        self.assertIn("share staged XPU tensor segments", message)
        self.assertEqual(_segments_of(os.getpid()), [])

        # One LocalSerializedTensor for two weights: each rank's nested payload
        # is its own, but the rank reads it once per weight, and the second read
        # found it gone -- the scan counted it once per rank.
        reused = LocalSerializedTensor(
            values=[MultiprocessingSerializer.serialize(weight) for _ in range(2)]
        )
        outer = MultiprocessingSerializer.serialize([("w", reused), ("tied", reused)])
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[outer] * 2)
        success, message = _in_tokenizer(
            _tokenizer().update_weights_from_tensor, update
        )
        self.assertFalse(success)
        self.assertIn("can be read only once", message)
        self.assertEqual(_segments_of(os.getpid()), [])

        payload = MultiprocessingSerializer.serialize({"lora_A": weight})
        lora = LoadLoRAAdapterFromTensorsReqInput(
            lora_name="adapter", config_dict={}, serialized_named_tensors=[payload] * 2
        )
        result = _in_tokenizer(_tokenizer().load_lora_adapter_from_tensors, lora)
        self.assertFalse(result.success)
        self.assertIn("share staged XPU tensor segments", result.error_message)
        self.assertEqual(_segments_of(os.getpid()), [])

        dispatched = []

        async def dispatch(obj):
            dispatched.append(obj)
            return [SimpleNamespace(success=True, message="Success")]

        tokenizer = _tokenizer()
        tokenizer.update_weights_from_tensor_communicator = dispatch
        tokenizer.is_pause_cond, tokenizer.is_pause = asyncio.Condition(), True
        tokenizer.mm_processor = None
        with staged_xpu_segments(producer_owned=True):
            update = UpdateWeightsFromTensorReqInput(
                serialized_named_tensors=serialize_per_reader([("w", weight)], 2)
            )
            self.assertEqual(len(_segments_of(os.getpid())), 1)
            success, _ = _in_tokenizer(tokenizer.update_weights_from_tensor, update)
        self.assertTrue(success)
        self.assertEqual(len(dispatched), 1)

        # A repeated outer payload whose ranks each have their own nested one is
        # what weight_sync sends, and goes through.
        inners = [MultiprocessingSerializer.serialize(weight) for _ in range(2)]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[outer] * 2)
        success, _ = _in_tokenizer(tokenizer.update_weights_from_tensor, update)
        self.assertTrue(success)
        self.assertEqual(len(dispatched), 2)
        release_undispatched(update.serialized_named_tensors)  # no reader here

        # A tensor sent under two names within one payload, as tied weights are,
        # is pickled once and read once, so it still goes through.
        tied = [
            MultiprocessingSerializer.serialize([("w", weight), ("tied", weight)])
            for _ in range(2)
        ]
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=tied)
        success, _ = _in_tokenizer(tokenizer.update_weights_from_tensor, update)
        self.assertTrue(success)
        self.assertEqual(len(dispatched), 3)
        for restored in _read_every_rank(tied, pp_size=2, tp_size=1):
            self.assertEqual([name for name, _ in restored], ["w", "tied"])
            self.assertIs(restored[0][1], restored[1][1])
            self.assertTrue(torch.equal(restored[0][1], weight))
        self.assertEqual(_segments_of(os.getpid()), [])

    def test_data_parallel_replicas_are_turned_down_under_python_O(self):
        """The tokenizer releases the payloads of a weight update sent to
        data-parallel replicas, then turned it down with an assert. Under
        python -O the assert is gone, and the released payloads were dispatched
        to readers that would find their segments missing.
        """
        run = subprocess.run(
            [sys.executable, "-O", "-c", _DATA_PARALLEL_UNDER_O_SOURCE],
            capture_output=True,
            text=True,
            timeout=600,
        )
        lines = run.stdout.strip().splitlines()
        if lines:
            self.addCleanup(_unlink_segments_of, int(lines[0]))
        self.assertEqual(run.returncode, 0, f"{run.stdout}\n{run.stderr}")
        self.assertEqual(lines[-1], "1 refused 0 0")

    def test_a_dispatched_lora_load_leaves_its_payloads_to_the_readers(self):
        """Stage 0 replies while stage 1 may still be reading its payload, so the
        tokenizer must release nothing once the load has been sent."""
        weight = torch.arange(64, device="xpu", dtype=torch.float32)
        payloads = [
            MultiprocessingSerializer.serialize({"lora_A": weight}) for _ in range(2)
        ]
        tokenizer = _tokenizer()
        sent = []

        async def dispatch(obj, *, lora_path):
            sent.append(obj)
            return SimpleNamespace(success=True)

        tokenizer._load_lora_adapter_locked = dispatch
        request = LoadLoRAAdapterFromTensorsReqInput(
            lora_name="adapter", config_dict={}, serialized_named_tensors=payloads
        )
        self.assertTrue(
            _in_tokenizer(tokenizer.load_lora_adapter_from_tensors, request).success
        )
        self.assertEqual(sent, [request])
        self.assertEqual(len(_segments_of(os.getpid())), 2)

        for left, pp_rank in enumerate((1, 0)):
            with get_parallel().override(
                pp_rank=pp_rank, pp_size=2, tp_rank=0, tp_size=1
            ):
                restored = TpModelWorker.deserialize_own_rank(None, payloads)
            self.assertTrue(torch.equal(restored["lora_A"], weight))
            self.assertEqual(len(_segments_of(os.getpid())), 1 - left)

    def test_a_lora_load_leaves_each_tp_rank_its_payload(self):
        """Each TP rank unlinks its own LoRA payload, so the staging does not
        depend on when TP0 replies. When TP0 replied before the other TP ranks
        had read, unlinking on return left TP1 a missing segment and killed its
        scheduler; here TP1 reads only after the call has returned.
        """
        adapter = {"lora_A": torch.arange(64, device="xpu", dtype=torch.float32)}
        sent = []

        async def load(request, _):
            sent.append(request.serialized_named_tensors)
            # TP0 loads its own payload, then replies for the engine.
            with get_parallel().override(pp_rank=0, pp_size=1, tp_rank=0, tp_size=2):
                TpModelWorker.deserialize_own_rank(None, sent[0])
            return SimpleNamespace(success=True)

        engine = _engine(load_lora_adapter_from_tensors=load)
        self.addCleanup(engine.loop.close)
        with get_parallel().override(pp_size=1, tp_size=2):
            result = Engine.load_lora_adapter_from_tensors(
                engine, "adapter", adapter, {}
            )
        self.assertTrue(result.success)

        self.assertEqual(len(_segments_of(os.getpid())), 1)
        with get_parallel().override(pp_rank=0, pp_size=1, tp_rank=1, tp_size=2):
            restored = TpModelWorker.deserialize_own_rank(None, sent[0])
        self.assertTrue(torch.equal(restored["lora_A"], adapter["lora_A"]))

    def test_a_serialization_failing_partway_unlinks_what_it_staged(self):
        """/dev/shm running out on a later tensor left the ones staged before it:
        where readers unlink them they were already untracked, and the request
        carrying them was never sent, so nothing would unlink them and every
        retry, however small, found less room.
        """
        named = [(f"w{i}", torch.full((256,), i, device="xpu")) for i in range(2)]

        def update(engine):
            return Engine.update_weights_from_tensor(engine, named)

        def load_lora(engine):
            return Engine.load_lora_adapter_from_tensors(engine, "a", dict(named), {})

        # (pp_size, tp_size, the staging that finds /dev/shm full, call). With one
        # stage the ranks share segments, so the second staging is the first
        # payload's second tensor; otherwise the third is the second payload's
        # first, with a whole payload staged before it.
        cases = {
            "update_pp1": (1, 2, 2, update),
            "update_pp2": (2, 1, 3, update),
            "lora_tp2": (1, 2, 3, load_lora),
        }
        for case, (pp_size, tp_size, failing, call) in cases.items():
            with self.subTest(case=case):
                sent = []

                async def send(obj, _):
                    sent.append(obj)

                engine = _engine(
                    update_weights_from_tensor=send,
                    load_lora_adapter_from_tensors=send,
                )
                self.addCleanup(engine.loop.close)
                with (
                    get_parallel().override(pp_size=pp_size, tp_size=tp_size),
                    _failing_on_staging(failing),
                    self.assertRaisesRegex(RuntimeError, "enlarge /dev/shm"),
                ):
                    call(engine)
                self.assertEqual(sent, [])
                self.assertEqual(_segments_of(os.getpid()), [])

    def test_a_request_failing_after_it_was_sent_leaves_its_payloads(self):
        """An exception once the payloads were sent -- a dropped connection, an
        interrupted wait -- unlinked them while the schedulers could still be
        mapping them, and a scheduler finding its segment gone failed the load.
        Only a failure before the send may unlink them.
        """
        weight = torch.arange(64, device="xpu", dtype=torch.float32)
        sent = []

        async def lost(obj, _):
            sent.append(obj.serialized_named_tensors)
            raise ConnectionResetError("lost the engine")

        for pp_size, tp_size in ((1, 2), (2, 1)):
            with self.subTest(pp_size=pp_size):
                sent.clear()
                engine = _engine(update_weights_from_tensor=lost)
                self.addCleanup(engine.loop.close)
                with (
                    get_parallel().override(pp_size=pp_size, tp_size=tp_size),
                    self.assertRaises(ConnectionResetError),
                ):
                    Engine.update_weights_from_tensor(engine, [("w", weight)])
                self.assertEqual(
                    len(_segments_of(os.getpid())), 1 if pp_size == 1 else 2
                )
                for ((_, out),) in _read_every_rank(sent[0], pp_size, tp_size):
                    self.assertTrue(torch.equal(out, weight))
                # With one stage the producer owns the segment, and its tracker
                # would reclaim it at exit.
                _unlink_segments_of(os.getpid())

    def test_the_http_adapter_keeps_payloads_until_the_server_answers(self):
        """Over HTTP a failed wait may leave the server still reading, so its
        payloads stay; any answer, an error status included, means none is.
        """
        weight = torch.arange(64, device="xpu", dtype=torch.float32)
        sent = []

        def answer(status):
            response = requests.Response()
            response.status_code, response.reason = status, "status"
            response.url, response._content = "http://engine", b'{"success": true}'
            return response

        def lost():
            raise requests.ConnectionError("lost the engine")

        cases = {
            "connection_lost": (lost, requests.ConnectionError, 1),
            "error_status": (lambda: answer(400), requests.HTTPError, 0),
            "success": (lambda: answer(200), None, 0),
        }
        for case, (reply, raised, left) in cases.items():
            with self.subTest(case=case):
                sent.clear()

                def post(endpoint, request):
                    sent.append(request["serialized_named_tensors"])
                    return reply()

                with patch(
                    "sglang.srt.entrypoints.http_server_engine.launch_server_process"
                ):
                    adapter = HttpServerEngineAdapter(model_path="dummy", tp_size=2)
                with (
                    patch.object(adapter, "_post", side_effect=post),
                    contextlib.ExitStack() as stack,
                ):
                    if raised is not None:
                        stack.enter_context(self.assertRaises(raised))
                    adapter.update_weights_from_tensor([("w", weight)])
                self.assertEqual(len(_segments_of(os.getpid())), left)
                if left:
                    for ((_, out),) in _read_every_rank(sent[0], 1, 2):
                        self.assertTrue(torch.equal(out, weight))
                    _unlink_segments_of(os.getpid())

    def test_a_malformed_request_is_turned_down_without_crashing(self):
        """A rejected request with nested per-rank payloads short of this rank's,
        or with no payload for this rank at all, raised IndexError out of the
        release and took the scheduler down instead of answering; an unhashable
        nested payload stopped the release of the payloads beside it.
        """
        inner = MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=[inner])), ("not a pair",)]
        )
        manager = _weight_updater()
        for payloads in ([outer], [outer, outer]):
            with self.subTest(payloads=len(payloads)):
                result = _on_stage(manager, _weight_request(payloads), pp_rank=1)
                self.assertFalse(result.success)
                self.assertEqual(len(_segments_of(os.getpid())), 1)
        # Rank 0's own nested payload is there, and its stage still releases it.
        self.assertFalse(_on_stage(manager, _weight_request([outer] * 2), 0).success)
        self.assertEqual(_segments_of(os.getpid()), [])

        # Turned down before dispatch, every rank's nested payload is released,
        # an unhashable bytearray one included, past one that is not a payload.
        inners = [
            MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
            for _ in range(2)
        ]
        values = [inners[0], ["not a payload"], bytearray(inners[1])]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=values))]
        )
        update = UpdateWeightsFromTensorReqInput(serialized_named_tensors=[outer])
        success, _ = _in_tokenizer(_tokenizer().update_weights_from_tensor, update)
        self.assertFalse(success)

    def test_releasing_a_mixed_payload_skips_its_cpu_tensors(self):
        """A release rebuilt every tensor in the payload, so a CPU tensor whose fd
        could not be received -- from a producer with another multiprocessing
        authkey -- failed the release before it reached the XPU tensors after
        it, and their segments stayed in /dev/shm.
        """
        payload = MultiprocessingSerializer.serialize(
            [("cpu", torch.ones(8)), ("xpu", torch.ones(64, device="xpu"))]
        )

        def unreceivable(*args):
            raise mp.AuthenticationError("digest received was wrong")

        with (
            patch("torch.multiprocessing.reductions.rebuild_storage_fd", unreceivable),
            patch(
                "torch.multiprocessing.reductions.rebuild_storage_filename",
                unreceivable,
            ),
        ):
            with self.assertRaises(mp.AuthenticationError):
                MultiprocessingSerializer.deserialize(payload)
            self.assertEqual(len(_segments_of(os.getpid())), 1)
            released = release_unread(payload)
        self.assertEqual([name for name, _ in released], ["cpu", "xpu"])
        self.assertEqual(_segments_of(os.getpid()), [])

    def test_readers_leave_resource_tracker_alone(self):
        """Before Python 3.13 a reader attached untracked by patching
        resource_tracker.register process-wide, and unlinked by patching
        unregister. Readers in overlapping threads could restore each other's
        no-op, leaving tracking off for the process -- or a stale unregister
        that let the producer's tracker reclaim segments still to be read.
        """
        payload = MultiprocessingSerializer.serialize(torch.ones(64, device="xpu"))
        tracker = (resource_tracker.register, resource_tracker.unregister)
        untouched = []

        def recording(call):
            def wrapper(*args, **kwargs):
                current = (resource_tracker.register, resource_tracker.unregister)
                untouched.append(current == tracker)
                return call(*args, **kwargs)

            return wrapper

        with (
            patch("_posixshmem.shm_open", recording(_posixshmem.shm_open)),
            patch("_posixshmem.shm_unlink", recording(_posixshmem.shm_unlink)),
        ):
            MultiprocessingSerializer.deserialize(payload)
        self.assertEqual(untouched, [True, True])

    def test_a_diffusion_worker_refuses_one_payload_for_several_workers(self):
        """multimodal_gen handed one payload to every worker, and only the first
        replies. An XPU payload's one reader unlinks it, so the other workers
        kept their old weights while the reply said success. With more than one
        worker XPU needs one payload per worker, and the first worker releases
        the refused one.
        """
        worker = GPUWorkerPostTrainingMixin()
        worker.pipeline = object()
        request = SimpleNamespace(
            serialized_named_tensors=[
                MultiprocessingSerializer.serialize(
                    [("w", torch.ones(8, device="xpu"))]
                )
            ],
            payload_gpu_uuids=None,
        )
        for rank, left in ((1, 1), (0, 0)):
            with patch(
                f"{GPUWorkerPostTrainingMixin.__module__}.get_world_group",
                return_value=SimpleNamespace(world_size=2, rank_in_group=rank),
            ):
                success, message = worker.update_weights_from_tensor(request)
            self.assertFalse(success)
            self.assertIn("one payload per worker", message)
            self.assertEqual(len(_segments_of(os.getpid())), left)

        # A payload sent bare, not in a list, is refused by every worker too.
        request.serialized_named_tensors = MultiprocessingSerializer.serialize(
            [("w", torch.ones(8, device="xpu"))], output_str=True
        )
        with patch(
            f"{GPUWorkerPostTrainingMixin.__module__}.get_world_group",
            return_value=SimpleNamespace(world_size=2, rank_in_group=0),
        ):
            success, message = worker.update_weights_from_tensor(request)
        self.assertFalse(success)
        self.assertIn("must be a list", message)
        self.assertEqual(_segments_of(os.getpid()), [])

    def test_a_diffusion_worker_refuses_labels_that_miss_a_worker(self):
        """Labeled payloads skipped the per-worker count: with two workers, one
        payload for the first worker's GPU let it reply success while the other
        kept its old weights, and a label naming no worker's GPU left its
        payload staged with no reader. Every worker checks the labels against
        every worker's GPU, gathered at init -- gathered in the handler, they
        hung data-parallel replicas, which receive a request one after another
        -- so all refuse alike, and the first releases them.
        """
        gpus = ["gpu-a", "gpu-b"]
        loaded = []

        def load(named_tensors, **kwargs):
            loaded.append(named_tensors)
            return True, "Success"

        def request(labels):
            return _diffusion_request(
                [
                    MultiprocessingSerializer.serialize(
                        [("w", torch.ones(8, device="xpu"))]
                    )
                    for _ in labels
                ],
                labels,
            )

        # Each worker sends its own GPU at init and keeps every worker's.
        sent = []

        def gather(gathered, own_gpu_uuid, group):
            sent.append(own_gpu_uuid)
            gathered[:] = gpus

        for rank in range(len(gpus)):
            worker = GPUWorkerPostTrainingMixin()
            worker.local_rank = rank
            with (
                _diffusion_world(rank, gpus),
                patch("torch.distributed.all_gather_object", side_effect=gather),
            ):
                worker.gather_worker_gpu_uuids()
            self.assertEqual(worker._worker_gpu_uuids, gpus)
        self.assertEqual(sent, gpus)

        cases = {
            "one_worker_labeled": ["gpu-a"],
            "unknown_gpu": ["gpu-a", "gpu-c"],
            "a_gpu_twice": ["gpu-a", "gpu-a"],
        }
        for case, labels in cases.items():
            with self.subTest(case=case):
                refused = request(labels)
                for rank, worker in reversed(list(enumerate(_diffusion_workers(gpus)))):
                    success, message = _on_diffusion_worker(
                        worker, refused, rank, gpus, load
                    )
                    self.assertFalse(success)
                    self.assertIn("each worker's GPU exactly once", message)
                    left = 0 if rank == 0 else len(labels)
                    self.assertEqual(len(_segments_of(os.getpid())), left)

        # Labels of another type, which the HTTP endpoint passes through, raised
        # before the refusal released anything.
        for case, labels in {"not_strings": [0, 1], "not_a_list": 7}.items():
            with self.subTest(case=case):
                refused = _diffusion_request(request(gpus).serialized_named_tensors)
                refused.payload_gpu_uuids = labels
                for rank, worker in reversed(list(enumerate(_diffusion_workers(gpus)))):
                    success, message = _on_diffusion_worker(
                        worker, refused, rank, gpus, load
                    )
                    self.assertFalse(success)
                    self.assertIn("must be a list of GPU UUID strings", message)
                    left = 0 if rank == 0 else len(gpus)
                    self.assertEqual(len(_segments_of(os.getpid())), left)
        self.assertEqual(loaded, [])

        # A worker that never gathered them cannot check the labels.
        (worker, _) = _diffusion_workers(gpus)
        del worker._worker_gpu_uuids
        success, message = _on_diffusion_worker(
            worker, request(["gpu-a", "gpu-b"]), 0, gpus, load
        )
        self.assertFalse(success)
        self.assertIn("not gathered at init", message)
        self.assertEqual(_segments_of(os.getpid()), [])

        # Labels naming each worker's GPU once, in any order, still load.
        made = _diffusion_workers(gpus)
        for _ in range(2):
            accepted = request(["gpu-b", "gpu-a"])
            for rank, worker in enumerate(made):
                self.assertEqual(
                    _on_diffusion_worker(worker, accepted, rank, gpus, load),
                    (True, "Success"),
                )
        self.assertEqual(len(loaded), 4)

    def test_a_diffusion_request_repeating_one_payload_is_refused(self):
        """``[payload] * n`` passed the one-payload-per-worker checks, labeled or
        not, but the first worker to read it unlinks its segments, so the next
        found them gone after the first could already reply success. Every
        worker refuses it, and the first releases it.
        """
        gpus = ["gpu-a", "gpu-b"]
        for labels in (None, ["gpu-a", "gpu-b"]):
            with self.subTest(labeled=labels is not None):
                payload = MultiprocessingSerializer.serialize(
                    [("w", torch.ones(8, device="xpu"))]
                )
                repeated = _diffusion_request([payload] * 2, labels)
                for rank, worker in reversed(list(enumerate(_diffusion_workers(gpus)))):
                    success, message = _on_diffusion_worker(
                        worker, repeated, rank, gpus
                    )
                    self.assertFalse(success)
                    self.assertIn("share staged XPU tensor segments", message)
                    left = 0 if rank == 0 else 1
                    self.assertEqual(len(_segments_of(os.getpid())), left)

    def test_a_cpu_diffusion_backend_on_an_xpu_host_takes_one_payload(self):
        """The XPU payload checks asked whether the host has an XPU, which the
        CPU platform answers yes to here, so a CPU diffusion server refused a
        multi-worker update with one payload that every CPU worker can read.
        They follow the platform the server selected.
        """
        from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform

        cpu = CpuPlatform()
        self.assertTrue(cpu.is_xpu(), "the hardware check the gate must not use")
        gpus = ["cpu-0", "cpu-1"]
        for rank, worker in enumerate(_diffusion_workers(gpus)):
            request = _diffusion_request(
                [MultiprocessingSerializer.serialize([("w", torch.ones(8))])]
            )
            self.assertEqual(
                _on_diffusion_worker(
                    worker, request, rank, gpus, diffusion_platform=cpu
                ),
                (True, "Success"),
            )

    def test_a_read_failing_partway_releases_the_rest_of_its_payload(self):
        """A read of a payload that stopped partway -- the device out of memory,
        say -- left its later tensors staged with no reader, and the nested
        per-rank payloads it had not reached. Each reader releases what is left
        of its own payload, and only its own: the other stage still loads.
        """
        no_memory = patch(
            "sglang.srt.utils.xpu_tensor_shm._UntrackedMapping",
            side_effect=OSError(errno.ENOMEM, os.strerror(errno.ENOMEM)),
        )
        runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                update_weights_from_tensor=lambda named_tensors, load_format: (
                    True,
                    "Success",
                ),
                load_rejection=lambda op: None,
            )
        )
        session = _WeightUpdateSession(selector="all")
        pair = [
            ("a", torch.ones(64, device="xpu")),
            ("b", torch.zeros(64, device="xpu")),
        ]

        def flat():
            return [MultiprocessingSerializer.serialize(pair) for _ in range(2)]

        def nested():
            per_rank = [
                (
                    name,
                    LocalSerializedTensor(
                        values=[
                            MultiprocessingSerializer.serialize(tensor)
                            for _ in range(2)
                        ]
                    ),
                )
                for name, tensor in pair
            ]
            return [MultiprocessingSerializer.serialize(per_rank)] * 2

        for case, staged in (("tensors", flat), ("nested", nested)):
            with self.subTest(case=case):
                payloads = staged()
                self.assertEqual(len(_segments_of(os.getpid())), 4)
                manager = _weight_updater([("target", runner)], session)
                with no_memory, self.assertRaises(OSError):
                    _on_stage(manager, _weight_request(payloads), pp_rank=0)
                self.assertEqual(len(_segments_of(os.getpid())), 2)
                manager = _weight_updater([("target", runner)], session)
                result = _on_stage(manager, _weight_request(payloads), pp_rank=1)
                self.assertTrue(result.success)
                self.assertEqual(_segments_of(os.getpid()), [])

        # A diffusion worker answers with an error instead, after the release.
        worker = GPUWorkerPostTrainingMixin()
        worker.pipeline = object()
        request = SimpleNamespace(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(pair)],
            payload_gpu_uuids=None,
        )
        with (
            patch(
                f"{GPUWorkerPostTrainingMixin.__module__}.get_world_group",
                return_value=SimpleNamespace(world_size=1, rank_in_group=0),
            ),
            no_memory,
        ):
            success, message = worker.update_weights_from_tensor(request)
        self.assertFalse(success)
        self.assertIn("Failed to deserialize", message)
        self.assertEqual(_segments_of(os.getpid()), [])

    def test_the_weight_sync_producer_unlinks_what_it_staged_on_failure(self):
        """weight_sync.utils.update_weights, which veRL calls, serialized its
        batch outside any scope, so running out of /dev/shm partway left what it
        had staged with no reader, for good -- and the failing rank skipped the
        gather, leaving the others in it until the process group timed out. Every
        rank still joins the gather, and until the request is built the root owns
        what it gathered and staged: it unlinks all of it if the gather, a peer
        or building the request fails. Another rank's payloads, once handed to
        the gather, stay for their readers. Every rank then learns whether the
        root can send: a healthy rank that returned while the root raised went on
        to its next training collective and waited there. A rank whose
        serialization fails still takes part in every later tensor's
        full_tensor(), a collective, and the root's error names every rank that
        failed, itself included.
        """
        params = [
            ("a", torch.ones(64, device="xpu")),
            ("b", torch.zeros(64, device="xpu")),
        ]

        def peer_batch():
            """Another rank's batch, as the root's gather receives it."""
            return [
                (name, [MultiprocessingSerializer.serialize(t) for _ in range(2)])
                for name, t in params
            ]

        def run(rank, sent, gathered=(), gather_error=None, root_says=None, told=None):
            """Rank ``rank`` of the trainer group; the root's gather receives
            ``gathered`` from the other ranks, and another rank hears
            ``root_says`` from the root after the gather. ``sent`` records what
            the rank gathered, ``told`` what it broadcast after the pipeline
            size."""
            mesh = MagicMock()
            mesh["tp"].mesh.size.return_value = (1 + len(gathered),)
            mesh["tp"].mesh.tolist.return_value = list(range(1 + len(gathered)))
            mesh["tp"].get_local_rank.return_value = rank
            broadcasts = []

            def broadcast(objects, src, group):
                broadcasts.append(list(objects))
                if len(broadcasts) == 1:
                    objects[0] = 2  # the pipeline size
                elif told is not None:
                    told.append(objects[0])
                    if rank != 0:
                        objects[0] = root_says

            def gather(obj, object_gather_list, dst, group):
                sent.append(obj)
                if gather_error is not None:
                    raise gather_error
                if object_gather_list is not None:
                    object_gather_list[:] = [obj, *gathered]

            with (
                get_parallel().override(pp_size=2),
                patch(
                    "sglang.srt.weight_sync.utils.dist.broadcast_object_list",
                    side_effect=broadcast,
                ),
                patch(
                    "sglang.srt.weight_sync.utils.dist.gather_object",
                    side_effect=gather,
                ),
            ):
                return asyncio.run(update_weights(None, params, "tp", mesh))

        # A rank running out of /dev/shm still joins the gather, with its error,
        # on the first tensor or partway through the batch. It still takes part
        # in each later tensor's full_tensor(): leaving the loop, it left the
        # others waiting in the next one.
        for rank, failing_segment in itertools.product((1, 0), (1, 3)):
            with self.subTest(case="staging", rank=rank, segment=failing_segment):
                sent, told, preprocessed = [], [], []

                def preprocess(tensor):
                    preprocessed.append(tensor)
                    return _preprocess_tensor_for_update_weights(tensor)

                peers = [peer_batch()] if rank == 0 else [None]
                with (
                    _failing_on_staging(failing_segment),
                    patch(
                        "sglang.srt.weight_sync.utils._preprocess_tensor_for_update_weights",
                        preprocess,
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    run(rank, sent, gathered=peers, told=told)
                self.assertEqual(len(preprocessed), len(params))
                self.assertEqual(len(sent), 1)
                self.assertEqual(len(told), 1, "it raised before hearing the root")
                self.assertIsInstance(sent[0], _FailedBatch)
                self.assertIn(f"trainer rank {rank}", sent[0].error)
                self.assertEqual(_segments_of(os.getpid()), [])

        # The root failing too named only itself.
        with self.subTest(case="root_and_a_peer"):
            told = []
            peers = [_FailedBatch("trainer rank 1: OSError(28, 'No space left')")]
            with _failing_on_staging(1), self.assertRaises(RuntimeError) as raised:
                run(0, [], gathered=peers, told=told)
            self.assertRegex(
                str(raised.exception), "trainer rank 0: .*; trainer rank 1: "
            )
            self.assertIn("Failed to stage", str(raised.exception.__cause__))
            self.assertEqual(told, [repr(raised.exception)])
            self.assertEqual(_segments_of(os.getpid()), [])

        failures = {
            "a_peer_failed": lambda: [
                peer_batch(),
                _FailedBatch("trainer rank 2: OSError(28, 'No space left')"),
            ],
            "unequal_batches": lambda: [peer_batch() + peer_batch()],
        }
        for case, gathered in failures.items():
            with self.subTest(case=case):
                told = []
                with self.assertRaises((RuntimeError, ValueError)) as raised:
                    run(0, [], gathered=gathered(), told=told)
                if case == "a_peer_failed":
                    self.assertIn("trainer rank 2", str(raised.exception))
                self.assertEqual(_segments_of(os.getpid()), [])
                # ... and tells every rank, with the error it raises.
                self.assertEqual(len(told), 1)
                self.assertEqual(told[0], repr(raised.exception))

        # A healthy rank hears whether the root sends: it returns only if so,
        # and its handed-off payloads stay, for the readers or the root.
        for root_says in (None, "RuntimeError('Serializing the weights failed')"):
            with self.subTest(case="healthy_peer", root_failed=root_says is not None):
                told = []
                if root_says is None:
                    self.assertIsNone(run(1, [], [None], root_says=None, told=told))
                else:
                    with self.assertRaisesRegex(RuntimeError, "did not send"):
                        run(1, [], [None], root_says=root_says, told=told)
                self.assertEqual(told, [None])
                self.assertEqual(len(_segments_of(os.getpid())), 4)
                _unlink_segments_of(os.getpid())

        with self.subTest(case="root_gather"):
            told = []
            with self.assertRaises(ConnectionError):
                run(
                    0,
                    [],
                    [None],
                    gather_error=ConnectionError("lost a rank"),
                    told=told,
                )
            self.assertEqual(_segments_of(os.getpid()), [])
            self.assertEqual(told, [], "a broken group has no outcome to broadcast")

        with self.subTest(case="handed_off"):
            with self.assertRaises(ConnectionError):
                run(1, [], [None], gather_error=ConnectionError("lost the root"))
            self.assertEqual(len(_segments_of(os.getpid())), 4)
            _unlink_segments_of(os.getpid())

    def test_a_scope_lets_go_of_its_tensors_when_it_closes(self):
        """The handle outlives the block in `with ... as staging`, and it kept
        every source tensor -- a whole device bucket -- alive after it.
        """
        for failed_after_hand_off in (False, True):
            with self.subTest(failed_after_hand_off=failed_after_hand_off):
                weight = torch.ones(64, device="xpu")
                source = weakref.ref(weight)
                with contextlib.suppress(ConnectionError):
                    with staged_xpu_segments(producer_owned=True) as staging:
                        MultiprocessingSerializer.serialize(weight)
                        staging.hand_off()
                        if failed_after_hand_off:
                            raise ConnectionError("lost the engine")
                del weight
                gc.collect()
                self.assertIsNone(source(), "the closed scope still holds it")
                del staging
                # Left to the producer's resource_tracker after a failure.
                _unlink_segments_of(os.getpid())

    def test_concurrent_installs_wait_for_the_registration(self):
        """Two threads installing the XPU reducer at once: the second returned
        while the first was still registering it, before its serializations
        would stage, or saved the first's patch as torch's original, making
        every non-XPU reduction recurse.
        """
        run = subprocess.run(
            [sys.executable, "-c", _CONCURRENT_INSTALL_SOURCE],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(run.returncode, 0, f"{run.stdout}\n{run.stderr}")
        self.assertEqual(run.stdout.strip().splitlines()[-1], "True True")

    def test_scope_takes_an_inference_tensor(self):
        """Weights built under torch.inference_mode() keep no version counter, so
        keying a --pp-size 1 scope on it raised where --pp-size 2 worked. The key
        needs none, so such a tensor shares its segment like any other, and the
        scope still reclaims it.
        """
        with torch.inference_mode():
            weight = torch.arange(8, device="xpu", dtype=torch.float32) * 0.5
        with staged_xpu_segments(producer_owned=True):
            payloads = serialize_per_reader([("w", weight)], 2)
            self.assertEqual(len(_segments_of(os.getpid())), 1)
            for payload in payloads:
                ((_, out),) = MultiprocessingSerializer.deserialize(payload)
                self.assertTrue(torch.equal(out, weight))

        self.assertEqual(_segments_of(os.getpid()), [])

    def test_scope_reclaims_payloads_no_reader_took(self):
        """A request rejected before deserializing, e.g. outside a weight-update
        session, must not leave its staging in /dev/shm."""
        with staged_xpu_segments(producer_owned=True):
            for i in range(3):
                MultiprocessingSerializer.serialize(torch.full((64,), i, device="xpu"))
            self.assertEqual(len(_segments_of(os.getpid())), 3)

        self.assertEqual(_segments_of(os.getpid()), [])

    def test_scope_leaves_payloads_serialized_before_it(self):
        """A flattened_bucket caller serializes its next bucket ahead of the call.

        That payload is unlinked by its reader, so a scope that does not own it
        must leave it alone.
        """
        weight = torch.ones(16, device="xpu")
        next_bucket = MultiprocessingSerializer.serialize(weight)
        with staged_xpu_segments(producer_owned=True):
            MultiprocessingSerializer.serialize(torch.zeros(16, device="xpu"))

        self.assertEqual(len(_segments_of(os.getpid())), 1)
        self.assertTrue(
            torch.equal(MultiprocessingSerializer.deserialize(next_bucket), weight)
        )

    def test_scope_restages_a_tensor_written_in_place(self):
        """Dedup keys on the storage address, which a write keeps.

        Serving the earlier segment would hand the scheduler stale weights. A
        version counter did not see a write through .data, as an optimizer step
        or a weight copy makes, so serializations share a segment only inside
        serialize_per_reader, between which nothing can write.
        """
        writes = {
            "in_place": lambda weight: weight.fill_(1.0),
            "through_data": lambda weight: weight.data.copy_(torch.ones_like(weight)),
        }
        serializers = {
            "serialize": MultiprocessingSerializer.serialize,
            "serialize_per_reader": lambda obj: serialize_per_reader(obj, 1)[0],
        }
        for (case, write), (via, serialize) in itertools.product(
            writes.items(), serializers.items()
        ):
            with self.subTest(case=case, via=via):
                weight = torch.nn.Parameter(
                    torch.zeros(8, device="xpu"), requires_grad=False
                )
                with staged_xpu_segments(producer_owned=True):
                    before = serialize(weight)
                    with torch.no_grad():
                        write(weight)
                    after = serialize(weight)

                    self.assertEqual(len(_segments_of(os.getpid())), 2)
                    restored_before = MultiprocessingSerializer.deserialize(before)
                    restored_after = MultiprocessingSerializer.deserialize(after)
                    self.assertTrue(
                        torch.equal(restored_before, torch.zeros_like(weight))
                    )
                    self.assertTrue(torch.equal(restored_after, weight))


if __name__ == "__main__":
    unittest.main()
