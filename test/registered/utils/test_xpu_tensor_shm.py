"""XPU tensors must survive MultiprocessingSerializer without GPU tensor IPC.

PyTorch has no XPU tensor IPC, so ForkingPickler fell through to the CPU storage
path and every producer of a device tensor died with "_share_fd_: only available
on CPU" - or, between processes without a shared authkey, with an
AuthenticationError from the fd-passing fallback. RL weight sync
(Engine.update_weights_from_tensor) serializes device tensors, so it could not
run on XPU at all.
"""

import asyncio
import os
import subprocess
import sys
import time
import unittest
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.entrypoints.engine import Engine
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
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import MultiprocessingSerializer, is_xpu
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.utils.xpu_tensor_shm import (
    _rebuild_xpu_tensor_from_shm,
    staged_xpu_segments,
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
            draft_worker=SimpleNamespace(weight_update_runners=lambda: []),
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


def _on_stage(manager, request, pp_rank: int):
    with (
        get_parallel().override(pp_rank=pp_rank, pp_size=2, tp_rank=0, tp_size=1),
        patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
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


def _in_tokenizer(handler, request, enable_lora: bool = True):
    """Run one tokenizer handler for an engine with two pipeline stages."""
    with (
        get_context().override_server_args(enable_lora=enable_lora, dp_size=1),
        get_parallel().override(pp_size=2, tp_size=1),
    ):
        return asyncio.run(handler(request))


def _segments_of(pid: int) -> list:
    prefix = f"{_SEGMENT_PREFIX}{pid}_"
    return sorted(n for n in os.listdir(_SHM_DIR) if n.startswith(prefix))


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
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, "Refusing to map"):
                    _rebuild_xpu_tensor_from_shm(
                        torch.Tensor, (8,), torch.uint8, False, name, 8, True
                    )
        self.assertTrue(os.path.exists(os.path.join(_SHM_DIR, victim.name)))

    def test_scoped_payload_serves_every_reader_from_one_segment(self):
        """Every TP rank's payload points at one segment, read in any order.

        Serializing once per TP rank must not stage one copy per rank, and no
        reader may unlink what another rank has yet to map.
        """
        weight = torch.arange(32, device="xpu", dtype=torch.bfloat16)
        with staged_xpu_segments(producer_owned=True):
            payloads = [MultiprocessingSerializer.serialize([("w", weight)])] * 2
            payloads.append(MultiprocessingSerializer.serialize([("w", weight)]))
            self.assertEqual(len(_segments_of(os.getpid())), 1)

            for payload in payloads + payloads:
                ((_, out),) = MultiprocessingSerializer.deserialize(payload)
                self.assertTrue(torch.equal(out, weight))

        self.assertEqual(_segments_of(os.getpid()), [])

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

    def test_a_stage_without_the_selected_runner_releases_without_reading(self):
        """A stage hosting none of the selected runners must not open its per-rank
        handle, so it never reads it and has to release it -- without touching the
        other stage's, which that stage still has to load.
        """
        weight = torch.arange(64, device="xpu", dtype=torch.float32)
        inners = [MultiprocessingSerializer.serialize(weight) for _ in range(2)]
        outer = MultiprocessingSerializer.serialize(
            [("w", LocalSerializedTensor(values=inners))]
        )
        loaded = []

        def load(named_tensors, load_format):
            loaded.extend(t.clone() for _, t in named_tensors)
            return True, "Success"

        runner = SimpleNamespace(
            weight_updater=SimpleNamespace(update_weights_from_tensor=load)
        )
        session = _WeightUpdateSession(selector="all")
        stages = (
            _weight_updater(session=session),
            _weight_updater([("target", runner)], session),
        )
        for pp_rank, manager in enumerate(stages):
            request = _weight_request([outer, outer])
            self.assertTrue(_on_stage(manager, request, pp_rank).success)
            self.assertEqual(len(_segments_of(os.getpid())), 1 - pp_rank)
        self.assertTrue(torch.equal(loaded[0], weight))

    def test_a_request_turned_down_before_dispatch_releases_every_payload(self):
        """With --pp-size 2 a request the tokenizer turns down before dispatching
        it reaches no reader at all -- a LoRA load with LoRA disabled, with an
        unload of that name pending, or short of a payload per rank, or a weight
        update short of one -- so its payloads stayed in /dev/shm for good,
        nested per-rank ones included.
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
        """A LoRA load's TP0 replies without a TP barrier first, so with one
        stage and --tp-size 2, TP1 may read its payload after the call returned.
        Unlinking on return left it a missing segment and killed its scheduler.
        """
        adapter = {"lora_A": torch.arange(64, device="xpu", dtype=torch.float32)}
        sent = []

        async def load(request, _):
            sent.append(request.serialized_named_tensors)
            # TP0 loads its own payload, then replies for the engine.
            with get_parallel().override(pp_rank=0, pp_size=1, tp_rank=0, tp_size=2):
                TpModelWorker.deserialize_own_rank(None, sent[0])
            return SimpleNamespace(success=True)

        engine = Engine.__new__(Engine)
        engine.loop = asyncio.new_event_loop()
        self.addCleanup(engine.loop.close)
        engine.tokenizer_manager = SimpleNamespace(load_lora_adapter_from_tensors=load)
        with get_parallel().override(pp_size=1, tp_size=2):
            self.assertTrue(
                engine.load_lora_adapter_from_tensors("adapter", adapter, {}).success
            )

        self.assertEqual(len(_segments_of(os.getpid())), 1)
        with get_parallel().override(pp_rank=0, pp_size=1, tp_rank=1, tp_size=2):
            restored = TpModelWorker.deserialize_own_rank(None, sent[0])
        self.assertTrue(torch.equal(restored["lora_A"], adapter["lora_A"]))

    def test_scope_takes_an_inference_tensor(self):
        """Weights built under torch.inference_mode() keep no version counter, so
        keying a --pp-size 1 scope on it raised where --pp-size 2 worked. Such a
        tensor is staged per serialization, and the scope still reclaims it.
        """
        with torch.inference_mode():
            weight = torch.arange(8, device="xpu", dtype=torch.float32) * 0.5
        with staged_xpu_segments(producer_owned=True):
            payloads = [
                MultiprocessingSerializer.serialize([("w", weight)]) for _ in range(2)
            ]
            self.assertEqual(len(_segments_of(os.getpid())), 2)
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
        """Dedup keys on the storage address, which an in-place write keeps.

        Serving the earlier segment would hand the scheduler stale weights.
        """
        weight = torch.zeros(8, device="xpu")
        with staged_xpu_segments(producer_owned=True):
            before = MultiprocessingSerializer.serialize(weight)
            weight.fill_(1.0)
            after = MultiprocessingSerializer.serialize(weight)

            self.assertEqual(len(_segments_of(os.getpid())), 2)
            restored_before = MultiprocessingSerializer.deserialize(before)
            restored_after = MultiprocessingSerializer.deserialize(after)
            self.assertTrue(torch.equal(restored_before, torch.zeros_like(weight)))
            self.assertTrue(torch.equal(restored_after, weight))


if __name__ == "__main__":
    unittest.main()
