"""
CPU-only unit tests for the weight cache's vmm_fd transport.

The CUDA driver calls (cuMemCreate, fd export/import, cuMemMap) need a GPU and
are left to the GPU tests. Everything around them runs here, with host memory
standing in for the VMM allocations:

  - the packing plan: slots, alignment, allocation sizes, aliasing
  - the daemon's export path (WeightCacheDaemon._release_model ->
    VmmFdTransportBackend.prepare_export): values, ties, and freeing every
    original as its allocation is filled
  - the packing plan's sizes and the free device memory, logged before
    anything is allocated or copied, and the warning when the free memory is
    below the largest allocation
  - reading the packed storages back from the allocations
  - engine-side layout validation
  - fd passing, including that every fd is closed on success, on error and on
    a malformed message, and that received fds are close-on-exec
  - a reader that breaks off a fetch part-way (VmmFdTransport over the
    daemon's request handler), followed by a healthy one
  - --weight-cache-transport selection, the daemon liveness check (a zombie
    counts as exited) and the non-fatal daemon-exit watcher
"""

import argparse
import array
import contextlib
import copy
import gc
import io
import os
import socket
import subprocess
import sys
import threading
import time
import types
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.weight_cache import (
    daemon_loader,
    load_diff,
    load_diff_format,
    transport,
)
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.daemon_loader import DaemonRegistry
from sglang.srt.weight_cache.protocol import (
    handshake_with_daemon,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    VmmFdTransport,
    VmmFdTransportBackend,
    check_served_transport,
    create_daemon_transport_backend,
    recv_fds,
    resolve_daemon_transport,
    send_fds,
)
from sglang.srt.weight_cache.vmm_layout import (
    SLOT_ALIGNMENT,
    plan_vmm_pack,
    validate_vmm_layout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from torch.multiprocessing.reductions import StorageWeakRef

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CPU = torch.device("cpu")
GRANULARITY = 4096


def _cpu_storage(pointer: int, nbytes: int) -> torch.UntypedStorage:
    return torch._C._construct_storage_from_data_pointer(pointer, CPU, nbytes)


def _cpu_tensor_from_pointer(
    pointer, nbytes, *, shape=None, dtype=torch.uint8, device_id
) -> torch.Tensor:
    """Host-memory stand-in for cuda_vmm_utils.tensor_from_pointer."""
    storage = _cpu_storage(pointer, nbytes)
    return torch.empty(0, dtype=dtype).set_(storage, 0, shape or (nbytes,))


class _HostReservation:
    """Host-memory stand-in for cuda_vmm_utils.VmmReservation."""

    def __init__(self, size, prop, device_id, *, alignment=0, requested_address=0):
        self.size = size
        self.buffer = torch.zeros(size, dtype=torch.uint8)
        self.base = self.buffer.data_ptr()
        self.mapped = []
        self.close_calls = 0

    def map(self, offset, size, *, retain_handle):
        self.mapped.append((offset, size))
        return f"handle@{offset}"

    def close(self, *, release_handles=True):
        self.close_calls += 1


@contextlib.contextmanager
def _host_vmm(free_bytes=1 << 40):
    """Run the vmm_fd backend's packing on host memory, with ``free_bytes`` of
    free device memory."""
    with (
        mock.patch.object(cuda_vmm_utils, "VmmReservation", _HostReservation),
        mock.patch.object(
            cuda_vmm_utils, "tensor_from_pointer", _cpu_tensor_from_pointer
        ),
        mock.patch("torch.cuda.synchronize"),
        mock.patch("torch.cuda.empty_cache") as empty_cache,
        mock.patch("torch.cuda.mem_get_info", return_value=(free_bytes, free_bytes)),
    ):
        yield empty_cache


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _memfds(contents):
    fds = []
    for index, data in enumerate(contents):
        fd = os.memfd_create(f"vmm-fd-test-{index}")
        os.write(fd, data)
        fds.append(fd)
    return fds


def _close_all(fds):
    for fd in fds:
        os.close(fd)


_HAS_PROCFS = os.path.exists("/proc/self/stat")


def _proc_state(pid) -> str:
    """The state letter of ``pid`` in /proc/<pid>/stat."""
    with open(f"/proc/{pid}/stat", "rb") as f:
        return f.read().rsplit(b")", 1)[1].split()[0].decode()


@contextlib.contextmanager
def _zombie_process():
    """Yield the PID of a child that has exited but is not reaped yet."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 10
        while _proc_state(child.pid) != "Z":
            if time.monotonic() > deadline:
                raise AssertionError(f"process {child.pid} did not become a zombie")
            time.sleep(0.01)
        yield child.pid
    finally:
        child.wait()


class _FdExportDriver:
    """Stand-in for the CUDA driver in the daemon's fd export: each export of a
    retained allocation handle opens a fresh memfd that names the handle."""

    CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    CUmemAllocationHandleType = SimpleNamespace(
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR=1
    )

    def __init__(self):
        self.exported = 0  # fds opened so far

    def cuMemExportToShareableHandle(self, handle, handle_type, flags):
        self.exported += 1
        return self.CUresult.CUDA_SUCCESS, _memfds([handle.encode()])[0]


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 4)
        self.proj = torch.nn.Linear(4, 6)
        self.head = torch.nn.Linear(4, 10, bias=False)
        self.head.weight = self.embed.weight  # tied
        # Post-processing can leave a parameter as a transposed view.
        self.proj_t = torch.nn.Parameter(torch.randn(6, 4).t(), requires_grad=False)
        self.register_buffer("scale", torch.tensor([0.5]))
        self.register_buffer("empty", torch.empty(0, 3))
        self.register_buffer(
            "cache",
            torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            persistent=False,
        )


# The daemon serves a request whose LoadSpec dict equals its own.
_CACHE_CONFIG = {"checkpoint_id": "tiny", "tp_rank": 0}


class _ConvWithBoundLoader(torch.nn.Module):
    """As GLM-5.3-Flash's qkv_conv1d: the weight's weight_loader is a method
    bound to the layer, so the weight and its layer form a reference cycle."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(6, 1, 4), requires_grad=False)
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param, loaded_weight):
        param.data.copy_(loaded_weight)


def _make_daemon(model, backend) -> WeightCacheDaemon:
    """A daemon with a loaded model, without the GPU/distributed setup."""
    daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
    daemon.load_spec = types.SimpleNamespace(
        role="target"
    )  # export reads only the role
    daemon.model = model
    daemon.gpu_id = 0
    daemon.tp_rank = 0
    daemon.transport_name = backend.name
    daemon.transport_backend = backend
    daemon.config = _CACHE_CONFIG
    daemon.preloaded_weights_bytes = 0
    return daemon


def _snapshot(daemon, constructed):
    """The daemon's load-diff snapshot of its model, as its export_snapshot
    makes it: the storages to export, by name (on the CPU here). The fake
    daemon keeps the load-diff bytes for _manifest. Nothing was loaded since
    ``constructed`` was recorded."""
    storages, daemon.load_diff = load_diff.export(
        model=daemon.model,
        constructed=constructed,
        spec=types.SimpleNamespace(role="target"),  # export reads only the role
    )
    return {name: (tensor, True) for name, tensor in storages.items()}


def _export(daemon, state):
    """The daemon's export through vmm_fd, as WeightCacheDaemon.load runs it:
    drop its model and the caches that hold its tensors, then pack. Returns
    the entries of the packed storages."""
    daemon._release_model()
    return daemon.transport_backend.prepare_export(state)


def _manifest(daemon):
    """The load-diff manifest of the daemon's snapshot, decoded."""
    return load_diff_format.decode_manifest(daemon.load_diff)


def _exported(model, backend):
    """A daemon with ``model`` and its snapshot, ready to export it through
    ``backend``: the daemon, the storages to export by id, and copies of
    them. The caller drops its own reference to ``model`` afterwards."""
    constructed = load_diff.record_construction(model)
    daemon = _make_daemon(model, backend)
    state = _snapshot(daemon, constructed)
    del constructed, model
    expected = {sid: tensor.clone() for sid, (tensor, _) in state.items()}
    return daemon, state, expected


def _storages_manifest(storages, *, version="v1", tag="tag"):
    """A manifest of ``storages`` (name -> bytes on the CPU), shared read-only."""
    return SnapshotManifest(
        version=version,
        spec_digest=tag,
        storages={
            name: StorageMeta(nbytes=t.numel(), device="cpu", sharing="shared_ro")
            for name, t in storages.items()
        },
        load_diff=b"",
        policy_digest=b"",
        attestation=b"",
        source={},
    )


def _slot_key(entry):
    return entry["alloc_index"], entry["offset"], entry["storage_nbytes"]


class TestVmmPackPlan(CustomTestCase):
    def _plan(self, state, max_alloc_bytes=1 << 20):
        return plan_vmm_pack(
            state,
            device=CPU,
            granularity=GRANULARITY,
            max_alloc_bytes=max_alloc_bytes,
        )

    def test_slots_are_aligned_and_inside_their_allocation(self):
        state = {
            f"t{i}": (torch.randn(n), True) for i, n in enumerate([3, 100, 1, 700])
        }
        plan = self._plan(state)
        self.assertEqual(len(plan.alloc_sizes), 1)
        self.assertEqual(plan.alloc_sizes[0] % GRANULARITY, 0)
        offsets = [plan.entries[f"t{i}"]["offset"] for i in range(4)]
        self.assertEqual(offsets, sorted(offsets))  # first-use order
        for slot in plan.slots:
            self.assertEqual(slot.offset % SLOT_ALIGNMENT, 0)
            self.assertLessEqual(
                slot.offset + slot.nbytes, plan.alloc_sizes[slot.alloc_index]
            )
        validate_vmm_layout(plan.entries, plan.alloc_sizes)

    def test_allocations_are_capped(self):
        state = {f"t{i}": (torch.zeros(256), True) for i in range(10)}  # 1 KiB each
        plan = self._plan(state, max_alloc_bytes=4096)
        self.assertEqual(
            [plan.entries[f"t{i}"]["alloc_index"] for i in range(10)],
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
        )
        self.assertEqual(plan.alloc_sizes, [4096, 4096, 4096])

    def test_storage_larger_than_the_cap_gets_its_own_allocation(self):
        state = {
            "small": (torch.zeros(16), True),
            "big": (torch.zeros(5000), True),  # 20000 bytes
            "after": (torch.zeros(16), True),
        }
        plan = self._plan(state, max_alloc_bytes=4096)
        self.assertEqual(
            [plan.entries[n]["alloc_index"] for n in ("small", "big", "after")],
            [0, 1, 2],
        )
        self.assertEqual(plan.alloc_sizes, [4096, 20480, 4096])

    def test_tied_and_view_tensors_share_one_slot(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        state = {
            "w": (base, True),
            "tied": (base, True),
            "w_t": (base.t(), True),
            "row": (base[1], False),
            "as_int": (base.view(torch.int32), False),
            "other": (torch.ones(3), True),
        }
        plan = self._plan(state)
        entries = plan.entries
        shared = {_slot_key(entries[n]) for n in ("w", "tied", "w_t", "row", "as_int")}
        self.assertEqual(len(shared), 1)
        self.assertNotIn(_slot_key(entries["other"]), shared)
        self.assertEqual(len(plan.slots), 2)
        self.assertEqual(entries["w_t"]["stride"], [1, 6])
        self.assertEqual(entries["row"]["storage_offset"], 6)
        self.assertEqual(entries["as_int"]["dtype"], "int32")
        self.assertEqual(entries["w"]["storage_nbytes"], 96)

    def test_overlapping_storages_merge_into_one_slot(self):
        backing = torch.arange(64, dtype=torch.uint8)
        a = torch.empty(0, dtype=torch.uint8).set_(
            _cpu_storage(backing.data_ptr(), 48), 0, (48,)
        )
        b = torch.empty(0, dtype=torch.int16).set_(
            _cpu_storage(backing.data_ptr() + 16, 48), 0, (24,)
        )
        plan = self._plan({"a": (a, True), "b": (b, True)})
        self.assertEqual(len(plan.slots), 1)
        self.assertEqual(plan.slots[0].nbytes, 64)
        self.assertEqual(_slot_key(plan.entries["a"]), _slot_key(plan.entries["b"]))
        self.assertEqual(plan.entries["b"]["storage_offset"], 8)  # 16 bytes / int16

    def test_overlap_that_breaks_element_alignment_is_rejected(self):
        backing = torch.zeros(64, dtype=torch.uint8)
        a = torch.empty(0, dtype=torch.uint8).set_(
            _cpu_storage(backing.data_ptr(), 48), 0, (48,)
        )
        b = torch.empty(0, dtype=torch.int16).set_(
            _cpu_storage(backing.data_ptr() + 1, 48), 0, (24,)
        )
        with self.assertRaisesRegex(ValueError, "element size"):
            self._plan({"a": (a, True), "b": (b, True)})

    def test_tensor_on_another_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected cpu"):
            self._plan({"m": (torch.empty(2, device="meta"), True)})

    def test_empty_tensor_gets_a_zero_byte_slot(self):
        plan = self._plan({"e": (torch.empty(0, 3), False), "x": (torch.ones(2), True)})
        self.assertEqual(plan.entries["e"]["storage_nbytes"], 0)
        self.assertEqual(plan.entries["e"]["shape"], [0, 3])
        validate_vmm_layout(plan.entries, plan.alloc_sizes)


class TestVmmExportAndImport(CustomTestCase):
    """Daemon export through the real backend and daemon code, then the
    packed storages read back from the allocations."""

    def test_round_trip(self):
        torch.manual_seed(0)
        model = _TinyModel()
        model_ref = weakref.ref(model)
        # Model/loader callbacks can create cycles that refcounting cannot free.
        model.python_cycle = [model]
        # One slot per allocation, so packing runs over several allocations.
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        daemon, state, expected = _exported(model, backend)
        del model
        names = list(state)
        originals = {
            name: StorageWeakRef(tensor.untyped_storage())
            for name, (tensor, _) in state.items()
        }

        freed_at_each_empty_cache = []
        with _host_vmm() as empty_cache:
            empty_cache.side_effect = lambda: freed_at_each_empty_cache.append(
                {name for name, ref in originals.items() if ref.expired()}
            )
            entries = _export(daemon, state)
        self.assertIsNone(model_ref())
        self.assertIsNone(daemon.model)
        reservation = backend._reservation

        self.assertEqual(list(entries), names)
        self.assertGreater(len(backend._alloc_sizes), 3)
        self.assertEqual(
            reservation.mapped, list(zip(backend._alloc_offsets, backend._alloc_sizes))
        )
        self.assertEqual(backend.exported_bytes, reservation.size)

        # The cache is emptied once before packing, when the plan still holds
        # every original, and then after each allocation. Every original is
        # freed once its allocation is filled, not at the end.
        before_packing, *freed_at_each_allocation = freed_at_each_empty_cache
        self.assertEqual(before_packing, set())
        self.assertEqual(len(freed_at_each_allocation), len(backend._alloc_sizes))
        for alloc_index, freed in enumerate(freed_at_each_allocation):
            packed_so_far = {
                name
                for name in originals
                if entries[name]["alloc_index"] <= alloc_index
            }
            self.assertEqual(freed, packed_so_far)

        # The packed storages hold the originals' bytes, one storage each.
        with mock.patch.object(
            cuda_vmm_utils, "tensor_from_pointer", _cpu_tensor_from_pointer
        ):
            imported = {name: backend.import_tensor(entries[name]) for name in names}
        for name in names:
            torch.testing.assert_close(imported[name], expected[name], rtol=0, atol=0)
        storage_ptr = {imported[name].untyped_storage().data_ptr() for name in names}
        self.assertEqual(len(storage_ptr), len(names))
        # The tied weights are one tensor of the snapshot.
        registered = {r.module: r.entries for r in _manifest(daemon).registered}
        embed = {e.name: e.tid for e in registered["embed"]}
        head = {e.name: e.tid for e in registered["head"]}
        self.assertEqual(embed["weight"], head["weight"])

        backend.close()
        self.assertEqual(reservation.close_calls, 1)

    def test_cached_buffer_owner_is_released_before_packing(self):
        from sglang.srt.layers.rotary_embedding import factory

        model = _TinyModel()
        cached_layer = torch.nn.Module()
        cached_layer.register_buffer("view", model.cache[1], persistent=False)
        owner_ref = weakref.ref(cached_layer)
        original = StorageWeakRef(model.cache.untyped_storage())
        cache = {"example": cached_layer}
        daemon, state, _ = _exported(
            model,
            VmmFdTransportBackend(device=CPU, granularity=GRANULARITY),
        )
        del model, cached_layer
        with mock.patch.object(factory, "_ROPE_DICT", cache), _host_vmm():
            _export(daemon, state)
        self.assertFalse(cache)
        self.assertIsNone(owner_ref())
        self.assertTrue(original.expired())
        self.assertIsNone(daemon.model)
        daemon.transport_backend.close()

    def test_transformers_moe_layer_registry_is_released_before_packing(self):
        from sglang.srt.models import transformers as transformers_backend

        model = _TinyModel()
        tensors = dict(model.named_parameters(remove_duplicate=False))
        tensors.update(model.named_buffers(remove_duplicate=False))
        originals = {
            name: StorageWeakRef(tensor.untyped_storage())
            for name, tensor in tensors.items()
            if tensor.untyped_storage().nbytes()
        }
        del tensors
        # The Transformers backend registers each MoE layer, which holds the
        # experts' weights, in a module-level dict.
        moe_layer = torch.nn.Module()
        moe_layer.experts = model.proj
        registry = {"model.layers.0.mlp": moe_layer}
        daemon, state, _ = _exported(
            model,
            VmmFdTransportBackend(device=CPU, granularity=GRANULARITY),
        )
        del model, moe_layer
        with (
            mock.patch.object(
                transformers_backend, "_TRANSFORMERS_MOE_LAYERS", registry
            ),
            _host_vmm(),
        ):
            _export(daemon, state)
        self.assertEqual(
            [name for name, ref in originals.items() if not ref.expired()], []
        )
        self.assertEqual(registry, {})
        daemon.transport_backend.close()

    def test_a_cached_rotary_module_the_model_does_not_use_is_freed(self):
        # Its buffer is not exported, so packing never sees it and cannot
        # report it; clearing the cache frees it.
        from sglang.srt.layers.rotary_embedding import factory

        unused = torch.nn.Module()
        unused.register_buffer("cos_sin_cache", torch.randn(256), persistent=False)
        original = StorageWeakRef(unused.cos_sin_cache.untyped_storage())
        cache = {"unused": unused}
        backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        self.addCleanup(backend.close)
        daemon, state, _ = _exported(_TinyModel(), backend)
        del unused
        with mock.patch.object(factory, "_ROPE_DICT", cache), _host_vmm():
            _export(daemon, state)
        self.assertTrue(original.expired())

    def test_a_viewed_parameter_in_a_reference_cycle_is_released_before_packing(
        self,
    ):
        # As in GLM-5.3-Flash's linear attention: a plain attribute holds a
        # view of a conv weight whose weight_loader is bound to its layer, and
        # the model is only freed by the cycle collector (its root keeps a
        # lambda over itself). The collection that frees the view cannot free
        # the weight: the view holds it from C++ until then.
        model = _TinyModel()
        model.conv = _ConvWithBoundLoader()
        model.attn = torch.nn.Module()
        model.attn.conv_weights = model.conv.weight.squeeze(1)
        model.self_ref = [model]
        original = StorageWeakRef(model.conv.weight.untyped_storage())
        backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        self.addCleanup(backend.close)
        daemon, state, _ = _exported(model, backend)
        del model
        # Only the daemon's own collections run, as in an idle daemon; an
        # automatic one triggered by the test's allocations would hide this.
        gc.disable()
        self.addCleanup(gc.enable)
        with _host_vmm():
            _export(daemon, state)
        self.assertTrue(original.expired())

    def test_reference_cycles_that_take_several_passes_are_freed(self):
        # A chain of two such cycles: the first weight's view lives in the
        # model, the second weight's view in the first weight's layer. Each
        # pass of the collector frees one link, so two passes are not enough.
        model = _TinyModel()
        model.first = _ConvWithBoundLoader()
        model.second = _ConvWithBoundLoader()
        model.attn = torch.nn.Module()
        model.attn.conv_weights = model.first.weight.squeeze(1)
        model.first.next_conv_weights = model.second.weight.squeeze(1)
        model.self_ref = [model]
        originals = [
            StorageWeakRef(model.first.weight.untyped_storage()),
            StorageWeakRef(model.second.weight.untyped_storage()),
        ]
        backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        self.addCleanup(backend.close)
        daemon, state, _ = _exported(model, backend)
        del model
        # Only the daemon's own collections run, as in an idle daemon.
        gc.disable()
        self.addCleanup(gc.enable)
        with _host_vmm():
            _export(daemon, state)
        self.assertEqual([ref.expired() for ref in originals], [True, True])

    def test_hitting_the_collection_limit_is_reported(self):
        from sglang.srt.weight_cache import daemon as daemon_module

        # A chain of four such cycles needs five passes; allow two.
        model = _TinyModel()
        convs = [_ConvWithBoundLoader() for _ in range(4)]
        model.attn = torch.nn.Module()
        model.attn.conv_weights = convs[0].weight.squeeze(1)
        for this, after in zip(convs, convs[1:]):
            this.next_conv_weights = after.weight.squeeze(1)
        model.convs = torch.nn.ModuleList(convs)
        model.self_ref = [model]
        del convs, this, after
        backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        self.addCleanup(backend.close)
        daemon, state, _ = _exported(model, backend)
        del model
        gc.disable()
        self.addCleanup(gc.enable)
        with (
            mock.patch.object(daemon_module, "_MAX_GC_PASSES", 2),
            _host_vmm(),
            self.assertLogs("sglang.srt.weight_cache", "WARNING") as logs,
        ):
            _export(daemon, state)
        (limit,) = logs.output
        self.assertIn("2 garbage collections still found", limit)

    def test_what_the_model_holds_is_exported_whatever_state_dict_gives(self):
        model = torch.nn.Linear(2, 3, bias=False)
        live_weight = model.weight.detach().clone()

        def double_weight(module, state_dict, prefix, local_metadata):
            state_dict[prefix + "weight"] = state_dict[prefix + "weight"] * 2

        model._register_state_dict_hook(double_weight)
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=1 << 20
        )
        daemon, state, _ = _exported(model, backend)
        with _host_vmm():
            entries = _export(daemon, state)
        view = _manifest(daemon).tensors[0]
        entry = entries[str(view.sid)]
        pointer = (
            backend._reservation.base
            + backend._alloc_offsets[entry["alloc_index"]]
            + entry["offset"]
        )
        storage = _cpu_storage(pointer, entry["storage_nbytes"])
        exported = load_diff_format.make_view(
            storage, view.offset, view.dtype, view.shape, view.stride
        )
        # Inference reads the parameter, not what a state_dict hook makes of it.
        torch.testing.assert_close(exported, live_weight, rtol=0, atol=0)
        torch.testing.assert_close(model.weight.detach(), live_weight, rtol=0, atol=0)


class TestPackPlanLog(CustomTestCase):
    """prepare_export logs the sizes of its packing plan and the free device
    memory before it allocates or copies anything, and warns, without
    stopping, when the free memory is below the largest allocation."""

    # 20000 bytes in "big": with a 4 KiB cap it gets an allocation of its own,
    # of 20480 bytes.
    LARGEST_ALLOCATION = 20480

    @staticmethod
    def _state_with_a_large_storage():
        return {
            "small": (torch.arange(16, dtype=torch.float32), True),
            "big": (torch.arange(5000, dtype=torch.float32), True),
            "after": (torch.ones(16), True),
        }

    def _pack(self, state, max_alloc_bytes, free_bytes=1 << 40):
        """Pack ``state`` on host memory; returns the backend, the plan line
        and the warnings."""
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=max_alloc_bytes
        )
        with (
            _host_vmm(free_bytes),
            self.assertLogs(transport.logger, "INFO") as logs,
        ):
            backend.prepare_export(state)
        self.addCleanup(backend.close)
        (line,) = [msg for msg in logs.output if "pack plan" in msg]
        warnings = [msg for msg in logs.output if msg.startswith("WARNING:")]
        return backend, line, warnings

    def test_a_storage_larger_than_the_cap_sets_the_largest_allocation(self):
        cap = GRANULARITY
        backend, line, _ = self._pack(self._state_with_a_large_storage(), cap)
        largest = max(backend._alloc_sizes)
        self.assertEqual(largest, self.LARGEST_ALLOCATION)
        self.assertGreater(largest, cap)
        self.assertIn(
            f"3 slot(s) in 3 allocation(s), cap {cap} bytes, largest slot 20000 "
            f"bytes (big), largest allocation {largest} bytes, "
            f"{sum(backend._alloc_sizes)} bytes in total",
            line,
        )

    def test_storages_smaller_than_the_cap_keep_every_allocation_within_it(self):
        # The cap is a multiple of the granularity, as 1 GiB is on CUDA.
        cap = GRANULARITY
        backend, line, _ = self._pack(
            {f"t{i}": (torch.zeros(256), True) for i in range(10)},  # 1 KiB each
            cap,
        )
        largest = max(backend._alloc_sizes)
        self.assertLessEqual(largest, cap)
        self.assertIn(
            f"largest slot 1024 bytes (t0), largest allocation {largest} bytes", line
        )

    def test_the_plan_line_reports_the_free_memory(self):
        _, line, warnings = self._pack(
            self._state_with_a_large_storage(), GRANULARITY, free_bytes=123456789
        )
        self.assertTrue(line.endswith(", 123456789 bytes free"), line)
        self.assertEqual(warnings, [])

    def test_short_free_memory_warns_and_packing_goes_on(self):
        free = self.LARGEST_ALLOCATION - 1
        short, _, warnings = self._pack(
            self._state_with_a_large_storage(), GRANULARITY, free_bytes=free
        )
        (warning,) = warnings
        self.assertIn(
            f"{free} bytes of device memory are free, less than the largest "
            f"allocation ({self.LARGEST_ALLOCATION} bytes)",
            warning,
        )
        # Packed the same as with enough free memory.
        enough, _, _ = self._pack(self._state_with_a_large_storage(), GRANULARITY)
        self.assertEqual(short._alloc_sizes, enough._alloc_sizes)
        self.assertEqual(short.exported_bytes, enough.exported_bytes)
        self.assertTrue(
            torch.equal(short._reservation.buffer, enough._reservation.buffer)
        )

    def test_free_memory_that_fits_the_largest_allocation_does_not_warn(self):
        _, _, warnings = self._pack(
            self._state_with_a_large_storage(),
            GRANULARITY,
            free_bytes=self.LARGEST_ALLOCATION,
        )
        self.assertEqual(warnings, [])

    def test_the_plan_is_logged_before_anything_is_allocated_or_copied(self):
        events = []

        class RecordingReservation(_HostReservation):
            def __init__(self, *args, **kwargs):
                events.append("reserve")
                super().__init__(*args, **kwargs)

            def map(self, offset, size, *, retain_handle):
                events.append("map")
                return super().map(offset, size, retain_handle=retain_handle)

        pack_slot = transport.pack_slot

        def recording_pack_slot(slot, dst):
            events.append("copy")
            pack_slot(slot, dst)

        def recording_info(msg, *args):
            events.append(msg % args)

        def recording_mem_get_info(device):
            events.append("mem_get_info")
            return 1 << 40, 1 << 40

        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        self.addCleanup(backend.close)
        with (
            _host_vmm() as empty_cache,
            mock.patch.object(cuda_vmm_utils, "VmmReservation", RecordingReservation),
            mock.patch.object(transport, "pack_slot", recording_pack_slot),
            mock.patch.object(transport.logger, "info", side_effect=recording_info),
            mock.patch("torch.cuda.mem_get_info", side_effect=recording_mem_get_info),
        ):
            empty_cache.side_effect = lambda: events.append("empty_cache")
            backend.prepare_export({f"t{i}": (torch.randn(8), True) for i in range(3)})
        self.assertEqual(events[:2], ["empty_cache", "mem_get_info"])
        self.assertIn("pack plan", events[2])
        self.assertLessEqual({"reserve", "map", "copy"}, set(events[3:]))


class TestValidateVmmLayout(CustomTestCase):
    def setUp(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        plan = plan_vmm_pack(
            {"w": (base, True), "w_t": (base.t(), True), "b": (torch.ones(3), False)},
            device=CPU,
            granularity=GRANULARITY,
            max_alloc_bytes=1 << 20,
        )
        self.entries, self.sizes = plan.entries, plan.alloc_sizes

    def _assert_rejected(self, mutate, sizes=None):
        entries = copy.deepcopy(self.entries)
        mutate(entries)
        with self.assertRaises(ValueError):
            validate_vmm_layout(entries, self.sizes if sizes is None else sizes)

    def test_accepts_the_plan(self):
        validate_vmm_layout(self.entries, self.sizes)

    def test_rejects_bad_allocation_sizes(self):
        for sizes in ([0], [-4096], [True], "4096", None, [4096.0]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                validate_vmm_layout(self.entries, sizes)

    def test_rejects_entries_outside_their_allocation(self):
        def set_field(field, value):
            return lambda entries: entries["w"].__setitem__(field, value)

        for mutate in (
            set_field("alloc_index", 1),
            set_field("alloc_index", -1),
            set_field("offset", self.sizes[0]),
            set_field("offset", 8),  # not slot-aligned
            set_field("storage_nbytes", self.sizes[0] + 1),
            set_field("storage_offset", -1),
            set_field("offset", True),
        ):
            self._assert_rejected(mutate)

    def test_rejects_a_view_larger_than_its_storage(self):
        self._assert_rejected(lambda e: e["w"].__setitem__("shape", [5, 6]))
        self._assert_rejected(lambda e: e["w_t"].__setitem__("storage_offset", 1))

    def test_rejects_malformed_views(self):
        for field, value in (
            ("dtype", "not_a_dtype"),
            ("dtype", "Tensor"),
            ("shape", [4]),
            ("stride", [6, -1]),
            ("shape", "4,6"),
            ("is_param", 1),
        ):
            with self.subTest(field=field, value=value):
                self._assert_rejected(
                    lambda e, f=field, v=value: e["w"].__setitem__(f, v)
                )
        self._assert_rejected(lambda e: e["w"].pop("stride"))

    def test_rejects_overlapping_slots(self):
        self._assert_rejected(
            lambda e: e["b"].__setitem__("offset", self.entries["w"]["offset"])
        )


class TestFdPassing(CustomTestCase):
    def test_fds_arrive_in_order(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"zero", b"one", b"two"])
        try:
            send_fds(a, fds)
            received = recv_fds(b, 3)
            self.assertEqual(
                [os.pread(fd, 8, 0) for fd in received], [b"zero", b"one", b"two"]
            )
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_out_of_order_fd_closes_what_was_received(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x", b"y"])
        try:
            transport._send_fd(a, fds[0], 0)
            transport._send_fd(a, fds[1], 5)
            with self.assertRaisesRegex(RuntimeError, "expected #1"):
                recv_fds(b, 2)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_peer_hangup_closes_what_was_received(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            transport._send_fd(a, fds[0], 0)
            a.close()
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                recv_fds(b, 3)
        finally:
            _close_all(fds)
            b.close()
        self.assertEqual(_open_fd_count(), before)

    @staticmethod
    def _send_raw(sock, payload, fds):
        rights = array.array("i", fds).tobytes()
        sock.sendmsg([payload], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)])

    def test_short_header_with_an_fd_closes_the_fd(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            self._send_raw(a, b"\0", fds)  # one byte of the header, then hang up
            a.close()
            with self.assertRaisesRegex(RuntimeError, "truncated fd header: 1 <"):
                recv_fds(b, 1)
        finally:
            _close_all(fds)
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_header_split_across_reads_still_arrives(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        header = transport._FD_INDEX_STRUCT.pack(0)
        try:
            self._send_raw(a, header[:1], fds)
            a.sendall(header[1:])
            received = recv_fds(b, 1)
            self.assertEqual(os.pread(received[0], 8, 0), b"x")
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_extra_fds_in_one_message_are_refused_and_closed(self):
        before = _open_fd_count()
        a, b = socket.socketpair()
        fds = _memfds([b"x", b"y"])
        try:
            self._send_raw(a, transport._FD_INDEX_STRUCT.pack(0), fds)
            with self.assertRaisesRegex(RuntimeError, "truncated|expected one fd"):
                recv_fds(b, 1)
        finally:
            _close_all(fds)
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_received_fds_are_close_on_exec(self):
        a, b = socket.socketpair()
        fds = _memfds([b"x"])
        try:
            send_fds(a, fds)
            received = recv_fds(b, 1)
            self.assertFalse(os.get_inheritable(received[0]))
            _close_all(received)
        finally:
            _close_all(fds)
            a.close()
            b.close()

    def test_daemon_closes_exported_fds_when_sending_fails(self):
        before = _open_fd_count()
        backend = VmmFdTransportBackend()
        backend._alloc_sizes = [GRANULARITY, GRANULARITY]
        owner = VmmFdTransport(backend=backend)
        a, b = socket.socketpair()
        b.close()
        exported = _memfds([b"a", b"b"])
        with mock.patch.object(backend, "_export_fds", return_value=exported):
            with self.assertRaises(OSError):
                owner.send_payload(a)
        a.close()
        self.assertEqual(_open_fd_count(), before)

    def _send_layout(self, entries, sizes, fd_contents):
        """The owner's payload for one reader; returns (owner socket, reader socket)."""
        backend = VmmFdTransportBackend()
        backend._alloc_sizes = sizes
        owner = VmmFdTransport(backend=backend)
        owner._entries = entries
        a, b = socket.socketpair()
        with mock.patch.object(
            backend, "_export_fds", return_value=_memfds(fd_contents)
        ):
            owner.send_payload(a)
        return a, b

    def test_engine_rejects_a_bad_layout_before_reading_any_fd(self):
        before = _open_fd_count()
        bad = {
            "x": {
                "alloc_index": 3,
                "offset": 0,
                "storage_nbytes": 4,
                "storage_offset": 0,
                "shape": [1],
                "stride": [1],
                "dtype": "float32",
                "is_param": True,
            }
        }
        a, b = self._send_layout(bad, [GRANULARITY], [b"a"])
        try:
            with mock.patch.object(VmmFdTransportBackend, "_map_imported") as mapped:
                with self.assertRaisesRegex(ValueError, "does not fit"):
                    VmmFdTransport(request=lambda: b).fetch(
                        manifest=_storages_manifest({}), device=CPU
                    )
            mapped.assert_not_called()
        finally:
            a.close()
            b.close()  # drops the fd still queued on the socket
        self.assertEqual(_open_fd_count(), before)

    def test_engine_closes_received_fds_when_mapping_fails(self):
        before = _open_fd_count()
        a, b = self._send_layout({}, [GRANULARITY, GRANULARITY], [b"a", b"b"])
        try:
            with mock.patch.object(
                VmmFdTransportBackend,
                "_map_imported",
                side_effect=RuntimeError("map failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "map failed"):
                    VmmFdTransport(request=lambda: b).fetch(
                        manifest=_storages_manifest({}), device=CPU
                    )
        finally:
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)

    def test_close_is_idempotent(self):
        backend = VmmFdTransportBackend()
        reservation = mock.Mock()
        backend._reservation = reservation
        backend._storages[(0, 0, 0)] = object()
        backend.close()
        backend.close()
        reservation.close.assert_called_once_with()
        self.assertEqual(backend._storages, {})


class TestAttachAfterAFailedAttach(CustomTestCase):
    """A reader that breaks off a fetch part-way leaves the daemon able to
    serve the next one: every fd exported or received for the broken request
    is closed, the daemon keeps its allocation handles, and the next reader
    gets fresh fds for them and reads every storage.

    The daemon handles each connection with its request handler, as serve()
    does, and serves a version its registry shows; memfds and host memory
    stand in for the driver's fd export and the reader's mapping, so the
    handles here are placeholders (the GPU tests map real allocations). Both
    sides run in this process, so the fd count covers both."""

    TAG, GROUP, VERSION = "tag", "group", "v1"
    # Where the reader gives up, in the order of the exchange.
    BREAK_OFF_POINTS = (
        "after_request",  # before the daemon answers: its send fails
        "after_status",  # whatever the daemon sent next is left on the socket
        "midway_through_fds",  # the daemon's send fails after half of them
        "mapping_fails",  # after every fd arrived
        "after_mapping",  # without reading any storage
    )
    # The daemon's send fails at these points; at the others it may finish.
    DAEMON_SEND_FAILS = ("after_request", "midway_through_fds")

    def setUp(self):
        torch.manual_seed(0)
        # One slot per allocation, so that a fetch passes several fds.
        self.backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        self.daemon, state, self.expected = _exported(_TinyModel(), self.backend)
        with _host_vmm():
            entries = _export(self.daemon, state)
        # What VmmFdTransport.publish keeps after packing the GPU storages
        # (host memory stands in for them here, so publish would send it as
        # bytes).
        owner = VmmFdTransport(backend=self.backend)
        owner._entries, owner._host = entries, {}
        self.addCleanup(self.backend.close)
        self.manifest = _storages_manifest(
            self.expected, version=self.VERSION, tag=self.TAG
        )
        self.daemon.registry = DaemonRegistry()
        self.daemon.registry.stage(self.TAG, self.manifest, owner)
        self.daemon.registry.show(self.GROUP, self.VERSION)
        self.driver = _FdExportDriver()
        for patcher in (
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=self.driver
            ),
            mock.patch.object(
                cuda_vmm_utils, "tensor_from_pointer", _cpu_tensor_from_pointer
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        # Per mapping, the handle that each received fd was exported from.
        self.mapped = []

    def _serve(self, conn, errors):
        """Handle one connection in a thread, as WeightCacheDaemon.serve() does."""

        def handle():
            try:
                self.daemon._handle_connection(conn)
            except Exception as e:  # serve() logs it and goes on
                errors.append(e)
            finally:
                conn.close()

        thread = threading.Thread(target=handle)
        thread.start()
        return thread

    def _fake_map(self):
        """Stand-in for import + cuMemMap: note the handles the fds name, then
        map the daemon's host memory."""
        test = self

        def map_imported(backend, fds, sizes):
            test.mapped.append([os.pread(fd, 64, 0).decode() for fd in fds])
            backend._reservation = SimpleNamespace(
                base=test.backend._reservation.base, close=lambda: None
            )
            backend._device = CPU
            backend._alloc_sizes = list(sizes)
            backend._alloc_offsets = transport._prefix_offsets(sizes)

        return map_imported

    def _attach(self, break_off=None):
        """One fetch on a fresh connection, which the reader gives up at
        ``break_off``. Returns copies of every storage the reader fetched
        (None if it gave up) and the errors the daemon raised."""
        daemon_sock, reader_sock = socket.socketpair()
        for sock in (daemon_sock, reader_sock):
            sock.settimeout(10)
        half = len(self.backend._handles) // 2
        reader_gone = threading.Event()
        send_fd = transport._send_fd

        def send_fd_after_half_waits_for_the_reader(sock, fd, index):
            if break_off == "midway_through_fds" and index == half:
                # Not an OSError, so that the test cannot mistake it for the
                # failed send it expects.
                if not reader_gone.wait(10):
                    raise AssertionError("the reader did not close its socket")
            send_fd(sock, fd, index)

        errors = []
        reader = VmmFdTransport(request=lambda: reader_sock)
        with mock.patch.object(
            transport, "_send_fd", send_fd_after_half_waits_for_the_reader
        ):
            thread = self._serve(daemon_sock, errors)
            try:
                handshake_with_daemon(reader_sock)
                send_msg(
                    reader_sock,
                    {"type": "fetch", "tag": self.TAG, "version": self.VERSION},
                )
                if break_off == "after_request":
                    reader_sock.close()
                    return None, errors
                self.assertEqual(recv_msg(reader_sock)["status"], "ok")
                if break_off == "after_status":
                    reader_sock.close()
                    return None, errors
                if break_off == "midway_through_fds":
                    recv_msg(reader_sock)  # the layout
                    _close_all(recv_fds(reader_sock, half))
                    reader_sock.close()
                    return None, errors
                if break_off == "mapping_fails":
                    with (
                        mock.patch.object(
                            VmmFdTransportBackend,
                            "_map_imported",
                            side_effect=RuntimeError("map failed"),
                        ),
                        self.assertRaisesRegex(RuntimeError, "map failed"),
                    ):
                        reader.fetch(manifest=self.manifest, device=CPU)
                    return None, errors
                with mock.patch.object(
                    VmmFdTransportBackend, "_map_imported", self._fake_map()
                ):
                    fetched = reader.fetch(manifest=self.manifest, device=CPU)
                if break_off == "after_mapping":
                    return None, errors
                # Copy the values out while the mapping is still valid.
                return {name: t.clone() for name, t in fetched.items()}, errors
            finally:
                reader.close()
                reader_sock.close()
                reader_gone.set()
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())

    def test_a_failed_attachment_is_followed_by_a_healthy_one(self):
        handles = list(self.backend._handles)
        self.assertGreater(len(handles), 1)
        before = _open_fd_count()
        for break_off in self.BREAK_OFF_POINTS:
            with self.subTest(break_off=break_off):
                exported = self.driver.exported
                _, errors = self._attach(break_off)
                if break_off in self.DAEMON_SEND_FAILS:
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], OSError)  # e.g. EPIPE
                if break_off != "after_request":
                    # The broken request got fresh fds, all of them closed.
                    self.assertEqual(self.driver.exported - exported, len(handles))
                self.assertEqual(_open_fd_count(), before)

                self.mapped.clear()
                imported, errors = self._attach()
                self.assertEqual(errors, [])
                self.assertEqual(_open_fd_count(), before)
                # Fresh fds for the same retained handles, in order.
                self.assertEqual(self.backend._handles, handles)
                self.assertEqual(self.mapped, [handles])
                self.assertEqual(set(imported), set(self.expected))
                for name, tensor in self.expected.items():
                    torch.testing.assert_close(imported[name], tensor, rtol=0, atol=0)


class TestTransportSelection(CustomTestCase):
    def test_daemon_resolution(self):
        self.assertEqual(resolve_daemon_transport("auto"), VMM_FD_BACKEND)
        self.assertEqual(resolve_daemon_transport(None), VMM_FD_BACKEND)
        with mock.patch("sglang.srt.weight_cache.transport.is_npu", return_value=True):
            self.assertEqual(resolve_daemon_transport("auto"), TORCH_IPC_BACKEND)
        self.assertEqual(resolve_daemon_transport("torch_ipc"), TORCH_IPC_BACKEND)
        self.assertEqual(resolve_daemon_transport("vmm_fd"), VMM_FD_BACKEND)
        with self.assertRaises(ValueError):
            resolve_daemon_transport("nccl")

    def test_daemon_backend_creation(self):
        # torch_ipc needs no export backend: TorchIpcTransport serializes handles.
        self.assertEqual(
            create_daemon_transport_backend(TORCH_IPC_BACKEND, 0),
            (TORCH_IPC_BACKEND, None),
        )
        with self.assertRaises(ValueError):
            create_daemon_transport_backend("auto", 0)

    def test_auto_falls_back_to_torch_ipc_only_where_vmm_fd_is_unsupported(self):
        from sglang.srt.weight_cache.transport import VmmFdUnavailable

        probe = "sglang.srt.weight_cache.transport.VmmFdTransportBackend.for_export"
        unsupported = VmmFdUnavailable("GPU 0 lacks POSIX fd handles")
        with mock.patch(probe, side_effect=unsupported):
            self.assertEqual(
                create_daemon_transport_backend(VMM_FD_BACKEND, 0, requested="auto"),
                (TORCH_IPC_BACKEND, None),
            )
            # Asked for by name, vmm_fd fails instead.
            with self.assertRaises(VmmFdUnavailable):
                create_daemon_transport_backend(
                    VMM_FD_BACKEND, 0, requested=VMM_FD_BACKEND
                )
        # Out of memory, a failed release or a driver fault is not a capability:
        # it stops the daemon under 'auto' too.
        with mock.patch(probe, side_effect=RuntimeError("cuMemRelease failed")):
            with self.assertRaisesRegex(RuntimeError, "cuMemRelease"):
                create_daemon_transport_backend(VMM_FD_BACKEND, 0, requested="auto")

    def test_engine_accepts_auto_or_a_match_and_refuses_a_mismatch(self):
        for requested, served in (
            ("auto", TORCH_IPC_BACKEND),
            ("auto", VMM_FD_BACKEND),
            (None, VMM_FD_BACKEND),
            (VMM_FD_BACKEND, VMM_FD_BACKEND),
        ):
            check_served_transport(requested, served)
        with self.assertRaisesRegex(RuntimeError, "--weight-cache-transport vmm_fd"):
            check_served_transport(VMM_FD_BACKEND, TORCH_IPC_BACKEND)
        with self.assertRaises(RuntimeError):
            check_served_transport(TORCH_IPC_BACKEND, VMM_FD_BACKEND)

    def test_cli_flag(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(["--model-path", "m"])
        self.assertEqual(args.weight_cache_transport, "auto")
        args = parser.parse_args(
            ["--model-path", "m", "--weight-cache-transport", "vmm_fd"]
        )
        self.assertEqual(args.weight_cache_transport, "vmm_fd")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--model-path", "m", "--weight-cache-transport", "x"])


@unittest.skipUnless(_HAS_PROCFS, "needs Linux procfs")
class TestDaemonAlive(CustomTestCase):
    """The watchdog's liveness check, shared by both transports."""

    def test_a_running_process_is_alive(self):
        self.assertTrue(daemon_loader._daemon_alive(os.getpid()))

    def test_a_missing_pid_has_exited(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        self.assertFalse(daemon_loader._daemon_alive(child.pid))

    def test_a_zombie_has_exited(self):
        # Signal 0 still succeeds on a zombie, which nothing may ever reap.
        with _zombie_process() as pid:
            os.kill(pid, 0)
            self.assertFalse(daemon_loader._daemon_alive(pid))

    def test_the_state_follows_the_last_parenthesis(self):
        # The command name may contain spaces and parentheses, even ") Z (".
        for proc_stat, alive in (
            (b"4242 (a) Z (b) S 1 4242 4242 0", True),
            (b"4242 (x (y) z) Z 1 4242 4242 0", False),
        ):
            with (
                self.subTest(proc_stat=proc_stat),
                mock.patch.object(daemon_loader.os, "kill"),
                mock.patch.object(
                    daemon_loader,
                    "open",
                    mock.mock_open(read_data=proc_stat),
                    create=True,
                ),
            ):
                self.assertEqual(daemon_loader._daemon_alive(4242), alive)

    def test_a_vanished_stat_file_means_exited_unless_there_is_no_procfs(self):
        for has_procfs, alive in ((True, False), (False, True)):
            with (
                self.subTest(has_procfs=has_procfs),
                mock.patch.object(daemon_loader.os, "kill"),
                mock.patch.object(
                    daemon_loader, "open", side_effect=FileNotFoundError, create=True
                ),
                mock.patch.object(
                    daemon_loader.os.path, "exists", return_value=has_procfs
                ),
            ):
                self.assertEqual(daemon_loader._daemon_alive(4242), alive)


class TestDaemonExitWatcher(CustomTestCase):
    def _run_non_fatal_watcher(self, daemon_pid):
        """Run the non-fatal watcher on ``daemon_pid`` until it stops; returns
        its log output and every os.kill call made meanwhile."""
        with (
            mock.patch.object(daemon_loader, "_LIVENESS_POLL_INTERVAL", 0.01),
            mock.patch.object(daemon_loader.os, "kill", wraps=os.kill) as kill,
            self.assertLogs(daemon_loader.logger, "WARNING") as logs,
        ):
            daemon_loader._watch_daemon(daemon_pid, fatal=False)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(
                t.name == "weight-cache-daemon-watch" for t in threading.enumerate()
            ):
                time.sleep(0.01)
        return "\n".join(logs.output), kill.call_args_list

    def test_non_fatal_watcher_only_logs(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        output, kills = self._run_non_fatal_watcher(child.pid)
        self.assertIn("serving continues", output)
        self.assertNotIn(mock.call(os.getpid(), daemon_loader.signal.SIGKILL), kills)

    @unittest.skipUnless(_HAS_PROCFS, "needs Linux procfs")
    def test_non_fatal_watcher_notices_a_zombie_daemon(self):
        with _zombie_process() as daemon_pid:
            output, kills = self._run_non_fatal_watcher(daemon_pid)
        self.assertIn("serving continues", output)
        self.assertNotIn(mock.call(os.getpid(), daemon_loader.signal.SIGKILL), kills)


if __name__ == "__main__":
    unittest.main()
