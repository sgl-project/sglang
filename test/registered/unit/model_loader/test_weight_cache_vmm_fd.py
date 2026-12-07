"""
CPU-only unit tests for the weight cache's vmm_fd transport.

The CUDA driver calls (cuMemCreate, fd export/import, cuMemMap) need a GPU and
are left to the GPU tests. Everything around them runs here, with host memory
standing in for the VMM allocations:

  - the packing plan: slots, alignment, allocation sizes, aliasing
  - the daemon's export path (WeightCacheDaemon._export_state ->
    VmmFdTransportBackend.prepare_export): values, ties, and freeing every
    original as its allocation is filled
  - the packing plan's sizes and the free device memory, logged before
    anything is allocated or copied, and the warning when the free memory is
    below the largest allocation
  - the fetch_state exchange over a socketpair, then rebuilding every tensor
    on the engine side
  - engine-side layout validation
  - fd passing, including that every fd is closed on success, on error and on
    a malformed message, and that received fds are close-on-exec
  - a client that breaks off a fetch part-way, followed by a healthy one
  - a loaded model keeps its transport mappings after the model object goes
  - --weight-cache-transport selection, the daemon liveness check (a zombie
    counts as exited) and the non-fatal daemon-exit watcher
"""

import array
import contextlib
import copy
import gc
import os
import socket
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.weight_cache import ipc_loader, transport
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION,
    CacheConfig,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    VmmFdTransportBackend,
    TorchIpcTransportBackend,
    get_client_transport_backend,
    recv_fds,
    resolve_daemon_transport,
    send_fds,
)
from sglang.srt.weight_cache.vmm_layout import (
    LAYOUT_VERSION,
    SLOT_ALIGNMENT,
    check_layout_device,
    check_layout_version,
    plan_vmm_pack,
    validate_vmm_layout,
    view_from_entry,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

CPU = torch.device("cpu")
GRANULARITY = 4096

# What each platform's weight_cache_transports() reports, as the selection
# tests below fake it.
CUDA_TRANSPORTS = ("vmm_fd", "torch_ipc")
NPU_TRANSPORTS = ("torch_ipc",)
XPU_TRANSPORTS = ("vmm_fd",)


@contextlib.contextmanager
def _fake_platform(device_type: str, transports):
    """Run with a platform that is ``device_type`` and serves ``transports``."""
    platform = SimpleNamespace(
        device_type=device_type,
        weight_cache_transports=lambda: transports,
        is_xpu=lambda: device_type == "xpu",
        is_cuda_alike=lambda: device_type in ("cuda", "rocm", "musa", "sail"),
        # No test under this helper touches the device itself, and torch has no
        # device type for some of the platforms named here.
        get_device=lambda device_id=0: torch.device("cpu", device_id),
    )
    with mock.patch.object(transport, "current_platform", platform):
        yield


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


class _CudaHostPlatform:
    """Stand-in for ``current_platform`` while the backend packs into host
    memory. The transport reaches the device through the platform now, so the
    free-memory reading and the cache drops land here instead of on
    ``torch.cuda``."""

    device_type = "cuda"

    def __init__(self, free_bytes: int):
        self.free_bytes = free_bytes
        self.empty_cache = mock.Mock()
        self.synchronize = mock.Mock()

    def get_device(self, device_id: int = 0) -> torch.device:
        return torch.device("cuda", device_id)

    def get_available_memory(self, device_id: int = 0):
        return (self.free_bytes, self.free_bytes)

    def is_cuda_alike(self) -> bool:
        return True

    def is_xpu(self) -> bool:
        return False

    def weight_cache_transports(self):
        return CUDA_TRANSPORTS


@contextlib.contextmanager
def _host_vmm(free_bytes=1 << 40):
    """Run the vmm_fd backend's packing on host memory, with ``free_bytes`` of
    free device memory."""
    platform = _CudaHostPlatform(free_bytes)
    with (
        mock.patch.object(cuda_vmm_utils, "VmmReservation", _HostReservation),
        mock.patch.object(transport, "tensor_from_pointer", _cpu_tensor_from_pointer),
        mock.patch.object(transport, "current_platform", platform),
        mock.patch("torch.cuda.synchronize"),
        mock.patch("torch.cuda.mem_get_info", return_value=(free_bytes, free_bytes)),
    ):
        yield platform.empty_cache


def setUpModule():
    # Pin the driver this file is about, so it does not depend on the host the
    # suite runs on: the selector reads both of these.
    forced = [
        mock.patch.object(transport, "is_hip", return_value=False),
        mock.patch.object(transport, "is_xpu", return_value=False),
        # The selector refuses vmm_fd on a device that has no VMM driver, so a
        # CUDA-alike platform stands in for the host's own throughout. Tests
        # about another device state it themselves with _fake_platform.
        mock.patch.object(transport, "current_platform", _CudaHostPlatform(1 << 40)),
    ]
    for patcher in forced:
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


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


def _cache_config() -> CacheConfig:
    return CacheConfig(
        model_path="tiny",
        model_arch="TinyModel",
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        moe_dp_rank=0,
        moe_ep_rank=0,
        attn_dp_size=1,
        enable_dp_lm_head=False,
        attn_cp_size=1,
        moe_dense_tp_size=None,
        moe_a2a_backend="none",
        quant_method="",
        quant_config_hash="",
        dtype="torch.float32",
        revision="",
        device_capability="",
        torch_version="2.0.0",
    )


def _make_daemon(model, backend) -> WeightCacheDaemon:
    """A daemon with a loaded model, without the GPU/distributed setup."""
    daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
    daemon.model = model
    daemon.gpu_id = 0
    daemon.transport_name = backend.name
    daemon.transport_backend = backend
    daemon.state_entries = {}
    daemon.config = _cache_config()
    daemon.preloaded_weights_bytes = 0
    return daemon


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


class TestVmmExportAndImport(CustomTestCase):
    """Daemon export through the real backend and daemon code, the
    fetch_state exchange over a socketpair, then the engine-side import."""

    def test_round_trip(self):
        torch.manual_seed(0)
        model = _TinyModel()
        model_ref = weakref.ref(model)
        # Model/loader callbacks can create cycles that refcounting cannot free.
        model.python_cycle = [model]
        names = list(model.state_dict()) + ["cache"]
        tensors = dict(model.named_parameters(remove_duplicate=False))
        tensors.update(model.named_buffers(remove_duplicate=False))
        expected = {name: tensors[name].detach().clone() for name in names}
        originals = {
            name: StorageWeakRef(tensors[name].untyped_storage())
            for name in names
            if tensors[name].untyped_storage().nbytes()
        }
        del tensors

        # One slot per allocation, so packing runs over several allocations.
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        freed_at_each_empty_cache = []
        with _host_vmm() as empty_cache:
            empty_cache.side_effect = lambda: freed_at_each_empty_cache.append(
                {name for name, ref in originals.items() if ref.expired()}
            )
            daemon = _make_daemon(model, backend)
            del model
            daemon._export_state()
        self.assertIsNone(model_ref())
        self.assertIsNone(daemon.model)
        entries = daemon.state_entries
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

        # fetch_state: layout first, then one fd per allocation.
        before = _open_fd_count()
        exported = _memfds([b"alloc-%d" % i for i in range(len(backend._alloc_sizes))])
        exported_inodes = [os.fstat(fd).st_ino for fd in exported]
        received_inodes = []
        client = VmmFdTransportBackend()

        def fake_map(fds, sizes):
            # Stand-in for import + cuMemMap: map the same host memory.
            received_inodes.extend(os.fstat(fd).st_ino for fd in fds)
            client._reservation = SimpleNamespace(
                base=reservation.base, close=lambda: None
            )
            client._device = CPU
            client._alloc_sizes = list(sizes)
            client._alloc_offsets = transport._prefix_offsets(sizes)

        a, b = socket.socketpair()
        try:
            with (
                mock.patch.object(backend, "_export_fds", return_value=exported),
                mock.patch.object(client, "_map_imported", side_effect=fake_map),
                mock.patch.object(
                    transport, "tensor_from_pointer", _cpu_tensor_from_pointer
                ),
            ):
                backend.send_fetch_state_response(
                    a, config={"k": "v"}, entries=entries, pid=4321
                )
                response = recv_msg(b)
                self.assertEqual(response["transport_backend"], VMM_FD_BACKEND)
                self.assertEqual(response["allocation_sizes"], backend._alloc_sizes)
                response = client.recv_fetch_state_response(b, response)
                imported = {
                    name: client.import_tensor(entry)
                    for name, entry in response["entries"].items()
                }
        finally:
            a.close()
            b.close()
        self.assertEqual(received_inodes, exported_inodes)
        self.assertEqual(_open_fd_count(), before)  # both sides closed every fd

        for name in names:
            tensor = imported[name]
            self.assertEqual(tensor.shape, expected[name].shape, name)
            self.assertEqual(tensor.dtype, expected[name].dtype, name)
            self.assertEqual(tensor.stride(), expected[name].stride(), name)
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
        storage_ptr = {
            name: imported[name].untyped_storage().data_ptr()
            for name in names
            if imported[name].numel()
        }
        self.assertEqual(storage_ptr["embed.weight"], storage_ptr["head.weight"])
        self.assertEqual(
            len(set(storage_ptr.values())), len(storage_ptr) - 1
        )  # only the tie shares

        client.close()
        backend.close()
        self.assertEqual(reservation.close_calls, 1)

    def test_aiter_bf16_shuffle_marker_survives_parameter_binding(self):
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat

        def model_on(device):
            model = torch.nn.Module()
            for name in ("w13_weight", "w2_weight", "dense"):
                weight = torch.arange(4, dtype=torch.bfloat16, device=device)
                model.register_parameter(name, torch.nn.Parameter(weight))
            return model

        owner = model_on(CPU)
        owner.w13_weight.is_shuffled = True
        owner.dense.is_shuffled = True  # unrelated parameter metadata stays local
        backend = VmmFdTransportBackend(device=CPU, granularity=GRANULARITY)
        daemon = _make_daemon(owner, backend)
        del owner

        loader = ipc_loader.WeightCacheModelLoader(
            load_config=LoadConfig(load_format=LoadFormat.IPC_CACHE)
        )
        loader._transport_backend = backend
        with (
            _host_vmm(),
            mock.patch.object(
                ipc_loader, "_initialize_model", return_value=model_on("meta")
            ),
        ):
            daemon._export_state(preserve_aiter_shuffle=True)
            model = loader._load_zero_copy_mode(
                SimpleNamespace(dtype=torch.bfloat16), None, daemon.state_entries, None
            )
        try:
            self.assertTrue(model.w13_weight.is_shuffled)
            self.assertFalse(hasattr(model.w2_weight, "is_shuffled"))
            self.assertFalse(hasattr(model.dense, "is_shuffled"))
            for weight in model.parameters():
                torch.testing.assert_close(
                    weight, torch.arange(4, dtype=torch.bfloat16)
                )
        finally:
            ipc_loader._LOADED_MODEL_TRANSPORTS.remove(backend)
            backend.close()

    def test_cached_buffer_owner_is_released_before_packing(self):
        from sglang.srt.layers.rotary_embedding import factory

        model = _TinyModel()
        cached_layer = torch.nn.Module()
        cached_layer.register_buffer("view", model.cache[1], persistent=False)
        owner_ref = weakref.ref(cached_layer)
        original = StorageWeakRef(model.cache.untyped_storage())
        cache = {"example": cached_layer}
        daemon = _make_daemon(
            model,
            VmmFdTransportBackend(device=CPU, granularity=GRANULARITY),
        )
        del model, cached_layer
        with mock.patch.object(factory, "_ROPE_DICT", cache), _host_vmm():
            daemon._export_state()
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
        daemon = _make_daemon(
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
            daemon._export_state()
        self.assertEqual(
            [name for name, ref in originals.items() if not ref.expired()], []
        )
        self.assertEqual(registry, {})
        daemon.transport_backend.close()

    def test_state_dict_hook_output_is_exported_not_the_live_tensor(self):
        model = torch.nn.Linear(2, 3, bias=False)
        live_weight = model.weight.detach().clone()

        def double_weight(module, state_dict, prefix, local_metadata):
            state_dict[prefix + "weight"] = state_dict[prefix + "weight"] * 2

        model._register_state_dict_hook(double_weight)
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=1 << 20
        )
        with _host_vmm():
            daemon = _make_daemon(model, backend)
            daemon._export_state()
        entry = daemon.state_entries["weight"]
        pointer = (
            backend._reservation.base
            + backend._alloc_offsets[entry["alloc_index"]]
            + entry["offset"]
        )
        exported = view_from_entry(
            _cpu_storage(pointer, entry["storage_nbytes"]), entry, CPU
        )
        torch.testing.assert_close(exported, live_weight * 2, rtol=0, atol=0)
        # The live parameter was not repointed at the hook's output.
        torch.testing.assert_close(model.weight.detach(), live_weight, rtol=0, atol=0)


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

    def test_rejects_integers_that_would_overflow_a_driver_size(self):
        """An empty view needs no bytes, so only the explicit bound stops a
        storage_offset that ctypes would truncate modulo 2**64."""
        self._assert_rejected(
            lambda e: e["w"].update(shape=[0], stride=[1], storage_offset=1 << 70)
        )
        self._assert_rejected(lambda e: e["w"].update(shape=[1 << 70, 6]))
        with self.assertRaises(ValueError):
            validate_vmm_layout(self.entries, [1 << 70])

    def test_rejects_entries_that_are_not_a_mapping_of_distinct_names(self):
        """A pickled payload can hold any object here; read as pairs, a repeated
        name would drop one tensor instead of being rejected."""
        for entries in ([("w", self.entries["w"])], "w", None):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                validate_vmm_layout(entries, self.sizes)
        with self.assertRaises(ValueError):
            validate_vmm_layout({1: self.entries["w"]}, self.sizes)


class TestLayoutCompatibility(CustomTestCase):
    """The version and device stamped on a layout, which an engine checks
    before it maps anything a daemon it cannot read sent."""

    def test_the_current_version_and_a_daemon_that_predates_the_field_pass(self):
        self.assertEqual(check_layout_version(LAYOUT_VERSION), LAYOUT_VERSION)
        self.assertEqual(check_layout_version(None), 1)

    def test_an_unknown_version_is_refused(self):
        for version in (0, LAYOUT_VERSION + 1, "1", 1.0):
            with self.subTest(version=version), self.assertRaises(ValueError):
                check_layout_version(version)

    def test_a_layout_from_another_device_type_is_refused(self):
        check_layout_device("cuda", "cuda")
        check_layout_device(None, "xpu")  # predates the field: CUDA-only then
        with self.assertRaisesRegex(ValueError, "packed on a 'xpu' device"):
            check_layout_device("xpu", "cuda")

    def test_the_daemon_stamps_both_on_its_response(self):
        with _fake_platform("cuda", CUDA_TRANSPORTS):
            backend = VmmFdTransportBackend()
            a, b = socket.socketpair()
            try:
                with mock.patch.object(backend, "_export_fds", return_value=[]):
                    backend.send_fetch_state_response(a, config={}, entries={}, pid=1)
                response = recv_msg(b)
            finally:
                a.close()
                b.close()
        self.assertEqual(response["layout_version"], LAYOUT_VERSION)
        self.assertEqual(response["device_type"], "cuda")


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
        a, b = socket.socketpair()
        b.close()
        exported = _memfds([b"a", b"b"])
        with mock.patch.object(backend, "_export_fds", return_value=exported):
            with self.assertRaises(OSError):
                backend.send_fetch_state_response(a, config={}, entries={}, pid=1)
        a.close()
        self.assertEqual(_open_fd_count(), before)

    def _send_layout(self, entries, sizes, fd_contents):
        """Daemon side of fetch_state; returns (daemon socket, engine socket)."""
        backend = VmmFdTransportBackend()
        backend._alloc_sizes = sizes
        a, b = socket.socketpair()
        with mock.patch.object(
            backend, "_export_fds", return_value=_memfds(fd_contents)
        ):
            backend.send_fetch_state_response(a, config={}, entries=entries, pid=1)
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
        client = VmmFdTransportBackend()
        try:
            with mock.patch.object(client, "_map_imported") as map_imported:
                with self.assertRaisesRegex(ValueError, "does not fit"):
                    client.recv_fetch_state_response(b, recv_msg(b))
            map_imported.assert_not_called()
        finally:
            a.close()
            b.close()  # drops the fd still queued on the socket
        self.assertEqual(_open_fd_count(), before)

    def test_engine_closes_received_fds_when_mapping_fails(self):
        before = _open_fd_count()
        a, b = self._send_layout({}, [GRANULARITY, GRANULARITY], [b"a", b"b"])
        client = VmmFdTransportBackend()
        try:
            with mock.patch.object(
                client, "_map_imported", side_effect=RuntimeError("map failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "map failed"):
                    client.recv_fetch_state_response(b, recv_msg(b))
        finally:
            a.close()
            b.close()
        self.assertEqual(_open_fd_count(), before)


class TestAttachAfterAFailedAttach(CustomTestCase):
    """A client that breaks off a fetch_state part-way leaves the daemon able
    to serve the next one: every fd exported or received for the broken
    request is closed, the daemon keeps its allocation handles, and the next
    client gets fresh fds for them and reads every tensor.

    The daemon handles each connection with its request handler, as serve()
    does; memfds and host memory stand in for the driver's fd export and the
    engine's mapping, so the handles here are placeholders (the GPU tests map
    real allocations). Both sides run in this process, so the fd count covers
    both."""

    # Where the client gives up, in the order of the exchange.
    BREAK_OFF_POINTS = (
        "after_request",  # before the daemon answers: its send fails
        "after_response",  # whatever fds were sent are left on the socket
        "midway_through_fds",  # the daemon's send fails after half of them
        "mapping_fails",  # after every fd arrived
        "after_mapping",  # without importing any tensor
    )
    # The daemon's send fails at these points; at the others it may finish.
    DAEMON_SEND_FAILS = ("after_request", "midway_through_fds")

    def setUp(self):
        torch.manual_seed(0)
        model = _TinyModel()
        tensors = dict(model.named_parameters(remove_duplicate=False))
        tensors.update(model.named_buffers(remove_duplicate=False))
        self.expected = {name: t.detach().clone() for name, t in tensors.items()}
        del tensors
        # One slot per allocation, so that a fetch passes several fds.
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        self.daemon = _make_daemon(model, backend)
        del model
        with _host_vmm():
            self.daemon._export_state()
        self.addCleanup(backend.close)
        self.driver = _FdExportDriver()
        for patcher in (
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=self.driver
            ),
            mock.patch.object(
                transport, "tensor_from_pointer", _cpu_tensor_from_pointer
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

    def _map(self, client, fds, sizes):
        """Stand-in for import + cuMemMap: note the handles the fds name, then
        map the daemon's host memory."""
        self.mapped.append([os.pread(fd, 64, 0).decode() for fd in fds])
        client._reservation = SimpleNamespace(
            base=self.daemon.transport_backend._reservation.base, close=lambda: None
        )
        client._device = CPU
        client._alloc_sizes = list(sizes)
        client._alloc_offsets = transport._prefix_offsets(sizes)

    def _attach(self, break_off=None):
        """One fetch_state on a fresh connection, which the client gives up at
        ``break_off``. Returns copies of every tensor the client imported
        (None if it gave up) and the errors the daemon raised."""
        daemon_sock, client_sock = socket.socketpair()
        for sock in (daemon_sock, client_sock):
            sock.settimeout(10)
        half = len(self.daemon.transport_backend._handles) // 2
        client_gone = threading.Event()
        send_fd = transport._send_fd

        def send_fd_after_half_waits_for_the_client(sock, fd, index):
            if break_off == "midway_through_fds" and index == half:
                # Not an OSError, so that the test cannot mistake it for the
                # failed send it expects.
                if not client_gone.wait(10):
                    raise AssertionError("the client did not close its socket")
            send_fd(sock, fd, index)

        request = {
            "type": "fetch_state",
            "protocol_version": PROTOCOL_VERSION,
            "config": _cache_config().to_dict(),
        }
        send_msg(client_sock, request)
        if break_off == "after_request":
            client_sock.close()
        errors = []
        client = VmmFdTransportBackend()
        with mock.patch.object(
            transport, "_send_fd", send_fd_after_half_waits_for_the_client
        ):
            thread = self._serve(daemon_sock, errors)
            try:
                if break_off == "after_request":
                    return None, errors
                response = recv_msg(client_sock)
                self.assertEqual(response["status"], "ok")
                if break_off == "after_response":
                    return None, errors
                if break_off == "midway_through_fds":
                    _close_all(recv_fds(client_sock, half))
                    client_sock.close()
                    return None, errors
                if break_off == "mapping_fails":
                    with (
                        mock.patch.object(
                            client,
                            "_map_imported",
                            side_effect=RuntimeError("map failed"),
                        ),
                        self.assertRaisesRegex(RuntimeError, "map failed"),
                    ):
                        client.recv_fetch_state_response(client_sock, response)
                    return None, errors
                with mock.patch.object(
                    client,
                    "_map_imported",
                    side_effect=lambda fds, sizes: self._map(client, fds, sizes),
                ):
                    client.recv_fetch_state_response(client_sock, response)
                if break_off == "after_mapping":
                    return None, errors
                # Copy the values out while the mapping is still valid.
                imported = {
                    name: client.import_tensor(entry).clone()
                    for name, entry in response["entries"].items()
                }
                return imported, errors
            finally:
                client.close()
                client_sock.close()
                client_gone.set()
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())

    def test_a_failed_attachment_is_followed_by_a_healthy_one(self):
        backend = self.daemon.transport_backend
        handles = list(backend._handles)
        self.assertGreater(len(handles), 1)
        before = _open_fd_count()
        for break_off in self.BREAK_OFF_POINTS:
            with self.subTest(break_off=break_off):
                exported = self.driver.exported
                _, errors = self._attach(break_off)
                if break_off in self.DAEMON_SEND_FAILS:
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], OSError)  # e.g. EPIPE
                # The broken request got fresh fds, and all of them are closed.
                self.assertEqual(self.driver.exported - exported, len(handles))
                self.assertEqual(_open_fd_count(), before)

                self.mapped.clear()
                imported, errors = self._attach()
                self.assertEqual(errors, [])
                self.assertEqual(_open_fd_count(), before)
                # Fresh fds for the same retained handles, in order.
                self.assertEqual(backend._handles, handles)
                self.assertEqual(self.mapped, [handles])
                self.assertEqual(set(imported), set(self.expected))
                for name, tensor in self.expected.items():
                    torch.testing.assert_close(imported[name], tensor, rtol=0, atol=0)


class TestTransportSelection(CustomTestCase):
    """Which transport a daemon serves, and which implementation carries it.

    The answers depend on the device, so each case states the platform it is
    about instead of inheriting the host's.
    """

    def test_daemon_resolution_where_the_device_serves_both(self):
        with _fake_platform("cuda", CUDA_TRANSPORTS):
            self.assertEqual(resolve_daemon_transport("auto"), TORCH_IPC_BACKEND)
            self.assertEqual(resolve_daemon_transport(None), TORCH_IPC_BACKEND)
            self.assertEqual(resolve_daemon_transport("torch_ipc"), TORCH_IPC_BACKEND)
            self.assertEqual(resolve_daemon_transport("vmm_fd"), VMM_FD_BACKEND)
            with self.assertRaises(ValueError):
                resolve_daemon_transport("nccl")

    def test_auto_picks_the_only_transport_a_device_serves(self):
        """XPU has no torch_ipc at all (torch-xpu registers no storage
        reducer), so auto must not resolve to it there."""
        with _fake_platform("xpu", XPU_TRANSPORTS):
            self.assertEqual(resolve_daemon_transport("auto"), VMM_FD_BACKEND)
            self.assertEqual(resolve_daemon_transport(None), VMM_FD_BACKEND)
            self.assertEqual(resolve_daemon_transport("vmm_fd"), VMM_FD_BACKEND)
            with self.assertRaisesRegex(ValueError, "not available on 'xpu'"):
                resolve_daemon_transport("torch_ipc")

    def test_a_transport_the_device_does_not_serve_is_refused(self):
        with _fake_platform("npu", NPU_TRANSPORTS):
            with self.assertRaisesRegex(ValueError, "not available on 'npu'"):
                resolve_daemon_transport("vmm_fd")

    def test_a_device_that_declares_nothing_is_left_to_the_daemons_gate(self):
        """The daemon refuses to start on such a device with a message that
        names it; resolution must not raise something vaguer first."""
        with _fake_platform("cpu", ()):
            self.assertEqual(resolve_daemon_transport("auto"), TORCH_IPC_BACKEND)
            self.assertEqual(resolve_daemon_transport("vmm_fd"), VMM_FD_BACKEND)

    def test_the_vmm_fd_driver_follows_the_platform(self):
        """One backend, one driver per device.

        Packing, fd framing and layout are device-neutral, so the backend class
        is shared and only the driver differs -- CUDA cuMemCreate, HIP
        hipMemCreate, or Level Zero physical memory on XPU. Asserted on the
        driver rather than the backend type for that reason.
        """
        from sglang.srt.weight_cache import transport as transport_mod

        sentinels = {"CudaVmmDriver": object(), "HipVmmDriver": object()}
        sentinels["XpuVmmDriver"] = object()
        for hip, xpu, device_type, expected in (
            (False, False, "cuda", "CudaVmmDriver"),
            (True, False, "rocm", "HipVmmDriver"),
            (False, True, "xpu", "XpuVmmDriver"),
        ):
            with (
                self.subTest(hip=hip, xpu=xpu),
                _fake_platform(device_type, CUDA_TRANSPORTS),
                mock.patch.object(transport_mod, "is_hip", lambda hip=hip: hip),
                mock.patch.object(transport_mod, "is_xpu", lambda xpu=xpu: xpu),
                # Constructing a real driver would need that device present.
                mock.patch.object(
                    transport_mod, "CudaVmmDriver", lambda: sentinels["CudaVmmDriver"]
                ),
                mock.patch.object(
                    transport_mod, "HipVmmDriver", lambda: sentinels["HipVmmDriver"]
                ),
                mock.patch.object(
                    transport_mod, "XpuVmmDriver", lambda: sentinels["XpuVmmDriver"]
                ),
            ):
                self.assertIs(transport_mod._vmm_driver(), sentinels[expected])

    def test_a_device_with_no_vmm_implementation_says_so(self):
        """Before vmm_fd had an implementation per platform, asking for it on
        NPU named the problem; a device without one must not fall through to
        CUDA's and fail inside the driver instead."""
        with _fake_platform("npu", NPU_TRANSPORTS):
            with self.assertRaisesRegex(RuntimeError, "no implementation for 'npu'"):
                get_client_transport_backend(VMM_FD_BACKEND)


class TestLoadedModelKeepsItsMappings(CustomTestCase):
    def test_a_parameter_outliving_the_model_stays_mapped(self):
        """The imported tensors do not own the transport's mappings, and a
        parameter can outlive the model object, so the loader must not release
        the mappings when the model goes away."""
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat

        closed = []

        class _Recording(TorchIpcTransportBackend):
            def import_tensor(self, entry):
                return torch.full(entry["shape"], 3.0)

            def close(self):
                closed.append(self)

        loader = ipc_loader.WeightCacheModelLoader(
            load_config=LoadConfig(load_format=LoadFormat.IPC_CACHE)
        )
        backend = loader._transport_backend = _Recording()
        meta_model = torch.nn.Linear(2, 3, bias=False, device="meta")
        with mock.patch.object(
            ipc_loader, "_initialize_model", return_value=meta_model
        ):
            model = loader._load_zero_copy_mode(
                SimpleNamespace(dtype=torch.float32),
                None,
                {"weight": {"shape": [3, 2], "is_param": True}},
                None,
            )
        weight = model.weight
        del model, meta_model
        gc.collect()
        try:
            self.assertEqual(closed, [])
            self.assertIn(backend, ipc_loader._LOADED_MODEL_TRANSPORTS)
            self.assertEqual(weight.sum().item(), 18.0)
        finally:
            ipc_loader._LOADED_MODEL_TRANSPORTS.remove(backend)


def _segment(address, total_size, *blocks):
    """One caching-allocator segment.

    ``blocks`` are ``(address, size)``, or ``(address, size, state)`` where the
    state matters. A segment is one underlying device allocation; its blocks are
    the suballocations the caching allocator carved out of it.
    """
    return {
        "address": address,
        "total_size": total_size,
        "blocks": [
            {
                "address": block[0],
                "size": block[1],
                "state": block[2] if len(block) > 2 else "active_allocated",
            }
            for block in blocks
        ],
    }


class TestRegisterableRegionAllocatorDefault(CustomTestCase):
    """The base implementation: the allocator *segment* owning the range.

    This is what ``torch_ipc`` needs, since it exports tensors the caching
    allocator allocated. Two properties are deliberate, and both are asserted
    below. The answer is never a sub-range, because an RDMA engine cannot
    register one. And the answer is the segment rather than the block: blocks
    are suballocations, so block granularity would produce many small
    registrations and would stop weights sharing a segment from sharing one
    registration.
    """

    def _with_snapshot(self, snapshot):
        platform = SimpleNamespace(memory_snapshot=lambda: snapshot)
        return mock.patch.object(transport, "current_platform", platform)

    def test_returns_the_owning_segment(self):
        backend = TorchIpcTransportBackend()
        snapshot = [
            _segment(1000, 2048, (1000, 500), (1500, 256)),
            _segment(8192, 4096, (8192, 1024)),
        ]
        with self._with_snapshot(snapshot):
            # A sub-range of a block resolves to the segment holding it.
            self.assertEqual(backend.registerable_region(1100, 64), (1000, 2048))
            # Exactly a block, still the segment.
            self.assertEqual(backend.registerable_region(1000, 500), (1000, 2048))
            # The second segment, so the search is not just returning the first.
            self.assertEqual(backend.registerable_region(8192, 16), (8192, 4096))

    def test_the_region_is_the_segment_not_the_block(self):
        """Pin the granularity, since a block answer would also "work".

        The block here is 256 bytes at a 2 KiB offset into an 8 KiB segment, so
        a block-granular implementation returns ``(12288, 256)`` and this fails.
        """
        backend = TorchIpcTransportBackend()
        with self._with_snapshot([_segment(10240, 8192, (12288, 256))]):
            self.assertEqual(backend.registerable_region(12288, 256), (10240, 8192))

    def test_weights_in_one_segment_share_a_region(self):
        """Distinct weights in one device allocation must register once.

        This is the deduplication the registration step relies on; per-tensor or
        per-block ranges would hand an RDMA engine many small registrations of
        the same underlying allocation.
        """
        backend = TorchIpcTransportBackend()
        snapshot = [_segment(8192, 4096, (8192, 1024), (10240, 1024))]
        with self._with_snapshot(snapshot):
            aliased = backend.registerable_region(8192, 128)
            same_block = backend.registerable_region(8192 + 512, 128)
            other_block = backend.registerable_region(10240, 128)
            self.assertEqual(aliased, (8192, 4096))
            self.assertEqual(aliased, same_block)
            self.assertEqual(aliased, other_block)

    def test_a_range_no_allocation_owns_is_refused(self):
        backend = TorchIpcTransportBackend()
        with self._with_snapshot([_segment(1000, 500, (1000, 500))]):
            # Below, above, and straddling the end of the block.
            for address, nbytes in ((0, 8), (9000, 8), (1400, 200)):
                with self.subTest(address=address, nbytes=nbytes):
                    with self.assertRaises(ValueError) as caught:
                        backend.registerable_region(address, nbytes)
                    self.assertIn("not registerable", str(caught.exception))

    def test_a_freed_block_does_not_count_as_owning(self):
        """Only ``active_allocated`` blocks may be registered.

        A cached-but-free block's pages still belong to the allocator and can
        be handed to another tensor, so registering one would let a peer read
        memory that has since been reused.
        """
        backend = TorchIpcTransportBackend()
        snapshot = [_segment(1000, 500, (1000, 500, "inactive"))]
        with self._with_snapshot(snapshot):
            with self.assertRaises(ValueError):
                backend.registerable_region(1000, 8)

    def test_it_falls_back_to_the_block_without_usable_segment_bounds(self):
        """A snapshot missing segment bounds still yields a valid region.

        Coarse deduplication is lost, but the range returned is one a caller can
        register, which is better than refusing memory the allocator does own.
        """
        backend = TorchIpcTransportBackend()
        snapshot = [
            {"blocks": [{"address": 1000, "size": 500, "state": "active_allocated"}]}
        ]
        with self._with_snapshot(snapshot):
            self.assertEqual(backend.registerable_region(1100, 8), (1000, 500))

    def test_it_falls_back_when_the_segment_does_not_cover_the_block(self):
        """An inconsistent snapshot must not widen the region past the segment.

        Returning segment bounds that do not contain the range would hand an
        RDMA engine an address the device never mapped.
        """
        backend = TorchIpcTransportBackend()
        snapshot = [_segment(90000, 64, (1000, 500))]
        with self._with_snapshot(snapshot):
            self.assertEqual(backend.registerable_region(1100, 8), (1000, 500))

    def test_nonpositive_sizes_are_refused(self):
        backend = TorchIpcTransportBackend()
        for nbytes in (0, -1):
            with self.subTest(nbytes=nbytes):
                with self.assertRaises(ValueError):
                    backend.registerable_region(1000, nbytes)

    def test_an_empty_snapshot_refuses_rather_than_guessing(self):
        backend = TorchIpcTransportBackend()
        with self._with_snapshot([]):
            with self.assertRaises(ValueError):
                backend.registerable_region(1000, 8)


class TestRegisterableRegionVmmFd(CustomTestCase):
    """The ``vmm_fd`` override: the packed allocation, not an allocator block.

    ``vmm_fd`` copies weights into driver allocations that are deliberately
    outside the caching allocator, so the base implementation would not find
    them. Measured on XPU: a VMM-mapped address is absent from
    ``memory_snapshot()`` while an ordinary tensor's address is present.
    """

    def _exported_backend(self):
        """A backend that has really packed a model, on host memory."""
        torch.manual_seed(0)
        model = _TinyModel()
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        with _host_vmm():
            daemon = _make_daemon(model, backend)
            del model
            daemon._export_state()
        return backend, daemon.state_entries

    def test_every_exported_tensor_resolves_to_a_packed_allocation(self):
        backend, entries = self._exported_backend()
        base = backend._reservation.base
        spans = {
            (base + offset, size)
            for offset, size in zip(backend._alloc_offsets, backend._alloc_sizes)
        }
        self.assertTrue(spans, "export produced no allocations")
        seen = set()
        checked = 0
        for name, entry in entries.items():
            nbytes = entry["storage_nbytes"]
            if not nbytes:
                continue
            # `offset` is relative to the allocation it was packed into.
            address = (
                base + backend._alloc_offsets[entry["alloc_index"]] + entry["offset"]
            )
            with self.subTest(tensor=name):
                region = backend.registerable_region(address, nbytes)
                # It must be a real allocation, covering the tensor completely.
                self.assertIn(region, spans)
                self.assertLessEqual(region[0], address)
                self.assertLessEqual(address + nbytes, region[0] + region[1])
                seen.add(region)
                checked += 1
        self.assertGreater(checked, 0, "no non-empty tensors were exported")

    def test_the_region_is_the_allocation_not_the_whole_reservation(self):
        """Registering the reservation would include unmapped pages.

        A reservation is a virtual range that may be larger than what is
        mapped into it, so the allocation is the correct unit.
        """
        backend, _ = self._exported_backend()
        if backend.num_allocations < 2:
            self.skipTest("needs more than one packed allocation")
        base = backend._reservation.base
        region = backend.registerable_region(base + backend._alloc_offsets[0], 8)
        self.assertEqual(
            region, (base + backend._alloc_offsets[0], backend._alloc_sizes[0])
        )
        self.assertLess(region[1], backend._reservation.size)

    def test_an_address_outside_every_allocation_is_refused(self):
        backend, _ = self._exported_backend()
        base = backend._reservation.base
        total = backend._alloc_offsets[-1] + backend._alloc_sizes[-1]
        with self.assertRaises(ValueError) as caught:
            backend.registerable_region(base + total + (1 << 20), 8)
        self.assertIn("no mapped allocation owns", str(caught.exception))

    def test_before_anything_is_mapped_it_refuses(self):
        backend = VmmFdTransportBackend(
            device=CPU, granularity=GRANULARITY, max_alloc_bytes=SLOT_ALIGNMENT
        )
        with self.assertRaises(ValueError) as caught:
            backend.registerable_region(4096, 8)
        self.assertIn("nothing is mapped", str(caught.exception))

    def test_it_does_not_consult_the_allocator_snapshot(self):
        """The override must not fall through to the base implementation.

        If it did, ``vmm_fd`` would silently register allocator memory that has
        nothing to do with the exported weights.
        """
        backend, _ = self._exported_backend()
        base = backend._reservation.base
        platform = SimpleNamespace(
            memory_snapshot=lambda: (_ for _ in ()).throw(
                AssertionError("vmm_fd consulted the caching allocator")
            )
        )
        with mock.patch.object(transport, "current_platform", platform):
            backend.registerable_region(
                base + backend._alloc_offsets[0], backend._alloc_sizes[0]
            )


class _StubReservation:
    """A reservation that records what was mapped into it."""

    base = 0x1000

    def __init__(self, fail_at=None):
        self.mapped = []
        self.closed = False
        self._fail_at = fail_at

    def map_existing(self, offset, size, handle):
        if self._fail_at is not None and len(self.mapped) >= self._fail_at:
            raise RuntimeError("mapping refused")
        self.mapped.append((offset, size, handle))

    def close(self):
        self.closed = True


class _StubDriver:
    """A driver that only answers what the import path asks of it."""

    def __init__(self, mapping_holds_reference, fail_at=None):
        self.mapping_holds_reference = mapping_holds_reference
        self.released = []
        self.imported_on = []
        self.reservation = _StubReservation(fail_at)

    def import_fd(self, fd, size=None, device_id=None):
        self.imported_on.append(device_id)
        return f"handle-{fd}"

    def imported_prop(self, handle, device_id):
        return None

    def granularity(self, prop):
        return 4096

    def reserve(self, size, prop, device_id, granularity, *, importing=False):
        return self.reservation

    def release(self, handle):
        self.released.append(handle)


class TestImportedHandleOwnership(CustomTestCase):
    """Who releases an imported allocation handle, and when.

    cuMemMap and hipMemMap take their own reference to the memory, so the
    importer may drop its handle once the mapping exists. zeVirtualMemMap does
    not: on Intel XPU the handle is what keeps the dma-buf alive, and releasing
    it would tear down the mapping the engine just made -- the engine would
    then be reading freed memory, with nothing to report it. The driver
    declares which of the two it is and the transport has to obey.
    """

    def _import(self, mapping_holds_reference, fail_at=None):
        with _fake_platform("cuda", CUDA_TRANSPORTS):
            backend = VmmFdTransportBackend()
            driver = _StubDriver(mapping_holds_reference, fail_at)
            backend._driver = driver
            try:
                backend._map_imported([7, 8], [4096, 4096])
            except RuntimeError:
                if fail_at is None:
                    raise
            return backend, driver

    def test_a_mapping_that_holds_a_reference_frees_the_import_handles(self):
        backend, driver = self._import(True)
        self.assertEqual(driver.released, ["handle-7", "handle-8"])
        self.assertEqual(backend._handles, [])
        self.assertIsNotNone(backend._reservation)

    def test_a_mapping_that_holds_none_keeps_them_for_the_mapping(self):
        backend, driver = self._import(False)
        self.assertEqual(driver.released, [])
        self.assertEqual(backend._handles, ["handle-7", "handle-8"])
        self.assertIsNotNone(backend._reservation)

    def test_a_failed_map_frees_the_import_handles_either_way(self):
        """Nothing is mapped, so nothing can be holding them."""
        for mapping_holds_reference in (True, False):
            with self.subTest(mapping_holds_reference=mapping_holds_reference):
                backend, driver = self._import(mapping_holds_reference, fail_at=1)
                self.assertEqual(driver.released, ["handle-7", "handle-8"])
                self.assertTrue(driver.reservation.closed)
                self.assertIsNone(backend._reservation)
                self.assertEqual(backend._handles, [])


if __name__ == "__main__":
    unittest.main()
