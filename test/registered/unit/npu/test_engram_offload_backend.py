"""CPU tests for MemFabric Engram addressing, checkpoint loading and graph buffers."""

import contextlib
import ctypes
import mmap
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramPlacement,
    EngramPoolConfig,
    EngramReplication,
)
from sglang.srt.hardware_backend.npu.modules import engram_offload
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import EngramEmbedding, EngramLayout
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase

_HEAD_DIM = 64
_N_HASH_COLS = 4  # (max_ngram_size - 1) * n_heads
_NUM_EMBEDDINGS = 1000
_SLOT_GIB = 1 << 30

_LAYOUT = EngramLayout(
    max_ngram_size=3,
    layer_ids=(5, 9),
    num_embeddings=(_NUM_EMBEDDINGS, 701),
    primes=(((11, 13), (17, 19)), ((23, 29), (31, 37))),
    n_heads=2,
    head_dim=_HEAD_DIM,
)


class _FakeScene:
    LOCAL = 0
    SHARED = 1


class _FakeExecutor:
    MTE = 0
    AICPU = 1


class _FakeOffloadConfig:
    def __init__(self):
        self.device_id = 0
        self.reserve_size = 0
        self.alloc_size = 0
        self.world_size = 1
        self.rank_id = 0
        self.scene = _FakeScene.LOCAL
        self.executor = _FakeExecutor.MTE
        self.flags = 0
        self.store_url = ""


class _FakeStream:
    def __init__(self, npu):
        self.npu = npu

    def wait_stream(self, other):
        self.npu.waits.append((self, other))

    def wait_event(self, event):
        self.npu.event_waits.append((self, event))


class _FakeNpu:
    def __init__(self):
        self.waits = []
        self.records = []
        self.streams = []
        self.events = []
        self.event_records = []
        self.event_waits = []
        self.current = _FakeStream(self)

    def Stream(self, device=None):
        stream = _FakeStream(self)
        self.streams.append(stream)
        return stream

    def Event(self):
        event = SimpleNamespace()
        event.record = lambda stream: self.event_records.append((event, stream))
        self.events.append(event)
        return event

    def current_stream(self, device=None):
        return self.current

    @contextlib.contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous


class _FakeOffloadEntity:
    """In-process pool using the native slot-segmented row addresses."""

    Scene = _FakeScene
    Executor = _FakeExecutor
    OffloadConfig = _FakeOffloadConfig

    def __init__(self):
        self._config = None
        self._tables = []
        self._buf = None
        self._slot = 0
        self.uninitialized = False
        self.rank = 0
        self.owners = None
        self.execution_streams = []
        self.join = Mock(side_effect=self._join)
        self.synchronize = Mock(return_value=0)
        self.register_memory = Mock(return_value=0)

    def _join(self, config, contribute, timeout_seconds):
        self.joined_executor = config.executor
        return self.rank, self.owners if self.owners is not None else list(
            range(config.world_size)
        )

    def initialize(self, config):
        assert self._config is None, "fake entity initialized twice"
        self._config = config
        total = config.reserve_size * config.world_size
        # Keep real slot strides without touching GiB of physical memory per test.
        self._mapping = mmap.mmap(-1, total)
        self._buf = (ctypes.c_char * total).from_buffer(self._mapping)
        self._slot = config.reserve_size
        return 0

    def malloc(self, size, flags=0):
        assert self._buf is not None and size <= self._slot
        return ctypes.addressof(self._buf) + self.rank * self._slot

    def register_entry_table(self, entry_bytes, rows):
        assert not self._tables, "only one uniform grid may be registered"
        self._tables.append((entry_bytes, rows))
        return 0

    def entry_gather(self, dst, ids, count, device):
        entry_bytes, rows = self._tables[0]
        n = int(count) if not torch.is_tensor(count) else int(count.item())
        if self._config.executor == _FakeExecutor.AICPU:
            stream = torch.npu.current_stream()
            assert not self.execution_streams or stream is self.execution_streams[0]
            self.execution_streams.append(stream)
            assert any(
                base <= dst.data_ptr()
                and dst.data_ptr() + n * entry_bytes <= base + size
                for base, size in (c.args for c in self.register_memory.call_args_list)
            ), "URMA destination must be registered"
        dst_np = dst.numpy()
        for j, row in enumerate(ids[:n].to(torch.int64).cpu().tolist()):
            slot_i, in_slot = divmod(row, rows)
            start = slot_i * self._slot + in_slot * entry_bytes
            dst_np[j * entry_bytes : (j + 1) * entry_bytes] = np.frombuffer(
                self._buf, dtype=np.uint8, count=entry_bytes, offset=start
            )
        return 0

    def get_last_err_msg(self):
        return "fake memfabric error detail"

    def uninitialize(self):
        self.uninitialized = True


def _fake_memfabric() -> types.ModuleType:
    module = types.ModuleType("memfabric_hybrid")
    module.offload = SimpleNamespace(Offload=Mock(return_value=_FakeOffloadEntity()))
    return module


def _default_parallel(**overrides):
    fields = dict(tp_size=4, tp_rank=0, pp_size=1, nnodes=1, dp_size=1, dp_rank=None)
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _OffloadHarness:
    """Isolate MemFabric, runtime configuration and the process-wide manager."""

    def __init__(
        self,
        parallel=None,
        chunked_prefill_size: int = 512,
        decode_max_bs: int = 64,
        decode_width: int = 1,
        joined_rank: int = 0,
        owners: list[int] | None = None,
        pool: EngramPoolConfig | None = None,
    ):
        self.module = _fake_memfabric()
        self.entity = self.module.offload.Offload.return_value
        self.entity.rank = joined_rank
        self.entity.owners = owners
        self.parallel = parallel or _default_parallel()
        self.schedule = SimpleNamespace(chunked_prefill_size=chunked_prefill_size)
        self.exec_ctx = SimpleNamespace(
            offload=SimpleNamespace(
                engram_config=EngramConfig(pool=pool or EngramPoolConfig())
            ),
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(max_bs=decode_max_bs)
                )
            ),
        )
        self.decode_width = decode_width
        self.npu = _FakeNpu()

    def __enter__(self):
        self._stack = contextlib.ExitStack()
        stack = self._stack
        stack.enter_context(patch.object(torch, "npu", self.npu, create=True))
        stack.enter_context(
            patch.object(
                torch.Tensor,
                "record_stream",
                lambda tensor, stream: self.npu.records.append((tensor, stream)),
            )
        )
        stack.enter_context(patch.object(engram_offload.atexit, "register"))
        stack.enter_context(
            patch.object(
                engram_offload,
                "max_speculative_num_draft_tokens",
                return_value=self.decode_width,
            )
        )
        stack.enter_context(patch.dict(sys.modules, {"memfabric_hybrid": self.module}))
        stack.enter_context(
            patch.object(engram_offload, "get_parallel", return_value=self.parallel)
        )
        stack.enter_context(
            patch.object(engram_offload, "get_schedule", return_value=self.schedule)
        )
        stack.enter_context(
            patch.object(engram_offload, "get_exec", return_value=self.exec_ctx)
        )
        stack.enter_context(
            patch.object(engram_offload, "_current_device_id", return_value=0)
        )
        stack.enter_context(patch.object(engram_offload, "_MANAGER", None))
        stack.enter_context(
            patch.object(engram_offload, "is_npu_arch22", return_value=False)
        )
        stack.enter_context(
            patch.dict(
                os.environ,
                {k: v for k, v in os.environ.items() if k != "ASCEND_MF_STORE_URL"},
                clear=True,
            )
        )
        return self

    def __exit__(self, *exc_info):
        self._stack.close()
        return False


def _open_manager(layout=_LAYOUT):
    return engram_offload.get_engram_offload_manager(layout)


def _write_all_chunks(entity, manager, table, src_u8: np.ndarray) -> None:
    """Populate every owner slot for full-table gather tests."""
    pool = np.frombuffer(entity._buf, dtype=np.uint8)
    for chunk_rank, pool_rank in enumerate(manager.owner_ranks):
        lo = chunk_rank * table.rows
        hi = min(lo + table.rows, table.num_embeddings)
        if lo >= hi:
            break
        start = pool_rank * manager.slot + table.block_offset
        n = (hi - lo) * table.entry_bytes
        pool[start : start + n] = src_u8.reshape(-1)[
            lo * table.entry_bytes : hi * table.entry_bytes
        ].reshape(-1)


def _make_backend(holder: nn.Module, layer_id: int = 5):
    backend = engram_offload.NpuEngramOffloadBackend(_LAYOUT, _HEAD_DIM, layer_id)
    backend.install_params(holder)
    return backend


class TestPoolOpenAndAddressing(CustomTestCase):
    def test_tables_share_one_registered_grid(self):
        with _OffloadHarness(joined_rank=1):
            manager = _open_manager()
            t0, t1 = manager.table(0), manager.table(1)
            self.assertEqual((t0.rows, t0.block_offset), (250, 0))
            self.assertEqual((t1.rows, t1.block_offset), (176, 250 * _HEAD_DIM))
            self.assertEqual(manager.slot, _SLOT_GIB)
            self.assertEqual(manager._entity._tables, [(_HEAD_DIM, 426)])


class TestPoolConfig(CustomTestCase):
    def test_pool_config_rejects_invalid_fields_and_topologies(self):
        for pool in (
            None,
            {"world_size": True},
            {"unknown": 1},
            {"world_size": -1},
            {"world_size": 8},
            {"contribute": "false"},
            {"contribute": False},
            {"timeout_seconds": 0},
            {"executor": "auto"},
            {"executor": True},
            {"store_url": "http://127.0.0.1:8500"},
            {"store_url": "tcp://127.0.0.1"},
        ):
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                EngramConfig.from_dict({"placement": "cpu", "pool": pool})
        for raw in (
            {"pool": {}},
            {"placement": "cpu", "replication": "per_node", "pool": {"world_size": 8}},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                EngramConfig.from_dict(raw)


class TestPoolCoords(CustomTestCase):
    @patch.object(engram_offload, "_GIB", 1 << 16)
    def test_explicit_pool_passes_membership_to_native_join(self):
        for tp_size, executor in ((4, "mte"), (8, "aicpu")):
            with (
                self.subTest(tp_size=tp_size),
                _OffloadHarness(
                    parallel=_default_parallel(tp_size=tp_size),
                    joined_rank=17,
                    owners=[3, 17],
                    pool=EngramPoolConfig.from_dict(
                        {
                            "store_url": "tcp://127.0.0.1:18500",
                            "world_size": 20,
                            "timeout_seconds": 90,
                            "executor": executor,
                        }
                    ),
                ) as h,
            ):
                manager = _open_manager()
                self.assertEqual((manager.world_size, manager.rank), (20, 17))
                self.assertEqual(manager.owner_index, 1)
                self.assertIs(manager._entity, h.module.offload.Offload.return_value)
                self.assertEqual(h.entity._config.store_url, "tcp://127.0.0.1:18500")
                self.assertEqual(h.entity._config.scene, _FakeScene.SHARED)
                self.assertEqual(
                    h.entity.joined_executor,
                    _FakeExecutor.AICPU if executor == "aicpu" else _FakeExecutor.MTE,
                )
                h.entity.join.assert_called_once_with(h.entity._config, True, 90)

    @patch.object(engram_offload, "_GIB", 1 << 16)
    def test_default_pool_counts_local_workers_without_assigning_ranks(self):
        for tp_size, nnodes, dp_size, world in ((8, 2, 2, 8), (32, 1, 1, 32)):
            with (
                self.subTest(world=world),
                _OffloadHarness(
                    parallel=_default_parallel(
                        tp_size=tp_size, nnodes=nnodes, dp_size=dp_size
                    ),
                    joined_rank=world - 1,
                ) as h,
            ):
                manager = _open_manager()
                self.assertEqual((manager.world_size, manager.rank), (world, world - 1))
                self.assertEqual(h.entity.join.call_args.args[0].world_size, world)
                self.assertEqual(h.entity._config.store_url, "tcp://127.0.0.1:8500")
                self.assertEqual(h.entity.joined_executor, _FakeExecutor.MTE)
                self.assertEqual(h.entity.join.call_args.args[2], 1800)
                manager.finish_load(0)
                h.entity.synchronize.assert_called_once_with("table/0")

    def test_cross_instance_consumer_reads_noncontiguous_owners(self):
        with (
            _OffloadHarness(
                joined_rank=1,
                owners=[4, 6],
                pool=EngramPoolConfig(
                    store_url="tcp://127.0.0.1:18500", world_size=8, contribute=False
                ),
            ),
            patch.object(engram_offload, "_GIB", 1 << 16),
        ):
            manager = _open_manager()
            self.assertIsNone(manager.owner_index)
            self.assertEqual(manager._entity._config.alloc_size, 0)
            for index, size in enumerate(_LAYOUT.num_embeddings):
                table = manager.table(index)
                src = (np.arange(size * _HEAD_DIM) % 251).astype(np.uint8)
                _write_all_chunks(manager._entity, manager, table, src)
                ids = torch.tensor([0, table.rows - 1, table.rows, size - 1])
                dst = torch.empty(ids.numel() * _HEAD_DIM, dtype=torch.uint8)
                self.assertEqual(
                    manager.entry_gather(
                        dst,
                        manager.encode_ids(ids, table),
                        torch.tensor(ids.numel(), dtype=torch.int32),
                        torch.device("cpu"),
                    ),
                    0,
                )
                np.testing.assert_array_equal(
                    dst.numpy().reshape(-1, _HEAD_DIM),
                    src.reshape(size, _HEAD_DIM)[ids.numpy()],
                )
            manager.finish_load(1)
            manager._entity.synchronize.assert_called_once_with("table/1")

    def test_owner_slice_uses_owner_index_instead_of_pool_rank(self):
        with (
            _OffloadHarness(
                joined_rank=6,
                owners=[4, 6],
                pool=EngramPoolConfig(
                    store_url="tcp://127.0.0.1:18500",
                    world_size=8,
                    contribute=True,
                ),
            ),
            patch.object(engram_offload, "_GIB", 1 << 16),
        ):
            backend = _make_backend(nn.Module())
            self.assertEqual(
                (backend._manager.rank, backend._manager.owner_index), (6, 1)
            )
            self.assertEqual((backend.rows, backend.row_start), (500, 500))

    def test_same_node_pp_fails_fast(self):
        with _OffloadHarness(parallel=_default_parallel(pp_size=2)):
            with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
                _open_manager()


class TestFailFastSurface(CustomTestCase):
    def test_a3_rejects_aicpu_before_join(self):
        with (
            _OffloadHarness(pool=EngramPoolConfig(executor="aicpu")) as h,
            patch.object(engram_offload, "is_npu_arch22", return_value=True),
        ):
            with self.assertRaisesRegex(
                ValueError, "A3 Engram pools use executor 'mte'"
            ):
                _open_manager()
            h.entity.join.assert_not_called()

    def test_join_and_load_sync_failures_are_propagated(self):
        with _OffloadHarness() as h:
            h.entity.join.side_effect = RuntimeError("pool join failed")
            with self.assertRaisesRegex(RuntimeError, "pool join failed"):
                _open_manager()
            self.assertTrue(h.entity.uninitialized)
        with _OffloadHarness() as h:
            manager = _open_manager()
            h.entity.synchronize.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "load synchronization failed"):
                manager.finish_load(0)

    def test_pool_allocation_errors_release_the_entity(self):
        for method, result, message in (
            ("initialize", -3, "fake memfabric error detail"),
            ("malloc", 0, "host DRAM"),
            ("register_entry_table", -1, "register_entry_table failed"),
        ):
            with self.subTest(method=method), _OffloadHarness() as h:
                with patch.object(h.entity, method, return_value=result):
                    with self.assertRaisesRegex(RuntimeError, message):
                        _open_manager()
                self.assertTrue(h.entity.uninitialized)

    def test_oversized_row_fails_fast(self):
        layout = EngramLayout(
            max_ngram_size=2,
            layer_ids=(0,),
            num_embeddings=(10,),
            primes=(((13, 17),),),
            n_heads=1,
            head_dim=engram_offload._MAX_ENTRY_BYTES + 1,
        )
        with _OffloadHarness(parallel=_default_parallel(tp_size=1)):
            with self.assertRaises(AssertionError) as cm:
                _open_manager(layout)
            self.assertIn("entry_gather limit", str(cm.exception))


class TestBackendLifecycle(CustomTestCase):
    def test_a3_loads_packed_codes_and_scales_directly_into_pool(self):
        with (
            _OffloadHarness(joined_rank=3),
            patch.object(engram_offload, "is_npu_arch22", return_value=True),
            patch.object(
                _FakeOffloadEntity,
                "get_mapped_pool",
                lambda entity: (ctypes.addressof(entity._buf), entity._slot),
                create=True,
            ),
        ):
            backend = engram_offload.NpuEngramOffloadBackend(
                _LAYOUT, _HEAD_DIM, 9, {"format": "int8_sym"}
            )
            holder = nn.Module()
            backend.install_params(holder)
            weight = (
                torch.arange(701 * _HEAD_DIM)
                .reshape(701, _HEAD_DIM)
                .to(torch.uint8)
                .view(torch.int8)
            )
            scales = (
                torch.arange(701 * (_HEAD_DIM // FP8_BLOCK_SIZE))
                .reshape(701, -1)
                .to(torch.uint8)
            )
            holder.weight.weight_loader(holder.weight, weight)
            holder.scale.weight_loader(holder.scale, scales)
            packed = backend._table.pool_weight
            self.assertTrue(
                torch.equal(packed[:173, :_HEAD_DIM], weight[528:].view(torch.uint8))
            )
            self.assertTrue(torch.equal(packed[:173, _HEAD_DIM:], scales[528:]))
            self.assertEqual(packed[173:].count_nonzero().item(), 0)
            backend.finish_load("a3")
            self.assertIsNone(backend._buffers)

    def test_a3_uses_mapped_lookup_without_staging_buffers(self):
        for storage in (None, {"format": "int8_sym"}):
            with (
                self.subTest(storage=storage),
                _OffloadHarness(
                    joined_rank=1,
                    owners=[4, 6],
                    pool=EngramPoolConfig(
                        store_url="tcp://127.0.0.1:18500",
                        world_size=8,
                        contribute=False,
                    ),
                ),
                patch.object(engram_offload, "is_npu_arch22", return_value=True),
            ):
                manager = _open_manager()
                manager._entity.get_mapped_pool = lambda: (0x280000000000, manager.slot)
                backend = engram_offload.NpuEngramOffloadBackend(
                    _LAYOUT, _HEAD_DIM, 9, storage
                )
                backend.install_params(nn.Module())
                backend.finish_load("a3")
                self.assertIsNone(backend._buffers)
                self.assertEqual(
                    backend._table.entry_bytes, _HEAD_DIM + _HEAD_DIM // FP8_BLOCK_SIZE
                )
                self.assertEqual(backend._scale.device.type, "meta")
                self.assertEqual(backend.rows, 0)
                expected = [
                    0x280000000000
                    + rank * manager.slot
                    + 500 * (_HEAD_DIM + _HEAD_DIM // FP8_BLOCK_SIZE)
                    for rank in (4, 6)
                ]
                self.assertEqual(backend._mapped_bases.tolist(), expected)
                ids = torch.zeros((2, _N_HASH_COLS), dtype=torch.int64)
                result = torch.empty((2, _N_HASH_COLS, _HEAD_DIM), dtype=torch.bfloat16)
                gather = Mock(return_value=result)
                embedding = SimpleNamespace(mapped_engram_gather=gather)
                with patch.dict(
                    sys.modules, {"sgl_kernel_npu.operators.embedding": embedding}
                ):
                    self.assertIs(backend.gather(ids), result)
                gather.assert_called_once_with(
                    backend._mapped_bases,
                    ids,
                    351,
                    701,
                    _HEAD_DIM,
                    FP8_BLOCK_SIZE,
                    storage is None,
                    impl="triton",
                )
                self.assertIsNone(backend._buffers)

    def test_capture_buffers_cover_prefill_and_speculative_decode(self):
        for width, tokens in [(1, 512), (5, 256 * 5)]:
            with (
                self.subTest(decode_width=width),
                _OffloadHarness(
                    joined_rank=1,
                    chunked_prefill_size=512,
                    decode_max_bs=256,
                    decode_width=width,
                ),
            ):
                backend = _make_backend(nn.Module())
                backend.finish_load("capture")
                buffers = backend._buffers
                self.assertEqual(buffers.capacity, tokens * _N_HASH_COLS)
                backend._manager._entity.register_memory.assert_not_called()
                backend.finish_load("capture")
                self.assertIs(backend._buffers, buffers)
                with patch.object(
                    engram_offload, "is_device_stream_capturing", return_value=True
                ):
                    self.assertIs(
                        backend._ensure_buffers(
                            tokens * _N_HASH_COLS, torch.device("cpu")
                        ),
                        buffers,
                    )

    def test_online_updates_rejected_without_pool_mutation(self):
        with _OffloadHarness(joined_rank=1):
            holder = nn.Module()
            backend = _make_backend(holder)
            weight = torch.zeros((_NUM_EMBEDDINGS, _HEAD_DIM), dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            scales = torch.full(
                (_NUM_EMBEDDINGS, _HEAD_DIM // FP8_BLOCK_SIZE), 127, dtype=torch.uint8
            )
            holder.weight.weight_loader(holder.weight, weight)
            holder.scale.weight_loader(holder.scale, scales)
            backend.finish_load("initial")
            before = backend._table.pool_weight.clone()
            for param, value in [(holder.weight, weight), (holder.scale, scales)]:
                with self.subTest(param=param.shape):
                    with self.assertRaisesRegex(RuntimeError, "online weight updates"):
                        param.weight_loader(param, value)
            self.assertTrue(torch.equal(before, backend._table.pool_weight))
            self.assertIn("Online weight updates", holder._derived_weight_cache_error)

    def test_malformed_checkpoint_shape_is_rejected(self):
        with _OffloadHarness(joined_rank=1):
            holder = nn.Module()
            _make_backend(holder)
            with self.assertRaisesRegex(ValueError, "does not match"):
                holder.weight.weight_loader(
                    holder.weight,
                    torch.zeros(
                        (_NUM_EMBEDDINGS - 1, _HEAD_DIM), dtype=torch.uint8
                    ).view(torch.float8_e4m3fn),
                )
            with self.assertRaisesRegex(ValueError, "scales"):
                holder.scale.weight_loader(
                    holder.scale,
                    torch.zeros(
                        (_NUM_EMBEDDINGS - 1, _HEAD_DIM // FP8_BLOCK_SIZE),
                        dtype=torch.uint8,
                    ),
                )

    def test_weight_loader_writes_pool_slice_and_zeroes_tail(self):
        # table 1: E=701 over 4 slots -> 176 rows/slot; rank 3 owns rows
        # [528, 701) = 173 rows; the last three pool rows must be zeroed.
        with _OffloadHarness(joined_rank=3):
            holder = nn.Module()
            backend = _make_backend(holder, layer_id=9)
            self.assertEqual((backend.rows, backend.row_start), (176, 528))
            self.assertEqual((holder.rows, holder.row_start), (176, 528))
            self.assertEqual(holder.weight.shape, (176, _HEAD_DIM))
            self.assertEqual(holder.weight.device.type, "meta")
            self.assertEqual(holder.scale.shape, (701, _HEAD_DIM // FP8_BLOCK_SIZE))
            full = np.array(
                [(r + j) % 251 for r in range(701) for j in range(_HEAD_DIM)],
                dtype=np.uint8,
            ).reshape(701, _HEAD_DIM)
            holder.weight.weight_loader(
                holder.weight, torch.from_numpy(full).view(torch.float8_e4m3fn)
            )
            staged = backend._table.pool_weight.numpy()
            np.testing.assert_array_equal(staged[:173], full[528:701])
            self.assertEqual(int(staged[173:].sum()), 0)

    def test_gather_before_finish_raises(self):
        with _OffloadHarness(joined_rank=1):
            holder = nn.Module()
            backend = _make_backend(holder)
            with self.assertRaises(AssertionError):
                backend.gather(torch.zeros(2, _N_HASH_COLS, dtype=torch.int64))


class TestEngramPrefetch(CustomTestCase):
    def _fixture(self, mode):
        ids = torch.arange(7, dtype=torch.int64)
        hashes = ids[:, None, None].expand(-1, 2, 1)
        hasher = Mock(return_value=hashes)
        layers = [
            (
                layer_id,
                SimpleNamespace(
                    layer_hash_index=i,
                    embed=SimpleNamespace(
                        _offload_backend=SimpleNamespace(supports_prefetch=True)
                    ),
                    embed_rows=Mock(side_effect=lambda ids, batch, cp: ids.float()),
                ),
            )
            for i, layer_id in enumerate((1, 14))
        ]
        batch = SimpleNamespace(
            forward_mode=mode,
            positions=torch.arange(7),
            req_pool_indices=torch.tensor([2, 5]),
            out_cache_loc=torch.ones(7, dtype=torch.int64),
            extend_seq_lens=torch.tensor([4, 3], dtype=torch.int32),
            extend_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            engram_history=torch.tensor([[3, 7], [11, 13]], dtype=torch.int32),
        )
        return ids, batch, hasher, layers

    def test_prefill_decode_share_hash_once_and_per_layer_events(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.DECODE):
            with self.subTest(mode=mode), _OffloadHarness() as h:
                ids, batch, hasher, layers = self._fixture(mode)
                runner = engram_offload.NpuEngramPrefetch.maybe_create(hasher, layers)
                pending = runner.prefetch(ids, batch)
                hasher.assert_called_once_with(ids, batch)
                self.assertEqual(len(h.npu.records), 4 if mode.is_decode() else 7)
                self.assertTrue(
                    all(stream is runner._stream for _, stream in h.npu.records)
                )
                if not mode.is_decode():
                    for (tensor, _), expected in zip(
                        h.npu.records[-3:],
                        (
                            batch.extend_seq_lens,
                            batch.extend_start_loc,
                            batch.engram_history,
                        ),
                    ):
                        self.assertIs(tensor, expected)
                # Preparing layer 14 does not make layer 1 wait for its event.
                first = pending.pop(1)
                second = pending.pop(14)
                torch.testing.assert_close(first.wait(), ids.float()[:, None])
                self.assertIs(h.npu.event_waits[-1][1], first.ready)
                self.assertFalse(
                    any(
                        stream is h.npu.current and event is second.ready
                        for stream, event in h.npu.event_waits
                    )
                )
                second.wait()
                self.assertIs(h.npu.event_waits[-1][1], second.ready)
                self.assertIs(h.npu.records[-1][1], h.npu.current)

    def test_chunked_prefill_then_decode_reuses_events(self):
        with _OffloadHarness() as h:
            ids, batch, hasher, layers = self._fixture(ForwardMode.EXTEND)
            runner = engram_offload.NpuEngramPrefetch.maybe_create(hasher, layers)
            events = tuple(h.npu.events)
            for mode in (ForwardMode.EXTEND, ForwardMode.MIXED, ForwardMode.DECODE):
                batch.forward_mode = mode
                batch.engram_history = None
                pending = runner.prefetch(ids, batch)
                for rows in pending.values():
                    rows.wait()
            self.assertEqual(hasher.call_count, 3)
            self.assertEqual(tuple(h.npu.events), events)

    def test_unsupported_modes_cp_and_empty_input_do_not_update_history(self):
        with _OffloadHarness() as h:
            ids, batch, hasher, layers = self._fixture(ForwardMode.EXTEND)
            runner = engram_offload.NpuEngramPrefetch.maybe_create(hasher, layers)
            for mode in (
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.DLLM_EXTEND,
                ForwardMode.IDLE,
                ForwardMode.PREBUILT,
            ):
                batch.forward_mode = mode
                self.assertIsNone(runner.prefetch(ids, batch))
            batch.forward_mode = ForwardMode.EXTEND
            self.assertIsNone(runner.prefetch(ids, batch, cp_active=True))
            self.assertIsNone(runner.prefetch(ids[:0], batch))
            hasher.assert_not_called()
            self.assertEqual(h.npu.records, [])
            self.assertEqual(h.npu.event_records, [])

    def test_failed_lookup_joins_partial_submission(self):
        with _OffloadHarness() as h:
            ids, batch, hasher, layers = self._fixture(ForwardMode.EXTEND)
            layers[1][1].embed_rows.side_effect = RuntimeError("lookup failed")
            runner = engram_offload.NpuEngramPrefetch.maybe_create(hasher, layers)
            with self.assertRaisesRegex(RuntimeError, "lookup failed"):
                runner.prefetch(ids, batch)
            self.assertEqual(h.npu.waits[-1], (h.npu.current, runner._stream))
            hasher.assert_called_once()


class TestGatherEquivalence(CustomTestCase):
    @patch.object(engram_offload, "_GIB", 1 << 16)
    def test_aicpu_pool_keeps_native_stream_across_callers_and_layers(self):
        with _OffloadHarness(pool=EngramPoolConfig(executor="aicpu")) as h:
            backends = []
            for layer_id in _LAYOUT.layer_ids:
                holder = nn.Module()
                backend = _make_backend(holder, layer_id)
                weight = torch.ones(backend._table.num_embeddings, _HEAD_DIM).to(
                    torch.float8_e4m3fn
                )
                _write_all_chunks(
                    h.entity,
                    backend._manager,
                    backend._table,
                    weight.view(torch.uint8).numpy(),
                )
                holder.scale.data.view(torch.uint8).fill_(127)
                backend.finish_load(str(layer_id))
                self.assertTrue(backend.supports_prefetch)
                backends.append(backend)
            self.assertEqual(len(h.npu.streams), 1)
            io_stream = h.npu.streams[0]
            # Inline prefill, decode producer, and graph capture callers differ.
            callers = [h.npu.current, h.npu.Stream(), h.npu.Stream(), h.npu.current]
            ids = torch.zeros((2, _N_HASH_COLS), dtype=torch.int64)
            for caller in callers:
                with h.npu.stream(caller):
                    for backend in backends:
                        rows = backend.gather(ids)
                        torch.testing.assert_close(rows, torch.ones_like(rows))
                        self.assertEqual(
                            h.npu.waits[-2:], [(io_stream, caller), (caller, io_stream)]
                        )
                        self.assertIs(h.npu.records[-2][0], ids)
                        self.assertIs(h.npu.records[-2][1], io_stream)
                        self.assertIs(h.npu.records[-1][0], rows)
                        self.assertIs(h.npu.records[-1][1], caller)
            self.assertEqual(h.entity.execution_streams, [io_stream] * 8)
            # On failure, the caller still joins already submitted I/O work.
            with patch.object(h.entity, "entry_gather", return_value=-7):
                with self.assertRaisesRegex(RuntimeError, "code -7"):
                    backends[0].gather(ids)
            self.assertEqual(h.npu.waits[-1], (h.npu.current, io_stream))

    def test_aicpu_stream_is_not_first_created_during_capture(self):
        with _OffloadHarness(pool=EngramPoolConfig(executor="aicpu")):
            manager = _open_manager()
            with patch.object(
                engram_offload, "is_device_stream_capturing", return_value=True
            ):
                with self.assertRaisesRegex(RuntimeError, "stream must be created"):
                    manager.lookup_stream(torch.device("cpu"))
            self.assertIsNone(manager._lookup_stream)

    @patch.object(engram_offload, "_GIB", 1 << 16)
    def test_aicpu_registered_buffers_reused_for_oversized_eager_gather(self):
        with _OffloadHarness(
            joined_rank=1,
            owners=[4, 6],
            chunked_prefill_size=2,
            decode_max_bs=1,
            pool=EngramPoolConfig(
                store_url="tcp://127.0.0.1:18500",
                world_size=8,
                contribute=False,
                executor="aicpu",
            ),
        ) as h:
            backend = engram_offload.NpuEngramOffloadBackend(
                _LAYOUT, _HEAD_DIM, 5, {"format": "int8_sym"}
            )
            holder = nn.Module()
            backend.install_params(holder)
            self.assertEqual(h.entity._config.alloc_size, 0)
            weight = (
                torch.arange(_NUM_EMBEDDINGS * _HEAD_DIM, dtype=torch.int32)
                .reshape(_NUM_EMBEDDINGS, _HEAD_DIM)
                .to(torch.int8)
            )
            _write_all_chunks(
                h.entity, backend._manager, backend._table, weight.numpy()
            )
            holder.scale.data.view(torch.uint8).fill_(127)
            backend.finish_load("aicpu")
            buffers = backend._buffers
            h.entity.register_memory.assert_called_once_with(
                buffers.staging.data_ptr(), buffers.staging.numel()
            )
            ids = torch.tensor(
                [[0, 249, 250, 999], [500, 501, 749, 750], [17, 18, 19, 20]]
            )
            for request in (ids[:2], ids.flip(0)[:2], ids, ids):
                torch.testing.assert_close(
                    backend.gather(request),
                    weight[request].to(torch.bfloat16),
                    rtol=0,
                    atol=0,
                )
            self.assertIs(backend._buffers, buffers)
            self.assertEqual(h.entity.register_memory.call_count, 1)
            with patch.object(
                engram_offload, "is_device_stream_capturing", return_value=True
            ):
                with self.assertRaisesRegex(RuntimeError, "undersized"):
                    backend.gather(ids)
            registered = backend._manager._registered_buffers
            self.assertIs(registered[0], buffers.staging)
            with patch.object(
                h.entity,
                "uninitialize",
                side_effect=lambda: self.assertTrue(registered),
            ):
                backend._manager.uninitialize()
            self.assertEqual(registered, [])

    def test_aicpu_registration_failure_and_first_capture(self):
        with _OffloadHarness(
            chunked_prefill_size=0,
            decode_max_bs=0,
            pool=EngramPoolConfig(executor="aicpu"),
        ) as h:
            backend = _make_backend(nn.Module())
            backend.finish_load("aicpu")
            with patch.object(
                engram_offload, "is_device_stream_capturing", return_value=True
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "registered before graph capture"
                ):
                    backend._ensure_buffers(4, torch.device("cpu"))
            h.entity.register_memory.assert_not_called()
            h.entity.register_memory.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "register_memory failed"):
                backend._ensure_buffers(4, torch.device("cpu"))
            self.assertIsNone(backend._buffers)
            self.assertEqual(len(backend._manager._registered_buffers), 1)

    def test_int8_codes_use_modelslim_format_without_fp8_conversion(self):
        with _OffloadHarness(joined_rank=1):
            storage = {"format": "int8_sym"}
            backend = engram_offload.NpuEngramOffloadBackend(
                _LAYOUT, _HEAD_DIM, 5, storage
            )
            holder = nn.Module()
            backend.install_params(holder)
            weight = torch.randint(
                -128, 128, (_NUM_EMBEDDINGS, _HEAD_DIM), dtype=torch.int8
            )
            scale = torch.full(
                (_NUM_EMBEDDINGS, _HEAD_DIM // FP8_BLOCK_SIZE), 127, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
            _write_all_chunks(
                backend._manager._entity,
                backend._manager,
                backend._table,
                weight.view(torch.uint8).numpy(),
            )
            backend._load_weight_rows(holder.weight, weight)
            backend._load_scale_rows(holder.scale, scale)
            backend.finish_load("int8")
            ids = torch.tensor(
                [[0, 249, 250, 999], [500, 501, 749, 750]], dtype=torch.int64
            )
            self.assertEqual(holder.weight.dtype, torch.int8)
            torch.testing.assert_close(
                backend.gather(ids), weight[ids].to(torch.bfloat16), rtol=0, atol=0
            )

    def test_gather_matches_device_path_bitwise(self):
        with _OffloadHarness(joined_rank=1):
            holder = nn.Module()
            backend = _make_backend(holder)
            gen = torch.Generator().manual_seed(7)
            # e4m3fn has exactly two NaN encodings (0x7F / 0xFF); keep them out
            # so torch.equal's element-wise == stays meaningful
            full_u8 = torch.randint(
                0, 256, (_NUM_EMBEDDINGS, _HEAD_DIM), dtype=torch.uint8, generator=gen
            )
            full_u8[full_u8 == 0x7F] = 0
            full_u8[full_u8 == 0xFF] = 0
            full = full_u8.view(torch.float8_e4m3fn)
            full_scale = torch.randint(
                0,
                256,
                (_NUM_EMBEDDINGS, _HEAD_DIM // FP8_BLOCK_SIZE),
                dtype=torch.uint8,
                generator=gen,
            ).view(torch.float8_e8m0fnu)
            holder.weight.weight_loader(holder.weight, full)
            holder.scale.weight_loader(holder.scale, full_scale)
            backend.finish_load("layer 5")
            # fill every rank's chunk so the gather can serve arbitrary ids
            _write_all_chunks(
                backend._manager._entity,
                backend._manager,
                backend._table,
                full.view(torch.uint8).numpy(),
            )

            ids = torch.randint(0, _NUM_EMBEDDINGS, (17, _N_HASH_COLS), generator=gen)
            out = backend.gather(ids)
            self.assertEqual(out.shape, (17, _N_HASH_COLS, _HEAD_DIM))
            self.assertEqual(out.dtype, torch.bfloat16)

            # same bytes through the device-resident path's torch branch
            with (
                patch.object(
                    engram_mod, "resolve_engram_config", return_value=EngramConfig()
                ),
                patch.object(engram_mod, "_needs_fp8_byte_view", return_value=True),
                patch.object(
                    engram_mod,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_size=1, tp_rank=0),
                ),
            ):
                resident = EngramEmbedding(
                    _NUM_EMBEDDINGS, _HEAD_DIM, 5, column_bounds=(0, _NUM_EMBEDDINGS)
                )
                resident.weight.data.copy_(full)
                resident.scale.data.copy_(full_scale)
                device_path = resident._owned_rows(ids)
            self.assertTrue(torch.equal(out, device_path))

    def test_oversized_gather_preserves_capture_buffers(self):
        with _OffloadHarness(joined_rank=1):
            backend = _make_backend(nn.Module())
            backend.finish_load("layer 5")
            buffers = backend._buffers
            ids = torch.zeros((600, _N_HASH_COLS), dtype=torch.int64)
            with patch.object(
                engram_offload, "is_device_stream_capturing", return_value=True
            ):
                with self.assertRaisesRegex(RuntimeError, "undersized"):
                    backend.gather(ids)
            out = backend.gather(ids)
            self.assertEqual(out.shape, (600, _N_HASH_COLS, _HEAD_DIM))
            self.assertIs(backend._buffers, buffers)

    def test_empty_batch_skips_gather_and_sizing(self):
        with _OffloadHarness(joined_rank=1, chunked_prefill_size=0, decode_max_bs=0):
            holder = nn.Module()
            backend = _make_backend(holder)
            backend.finish_load("layer 5")
            self.assertIsNone(backend._buffers)
            out = backend.gather(torch.empty(0, _N_HASH_COLS, dtype=torch.int64))
            self.assertEqual(out.shape, (0, _N_HASH_COLS, _HEAD_DIM))
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertIsNone(backend._buffers)


def _patch_engram_config(config: EngramConfig):
    """Select the layer configuration without argument resolution."""
    return patch.object(engram_mod, "resolve_engram_config", return_value=config)


@contextlib.contextmanager
def _routing_patches(config, is_arch35: bool):
    """Patch NPU detection while constructing CPU modules."""
    with contextlib.ExitStack() as stack:
        for cm in (
            _patch_engram_config(config),
            patch.object(engram_mod, "is_npu", return_value=True),
            patch.object(
                engram_mod.torch,
                "npu",
                SimpleNamespace(get_device_name=lambda: "Ascend910B"),
                create=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=is_arch35,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch22",
                return_value=False,
            ),
            patch.object(
                engram_mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=2, tp_rank=1),
            ),
        ):
            stack.enter_context(cm)
        yield


class TestPlacementRouting(CustomTestCase):
    def test_mxfp4_offload_rejected_before_pool_allocation(self):
        config = EngramConfig(placement=EngramPlacement.CPU)
        with (
            _OffloadHarness(joined_rank=1),
            _routing_patches(config, is_arch35=True),
        ):
            with self.assertRaisesRegex(ValueError, "MXFP4"):
                EngramEmbedding(
                    _NUM_EMBEDDINGS,
                    _HEAD_DIM,
                    5,
                    column_bounds=(0, _NUM_EMBEDDINGS),
                    mxfp4=True,
                    layout=_LAYOUT,
                )
            self.assertIsNone(engram_offload._MANAGER)

    def test_a3_int8_host_placement_uses_mapped_pool(self):
        config = EngramConfig(
            placement=EngramPlacement.CPU, replication=EngramReplication.PER_NODE
        )
        storage = {
            "format": "int8_sym",
            "weight_dtype": "I8",
            "layout": "row_major",
            "group_size": FP8_BLOCK_SIZE,
            "axis": 1,
            "scale_suffix": "scale",
            "scale_dtype": "F8_E8M0",
            "weight_shape": [_NUM_EMBEDDINGS, _HEAD_DIM],
            "scale_shape": [_NUM_EMBEDDINGS, _HEAD_DIM // FP8_BLOCK_SIZE],
        }
        with (
            _OffloadHarness(joined_rank=1),
            _routing_patches(config, is_arch35=False),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch22",
                return_value=True,
            ),
            patch.object(engram_offload, "is_npu_arch22", return_value=True),
            patch.object(
                _FakeOffloadEntity,
                "get_mapped_pool",
                lambda entity: (ctypes.addressof(entity._buf), entity._slot),
                create=True,
            ),
        ):
            embed = EngramEmbedding(
                _NUM_EMBEDDINGS,
                _HEAD_DIM,
                5,
                column_bounds=(0, _NUM_EMBEDDINGS),
                layout=_LAYOUT,
                storage=storage,
            )
            self.assertEqual(embed.weight.dtype, torch.int8)
            self.assertEqual(embed.weight.device.type, "meta")
            self.assertEqual(embed.scale.device.type, "meta")
            self.assertIsNotNone(embed._offload_backend._mapped_bases)
        # Keep the existing A5 INT8 host-placement rejection; its FP8 staged
        # entry_gather path is covered separately by the equivalence tests.
        with (
            _OffloadHarness(joined_rank=1),
            _routing_patches(config, is_arch35=True),
            self.assertRaisesRegex(ValueError, "device-local table shards"),
        ):
            EngramEmbedding(
                _NUM_EMBEDDINGS,
                _HEAD_DIM,
                5,
                column_bounds=(0, _NUM_EMBEDDINGS),
                layout=_LAYOUT,
                storage=storage,
            )

    def test_multinode_npu_replication_config_is_accepted(self):
        from sglang.srt.arg_groups import deepseek_v4_hook as hook

        cfg = SimpleNamespace(
            engram_config={"placement": "cpu", "replication": "per_node"},
            nnodes=2,
        )
        with (
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(
                hook,
                "model_config_of",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="deepseek_v41")
                ),
            ),
            patch.object(hook, "is_npu", return_value=True),
            patch.object(hook, "declare_resolution") as declared,
        ):
            hook._resolve_engram_config(object())
        self.assertEqual(
            declared.call_args.kwargs["engram_config"].replication, "per_node"
        )
        self.assertEqual(
            declared.call_args.kwargs["engram_config"].pool, EngramPoolConfig()
        )
        with (
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(
                hook,
                "model_config_of",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="deepseek_v41")
                ),
            ),
            patch.object(hook, "is_npu", return_value=False),
            self.assertRaisesRegex(ValueError, "TP group on one node"),
        ):
            hook._resolve_engram_config(object())

    def test_gpu_placement_keeps_device_tables(self):
        with _OffloadHarness(joined_rank=1):
            with _routing_patches(EngramConfig(), is_arch35=True):
                embed = EngramEmbedding(
                    _NUM_EMBEDDINGS,
                    _HEAD_DIM,
                    5,
                    column_bounds=(0, _NUM_EMBEDDINGS),
                )
                self.assertIsNone(embed._offload_backend)
                self.assertIsNone(embed.host_table)

    def test_cpu_placement_engages_offload_backend(self):
        for replication in (EngramReplication.NONE, EngramReplication.PER_NODE):
            config = EngramConfig(
                placement=EngramPlacement.CPU, replication=replication
            )
            with (
                self.subTest(replication=replication),
                _OffloadHarness(joined_rank=1),
                _routing_patches(config, is_arch35=False),
            ):
                embed = EngramEmbedding(
                    _NUM_EMBEDDINGS,
                    _HEAD_DIM,
                    5,
                    column_bounds=(0, _NUM_EMBEDDINGS),
                    layout=_LAYOUT,
                )
                self.assertIsNotNone(embed._offload_backend)
                self.assertIsNone(embed.host_table)
                self.assertEqual(embed.weight.device.type, "meta")
                self.assertEqual((embed.rows, embed.row_start), (250, 250))


if __name__ == "__main__":
    unittest.main()
