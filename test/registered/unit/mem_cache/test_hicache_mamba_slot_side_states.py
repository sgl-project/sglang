"""HiCache: a Mamba slot's registered side states must survive the host round trip.

`MambaPool.register_slot_state` attaches state that lives in the same physical
checkpoint slot as conv/temporal but is neither per-layer nor part of
`mamba_cache` (Qwen4-Exp registers a PLE short-conv window and a PLE N-gram
token history this way). Every other mover of a slot carries it -- `copy_from`,
`clear_slots`, `get_cpu_copy`/`load_cpu_copy`, and the RDMA registration in
`_iter_transfer_state_entries`. Before this test the HiCache host tier did not,
so a slot restored from host kept whatever the previous occupant left in those
rows and the model conditioned on another request's tokens.

The copy kernels are CUDA-only, so the two conv/temporal helpers are stubbed and
the side-state legs are exercised at their real call sites on CPU tensors.
"""

import ctypes
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 2
NUM_DEVICE_SLOTS = 4
NUM_HOST_SLOTS = 4
CONV_SHAPE = (3, 2)
TEMPORAL_SHAPE = (2, 2)
SIDE_CONV_SHAPE = (5, 3)
NGRAM_WIDTH = 2


class _RegisteredSideState:
    """Stands in for ple_state_pool.ShortConvPool / NGramPool: the only thing the
    host pool may assume is the transfer-entry protocol, whose tensors carry the
    slot on axis 0."""

    def __init__(self, name, tensor):
        self.name = name
        self.tensor = tensor

    def iter_transfer_state_entries(self):
        yield self.name, self.tensor, None, 0


def _make_pools(with_side_state: bool):
    conv = [
        torch.zeros((NUM_LAYERS, NUM_DEVICE_SLOTS) + CONV_SHAPE, dtype=torch.bfloat16)
    ]
    temporal = torch.zeros(
        (NUM_LAYERS, NUM_DEVICE_SLOTS) + TEMPORAL_SHAPE, dtype=torch.bfloat16
    )
    siblings = ()
    if with_side_state:
        siblings = (
            _RegisteredSideState(
                "ple_short_conv",
                torch.zeros(
                    (NUM_DEVICE_SLOTS,) + SIDE_CONV_SHAPE, dtype=torch.bfloat16
                ),
            ),
            _RegisteredSideState(
                "ple_ngram",
                torch.zeros((NUM_DEVICE_SLOTS, NGRAM_WIDTH), dtype=torch.int64),
            ),
        )
    device_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(conv=conv, temporal=temporal),
        num_mamba_layers=NUM_LAYERS,
        size=NUM_DEVICE_SLOTS,
        device="cpu",
        _slot_siblings=siblings,
    )

    host = MambaPoolHost.__new__(MambaPoolHost)
    host.device_pool = device_pool
    host.buffer_info = MambaStateBufferInfo(
        temporal=device_pool.mamba_cache.temporal,
        conv=tuple(device_pool.mamba_cache.conv),
    )
    host.page_size = 1
    host.layout = "page_first"
    host.device = "cpu"
    host.pin_memory = False
    host.num_mamba_layers = NUM_LAYERS
    host.size = NUM_HOST_SLOTS
    host.conv_state_shapes = [c.shape[2:] for c in conv]
    host.temporal_state_shape = temporal.shape[2:]
    host.temporal_state_elem_size = int(temporal[0, 0].numel())
    host.conv_state_elem_sizes = [int(c[0, 0].numel()) for c in conv]
    host.conv_dtype = conv[0].dtype
    host.temporal_dtype = temporal.dtype
    host.dtype = host.conv_dtype
    host.slot_state_device_tensors = [
        state
        for sibling in device_pool._slot_siblings
        for _, state, _, _ in sibling.iter_transfer_state_entries()
    ]
    host.slot_state_buffers = [
        torch.zeros((NUM_HOST_SLOTS,) + tuple(state.shape[1:]), dtype=state.dtype)
        for state in host.slot_state_device_tensors
    ]
    host.temporal_buffer = torch.zeros(
        (NUM_HOST_SLOTS, NUM_LAYERS, 1) + TEMPORAL_SHAPE, dtype=temporal.dtype
    )
    host.conv_buffer = [
        torch.zeros((NUM_HOST_SLOTS, NUM_LAYERS, 1) + CONV_SHAPE, dtype=conv[0].dtype)
    ]
    host._init_write_back_staging_buffers()
    # The kernel path takes raw device pointers; the stubbed copies never
    # dereference them, but the real methods read the attributes.
    host.temporal_device_ptrs = torch.zeros(NUM_LAYERS, dtype=torch.uint64)
    host.conv_device_ptrs = [torch.zeros(NUM_LAYERS, dtype=torch.uint64) for _ in conv]
    host.size_per_token = host.get_size_per_token()
    return host, device_pool


def _stub_conv_and_temporal_copies():
    """The conv/temporal legs are CUDA kernels; this test is about the side state."""
    return (
        mock.patch.object(
            MambaPoolHost, "_copy_tensor_pf_lf", staticmethod(lambda **kw: None)
        ),
        mock.patch.object(
            MambaPoolHost,
            "_copy_tensor_all_layers_lf_pf",
            staticmethod(lambda **kw: None),
        ),
    )


class _InMemoryMooncakeClient:
    """The Mooncake binding's zero-copy calls over a dict."""

    def __init__(self):
        self.objects = {}

    def setup(self, *args, **kwargs):
        return 0

    def register_buffer(self, ptr, size):
        return 0

    def put(self, key, value, *args):
        self.objects[key] = value
        return 0

    def is_exist(self, key):
        return int(key in self.objects)

    def get(self, key):
        return self.objects.get(key)

    def batch_is_exist(self, keys):
        return [self.is_exist(key) for key in keys]

    def batch_put_from(self, keys, ptrs, sizes, *args):
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            self.objects[key] = ctypes.string_at(int(ptr), int(size))
        return [0] * len(keys)

    def batch_get_into(self, keys, ptrs, sizes):
        read = []
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            value = self.objects.get(key)
            if value is not None:
                ctypes.memmove(int(ptr), value, int(size))
            read.append(-1 if value is None else len(value))
        return read


def _make_mooncake_store(client):
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=None,
        extra_config={
            "master_server_address": "127.0.0.1:50051",
            "check_server": False,
        },
    )
    with mock.patch.object(
        MooncakeStore, "_import_mooncake_store", return_value=lambda: client
    ):
        return MooncakeStore(config)


class TestHiCacheMambaSlotSideStates(CustomTestCase):
    def test_size_per_token_accounts_for_side_state(self):
        with_side, _ = _make_pools(True)
        without_side, _ = _make_pools(False)
        side_bytes = (
            SIDE_CONV_SHAPE[0] * SIDE_CONV_SHAPE[1] * 2  # bfloat16
            + NGRAM_WIDTH * 8  # int64
        )
        self.assertEqual(
            with_side.get_size_per_token(),
            without_side.get_size_per_token() + side_bytes,
        )

    def test_side_state_survives_the_host_round_trip(self):
        host, device_pool = _make_pools(True)
        short_conv, ngram = (s.tensor for s in device_pool._slot_siblings)

        checkpoint_slot = torch.tensor([1])
        host_slot = torch.tensor([2])
        other_slot = torch.tensor([3])

        short_conv[checkpoint_slot] = 1.5
        ngram[checkpoint_slot] = torch.tensor([[11, 321]])
        # Another request owned the destination slot before the restore.
        short_conv[other_slot] = -7.0
        ngram[other_slot] = torch.tensor([[310, 279]])

        pf_lf, lf_pf = _stub_conv_and_temporal_copies()
        with pf_lf, lf_pf:
            host.backup_from_device_all_layer(
                device_pool, host_slot, checkpoint_slot, "direct"
            )
            host.load_to_device_per_layer(
                device_pool, host_slot, other_slot, 0, "direct"
            )

        self.assertTrue(
            torch.equal(short_conv[other_slot], short_conv[checkpoint_slot]),
            "the restored slot kept the previous occupant's PLE conv window",
        )
        self.assertEqual(
            ngram[other_slot].tolist(),
            [[11, 321]],
            "the restored slot kept the previous occupant's N-gram history",
        )

    def test_data_page_carries_side_state(self):
        """The L3 page is the same payload: what RAM carries, disk must carry."""
        host, device_pool = _make_pools(True)
        short_conv_host, ngram_host = host.slot_state_buffers
        short_conv_host[1] = 2.25
        ngram_host[1] = torch.tensor([7, 9])

        page = host.get_data_page(1)
        self.assertEqual(page.numel(), host.page_size * host.size_per_token)

        short_conv_host[1] = 0
        ngram_host[1] = 0
        host.set_from_flat_data_page(1, page)
        self.assertTrue(torch.all(short_conv_host[1] == 2.25))
        self.assertEqual(ngram_host[1].tolist(), [7, 9])

    def test_mooncake_round_trip_carries_side_state(self):
        host, _ = _make_pools(True)
        client = _InMemoryMooncakeClient()
        store = _make_mooncake_store(client)
        store.register_mem_host_pool_v2(host, PoolName.MAMBA)
        buffers = host.get_hybrid_pool_buffer()
        for value, buffer in enumerate(buffers, start=1):
            buffer[1] = value

        def page(slot):
            return PoolTransfer(
                name=PoolName.MAMBA, keys=["page"], host_indices=torch.tensor([slot])
            )

        self.assertEqual(store.batch_set_v2([page(1)]), {PoolName.MAMBA: [True]})
        self.assertEqual(store.batch_get_v2([page(3)]), {PoolName.MAMBA: [True]})
        for buffer in buffers:
            self.assertTrue(torch.equal(buffer[3], buffer[1]))
            self.assertFalse(buffer[[0, 2]].any())

        # A page missing any one state is a miss: a restore must not mix requests.
        client.objects.pop(next(key for key in client.objects if "side_1" in key))
        self.assertEqual(store.batch_get_v2([page(2)]), {PoolName.MAMBA: [False]})

    def test_short_page_is_refused_rather_than_half_applied(self):
        host, _ = _make_pools(True)
        short = torch.zeros(host.size_per_token - 1, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            host.set_from_flat_data_page(0, short)


class TestSlotStateTransferKernelRouting(CustomTestCase):
    def test_cpu_states_keep_the_blocking_copy(self):
        host, device_pool = _make_pools(True)
        short_conv = device_pool._slot_siblings[0].tensor
        short_conv[1] = 5.0
        host._init_slot_state_device_ptrs()
        host._transfer_slot_states(
            torch.tensor([2]), torch.tensor([1]), to_device=False
        )
        self.assertEqual(
            host.slot_state_device_ptrs, [None] * len(host.slot_state_buffers)
        )
        self.assertTrue(torch.equal(host.slot_state_buffers[0][2], short_conv[1]))


if __name__ == "__main__":
    unittest.main()
