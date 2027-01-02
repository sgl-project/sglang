"""FP4 KV block scales must travel with the KV they describe: PD transfer
registration and the cpu_tensor retraction backup."""

import unittest
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.device_pool_info import KVScaleLayout
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MHATokenToKVPoolMXFP8
from sglang.srt.mem_cache.static_kv_storage import (
    StaticKVStorage,
    has_per_token_kv_scales,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SLOTS, PAGE, LAYERS, ROW, SCALE_ROW = 64, 4, 2, 8, 2


def _pool(scales: bool = True, chunk_size: int = 3) -> MHATokenToKVPool:
    """A plain MHA pool with FP4-style per-token scale rows; only the buffers
    get/load_cpu_copy and the PD registration read are set up."""
    pool = object.__new__(MHATokenToKVPool)
    pool.layer_num = LAYERS
    pool.start_layer = 0
    pool.page_size = PAGE
    pool.use_hnd = False
    pool.cpu_offloading_chunk_size = chunk_size
    pool.kv_cache_layout = "nhd"
    pool.head_num, pool.head_dim, pool.v_head_dim, pool.row_dim = 1, ROW, ROW, ROW
    pool.store_dtype, pool.device = torch.uint8, "cpu"
    pool.k_data_ptrs = pool.v_data_ptrs = None
    pool.k_buffer = [torch.zeros(SLOTS, ROW, dtype=torch.uint8) for _ in range(LAYERS)]
    pool.v_buffer = [torch.zeros(SLOTS, ROW, dtype=torch.uint8) for _ in range(LAYERS)]
    pool.k_scale_buffer = pool.v_scale_buffer = None
    if scales:
        pool.k_scale_buffer = [
            torch.zeros(SLOTS, SCALE_ROW, dtype=torch.uint8) for _ in range(LAYERS)
        ]
        pool.v_scale_buffer = [
            torch.zeros(SLOTS, SCALE_ROW, dtype=torch.uint8) for _ in range(LAYERS)
        ]
    return pool


def _as(cls, pool):
    """The same buffers under another pool class."""
    other = object.__new__(cls)
    other.__dict__.update(pool.__dict__)
    return other


class _ModelSlimLikePool(MHATokenToKVPool):
    """Like NPUMHATokenToKVPool for ModelSlim MXFP8: the base scale buffers are
    set, but _mha_buffer_info() reports the ModelSlim layout."""

    def _mha_buffer_info(self):
        info = super()._mha_buffer_info()
        scales = msgspec.structs.replace(
            info.scales, layout=KVScaleLayout.MXFP8_MODELSLIM_K_DYNAMIC_V_PER_CHANNEL
        )
        return msgspec.structs.replace(info, scales=scales)


def _static_storage(pool) -> StaticKVStorage:
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(None, allocator)


def _fill(pool, slots):
    """A different value for every (buffer kind, layer, token)."""
    tok = torch.arange(len(slots), dtype=torch.uint8)
    for layer in range(LAYERS):
        pool.k_buffer[layer][slots] = (tok + 10 * layer + 1)[:, None]
        pool.v_buffer[layer][slots] = (tok + 10 * layer + 101)[:, None]
        if pool.k_scale_buffer is not None:
            pool.k_scale_buffer[layer][slots] = (tok + 10 * layer + 51)[:, None]
            pool.v_scale_buffer[layer][slots] = (tok + 10 * layer + 151)[:, None]


class TestFP4KVScales(CustomTestCase):
    def test_pd_registers_block_scales_in_k_then_v_layer_order(self):
        pool = _pool()
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, _static_storage(pool))

        self.assertEqual(kv_args.state_types.count(StateType.BLOCK_SCALE), 1)
        i = kv_args.state_types.index(StateType.BLOCK_SCALE)
        tensors = pool.k_scale_buffer + pool.v_scale_buffer
        self.assertEqual(kv_args.state_data_ptrs[i], [t.data_ptr() for t in tensors])
        self.assertEqual(kv_args.state_data_lens[i], [t.nbytes for t in tensors])
        self.assertEqual(kv_args.state_item_lens[i], [SCALE_ROW * PAGE] * len(tensors))

    def test_unquantized_pool_registers_no_block_scales(self):
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, _static_storage(_pool(scales=False)))
        self.assertNotIn(StateType.BLOCK_SCALE, kv_args.state_types)

    def test_retraction_restores_scales_across_chunks(self):
        # 7 tokens with chunk size 3: two full chunks and a 1-token tail.
        pool = _pool(chunk_size=3)
        old = torch.tensor([4, 5, 6, 7, 20, 21, 22])
        new = torch.tensor([40, 41, 42, 43, 12, 13, 14])
        _fill(pool, old)
        expected = _pool(chunk_size=3)
        _fill(expected, new)
        for buf in pool.k_scale_buffer + pool.v_scale_buffer:
            buf[new] = 255  # left by the previous owner of the new slots

        pool.load_cpu_copy(pool.get_cpu_copy(old), new)

        for name in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            for layer in range(LAYERS):
                got = getattr(pool, name)[layer][new]
                want = getattr(expected, name)[layer][new]
                self.assertTrue(torch.equal(got, want), f"{name}[{layer}]")

    def test_unquantized_round_trip_unchanged(self):
        pool = _pool(scales=False)
        old, new = torch.tensor([1, 2, 3, 4]), torch.tensor([30, 31, 32, 33])
        _fill(pool, old)
        backup = pool.get_cpu_copy(old)
        self.assertTrue(all(len(entry) == 2 for layer in backup for entry in layer))
        pool.load_cpu_copy(backup, new)
        for layer in range(LAYERS):
            self.assertTrue(
                torch.equal(pool.k_buffer[layer][new], pool.k_buffer[layer][old])
            )

    def test_default_retraction_backup_avoids_host_pool_for_fp4_scales(self):
        # The MHA host pool rejects per-token scales, so an FP4 pool must
        # resolve to the cpu_tensor backup.
        self.assertTrue(has_per_token_kv_scales(_pool()))
        self.assertFalse(has_per_token_kv_scales(_pool(scales=False)))


class TestRetractionBackupScaleCheck(CustomTestCase):
    """Only the TOKEN scale layout, which the MHA host pool rejects, may force
    the cpu_tensor retraction backup."""

    def test_modelslim_mxfp8_keeps_host_pool(self):
        # The base scale buffers report TOKEN for this pool; reading them moved
        # NPU ModelSlim decode to cpu_tensor, whose copy drops the K scales.
        self.assertFalse(has_per_token_kv_scales(_as(_ModelSlimLikePool, _pool())))


class _WrappingRouter:
    """A router that sends every layer to one wrapped token KV view."""

    def __init__(self, view):
        self._view = view

    def wrapped_view(self):
        return self._view

    def sub_pool(self, name):
        return None


class _HybridLikePool:
    """Like HybridLinearKVPool: one MHA view for the attention layers, beside
    recurrent state."""

    def __init__(self, full_kv_pool):
        self.full_kv_pool = full_kv_pool
        self.layer_router = _WrappingRouter(full_kv_pool)

    def get_state_buf_infos(self):
        return [], [], []

    def get_state_layer_ids(self):
        return []


class TestPDScaleChecks(CustomTestCase):
    def test_pd_rejects_fp4_draft_scales(self):
        """A draft pool's FP4 KV is sent without its scales; PD must refuse."""
        with self.assertRaisesRegex(ValueError, "speculative-draft-kv-cache-dtype"):
            setup_state_kv_args(
                KVArgs(), _static_storage(_pool()), draft_token_to_kv_pool=_pool()
            )

    def test_pd_rejects_mxfp8_draft_scales(self):
        """PD must refuse an MXFP8 draft whether its scales are interleaved, as
        at page size 128, or belong to the pools of a sliding window draft."""

        def draft(pool_class, dtype, page_size, windowed):
            kwargs = dict(
                size=2 * page_size,
                page_size=page_size,
                dtype=dtype,
                head_num=1,
                head_dim=32,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
            )
            if not windowed:
                return pool_class(layer_num=1, **kwargs)
            return SWAKVPool(
                size_swa=page_size,
                swa_attention_layer_ids=[1],
                full_attention_layer_ids=[0],
                token_to_kv_pool_class=pool_class,
                **kwargs,
            )

        target = _static_storage(_pool(scales=False))
        for page_size, windowed in ((128, False), (64, True)):
            with self.subTest(page_size=page_size, windowed=windowed):
                bf16 = draft(MHATokenToKVPool, torch.bfloat16, page_size, windowed)
                setup_state_kv_args(KVArgs(), target, draft_token_to_kv_pool=bf16)
                mxfp8 = draft(
                    MHATokenToKVPoolMXFP8, torch.float8_e4m3fn, page_size, windowed
                )
                with self.assertRaisesRegex(
                    ValueError, "speculative-draft-kv-cache-dtype"
                ):
                    setup_state_kv_args(KVArgs(), target, draft_token_to_kv_pool=mxfp8)

    def test_pd_rejects_fp4_scales_of_a_wrapped_view(self):
        """The registration checks the outer pool, so the FP4 scales of a wrapped
        MHA view are not sent; PD must refuse."""
        pool = _HybridLikePool(_pool())
        with self.assertRaisesRegex(ValueError, "_HybridLikePool"):
            setup_state_kv_args(KVArgs(), _static_storage(pool))


if __name__ == "__main__":
    unittest.main()
