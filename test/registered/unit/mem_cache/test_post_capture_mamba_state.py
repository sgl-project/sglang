"""Mamba state backed after capture: stable addresses, one handle per layer
region, eager-pool initialization, and a request pool serving the final size (GPU)."""

import unittest
from array import array

import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

RESERVED = 1000
EOS = 248044


def _address_range(ptr):
    import cuda.bindings.driver as drv

    err, base, size = drv.cuMemGetAddressRange(ptr)
    assert err == drv.CUresult.CUDA_SUCCESS, err
    return int(base), int(size)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestSlotStateVmmOwner(CustomTestCase):
    def test_layer_regions_survive_finalize(self):
        owner = SlotStateVmmOwner(device="cuda", reserved_slots=RESERVED)
        try:
            state = owner.alloc((3, RESERVED + 1, 5, 7), torch.bfloat16, slot_dim=1)
            layer_ptrs = [state[i].data_ptr() for i in range(3)]
            strides = state.stride()
            gran = owner.granularity
            for ptr in layer_ptrs:
                self.assertEqual(ptr % gran, 0)
            # Rows before finalize hold zeros, like the eager pool's torch.zeros.
            self.assertTrue(torch.all(state[:, :2] == 0))

            # A graph captured on the reserved layout, addressing slot 0.
            out = torch.zeros(3, 5, 7, dtype=torch.bfloat16, device="cuda")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                state[:, 0] += 1
                out.copy_(state[:, 0])
            graph.replay()
            torch.cuda.synchronize()

            owner.finalize(10)
            live = owner.live_view(state)
            self.assertEqual(tuple(live.shape), (3, 11, 5, 7))
            self.assertEqual(live.stride(), strides)
            self.assertEqual([live[i].data_ptr() for i in range(3)], layer_ptrs)
            self.assertTrue(torch.all(live == 0), "finalize re-initializes the rows")
            for ptr in layer_ptrs:
                # One physical allocation per layer region.
                self.assertEqual(_address_range(ptr), (ptr, gran))

            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.all(out == 1))
            self.assertTrue(torch.all(live[:, 0] == 1))
            live[:, 10] = 3
            self.assertTrue(torch.all(live[:, 1:10] == 0))
            self.assertEqual(owner.backed_bytes, owner.bytes_for(10))
        finally:
            owner.close()

    def test_regions_scale_with_slots(self):
        owner = SlotStateVmmOwner(device="cuda", reserved_slots=RESERVED)
        try:
            row = 1 << 20  # 1 MiB rows: the backed span follows the slot count
            state = owner.alloc((2, RESERVED + 1, row // 4), torch.float32, slot_dim=1)
            owner.finalize(100)
            live = owner.live_view(state)
            base, size = _address_range(live[1].data_ptr())
            self.assertEqual(base, live[1].data_ptr())
            self.assertGreaterEqual(size, 101 * row)
            self.assertLess(size, 101 * row + owner.granularity)
            self.assertEqual(owner.bytes_for(100), 2 * size)
        finally:
            owner.close()

    def test_ensure_backed_slots_before_finalize(self):
        owner = SlotStateVmmOwner(device="cuda", reserved_slots=RESERVED)
        try:
            row = 1 << 20  # 1 MiB rows so 10 slots span multiple VMM granules
            state = owner.alloc((2, RESERVED + 1, row // 4), torch.float32, slot_dim=1)
            self.assertLess(owner.backed_bytes, owner.bytes_for(10))
            owner.ensure_backed_slots(10)
            self.assertEqual(owner.backed_bytes, owner.bytes_for(10))
            self.assertTrue(torch.all(state[:, :11] == 0))
            state[:, 10] = 7.0
            torch.cuda.synchronize()
            self.assertTrue(torch.all(state[:, 10] == 7.0))
            # finalize replaces incremental mappings with one handle per region.
            owner.finalize(6)
            live = owner.live_view(state)
            self.assertEqual(tuple(live.shape), (2, 7, row // 4))
            self.assertTrue(torch.all(live == 0))
            base, size = _address_range(live[0].data_ptr())
            self.assertEqual(base, live[0].data_ptr())
            self.assertGreaterEqual(size, 7 * row)
            self.assertLess(size, 7 * row + owner.granularity)
        finally:
            owner.close()

    def test_scaled_and_filled_tensors(self):
        owner = SlotStateVmmOwner(device="cuda", reserved_slots=RESERVED)
        try:
            # Two checkpoint slots per state slot plus the padding slot.
            ckpt = owner.alloc(
                (2, 2 * RESERVED + 1, 4),
                torch.int8,
                slot_dim=1,
                slot_scale=2,
                fill=None,
            )
            context = owner.alloc((RESERVED + 1, 3), torch.long, slot_dim=0, fill=EOS)
            owner.finalize(7)
            self.assertEqual(tuple(owner.live_view(ckpt).shape), (2, 15, 4))
            live_context = owner.live_view(context)
            self.assertEqual(tuple(live_context.shape), (8, 3))
            self.assertTrue(torch.all(live_context == EOS))
        finally:
            owner.close()


def _cache_params(num_layers):
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=4096,
            n_groups=16,
            num_heads=32,
            head_dim=128,
            state_size=128,
            conv_kernel=4,
        )
        return Mamba2CacheParams(shape=shape, layers=list(range(num_layers)))


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestPostCaptureMambaPool(CustomTestCase):
    def setUp(self):
        server_args = ServerArgs(model_path="dummy", page_size=1)
        server_args._mamba_cache_chunk_size = FLA_CHUNK_SIZE
        set_global_server_args_for_scheduler(server_args)

    def _pool(self, **kwargs):
        num_layers = 4
        return HybridReqToTokenPool(
            size=10,
            mamba_size=RESERVED,
            mamba_spec_state_size=10,
            row_width=128,
            device="cuda",
            enable_memory_saver=False,
            cache_params=_cache_params(num_layers),
            mamba_layer_ids=list(range(num_layers)),
            enable_mamba_extra_buffer=False,
            speculative_num_draft_tokens=3,
            mamba_post_capture=True,
            mamba_min_slots=30,
            **kwargs,
        )

    def test_finalize_serves_the_final_slot_count(self):
        pool = self._pool(ngram_context_len=2, ngram_eos_token_id=EOS)
        mamba = pool.mamba_pool
        before = pool.mamba_backed_bytes
        ptrs = [mamba.mamba_cache.temporal[i].data_ptr() for i in range(4)]
        conv_ptr = mamba.mamba_cache.conv[0].data_ptr()
        self.assertLess(before, pool.mamba_bytes_for(20))

        pool.finalize_mamba_slots(20)
        cache = mamba.mamba_cache
        self.assertEqual(mamba.size, 20)
        self.assertEqual(cache.temporal.shape[1], 21)
        self.assertEqual(cache.conv[0].shape[1], 21)
        self.assertEqual([cache.temporal[i].data_ptr() for i in range(4)], ptrs)
        self.assertEqual(cache.conv[0].data_ptr(), conv_ptr)
        self.assertEqual(pool.mamba_allocator.available_size(), 20)
        self.assertEqual(pool.mamba_backed_bytes, pool.mamba_bytes_for(20))
        self.assertTrue(mamba._conv_fuse_ok)
        self.assertEqual(tuple(pool.ngram_pool.context.shape), (21, 2))
        self.assertTrue(torch.all(pool.ngram_pool.context == EOS))
        # Speculative scratch follows the running requests, not the slot count.
        self.assertEqual(cache.intermediate_ssm.shape[1], 11)

        # Transfer registration covers exactly the live rows of each layer.
        ptrs_out, lens, item_lens = mamba.get_contiguous_buf_infos()
        for length, item in zip(lens, item_lens):
            self.assertEqual(length, 21 * item)

        req = Req(
            rid=0,
            origin_input_text="",
            origin_input_ids=array("q"),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        acquire_rows(pool, pool.state, [req])
        self.assertEqual(pool.mamba_allocator.available_size(), 19)
        slot = req.kv.mamba_pool_idx
        cache.temporal[:, slot] = 5
        mamba.copy_from(slot.view(1), torch.tensor([20], device="cuda"))
        self.assertTrue(torch.all(cache.temporal[:, 20] == 5))
        pool.state.release(pool, req)
        pool.free(req)
        self.assertEqual(pool.mamba_allocator.available_size(), 20)

    def test_draft_clone_owns_its_backing(self):
        pool = self._pool()
        clone = pool.clone_with_new_mamba(
            mamba_size=RESERVED,
            mamba_spec_state_size=10,
            cache_params=_cache_params(1),
            device="cuda",
            enable_mamba_extra_buffer=False,
            draft_model_idx=0,
        )
        self.assertIsNot(clone.mamba_backing, pool.mamba_backing)
        self.assertEqual(clone.mamba_min_slots, 30)
        pool.finalize_mamba_slots(40)
        clone.finalize_mamba_slots(40)
        self.assertEqual(clone.mamba_pool.mamba_cache.temporal.shape[1], 41)


if __name__ == "__main__":
    unittest.main()
