"""Ascend HiCache byte-level restore and fixed-input sparse attention checks."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.attention.selective_kv_restore import (
    SelectiveKVRestore,
    restore_selected_main_kv,
)
from sglang.srt.hardware_backend.npu.kv_capability import resolve_npu_kv_capability
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.pool_host import mla
from sglang.srt.mem_cache.selective_kv_staging import SelectiveKVStaging
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


class SelectiveKVDataFixture:
    page_size = 128
    layers = 4
    row_bytes = 656  # 512 8-bit latent + 64 BF16 rope + four FP32 scales.
    host_pages = 6
    device_pages = 10

    def __init__(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35

        if is_npu_arch35():
            self.main_dtype = torch.float8_e4m3fn
        elif is_npu_arch22():
            self.main_dtype = torch.int8
        else:
            raise unittest.SkipTest("Requires Ascend arch22 or arch35")
        self.device = torch.device("npu")
        self.groups = {0: range(2), 2: range(2, 4)}
        self.states = []

        def host_bytes(shape, salt, dtype):
            data = torch.empty(shape, dtype=dtype, pin_memory=True)
            byte_view = data.view(torch.uint8)
            # A seeded byte sequence distinguishes rows, columns and layers.
            generator = torch.Generator().manual_seed(salt)
            byte_view.copy_(
                torch.randint(
                    0, 256, byte_view.shape, generator=generator, dtype=torch.uint8
                )
            )
            return data

        ps, layers = self.page_size, self.layers
        host_k = host_bytes(
            (self.host_pages, layers, ps, 1, self.row_bytes),
            71,
            self.main_dtype,
        )
        capability = resolve_npu_kv_capability(self.main_dtype)
        index_dtype = capability.indexer_kv_dtype
        index_shape = (self.host_pages, len(self.groups), ps, 1, 128)
        host_index = host_bytes(index_shape, 83, index_dtype)
        host_scales = torch.empty(
            (self.host_pages, len(self.groups), ps, 1, 1),
            dtype=torch.float32,
            pin_memory=True,
        )
        host_scales.copy_(
            torch.arange(host_scales.numel()).reshape(host_scales.shape) / 1024 + 0.5
        )
        device_k = torch.full(
            (layers, self.device_pages, ps, 1, self.row_bytes),
            0xA5,
            dtype=torch.uint8,
            device=self.device,
        ).view(self.main_dtype)
        device_index = torch.zeros(
            (len(self.groups), self.device_pages, ps, 1, 128),
            dtype=index_dtype,
            device=self.device,
        )
        device_scales = torch.zeros(
            (len(self.groups), self.device_pages, ps, 1, 1), device=self.device
        )
        native = MLASplitBuffers(
            k=device_k,
            v=torch.empty(
                (layers, self.device_pages, ps, 1, 0),
                device=self.device,
                dtype=torch.bfloat16,
            ),
            index_k=device_index,
            index_scales=device_scales if capability.indexer_quant else None,
            index_layer_indices=tuple(self.groups),
            k_width=self.row_bytes,
            v_width=0,
            index_width=128,
        )
        info = MLABufferInfo(
            buffers=native,
            data_ptrs=None,
            layer_indices=tuple(range(layers)),
            device_layer_num=layers,
            page_size=ps,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=self.row_bytes,
            dtype=self.main_dtype,
            device=self.device,
            packed_fp8=True,
            native_buffers=lambda: native,
        )
        pool = mla.MLATokenToKVPoolHost.__new__(mla.MLATokenToKVPoolHost)
        pool.layout, pool._is_dummy = "page_first_kv_split", False
        pool.k_buffer = host_k
        pool.v_buffer = torch.empty(
            (self.host_pages, layers, ps, 1, 0), dtype=self.main_dtype
        )
        pool.index_k_buffer = host_index
        pool.index_k_scale_buffer = host_scales if capability.indexer_quant else None
        pool._native_buffers, pool._native_infos = native, (info,)
        pool._target_layer_indices = tuple(range(layers))
        pool._host_layer_by_controller = {i: i for i in range(layers)}
        pool._device_layer_num, pool.layer_num, pool.page_size = layers, layers, ps
        pool._transfer_device = self.device
        pool._init_npu_transfer_bindings()
        pool._selective_staging = SelectiveKVStaging(
            host_k, device_k, ps, layers, chunk_size=73
        )
        self.pool, self.native = pool, native
        self.host_rows = torch.tensor([*range(128, 256), *range(512, 640)])
        self.slots = torch.tensor([*range(640, 768), *range(256, 384)])
        self.before = device_k.view(torch.uint8).cpu().clone()

        self.controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(
                anchor_entry=SimpleNamespace(host_pool=pool, device_pool=None)
            ),
            l2_transfer_engine=L2TransferEngine("kernel_ascend"),
        )

    def state(self, *, prefix_start=64):
        state = SelectiveKVRestore(
            self.controller,
            self.groups,
            prefix_start,
            self.host_rows,
            self.slots.to(self.device),
            lambda: None,
        )
        self.states.append(state)
        state.wait_for_index()
        return state

    def restore(self, state, anchor, indices):
        topk = torch.tensor(indices, dtype=torch.int32, device=self.device)
        restore_selected_main_kv(
            anchor,
            topk,
            SimpleNamespace(
                selective_kv_restores=[state], extend_seq_lens_cpu=[len(indices)]
            ),
        )

    def expected(self, loaded):
        """Build the whole-device oracle without staging's flattened address math."""
        expected = self.before.clone()
        for layer, offsets, slots in loaded:
            for offset in offsets:
                hp, ho = divmod(self.host_rows[offset].item(), self.page_size)
                dp, do = divmod(slots[offset].item(), self.page_size)
                expected[layer, dp, do].copy_(
                    self.pool.k_buffer[hp, layer, ho].view(torch.uint8)
                )
        return expected

    def assert_device(self, testcase, expected):
        actual = self.native.k.view(torch.uint8).cpu()
        testcase.assertTrue(
            torch.equal(actual, expected), "Main KV bytes or untouched slots differ"
        )

    def assert_index(self, testcase, slots):
        index = self.native.index_k.view(torch.uint8).cpu()
        scales = self.native.index_scales
        if scales is not None:
            scales = scales.cpu()
        for offset, row in enumerate(self.host_rows.tolist()):
            hp, ho = divmod(row, self.page_size)
            dp, do = divmod(slots[offset].item(), self.page_size)
            for layer in range(len(self.groups)):
                testcase.assertTrue(
                    torch.equal(
                        index[layer, dp, do],
                        self.pool.index_k_buffer[hp, layer, ho].view(torch.uint8),
                    )
                )
                if scales is not None:
                    testcase.assertTrue(
                        torch.equal(
                            scales[layer, dp, do],
                            self.pool.index_k_scale_buffer[hp, layer, ho],
                        )
                    )

    def close(self):
        for state in self.states:
            state.release()
        self.pool._selective_staging.close()


@unittest.skipUnless(is_npu(), "Requires a real Ascend NPU")
class TestSelectiveKVDataNPU(CustomTestCase):
    def test_prefill_and_decode_match_host_bytes(self):
        f = SelectiveKVDataFixture()
        self.addCleanup(f.close)
        state = f.state()
        f.assert_index(self, f.slots)
        f.assert_device(self, f.before)
        # Two non-contiguous pages, two independently selected layer groups.
        f.restore(state, 0, [[-1, 15, 64, 191, 320], [64, 193, 319, 320, -1]])
        f.restore(state, 2, [[65, 64], [319, 65]])
        selected = [(layer, [0, 127, 129, 255], f.slots) for layer in (0, 1)]
        selected.extend((layer, [0, 1, 255], f.slots) for layer in (2, 3))
        f.assert_device(self, f.expected(selected))
        state.materialize()
        f.assert_device(
            self,
            f.expected(
                [(layer, range(len(f.slots)), f.slots) for layer in range(f.layers)]
            ),
        )

    def test_host_writeback_matches_device_bytes(self):
        f = SelectiveKVDataFixture()
        self.addCleanup(f.close)
        pool = f.pool
        pool._layer_shard_enabled = False
        pool.dcp_size, pool.dcp_rank = 1, 0

        pool.selective_full_page_sdma = True
        components = [
            (pool.k_buffer, f.native.k),
            (pool.index_k_buffer, f.native.index_k),
        ]
        if f.native.index_scales is not None:
            components.append((pool.index_k_scale_buffer, f.native.index_scales))
        # The two page pairs appear in different orders on host and device.
        hp = f.host_rows[:: f.page_size] // f.page_size
        dp = f.slots[:: f.page_size] // f.page_size
        expected = []
        generator = torch.Generator().manual_seed(421)
        for host, device in components:
            src = torch.randint(
                256,
                device.view(torch.uint8).shape,
                generator=generator,
                dtype=torch.uint8,
            )
            device.view(torch.uint8).copy_(src)
            host_ref = host.view(torch.uint8).clone()
            host_ref[hp] = src.transpose(0, 1)[dp]
            device_ref = torch.zeros_like(src)
            device_ref[:, dp] = src[:, dp]
            expected.append((host_ref, device_ref))

        controller = SimpleNamespace(io_backend="kernel_ascend", device=f.device)
        with patch.dict(os.environ, {"SGLANG_HICACHE_HOST_MEM_BACKEND": "none"}):
            h, d = HiCacheController.move_indices(
                controller, f.host_rows, f.slots.to(f.device)
            )
            transfers = [L2Transfer(pool, None, h, d)]
            engine = f.controller.l2_transfer_engine
            engine.submit_device_to_host(transfers).finish_event.synchronize()
            for (host, device), (host_ref, _) in zip(components, expected):
                self.assertTrue(torch.equal(host.view(torch.uint8), host_ref))
                device.view(torch.uint8).zero_()
            engine.submit_host_to_device(
                transfers, transfer_layer_id_max=f.layers
            ).finish_event.synchronize()
            for (_, device), (_, device_ref) in zip(components, expected):
                self.assertTrue(torch.equal(device.view(torch.uint8).cpu(), device_ref))


@unittest.skipUnless(
    is_npu() and os.getenv("SGLANG_TEST_NPU_SELECTIVE_KV_ATTENTION") == "1",
    "Set SGLANG_TEST_NPU_SELECTIVE_KV_ATTENTION=1 to run optional attention output validation",
)
class TestSelectiveKVAttentionNPU(CustomTestCase):
    def test_fixed_query_and_topk_match_full_restore_with_poisoned_unused_rows(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

        f = SelectiveKVDataFixture()
        self.addCleanup(f.close)
        generator = torch.Generator().manual_seed(20261203)
        # Distinct data per layer also catches a copy from the wrong sharing layer.
        latent = torch.randn((f.layers * 258, 1, 512), generator=generator).to(
            "npu", dtype=torch.bfloat16
        )
        rope = torch.randn((f.layers * 258, 1, 64), generator=generator).to(
            "npu", dtype=torch.bfloat16
        )
        packer = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            quant_block_size=128,
            dtype=f.main_dtype,
        )
        packed = NPUMLATokenToKVPool._pack_dsa_quant_kv_cache(packer, latent, rope)
        packed = packed.view(torch.uint8).view(f.layers, 258, f.row_bytes).cpu()
        # Construct the full reference independently of the selective loader.
        full = f.before.clone()
        for offset, (row, slot) in enumerate(
            zip(f.host_rows.tolist(), f.slots.tolist())
        ):
            hp, ho = divmod(row, f.page_size)
            dp, do = divmod(slot, f.page_size)
            f.pool.k_buffer[hp, :, ho, 0].view(torch.uint8).copy_(packed[:, offset])
            full[:, dp, do, 0].copy_(packed[:, offset])
        # The current suffix is produced on device by the ordinary model path.
        full[:, 7, :2, 0].copy_(packed[:, 256:])
        full = full.to(f.device).view(f.main_dtype)
        f.native.k[:, 7, :2].view(torch.uint8).copy_(full[:, 7, :2].view(torch.uint8))
        state = f.state(prefix_start=0)
        query = torch.randn((2, 16, 576), generator=generator).to(
            "npu", dtype=torch.bfloat16
        )
        backend = SimpleNamespace(
            qk_rope_head_dim=64,
            token_to_kv_pool=SimpleNamespace(quant_block_size=128),
        )
        arguments = dict(
            block_table=torch.tensor([[5, 2, 7]], device="npu", dtype=torch.int32),
            q_nope=query[..., :512].contiguous(),
            q_pe=query[..., 512:].contiguous(),
            layer=SimpleNamespace(scaling=576**-0.5),
            actual_seq_qlen=torch.tensor([2], device="npu", dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([258], device="npu", dtype=torch.int32),
        )
        for anchor, layers in f.groups.items():
            topk = torch.full((2, 2048), -1, dtype=torch.int32)
            topk[0, :5] = torch.tensor([anchor, 127, 128, 255, 256])
            topk[1, :5] = torch.tensor([anchor + 2, 128, 200, 256, 257])
            f.restore(state, anchor, topk.tolist())
            arguments["topk_indices"] = topk.to(f.device).unsqueeze(1)
            for layer in layers:
                with self.subTest(anchor=anchor, layer=layer):
                    reference = AscendAttnBackend._forward_fp8_sparse(
                        backend, packed_kv=full[layer], **arguments
                    )
                    actual = AscendAttnBackend._forward_fp8_sparse(
                        backend, packed_kv=f.native.k[layer], **arguments
                    )
                    self.assertTrue(torch.isfinite(actual).all().item())
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    # Position 1 on page 5 is unselected in both groups.
                    untouched = f.native.k[layer, 5, 1].view(torch.uint8).cpu()
                    self.assertTrue(torch.equal(untouched, f.before[layer, 5, 1]))


if __name__ == "__main__":
    unittest.main()
